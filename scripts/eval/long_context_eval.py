"""Long-context retrieval eval (NIAH + a RULER-style subset) for HybridCED training checkpoints.

    torchrun --standalone --nproc-per-node 4 scripts/eval/long_context_eval.py \\
        --ckpt runs/ctx32k/ckpt/step_00002861 --haystack data/val.json --stage-length 32768

Tasks (our own generator; deterministic per (task, length, sample index, seed)):

- ``niah_single``: one "special magic number" needle (key -> 7-digit number) at a depth of
  the 0..100% grid (``--depth-repeats`` samples per depth), question at the end;
- ``niah_multikey``: 4 needles with different keys at random depths, one is asked;
- ``niah_multivalue``: 4 needles with one key, all values asked, in text order;
- ``kv_retrieval``: a JSON object of uuid -> uuid pairs filling the context, one key asked;
- ``variable_tracking``: a chain ``VAR A = 12345``, ``VAR B = VAR A`` ... (plus a distractor
  chain) hidden in the haystack; all variables equal to the value asked, in chain order.

The haystack is real text from our tokenized validation shards (``--haystack`` a W4 manifest
such as ``val.json``, a shard directory or a ``.bin``; document EOS become blank lines), or a
deterministic synthetic text (``--haystack none``). Prompts are for a base model: an EOS,
an instruction, the context, the question and an answer prefix ("... is"); every sequence is
exactly ``length`` input tokens.

Scoring needs no generation: the gold answer is appended and ONE forward runs; a sample is
correct iff the argmax at every answer position is the gold token (teacher-forced exact match
== greedy decoding emits the gold answer). Logits exist only at the answer positions: during
the forward ``model.lm_head`` is swapped for a module that gathers those hidden states, so a
256k forward never materializes (T, 151,936) logits. Also reported: the mean log-prob of the
answer tokens and the fraction of answer tokens right.

The forward is ``ohara.pretrain.long_context.forward`` (CP=1, ``Local``) with the RoPE scaling the
checkpoint was trained with (``--yarn run``, the default: none for the stage-2 recipe, which keeps
the stage-1 RoPE; or ``none`` / ``factor[:original_length]`` explicitly). Data parallel over
samples: every rank holds the whole model in bf16 (23.85B params, ~48 GB) and runs whole
sequences; rank 0 gathers and writes ``results.json``, ``samples.jsonl`` and ``summary.md``.
Gate (``--stage-length``): NIAH (single + multikey) >= 90% at every length <= stage length.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

EOS_ID = 151643  # Qwen3 "<|endoftext|>": the document separator the model trained with
TOKEN_DTYPE = np.dtype("<u4")
TASKS = ("niah_single", "niah_multikey", "niah_multivalue", "kv_retrieval", "variable_tracking")
NIAH_GATE_TASKS = ("niah_single", "niah_multikey")
DEPTHS = tuple(range(0, 101, 10))  # percent
LENGTHS = (32_768, 131_072, 262_144)
SNAP = 256  # needles move at most this many tokens to land after a sentence/line end

ADJECTIVES = ("ancient", "bitter", "bright", "calm", "clever", "cold", "crimson", "curious", "damp",
              "distant", "eager", "early", "elegant", "faint", "fierce", "fragile", "gentle", "golden",
              "hollow", "humble", "icy", "jolly", "lively", "lonely", "loud", "lucky", "massive",
              "modern", "narrow", "noble", "odd", "pale", "patient", "polite", "proud", "quiet",
              "rapid", "rare", "rough", "rustic", "salty", "silent", "silver", "sleepy", "smooth",
              "solid", "steady", "sticky", "swift", "tender", "tidy", "tiny", "vast", "velvet",
              "vivid", "warm", "wild", "windy", "wise", "young")
NOUNS = ("anchor", "apple", "badger", "banner", "barrel", "beacon", "bridge", "bucket", "cabin",
         "candle", "canyon", "castle", "cedar", "comet", "compass", "cottage", "crystal", "desert",
         "dolphin", "falcon", "feather", "forest", "fountain", "garden", "glacier", "harbor",
         "helmet", "island", "jacket", "kettle", "lantern", "meadow", "mirror", "monkey", "needle",
         "orchard", "otter", "palace", "panther", "pebble", "pepper", "pillow", "planet", "pocket",
         "rabbit", "river", "saddle", "salmon", "shadow", "spider", "statue", "summit", "teapot",
         "thunder", "tunnel", "valley", "violin", "wagon", "walrus", "window")
VERBS = ("drifts", "rests", "glows", "waits", "turns", "shines", "grows", "falls", "moves", "sleeps")
PLACES = ("by the river", "near the old mill", "under the hill", "in the quiet town", "across the field",
          "beside the road", "at the edge of the forest", "in the morning light", "after the rain",
          "along the coast")


# -- tokenizers ------------------------------------------------------------------------------------


class ByteTokenizer:
    """UTF-8 bytes as ids 0..255, EOS 256: hermetic tests with a tiny model."""

    eos_id = 256
    vocab_size = 257

    def encode(self, text):
        return list(text.encode())

    def decode(self, ids):
        return bytes(i for i in ids if i < 256).decode(errors="replace")

    def boundaries(self):
        mask = np.zeros(self.vocab_size, dtype=bool)
        mask[[ord(c) for c in ".!?\n"]] = True
        return mask


class HFTokenizer:
    """A Hugging Face tokenizer without special tokens; EOS is ``<|endoftext|>`` (training's)."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        token = tokenizer.convert_tokens_to_ids("<|endoftext|>")
        self.eos_id = token if isinstance(token, int) and token != tokenizer.unk_token_id else tokenizer.eos_token_id
        self.vocab_size = len(tokenizer)
        self._boundaries = None

    @classmethod
    def load(cls, name):
        from transformers import AutoTokenizer

        return cls(AutoTokenizer.from_pretrained(str(name)))

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, ids):
        return self.tokenizer.decode(list(ids))

    def boundaries(self):
        """Per token id: whether its text ends a sentence or a line (needles go right after)."""
        if self._boundaries is None:
            texts = self.tokenizer.batch_decode([[i] for i in range(self.vocab_size)])
            self._boundaries = np.array([t.rstrip(" ").endswith((".", "!", "?", "\n")) for t in texts])
        return self._boundaries


# -- haystacks ------------------------------------------------------------------------------------


def _separator(tok):
    """Ids that replace a document EOS inside the haystack: one blank-line token, else nothing."""
    ids = tok.encode("\n\n")
    return ids if len(ids) == 1 else []


class SyntheticHaystack:
    """Deterministic filler prose from small word lists (tests, or no data on the node)."""

    name = "synthetic"

    def __init__(self, tok):
        self.tok = tok

    def tokens(self, count, rng):
        out = []
        while len(out) < count:
            sentences = []
            for i in range(64):
                sentence = (f"The {rng.choice(ADJECTIVES)} {rng.choice(NOUNS)} {rng.choice(VERBS)} "
                            f"{rng.choice(PLACES)}.")
                sentences.append(sentence + ("\n\n" if i % 8 == 7 else " "))
            out += self.tok.encode("".join(sentences))
        return out[:count]


class TokenHaystack:
    """Contiguous spans of pre-tokenized shards (W4 layout: raw little-endian uint32 tokens).

    ``source``: a manifest JSON (``{"root", "sources": {name: [part, ...]}}``), a directory
    (every ``*.bin`` below it) or one ``.bin``. A span starts at a seeded offset of a file
    picked by size and wraps over the following files; document EOS tokens become a blank line.
    """

    def __init__(self, source, tok, sources=None):
        self.tok, self.separator = tok, _separator(tok)
        source = Path(source)
        if source.suffix == ".json":
            manifest = json.loads(source.read_text())
            root = Path(manifest.get("root", source.parent))
            root = root if root.is_absolute() else source.parent / root
            names = [n for n in manifest["sources"] if sources is None or n in sources]
            dirs = [root / part for name in names for part in manifest["sources"][name]]
            files = [p for d in dirs for p in sorted(d.glob("*.bin")) if p.with_suffix(".json").exists()]
        elif source.is_dir():
            files = sorted(source.rglob("*.bin"))
        else:
            files = [source]
        self.files = [f for f in files if f.stat().st_size >= TOKEN_DTYPE.itemsize]
        if not self.files:
            raise FileNotFoundError(f"no token shards found for haystack {source}")
        self.sizes = np.array([f.stat().st_size // TOKEN_DTYPE.itemsize for f in self.files], dtype=np.int64)
        self.name = str(source)

    def tokens(self, count, rng):
        index = rng.choices(range(len(self.files)), weights=self.sizes.tolist())[0]
        offset = rng.randrange(int(self.sizes[index]))
        out, eos = [], self.tok.eos_id
        for _ in range(1000):
            want = int(min(self.sizes[index] - offset, count - len(out) + 1024))
            chunk = np.fromfile(self.files[index], dtype=TOKEN_DTYPE, count=want,
                                offset=offset * TOKEN_DTYPE.itemsize).astype(np.int64)
            for token in chunk.tolist():
                if token == eos:
                    out += self.separator
                else:
                    out.append(token)
            if len(out) >= count:
                return out[:count]
            index, offset = (index + 1) % len(self.files), 0
        raise ValueError("haystack shards are too small")


def make_haystack(spec, tok, sources=None):
    if spec in (None, "", "none", "synthetic"):
        return SyntheticHaystack(tok)
    return TokenHaystack(spec, tok, sources)


# -- samples --------------------------------------------------------------------------------------


@dataclass
class Sample:
    task: str
    length: int  # input tokens of the forward; ``tokens`` has one more (the last answer token)
    index: int
    tokens: list
    answer_start: int  # index in ``tokens`` of the first answer token
    answer: str  # decoded gold answer tokens
    depth: float | None = None  # niah_single: percent of the context before the needle
    meta: dict = field(default_factory=dict)

    @property
    def answer_tokens(self):
        return self.tokens[self.answer_start:]

    @property
    def positions(self):
        """Input positions whose logits predict the answer tokens."""
        return list(range(self.answer_start - 1, len(self.tokens) - 1))


def split_answer(tok, tail, answer):
    """(tail ids, answer ids) from one tokenization of ``tail + answer``: canonical at the seam."""
    full, prefix = tok.encode(tail + answer), tok.encode(tail)
    common = 0
    while common < min(len(full), len(prefix)) and full[common] == prefix[common]:
        common += 1
    if common == len(full):
        raise ValueError("empty answer")
    return full[:common], full[common:]


def _snap(position, boundary, low, high):
    """Nearest index in [low, high] within ``SNAP`` of ``position`` right after a boundary token."""
    for distance in range(SNAP + 1):
        for candidate in (position - distance, position + distance):
            if low <= candidate <= high and (candidate == 0 or boundary[candidate - 1]):
                return candidate
    return position


def assemble(tok, length, rng, haystack, intro, tail, answer, needles=(), body=None):
    """``length + 1`` tokens: [EOS, filler..., EOS]? + intro + context + tail + answer.

    ``needles``: (depth in [0, 1], text) inserted into a haystack context at that fraction of it,
    after a sentence/line end; text order follows depth order. ``body`` (token ids) replaces
    the haystack context (kv_retrieval); any shortfall is a haystack "previous document".
    Returns (tokens, answer_start, needle starts in text order).
    """
    head = [tok.eos_id] + tok.encode(intro)
    tail_ids, answer_ids = split_answer(tok, tail, answer)
    needles = sorted(needles, key=lambda n: n[0])
    needle_ids = [tok.encode(" " + text) for _, text in needles]
    budget = length + 1 - len(head) - len(tail_ids) - len(answer_ids) - sum(map(len, needle_ids))
    if budget < (0 if body is None else len(body)):
        raise ValueError(f"length {length} is too short for this sample")
    prefix = []
    if body is None:
        context = haystack.tokens(budget, rng)
        boundary = tok.boundaries()
        flags = boundary[np.asarray(context, dtype=np.int64)] if context else np.zeros(0, bool)
        places, last = [], 0
        for depth, _ in needles:
            last = max(last, _snap(round(depth * budget), flags, 0, budget))
            places.append(last)
        pieces, cursor = [], 0
        for place, ids in zip(places, needle_ids):
            pieces += [context[cursor:place], ids]
            cursor = place
        pieces.append(context[cursor:])
        context = [t for piece in pieces for t in piece]
    else:
        context = list(body)
        shortfall = budget - len(context)
        if shortfall:  # a previous document closed by EOS: in distribution for a packed base model
            prefix = haystack.tokens(shortfall - 1, rng) + [tok.eos_id]
    tokens = head[:1] + prefix + head[1:] + context + tail_ids + answer_ids
    assert len(tokens) == length + 1, (len(tokens), length)
    answer_start = length + 1 - len(answer_ids)
    starts, offset = [], len(head) + len(prefix)
    if body is None:
        shift = 0
        for place, ids in zip(places, needle_ids):
            starts.append(offset + place + shift)
            shift += len(ids)
    return tokens, answer_start, starts


def _keys(rng, count):
    keys = set()
    while len(keys) < count:
        keys.add(f"{rng.choice(ADJECTIVES)}-{rng.choice(NOUNS)}")
    return rng.sample(sorted(keys), count)


def _numbers(rng, count, low=1_000_000, high=9_999_999):
    values = set()
    while len(values) < count:
        values.add(rng.randint(low, high))
    return rng.sample(sorted(values), count)


def _names(rng, count):
    names = set()
    while len(names) < count:
        names.add("".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(5)))
    return rng.sample(sorted(names), count)


NIAH_INTRO = ("Some special magic numbers are hidden within the following text. Make sure to memorize "
              "them. I will quiz you about the numbers afterwards.\n\n")


def _needle(key, value):
    return f"One of the special magic numbers for {key} is: {value}."


def niah_single(tok, length, rng, haystack, index, depth_repeats):
    depth = DEPTHS[index % len(DEPTHS)]
    key, value = _keys(rng, 1)[0], _numbers(rng, 1)[0]
    tail = (f"\n\nWhat is the special magic number for {key} mentioned in the provided text? "
            f"Answer: The special magic number for {key} mentioned in the provided text is")
    tokens, start, needles = assemble(tok, length, rng, haystack, NIAH_INTRO, tail, f" {value}",
                                      [(depth / 100, _needle(key, value))])
    return dict(tokens=tokens, answer_start=start, depth=depth,
                meta={"key": key, "needle_starts": needles})


def niah_multikey(tok, length, rng, haystack, index, depth_repeats, needles=4):
    keys, values = _keys(rng, needles), _numbers(rng, needles)
    asked = rng.randrange(needles)
    depths = [rng.random() for _ in range(needles)]
    tail = (f"\n\nWhat is the special magic number for {keys[asked]} mentioned in the provided text? "
            f"Answer: The special magic number for {keys[asked]} mentioned in the provided text is")
    tokens, start, starts = assemble(tok, length, rng, haystack, NIAH_INTRO, tail, f" {values[asked]}",
                                     [(d, _needle(k, v)) for d, k, v in zip(depths, keys, values)])
    order = sorted(range(needles), key=lambda i: depths[i])
    return dict(tokens=tokens, answer_start=start,
                meta={"key": keys[asked], "depth": round(100 * depths[asked], 1),
                      "needle_starts": starts, "asked_start": starts[order.index(asked)]})


def niah_multivalue(tok, length, rng, haystack, index, depth_repeats, values=4):
    key, numbers = _keys(rng, 1)[0], _numbers(rng, values)
    depths = sorted(rng.random() for _ in range(values))  # values[i] at depths[i]: text order
    tail = (f"\n\nWhat are all the special magic numbers for {key} mentioned in the provided text? "
            f"Answer: The special magic numbers for {key} mentioned in the provided text are")
    answer = " " + ", ".join(map(str, numbers))
    tokens, start, starts = assemble(tok, length, rng, haystack, NIAH_INTRO, tail, answer,
                                     [(d, _needle(key, v)) for d, v in zip(depths, numbers)])
    return dict(tokens=tokens, answer_start=start, meta={"key": key, "needle_starts": starts})


def kv_retrieval(tok, length, rng, haystack, index, depth_repeats):
    intro = "Extract the value corresponding to the specified key in the JSON object below.\n\nJSON data:\n{\n"

    def tail_for(key):
        return ('}\n\nExtract the value corresponding to the specified key in the JSON object above.\n'
                f'Key: "{key}"\nCorresponding value:')

    def make_uuid():
        return str(uuid.UUID(int=rng.getrandbits(128), version=4))

    probe = make_uuid()
    reserve = 1 + len(tok.encode(intro)) + sum(map(len, split_answer(tok, tail_for(probe), " " + probe))) + 32
    budget, body, pairs = length + 1 - reserve, [], []
    while True:
        key, value = make_uuid(), make_uuid()
        line = tok.encode(f'    "{key}": "{value}",\n')
        if len(body) + len(line) > budget:
            break
        pairs.append((key, value, len(body)))
        body += line
    if not pairs:
        raise ValueError(f"length {length} is too short for kv_retrieval")
    asked = rng.randrange(len(pairs))
    key, value, offset = pairs[asked]
    tokens, start, _ = assemble(tok, length, rng, haystack, intro, tail_for(key), f" {value}", body=body)
    return dict(tokens=tokens, answer_start=start,
                meta={"key": key, "pairs": len(pairs), "depth": round(100 * asked / len(pairs), 1)})


def variable_tracking(tok, length, rng, haystack, index, depth_repeats, hops=4, chains=2):
    names = _names(rng, chains * (hops + 1))
    values = _numbers(rng, chains, 10_000, 99_999)
    needles = []
    for c in range(chains):
        chain = names[c * (hops + 1):(c + 1) * (hops + 1)]
        depths = sorted(rng.random() for _ in chain)
        needles += [(depths[0], f"VAR {chain[0]} = {values[c]}.")]
        needles += [(d, f"VAR {b} = VAR {a}.") for d, a, b in zip(depths[1:], chain, chain[1:])]
    target = names[:hops + 1]
    tail = (f"\n\nQuestion: Find all variables that are assigned the value {values[0]} in the text above. "
            f"Answer: According to the chain(s) of variable assignment in the text above, {hops + 1} "
            f"variables are assigned the value {values[0]}, they are:")
    intro = "Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n"
    tokens, start, starts = assemble(tok, length, rng, haystack, intro, tail, " " + ", ".join(target), needles)
    return dict(tokens=tokens, answer_start=start, meta={"chain": target, "value": values[0],
                                                         "needle_starts": starts})


GENERATORS = {"niah_single": niah_single, "niah_multikey": niah_multikey, "niah_multivalue": niah_multivalue,
              "kv_retrieval": kv_retrieval, "variable_tracking": variable_tracking}


def sample_count(task, samples, depth_repeats):
    return len(DEPTHS) * depth_repeats if task == "niah_single" else samples


def make_sample(task, length, index, tok, haystack, *, seed=0, depth_repeats=1):
    """One sample, a pure function of (task, length, index, seed) and the haystack data."""
    rng = random.Random(f"{seed}/{task}/{length}/{index}")
    fields = GENERATORS[task](tok, length, rng, haystack, index, depth_repeats)
    fields.setdefault("depth", None)
    sample = Sample(task=task, length=length, index=index, answer="", **fields)
    sample.answer = tok.decode(sample.answer_tokens)
    return sample


# -- model ----------------------------------------------------------------------------------------


def find_config(ckpt, explicit=None):
    if explicit:
        return Path(explicit)
    for directory in (ckpt, ckpt.parent, ckpt.parent.parent):  # step dir, ckpt root, temporary/..
        if (directory / "config.json").exists():
            return directory / "config.json"
    raise FileNotFoundError(f"no config.json next to {ckpt}; pass --config")


def _cast(state, dtype):
    from ohara.pretrain.export import KEEP_FP32

    for name in list(state):
        value = state[name]
        if value.is_floating_point() and not name.endswith(KEEP_FP32):
            state[name] = value.to(dtype)
    return state


def read_dcp_state(path, cfg, device):
    """``export.model_state_from_checkpoint`` for a DCP step directory, read straight into
    ``device`` (no 4x host copies of the FP32 weights when 4 ranks load at once)."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint import FileSystemReader

    from ohara.pretrain.export import TRANSIENT, _meta_model, _shapes, _strip, convert_experts

    stored = FileSystemReader(str(path)).read_metadata().state_dict_metadata
    found = {_strip(fqn[len("model."):]): (fqn, meta) for fqn, meta in stored.items()
             if fqn.startswith("model.") and hasattr(meta, "size")}
    layout = "w13" if any(name.endswith(".w13") for name in found) else "split"
    expected = convert_experts(_shapes(_meta_model(cfg).state_dict()), layout)
    template, state = {}, {}
    for name, reference in expected.items():
        if name not in found:
            if name.endswith(TRANSIENT):
                state[name] = torch.zeros(reference.shape, dtype=reference.dtype, device=device)
                continue
            raise KeyError(f"{path} lacks model tensor {name}")
        fqn, meta = found[name]
        if tuple(meta.size) != tuple(reference.shape):
            raise ValueError(f"{name}: checkpoint shape {tuple(meta.size)} != model {tuple(reference.shape)}")
        template[fqn] = state[name] = torch.empty(meta.size, dtype=meta.properties.dtype, device=device)
    dcp.load(template, checkpoint_id=str(path), no_dist=True)
    del template
    return convert_experts(state, cfg.expert_layout)


def build_model(state, cfg, device, dtype=torch.bfloat16):
    from ohara.pretrain.export import _meta_model

    state = _cast(state, dtype)
    model = _meta_model(cfg)
    model.load_state_dict(state, strict=True, assign=True)
    for module in model.modules():  # Transient MoE statistics are not saved.
        if "expert_counts" in module._buffers:
            module.expert_counts = torch.zeros(module.num_experts, dtype=torch.long)
            module.qb_samples = torch.empty(0, module.num_experts)
    return model.to(device).eval()


def load_model(ckpt, *, config=None, device="cpu", dtype=torch.bfloat16, backend=None, attention_backend=None,
               eos_token_id=EOS_ID, topk=None):
    """(model, run config dict) from a DCP step directory (full or weights), a torch file, or an
    exported HF folder. The config gets ``eos_token_id`` and the backend overrides."""
    from ohara.pretrain.export import config_from_dict, model_state_from_checkpoint

    ckpt = Path(ckpt)
    exported = (ckpt / "config.json").exists() and any((ckpt / n).exists() for n in
                                                        ("model.safetensors", "model.safetensors.index.json"))
    values = json.loads(find_config(ckpt, config).read_text())
    overrides = {"eos_token_id": eos_token_id}
    if backend:
        overrides["backend"] = backend
    if attention_backend:
        overrides["attention_backend"] = attention_backend
    if topk:  # inference sweep of the selection budget (docs/pretrain/stage2.md); no parameters depend on it
        overrides["topk"] = int(topk)
    if values.get("eos_token_id") not in (None, eos_token_id):
        print(f"config eos_token_id {values['eos_token_id']} -> {eos_token_id}", flush=True)
    cfg = config_from_dict(values | overrides)
    if exported:
        from safetensors.torch import load_file

        index = ckpt / "model.safetensors.index.json"
        files = (sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists()
                 else ["model.safetensors"])
        state = {k: v for name in files for k, v in load_file(ckpt / name, device=str(device)).items()}
    elif ckpt.is_dir():
        state = read_dcp_state(ckpt, cfg, device)
    else:
        state = model_state_from_checkpoint(ckpt, cfg)
    return build_model(state, cfg, device, dtype), values


def resolve_scaling(spec, run_config, ckpt=None):
    """YaRN for F/G/P layers: "run" (what the checkpoint's trainer used: ``context.yarn_factor`` in the
    step's ``trainer.json``, else a ``rope_scaling`` dict in the run config, else none -- stage 2 keeps
    the stage-1 RoPE, docs/pretrain/stage2.md), "none", or "factor[:original_length]"."""
    from ohara.kernels.rope import YaRN

    if spec in ("none", "off", ""):
        return None
    if spec in ("run", "recipe"):
        trainer = Path(ckpt) / "trainer.json" if ckpt else None
        if trainer is not None and trainer.exists():
            context = json.loads(trainer.read_text()).get("config", {}).get("context") or {}
            if context.get("yarn_factor", 0) > 0:
                return YaRN(factor=float(context["yarn_factor"]),
                            original_length=int(context.get("original_length", 4096)))
            return None
        stored = (run_config or {}).get("rope_scaling")
        return YaRN.from_dict(stored) if isinstance(stored, dict) else None
    factor, _, original = spec.partition(":")
    return YaRN(factor=float(factor), original_length=int(original or 4096))


class AnswerHead(nn.Module):
    """Stands in for ``lm_head``: logits at ``positions`` only, (B, len(positions), vocab)."""

    def __init__(self, weight, positions):
        super().__init__()
        self.weight, self.positions = weight, positions

    def forward(self, hidden):
        return F.linear(hidden[:, self.positions], self.weight)


def answer_logits(model, inputs, positions, scaling=None):
    """Logits at ``positions`` of one forward over ``inputs`` (1, T), never the full (T, V) block."""
    head = model.lm_head
    model.lm_head = AnswerHead(head.weight, positions)
    try:
        if scaling is None:
            return model(inputs).logits
        from ohara.pretrain.long_context import forward

        return forward(model, inputs, scaling=scaling).logits
    finally:
        model.lm_head = head


@torch.no_grad()
def score(model, sample, scaling=None):
    """Teacher-forced exact match of one sample: correct iff argmax == gold at every answer token."""
    device = model.embedding.weight.device
    tokens = torch.tensor(sample.tokens, dtype=torch.long, device=device)
    positions = torch.tensor(sample.positions, device=device)
    targets = tokens[sample.answer_start:]
    with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
        logits = answer_logits(model, tokens[None, :-1], positions, scaling)
    logprobs = F.log_softmax(logits[0].float(), -1)
    best = logprobs.argmax(-1)
    gold = logprobs.gather(-1, targets[:, None])[:, 0]
    hits = best == targets
    return {"correct": bool(hits.all()), "token_accuracy": hits.float().mean().item(),
            "logprob": gold.mean().item(), "predicted": best.tolist()}


# -- reports --------------------------------------------------------------------------------------


def summarize(records, stage_length=None, gate=0.9):
    """Accuracy per (task, length), NIAH-single accuracy per (depth, length) and the gate."""
    def mean(values):
        return sum(values) / len(values) if values else float("nan")

    ok = [r for r in records if "error" not in r]
    lengths = sorted({r["length"] for r in records})
    tasks = [t for t in TASKS if any(r["task"] == t for r in records)]
    accuracy, depth, speed = {}, {}, {}
    for task in tasks:
        for length in lengths:
            rows = [r for r in ok if r["task"] == task and r["length"] == length]
            if rows:
                accuracy.setdefault(task, {})[length] = {
                    "accuracy": mean([r["correct"] for r in rows]), "n": len(rows),
                    "token_accuracy": mean([r["token_accuracy"] for r in rows]),
                    "logprob": mean([r["logprob"] for r in rows])}
    for length in lengths:
        for d in DEPTHS:
            rows = [r for r in ok if r["task"] == "niah_single" and r["length"] == length and r["depth"] == d]
            if rows:
                depth.setdefault(d, {})[length] = mean([r["correct"] for r in rows])
        times = sorted(r["seconds"] for r in ok if r["length"] == length)
        if times:
            speed[length] = {"median_s": times[len(times) // 2], "tokens_per_s": length / times[len(times) // 2]}
    gates = {}
    for length in lengths:
        if stage_length is not None and length > stage_length:
            continue
        rows = [r for r in ok if r["task"] in NIAH_GATE_TASKS and r["length"] == length]
        errors = sum(1 for r in records if r["task"] in NIAH_GATE_TASKS and r["length"] == length and "error" in r)
        value = mean([r["correct"] for r in rows]) if rows else float("nan")
        gates[length] = {"niah": value, "n": len(rows), "errors": errors,
                         "pass": bool(rows) and not errors and value >= gate}
    return {"accuracy": accuracy, "niah_depth": depth, "speed": speed, "gate": gates,
            "gate_pass": bool(gates) and all(g["pass"] for g in gates.values()),
            "errors": len(records) - len(ok), "stage_length": stage_length, "gate_threshold": gate}


def _k(length):
    return f"{length // 1024}k" if length % 1024 == 0 else str(length)


def markdown(summary, title="Long-context eval"):
    lengths = sorted({length for row in summary["accuracy"].values() for length in row})
    lines = [f"# {title}", "", "Accuracy (teacher-forced exact match; n per cell in parentheses)", "",
             "| task | " + " | ".join(_k(n) for n in lengths) + " |", "|---|" + "---|" * len(lengths)]
    for task, row in summary["accuracy"].items():
        cells = [f"{row[n]['accuracy']:.1%} ({row[n]['n']})" if n in row else "-" for n in lengths]
        lines.append(f"| {task} | " + " | ".join(cells) + " |")
    if summary["niah_depth"]:
        lines += ["", "niah_single accuracy by needle depth", "",
                  "| depth | " + " | ".join(_k(n) for n in lengths) + " |", "|---|" + "---|" * len(lengths)]
        for d, row in sorted(summary["niah_depth"].items()):
            lines.append(f"| {d}% | " + " | ".join(f"{row[n]:.0%}" if n in row else "-" for n in lengths) + " |")
    if summary["speed"]:
        lines += ["", "| length | median forward s | tokens/s/GPU |", "|---|---|---|"]
        lines += [f"| {_k(n)} | {s['median_s']:.2f} | {s['tokens_per_s']:,.0f} |" for n, s in summary["speed"].items()]
    stage = summary["stage_length"]
    lines += ["", f"Gate: NIAH (single+multikey) >= {summary['gate_threshold']:.0%} at every length"
              f" <= {_k(stage) if stage else 'evaluated'}"]
    for length, g in summary["gate"].items():
        lines.append(f"- {_k(length)}: {g['niah']:.1%} (n={g['n']}, errors={g['errors']}) "
                     f"{'PASS' if g['pass'] else 'FAIL'}")
    lines.append(f"- overall: {'PASS' if summary['gate_pass'] else 'FAIL'}")
    if summary["errors"]:
        lines.append(f"\n{summary['errors']} samples failed to run (see samples.jsonl)")
    return "\n".join(lines) + "\n"


# -- driver ---------------------------------------------------------------------------------------


def work_items(tasks, lengths, samples, depth_repeats):
    """(length, task, index), shortest length first; rank r takes items r, r + W, ..."""
    return [(length, task, i) for length in sorted(lengths) for task in tasks
            for i in range(sample_count(task, samples, depth_repeats))]


def run(model, items, tok, haystack, *, seed, depth_repeats, scaling, log=None, keep_predictions=True):
    records = []
    for length, task, index in items:
        sample = make_sample(task, length, index, tok, haystack, seed=seed, depth_repeats=depth_repeats)
        record = {"task": task, "length": length, "index": index, "depth": sample.depth,
                  "answer": sample.answer, "answer_tokens": len(sample.answer_tokens), **sample.meta}
        device = model.embedding.weight.device
        try:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            result = score(model, sample, scaling)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            record |= result | {"seconds": time.perf_counter() - start}
            record["predicted"] = tok.decode(result["predicted"]) if keep_predictions else None
        except torch.OutOfMemoryError as error:  # record and continue with the next sample
            record["error"] = f"OOM: {error}".splitlines()[0]
            torch.cuda.empty_cache()
        records.append(record)
        if log is not None:
            log(record)
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ckpt", required=True, help="DCP step dir (full or weights), torch file or HF export")
    parser.add_argument("--config", help="model config JSON (default: config.json next to the checkpoint)")
    parser.add_argument("--lengths", default=",".join(map(str, LENGTHS)))
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--samples", type=int, default=32, help="samples per task per length (not niah_single)")
    parser.add_argument("--depth-repeats", type=int, default=3, help="niah_single samples per depth (11 depths)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", help="output dir (default <run>/eval/long_context/<step>)")
    parser.add_argument("--haystack", default="/data/users/shubham/ohara-ar/data/val.json",
                        help="manifest JSON, shard dir, .bin, or 'none' (synthetic)")
    parser.add_argument("--haystack-sources", help="comma list of manifest sources to draw from (default all)")
    parser.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--backend", default="auto", choices=["auto", "torch"], help="Config.backend")
    parser.add_argument("--attention-backend", help="override Config.attention_backend")
    parser.add_argument("--topk", type=int, help="override the selecting layers' top-k (e.g. 1024)")
    parser.add_argument("--yarn", default="run", help="run (as trained) | none | factor[:original_length]")
    parser.add_argument("--stage-length", type=int, help="gate only lengths <= this (default: all)")
    parser.add_argument("--gate", type=float, default=0.9)
    args = parser.parse_args(argv)

    import torch.distributed as dist

    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:  # results are gathered over gloo: the eval itself needs no collectives
        dist.init_process_group("gloo", timeout=timedelta(hours=4))
    rank, world = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    ckpt = Path(args.ckpt)
    out = Path(args.out) if args.out else ckpt.parent.parent / "eval" / "long_context" / ckpt.name
    lengths = [int(n) for n in args.lengths.split(",")]
    tasks = [t for t in args.tasks.split(",") if t]
    if unknown := set(tasks) - set(TASKS):
        raise SystemExit(f"unknown tasks {sorted(unknown)}; choose from {TASKS}")

    def say(*parts):
        print(f"[rank {rank}]", *parts, flush=True)

    tokenizer_path = ckpt if (ckpt / "tokenizer.json").exists() else args.tokenizer
    tok = HFTokenizer.load(tokenizer_path)
    sources = set(args.haystack_sources.split(",")) if args.haystack_sources else None
    haystack = make_haystack(args.haystack, tok, sources)
    items = work_items(tasks, lengths, args.samples, args.depth_repeats)
    mine = items[rank::world]
    say(f"{len(items)} samples over {world} ranks, {len(mine)} here; haystack {haystack.name}")

    started = time.time()
    model, run_config = load_model(ckpt, config=args.config, device=device, backend=args.backend,
                                   attention_backend=args.attention_backend, topk=args.topk)
    scaling = resolve_scaling(args.yarn, run_config, ckpt)
    say(f"loaded {ckpt} in {time.time() - started:.0f}s; yarn={scaling}; "
        f"backend={model.config.backend}/{model.config.attention_backend}")

    out.mkdir(parents=True, exist_ok=True)
    partial = (out / f"rank{rank}.jsonl").open("w")

    def log(record):
        partial.write(json.dumps(record) + "\n")
        partial.flush()
        status = record.get("error") or ("ok" if record["correct"] else f"miss ({record['predicted']!r})")
        say(f"{record['task']} {_k(record['length'])} #{record['index']}: {status} "
            f"{record.get('seconds', 0):.2f}s")

    records = run(model, mine, tok, haystack, seed=args.seed, depth_repeats=args.depth_repeats,
                  scaling=scaling, log=log)
    partial.close()
    if distributed:
        gathered = [None] * world
        dist.all_gather_object(gathered, records)
        records = [r for part in gathered for r in part]
    if rank == 0:
        records.sort(key=lambda r: (r["length"], TASKS.index(r["task"]), r["index"]))
        summary = summarize(records, args.stage_length, args.gate)
        settings = vars(args) | {
            "world": world, "yarn_resolved": asdict(scaling) if scaling else None, "wall_s": time.time() - started}
        with (out / "samples.jsonl").open("w") as f:
            for record in records:
                f.write(json.dumps(record) + "\n")
        (out / "results.json").write_text(json.dumps({"settings": settings, "summary": summary}, indent=2,
                                                     default=str) + "\n")
        text = markdown(summary, f"Long-context eval: {ckpt}")
        (out / "summary.md").write_text(text)
        print(text, flush=True)
        print(f"wrote {out}", flush=True)
        for r in range(world):
            (out / f"rank{r}.jsonl").unlink(missing_ok=True)
    if distributed:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
