"""Batched generation engine and OpenAI-compatible HTTP server for ``HybridCED`` checkpoints.

    engine = Engine.from_checkpoint("runs/stage1/ckpt/step_00029669", device="cuda:0")
    gens = engine.generate([ids], max_new_tokens=256)                  # list[Generation]
    replies = engine.chat([[{"role": "user", "content": "hi"}]], reasoning="off", max_new_tokens=64)
    scores = engine.loglikelihood([(context_ids, continuation_ids)])  # [(sum logprob, greedy)]

    python -m ohara.serve --ckpt PATH --port 8000 [--device cuda:0] [--max-batch 64]

One engine loop thread owns the GPU: requests from ``generate`` / ``chat`` and from concurrent
HTTP handlers go into one queue and are served by continuous batching over ``max_batch`` cache
rows (``ohara.models.hybrid.decode``): a free row takes the next request (its prompt prefilled
in chunks), every step decodes one token for all running rows, a finished row is refilled.
Sampling is greedy at temperature 0, else temperature + top-p with a per-request CUDA/CPU
generator seeded from ``seed`` (request ``i`` of a ``generate`` call uses ``seed + i``), so
results do not depend on what else is batched (up to batch-dependent BF16 rounding).

Budget forcing (``max_thinking_tokens``): once that many tokens were generated inside an open
``<think>`` (no ``</think>`` yet), ``qwen3_chat.BUDGET_PHRASE`` (which closes the think block) is
appended to the output and generation continues; the phrase counts as completion tokens.

Checkpoints: an HF export folder (``config.json`` + safetensors), a trainer step directory (DCP,
full or weights-only, with ``config.json`` in it or up to two levels above, or the HF state-repo
layout ``<step>/state`` + ``<step>/run/ckpt_config.json``), or a run directory (its newest
``ckpt/step_*``). The config's ``eos_token_id`` is kept (stage 1 trained its n-gram hashes with
50256, docs/OHARA.md §8.7). The HTTP server is stdlib ``ThreadingHTTPServer``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import threading
import time
import uuid
from concurrent.futures import Future
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
import torch.nn.functional as F

from ohara import qwen3_chat
from ohara.models.hybrid.decode import Decoder

DEFAULT_TOKENIZER = "Qwen/Qwen3-0.6B"


@dataclass
class Generation:
    token_ids: list[int]  # generated tokens without the final stop token (forced phrases included)
    text: str  # decoded ``token_ids``, cut before the first stop string
    finish_reason: str  # "stop" | "length"
    prompt_tokens: int
    completion_tokens: int  # tokens generated, the stop token included
    # Extension: with ``logprobs=k`` in ``generate``, per generated token (incl. the stop token)
    # (token id, its log-probability, [(top id, logprob)] * k) under the sampling distribution's
    # source logits (temperature 1, no top-p).
    logprobs: list | None = None


# Loop guard: every LOOP_CHECK_EVERY tokens, stop a request whose tail is one n-gram of period <= LOOP_MAX_PERIOD
# repeated LOOP_REPEATS times.
LOOP_CHECK_EVERY, LOOP_MAX_PERIOD, LOOP_REPEATS = 32, 128, 4


@dataclass
class _Request:
    prompt: list[int]
    max_new_tokens: int
    temperature: float
    top_p: float
    stop_ids: frozenset
    stop_strings: list
    seed: int
    max_thinking_tokens: int | None
    logprobs: int
    future: Future = field(default_factory=Future)
    row: int = -1
    generated: list = field(default_factory=list)
    feed: list = field(default_factory=list)  # tokens to run before sampling the next one
    thinking: bool = False
    think_count: int = 0
    forced: bool = False
    generator: torch.Generator | None = None
    token_logprobs: list = field(default_factory=list)
    finish: str | None = None
    presence_penalty: float = 0.0  # OpenAI semantics: logit -= p for every token already generated
    repetition_penalty: float = 1.0  # CTRL/HF semantics on generated tokens: logit / r if > 0 else logit * r
    loop_guard: bool = False  # stop (finish "length") once the tail is one n-gram repeated LOOP_REPEATS times


# -- checkpoint loading -----------------------------------------------------------------------


def _newest_step(run):
    steps = sorted(p for p in (Path(run) / "ckpt").glob("step_*") if (p / ".metadata").exists()
                   or (p / "state" / ".metadata").exists())
    if not steps:
        raise FileNotFoundError(f"no checkpoint under {run}/ckpt")
    return steps[-1]


def resolve_checkpoint(path):
    """(kind, weights location, config.json path) for an export, step or run directory."""
    path = Path(path)
    if (path / "config.json").exists() and any((path / n).exists() for n in
                                               ("model.safetensors", "model.safetensors.index.json")):
        return "export", path, path / "config.json"
    if (path / "state" / ".metadata").exists():  # HF state-repo layout: <step>/{state,run}
        for candidate in (path / "run" / "ckpt_config.json", path / "run" / "config.json", path / "config.json"):
            if candidate.exists():
                return "dcp", path / "state", candidate
        raise FileNotFoundError(f"no config next to {path}/state")
    if (path / ".metadata").exists():
        for directory in (path, path.parent, path.parent.parent):
            if (directory / "config.json").exists():
                return "dcp", path, directory / "config.json"
        raise FileNotFoundError(f"no config.json next to {path}")
    if (path / "ckpt").is_dir():
        return resolve_checkpoint(_newest_step(path))
    raise FileNotFoundError(f"{path} is not an export, checkpoint step or run directory")


def _read_dcp(path, names, device, dtype, group_bytes=4 << 30):
    """Model tensors ``names`` (meta reference tensors) from a DCP directory, read in groups into
    host memory and moved to ``device`` in ``dtype`` (``router_bias`` stays FP32)."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint import FileSystemReader

    from ohara.pretrain.export import KEEP_FP32, TRANSIENT, _strip, convert_experts

    stored = FileSystemReader(str(path)).read_metadata().state_dict_metadata
    found = {_strip(fqn[len("model."):]): (fqn, meta) for fqn, meta in stored.items()
             if fqn.startswith("model.") and hasattr(meta, "size")}
    layout = "w13" if any(name.endswith(".w13") for name in found) else "split"
    expected = convert_experts(dict(names), layout)
    state, group, size = {}, {}, 0

    def flush():
        nonlocal group, size
        if group:
            dcp.load({fqn: tensor for fqn, (_, tensor) in group.items()}, checkpoint_id=str(path), no_dist=True)
            for name, tensor in group.values():
                keep = name.endswith(KEEP_FP32) or not tensor.is_floating_point()
                state[name] = tensor.to(device=device, dtype=None if keep else dtype)
        group, size = {}, 0

    for name, reference in expected.items():
        if name not in found:
            if name.endswith(TRANSIENT):
                continue
            raise KeyError(f"{path} lacks model tensor {name}")
        fqn, meta = found[name]
        if tuple(meta.size) != tuple(reference.shape):
            raise ValueError(f"{name}: checkpoint shape {tuple(meta.size)} != model {tuple(reference.shape)}")
        tensor = torch.empty(meta.size, dtype=meta.properties.dtype)
        group[fqn] = (name, tensor)
        size += tensor.numel() * tensor.element_size()
        if size >= group_bytes:
            flush()
    flush()
    return state


def _expert_layout(device):
    """"w13" where quack's grouped GEMMs read it as stored; else "split" (pre-Hopper bmm path)."""
    if device.type != "cuda":
        return "split"
    from ohara.kernels import moe

    return "w13" if moe.quack_available(device) else "split"


def load_model(path, *, device="cuda:0", dtype=torch.bfloat16, eos_token_id=None, topk=None):
    """(model, config dict, weights location) for ``resolve_checkpoint(path)``, in eval mode."""
    from safetensors.torch import load_file

    from ohara.models.hybrid import HybridCED
    from ohara.pretrain.export import KEEP_FP32, config_from_dict

    device = torch.device(device)
    kind, weights, config_path = resolve_checkpoint(path)
    values = json.loads(Path(config_path).read_text())
    overrides = {"expert_layout": _expert_layout(device), "mtp_steps": 0}
    if eos_token_id is not None:
        overrides["eos_token_id"] = int(eos_token_id)
    if topk:
        overrides["topk"] = int(topk)
    trainer = Path(weights) / "trainer.json"
    if trainer.exists():
        context = json.loads(trainer.read_text()).get("config", {}).get("context") or {}
        if context.get("yarn_factor", 0) > 0:
            raise NotImplementedError(f"{path} trained with YaRN (factor {context['yarn_factor']}); "
                                      "decoding implements the stage-1 RoPE only")
    cfg = config_from_dict(values | overrides)
    with torch.device("meta"):
        model = HybridCED(cfg)
    names = {k: v for k, v in model.state_dict().items() if not k.startswith("mtp.")}
    if kind == "export":
        index = weights / "model.safetensors.index.json"
        files = (sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists()
                 else ["model.safetensors"])
        state = {}
        for name in files:
            for key, value in load_file(weights / name).items():
                if key.startswith("mtp."):
                    continue
                keep = key.endswith(KEEP_FP32) or not value.is_floating_point()
                state[key] = value.to(device=device, dtype=None if keep else dtype)
    else:
        state = _read_dcp(weights, names, device, dtype)
    model.load_state_dict(state, strict=False, assign=True)
    missing = [k for k in names if k not in state and not k.endswith(("expert_counts",))]
    stale = [k for k, v in model.state_dict().items() if v.is_meta and not k.endswith("expert_counts")]
    if stale:
        raise KeyError(f"checkpoint lacks {len(stale)} tensors, e.g. {stale[:3]} (missing {missing[:3]})")
    for module in model.modules():  # transient MoE statistics are not saved
        if "expert_counts" in module._buffers:
            module.expert_counts = torch.zeros(module.num_experts, dtype=torch.long, device=device)
            module.qb_samples = torch.empty(0, module.num_experts, device=device)
    model = model.to(device).eval()
    _fuse_gate_up(model, device)
    return model, values, weights


def _fuse_gate_up(model, device):
    """Hopper+ without quack: one fused gate/up copy per layer instead of a concat per call."""
    from ohara.kernels import moe
    from ohara.models.qwen38.model import Experts
    from ohara.modules.moe_grouped import _pre_hopper

    if device.type != "cuda" or moe.quack_available(device) or _pre_hopper(device.index or 0):
        return
    for module in model.modules():
        if isinstance(module, Experts) and module.expert_layout == "split":
            module.gate_up_cache = moe.gate_up_cache(module.w_gate, module.w_up)


def load_tokenizer(path=None):
    from transformers import AutoTokenizer

    if path is not None and (Path(path) / "tokenizer_config.json").exists():
        return AutoTokenizer.from_pretrained(str(path))
    return AutoTokenizer.from_pretrained(DEFAULT_TOKENIZER)


# -- engine ---------------------------------------------------------------------------------


def _bucket(n, cap, floor=1):
    size = floor
    while size < n:
        size *= 2
    return min(size, cap)


class Engine:
    """Continuous-batching generation over a ``Decoder`` cache; thread-safe."""

    def __init__(self, model, tokenizer, *, device=None, dtype=torch.bfloat16, max_batch=64, max_seq_len=40960,
                 prefill_chunk=8192, cuda_graphs=True, loglikelihood_tokens=32768, name="ohara"):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.device = torch.device(device) if device is not None else model.embedding.weight.device
        self.dtype = dtype
        self.autocast = self.device.type == "cuda"
        self.max_batch, self.max_seq_len = int(max_batch), int(max_seq_len)
        self.prefill_chunk = int(prefill_chunk)
        self.loglikelihood_tokens = int(loglikelihood_tokens)
        self.name = name
        self.decoder = Decoder(model)
        self.vocab = model.config.vocab_size
        with torch.no_grad():
            activation = dtype if self.autocast else model.embedding.weight.dtype
            self.activation_dtype = activation
            self.cache = self.decoder.new_cache(self.max_batch, self.max_seq_len, device=self.device, dtype=activation)
        self.cuda_graphs = bool(cuda_graphs) and self.device.type == "cuda"
        self._graphs = {}
        self._graph_pool = None
        self._tokens = torch.zeros(self.max_batch, dtype=torch.long, device=self.device)
        self._active = torch.zeros(self.max_batch, dtype=torch.bool, device=self.device)
        self._rows: list[_Request | None] = [None] * self.max_batch
        self._lengths = [0] * self.max_batch
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._waiting: list[_Request] = []
        self._gpu = threading.Lock()
        self._wake = threading.Event()
        self._closed = False
        self._thread = None
        self._phrase = tokenizer.encode(qwen3_chat.BUDGET_PHRASE, add_special_tokens=False)
        # Anti-repetition defaults for requests that do not set them (env, so data-parallel eval workers inherit
        # them): OHARA_SERVE_PRESENCE_PENALTY, OHARA_SERVE_REPETITION_PENALTY, OHARA_SERVE_LOOP_GUARD=1.
        self.default_presence_penalty = float(os.environ.get("OHARA_SERVE_PRESENCE_PENALTY", 0) or 0)
        self.default_repetition_penalty = float(os.environ.get("OHARA_SERVE_REPETITION_PENALTY", 1) or 1)
        self.default_loop_guard = os.environ.get("OHARA_SERVE_LOOP_GUARD", "0") == "1"
        self.stats = {"decode_steps": 0, "decode_tokens": 0, "prefill_tokens": 0}

    @classmethod
    def from_checkpoint(cls, path, device="cuda:0", dtype=torch.bfloat16, max_batch=64, max_seq_len=40960, *,
                        tokenizer=None, eos_token_id=None, topk=None, **kwargs):
        model, _, weights = load_model(path, device=device, dtype=dtype, eos_token_id=eos_token_id, topk=topk)
        if tokenizer is None or isinstance(tokenizer, (str, Path)):
            tokenizer = load_tokenizer(tokenizer or (weights if (Path(weights) / "tokenizer_config.json").exists()
                                                     else None))
        return cls(model, tokenizer, device=device, dtype=dtype, max_batch=max_batch, max_seq_len=max_seq_len,
                   name=kwargs.pop("name", Path(path).name), **kwargs)

    # -- public API ------------------------------------------------------------------------------

    def generate(self, prompts, *, max_new_tokens, temperature=0.0, top_p=1.0, stop_ids=qwen3_chat.STOP_IDS,
                 stop_strings=None, seed=0, max_thinking_tokens=None, logprobs=0, presence_penalty=None,
                 repetition_penalty=None, loop_guard=None) -> list[Generation]:
        """Generate for every prompt (token id lists); blocks until all are done. ``seed`` may also
        be a list (one per prompt). Raises ValueError for empty or too long prompts. The penalties and
        ``loop_guard`` default to the engine's (``OHARA_SERVE_*`` env; off unless set)."""
        futures = self.submit(prompts, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p,
                              stop_ids=stop_ids, stop_strings=stop_strings, seed=seed,
                              max_thinking_tokens=max_thinking_tokens, logprobs=logprobs,
                              presence_penalty=presence_penalty, repetition_penalty=repetition_penalty,
                              loop_guard=loop_guard)
        return [f.result() for f in futures]

    def submit(self, prompts, *, max_new_tokens, temperature=0.0, top_p=1.0, stop_ids=qwen3_chat.STOP_IDS,
               stop_strings=None, seed=0, max_thinking_tokens=None, logprobs=0, presence_penalty=None,
               repetition_penalty=None, loop_guard=None) -> list[Future]:
        """``generate`` without waiting: one ``Future[Generation]`` per prompt."""
        seeds = list(seed) if isinstance(seed, (list, tuple)) else [int(seed) + i for i in range(len(prompts))]
        requests = []
        for prompt, request_seed in zip(prompts, seeds):
            prompt = [int(t) for t in prompt]
            if not prompt:
                raise ValueError("empty prompt")
            if len(prompt) >= self.max_seq_len:
                raise ValueError(f"prompt has {len(prompt)} tokens; the engine holds {self.max_seq_len}")
            requests.append(_Request(prompt=prompt, max_new_tokens=int(max_new_tokens), temperature=float(temperature),
                                     top_p=float(top_p), stop_ids=frozenset(int(t) for t in (stop_ids or ())),
                                     stop_strings=[s for s in (stop_strings or []) if s], seed=int(request_seed),
                                     max_thinking_tokens=max_thinking_tokens, logprobs=int(logprobs or 0),
                                     presence_penalty=float(self.default_presence_penalty if presence_penalty is None
                                                            else presence_penalty),
                                     repetition_penalty=float(self.default_repetition_penalty
                                                              if repetition_penalty is None else repetition_penalty),
                                     loop_guard=bool(self.default_loop_guard if loop_guard is None else loop_guard)))
        for request in requests:
            request.future.request = request  # live streaming reads request.generated (chat_stream)
            if request.max_new_tokens <= 0:
                request.future.set_result(Generation([], "", "length", len(request.prompt), 0,
                                                     [] if request.logprobs else None))
            else:
                self._queue.put(request)
        self._ensure_thread()
        self._wake.set()
        return [r.future for r in requests]

    def chat(self, conversations, *, tools=None, reasoning=None, **generate_kwargs) -> list[dict]:
        """``qwen3_chat.parse_assistant`` of each reply plus ``usage``, ``finish_reason`` ("stop",
        "length" or "tool_calls") and the raw ``text``. ``tools``: one list for every conversation
        or a list of per-conversation lists."""
        per_conversation = isinstance(tools, (list, tuple)) and tools and isinstance(tools[0], (list, tuple))
        tool_lists = list(tools) if per_conversation else [tools] * len(conversations)
        prompts = [self.tokenizer.encode(qwen3_chat.generation_prompt(c, t or None, reasoning=reasoning),
                                         add_special_tokens=False) for c, t in zip(conversations, tool_lists)]
        return [self.reply(g) for g in self.generate(prompts, **generate_kwargs)]

    @staticmethod
    def reply(generation: Generation) -> dict:
        """The ``chat`` result dict for one ``Generation`` of a chat prompt."""
        parsed = qwen3_chat.parse_assistant(generation.text)
        ids = generation.token_ids
        if qwen3_chat.THINK_END in ids:
            reasoning_tokens = ids.index(qwen3_chat.THINK_END) + 1
        elif qwen3_chat.THINK in ids:
            reasoning_tokens = generation.completion_tokens
        else:
            reasoning_tokens = 0
        finish = generation.finish_reason
        if parsed.get("tool_calls") and finish == "stop":
            finish = "tool_calls"
        return {**parsed, "usage": {"prompt_tokens": generation.prompt_tokens,
                                    "completion_tokens": generation.completion_tokens,
                                    "reasoning_tokens": reasoning_tokens},
                "finish_reason": finish, "text": generation.text}

    def loglikelihood(self, requests) -> list[tuple[float, bool]]:
        """(sum log p(continuation | context), whether greedy decoding reproduces it) per
        (context ids, continuation ids); contexts longer than the engine are left-truncated."""
        items = []
        for i, (context, continuation) in enumerate(requests):
            context, continuation = [int(t) for t in context], [int(t) for t in continuation]
            if not context or not continuation:
                raise ValueError("loglikelihood needs a nonempty context and continuation")
            full = (context + continuation)[-self.max_seq_len:]
            items.append((i, full, len(continuation)))
        results = [None] * len(items)
        for batch in self._length_batches(items):
            rows = [full for _, full, _ in batch]
            targets = [list(range(len(full) - n - 1, len(full) - 1)) for _, full, n in batch]
            scored = self._score_rows(rows, targets, top=0)
            for (i, _, _), (logprobs, greedy, _) in zip(batch, scored):
                results[i] = (float(sum(logprobs)), all(greedy))
        return results

    def prompt_logprobs(self, prompt, top=1):
        """Per prompt token after the first: (log p(token | prefix), [(top id, logprob)] * top)."""
        prompt = [int(t) for t in prompt][-self.max_seq_len:]
        if len(prompt) < 2:
            return []
        logprobs, _, tops = self._score_rows([prompt], [list(range(len(prompt) - 1))], top=top)[0]
        return list(zip(logprobs, tops))

    def close(self):
        self._closed = True
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=10)

    # -- scoring (no generation) ------------------------------------------------------------------

    def _length_batches(self, items):
        order = sorted(items, key=lambda item: -len(item[1]))
        batch, width = [], 0
        for item in order:
            width = max(width, len(item[1]))
            if batch and ((len(batch) + 1) * width > self.loglikelihood_tokens or len(batch) >= self.max_batch):
                yield batch
                batch, width = [], len(item[1])
            batch.append(item)
        if batch:
            yield batch

    def _score_rows(self, rows, positions, top=0):
        """For each row (token ids) and its predicting positions p: log p(row[p + 1] | row[:p + 1]),
        whether it is the argmax, and the ``top`` best (id, logprob)."""
        width = max(len(r) for r in rows)
        eos = self.model.config.eos_token_id
        tokens = torch.tensor([r + [eos] * (width - len(r)) for r in rows], device=self.device)
        out = []
        with self._gpu, torch.no_grad(), self._autocast():
            cache = self.decoder.new_cache(len(rows), width, device=self.device, dtype=self.activation_dtype)
            if self.decoder.document_mask:  # rows restart at their own eos: one row at a time
                hidden = torch.cat([torch.cat([self.decoder.prefill(cache, tokens[b:b + 1, s:s + self.prefill_chunk],
                                                                    row=b, start=None)
                                               for s in range(0, width, self.prefill_chunk)], 1)
                                    for b in range(len(rows))])
            else:
                hidden = torch.cat([self.decoder.prefill(cache, tokens[:, s:s + self.prefill_chunk], start=s)
                                    for s in range(0, width, self.prefill_chunk)], 1)
            del cache
            for b, (row, where) in enumerate(zip(rows, positions)):
                index = torch.tensor(where, device=self.device)
                target = torch.tensor([row[p + 1] for p in where], device=self.device)
                logprobs, greedy, tops = [], [], []
                for chunk, goal in zip(index.split(4096), target.split(4096)):
                    scores = F.log_softmax(self.decoder.logits(hidden[b, chunk]).float(), -1)
                    logprobs += scores.gather(-1, goal[:, None])[:, 0].tolist()
                    greedy += (scores.argmax(-1) == goal).tolist()
                    if top:
                        values, ids = scores.topk(top, -1)
                        tops += [list(zip(i, v)) for i, v in zip(ids.tolist(), values.tolist())]
                out.append((logprobs, greedy, tops))
        return out

    def _autocast(self):
        return torch.autocast(self.device.type, self.dtype, enabled=self.autocast)

    # -- engine loop ------------------------------------------------------------------------------

    def _ensure_thread(self):
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._loop, name="ohara-engine", daemon=True)
            self._thread.start()

    def _loop(self):
        # The current CUDA device is per thread and defaults to cuda:0: Triton kernels launch on it,
        # so an engine on cuda:N must select its device in this thread (INCIDENTS E5).
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        while not self._closed:
            while True:
                try:
                    self._waiting.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            running = [r for r in self._rows if r is not None]
            if not running and not self._waiting:
                self._wake.wait(timeout=0.5)
                self._wake.clear()
                continue
            try:
                with self._gpu, torch.no_grad(), self._autocast():
                    self._admit()
                    self._step()
            except Exception as error:  # noqa: BLE001 - fail the affected requests, keep serving
                for i, request in enumerate(self._rows):
                    if request is not None:
                        self._release(i)
                        if not request.future.done():
                            request.future.set_exception(error)
                for request in self._waiting:
                    if not request.future.done():
                        request.future.set_exception(error)
                self._waiting = []

    def _admit(self):
        """Move waiting requests into free rows (lowest first) and prefill their prompts."""
        while self._waiting and None in self._rows:
            request = self._waiting.pop(0)
            row = self._rows.index(None)
            self._rows[row] = request
            request.row = row
            if request.temperature > 0:
                request.generator = torch.Generator(device=self.device).manual_seed(request.seed)
            last = request.prompt
            # Thinking already open in the prompt (a prefilled "<think>")?
            if qwen3_chat.THINK in last:
                opened = len(last) - 1 - last[::-1].index(qwen3_chat.THINK)
                closed = (len(last) - 1 - last[::-1].index(qwen3_chat.THINK_END)
                          if qwen3_chat.THINK_END in last else -1)
                request.thinking = opened > closed
            self.cache.reset(row)
            self._lengths[row] = 0
            logits = self._feed(row, request.prompt)
            self._accept([request], logits)

    def _feed(self, row, tokens):
        """Prefill ``tokens`` into ``row`` in chunks; returns the last position's FP32 logits (1, V)."""
        hidden = None
        for start in range(0, len(tokens), self.prefill_chunk):
            chunk = torch.tensor([tokens[start:start + self.prefill_chunk]], device=self.device)
            hidden = self.decoder.prefill(self.cache, chunk, row=row, start=self._lengths[row])
            self._lengths[row] = self.decoder.advance(self._lengths[row], tokens[start:start + self.prefill_chunk])
        self.stats["prefill_tokens"] += len(tokens)
        return self.decoder.logits(hidden[:, -1]).float()

    def _step(self):
        """One decode step for every running row with a single token to feed; multi-token feeds
        (forced budget phrases) are prefilled."""
        for i, request in enumerate(self._rows):
            if request is not None and len(request.feed) > 1:
                logits = self._feed(i, request.feed)
                request.feed = []
                self._accept([request], logits)
        running = [i for i, r in enumerate(self._rows) if r is not None and len(r.feed) == 1]
        if not running:
            return
        batch = _bucket(max(running) + 1, self.max_batch)
        keys = _bucket(max(self._lengths[i] for i in running) + 1, self.max_seq_len, floor=1024)
        tokens = [0] * batch
        active = [False] * batch
        for i in running:
            tokens[i], active[i] = self._rows[i].feed[0], True
        self._tokens[:batch].copy_(torch.tensor(tokens), non_blocking=True)
        self._active[:batch].copy_(torch.tensor(active), non_blocking=True)
        logits = self._decode(batch, keys)
        for i in running:
            self._lengths[i] = self.decoder.advance(self._lengths[i], self._rows[i].feed)
            self._rows[i].feed = []
        self.stats["decode_steps"] += 1
        self.stats["decode_tokens"] += len(running)
        index = torch.tensor(running, device=self.device)
        self._accept([self._rows[i] for i in running], logits.index_select(0, index).float())

    def _decode(self, batch, keys):
        """Logits (batch, V) of one decode step over rows 0..batch-1 (CUDA graph when enabled)."""
        def step():
            hidden = self.decoder.decode(self.cache, self._tokens[:batch], self._active[:batch], max_keys=keys)
            return self.decoder.logits(hidden)

        if not self.cuda_graphs:
            return step()
        graph = self._graphs.get((batch, keys))
        if graph is None:
            graph = self._capture(step, batch)
            self._graphs[(batch, keys)] = graph
        graph[0].replay()
        return graph[1]

    def _capture(self, step, batch):
        # Warm up with every row inactive (no side effects), then capture.
        tokens, active = self._tokens[:batch].clone(), self._active[:batch].clone()
        self._active[:batch] = False
        stream = torch.cuda.Stream(self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                step()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        if self._graph_pool is None:
            self._graph_pool = torch.cuda.graph_pool_handle()
        with torch.cuda.graph(graph, pool=self._graph_pool):
            output = step()
        self._tokens[:batch], self._active[:batch] = tokens, active
        return graph, output

    def _sample(self, requests, logits):
        """Next token per request from FP32 logits (n, V)."""
        logits = self._penalize(requests, logits)
        greedy = logits.argmax(-1)
        sampled = [k for k, r in enumerate(requests) if r.temperature > 0]
        if not sampled:
            return greedy.tolist()
        index = torch.tensor(sampled, device=logits.device)
        temperature = torch.tensor([requests[k].temperature for k in sampled], device=logits.device)
        scores = logits.index_select(0, index) / temperature[:, None]
        top_p = [requests[k].top_p for k in sampled]
        if any(p < 1 for p in top_p):
            sorted_scores, order = scores.sort(-1, descending=True)
            probabilities = sorted_scores.softmax(-1)
            limit = torch.tensor(top_p, device=logits.device)[:, None]
            drop = probabilities.cumsum(-1) - probabilities >= limit  # keeps at least the best token
            sorted_scores = sorted_scores.masked_fill(drop, -torch.inf)
            scores = torch.full_like(scores, -torch.inf).scatter(-1, order, sorted_scores)
        noise = torch.stack([torch.rand(self.vocab, generator=requests[k].generator, device=logits.device)
                             for k in sampled])
        choice = (scores - torch.log(-torch.log(noise.clamp(1e-20, 1 - 1e-7)))).argmax(-1)
        greedy = greedy.index_copy(0, index, choice)
        return greedy.tolist()

    @staticmethod
    def _penalize(requests, logits):
        """Presence / repetition penalties on each request's generated tokens (prompt excluded, so an
        instruction to repeat text is not penalized). Requests without penalties are untouched."""
        rows = [k for k, r in enumerate(requests) if r.generated and (r.presence_penalty or r.repetition_penalty != 1.0)]
        if not rows:
            return logits
        logits = logits.clone()
        for k in rows:
            r = requests[k]
            seen = torch.tensor(sorted(set(r.generated)), device=logits.device)
            values = logits[k, seen]
            if r.repetition_penalty != 1.0:
                values = torch.where(values > 0, values / r.repetition_penalty, values * r.repetition_penalty)
            if r.presence_penalty:
                values = values - r.presence_penalty
            logits[k, seen] = values
        return logits

    @staticmethod
    def _looping(generated, max_period=LOOP_MAX_PERIOD, repeats=LOOP_REPEATS):
        """The tail of ``generated`` is one n-gram (period <= max_period) repeated ``repeats``+ times."""
        for period in range(1, max_period + 1):
            span = period * repeats
            if len(generated) < span:
                break
            tail = generated[-span:]
            if tail[:period] * repeats == tail:
                return True
        return False

    def _accept(self, requests, logits):
        """Sample, append and check stopping for each request; free finished rows."""
        tokens = self._sample(requests, logits)
        want = [k for k, r in enumerate(requests) if r.logprobs]
        if want:
            scores = F.log_softmax(logits[want], -1)
            chosen = scores.gather(-1, torch.tensor([tokens[k] for k in want], device=logits.device)[:, None])[:, 0]
            values, ids = scores.topk(max(requests[k].logprobs for k in want), -1)
            for j, k in enumerate(want):
                n = requests[k].logprobs
                requests[k].token_logprobs.append((tokens[k], chosen[j].item(),
                                                   list(zip(ids[j, :n].tolist(), values[j, :n].tolist()))))
        for request, token in zip(requests, tokens):
            request.generated.append(token)
            if token in request.stop_ids:
                request.finish = "stop"
            else:
                if token == qwen3_chat.THINK:
                    request.thinking, request.think_count = True, 0
                elif token == qwen3_chat.THINK_END:
                    request.thinking = False
                elif request.thinking:
                    request.think_count += 1
                request.feed = [token]
                if (request.max_thinking_tokens is not None and request.thinking and not request.forced
                        and request.think_count >= request.max_thinking_tokens):
                    request.forced, request.thinking = True, False
                    request.generated += self._phrase
                    request.feed += self._phrase
                if request.stop_strings and self._hit_stop_string(request):
                    request.finish = "stop"
                elif len(request.generated) >= request.max_new_tokens:
                    request.finish = "length"
                elif (request.loop_guard and len(request.generated) % LOOP_CHECK_EVERY == 0
                      and self._looping(request.generated)):
                    request.finish = "length"  # degenerate loop: stop early, still counted as truncated
                elif self._lengths[request.row] + len(request.feed) >= self.max_seq_len:
                    request.finish = "length"
            if request.finish is not None:
                self._complete(request)

    def _hit_stop_string(self, request):
        longest = max(len(s) for s in request.stop_strings)
        tail = self.tokenizer.decode(request.generated[-(longest + 8):])
        return any(s in tail for s in request.stop_strings)

    def _complete(self, request):
        ids = request.generated
        completion = len(ids)
        if request.finish == "stop" and ids and ids[-1] in request.stop_ids:
            ids = ids[:-1]
        text = self.tokenizer.decode(ids)
        if request.stop_strings:
            cut = min((text.find(s) for s in request.stop_strings if s in text), default=-1)
            if cut >= 0:
                text = text[:cut]
        self._release(request.row)
        generation = Generation(token_ids=ids, text=text, finish_reason=request.finish,
                                prompt_tokens=len(request.prompt), completion_tokens=completion,
                                logprobs=request.token_logprobs if request.logprobs else None)
        request.future.set_result(generation)

    def _release(self, row):
        self._rows[row] = None
        self._lengths[row] = 0
        self.cache.lengths[row] = 0


# -- HTTP server ------------------------------------------------------------------------------


EFFORT_ALIASES = {"none": "off", "minimal": "low", "off": "off", "low": "low", "medium": "medium", "high": "high"}


def _text(content):
    """OpenAI message content (a string or a list of parts) as a string."""
    if content is None or isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if isinstance(part, dict))


def _messages(raw):
    messages = []
    for m in raw:
        m = dict(m)
        if "content" in m:
            m["content"] = _text(m["content"]) or ""
        messages.append(m)
    return messages


def _reasoning(body):
    effort = body.get("reasoning") or body.get("reasoning_effort")
    if isinstance(effort, dict):  # {"effort": "high"} (Responses-style)
        effort = effort.get("effort")
    kwargs = body.get("chat_template_kwargs") or {}
    if effort is None and kwargs.get("enable_thinking") is False:
        effort = "off"
    if effort is None:
        return None
    if str(effort).lower() not in EFFORT_ALIASES:
        raise ValueError(f"reasoning must be one of {sorted(EFFORT_ALIASES)}")
    return EFFORT_ALIASES[str(effort).lower()]


def _sampling(body, engine, prompt_len, default_max):
    stop = body.get("stop")
    stop = [stop] if isinstance(stop, str) else list(stop or [])
    max_tokens = body.get("max_completion_tokens", body.get("max_tokens"))
    limit = engine.max_seq_len - prompt_len
    if max_tokens is None:
        max_tokens = limit if default_max is None else default_max
    max_tokens = int(max_tokens)
    seed = body.get("seed")
    seed = int.from_bytes(uuid.uuid4().bytes[:4], "little") if seed is None else int(seed)
    temperature = body.get("temperature")
    return dict(max_new_tokens=max(0, min(max_tokens, limit)),
                temperature=1.0 if temperature is None else float(temperature),
                top_p=float(body.get("top_p", 1.0) if body.get("top_p") is not None else 1.0),
                stop_strings=stop, seed=seed, max_thinking_tokens=body.get("max_thinking_tokens"))


def chat_completion(engine, body):
    messages = _messages(body["messages"])
    tools = body.get("tools") or None
    if body.get("tool_choice") == "none":
        tools = None
    reasoning = _reasoning(body)
    prompt = engine.tokenizer.encode(qwen3_chat.generation_prompt(messages, tools, reasoning=reasoning),
                                     add_special_tokens=False)
    n = int(body.get("n") or 1)
    kwargs = _sampling(body, engine, len(prompt), None)
    seed = kwargs.pop("seed")
    generations = engine.generate([prompt] * n, seed=[seed + i for i in range(n)], **kwargs)
    choices, completion, reasoning_tokens = [], 0, 0
    for i, generation in enumerate(generations):
        reply = Engine.reply(generation)
        message = {"role": "assistant", "content": reply["content"], "reasoning_content": reply["reasoning_content"]}
        if reply["tool_calls"]:
            message["tool_calls"] = reply["tool_calls"]
        choices.append({"index": i, "message": message, "finish_reason": reply["finish_reason"], "logprobs": None})
        completion += generation.completion_tokens
        reasoning_tokens += reply["usage"]["reasoning_tokens"]
    return {"id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion", "created": int(time.time()),
            "model": body.get("model") or engine.name, "choices": choices,
            "usage": {"prompt_tokens": len(prompt), "completion_tokens": completion,
                      "total_tokens": len(prompt) + completion,
                      "completion_tokens_details": {"reasoning_tokens": reasoning_tokens}}}


def chat_stream(engine, body, poll=0.05):
    """Live token streaming for one chat completion (``stream: true``, n=1): yields OpenAI
    ``chat.completion.chunk`` dicts with ``reasoning_content`` / ``content`` deltas as tokens are
    generated, then a final chunk (finish_reason, tool_calls) and a usage chunk."""
    messages = _messages(body["messages"])
    tools = body.get("tools") or None
    if body.get("tool_choice") == "none":
        tools = None
    reasoning = _reasoning(body)
    prompt = engine.tokenizer.encode(qwen3_chat.generation_prompt(messages, tools, reasoning=reasoning),
                                     add_special_tokens=False)
    kwargs = _sampling(body, engine, len(prompt), None)
    seed = kwargs.pop("seed")
    future = engine.submit([prompt], seed=[seed], **kwargs)[0]
    request = getattr(future, "request", None)
    # The prompt ends inside an open <think> block (thinking modes) or after a closed one (off).
    last_think = max((i for i, t in enumerate(prompt) if t == qwen3_chat.THINK), default=-1)
    last_end = max((i for i, t in enumerate(prompt) if t == qwen3_chat.THINK_END), default=-1)
    prompt_thinking = last_think > last_end
    head = {"id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion.chunk", "created": int(time.time()),
            "model": body.get("model") or engine.name}
    sent = {"reasoning_content": "", "content": ""}

    def split(ids):
        ids = [t for t in ids if t not in qwen3_chat.STOP_IDS]
        if qwen3_chat.THINK_END in ids:
            k = ids.index(qwen3_chat.THINK_END)
            think, answer = ids[:k], ids[k + 1:]
        elif prompt_thinking or qwen3_chat.THINK in ids:
            think, answer = ids, []
        else:
            think, answer = [], ids
        decode = lambda part: engine.tokenizer.decode(  # noqa: E731
            [t for t in part if t not in (qwen3_chat.THINK, qwen3_chat.THINK_END)], skip_special_tokens=False)
        return {"reasoning_content": decode(think).lstrip("\n") if think else "",
                "content": decode(answer).lstrip("\n") if answer else ""}

    def deltas(ids, final=False):
        out = {}
        for key, text in split(ids).items():
            # hold back a possibly incomplete multi-byte character until the next poll
            if not final and text.endswith("�"):
                text = text.rstrip("�")
            if len(text) > len(sent[key]) and text.startswith(sent[key]):
                out[key] = text[len(sent[key]):]
                sent[key] = text
        return out

    yield {**head, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}
    while not future.done():
        if request is not None:
            delta = deltas(list(request.generated))
            if delta:
                yield {**head, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
        time.sleep(poll)
    generation = future.result()
    reply = Engine.reply(generation)
    delta = deltas(list(generation.token_ids), final=True)
    if reply.get("tool_calls"):
        delta["tool_calls"] = [dict(c, index=i) for i, c in enumerate(reply["tool_calls"])]
    yield {**head, "choices": [{"index": 0, "delta": delta, "finish_reason": reply["finish_reason"]}]}
    yield {**head, "choices": [], "usage": {
        "prompt_tokens": len(prompt), "completion_tokens": generation.completion_tokens,
        "total_tokens": len(prompt) + generation.completion_tokens,
        "completion_tokens_details": {"reasoning_tokens": reply["usage"]["reasoning_tokens"]}}}


def _prompts(raw, tokenizer):
    """OpenAI ``prompt``: a string, a token list, or a list of either."""
    if isinstance(raw, str):
        return [tokenizer.encode(raw, add_special_tokens=False)]
    if raw and all(isinstance(t, int) for t in raw):
        return [list(raw)]
    return [tokenizer.encode(p, add_special_tokens=False) if isinstance(p, str) else list(p) for p in raw]


def _logprob_block(engine, ids, entries, offset_text=""):
    """OpenAI completions ``logprobs`` for token ``ids`` with (logprob or None, top list) entries."""
    decode = engine.tokenizer.decode
    tokens, offsets, position = [], [], len(offset_text)
    for t in ids:
        piece = decode([t])
        tokens.append(piece)
        offsets.append(position)
        position += len(piece)
    return {"tokens": tokens, "token_logprobs": [lp for lp, _ in entries],
            "top_logprobs": [None if top is None else {decode([i]): v for i, v in top} for _, top in entries],
            "text_offset": offsets}


def completion(engine, body):
    prompts = _prompts(body["prompt"], engine.tokenizer)
    n = int(body.get("n") or 1)
    echo = bool(body.get("echo"))
    top = int(body.get("logprobs") or 0)
    choices, prompt_total, completion_total = [], 0, 0
    requests = []
    for prompt in prompts:
        kwargs = _sampling(body, engine, len(prompt), 16)
        seed = kwargs.pop("seed")
        requests.append((prompt, engine.submit([prompt] * n, seed=[seed + i for i in range(n)],
                                               logprobs=max(top, 1) if body.get("logprobs") is not None else 0,
                                               **kwargs)))
    for p, (prompt, futures) in enumerate(requests):
        echoed = None
        if echo and body.get("logprobs") is not None:
            scored = engine.prompt_logprobs(prompt, top=max(top, 1))
            echoed = [(None, None)] + [(lp, tops[:top] if top else []) for lp, tops in scored]
        prompt_total += len(prompt)
        for k, future in enumerate(futures):
            generation = future.result()
            completion_total += generation.completion_tokens
            text = generation.text
            prefix = engine.tokenizer.decode(prompt) if echo else ""
            logprobs = None
            if body.get("logprobs") is not None:
                gen_ids = [t for t, _, _ in generation.logprobs]
                gen_entries = [(lp, tops[:top]) for _, lp, tops in generation.logprobs]
                ids = (prompt if echo else []) + gen_ids
                logprobs = _logprob_block(engine, ids, (echoed if echo else []) + gen_entries)
            choices.append({"index": p * n + k, "text": prefix + text, "logprobs": logprobs,
                            "finish_reason": generation.finish_reason})
    return {"id": f"cmpl-{uuid.uuid4().hex}", "object": "text_completion", "created": int(time.time()),
            "model": body.get("model") or engine.name, "choices": choices,
            "usage": {"prompt_tokens": prompt_total, "completion_tokens": completion_total,
                      "total_tokens": prompt_total + completion_total}}


def _stream_chunks(response):
    """A finished response as server-sent-event chunks (no incremental streaming)."""
    chat = response["object"] == "chat.completion"
    for choice in response["choices"]:
        if chat:
            delta = {k: v for k, v in choice["message"].items() if v is not None}
            if delta.get("tool_calls"):
                delta["tool_calls"] = [dict(c, index=i) for i, c in enumerate(delta["tool_calls"])]
            body = {"index": choice["index"], "delta": delta, "finish_reason": choice["finish_reason"]}
        else:
            body = dict(choice)
        yield {"id": response["id"], "object": "chat.completion.chunk" if chat else "text_completion",
               "created": response["created"], "model": response["model"], "choices": [body]}
    yield {"id": response["id"], "object": "chat.completion.chunk" if chat else "text_completion",
           "created": response["created"], "model": response["model"], "choices": [], "usage": response["usage"]}


def make_handler(engine):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):  # noqa: A002 - quiet access log
            pass

        def _send(self, status, payload):
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _stream(self, response):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            for chunk in _stream_chunks(response):
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            self.close_connection = True

        def _stream_live(self, chunks):
            """Server-sent events written as they are produced (chat_stream)."""
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                for chunk in chunks:
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass  # client went away; the request finishes in the background
            self.close_connection = True

        def do_GET(self):  # noqa: N802
            path = self.path.split("?")[0].rstrip("/")
            if path in ("/v1/models", "/models"):
                self._send(200, {"object": "list", "data": [
                    {"id": engine.name, "object": "model", "created": 0, "owned_by": "ohara",
                     "max_model_len": engine.max_seq_len}]})
            elif path in ("/health", "/v1/health"):
                self._send(200, {"status": "ok", **engine.stats})
            else:
                self._send(404, {"error": {"message": f"no route {self.path}", "type": "not_found"}})

        def do_POST(self):  # noqa: N802
            path = self.path.split("?")[0].rstrip("/")
            routes = {"/v1/chat/completions": chat_completion, "/chat/completions": chat_completion,
                      "/v1/completions": completion, "/completions": completion}
            if path not in routes:
                self._send(404, {"error": {"message": f"no route {self.path}", "type": "not_found"}})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                if body.get("stream") and routes[path] is chat_completion and int(body.get("n") or 1) == 1:
                    self._stream_live(chat_stream(engine, body))
                    return
                response = routes[path](engine, body)
            except (ValueError, KeyError, TypeError, NotImplementedError) as error:
                self._send(400, {"error": {"message": f"{type(error).__name__}: {error}",
                                           "type": "invalid_request_error"}})
                return
            except Exception as error:  # noqa: BLE001
                self._send(500, {"error": {"message": f"{type(error).__name__}: {error}", "type": "server_error"}})
                return
            if body.get("stream"):
                self._stream(response)
            else:
                self._send(200, response)

    return Handler


def serve(engine, host="0.0.0.0", port=8000):
    """Run the HTTP server until interrupted; returns the server (``port=0`` picks a free one)."""
    server = ThreadingHTTPServer((host, port), make_handler(engine))
    server.daemon_threads = True
    return server


def main(argv=None):
    parser = argparse.ArgumentParser(description="OpenAI-compatible server for an ohara HybridCED checkpoint")
    parser.add_argument("--ckpt", required=True, help="HF export, trainer step directory or run directory")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-batch", type=int, default=64)
    parser.add_argument("--max-seq-len", type=int, default=40960)
    parser.add_argument("--prefill-chunk", type=int, default=8192)
    parser.add_argument("--name", default=None, help="model id reported by /v1/models (default: checkpoint name)")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--eos-token-id", type=int, default=None, help="override the config's (n-gram resets)")
    parser.add_argument("--topk", type=int, default=None, help="override the sparse selection budget")
    parser.add_argument("--no-cuda-graphs", action="store_true")
    args = parser.parse_args(argv)
    started = time.time()
    engine = Engine.from_checkpoint(args.ckpt, device=args.device, max_batch=args.max_batch,
                                    max_seq_len=args.max_seq_len, tokenizer=args.tokenizer,
                                    eos_token_id=args.eos_token_id, topk=args.topk,
                                    prefill_chunk=args.prefill_chunk, cuda_graphs=not args.no_cuda_graphs,
                                    name=args.name or Path(args.ckpt).resolve().name)
    memory = (torch.cuda.memory_allocated(engine.device) / 2**30) if engine.device.type == "cuda" else math.nan
    server = serve(engine, args.host, args.port)
    print(f"ohara.serve: {engine.name} on {args.device} (loaded in {time.time() - started:.0f}s, "
          f"{memory:.1f} GiB allocated, cache {engine.cache.memory_bytes() / 2**30:.1f} GiB); "
          f"http://{args.host}:{server.server_address[1]}/v1", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        engine.close()


if __name__ == "__main__":
    main()
