"""Generation engines for the suite: the ``ohara.serve.Engine`` contract, a fallback, data parallel.

Contract (``ohara.serve``, built separately)::

    engine = Engine.from_checkpoint(path, device="cuda:0", dtype=torch.bfloat16, max_batch=64,
                                    max_seq_len=40960)
    engine.tokenizer
    engine.generate(prompts: list[list[int]], *, max_new_tokens, temperature=0.0, top_p=1.0,
                    stop_ids=(151645, 151643), stop_strings=None, seed=0,
                    max_thinking_tokens=None) -> list[Generation]
    engine.loglikelihood(requests: list[tuple[list[int], list[int]]]) -> list[tuple[float, bool]]

``FallbackEngine`` implements the same interface by full recompute with the model forward (no KV
cache: O(n^2) per sequence; fine for tests and short generations, unusable for long reasoning).
``DataParallelEngine`` runs one engine per device in its own process and splits every call
into chunks pulled by the workers. ``EchoEngine`` (``--engine echo``) loads no model: it answers
every prompt with a fixed text, for dry runs of data, prompts, graders and outputs.

Chat prompts are rendered here with ``ohara.qwen3_chat.generation_prompt`` (the template serve
uses) and sent through ``engine.generate``; outputs are split with ``parse_assistant``. This
keeps per-item tools (BFCL) in one batched call; the token ids, not ``Generation.text``, are
decoded so ``<think>`` tags are always visible to the parser.
"""

from __future__ import annotations

import functools
import json
import math
import os
import queue
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from ohara.qwen3_chat import BUDGET_PHRASE, STOP_IDS, THINK, THINK_END, generation_prompt, parse_assistant


@dataclass
class Generation:
    """Mirror of ``ohara.serve.Generation`` (used by the fallback engines)."""

    token_ids: list
    text: str
    finish_reason: str  # "stop" | "length"
    prompt_tokens: int
    completion_tokens: int


@dataclass
class EngineSpec:
    kind: str = "auto"  # auto (hf for transformers models, else ohara.serve, else fallback) | serve | fallback | hf | echo
    ckpt: str | None = None
    dtype: str = "bfloat16"
    max_batch: int = 64
    max_seq_len: int = 40960
    cache: str | None = None  # eval cache (tokenizer fallback)
    options: dict = field(default_factory=dict)


# -- tokenizer ---------------------------------------------------------------------------------------


class ByteTokenizer:
    """Bytes 0-255 plus ids >= 256 as opaque specials (tests and the echo engine)."""

    vocab_size = 300
    unk_token_id = 0  # every special token string maps here: "not in the vocabulary"
    eos_token_id = None

    def encode(self, text, add_special_tokens=False):  # noqa: ARG002
        return list(text.encode("utf-8"))

    def decode(self, ids, skip_special_tokens=False):  # noqa: ARG002
        return bytes(i for i in ids if i < 256).decode("utf-8", "replace")

    def __call__(self, texts, add_special_tokens=False):  # noqa: ARG002
        return {"input_ids": [self.encode(t) for t in texts]}

    def convert_tokens_to_ids(self, token):  # noqa: ARG002
        return 0


def load_tokenizer(ckpt=None, cache=None):
    """The checkpoint's tokenizer if it has one, else the eval cache's Qwen3 copy, else the Hub id
    (from HF_HOME; offline-safe when cached)."""
    from transformers import AutoTokenizer

    candidates = []
    if ckpt:
        for d in (Path(ckpt), Path(ckpt).parent, Path(ckpt).parent.parent):
            if (d / "tokenizer.json").exists() or (d / "tokenizer_config.json").exists():
                candidates.append(d)
    if cache and (Path(cache) / "tokenizer" / "tokenizer.json").exists():
        candidates.append(Path(cache) / "tokenizer")
    for path in candidates:
        try:
            return AutoTokenizer.from_pretrained(str(path))
        except Exception:  # noqa: BLE001 - try the next one
            continue
    return AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")


# -- fallback engine (full recompute) ------------------------------------------------------------------


def _load_model(ckpt, device, dtype):
    """``long_context_eval.load_model``: DCP step dir, torch file or exported HF folder."""
    import importlib.util
    import sys

    path = Path(__file__).resolve().parents[1] / "long_context_eval.py"
    name = "ohara_long_context_eval"
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    model, _ = module.load_model(ckpt, device=device, dtype=dtype)
    return model


class FallbackEngine:
    def __init__(self, model, tokenizer, *, device=None, max_batch=16, max_seq_len=40960, batch_tokens=65536,
                 bucket=1, fixed_rows=False):
        # bucket > 1: widths rounded up to a multiple (right padding; the model is causal);
        # fixed_rows: every generate step padded to max_batch rows. Both bound the distinct shapes
        # the GPU kernels see: some take the length as a compile-time constant (INCIDENTS E4/E8).
        self.bucket, self.fixed_rows = int(bucket), bool(fixed_rows)
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.device = torch.device(device) if device else next(model.parameters()).device
        self.max_batch, self.max_seq_len, self.batch_tokens = int(max_batch), int(max_seq_len), int(batch_tokens)
        self._budget_ids = None

    @classmethod
    def from_checkpoint(cls, path, device="cuda:0", dtype=torch.bfloat16, max_batch=16, max_seq_len=40960,
                        cache=None):
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype)
        model = _load_model(path, device, dtype)
        return cls(model, load_tokenizer(path, cache), device=device, max_batch=max_batch, max_seq_len=max_seq_len)

    @torch.no_grad()
    def _last_hidden(self, rows, positions):
        """Final hidden states at ``positions[r]`` (list per row) of right-padded rows."""
        width = max(len(r) for r in rows)
        if self.bucket > 1:
            width = min(-(-width // self.bucket) * self.bucket, max(width, self.max_seq_len))
        if self.fixed_rows:  # rows padded to a power of two (<= max_batch): few shapes, little waste
            target = min(self.max_batch, 1 << (len(rows) - 1).bit_length())
            rows = list(rows) + [[0]] * max(0, target - len(rows))  # dummy rows, never read
        batch = torch.zeros((len(rows), width), dtype=torch.long)
        for k, row in enumerate(rows):
            batch[k, :len(row)] = torch.tensor(row, dtype=torch.long)
        head = self.model.lm_head
        self.model.lm_head = nn.Identity()
        try:
            with torch.autocast("cuda", torch.bfloat16, enabled=self.device.type == "cuda"):
                hidden = self.model(batch.to(self.device)).logits
        finally:
            self.model.lm_head = head
        index_r = torch.tensor([k for k, p in enumerate(positions) for _ in p], device=self.device)
        index_t = torch.tensor([t for p in positions for t in p], device=self.device)
        picked = hidden[index_r, index_t]
        with torch.autocast("cuda", torch.bfloat16, enabled=self.device.type == "cuda"):
            return head(picked).float()

    def _budget(self):
        if self._budget_ids is None:
            self._budget_ids = list(self.tokenizer.encode(BUDGET_PHRASE, add_special_tokens=False))
        return self._budget_ids

    @torch.no_grad()
    def generate(self, prompts, *, max_new_tokens, temperature=0.0, top_p=1.0, stop_ids=STOP_IDS,
                 stop_strings=None, seed=0, max_thinking_tokens=None):
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        stop_ids, stop_strings = set(stop_ids or ()), list(stop_strings or ())
        results = [None] * len(prompts)
        order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
        keep = max(1, self.max_seq_len - int(max_new_tokens))
        for start in range(0, len(order), self.max_batch):
            rows = []
            for i in order[start:start + self.max_batch]:
                prompt = list(prompts[i])[-keep:]
                last_open = max((k for k, t in enumerate(prompt) if t == THINK), default=-1)
                last_close = max((k for k, t in enumerate(prompt) if t == THINK_END), default=-1)
                rows.append({"i": i, "prompt": prompt, "out": [], "thinking": last_open > last_close,
                             "think": 0, "done": None, "cut": None})
            active = list(rows)
            while active:
                sequences = [r["prompt"] + r["out"] for r in active]
                logits = self._last_hidden(sequences, [[len(s) - 1] for s in sequences])
                if temperature and temperature > 0:
                    probs = torch.softmax(logits / temperature, -1).cpu()
                    if top_p < 1.0:
                        sorted_p, index = probs.sort(-1, descending=True)
                        drop = sorted_p.cumsum(-1) - sorted_p > top_p
                        sorted_p[drop] = 0
                        probs = torch.zeros_like(probs).scatter_(-1, index, sorted_p)
                    tokens = torch.multinomial(probs, 1, generator=generator)[:, 0].tolist()
                else:
                    tokens = logits.argmax(-1).tolist()
                still = []
                for row, token in zip(active, tokens):
                    if token in stop_ids:
                        row["done"] = ("stop", token)
                        continue
                    row["out"].append(token)
                    if token == THINK:
                        row["thinking"] = True
                    elif token == THINK_END:
                        row["thinking"] = False
                    elif row["thinking"]:
                        row["think"] += 1
                        if max_thinking_tokens and row["think"] >= max_thinking_tokens:
                            row["out"].extend(self._budget())
                            row["thinking"] = False
                    if stop_strings:
                        tail = self.tokenizer.decode(row["out"][-64:], skip_special_tokens=False)
                        if any(s in tail for s in stop_strings):
                            row["done"] = ("stop", None)
                            continue
                    if len(row["out"]) >= max_new_tokens:
                        row["done"] = ("length", None)
                        continue
                    still.append(row)
                active = still
            for row in rows:
                reason, stop_token = row["done"]
                text = self.tokenizer.decode(row["out"], skip_special_tokens=False)
                cuts = [text.find(s) for s in stop_strings if s in text]
                if cuts:
                    text = text[:min(cuts)]
                results[row["i"]] = Generation(row["out"], text, reason, len(row["prompt"]),
                                               len(row["out"]) + (stop_token is not None))
        return results

    @torch.no_grad()
    def loglikelihood(self, requests):
        results = [None] * len(requests)
        items = []
        for k, (context, continuation) in enumerate(requests):
            full = (list(context) + list(continuation))[-(self.max_seq_len + 1):]
            n = len(continuation)
            items.append((k, full[:-1], full[-n:], len(full) - 1 - n))
        items.sort(key=lambda x: -len(x[1]))
        start = 0
        while start < len(items):
            width = len(items[start][1])
            end = min(len(items), start + max(1, min(self.max_batch * 4, self.batch_tokens // max(1, width))))
            chunk = items[start:end]
            positions = [list(range(begin, begin + len(target))) for _, _, target, begin in chunk]
            logits = self._last_hidden([row for _, row, _, _ in chunk], positions)
            logprobs = F.log_softmax(logits, -1)
            offset = 0
            for (k, _, target, _), pos in zip(chunk, positions):
                part = logprobs[offset:offset + len(pos)]
                offset += len(pos)
                target_t = torch.tensor(target, device=part.device)
                score = part.gather(-1, target_t[:, None])[:, 0].double().sum().item()
                greedy = bool((part.argmax(-1) == target_t).all().item())
                results[k] = (score, greedy)
            start = end
        return results


class HFEngine(FallbackEngine):
    """A ``transformers`` causal LM (the Qwen3-*-Base baselines): log-likelihood as the fallback
    engine (one forward, head at the scored positions), generation with HF's KV cache on
    left-padded batches. Same prompts, stop strings and graders as the ohara engines."""

    @classmethod
    def from_pretrained(cls, path, device="cuda:0", dtype=torch.bfloat16, max_batch=64, max_seq_len=40960):
        from transformers import AutoTokenizer

        model = load_hf_causal_lm(path, device, dtype)
        return cls(model, AutoTokenizer.from_pretrained(path), device=device, max_batch=max_batch,
                   max_seq_len=max_seq_len)

    def _stop_ids(self, stop_ids):
        """Qwen3 chat/doc stop ids are other tokens in another vocabulary (Qwen3.5: 248k): the
        default maps to this tokenizer's ``<|endoftext|>`` / ``<|im_end|>`` / EOS."""
        if stop_ids is not None and tuple(stop_ids) != tuple(STOP_IDS):
            return [int(t) for t in stop_ids]
        ids = []
        for token in ("<|endoftext|>", "<|im_end|>"):
            value = self.tokenizer.convert_tokens_to_ids(token)
            if isinstance(value, int) and value != self.tokenizer.unk_token_id:
                ids.append(value)
        if self.tokenizer.eos_token_id is not None:
            ids.append(int(self.tokenizer.eos_token_id))
        return list(dict.fromkeys(ids)) or [int(t) for t in STOP_IDS]

    @torch.no_grad()
    def generate(self, prompts, *, max_new_tokens, temperature=0.0, top_p=1.0, stop_ids=STOP_IDS,
                 stop_strings=None, seed=0, max_thinking_tokens=None):
        if max_thinking_tokens:
            raise NotImplementedError("HFEngine has no thinking budget forcing")
        stop_ids = self._stop_ids(stop_ids)
        stop_strings = [s for s in (stop_strings or []) if s]
        keep = max(1, self.max_seq_len - int(max_new_tokens))
        order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
        results = [None] * len(prompts)
        sampling = bool(temperature and temperature > 0)
        for start in range(0, len(order), self.max_batch):
            chunk = order[start:start + self.max_batch]
            rows = [list(prompts[i])[-keep:] for i in chunk]
            width = max(len(r) for r in rows)
            ids = torch.full((len(rows), width), stop_ids[0], dtype=torch.long)
            mask = torch.zeros((len(rows), width), dtype=torch.long)
            for k, row in enumerate(rows):  # left padding
                ids[k, width - len(row):] = torch.tensor(row, dtype=torch.long)
                mask[k, width - len(row):] = 1
            torch.manual_seed(int(seed) + start)
            kwargs = dict(max_new_tokens=int(max_new_tokens), do_sample=sampling, eos_token_id=stop_ids,
                          pad_token_id=stop_ids[0])
            if sampling:
                kwargs |= dict(temperature=float(temperature), top_p=float(top_p), top_k=0)
            else:
                kwargs |= dict(temperature=None, top_p=None, top_k=None)
            if stop_strings:
                kwargs |= dict(stop_strings=stop_strings, tokenizer=self.tokenizer)
            out = self.model.generate(input_ids=ids.to(self.device), attention_mask=mask.to(self.device), **kwargs)
            for k, i in enumerate(chunk):
                new = out[k, width:].tolist()
                cut = next((j for j, t in enumerate(new) if t in stop_ids), None)
                tokens = new if cut is None else new[:cut]
                text = self.tokenizer.decode(tokens, skip_special_tokens=False)
                cuts = [text.find(s) for s in stop_strings if s in text]
                if cuts:
                    text = text[:min(cuts)]
                stopped = cut is not None or bool(cuts) or len(tokens) < int(max_new_tokens)
                results[i] = Generation(tokens, text, "stop" if stopped else "length", len(rows[k]),
                                        len(tokens) + (cut is not None))
        return results


def load_hf_causal_lm(path, device="cpu", dtype=torch.bfloat16):
    """A ``transformers`` text LM in eval mode. Multimodal base checkpoints (Qwen3.5:
    ``Qwen3_5ForConditionalGeneration``) load as their text-only causal LM; any weight left
    uninitialized (a key-prefix mismatch) is an error, not a warning."""
    from transformers import AutoModelForCausalLM

    if isinstance(dtype, str):
        dtype = getattr(torch, dtype)
    model, info = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, output_loading_info=True)
    missing = [k for k in info.get("missing_keys", []) if "lm_head" not in k or not model.config.tie_word_embeddings]
    if missing:
        raise RuntimeError(f"{path}: {len(missing)} weights not in the checkpoint, e.g. {sorted(missing)[:4]}")
    return model.to(device).eval()


def is_hf_model(path):
    """True for a local ``transformers`` checkpoint that is not an ohara export (e.g. Qwen3-*-Base)."""
    config = Path(path) / "config.json" if path else None
    if not config or not config.exists():
        return False
    values = json.loads(config.read_text())
    return not str(values.get("model_type", "")).startswith("ohara") and "ohara_class" not in values


class EchoEngine:
    """No model: every generation is ``reply``; log-likelihood is minus the continuation length."""

    def __init__(self, tokenizer=None, reply="The answer is 0.", **_):
        self.tokenizer = tokenizer or ByteTokenizer()
        self.reply = reply

    def generate(self, prompts, *, max_new_tokens, **_):
        ids = list(self.tokenizer.encode(self.reply, add_special_tokens=False))[:max_new_tokens]
        return [Generation(ids, self.reply, "stop", len(p), len(ids) + 1) for p in prompts]

    def loglikelihood(self, requests):
        return [(-float(len(c)), False) for _, c in requests]


def make_engine(spec, device):
    """(engine, kind actually used) for one device."""
    dtype = getattr(torch, spec.dtype) if isinstance(spec.dtype, str) else spec.dtype
    if spec.kind == "echo":
        tokenizer = load_tokenizer(spec.ckpt, spec.cache) if spec.options.get("real_tokenizer") else None
        return EchoEngine(tokenizer, **{k: v for k, v in spec.options.items() if k == "reply"}), "echo"
    if spec.kind == "hf" or (spec.kind == "auto" and is_hf_model(spec.ckpt)):
        return HFEngine.from_pretrained(spec.ckpt, device=device, dtype=dtype, max_batch=spec.max_batch,
                                        max_seq_len=spec.max_seq_len), "hf"
    patched = False
    if os.environ.get("OHARA_EVAL_KERNEL_PATCH", "1") == "1":
        from .kernel_patches import patch_norm_rotary

        patched = patch_norm_rotary(device)  # before any ohara forward (see kernel_patches)
    if spec.kind in ("auto", "serve"):
        try:
            from ohara.serve import Engine  # noqa: PLC0415 - optional, built separately
        except ImportError:
            if spec.kind == "serve":
                raise
        else:
            engine = Engine.from_checkpoint(spec.ckpt, device=device, dtype=dtype, max_batch=spec.max_batch,
                                            max_seq_len=spec.max_seq_len)
            if patched and hasattr(engine, "_score_rows"):
                from .kernel_patches import bucketed_loglikelihood

                engine.loglikelihood = functools.partial(bucketed_loglikelihood, engine)
            if os.environ.get("OHARA_EVAL_SERVE_DECODE", "1") != "1":
                # Escape hatch: generate by full recompute with the training forward (slow, shape-
                # bucketed). Needed while batched decode was broken (INCIDENTS E7, fixed in decode.py
                # 05:05 Nov 7; job 4561: serve decode at batch 1/8/32 matches recompute up to bf16
                # ties). Log-likelihood stays on the engine's prefill either way.
                fallback = FallbackEngine(engine.model, engine.tokenizer, device=device,
                                          max_batch=min(spec.max_batch, 32), max_seq_len=spec.max_seq_len,
                                          bucket=256, fixed_rows=True)
                engine.generate = fallback.generate
                return engine, "ohara.serve+recompute"
            return engine, "ohara.serve"
    engine = FallbackEngine.from_checkpoint(spec.ckpt, device=device, dtype=dtype,
                                            max_batch=min(spec.max_batch, 16), max_seq_len=spec.max_seq_len,
                                            cache=spec.cache)
    return engine, "fallback"


# -- data parallel -----------------------------------------------------------------------------------


def _isolate_gpu(device):
    """Make ``cuda:k`` this process's only visible GPU (it becomes ``cuda:0``). ``set_device`` alone is
    per thread: ``ohara.serve`` decodes in a background thread whose current device would stay 0, so
    Triton launches there got pointers on another GPU (job 4442). Must run before CUDA initializes."""
    if not str(device).startswith("cuda"):
        return device
    index = torch.device(device).index or 0
    visible = [v for v in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if v.strip()]
    os.environ["CUDA_VISIBLE_DEVICES"] = visible[index] if visible else str(index)
    return "cuda:0"


def _worker(spec, device, tasks, results):
    label = device
    try:
        device = _isolate_gpu(device)
        if str(device).startswith("cuda"):
            torch.cuda.set_device(torch.device(device))
        engine, kind = make_engine(spec, device)
        results.put(("ready", label, kind))
    except Exception:  # noqa: BLE001 - reported to the parent
        results.put(("failed", label, traceback.format_exc()))
        return
    while True:
        job = tasks.get()
        if job is None:
            return
        job_id, method, items, kwargs = job
        try:
            out = getattr(engine, method)(items, **kwargs)
            results.put(("done", job_id, out))
        except Exception:  # noqa: BLE001
            results.put(("error", job_id, f"[{label}] " + traceback.format_exc()))


class DataParallelEngine:
    """One engine process per device; every call is split into chunks the workers pull."""

    def __init__(self, spec, devices, tokenizer=None, startup_timeout=3600):
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        self.devices = list(devices)
        self.tasks, self.results = ctx.Queue(), ctx.Queue()
        # Not daemonic: the engines start their own processes (quack's async GEMM JIT uses a process
        # pool, and daemonic processes may not have children). close() stops them; an atexit hook
        # covers an exception in the parent.
        self.procs = [ctx.Process(target=_worker, args=(spec, d, self.tasks, self.results), daemon=False)
                      for d in self.devices]
        for p in self.procs:
            p.start()
        import atexit

        atexit.register(self._terminate)
        self.kind, ready, deadline = None, 0, time.time() + startup_timeout
        while ready < len(self.procs):
            status, device, info = self._get(deadline)
            if status == "failed":
                self.close()
                raise RuntimeError(f"engine on {device} failed to start:\n{info}")
            self.kind, ready = info, ready + 1
        self.tokenizer = tokenizer
        self.max_batch = spec.max_batch
        self._next = 0

    def _get(self, deadline=None):
        while True:
            try:
                return self.results.get(timeout=30)
            except queue.Empty:
                dead = [d for d, p in zip(self.devices, self.procs) if not p.is_alive()]
                if dead:
                    raise RuntimeError(f"engine worker(s) died: {dead}") from None
                if deadline and time.time() > deadline:
                    raise TimeoutError("engine workers did not start in time") from None

    def _map(self, method, items, chunk=None, seeded=False, **kwargs):
        if not items:
            return []
        chunk = chunk or max(1, min(self.max_batch * 2, math.ceil(len(items) / (len(self.procs) * 4))))
        jobs = {}
        for k, begin in enumerate(range(0, len(items), chunk)):
            job_id = self._next
            self._next += 1
            extra = dict(kwargs)
            if seeded:
                extra["seed"] = int(kwargs.get("seed", 0)) + k  # distinct samples per chunk
            jobs[job_id] = begin
            self.tasks.put((job_id, method, items[begin:begin + chunk], extra))
        out = [None] * len(items)
        pending = set(jobs)
        while pending:
            status, job_id, value = self._get()
            if status == "error":
                raise RuntimeError(value)
            if job_id in pending:
                pending.discard(job_id)
                out[jobs[job_id]:jobs[job_id] + len(value)] = value
        return out

    def generate(self, prompts, **kwargs):
        return self._map("generate", prompts, seeded=True, **kwargs)

    def loglikelihood(self, requests):
        return self._map("loglikelihood", requests, chunk=max(1, math.ceil(len(requests) / (len(self.procs) * 8))))

    def _terminate(self):
        for p in self.procs:
            if p.is_alive():
                p.terminate()

    def close(self):
        for _ in self.procs:
            self.tasks.put(None)
        for p in self.procs:
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()


def open_engine(spec, devices, tokenizer=None):
    """(engine, kind, tokenizer): in-process for one device, else ``DataParallelEngine``."""
    if len(devices) == 1:
        if str(devices[0]).startswith("cuda"):
            torch.cuda.set_device(torch.device(devices[0]))
        engine, kind = make_engine(spec, devices[0])
        return engine, kind, getattr(engine, "tokenizer", None) or tokenizer
    if tokenizer is None:
        tokenizer = ByteTokenizer() if spec.kind == "echo" and not spec.options.get("real_tokenizer") \
            else load_tokenizer(spec.ckpt, spec.cache)
    engine = DataParallelEngine(spec, devices, tokenizer)
    return engine, engine.kind, tokenizer


# -- chat on top of generate -------------------------------------------------------------------------


def reasoning_token_count(token_ids, reasoning):
    """Tokens up to and including ``</think>``; all of them if thinking never closed."""
    if reasoning == "off":
        return 0
    if THINK_END in token_ids:
        return token_ids.index(THINK_END) + 1
    return len(token_ids) if THINK in token_ids else 0


def chat(engine, tokenizer, conversations, *, tools=None, reasoning=None, max_new_tokens, temperature=0.0,
         top_p=1.0, seed=0, max_thinking_tokens=None, stop_strings=None):
    """``engine.chat``'s output dicts, built from ``engine.generate``. ``tools``: None, one list
    for all conversations, or one list (or None) per conversation."""
    per_item = tools if (tools and isinstance(tools[0], (list, type(None)))) else [tools] * len(conversations)
    texts = [generation_prompt(c, t or None, reasoning=reasoning) for c, t in zip(conversations, per_item)]
    prompts = [list(tokenizer.encode(t, add_special_tokens=False)) for t in texts]
    generations = engine.generate(prompts, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p,
                                  stop_ids=STOP_IDS, stop_strings=stop_strings, seed=seed,
                                  max_thinking_tokens=max_thinking_tokens if reasoning != "off" else None)
    out = []
    for g in generations:
        ids = [t for t in g.token_ids if t not in STOP_IDS]
        text = tokenizer.decode(ids, skip_special_tokens=False) if ids else (g.text or "")
        parsed = parse_assistant(text)
        out.append({**parsed, "text": text, "finish_reason": g.finish_reason,
                    "usage": {"prompt_tokens": g.prompt_tokens, "completion_tokens": g.completion_tokens,
                              "reasoning_tokens": reasoning_token_count(ids, reasoning)}})
    return out


def dumps(value):
    return json.dumps(value, ensure_ascii=False)
