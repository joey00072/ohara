"""The OPD rollout producer: prompts -> student engines -> teacher scoring -> a sample queue.

Runs in a background thread of trainer rank 0 (its own asyncio loop, HTTP only, never imports vLLM).
``inflight`` rollouts are always running across all student engines; finished samples are scored by
the teacher that owns their pool and queued. The trainer takes whole batches with :meth:`take`. The
engines never wait for the trainer: weights are pushed mid-flight (``ohara.opd.weight_sync``), so a
sample can mix weight versions; samples whose oldest token is more than ``max_lag`` versions behind
are dropped, the rest are corrected by IcePop / TIS in the loss.

Config (YAML, ``LoopConfig.load``)::

    tokenizer: /path/to/qwen3-tokenizer
    student: {urls_file: <file with one URL per line>, sampling: {temperature: 1.0, top_p: 1.0}}
    teachers:
      - {name: qwen38, urls_file: ..., template: cross, tokenizer: /path/to/Qwen3.8-27B, pools: [chat_if, math, code]}
      - {name: qwen3, urls_file: ..., template: qwen3, pools: [tools, agentic_swe]}
    pools:
      - {name: math, path: prompts/math.jsonl, weight: 0.25,
         modes: {low: 0.25, medium: 0.6, high: 0.15}, max_tokens: {low: 8192, medium: 16384, high: 32768}}
    inflight: 1024
    max_queue: 8192
    mask_truncated: true
"""

from __future__ import annotations

import asyncio
import json
import math
import queue
import random
import threading
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ohara.opd.rollout import Prompt, StudentClient, rollout_single_turn
from ohara.opd.teacher import TeacherClient
from ohara.opd.types import Sample
from ohara.qwen3_chat import THINK_END

# Thinking mode only (scope 2026-11-08). Budgets per effort; "high" is the long-generation OPD tier.
DEFAULT_MAX_TOKENS = {"low": 8192, "medium": 16384, "high": 32768}
DEFAULT_MODES = {"low": 0.25, "medium": 0.6, "high": 0.15}


def _urls(spec: dict[str, Any]) -> list[str]:
    if spec.get("urls"):
        return list(spec["urls"])
    path = Path(spec["urls_file"])
    return [u.strip() for u in path.read_text().splitlines() if u.strip()] if path.exists() else []


@dataclass
class PoolConfig:
    name: str
    path: str
    weight: float = 1.0
    modes: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_MODES))
    max_tokens: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_MAX_TOKENS))
    kind: str = "single_turn"  # single_turn | agent (stage 2, ohara.opd.agent)


@dataclass
class LoopConfig:
    tokenizer: str
    student: dict[str, Any]
    teachers: list[dict[str, Any]]
    pools: list[PoolConfig]
    inflight: int = 1024
    max_queue: int = 8192
    mask_truncated: bool = True
    max_prompt_tokens: int = 24576
    seed: int = 0

    @classmethod
    def load(cls, path: str | Path) -> LoopConfig:
        import yaml

        raw = yaml.safe_load(Path(path).read_text())
        raw["pools"] = [PoolConfig(**p) for p in raw["pools"]]
        return cls(**raw)


class Pool:
    def __init__(self, cfg: PoolConfig, rng: random.Random, max_prompt_tokens: int):
        self.cfg = cfg
        self.rows = []
        with open(cfg.path) as f:
            for line in f:
                row = json.loads(line)
                if row.get("prompt_tokens", 0) <= max_prompt_tokens:
                    self.rows.append(row)
        if not self.rows:
            raise ValueError(f"pool {cfg.name}: no prompts in {cfg.path}")
        self.rng = rng
        self.order: list[int] = []

    def next(self) -> Prompt:
        if not self.order:  # epoch-wise shuffle
            self.order = list(range(len(self.rows)))
            self.rng.shuffle(self.order)
        row = self.rows[self.order.pop()]
        allowed = [m for m in (row.get("modes") or list(self.cfg.modes)) if m != "off"] or list(self.cfg.modes)
        modes = {m: w for m, w in self.cfg.modes.items() if m in allowed and m != "off"} or {allowed[0]: 1.0}
        reasoning = self.rng.choices(list(modes), weights=list(modes.values()))[0]
        return Prompt(messages=row["messages"], tools=row.get("tools") or None, reasoning=reasoning,
                      domain=self.cfg.name, task_id=str(row["id"]),
                      max_tokens=int(self.cfg.max_tokens.get(reasoning, DEFAULT_MAX_TOKENS[reasoning])),
                      answer=row.get("answer"))


def think_tokens(sample: Sample) -> int:
    """Generated tokens before ``</think>`` (all of them if it never closed)."""
    gen = sample.tokens[sample.prompt_len:]
    return gen.index(THINK_END) if THINK_END in gen else len(gen)


def loop_like(tokenizer, sample: Sample, window: int = 4000, ratio: float = 0.1) -> bool:
    """Degenerate repetition: the zlib ratio of the last ``window`` characters below ``ratio`` (S23)."""
    import zlib

    text = tokenizer.decode(sample.tokens[sample.prompt_len:][-2000:])[-window:].encode()
    return len(text) > 1000 and len(zlib.compress(text)) / len(text) < ratio


def min_version(sample: Sample) -> int:
    spans = sample.info.get("weight_versions") or []
    versions = []
    for span in spans:
        label = span.get("weight_version") if isinstance(span, dict) else None
        try:
            versions.append(int(label))
        except (TypeError, ValueError):
            versions.append(0)
    return min(versions) if versions else 0


class Producer:
    def __init__(self, cfg: LoopConfig):
        from transformers import AutoTokenizer

        self.cfg = cfg
        self.rng = random.Random(cfg.seed)
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer)
        self.student = StudentClient(_urls(cfg.student), sampling=cfg.student.get("sampling"),
                                     per_engine=int(cfg.student.get("per_engine", 256)))
        self.pools = {p.name: Pool(p, self.rng, cfg.max_prompt_tokens) for p in cfg.pools}
        self.weights = {p.name: p.weight for p in cfg.pools}
        self.teachers: dict[str, TeacherClient] = {}
        self.tool_teacher: TeacherClient | None = None
        for t in cfg.teachers:
            teacher_tok = None
            if t.get("template") == "cross":
                teacher_tok = AutoTokenizer.from_pretrained(t["tokenizer"])
                template_file = Path(t["tokenizer"]) / "chat_template.jinja"
                if template_file.exists():
                    teacher_tok.chat_template = template_file.read_text()
            client = TeacherClient(_urls(t), self.tokenizer, t.get("template", "qwen3"), teacher_tokenizer=teacher_tok,
                                   chunks=t.get("chunks", "mask"), concurrency=int(t.get("concurrency", 64)))
            client.name, client.cross = t["name"], t.get("template") == "cross"
            client.urls_file = t.get("urls_file")
            for pool in t.get("pools", []):
                self.teachers[pool] = client
            if not client.cross and (self.tool_teacher is None or t.get("tools")):
                self.tool_teacher = client  # tool samples never go to a cross-tokenizer teacher
        missing = set(self.pools) - set(self.teachers)
        if missing:
            raise ValueError(f"pools without a teacher: {sorted(missing)}")
        self.queue: queue.Queue[Sample] = queue.Queue(maxsize=cfg.max_queue)
        self.stats: Counter = Counter()
        self.kl = defaultdict(lambda: [0.0, 0])  # domain -> [sum(old - teacher), tokens]
        self.lock = threading.Lock()
        self.errors: deque[str] = deque(maxlen=20)
        self.think_lists: dict[str, list[int]] = defaultdict(list)
        self.stale_lags: list[int] = []
        self.thread: threading.Thread | None = None
        self.stop = threading.Event()

    # -- background ---------------------------------------------------------------------------

    _metrics_at = time.time()

    def start(self) -> None:
        self.thread = threading.Thread(target=lambda: asyncio.run(self._main()), name="opd-producer", daemon=True)
        self.thread.start()

    def teacher_for(self, sample: Sample) -> TeacherClient:
        if sample.tools and self.teachers[sample.domain].cross:
            if self.tool_teacher is None:
                raise ValueError("tool sample routed to a cross-tokenizer teacher and no same-vocab teacher")
            return self.tool_teacher
        return self.teachers[sample.domain]

    async def _one(self, session) -> None:
        live = {n: w for n, w in self.weights.items() if self.teachers[n].refresh()}
        if not live:  # no teacher online yet
            await asyncio.sleep(10)
            return
        name = self.rng.choices(list(live), weights=list(live.values()))[0]
        prompt = self.pools[name].next()
        begin = time.perf_counter()
        sample = await rollout_single_turn(self.student, session, self.tokenizer, prompt,
                                           group=f"{prompt.task_id}:{self.rng.getrandbits(32):08x}")
        rollout_s = time.perf_counter() - begin
        with self.lock:
            self.stats["rollouts"] += 1
            self.stats[f"rollouts/{name}"] += 1
            self.stats["gen_tokens"] += sample.num_trained
            self.stats[f"gen_tokens/{name}"] += sample.num_trained
            self.stats["rollout_ms"] += int(1000 * rollout_s)
            think = think_tokens(sample)
            self.stats["think_tokens"] += think
            self.stats[f"think_tokens/{name}/{prompt.reasoning}"] += think
            self.stats[f"count/{name}/{prompt.reasoning}"] += 1
            self.think_lists[prompt.reasoning].append(think)
            if loop_like(self.tokenizer, sample):
                self.stats["loops"] += 1
                self.stats[f"loops/{name}"] += 1
            if sample.truncated:
                self.stats["truncated"] += 1
                self.stats[f"truncated/{name}"] += 1
        if sample.truncated and self.cfg.mask_truncated:
            return
        begin = time.perf_counter()
        teacher = self.teacher_for(sample)
        await teacher.score(session, sample)
        with self.lock:
            self.stats["teacher_ms"] += int(1000 * (time.perf_counter() - begin))
            self.stats[f"teacher/{teacher.name}"] += 1
            for key, value in (sample.info.get("xtok") or {}).items():
                self.stats[f"xtok/{key}"] += value
            kl = self.kl[name]
            for lp, ref, m in zip(sample.logprobs, sample.teacher_logprobs, sample.mask):
                if m and math.isfinite(ref):
                    kl[0] += lp - ref
                    kl[1] += 1
        sample.info["version"] = min_version(sample)
        while not self.stop.is_set():
            try:
                self.queue.put(sample, timeout=1.0)
                return
            except queue.Full:
                await asyncio.sleep(0.5)

    async def _worker(self, session) -> None:
        while not self.stop.is_set():
            try:
                await self._one(session)
            except Exception as e:  # noqa: BLE001 - keep the producer alive, count and log
                with self.lock:
                    self.stats["errors"] += 1
                    self.errors.append(f"{type(e).__name__}: {str(e)[:300]}")
                await asyncio.sleep(1.0)

    async def _main(self) -> None:
        import aiohttp

        connector = aiohttp.TCPConnector(limit=0)
        timeout = aiohttp.ClientTimeout(total=None, sock_read=None)
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            await asyncio.gather(*(self._worker(session) for _ in range(self.cfg.inflight)))

    # -- trainer side ---------------------------------------------------------------------------

    def take(self, tokens: int, *, version: int, max_lag: int, timeout: float = 3600.0) -> list[Sample]:
        """Samples totalling at least ``tokens`` sequence tokens, freshest-first policy: drops stale ones."""
        out, total, deadline = [], 0, time.time() + timeout
        while total < tokens:
            if self.thread is not None and not self.thread.is_alive():
                raise RuntimeError("OPD producer thread died; last errors: " + " | ".join(self.errors))
            try:
                sample = self.queue.get(timeout=max(1.0, deadline - time.time()))
            except queue.Empty as e:
                raise TimeoutError(f"no OPD samples for {timeout} s; errors: {list(self.errors)[-3:]}") from e
            lag = version - sample.info.get("version", 0)
            with self.lock:
                self.stale_lags.append(lag)
            if lag > max_lag:
                with self.lock:
                    self.stats["stale"] += 1
                continue
            out.append(sample)
            total += len(sample.tokens) + 1
        return out

    def metrics(self) -> dict[str, float]:
        """Counters since the last call, as rollout/* metrics."""
        with self.lock:
            stats, kl = dict(self.stats), {k: tuple(v) for k, v in self.kl.items()}
            thinks, lags = {k: sorted(v) for k, v in self.think_lists.items()}, sorted(self.stale_lags)
            self.stats.clear()
            self.kl.clear()
            self.think_lists.clear()
            self.stale_lags.clear()
            errors = list(self.errors)
        out = {f"rollout/{k}": float(v) for k, v in stats.items()}
        n = max(stats.get("rollouts", 0), 1)
        out["rollout/truncated_frac"] = stats.get("truncated", 0) / n
        out["rollout/mean_gen_tokens"] = stats.get("gen_tokens", 0) / n
        out["rollout/queue"] = float(self.queue.qsize())
        out["rollout/loop_frac"] = stats.get("loops", 0) / n
        out["rollout/think_tokens_mean"] = stats.get("think_tokens", 0) / n
        for effort, values in thinks.items():
            if values:
                out[f"rollout/think_tokens/{effort}/mean"] = sum(values) / len(values)
                out[f"rollout/think_tokens/{effort}/p50"] = float(values[len(values) // 2])
                out[f"rollout/think_tokens/{effort}/p90"] = float(values[int(0.9 * (len(values) - 1))])
        if lags:
            out["rollout/staleness_mean"] = sum(lags) / len(lags)
            out["rollout/staleness_max"] = float(lags[-1])
        out["rollout/gen_s_mean"] = stats.get("rollout_ms", 0) / 1000 / n
        out["rollout/teacher_s_mean"] = stats.get("teacher_ms", 0) / 1000 / max(n - stats.get("truncated", 0), 1)
        out["rollout/gen_tok_per_s"] = stats.get("gen_tokens", 0) / max(time.time() - self._metrics_at, 1e-6)
        self._metrics_at = time.time()
        out["rollout/aborted_requeued"] = float(self.student.aborted)
        if stats.get("xtok/chunks"):
            out["rollout/xtok_1to1_frac"] = stats["xtok/chunks_1to1"] / stats["xtok/chunks"]
        for key, count in stats.items():
            if key.startswith("count/") and count:
                out[f"rollout/think_tokens/{key[6:]}"] = stats.get(f"think_tokens/{key[6:]}", 0) / count
        for domain, (total, count) in kl.items():
            if count:
                out[f"rollout/reverse_kl/{domain}"] = total / count
        if errors:
            out["rollout/last_error"] = errors[-1]  # type: ignore[assignment]
        return out
