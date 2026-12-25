"""Teacher scoring: render a student :class:`~ohara.opd.types.Sample` in the teacher's own chat
template and get the teacher's log-probability of every student-sampled token.

Alignment. A sample's continuation ``tokens[prompt_len:]`` is a run of *generated* spans (mask 1)
separated by *glue* spans (mask 0: tool responses, ``<|im_end|>\\n<|im_start|>assistant\\n`` headers,
the off-mode empty think block). The teacher sequence is

    teacher_prompt(messages, tools, reasoning) + sum_i( glue'(glue_i) + generated_i )

where generated spans are copied as token ids (never re-tokenized) and glue is decoded, rewritten
by the template (``TeacherTemplate.glue``) and re-tokenized. So every student-sampled token has an
exact teacher position, also when the templates differ in system prompt, think prefill or tool-turn
whitespace. Positions the teacher's template puts in its *prompt* (e.g. ``<think>\\n`` for the 2507
Thinking models) are marked unscored and are not trained.

Templates (all the Qwen3 tokenizer; ``docs/posttraining_research/opd_plan.md`` section 2):

- ``qwen3``: the hybrid Qwen3 models (Qwen3-0.6B ... 235B-A22B). Our template minus the
  ``reasoning:`` line, ``enable_thinking=False`` <=> our ``off``. Glue identical.
- ``qwen3_instruct_2507``: no think block at all. Only ``off`` samples; drops every empty think
  block from the prompt and the glue.
- ``qwen3_thinking_2507``: the template opens ``<think>\\n`` in the prompt. Only thinking samples;
  the student's generated ``<think>`` / ``\\n`` are unscored.

Scoring runs on a vLLM server (``/inference/v1/generate``) with ``prompt_logprob_token_ids`` (one
candidate per row: the student's own token) and ``prompt_logprob_start`` = the teacher prompt length
- 1, so one prefill over prompt + continuation returns a ``[rows, 1]`` matrix (vLLM
``docs/training/prompt_token_id_logprobs.md``; needs ``VLLM_USE_V2_MODEL_RUNNER=1`` on the server).
"""

from __future__ import annotations

import asyncio
import base64
import io
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from ohara import qwen3_chat
from ohara.opd.types import Sample

THINK_OPEN = "<think>\n"


def spans(mask: Sequence[int], start: int) -> list[tuple[int, int, bool]]:
    """``(begin, end, generated)`` runs of ``mask[start:]`` (absolute indices)."""
    out, begin = [], start
    for i in range(start + 1, len(mask) + 1):
        if i == len(mask) or bool(mask[i]) != bool(mask[begin]):
            out.append((begin, i, bool(mask[begin])))
            begin = i
    return out


@dataclass(frozen=True)
class TeacherTemplate:
    name: str
    modes: tuple[str, ...] = qwen3_chat.EFFORTS   # student reasoning modes this teacher can score
    drop_empty_think: bool = False                # remove "<think>\n\n</think>\n\n" everywhere
    think_prefilled: bool = False                 # template opens "<think>\n" in the prompt
    effort_hint: bool = False                     # tell the teacher the student's effort in the system prompt

    def prompt(self, messages: Sequence[dict[str, Any]], tools: Sequence[dict] | None, reasoning: str) -> str:
        if reasoning not in self.modes:
            raise ValueError(f"teacher template {self.name} cannot score reasoning={reasoning!r}")
        messages = [dict(m) for m in messages]
        if self.effort_hint and reasoning in ("low", "medium", "high"):
            hint = {"low": "Think briefly before answering.", "medium": "Think before answering.",
                    "high": "Think carefully and thoroughly before answering."}[reasoning]
            if messages and messages[0]["role"] == "system":
                messages[0]["content"] = f"{messages[0].get('content') or ''}\n\n{hint}".strip()
            else:
                messages.insert(0, {"role": "system", "content": hint})
        # reasoning=None: no reasoning line; "off" would add it, so append the empty think by hand.
        text = qwen3_chat.render(messages, tools, reasoning=None, add_generation_prompt=True)
        if reasoning == "off" and not self.drop_empty_think:
            text += qwen3_chat.EMPTY_THINK
        return text

    def glue(self, text: str) -> str:
        return text.replace(qwen3_chat.EMPTY_THINK, "") if self.drop_empty_think else text

    def unscored_prefix(self, reasoning: str) -> str:
        """Generated text at the start of the first assistant turn that the teacher's template puts
        in the prompt (scored as given, zero advantage)."""
        return THINK_OPEN if self.think_prefilled and reasoning != "off" else ""


TEMPLATES = {
    "qwen3": TeacherTemplate("qwen3"),
    "qwen3_instruct_2507": TeacherTemplate("qwen3_instruct_2507", modes=("off",), drop_empty_think=True),
    "qwen3_thinking_2507": TeacherTemplate("qwen3_thinking_2507", modes=("low", "medium", "high"),
                                           think_prefilled=True),
}


@dataclass
class TeacherSequence:
    token_ids: list[int]
    start: int                 # teacher prompt length: rows are scored from position ``start``
    positions: list[int]       # per student token index t (mask[t] == 1): teacher index, or -1 = unscored
    student_index: list[int]   # the matching student indices

    @property
    def unscored(self) -> int:
        return sum(p < 0 for p in self.positions)

    def assign(self, rows, sample: Sample) -> list[float]:
        """Teacher log-prob per student token (NaN = not scored); row i scores token start + i."""
        ref = [float("nan")] * len(sample.tokens)
        for t, p in zip(self.student_index, self.positions):
            if p >= 0:
                ref[t] = float(rows[p - self.start])
        return ref


def _encode(tokenizer, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False)) if text else []


def build_teacher_sequence(sample: Sample, tokenizer, template: TeacherTemplate) -> TeacherSequence:
    prompt = template.prompt(sample.messages, sample.tools, sample.reasoning)
    ids = _encode(tokenizer, prompt)
    start = len(ids)
    positions, student_index = [], []
    # The prefilled opener (2507 Thinking: "<think>\n") opens *every* assistant turn in the teacher's template
    # (the generation prompt of each turn), so the student tokens that spell it are unscored at the start of every
    # generated span, not only the first one. Only the matching prefix is skipped (a student that opens with
    # "<think>\n\n" gets "<think>" unscored and its "\n\n" scored as given).
    prefix = _encode(tokenizer, template.unscored_prefix(sample.reasoning))
    for begin, end, generated in spans(sample.mask, sample.prompt_len):
        if not generated:
            ids.extend(_encode(tokenizer, template.glue(tokenizer.decode(sample.tokens[begin:end],
                                                                         skip_special_tokens=False))))
            continue
        skip = 0
        while skip < len(prefix) and begin + skip < end and sample.tokens[begin + skip] == prefix[skip]:
            skip += 1
        for k, t in enumerate(range(begin, end)):
            student_index.append(t)
            positions.append(-1 if k < skip else len(ids) + k)
        ids.extend(sample.tokens[begin:end])
    return TeacherSequence(ids, start, positions, student_index)


def _decode_matrix(payload: str) -> np.ndarray:
    return np.load(io.BytesIO(base64.b64decode(payload)), allow_pickle=False)


try:  # orjson serializes the [rows, 1] candidate array ~10x faster than json on a list of lists
    import orjson

    def _dumps(body: dict) -> bytes:
        return orjson.dumps(body, option=orjson.OPT_SERIALIZE_NUMPY)

    _loads = orjson.loads
except ImportError:  # pragma: no cover - the training venvs have orjson
    import json

    def _dumps(body: dict) -> bytes:
        def default(x):
            if isinstance(x, np.ndarray):
                return x.tolist()
            raise TypeError(type(x))
        return json.dumps(body, default=default, separators=(",", ":")).encode()

    _loads = json.loads


def request_body(token_ids: Sequence[int], start: int, model: str | None = None) -> dict[str, Any]:
    """``/inference/v1/generate`` body that scores every token from ``start`` on: row i (one candidate, the token
    itself) is token ``start + i``. ``prompt_logprob_start`` is the row *before* it (the causal row that predicts it)."""
    ids = np.asarray(token_ids, dtype=np.int32)
    if not 0 < start < len(ids):
        raise ValueError(f"nothing to score: start {start}, {len(ids)} tokens")
    body: dict[str, Any] = {"token_ids": ids,
                            "sampling_params": {"max_tokens": 1, "temperature": 0.0, "detokenize": False,
                                                "prompt_logprob_token_ids": ids[start:, None],
                                                "prompt_logprob_start": start - 1}}
    if model:
        body["model"] = model
    return body


class TeacherError(RuntimeError):
    pass


@dataclass
class _Server:
    url: str
    inflight: int = 0            # requests
    tokens: int = 0              # sequence tokens in flight (the prefill work queued on this server)
    down_until: float = 0.0      # back off after a 503 / timeout / connection error
    failures: int = 0            # consecutive
    done: int = 0
    errors: int = 0


RETRY_STATUS = (408, 429, 500, 502, 503, 504)


class TeacherClient:
    """Scores samples on vLLM teacher servers.

    - Load balancing: each request goes to the live server with the fewest sequence tokens in flight, at most
      ``concurrency`` requests per server (the rest wait on the client).
    - Robustness: 503 / 5xx / timeouts / connection errors put the server in an exponential back-off and the request
      is retried on another server (``retries`` attempts); 4xx other than 408/429 fail the sample at once.
    - ``urls_file`` (optional) is re-read every 30 s by :meth:`refresh`: new teachers join, removed ones drain.
    - Sequence building (tokenization, cross-tokenizer alignment) and JSON encoding run in a thread pool so the
      producer's event loop keeps serving the student streams.
    """

    def __init__(self, urls: Sequence[str], tokenizer, template: str | TeacherTemplate = "qwen3", *,
                 teacher_tokenizer=None, chunks: str = "mask", concurrency: int = 32, timeout: float = 600.0,
                 model: str | None = None, retries: int = 8, name: str | None = None, urls_file: str | None = None,
                 threads: int = 4):
        """``template``: a ``TEMPLATES`` name / ``TeacherTemplate`` (same tokenizer), or ``"cross"`` with
        ``teacher_tokenizer`` for a teacher with another vocabulary (``ohara.opd.xtok``). ``concurrency`` is per
        server; ``timeout`` per attempt."""
        self.tokenizer = tokenizer
        self.cross = template == "cross"
        if self.cross:
            from ohara.opd.xtok import CrossTokenizerTemplate, build_cross_sequence, token_bytes

            cross = CrossTokenizerTemplate(teacher_tokenizer, chunks=chunks)
            token_bytes(tokenizer), token_bytes(teacher_tokenizer)  # build the byte tables once, not in a worker race
            self.template = None
            self.build = lambda sample: build_cross_sequence(sample, tokenizer, cross)
        else:
            self.template = TEMPLATES[template] if isinstance(template, str) else template
            self.build = lambda sample: build_teacher_sequence(sample, tokenizer, self.template)
        self.name = name or ("cross" if self.cross else self.template.name)
        self.urls_file = urls_file
        self.concurrency, self.timeout, self.model, self.retries = concurrency, timeout, model, retries
        self.servers: dict[str, _Server] = {}
        self.urls = urls
        self._read_at = 0.0
        self._cond: asyncio.Condition | None = None
        self._pool = None
        self._threads = threads
        self.stats = {"requests": 0, "retries": 0, "failed": 0, "build_s": 0.0, "wait_s": 0.0, "http_s": 0.0}

    # -- servers ----------------------------------------------------------------------------------

    @property
    def urls(self) -> list[str]:
        return list(self.servers)

    @urls.setter
    def urls(self, urls: Sequence[str]) -> None:
        keep = [u.strip().rstrip("/") for u in urls if u.strip()]
        self.servers = {u: self.servers.get(u) or _Server(u) for u in dict.fromkeys(keep)}

    def refresh(self) -> bool:
        """Re-read ``urls_file`` (teachers that come online after the run started, or restarted on a new port);
        True if any server is known. Requests in flight on a removed server finish normally."""
        import time
        from pathlib import Path

        if self.urls_file and time.time() - self._read_at > 30:
            self._read_at = time.time()
            p = Path(self.urls_file)
            if p.exists():
                urls = p.read_text().splitlines()
                if any(u.strip() for u in urls):
                    self.urls = urls
                    self._wake()
        return bool(self.servers)

    def _wake(self) -> None:
        cond = self._cond
        if cond is None:
            return

        async def notify():
            async with cond:
                cond.notify_all()
        try:
            asyncio.get_running_loop().create_task(notify())
        except RuntimeError:  # no loop in this thread
            pass

    def _pick(self, now: float) -> _Server | None:
        best = None
        for s in self.servers.values():
            if s.inflight < self.concurrency and s.down_until <= now and (best is None or s.tokens < best.tokens):
                best = s
        return best

    async def _acquire(self, tokens: int) -> _Server:
        import time

        if self._cond is None:
            self._cond = asyncio.Condition()
        async with self._cond:
            while True:
                if not self.servers:
                    self.refresh()
                now = time.monotonic()
                server = self._pick(now)
                if server is not None:
                    server.inflight += 1
                    server.tokens += tokens
                    return server
                # All busy or backing off: wait for a release, or until the earliest back-off ends.
                waits = [s.down_until - now for s in self.servers.values() if s.down_until > now]
                try:
                    await asyncio.wait_for(self._cond.wait(), timeout=min(waits + [5.0]))
                except asyncio.TimeoutError:
                    self.refresh()

    async def _release(self, server: _Server, tokens: int, ok: bool) -> None:
        import time

        server.inflight -= 1
        server.tokens -= tokens
        if ok:
            server.failures, server.down_until = 0, 0.0
            server.done += 1
        else:
            server.failures += 1
            server.errors += 1
            server.down_until = time.monotonic() + min(2.0 ** server.failures, 60.0)
        async with self._cond:
            self._cond.notify_all()

    # -- scoring ----------------------------------------------------------------------------------

    def request(self, seq) -> dict[str, Any]:
        return request_body(seq.token_ids, seq.start, self.model)

    def _prepare(self, sample: Sample):
        seq = self.build(sample)
        return seq, _dumps(self.request(seq))

    async def _run(self, fn, *args):
        if self._threads <= 0:
            return fn(*args)
        if self._pool is None:
            from concurrent.futures import ThreadPoolExecutor

            self._pool = ThreadPoolExecutor(self._threads, thread_name_prefix=f"teacher-{self.name}")
        return await asyncio.get_running_loop().run_in_executor(self._pool, fn, *args)

    async def _post(self, session, body: bytes, tokens: int) -> dict[str, Any]:
        import time

        import aiohttp

        last = "no attempt"
        for attempt in range(self.retries + 1):
            began = time.perf_counter()
            server = await self._acquire(tokens)
            self.stats["wait_s"] += time.perf_counter() - began
            began = time.perf_counter()
            ok, retry = False, False
            try:
                async with session.post(f"{server.url}/inference/v1/generate", data=body,
                                        headers={"Content-Type": "application/json"},
                                        timeout=aiohttp.ClientTimeout(total=self.timeout, sock_connect=30)) as r:
                    raw = await r.read()
                    if r.status == 200:
                        ok = True
                        return _loads(raw)
                    last = f"{server.url}: HTTP {r.status}: {raw[:300].decode(errors='replace')}"
                    retry = r.status in RETRY_STATUS
            except (aiohttp.ClientError, asyncio.TimeoutError, ConnectionError) as e:
                last, retry = f"{server.url}: {type(e).__name__}: {str(e)[:200]}", True
            finally:
                self.stats["http_s"] += time.perf_counter() - began
                # A 4xx is the request's fault, not the server's: no back-off.
                await self._release(server, tokens, ok or not retry)
            if not retry:
                break
            self.stats["retries"] += 1
            await asyncio.sleep(min(0.5 * 2 ** attempt, 10.0))
        self.stats["failed"] += 1
        raise TeacherError(f"teacher {self.name}: {last}")

    async def score(self, session, sample: Sample) -> Sample:
        """Fills ``sample.teacher_logprobs``, aligned with ``sample.tokens``: NaN where the teacher gave
        no score (untrained positions and the template's unscored prefix; the packer drops them)."""
        import time

        began = time.perf_counter()
        seq, body = await self._run(self._prepare, sample)
        self.stats["build_s"] += time.perf_counter() - began
        self.stats["requests"] += 1
        payload = await self._post(session, body, len(seq.token_ids))
        matrix = _decode_matrix(payload["prompt_token_id_logprobs"])
        rows = len(seq.token_ids) - seq.start
        if matrix.shape[0] != rows:
            raise TeacherError(f"teacher {self.name}: {matrix.shape[0]} rows for {rows} scored tokens")
        sample.teacher_logprobs = seq.assign(matrix[:, 0], sample)
        sample.info["teacher_unscored"] = seq.unscored
        if hasattr(seq, "stats"):
            sample.info["xtok"] = seq.stats
        sample.info["teacher_tokens"] = len(seq.token_ids)
        return sample
