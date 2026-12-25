"""Student rollouts on vLLM engines (one single-GPU ``vllm serve`` per GPU, ``ohara_vllm`` plugin).

Token in, token out: ``POST /inference/v1/generate`` with the prompt ids, sampled ids and their
log-probs back (``logprobs=0``: the sampled token only). Requests go to the engine with the fewest
requests in flight. Engines can be paused / resumed around a weight update (``/pause?mode=keep``,
``/resume``, ``VLLM_SERVER_DEV_MODE=1``): requests in flight keep their KV and continue on the new
weights (PipelineRL-style), and each completion reports ``weight_versions`` spans.
"""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass
from typing import Any, Sequence

from ohara import qwen3_chat
from ohara.opd.types import Completion, Sample

# Qwen3 recommended decode (model card): thinking T 0.6 / top-p 0.95, off T 0.7 / top-p 0.8. OPD samples
# at T = 1 by default: the reverse-KL estimator is unbiased only for samples from the policy itself.
SAMPLING = {"temperature": 1.0, "top_p": 1.0}


@dataclass
class Engine:
    url: str
    inflight: int = 0


class StudentClient:
    def __init__(self, urls: Sequence[str], *, sampling: dict[str, Any] | None = None, timeout: float = 7200.0,
                 per_engine: int = 256):
        self.engines = [Engine(u.rstrip("/")) for u in urls]
        self.sampling = dict(SAMPLING if sampling is None else sampling)
        self.timeout = timeout
        self.slots = asyncio.Semaphore(per_engine * len(self.engines))
        self.paused = asyncio.Event()
        self.paused.set()  # set = running
        self.aborted = 0  # requests re-queued after an abort-mode weight sync

    def _pick(self) -> Engine:
        low = min(e.inflight for e in self.engines)
        return random.choice([e for e in self.engines if e.inflight == low])

    async def generate(self, session, prompt_ids: list[int], *, max_tokens: int, **overrides) -> Completion:
        body = {"token_ids": list(prompt_ids),
                "sampling_params": {**self.sampling, **overrides, "max_tokens": int(max_tokens), "logprobs": 0,
                                    "detokenize": False, "skip_special_tokens": False,
                                    "stop_token_ids": list(qwen3_chat.STOP_IDS)}}
        async with self.slots:
            await self.paused.wait()
            engine = self._pick()
            engine.inflight += 1
            try:
                for attempt in range(30):  # 503 while an engine is paused for a weight update
                    async with session.post(f"{engine.url}/inference/v1/generate", json=body,
                                            timeout=self.timeout) as response:
                        if response.status == 503:
                            await asyncio.sleep(min(2.0 * (attempt + 1), 10.0))
                            continue
                        if response.status != 200:
                            raise RuntimeError(f"{engine.url}: HTTP {response.status}: {(await response.text())[:500]}")
                        payload = await response.json()
                    choice = payload["choices"][0]
                    if choice.get("finish_reason") == "abort":  # aborted by a weight sync: re-queue the prompt
                        self.aborted += 1
                        await self.paused.wait()
                        continue
                    break
                else:
                    raise RuntimeError(f"{engine.url}: still unavailable")
            finally:
                engine.inflight -= 1
        return parse_choice(choice)

    async def post_all(self, session, path: str, body: dict | None = None) -> list[Any]:
        async def one(e):
            async with session.post(f"{e.url}{path}", json=body or {}, timeout=self.timeout) as r:
                if r.status != 200:
                    raise RuntimeError(f"{e.url}{path}: HTTP {r.status}: {(await r.text())[:300]}")
                return await r.json(content_type=None)
        return await asyncio.gather(*(one(e) for e in self.engines))


def parse_choice(choice: dict[str, Any]) -> Completion:
    ids = list(choice.get("token_ids") or [])
    content = ((choice.get("logprobs") or {}).get("content")) or []
    logprobs = [float(c["logprob"]) for c in content]
    if len(logprobs) != len(ids):
        raise ValueError(f"engine returned {len(logprobs)} logprobs for {len(ids)} tokens")
    reason = choice.get("finish_reason") or "stop"
    reason = reason if reason in ("length", "abort") else "stop"
    return Completion(ids, logprobs, reason, choice.get("weight_versions"))


@dataclass
class Prompt:
    """One OPD prompt: messages without the reasoning line, optional tools, the student's mode."""
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None
    reasoning: str
    domain: str
    task_id: str
    max_tokens: int
    answer: Any = None            # optional reference (verifiable rewards / logging only)


async def rollout_single_turn(client: StudentClient, session, tokenizer, prompt: Prompt, *, group: str) -> Sample:
    """One assistant turn: ``generation_prompt`` (with the off-mode empty think prefill) + completion."""
    text = qwen3_chat.generation_prompt(prompt.messages, prompt.tools, reasoning=prompt.reasoning)
    ids = list(tokenizer.encode(text, add_special_tokens=False))
    out = await client.generate(session, ids, max_tokens=prompt.max_tokens)
    n = len(out.token_ids)
    sample = Sample(tokens=ids + out.token_ids, mask=[0] * len(ids) + [1] * n,
                    logprobs=[0.0] * len(ids) + out.logprobs, prompt_len=len(ids),
                    messages=prompt.messages, tools=prompt.tools, reasoning=prompt.reasoning,
                    domain=prompt.domain, task_id=prompt.task_id, group=group,
                    truncated=out.finish_reason != "stop")
    sample.info["weight_versions"] = out.weight_versions
    return sample
