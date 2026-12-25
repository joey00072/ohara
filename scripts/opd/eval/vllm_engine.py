"""The suite's engine contract (``scripts/eval/posttrain/engines.py``) on vLLM student servers.

``VLLMEngine(urls).generate(prompts, max_new_tokens=..., temperature=..., top_p=..., seed=...)`` sends every
prompt (token ids) to ``POST <url>/inference/v1/generate`` (the OPD student endpoint, ``serve_student.sh``) and
returns ``Generation`` objects, so ``posttrain.engines.chat`` and every chat task run unchanged. One background
asyncio loop serves all callers (the watcher runs several tasks in threads at once); each server takes at most
``per_engine`` requests (its ``--max-num-seqs``) and the rest wait client-side, so a free slot on any GPU takes
the next request (dynamic load balancing across the 4 single-GPU servers).

Decode: the suite's sampling (``posttrain.tasks.CHAT_SAMPLING``, passed in by the tasks) plus
``presence_penalty`` (default 1.0, what ``posttrain_suite.sbatch`` sets for chat mode via
``OHARA_SERVE_PRESENCE_PENALTY``; vLLM, like ``ohara.serve``, applies it to generated tokens only).
Forced thinking budgets (``max_thinking_tokens``) and stop strings are not supported (not used by medium chat).
"""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass

STOP_IDS = (151645, 151643)  # <|im_end|>, <|endoftext|> (ohara.qwen3_chat.STOP_IDS)


@dataclass
class Generation:
    token_ids: list
    text: str
    finish_reason: str  # "stop" | "length"
    prompt_tokens: int
    completion_tokens: int


class VLLMEngine:
    def __init__(self, urls, *, presence_penalty=1.0, max_model_len=40960, per_engine=256, timeout=7200.0):
        self.urls = [u.rstrip("/") for u in urls]
        self.presence_penalty = float(presence_penalty)
        self.max_model_len = int(max_model_len)
        self.per_engine = int(per_engine)
        self.timeout = float(timeout)
        self.max_batch = per_engine * len(self.urls)
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True, name="vllm-engine-loop")
        self.thread.start()
        self._call(self._setup())

    def _call(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result()

    async def _setup(self):
        import aiohttp

        self.session = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0),
                                             timeout=aiohttp.ClientTimeout(total=self.timeout))
        self.inflight = [0] * len(self.urls)
        self.slots = asyncio.Semaphore(self.per_engine * len(self.urls))

    async def _one(self, ids, params):
        params = dict(params)
        params["max_tokens"] = max(1, min(int(params["max_tokens"]), self.max_model_len - len(ids) - 1))
        body = {"token_ids": list(ids), "sampling_params": params}
        async with self.slots:
            k = min(range(len(self.urls)), key=lambda i: self.inflight[i])
            self.inflight[k] += 1
            try:
                for attempt in range(60):
                    async with self.session.post(f"{self.urls[k]}/inference/v1/generate", json=body) as response:
                        if response.status == 503:  # transient (e.g. still warming up)
                            await asyncio.sleep(min(2.0 * (attempt + 1), 10.0))
                            continue
                        if response.status != 200:
                            raise RuntimeError(f"{self.urls[k]}: HTTP {response.status}: {(await response.text())[:500]}")
                        payload = await response.json()
                    break
                else:
                    raise RuntimeError(f"{self.urls[k]}: still unavailable")
            finally:
                self.inflight[k] -= 1
        choice = payload["choices"][0]
        out = list(choice.get("token_ids") or [])
        reason = "length" if choice.get("finish_reason") == "length" else "stop"
        return Generation(out, "", reason, len(ids), len(out))

    async def _many(self, prompts, params, seed):
        return await asyncio.gather(*(self._one(p, params | {"seed": int(seed) * 100003 + i})
                                      for i, p in enumerate(prompts)))

    def generate(self, prompts, *, max_new_tokens, temperature=0.0, top_p=1.0, stop_ids=STOP_IDS,
                 stop_strings=None, seed=0, max_thinking_tokens=None):
        if max_thinking_tokens:
            raise NotImplementedError("forced thinking budgets are not supported on the vLLM eval engine")
        if stop_strings:
            raise NotImplementedError("stop strings are not supported on the vLLM eval engine (chat mode only)")
        params = {"temperature": float(temperature), "top_p": float(top_p), "max_tokens": int(max_new_tokens),
                  "presence_penalty": self.presence_penalty, "stop_token_ids": list(stop_ids),
                  "detokenize": False, "skip_special_tokens": False}
        if not prompts:
            return []
        return self._call(self._many(prompts, params, seed))

    def loglikelihood(self, requests):  # noqa: ARG002
        raise NotImplementedError("log-likelihood tasks are not run by the OPD eval watcher")

    def close(self):
        if self.loop.is_running():
            self._call(self.session.close())
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(timeout=10)
