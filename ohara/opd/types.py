"""Data types shared by the OPD rollout driver, the agent harness, teacher scoring and the trainer.

A :class:`Sample` is one token sequence to train on, in the *student's* rendering (native Qwen3
template + ``reasoning:`` line, ``ohara.qwen3_chat``):

    tokens = tokens[:prompt_len]  (student prompt: system with the reasoning line, tools, user, ...)
           + tokens[prompt_len:]  (everything after: generated assistant tokens, and for agent
                                   trajectories the tool responses / next assistant headers in between)

``mask[t] = 1`` where token ``t`` was sampled from the student (the trained positions); prompt,
tool responses and template glue are 0. The teacher scores ``teacher_prompt + tokens[prompt_len:]``
where ``teacher_prompt`` is ``messages`` / ``tools`` rendered in the teacher's own template
(``ohara.opd.teacher``): the continuation is identical token ids, so positions align by construction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Protocol


@dataclass
class Completion:
    """One generation from the student engine. ``token_ids`` includes the stop token when
    ``finish_reason == "stop"``; ``logprobs`` are the engine's log-probs of ``token_ids``."""
    token_ids: list[int]
    logprobs: list[float]
    finish_reason: str  # "stop" | "length" | "abort"
    weight_versions: list[dict[str, Any]] | None = None  # vLLM spans of the weight version per output token


class Generate(Protocol):
    def __call__(self, prompt_ids: list[int], *, max_tokens: int) -> Awaitable[Completion]: ...


@dataclass
class Sample:
    tokens: list[int]
    mask: list[int]
    logprobs: list[float]                # rollout-engine log-probs where mask == 1, else 0.0
    prompt_len: int
    messages: list[dict[str, Any]]       # the initial prompt messages (no reasoning line; system optional)
    tools: list[dict[str, Any]] | None
    reasoning: str                       # off | low | medium | high
    domain: str = ""
    task_id: str = ""
    group: str = ""                      # samples of the same prompt share a group
    reward: float | None = None          # optional outcome reward (verifiable tasks / SWE tests)
    truncated: bool = False              # hit the token / turn budget without finishing
    teacher_logprobs: list[float] | None = None   # filled by teacher scoring, aligned with ``tokens``
    teacher_topk: list[list[tuple[int, float]]] | None = None  # optional, positions with mask == 1
    info: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not (len(self.tokens) == len(self.mask) == len(self.logprobs)):
            raise ValueError("tokens, mask and logprobs must have the same length")
        if not 0 < self.prompt_len <= len(self.tokens):
            raise ValueError("prompt_len out of range")
        if any(self.mask[: self.prompt_len]):
            raise ValueError("prompt tokens cannot be trained")

    @property
    def num_trained(self) -> int:
        return sum(self.mask)


GenerateFn = Callable[..., Awaitable[Completion]]
