"""Structural and quality filters, length caps, effort labels, budget truncation, prompt sketches
(docs/posttraining_research/opus_sft_recipe.md §4).

Every check returns a removal reason (str) or None; records are dropped, never truncated.
"""

from __future__ import annotations

import hashlib
import random
import re
import zlib

import numpy as np

# Thinking caps in tokens (§4.1) by the teacher's effort setting / domain; "agent" is per step.
THINK_CAP = {"low": 1536, "medium": 6144, "high": 16384, "xhigh": 16384, "chat": 2048, "agent": 2048}
# Answer (after </think>) caps in tokens by domain (§4.1); chat: the 2x-median rule in select.
ANSWER_CAP = {"math": 1536, "code": 4096, "general": 8192, "agentic": 8192, "long": 1 << 30, "budget": 4096}
RESTARTS_PER_1K = 15
REPEAT_N, REPEAT_MAX = 20, 3

SPECIAL_RE = re.compile(r"<\|[A-Za-z_]+\|>|</?think>|</?tool_call>|</?tool_response>")
RESTART_RE = re.compile(r"\b(?:wait|alternatively|hmm+|hold on|on second thought|let me re-?(?:check|think|consider|examine))\b",
                        re.I)


def structural(messages, tools) -> str | None:
    """Roles, tool call / response pairing, a final assistant answer, declared tool names."""
    if not messages or messages[-1]["role"] != "assistant":
        return "no_final_assistant"
    if not any(m["role"] == "user" for m in messages):
        return "no_user_turn"
    names = {t["function"]["name"] for t in tools or []}
    pending = 0
    for i, m in enumerate(messages):
        role = m["role"]
        if role == "system" and i != 0:
            return "system_not_first"
        if role == "tool":
            if pending <= 0:
                return "tool_without_call"
            pending -= 1
            continue
        if pending > 0 and role != "tool":
            return "call_without_response"
        if role == "assistant":
            calls = m.get("tool_calls") or []
            for c in calls:
                if names and c["function"]["name"] not in names:
                    return "undeclared_tool"
            pending = len(calls)
            if not calls and not (m.get("content") or "").strip():
                return "empty_assistant_turn"
    last = messages[-1]
    if last.get("tool_calls"):
        # Ends on a tool call (agents finishing with a submit / finish call): allowed when the call
        # is a terminal action; otherwise the trajectory was cut.
        call = last["tool_calls"][-1]["function"]
        terminal = call["name"] in ("finish", "submit", "attempt_completion", "task_complete") or \
            (call["name"] == "terminal" and call["arguments"].get("task_complete")) or \
            "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in str(call["arguments"]) or \
            "MINI_SWE_AGENT_FINAL_OUTPUT" in str(call["arguments"])
        if not terminal:
            return "ends_on_tool_call"
    return None


def control_tokens(messages, tools) -> str | None:
    for m in messages:
        for key in ("content", "reasoning_content"):
            v = m.get(key)
            if v and SPECIAL_RE.search(v):
                return "control_tokens_in_text"
        for c in m.get("tool_calls") or []:
            if SPECIAL_RE.search(str(c["function"]["arguments"])):
                return "control_tokens_in_text"
    if tools and SPECIAL_RE.search(str(tools)):
        return "control_tokens_in_text"
    return None


def repeated_ngram(text: str, n: int = REPEAT_N, limit: int = REPEAT_MAX) -> bool:
    """A word n-gram that occurs >= ``limit`` times (looping)."""
    words = text.split()
    if len(words) < n * limit:
        return False
    h = np.array([zlib.crc32(w.encode("utf-8", "replace")) for w in words], dtype=np.uint64)
    # Polynomial rolling hash over n words (mod 2^64).
    base = np.uint64(1000003)
    acc = np.zeros(len(words) - n + 1, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for k in range(n):
            acc = acc * base + h[k:k + len(acc)]
    _, counts = np.unique(acc, return_counts=True)
    return bool(counts.max() >= limit)


def restarts_per_1k(text: str, tokens: int) -> float:
    return len(RESTART_RE.findall(text)) * 1000.0 / max(tokens, 1)


def think_quality(reasoning: str, tokens: int) -> str | None:
    if repeated_ngram(reasoning):
        return "repeated_20gram"
    if tokens >= 200 and restarts_per_1k(reasoning, tokens) > RESTARTS_PER_1K:
        return "too_many_restarts"
    return None


def truncated(domain: str, final: dict, meta: dict) -> bool:
    """The teacher hit its length limit: no final answer (math: no boxed answer when one is
    expected; code: an unclosed code fence)."""
    content = (final.get("content") or "").strip()
    if final.get("tool_calls"):
        return False
    if not content:
        return True
    if content.count("```") % 2 == 1:
        return True
    if domain == "math" and meta.get("problem") is not None and "\\boxed" not in content and "boxed{" not in content:
        return meta.get("expects_boxed", True)
    return False


# ---------------------------------------------------------------- effort / budget truncation
def stable_unit(key: str, salt: str = "") -> float:
    """Deterministic uniform [0, 1) from a key."""
    d = hashlib.blake2b((salt + key).encode(), digest_size=8).digest()
    return int.from_bytes(d, "little") / 2**64


def reasoning_tag(effort: str, mode: str, key: str, drop_rate: float = 0.10) -> str | None:
    """The system-prompt tag: ``off`` for no-think; for think samples the hindsight label, dropped
    (None: the model's default is medium) for ``drop_rate`` of them."""
    if mode == "off":
        return "off"
    return None if stable_unit(key, "notag") < drop_rate else effort


def budget_cut(think_tokens: int, key: str, lo: int = 256, hi_frac: float = 0.7) -> int | None:
    """Budget B in [lo, 0.7 * len] thinking tokens (§4.4), or None if the trace is too short."""
    hi = int(hi_frac * think_tokens)
    if hi <= lo:
        return None
    return lo + int(stable_unit(key, "budget") * (hi - lo))


# ---------------------------------------------------------------- prompt sketches (dedup)
_PERM = np.random.default_rng(1234).integers(1, (1 << 61) - 1, size=(2, 32), dtype=np.int64).astype(np.uint64)
MERSENNE = np.uint64((1 << 61) - 1)
BANDS, ROWS = 8, 4


def minhash_bands(text: str, shingle: int = 5) -> list[str]:
    """MinHash (32 permutations over word 5-gram shingles) as 8 band keys of 4 rows: two prompts
    share a band key with high probability when their Jaccard similarity is >= ~0.7."""
    words = re.findall(r"\w+", text.lower())
    if len(words) < shingle:
        return [hashlib.blake2b(" ".join(words).encode(), digest_size=8).hexdigest()]
    sh = np.array(sorted({zlib.crc32(" ".join(words[i:i + shingle]).encode()) for i in range(len(words) - shingle + 1)}),
                  dtype=np.uint64)
    with np.errstate(over="ignore"):
        vals = (sh[:, None] * _PERM[0][None, :] + _PERM[1][None, :]) % MERSENNE
    mins = vals.min(axis=0)
    return [hashlib.blake2b(mins[b * ROWS:(b + 1) * ROWS].tobytes() + bytes([b]), digest_size=8).hexdigest()
            for b in range(BANDS)]


def p25_shortest(lengths: list[int], k: int) -> list[int]:
    """Indices of the k shortest samples at or above the 25th percentile of the lengths (STOP,
    §4.2): never the absolute minimum when N >= 4."""
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i], i))
    if len(lengths) >= 4:
        q = float(np.percentile(lengths, 25))
        order = [i for i in order if lengths[i] >= q]
    return order[:k]


def rng_for(key: str) -> random.Random:
    return random.Random(int(hashlib.blake2b(key.encode(), digest_size=8).hexdigest(), 16))
