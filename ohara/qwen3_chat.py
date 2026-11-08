"""Native Qwen3 chat template for SFT and serving: rendering, loss masks and output parsing.

Rendering reproduces the Qwen3 ``chat_template`` (tokenizer of ``Qwen/Qwen3-*``) exactly, so
vLLM/SGLang ``hermes`` tool parsers, BFCL and tau2 work unchanged, and adds one thing: an
optional reasoning-effort line ``reasoning: off|low|medium|high`` at the top of the system
prompt (docs/posttraining_research/opus_sft_recipe.md §3.1).

Packed SFT layout (docs/posttraining_research/opus_sft_recipe.md §3.3, ohara/pretrain/data.py):
every conversation is followed by ``<|endoftext|>`` (151643), the pretraining document
convention, so the model's document mask (``Config.document_mask``) starts a new document after
every EOS. Masks are per token: ``mask[t] = 1`` when token ``t`` is a supervised *target*
(predicted from ``t - 1``).

Supervised (§3.2): every assistant turn after the last real user message (the current agent
loop: thinking, answer, ``<tool_call>`` JSON, ``<|im_end|>`` and the ``\\n`` after it); with
``supervise="all"`` earlier assistant turns too. Masked: system, user, tool responses, the
``<|im_start|>assistant\\n`` header, an empty ``<think>\\n\\n</think>\\n\\n`` prefill
(no-think mode) and the trailing EOS.
"""

from __future__ import annotations

import json
import re
from typing import Any, Mapping, Sequence

ENDOFTEXT, IM_START, IM_END = 151643, 151644, 151645
TOOL_CALL, TOOL_CALL_END = 151657, 151658
TOOL_RESPONSE, TOOL_RESPONSE_END = 151665, 151666
THINK, THINK_END = 151667, 151668
SPECIAL_IDS = (IM_START, IM_END, TOOL_CALL, TOOL_CALL_END, TOOL_RESPONSE, TOOL_RESPONSE_END, THINK, THINK_END)
STOP_IDS = (IM_END, ENDOFTEXT)

EFFORTS = ("off", "low", "medium", "high")
EMPTY_THINK = "<think>\n\n</think>\n\n"
# Budget forcing (§4.4): appended where thinking is cut, in training data and at inference.
BUDGET_PHRASE = "\n\nI have to answer now within my budget.\n</think>\n\n"
# Hindsight effort labels from the kept thinking length in tokens (§4.3).
EFFORT_LIMITS = {"low": 1536, "medium": 6144}
TEMPLATE_VERSION = "qwen3-v1+reasoning-tag"

_TOOLS_HEAD = ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
               "You are provided with function signatures within <tools></tools> XML tags:\n<tools>")
_TOOLS_TAIL = ("\n</tools>\n\nFor each function call, return a json object with function name and "
               "arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n"
               "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>")


def effort_label(think_tokens: int) -> str:
    """``low`` / ``medium`` / ``high`` from a kept trace's thinking length (§4.3)."""
    if think_tokens <= EFFORT_LIMITS["low"]:
        return "low"
    return "medium" if think_tokens <= EFFORT_LIMITS["medium"] else "high"


def _tojson(value: Any) -> str:
    # Jinja's ``tojson`` in transformers: json.dumps(ensure_ascii=False) with ", " / ": ".
    return json.dumps(value, ensure_ascii=False)


def _is_tool_response(message: Mapping[str, Any]) -> bool:
    content = message.get("content")
    return isinstance(content, str) and content.startswith("<tool_response>") and content.endswith("</tool_response>")


def last_query_index(messages: Sequence[Mapping[str, Any]]) -> int:
    """Index of the last user message that is not a wrapped tool response (Qwen3's rule)."""
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if m["role"] == "user" and isinstance(m.get("content"), str) and not _is_tool_response(m):
            return i
    return len(messages) - 1


def with_reasoning_tag(messages: Sequence[Mapping[str, Any]], reasoning: str | None) -> list[dict]:
    """Messages with ``reasoning: <effort>`` as the first line of the system prompt."""
    messages = [dict(m) for m in messages]
    if reasoning is None:
        return messages
    if reasoning not in EFFORTS:
        raise ValueError(f"reasoning must be one of {EFFORTS}, got {reasoning!r}")
    line = f"reasoning: {reasoning}"
    if messages and messages[0]["role"] == "system":
        content = messages[0].get("content") or ""
        messages[0]["content"] = f"{line}\n{content}" if content else line
    else:
        messages.insert(0, {"role": "system", "content": line})
    return messages


def _split_reasoning(message: Mapping[str, Any]) -> tuple[str, str]:
    content = message.get("content") if isinstance(message.get("content"), str) else ""
    reasoning = message.get("reasoning_content")
    if isinstance(reasoning, str):
        return reasoning, content
    if "</think>" in content:
        reasoning = content.split("</think>")[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
        return reasoning, content.split("</think>")[-1].lstrip("\n")
    return "", content


def _tool_calls(message: Mapping[str, Any], content: str) -> str:
    out = []
    for i, call in enumerate(message.get("tool_calls") or []):
        if (i == 0 and content) or i > 0:
            out.append("\n")
        call = call.get("function", call)
        arguments = call["arguments"] if isinstance(call["arguments"], str) else _tojson(call["arguments"])
        out.append('<tool_call>\n{"name": "' + call["name"] + '", "arguments": ' + arguments + "}\n</tool_call>")
    return "".join(out)


def render_segments(messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping] | None = None, *,
                    reasoning: str | None = None, add_generation_prompt: bool = False,
                    supervise: str = "loop") -> list[tuple[str, bool]]:
    """The Qwen3 rendering as ``(text, supervised)`` pieces; their concatenation is the template.

    ``supervise``: ``"loop"`` (assistant turns after the last user query), ``"all"`` or ``"none"``.
    An empty think block that opens a supervised turn is masked (the no-think prefill).
    """
    if supervise not in ("loop", "all", "none"):
        raise ValueError("supervise must be loop, all or none")
    messages = with_reasoning_tag(messages, reasoning)
    out: list[tuple[str, bool]] = []
    first_system = bool(messages) and messages[0]["role"] == "system"
    if tools:
        head = "<|im_start|>system\n"
        if first_system:
            head += (messages[0].get("content") or "") + "\n\n"
        head += _TOOLS_HEAD + "".join("\n" + _tojson(t) for t in tools) + _TOOLS_TAIL + "<|im_end|>\n"
        out.append((head, False))
    elif first_system:
        out.append(("<|im_start|>system\n" + (messages[0].get("content") or "") + "<|im_end|>\n", False))
    last_query = last_query_index(messages)
    for i, m in enumerate(messages):
        role = m["role"]
        content = m.get("content") if isinstance(m.get("content"), str) else ""
        if role == "user" or (role == "system" and i != 0):
            out.append((f"<|im_start|>{role}\n{content}<|im_end|>\n", False))
        elif role == "assistant":
            reasoning_text, content = _split_reasoning(m)
            sup = supervise == "all" or (supervise == "loop" and i > last_query)
            out.append(("<|im_start|>assistant\n", False))
            last = i == len(messages) - 1
            if i > last_query and (last or reasoning_text):
                think = "<think>\n" + reasoning_text.strip("\n") + "\n</think>\n\n"
                out.append((think, sup and think != EMPTY_THINK))
                content = content.lstrip("\n")
            body = content + _tool_calls(m, content) + "<|im_end|>\n"
            out.append((body, sup))
        elif role == "tool":
            text = ""
            if i == 0 or messages[i - 1]["role"] != "tool":
                text += "<|im_start|>user"
            text += "\n<tool_response>\n" + content + "\n</tool_response>"
            if i == len(messages) - 1 or messages[i + 1]["role"] != "tool":
                text += "<|im_end|>\n"
            out.append((text, False))
        elif role != "system":
            raise ValueError(f"unknown role {role!r}")
    if add_generation_prompt:
        out.append(("<|im_start|>assistant\n", False))
        if reasoning == "off":
            out.append((EMPTY_THINK, False))
    return out


def render(messages, tools=None, *, reasoning=None, add_generation_prompt=False) -> str:
    """The Qwen3 chat template as text (``enable_thinking=False`` is ``reasoning="off"``)."""
    return "".join(t for t, _ in render_segments(messages, tools, reasoning=reasoning,
                                                 add_generation_prompt=add_generation_prompt, supervise="none"))


def generation_prompt(messages, tools=None, *, reasoning=None) -> str:
    return render(messages, tools, reasoning=reasoning, add_generation_prompt=True)


def encode(tokenizer, messages, tools=None, *, reasoning=None, supervise="loop", eos=True,
           max_tokens: int | None = None) -> tuple[list[int], list[int]]:
    """Token ids and per-token target mask for one training conversation (+ trailing EOS).

    Tokenizes the whole rendering once and maps supervised character spans onto tokens through
    the offsets, so the ids are exactly ``tokenizer(render(...))``. Never truncates: raises
    ``ValueError`` when longer than ``max_tokens`` so the caller can route or drop the example.
    """
    segments = render_segments(messages, tools, reasoning=reasoning, supervise=supervise)
    text = "".join(t for t, _ in segments)
    spans, pos = [], 0
    for t, sup in segments:
        if sup:
            spans.append((pos, pos + len(t)))
        pos += len(t)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = list(enc["input_ids"]), enc["offset_mapping"]
    mask = [0] * len(ids)
    j = 0
    for k, (start, end) in enumerate(offsets):
        while j < len(spans) and spans[j][1] <= start:
            j += 1
        if j < len(spans) and start >= spans[j][0] and end <= spans[j][1] and end > start:
            mask[k] = 1
    if eos:
        ids.append(ENDOFTEXT)
        mask.append(0)
    if max_tokens is not None and len(ids) > max_tokens:
        raise ValueError(f"conversation has {len(ids)} tokens > {max_tokens}")
    return ids, mask


_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def parse_assistant(text: str, prefilled_think: bool = False) -> dict[str, Any]:
    """Split generated assistant text into ``reasoning_content``, ``content`` and ``tool_calls``.

    ``text`` is what follows ``<|im_start|>assistant\\n`` (stop token removed). With
    ``prefilled_think`` the prompt already opened ``<think>``. Unparsable tool calls stay in
    ``content``. Tool calls come back in OpenAI form with JSON-string arguments.
    """
    reasoning = None
    if prefilled_think and "<think>" not in text:
        text = "<think>" + text
    if "</think>" in text:
        head, text = text.split("</think>", 1)
        reasoning = head.split("<think>", 1)[-1].strip("\n")
        text = text.lstrip("\n")
    elif text.lstrip().startswith("<think>"):  # Ran out of tokens while thinking.
        reasoning = text.split("<think>", 1)[1].strip("\n")
        text = ""
    calls, kept = [], text
    for i, match in enumerate(_TOOL_CALL_RE.finditer(text)):
        try:
            call = json.loads(match.group(1))
            name, arguments = call["name"], call.get("arguments", {})
        except (ValueError, KeyError, TypeError):
            continue
        calls.append({"id": f"call_{i}", "type": "function",
                      "function": {"name": name, "arguments": arguments if isinstance(arguments, str)
                                   else json.dumps(arguments, ensure_ascii=False)}})
        kept = kept.replace(match.group(0), "")
    return {"reasoning_content": reasoning, "content": kept.strip() if calls else kept,
            "tool_calls": calls or None}
