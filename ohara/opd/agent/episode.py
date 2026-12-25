"""One agent episode -> one append-only :class:`~ohara.opd.types.Sample`.

Token sequence (never re-tokenized; sampled ids are kept exactly as the engine returned them)::

    prompt     tokenizer(generation_prompt(messages, tools, reasoning))           mask 0
    turn k     completion.token_ids (ends with <|im_end|> when finish == stop)    mask 1, engine logprobs
    glue k     "\\n<|im_start|>user"
               + "\\n<tool_response>\\n" + obs + "\\n</tool_response>"  per tool call (one user turn)
               + "<|im_end|>\\n<|im_start|>assistant\\n" (+ EMPTY_THINK when reasoning == "off")  mask 0

The glue is the Qwen3 template's own text (``render_segments``: ``<|im_end|>\\n`` after a turn,
consecutive tool messages merged into one user turn), tokenized on its own; every boundary is a
special token, so in thinking mode the sequence equals ``tokenizer(render(transcript))`` whenever
the sampled ids are the canonical tokenization of their text (tests/test_opd_agent.py). Known
exception, on purpose: with ``reasoning="off"`` every in-loop assistant turn keeps its prefilled
empty think block, while the template drops it from all but the last assistant turn. Training on the
template's form would teach the student no-think tool turns it is never prompted with; keeping the
prefill makes sampling and training see the same tokens (the no-think tool-calling fix).

Episode control: a turn is one generation. A turn without a stop token ends the episode
(``truncated``; ``finish = "length"`` for the per-turn cap, ``"max_tokens"`` for the total). Tool calls run in order; ``submit`` ends the episode.
Unparsable ``<tool_call>`` blocks get a format-error observation (the turn counts). A turn with
no tool call: the task may take it as the answer (code), else the model is nudged once and the
next such turn ends the episode. ``max_tokens_total`` caps the whole sequence (prompt included):
glue that would cross it ends the episode as truncated. Observations of format errors and nudges
are ``tool`` messages too, so the transcript stays one agent loop for the template.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from ohara import qwen3_chat as qc
from ohara.opd.agent import tools as T
from ohara.opd.agent.tasks import Task
from ohara.opd.types import GenerateFn, Sample

FORMAT_ERROR = ("Your last message has a <tool_call> block that could not be parsed. Each tool call must "
                "be <tool_call>\n{\"name\": <tool name>, \"arguments\": <JSON object>}\n</tool_call>.")


def encode(tokenizer, text: str) -> list[int]:
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def glue_text(observations: list[str], reasoning: str) -> str:
    """Template text between an assistant turn's ``<|im_end|>`` and the next turn's first token."""
    text = "\n<|im_start|>user"
    text += "".join(f"\n<tool_response>\n{o}\n</tool_response>" for o in observations)
    text += "<|im_end|>\n<|im_start|>assistant\n"
    return text + (qc.EMPTY_THINK if reasoning == "off" else "")


def _after_think(text: str) -> str:
    return text.split("</think>", 1)[1] if "</think>" in text else text


async def run_episode(task: Task, generate: GenerateFn, tokenizer, *, reasoning: str = "low",
                      max_turns: int = 30, max_tokens_total: int = 32768, max_tokens_turn: int = 4096,
                      scratch: Path | str | None = None, grade_unsubmitted: bool = False,
                      keep_transcript: bool = True) -> Sample:
    """Roll out ``task`` with the student behind ``generate`` and grade it."""
    if reasoning not in qc.EFFORTS:
        raise ValueError(f"reasoning must be one of {qc.EFFORTS}")
    t0 = time.monotonic()
    messages, tools = task.messages(), task.tools
    tokens = encode(tokenizer, qc.generation_prompt(messages, tools, reasoning=reasoning))
    prompt_len = len(tokens)
    mask, logprobs = [0] * prompt_len, [0.0] * prompt_len
    transcript: list[dict[str, Any]] = [dict(m) for m in messages]
    info: dict[str, Any] = {"turns": 0, "tool_calls": 0, "tool_errors": 0, "format_errors": 0, "nudges": 0,
                            "gen_s": 0.0, "tool_s": 0.0}
    finish, truncated, submission, submitted = "max_turns", False, None, False
    sandbox = await task.setup(scratch)
    try:
        for _ in range(max_turns):
            budget = min(max_tokens_turn, max_tokens_total - len(tokens))
            if budget <= 0:
                finish, truncated = "max_tokens", True
                break
            t = time.monotonic()
            comp = await generate(list(tokens), max_tokens=budget)
            info["gen_s"] += time.monotonic() - t
            info["turns"] += 1
            ids = list(comp.token_ids)
            if len(comp.logprobs) != len(ids):
                raise ValueError("completion logprobs and token_ids differ in length")
            tokens += ids
            mask += [1] * len(ids)
            logprobs += [float(x) for x in comp.logprobs]
            stopped = comp.finish_reason == "stop" and bool(ids) and ids[-1] in qc.STOP_IDS
            text = tokenizer.decode(ids[:-1] if stopped else ids, skip_special_tokens=False)
            # Off mode prefilled the whole empty think block, so the text holds no think markup.
            parsed = qc.parse_assistant(text)
            msg = {"role": "assistant", "content": parsed["content"] or ""}
            if parsed["reasoning_content"] is not None or reasoning != "off":
                msg["reasoning_content"] = parsed["reasoning_content"] or ""
            if parsed["tool_calls"]:
                msg["tool_calls"] = parsed["tool_calls"]
            transcript.append(msg)
            if not stopped:
                finish = ("abort" if comp.finish_reason == "abort" else
                          "max_tokens" if len(tokens) >= max_tokens_total else "length")
                truncated = True
                break
            if stopped and ids[-1] != qc.IM_END:  # <|endoftext|>: the model closed the document
                finish = "eos"
                break

            calls = parsed["tool_calls"] or []
            observations: list[str] = []
            if _after_think(text).count("<tool_call>") > len(calls):
                info["format_errors"] += 1
                observations.append(FORMAT_ERROR)
            t = time.monotonic()
            for call in calls:
                info["tool_calls"] += 1
                obs = await T.execute(call, sandbox, tools)
                info["tool_errors"] += obs.error
                if obs.submitted:
                    submitted, submission = True, await task.submission(sandbox, obs.arguments or {})
                    break
                observations.append(obs.text)
            info["tool_s"] += time.monotonic() - t
            if submitted:
                finish = "submit"
                break
            if not observations:  # no tool call at all
                answer = task.answer_submission(parsed["content"] or "")
                if answer is not None:
                    finish, submitted, submission = "answer", True, answer
                    break
                if info["nudges"]:
                    finish = "no_action"
                    break
                info["nudges"] += 1
                observations.append(task.nudge)
            glue = encode(tokenizer, glue_text(observations, reasoning))
            if len(tokens) + len(glue) >= max_tokens_total:
                finish, truncated = "max_tokens", True
                break
            tokens += glue
            mask += [0] * len(glue)
            logprobs += [0.0] * len(glue)
            transcript += [{"role": "tool", "content": o} for o in observations]
        else:
            truncated = True

        reward, grade_info = 0.0, {"graded": False}
        if submitted or grade_unsubmitted:
            if submission is None:
                submission = await task.submission(sandbox, {})
            t = time.monotonic()
            reward, grade_info = await task.grade(sandbox, submission)
            grade_info = {"graded": True, "grade_s": time.monotonic() - t, **grade_info}
    finally:
        sandbox.cleanup()
    info.update(finish=finish, submitted=submitted, grade=grade_info, wall_s=time.monotonic() - t0)
    if keep_transcript:
        info["transcript"] = transcript
    return Sample(tokens=tokens, mask=mask, logprobs=logprobs, prompt_len=prompt_len, messages=messages,
                  tools=tools, reasoning=reasoning, domain=task.domain, task_id=task.id, group=task.id,
                  reward=float(reward), truncated=truncated, info=info)
