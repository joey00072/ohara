"""Raw rows -> normalized SFT records (docs/posttraining_research/opus_sft_recipe.md §6.1).

A record is a dict::

    {id, source, group, prompt, messages, tools, mode, effort_raw, pass_rate, difficulty,
     verified, teacher, license, meta, variant}

``messages`` are OpenAI/Qwen3 form (``system`` / ``user`` / ``assistant`` with
``reasoning_content`` and ``tool_calls`` [{"type": "function", "function": {"name", "arguments": dict}}]
/ ``tool``), ``tools`` are OpenAI tool schemas, ``mode`` is ``think`` or ``off``, ``group`` keys the
prompt (several samples of one prompt share it), ``prompt`` is the first real user turn (hashing,
dedup, decontamination). Adapters raise ``Reject(reason)`` for rows the source itself marks as
failed or that cannot be converted; every reason is counted by the driver.

Agent formats converted to native tool calls: OpenAI tool-call trajectories (OpenHands, SWE-agent,
OpenCode, Claude Code harnesses: Open-SWE-Traces, Nemotron SWE/Agentic, UltraData, CoderForge),
mini-swe-agent text actions (THOUGHT + one ```bash block; Kwai SWE-smith), terminus JSON batches
(Nemotron-Terminal-Corpus, OpenThoughts-Agent), Toucan ``tool_call`` / ``tool_response`` roles and
Dolci Python-call strings (``f(a=1)``).
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import warnings
from typing import Iterator

import sft_sources as S


class Reject(Exception):
    """A row that is dropped; ``str(exc)`` is the removal reason."""


SWE_BENCH_REPOS = {
    "astropy/astropy", "django/django", "matplotlib/matplotlib", "mwaskom/seaborn", "pallets/flask",
    "psf/requests", "pydata/xarray", "pylint-dev/pylint", "pytest-dev/pytest", "scikit-learn/scikit-learn",
    "sphinx-doc/sphinx", "sympy/sympy",
}
_CLOSED = re.compile(S.CLOSED_TEACHER_RE)

ROLE_MAP = {"system": "system", "developer": "system", "user": "user", "human": "user", "assistant": "assistant",
            "gpt": "assistant", "model": "assistant", "tool": "tool", "function": "tool", "environment": "tool",
            "observation": "tool", "ipython": "tool", "tool_response": "tool"}

# Identity lines of closed-model harnesses: replaced (the trajectories are by open models).
_IDENTITY = [
    (re.compile(r"You are a Claude agent, built on Anthropic's Claude Agent SDK\.?"), "You are a coding agent."),
    (re.compile(r"You are Claude Code, Anthropic's official CLI for Claude\.?"), "You are a coding agent."),
]


# ---------------------------------------------------------------- helpers
def h64(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8", "replace"), digest_size=8).hexdigest()


def norm_text(text: str) -> str:
    """Normalized problem text for exact-match hashing and prompt groups: lower case, alphanumeric
    words only (Unicode letters and digits, so CJK / Arabic / Devanagari prompts keep their text;
    identical to ``[a-z0-9]+`` on ASCII). Must equal ``decontam.normalize_problem``."""
    return " ".join(re.findall(r"[^\W_]+", text.lower()))


def parse(value, python=False):
    """JSON (or Python-repr) strings -> objects; anything else unchanged."""
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8", "replace")
    if isinstance(value, str):
        t = value.strip()
        if t[:1] in "[{":
            try:
                return json.loads(t)
            except (ValueError, RecursionError):
                pass
            if python:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        return ast.literal_eval(t)
                except (ValueError, SyntaxError, MemoryError, RecursionError, TypeError):
                    pass
    return value


def text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(_part_text(p) if isinstance(p, dict) else text(p) for p in content)
    if isinstance(content, dict):
        for key in ("text", "value", "output", "content"):
            if key in content:
                return text(content[key])
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def _part_text(part: dict) -> str:
    """One content part: ``{"type": "text", "text"}``, or a tool result part such as OpenCode's
    ``{"type": "tool-result", "output": {"type": "text", "value"}}``; other parts (images) -> ""."""
    for key in ("text", "value", "output", "content"):
        if key in part:
            return text(part[key])
    return ""


def _fix_types(schema):
    """BFCL-style ``"dict"`` / Python type names -> JSON schema types, recursively."""
    if isinstance(schema, dict):
        out = {}
        for k, v in schema.items():
            if k == "type" and isinstance(v, str):
                v = {"dict": "object", "float": "number", "int": "integer", "list": "array", "str": "string",
                     "bool": "boolean", "tuple": "array", "any": "string"}.get(v, v)
            out[k] = _fix_types(v)
        return out
    if isinstance(schema, list):
        return [_fix_types(v) for v in schema]
    return schema


def norm_tool(tool) -> dict:
    tool = parse(tool)
    if not isinstance(tool, dict):
        raise Reject("bad_tool_schema")
    fn = tool.get("function", tool)
    name = fn.get("name") or fn.get("id") if isinstance(fn, dict) else None  # OpenCode: "id"
    if not name or not isinstance(name, str):
        raise Reject("bad_tool_schema")
    params = parse(fn.get("parameters", fn.get("input_schema", fn.get("inputSchema",
                                                                      {"type": "object", "properties": {}}))))
    if isinstance(params, dict) and isinstance(params.get("jsonSchema"), dict):  # OpenCode inputSchema
        params = params["jsonSchema"]
    if isinstance(params, str) or params is None:
        params = {"type": "object", "properties": {}}
    if isinstance(params, dict):
        params = {k: v for k, v in params.items() if k != "$schema"}
    out = {"name": name}
    if fn.get("description"):
        out["description"] = fn["description"]
    out["parameters"] = _fix_types(params)
    return {"type": "function", "function": out}


def norm_tools(tools) -> list[dict]:
    tools = parse(tools, python=True)
    if tools is None or tools == "" or tools == []:
        return []
    if isinstance(tools, dict):
        tools = [tools]
    if not isinstance(tools, list):
        raise Reject("bad_tool_schema")
    out = [norm_tool(t) for t in tools]
    # OpenCode lists a pseudo-tool "invalid" ("Do not use"); calls to it are then undeclared (dropped).
    return [t for t in out if not (t["function"]["name"] == "invalid"
                                   and t["function"].get("description") == "Do not use")]


def norm_call(call) -> dict:
    call = parse(call, python=True)
    if not isinstance(call, dict):
        raise Reject("bad_tool_call")
    fn = call.get("function", call)
    name = fn.get("name")
    args = fn.get("arguments", fn.get("input", fn.get("parameters", {})))
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except ValueError:
            raise Reject("tool_args_not_json") from None
    if not name or not isinstance(args, dict):
        raise Reject("bad_tool_call")
    return {"type": "function", "function": {"name": name, "arguments": args}}


def split_think(content: str) -> tuple[str | None, str]:
    """``<think>x</think>y`` -> (x, y); no think block -> (None, content). Malformed -> Reject."""
    n_open, n_close = content.count("<think>"), content.count("</think>")
    if n_open == 0 and n_close == 0:
        return None, content
    if n_close != 1 or n_open > 1:
        raise Reject("malformed_think")
    head, tail = content.split("</think>", 1)
    if n_open == 1:
        pre, head = head.split("<think>", 1)
        if pre.strip():
            raise Reject("malformed_think")
    return head.strip("\n"), tail.lstrip("\n")


def norm_messages(raw, python=False) -> list[dict]:
    """Generic OpenAI-ish messages -> normalized messages (consecutive tool results kept in order)."""
    raw = parse(raw, python=python)
    if not isinstance(raw, list) or not raw:
        raise Reject("no_messages")
    out = []
    for m in raw:
        m = parse(m, python=python)
        if not isinstance(m, dict):
            raise Reject("bad_message")
        role = ROLE_MAP.get(str(m.get("role") or m.get("from") or "").lower())
        if role is None:
            raise Reject("unknown_role")
        content = text(m.get("content", m.get("value")))
        if role == "assistant":
            reasoning = m.get("reasoning_content") or m.get("reasoning") or m.get("thinking")
            reasoning = text(reasoning) if reasoning else None
            r2, content = split_think(content)
            if r2 is not None:
                if reasoning:
                    raise Reject("malformed_think")
                reasoning = r2
            msg = {"role": "assistant", "content": content}
            if reasoning is not None:
                msg["reasoning_content"] = reasoning
            calls = parse(m.get("tool_calls"), python=True)
            if calls:
                msg["tool_calls"] = [norm_call(c) for c in (calls if isinstance(calls, list) else [calls])]
            out.append(msg)
        else:
            out.append({"role": role, "content": content})
    return out


def first_user(messages) -> str:
    for m in messages:
        if m["role"] == "user":
            return m["content"]
    return ""


def fix_identity(messages):
    for m in messages:
        if m["role"] == "system":
            for pat, repl in _IDENTITY:
                m["content"] = pat.sub(repl, m["content"])
    return messages


def strip_foreign_tool_prompt(messages):
    """System prompts that describe a non-native call format (XML ``<function ...>``, Hermes
    ``<functions>``): the text from its ``# Tools`` / format section on is removed, since the native
    template restates the tools."""
    for m in messages:
        if m["role"] != "system":
            continue
        c = m["content"]
        for marker in ("\n# Tools", "You are provided with function signatures within <functions>"):
            i = c.find(marker)
            if i >= 0:
                c = c[:i].rstrip()
        m["content"] = c
    return messages


def trim_tail(messages) -> list[dict]:
    """End the conversation at its last assistant turn (drop trailing user/tool turns)."""
    while messages and messages[-1]["role"] != "assistant":
        messages = messages[:-1]
    if not messages:
        raise Reject("no_assistant_turn")
    return messages


def record(src: S.Source, rid: str, messages, tools=None, *, group=None, mode=None, effort_raw="",
           pass_rate=None, difficulty=None, verified=None, teacher=None, meta=None, variant="") -> dict:
    messages = trim_tail(messages)
    prompt = first_user(messages)
    if mode is None:
        mode = "think" if any(m.get("reasoning_content") for m in messages if m["role"] == "assistant") else "off"
    return {"id": rid, "source": src.name, "group": group or h64(norm_text(prompt)), "prompt": prompt,
            "messages": messages, "tools": tools or [], "mode": mode, "effort_raw": effort_raw,
            "pass_rate": pass_rate, "difficulty": difficulty, "verified": verified or {},
            "teacher": teacher or src.teacher, "license": src.license, "meta": meta or {}, "variant": variant}


def no_think_variant(rec: dict, source: str | None = None) -> dict:
    """The same conversation answered without thinking (reasoning stripped)."""
    msgs = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in rec["messages"]]
    out = dict(rec, messages=msgs, mode="off", variant="off")
    out["id"] = rec["id"] + ":off"
    if source:
        out["source"] = source
    return out


def check_teacher(*names):
    for n in names:
        if n and _CLOSED.search(str(n)):
            raise Reject("closed_teacher")


# ---------------------------------------------------------------- adapters
def a_nemotron_math_v2(src, row, ctx) -> Iterator[dict]:
    effort = ctx["file_tag"]  # low / medium / high (from the file name)
    msgs = norm_messages(row["messages"])
    tools = norm_tools(row.get("tools"))
    tir = bool(tools) or any(m.get("tool_calls") for m in msgs)
    meta = parse(row.get("metadata")) or {}
    acc = lambda e, t: (meta.get(f"reason_{e}_{t}") or {}).get("accuracy")  # noqa: E731
    pass_rate = acc(effort, "with_tool" if tir else "no_tool")
    difficulty = acc("low", "no_tool")
    rec = record(src, row.get("uuid") or h64(json.dumps(row["messages"])[:4000]), msgs, tools,
                 group=h64(norm_text(row.get("problem") or first_user(msgs))), mode="think", effort_raw=effort,
                 pass_rate=pass_rate, difficulty=difficulty, verified={"kind": "llm_judge", "passed": True},
                 meta={"data_source": row.get("data_source"), "tir": tir, "license": row.get("license"),
                       "problem": row.get("problem")})
    yield rec
    if effort == "medium" and not tir:
        yield no_think_variant(rec, "math_v2_nothink")


def a_nemotron_messages(src, row, ctx) -> Iterator[dict]:
    """Nemotron SFT rows: ``messages`` with ``reasoning_content``, ``tools``, misc metadata."""
    meta = parse(row.get("metadata")) or {}
    if isinstance(meta, list):
        meta = {}
    check_teacher(meta.get("model"), meta.get("generation_model"), row.get("generator"))
    raw = parse(row["messages"])
    if any(isinstance(m, dict) and m.get("role") == "user" and m.get("content") is None for m in raw):
        raise Reject("missing_prompt")  # IF-Chat-v3 chat split: prompts must be re-fetched from seed sets
    msgs = norm_messages(raw)
    tools = norm_tools(row.get("tools"))
    name = src.name
    effort = {"math_v4": "high", "math_proofs": "high", "cp_python": "high", "cp_cpp": "high",
              "science_v2": "medium", "ml_nemotron": "medium"}.get(name, "chat")
    group = None
    if name.startswith("cp_"):
        group = str(row.get("question_id") or h64(norm_text(first_user(msgs))))
    elif name in ("math_v4",):
        group = h64(norm_text(row.get("problem") or first_user(msgs)))
    elif name == "math_proofs":
        group = h64(norm_text(meta.get("problem") or first_user(msgs)))
    info = {k: row.get(k) for k in ("source", "dataset", "subset", "difficulty", "index", "url", "license",
                                    "prompt_source", "response_policy") if row.get(k) is not None}
    if meta.get("seed_dataset"):
        info["seed_dataset"] = meta["seed_dataset"]
    rec = record(src, str(row.get("uuid") or h64(json.dumps(raw)[:4000])), msgs, tools, group=group,
                 effort_raw=effort, verified={"kind": "card", "passed": True}, meta=info)
    yield rec
    # On/off pairing (§4.5) for IF / chat / safety: an off copy for half the prompts.
    if name in ("ifchat_v3", "safety_v2") and rec["mode"] == "think" and int(rec["group"], 16) % 2 == 0:
        yield no_think_variant(rec)


def _dolci_calls(calls: str) -> list[dict]:
    """``f(a=1, b="x")\\ng(...)`` (Dolci tool-use) -> tool calls."""
    out = []
    try:
        tree = ast.parse(calls.strip())
    except SyntaxError:
        raise Reject("bad_tool_call") from None
    for stmt in tree.body:
        if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
            raise Reject("bad_tool_call")
        call = stmt.value
        name = ast.unparse(call.func)
        try:
            args = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
        except (ValueError, SyntaxError, TypeError):
            raise Reject("bad_tool_call") from None
        if call.args or None in args:
            raise Reject("bad_tool_call")
        out.append({"type": "function", "function": {"name": name, "arguments": args}})
    return out


def a_messages(src, row, ctx) -> Iterator[dict]:
    """HF ``messages`` rows (Dolci, smoltalk2, IH, long-context): think blocks inline or not;
    Dolci tool use: ``functions`` / ``function_calls`` fields and the ``environment`` role."""
    raw = parse(row.get("messages") if row.get("messages") is not None else row.get("conversations"))
    if raw is None and isinstance(row.get("prompt"), (str, list)):  # IH rubrics files
        raw = row.get("prompt")
        if isinstance(raw, str):
            raw = [{"role": "user", "content": raw}]
        if row.get("response") or row.get("chosen"):
            raw = list(raw) + [{"role": "assistant", "content": text(row.get("response") or row.get("chosen"))}]
    if not isinstance(raw, list):
        raise Reject("no_messages")
    tools = []
    fixed = []
    for m in raw:
        m = dict(parse(m) or {})
        if src.name == "synthetic1_code" and isinstance(m.get("content"), str) and m["content"].startswith("<think>n\n"):
            m["content"] = "<think>\n" + m["content"][len("<think>n\n"):]
        if m.get("functions"):
            tools += norm_tools(m["functions"])
        if m.get("function_calls"):
            m["tool_calls"] = _dolci_calls(m["function_calls"])
        fixed.append(m)
    msgs = norm_messages(fixed)
    if src.name == "dolci_tool_use":
        msgs = _split_env(msgs)
        msgs = strip_foreign_tool_prompt(msgs)
    if src.name in ("smoltalk2", "smoltalk2_ml", "lc_longalign"):
        kw = parse(row.get("chat_template_kwargs")) or {}
        if kw.get("xml_tools") or kw.get("python_tools"):
            raise Reject("foreign_tool_format")
        srcname = str(row.get("source") or "")
        check_teacher(srcname)
        if "xlam" in srcname.lower() or "hermes_function" in srcname.lower():
            raise Reject("bfcl_lineage")
    if src.name == "cascade_code":
        if row.get("source") != "opc-sft-stage2":
            raise Reject("cascade_other_source")
        check_teacher(row.get("generator"))
    if src.name == "synthetic1_code" and float(row.get("score") or 0) < 0.9:
        raise Reject("tests_failed")
    if src.name == "magpie_coder":
        if row.get("input_quality") not in (None, "good", "excellent") or int(row.get("repeat_count") or 0) > 0:
            raise Reject("magpie_quality")
        for m in msgs:
            m.pop("reasoning_content", None)
    if src.name in ("dolci_instruct",):
        ds = str(row.get("source_dataset") or row.get("dataset_source") or "")
        check_teacher(ds)
        if re.search(r"(?i)tool|function", ds):
            raise Reject("tool_rows_in_instruct")
    group = str(row["problem_id"]) if src.name == "synthetic1_code" and row.get("problem_id") else None
    mode = None
    if src.name in ("dolci_instruct", "lc_transduction", "dolci_tool_use"):
        mode = "off"
        for m in msgs:
            m.pop("reasoning_content", None)
    meta = {k: str(row.get(k))[:200] for k in ("source_dataset", "domain", "source", "dataset_source")
            if row.get(k) is not None}
    rec = record(src, str(row.get("id") or row.get("uuid") or h64(json.dumps(raw, default=str)[:4000])),
                 msgs, tools, group=group, mode=mode, effort_raw="chat", verified={"kind": "card"}, meta=meta)
    if src.name in ("dolci_think_python", "cascade_code", "synthetic1_code"):
        rec["effort_raw"] = "high"
    elif src.name == "lc_longalign":
        rec["effort_raw"] = "medium"  # long-document QA: thinking up to the medium cap (6k), not chat's 2k
    yield rec
    # Code rows of the Dolci instruct mix also feed the code no-think slice.
    if src.name == "dolci_instruct" and _is_code(rec):
        yield dict(rec, source="code_nothink", id=rec["id"] + ":code")


_CODE_RE = re.compile(r"```(?:python|py|cpp|c\+\+|java|javascript|js|ts|typescript|go|rust|sql|bash|c)\b")


def _is_code(rec) -> bool:
    last = rec["messages"][-1]["content"]
    return bool(_CODE_RE.search(last)) or "code" in str(rec["meta"].get("domain", "")).lower()


def _split_env(msgs):
    """Dolci ``environment`` turns hold one JSON result per line for parallel calls: one tool
    message per call."""
    out = []
    for i, m in enumerate(msgs):
        if m["role"] == "tool" and i and msgs[i - 1].get("tool_calls"):
            n = len(msgs[i - 1]["tool_calls"])
            lines = m["content"].split("\n")
            if n > 1 and len(lines) == n:
                out += [{"role": "tool", "content": ln} for ln in lines]
                continue
        out.append(m)
    return out


# ---- OpenAI-format agent trajectories
def _swe_repo(row) -> str:
    repo = str(row.get("repo") or "")
    if not repo:
        iid = str(row.get("instance_id") or row.get("trajectory_id") or "")
        m = re.match(r"([^_/]+)__([^.]+?)(?:[.-]\w+)*$", iid)
        repo = f"{m.group(1)}/{m.group(2)}" if m else ""
    return re.sub(r"-\d+$", "", repo.lower())


def swe_bench_repo(row) -> bool:
    repo = _swe_repo(row)
    if repo in SWE_BENCH_REPOS:
        return True
    iid = str(row.get("instance_id") or row.get("trajectory_id") or row.get("image") or "").lower()
    return any(r.replace("/", "__") in iid or r.replace("/", "_1776_") in iid for r in SWE_BENCH_REPOS)


_THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", re.S)
_MINI_BASH = re.compile(r"```(?:bash|sh)?\s*\n(.*?)\n```", re.S)
MINI_TOOLS = [{"type": "function", "function": {
    "name": "bash", "description": "Execute a bash command in the repository and return its exit code and output.",
    "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The command."}},
                   "required": ["command"]}}}]
MINI_SYSTEM = ("You are a helpful assistant that can interact with a computer shell to solve programming tasks. "
               "Run one bash command per step with the bash tool. When the task is done, run "
               "`echo MINI_SWE_AGENT_FINAL_OUTPUT && git add -A && git diff --cached`.")


def mini_swe_to_native(raw) -> tuple[list[dict], list[dict]]:
    """mini-swe-agent text protocol (THOUGHT + one ```bash block; observations as user turns
    after the first) -> native bash tool calls."""
    msgs = norm_messages(raw)
    out, seen_user = [], False
    for m in msgs:
        if m["role"] == "system":
            out.append({"role": "system", "content": MINI_SYSTEM})
        elif m["role"] == "user":
            if not seen_user:
                out.append({"role": "user", "content": _strip_mini_instructions(m["content"])})
                seen_user = True
            else:
                if not out or not out[-1].get("tool_calls"):
                    raise Reject("format_error_turn")
                out.append({"role": "tool", "content": m["content"]})
        elif m["role"] == "assistant":
            blocks = _MINI_BASH.findall(m["content"])
            if len(blocks) != 1:
                raise Reject("format_error_turn")
            thought = _MINI_BASH.sub("", m["content"]).strip()
            thought = re.sub(r"^THOUGHT:\s*", "", thought)
            msg = {"role": "assistant", "content": thought,
                   "tool_calls": [{"type": "function", "function": {"name": "bash",
                                                                    "arguments": {"command": blocks[0]}}}]}
            if m.get("reasoning_content"):
                msg["reasoning_content"] = m["reasoning_content"]
            out.append(msg)
        else:
            out.append(m)
    return out, MINI_TOOLS


def _strip_mini_instructions(content: str) -> str:
    """Keep the task statement; drop the protocol instructions (response format, one block per turn)."""
    for marker in ("<instructions>", "## Recommended Workflow", "# Task Instructions"):
        i = content.find(marker)
        if i > 200:
            return content[:i].rstrip()
    return content


def a_openai_traj(src, row, ctx) -> Iterator[dict]:
    name = src.name
    resolved = row.get("resolved", row.get("target"))
    if resolved is not None and not bool(int(resolved)):
        raise Reject("unresolved")
    if row.get("reward") is not None and float(row["reward"]) < 1:
        raise Reject("unresolved")
    if swe_bench_repo(row):
        raise Reject("swe_bench_repo")
    meta = parse(row.get("metadata")) or {}
    if isinstance(meta, list):
        meta = {}
    teacher = None
    tm = meta.get("teacher_model") if isinstance(meta, dict) else None
    if isinstance(tm, dict):
        teacher = tm.get("name")
        effort = tm.get("reasoning_effort") or ""
    else:
        effort = ""
    check_teacher(teacher, row.get("source"), meta.get("generation_model") if isinstance(meta, dict) else None,
                  row.get("model"))
    raw = row.get("messages", row.get("trajectory"))
    if name == "toucan_sft":
        msgs = _toucan_messages(raw)
        tools = norm_tools(row.get("tools"))
    elif name == "swe_smith_kwai" or _looks_mini(raw):
        msgs, tools = mini_swe_to_native(parse(raw, python=True))
    else:
        msgs = norm_messages(raw, python=True)
        tools = norm_tools(row.get("tools"))
        if name == "ultradata_agent":
            msgs = strip_foreign_tool_prompt(msgs)
    fix_identity(msgs)
    for m in msgs:
        if m["role"] == "tool" and "think>" in m["content"]:
            # Sub-agent results (OpenCode task tool) quote the sub-agent's <think> block: drop it.
            m["content"] = _THINK_BLOCK.sub("", m["content"])
    rid = str(row.get("trajectory_id") or row.get("uuid") or row.get("instance_id") or
              h64(json.dumps(raw, default=str)[:4000]))
    group = str(row.get("instance_id") or "") or None
    if name == "coderforge" and not group:
        group = re.sub(r"_run\d+$", "", rid)
    info = {"repo": _swe_repo(row) or None, "instance_id": row.get("instance_id"), "effort": effort or None,
            "harness": ctx.get("harness"), "domain": row.get("domain") or row.get("subset_name"),
            "row_license": row.get("license") if isinstance(row.get("license"), str) else None}
    rec = record(src, rid, msgs, tools, group=group, effort_raw=effort or "agent",
                 verified={"kind": "resolved" if resolved is not None or row.get("reward") is not None else "card",
                           "passed": True},
                 teacher=teacher, meta={k: v for k, v in info.items() if v})
    rec["agentic"] = True
    yield rec


def _looks_mini(raw) -> bool:
    raw = parse(raw, python=True)
    if not isinstance(raw, list) or len(raw) < 3:
        return False
    a = next((m for m in raw if isinstance(m, dict) and m.get("role") == "assistant"), None)
    return bool(a) and not a.get("tool_calls") and "```bash" in text(a.get("content"))


def _toucan_messages(raw) -> list[dict]:
    raw = parse(raw, python=True)
    if not isinstance(raw, list):
        raise Reject("no_messages")
    out: list[dict] = []
    for m in raw:
        role = m.get("role")
        if role == "tool_call":
            call = norm_call(text(m.get("content")))
            if out and out[-1]["role"] == "assistant" and (not out[-1].get("tool_calls") or out[-1].get("_open")):
                out[-1].setdefault("tool_calls", []).append(call)
                out[-1]["_open"] = True
            else:
                out.append({"role": "assistant", "content": "", "tool_calls": [call], "_open": True})
        elif role == "tool_response":
            if out and out[-1].get("_open"):
                out[-1].pop("_open")
            out.append({"role": "tool", "content": text(m.get("content"))})
        else:
            if out and out[-1].get("_open"):
                out[-1].pop("_open")
            out += norm_messages([m])
    for m in out:
        m.pop("_open", None)
    return out


# ---- terminus (JSON command batches) -> native terminal tool
TERMINAL_TOOLS = [{"type": "function", "function": {
    "name": "terminal",
    "description": ("Send keystrokes to an interactive Linux terminal (tmux) and return the screen output. "
                    "Each command's keystrokes are sent verbatim (end commands with a newline; tmux-style "
                    "keys such as C-c are allowed) and the terminal waits `duration` seconds after it. "
                    "Set task_complete to true when the task is finished."),
    "parameters": {"type": "object", "properties": {
        "commands": {"type": "array", "items": {"type": "object", "properties": {
            "keystrokes": {"type": "string"}, "duration": {"type": "number"}}, "required": ["keystrokes"]}},
        "task_complete": {"type": "boolean"}}, "required": ["commands"]}}}]
TERMINAL_SYSTEM = ("You are an AI assistant that solves command-line tasks in a Linux environment using the "
                   "terminal tool. Inspect the output of each command batch before deciding the next one.")


_DECODER = json.JSONDecoder()


def _json_obj(s: str):
    """The first JSON object in ``s`` that looks like a terminus action (extra text around it is
    tolerated, as the harness did)."""
    start = 0
    for _ in range(50):
        i = s.find("{", start)
        if i < 0:
            return None
        try:
            obj, _end = _DECODER.raw_decode(s, i)
            if isinstance(obj, dict) and ("commands" in obj or "analysis" in obj or "task_complete" in obj):
                return obj
        except ValueError:
            pass
        start = i + 1
    return None


_ACTION_START = re.compile(r'\{\s*"(?:analysis|plan|commands|task_complete)"')


def _trailing_action(s: str):
    """(action object, start index) of a terminus action JSON that ends ``s`` (only whitespace
    after it), else None. Some teachers (DeepSeek-V3.2 in Terminal-Corpus) wrote the action at the
    end of the thinking and left the answer empty; the harness parsed the whole response."""
    for m in reversed(list(_ACTION_START.finditer(s))):
        try:
            obj, end = _DECODER.raw_decode(s, m.start())
        except ValueError:
            continue
        if isinstance(obj, dict) and not s[end:].strip():
            return obj, m.start()
        return None  # the last action-looking object is followed by more text: ambiguous
    return None


_LOOSE_DECODER = json.JSONDecoder(strict=False)


def _analysis_in_think(reasoning: str):
    """Terminal-Corpus rows where ``<think>`` replaced the opening ``{"analysis": "``: the thinking
    is the (JSON-escaped) analysis string followed by ``", "plan": ..., "commands": [...]}``.
    Returns the decoded action, or None."""
    try:
        obj, end = _LOOSE_DECODER.raw_decode('{"analysis": "' + reasoning.lstrip())
    except ValueError:
        return None
    if not isinstance(obj, dict) or "commands" not in obj and "task_complete" not in obj:
        return None
    if reasoning.lstrip()[end - len('{"analysis": "'):].strip():
        return None
    return obj


def terminus_to_native(conv) -> list[dict]:
    conv = parse(conv)
    if not isinstance(conv, list) or len(conv) < 2:
        raise Reject("no_messages")
    first = text(conv[0].get("content"))
    m = re.search(r"Task Description:\s*(.*?)\n+Current terminal state:\s*(.*)$", first, re.S)
    if not m:
        raise Reject("terminus_prompt_unparsed")
    screen = re.sub(r"\n\s*\n[\s\n]*$", "\n", m.group(2)).rstrip()
    out = [{"role": "system", "content": TERMINAL_SYSTEM},
           {"role": "user", "content": m.group(1).strip() + "\n\nCurrent terminal state:\n" + screen}]
    for k, msg in enumerate(conv[1:], 1):
        role = msg.get("role") or msg.get("from")
        body = text(msg.get("content", msg.get("value")))
        if role in ("assistant", "gpt"):
            reasoning, rest = split_think(body)
            obj = _json_obj(rest)
            analysis_is_reasoning = False
            if obj is None and reasoning and not rest.strip():
                found = _trailing_action(reasoning)
                if found:
                    obj, cut = found
                    reasoning = reasoning[:cut].rstrip()
                else:
                    obj = _analysis_in_think(reasoning)
                    if obj is not None:
                        reasoning = str(obj.get("analysis") or "").strip()
                        analysis_is_reasoning = True
            if not isinstance(obj, dict) or not isinstance(obj.get("commands", []), list):
                raise Reject("terminus_json_unparsed")
            cmds = [{"keystrokes": str(c.get("keystrokes", "")), "duration": c.get("duration", 1.0)}
                    for c in obj.get("commands", []) if isinstance(c, dict)]
            done = bool(obj.get("task_complete"))
            parts = (str(obj.get("plan") or "").strip(),) if analysis_is_reasoning else \
                (str(obj.get("analysis") or "").strip(), str(obj.get("plan") or "").strip())
            said = "\n\n".join(x for x in parts if x)
            a = {"role": "assistant", "content": said}
            if reasoning is not None:
                a["reasoning_content"] = reasoning
            is_last = k == len(conv) - 1 or all((c.get("role") or c.get("from")) not in ("assistant", "gpt")
                                                for c in conv[k + 1:])
            if not (done and not cmds and is_last):
                args = {"commands": cmds}
                if done:
                    args["task_complete"] = True
                a["tool_calls"] = [{"type": "function", "function": {"name": "terminal", "arguments": args}}]
            out.append(a)
            if done and not cmds and is_last:
                break
        else:
            if not out[-1].get("tool_calls"):
                raise Reject("terminus_turn_order")
            if "parsing errors" in body.lower() or "ERROR:" in body[:200]:
                raise Reject("format_error_turn")
            obs = re.sub(r"^Previous response had warnings:\n.*?\n\n", "", body, flags=re.S)
            obs = re.sub(r"^(Current terminal state:\n)?New Terminal Output:\n?", "", obs)
            out.append({"role": "tool", "content": re.sub(r"\n\s*\n[\s\n]*$", "\n", obs).rstrip()})
    return out


def a_terminus(src, row, ctx) -> Iterator[dict]:
    check_teacher(row.get("model"))
    if row.get("result") not in (None, "", "pass", "passed", 1, 1.0, True) and isinstance(row.get("result"), str):
        raise Reject("unresolved")
    msgs = terminus_to_native(row.get("conversations", row.get("messages")))
    rid = str(row.get("trial_name") or row.get("run_id") or h64(json.dumps(row.get("conversations"), default=str)[:4000]))
    rec = record(src, rid, msgs, TERMINAL_TOOLS, group=h64(norm_text(msgs[1]["content"][:2000])),
                 effort_raw="agent", verified={"kind": "card"}, teacher=row.get("model"),
                 meta={"task": row.get("task"), "file": ctx.get("file_tag")})
    rec["agentic"] = True
    yield rec


# Aya (human-written prompts and answers): the major languages only; very short answers (single
# words, numbers) and English rows are dropped.
AYA_LANGS = {
    "Standard Arabic", "Bengali", "Simplified Chinese", "Traditional Chinese", "Czech", "Dutch", "French", "German",
    "Greek", "Gujarati", "Hebrew", "Hindi", "Indonesian", "Italian", "Japanese", "Korean", "Marathi", "Western Persian",
    "Polish", "Portuguese", "Romanian", "Russian", "Spanish", "Swahili", "Tamil", "Telugu", "Thai", "Turkish",
    "Ukrainian", "Urdu", "Vietnamese", "Standard Malay",
}
AYA_MIN_ANSWER_CHARS = 40


def a_aya(src, row, ctx) -> Iterator[dict]:
    """CohereLabs/aya_dataset rows: ``inputs`` / ``targets`` / ``language`` -> one no-think turn."""
    if row.get("language") not in AYA_LANGS:
        raise Reject("aya_language")
    prompt, answer = str(row.get("inputs") or "").strip(), str(row.get("targets") or "").strip()
    if len(prompt) < 8 or len(answer) < AYA_MIN_ANSWER_CHARS:
        raise Reject("aya_too_short")
    msgs = [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
    yield record(src, h64(prompt + "\x00" + answer), msgs, mode="off", effort_raw="chat",
                 verified={"kind": "human"}, meta={"language": row.get("language"),
                                                   "annotation_type": row.get("annotation_type")})


def a_rstar(src, row, ctx) -> Iterator[dict]:
    """microsoft/rStar-Coder seed_sft: ``question`` (+ ``starter_code``), ``response`` = thinking
    ``</think>`` answer (no opening tag); only ``is_passed`` rows."""
    if not row.get("is_passed"):
        raise Reject("tests_failed")
    question = str(row.get("question") or "").strip()
    starter = str(row.get("starter_code") or "").strip()
    if not question:
        raise Reject("no_messages")
    prompt = question + ("\n\n" + starter if starter else "")
    reasoning, answer = split_think(str(row.get("response") or ""))
    if reasoning is None or not answer.strip():
        raise Reject("malformed_think")
    msgs = [{"role": "user", "content": prompt},
            {"role": "assistant", "content": answer, "reasoning_content": reasoning}]
    qid = str(row.get("question_id") or h64(norm_text(question)))
    yield record(src, h64(qid + "\x00" + answer[:2000]), msgs, group=qid, mode="think", effort_raw="high",
                 verified={"kind": "tests", "passed": True}, meta={"question_id": qid})


def a_oci(src, row, ctx) -> Iterator[dict]:
    """nvidia/OpenCodeInstruct: ``input`` / ``output``, kept when every generated unit test passes."""
    try:
        score = float(row.get("average_test_score"))
    except (TypeError, ValueError):
        raise Reject("tests_failed") from None
    if score < 1.0:
        raise Reject("tests_failed")
    prompt, answer = str(row.get("input") or "").strip(), str(row.get("output") or "").strip()
    if not prompt or not answer:
        raise Reject("no_messages")
    msgs = [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
    yield record(src, str(row.get("id") or h64(prompt + answer[:2000])), msgs, mode="off", effort_raw="chat",
                 verified={"kind": "tests", "passed": True}, meta={"domain": row.get("domain")})


ADAPTERS = {
    "rstar": a_rstar,
    "oci": a_oci,
    "aya": a_aya,
    "nemotron_math_v2": a_nemotron_math_v2,
    "nemotron_messages": a_nemotron_messages,
    "messages": a_messages,
    "openai_traj": a_openai_traj,
    "terminus": a_terminus,
}
