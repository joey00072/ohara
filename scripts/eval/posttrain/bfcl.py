"""BFCL (Berkeley Function Calling Leaderboard v3 data) single-turn AST evaluation, ported from
``bfcl_eval``'s ``ast_checker`` (gorilla-llm/gorilla, berkeley-function-call-leaderboard) without
importing it (the package pins its own deps and is not installed in our envs).

Categories: ``simple``, ``multiple`` (one call out of several functions), ``parallel`` (N calls to
one function), ``parallel_multiple``, their ``live_*`` versions, and ``irrelevance`` /
``live_irrelevance`` (pass iff the model makes no tool call). Python only (no java/javascript,
no exec/REST/SQL, no multi-turn: that needs BFCL's stateful API simulators).

Tools are given natively (Qwen3 ``# Tools`` block, Hermes ``<tool_call>`` JSON), in the
OpenAI form BFCL's FC handlers build: BFCL types -> JSON schema types (``dict`` -> ``object``,
``float`` -> ``number``, ``tuple`` -> ``array``, ``any`` -> ``string``), dots in function
names -> ``_`` (OpenAI's name pattern), and the description suffix BFCL adds for Python.

Checker rules (BFCL ``simple_function_checker`` / ``parallel_function_checker_no_order``):
function name; every required parameter present; no parameter outside the schema; each value
of the schema type (an int is accepted for float; a tuple/list for arrays) and among the
possible answers (strings compared after BFCL's ``standardize_string``: lower case, no spaces or
``,./-_*^``, ``'`` -> ``"``; lists elementwise; dicts key by key); an omitted optional
parameter must have ``""`` among its possible answers. Parallel: every expected call matches a
distinct produced call and the counts are equal (any order).
"""

from __future__ import annotations

import json
import re

PYTHON_NOTE = " Note that the provided function is in Python 3 syntax."
TYPE_MAP = {"integer": "integer", "number": "number", "float": "number", "string": "string",
            "boolean": "boolean", "bool": "boolean", "array": "array", "list": "array", "dict": "object",
            "object": "object", "tuple": "array", "any": "string", "byte": "integer", "short": "integer",
            "long": "integer", "double": "number", "char": "string"}


def tool_name(name):
    return re.sub(r"\.", "_", name)


def _schema(node):
    if not isinstance(node, dict):
        return node
    out = {}
    for key, value in node.items():
        if key == "type" and isinstance(value, str):
            out[key] = TYPE_MAP.get(value, value)
        elif key == "properties" and isinstance(value, dict):
            out[key] = {k: _schema(v) for k, v in value.items()}
        elif key == "items":
            out[key] = _schema(value)
        else:
            out[key] = value
    return out


def to_tools(functions):
    """BFCL function docs -> OpenAI ``tools`` (what the Qwen3 template renders)."""
    tools = []
    for f in functions:
        tools.append({"type": "function", "function": {
            "name": tool_name(f["name"]), "description": (f.get("description") or "") + PYTHON_NOTE,
            "parameters": _schema(f.get("parameters") or {"type": "object", "properties": {}})}})
    return tools


def standardize(text):
    return re.sub(r"[ ,./\-_*^]", "", text).lower().replace("'", '"')


def _type_ok(value, expected):
    if expected in (None, "any"):
        return True
    if expected in ("integer", "long", "short", "byte"):
        return isinstance(value, int) and not isinstance(value, bool)
    if expected in ("float", "number", "double"):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected in ("string", "char"):
        return isinstance(value, str)
    if expected in ("boolean", "bool"):
        return isinstance(value, bool)
    if expected in ("array", "list", "tuple"):
        return isinstance(value, (list, tuple))
    if expected in ("dict", "object"):
        return isinstance(value, dict)
    return True


def _equal(value, candidate, schema=None):
    """One produced value against one possible answer."""
    schema = schema or {}
    if isinstance(candidate, dict) and isinstance(value, dict):
        return _dict_match(value, candidate, schema.get("properties") or {})
    if isinstance(candidate, (list, tuple)) and isinstance(value, (list, tuple)):
        items = schema.get("items") or {}
        return len(value) == len(candidate) and all(_equal(v, c, items) for v, c in zip(value, candidate))
    if isinstance(candidate, str) and isinstance(value, str):
        return standardize(value) == standardize(candidate)
    if isinstance(candidate, bool) or isinstance(value, bool):
        return value is candidate
    if isinstance(candidate, (int, float)) and isinstance(value, (int, float)):
        return float(value) == float(candidate)
    return value == candidate


def _dict_match(value, possible, properties):
    """BFCL nested dict answers: ``{key: [possible values]}``; a key that may be omitted lists ""."""
    for key, item in value.items():
        if key not in possible:
            return False
        options = possible[key] if isinstance(possible[key], list) else [possible[key]]
        if not any(_equal(item, option, properties.get(key)) for option in options if option != ""):
            return False
    return all("" in (options if isinstance(options, list) else [options])
               for key, options in possible.items() if key not in value)


def check_call(function, call, expected):
    """``function``: BFCL doc; ``call``: ``(name, arguments dict)``; ``expected``:
    ``{name: {param: [possible values]}}``. Returns ``(ok, reason)``."""
    name, arguments = call
    expected_name = next(iter(expected))
    if tool_name(name) != tool_name(expected_name):
        return False, f"wrong function {name!r} != {expected_name!r}"
    if not isinstance(arguments, dict):
        return False, "arguments are not an object"
    possible = expected[expected_name]
    params = (function.get("parameters") or {})
    properties = params.get("properties") or {}
    for required in params.get("required") or []:
        if required not in arguments:
            return False, f"missing required {required!r}"
    for key, value in arguments.items():
        if key not in properties:
            return False, f"unexpected parameter {key!r}"
        if key not in possible:
            return False, f"parameter {key!r} not in the possible answer"
        schema = properties[key]
        expected_type = schema.get("type")
        if not _type_ok(value, expected_type):
            return False, f"{key!r}: type {type(value).__name__} != {expected_type}"
        options = possible[key]
        if not any(_equal(value, option, schema) for option in options if option != ""):
            return False, f"{key!r}: {json.dumps(value)[:100]} not in {json.dumps(options)[:200]}"
    for key, options in possible.items():
        if key not in arguments and "" not in options:
            return False, f"missing optional-without-default {key!r}"
    return True, "ok"


def parse_calls(tool_calls):
    """OpenAI ``tool_calls`` (JSON-string arguments) -> ``[(name, arguments)]``; None if any is
    malformed."""
    out = []
    for call in tool_calls or []:
        function = call.get("function", call)
        arguments = function.get("arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except ValueError:
                return None
        out.append((function.get("name", ""), arguments))
    return out


def evaluate(category, functions, tool_calls, ground_truth=None):
    """Score one BFCL item. Returns ``(passed, reason)``."""
    calls = parse_calls(tool_calls)
    if "irrelevance" in category:
        return (not calls), ("no call" if not calls else f"{len(calls)} call(s) made")
    if calls is None:
        return False, "malformed tool call arguments"
    if not calls:
        return False, "no tool call"
    if ground_truth is None:  # a calling category without a cached answer: score as failed, do not crash the task
        return False, "no ground truth"
    by_name = {tool_name(f["name"]): f for f in functions}
    if len(calls) != len(ground_truth):
        return False, f"{len(calls)} call(s) != {len(ground_truth)} expected"
    remaining = list(range(len(calls)))
    for expected in ground_truth:
        function = by_name.get(tool_name(next(iter(expected))))
        if function is None:
            return False, "expected function missing from the docs"
        hit, last = None, "no match"
        for k in remaining:
            ok, reason = check_call(function, calls[k], expected)
            if ok:
                hit = k
                break
            last = reason
        if hit is None:
            return False, last
        remaining.remove(hit)
    return True, "ok"
