"""Agent tools: OpenAI-format schemas and their executors over a :class:`Sandbox`.

* ``bash(command)``: one stateless ``bash -c`` in the working copy; the observation is
  ``<returncode>N</returncode>\\n<output>\\n...\\n</output>`` (output capped head + tail).
* ``str_replace_editor(command, path, ...)``: the SWE-agent / OpenHands editor, minimal subset:
  ``view`` (``cat -n`` numbering, ``view_range=[start, end]`` with ``end=-1`` for EOF; a directory
  lists two levels, hidden entries skipped), ``create`` (refuses to overwrite), ``str_replace``
  (``old_str`` must occur exactly once), ``insert`` (``new_str`` after line ``insert_line``, 0 = top).
  No ``undo_edit``: it adds state and small models rarely use it well. Runs in the harness process
  on paths confined to the sandbox root (relative paths are relative to the working copy).
* ``submit`` / ``submit(code)``: ends the episode; the task turns it into a submission
  (``tasks.SWETask`` computes ``git diff`` itself, ``tasks.CodeExecTask`` takes the code).

Every executor returns an :class:`Observation`; ``error`` marks calls the model got wrong (bad
JSON, unknown tool, missing argument, failed edit), counted as tool errors in the episode info.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ohara.opd.agent.sandbox import Sandbox, cap_output


def _schema(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": required}}}


BASH = _schema(
    "bash",
    "Run a bash command in the repository directory and return its exit code and output. Each call "
    "is a fresh shell: `cd` and environment variables do not persist between calls. No network "
    "access, no interactive programs (editors, pagers). Long output is truncated in the middle.",
    {"command": {"type": "string", "description": "The bash command to run."}}, ["command"])

EDITOR = _schema(
    "str_replace_editor",
    "View, create and edit files.\n"
    "* `view` shows a file with line numbers (`view_range` [start, end], end -1 for the end of the "
    "file) or lists a directory two levels deep.\n"
    "* `create` writes a new file with `file_text`; it cannot overwrite an existing file.\n"
    "* `str_replace` replaces `old_str` with `new_str`; `old_str` must match exactly one place in "
    "the file, whitespace included.\n"
    "* `insert` inserts `new_str` after line `insert_line` (0 inserts at the top).",
    {"command": {"type": "string", "enum": ["view", "create", "str_replace", "insert"],
                 "description": "The editor command."},
     "path": {"type": "string", "description": "File or directory path (relative to the repository or absolute)."},
     "file_text": {"type": "string", "description": "Content of the new file (`create`)."},
     "old_str": {"type": "string", "description": "Exact text to replace (`str_replace`)."},
     "new_str": {"type": "string", "description": "Replacement (`str_replace`) or text to insert (`insert`)."},
     "insert_line": {"type": "integer", "description": "Insert after this line number (`insert`)."},
     "view_range": {"type": "array", "items": {"type": "integer"},
                    "description": "[start, end] line range for `view`, 1-based, end -1 for EOF."}},
    ["command", "path"])

SUBMIT = _schema("submit", "Submit your changes to the repository as the final solution. Call it once, "
                 "when you are done; the episode ends.", {}, [])

SUBMIT_CODE = _schema("submit", "Submit the final program. It reads standard input and writes standard "
                      "output and is run against hidden tests. The episode ends.",
                      {"code": {"type": "string", "description": "The complete Python 3 program."}}, ["code"])


@dataclass
class Observation:
    text: str
    error: bool = False
    submitted: bool = False
    arguments: dict[str, Any] | None = None   # the parsed arguments of a submit call


def parse_arguments(arguments: Any) -> dict[str, Any]:
    """Tool-call arguments as a dict (``parse_assistant`` returns them as a JSON string)."""
    if isinstance(arguments, str):
        arguments = json.loads(arguments) if arguments.strip() else {}
    if not isinstance(arguments, dict):
        raise ValueError("arguments must be a JSON object")
    return arguments


async def execute(call: dict, sandbox: Sandbox, tools: list[dict]) -> Observation:
    """Run one OpenAI-form tool call (``{"function": {"name", "arguments"}}``) in ``sandbox``."""
    fn = call.get("function", call)
    name = fn.get("name")
    names = [t["function"]["name"] for t in tools]
    if name not in names:
        return Observation(f"Unknown tool {name!r}. Available tools: {', '.join(names)}.", error=True)
    try:
        args = parse_arguments(fn.get("arguments", {}))
    except ValueError as exc:
        return Observation(f"Could not parse the arguments of {name}: {exc}. Arguments must be a JSON object.",
                           error=True)
    if name == "submit":
        return Observation("Submitted.", submitted=True, arguments=args)
    if name == "bash":
        command = args.get("command")
        if not isinstance(command, str) or not command.strip():
            return Observation("bash needs a non-empty string argument `command`.", error=True)
        rc, out = await sandbox.run(command)
        return Observation(f"<returncode>{rc}</returncode>\n<output>\n{out}</output>")
    if name == "str_replace_editor":
        try:
            return Observation(edit(sandbox, args))
        except EditError as exc:
            return Observation(f"Error: {exc}", error=True)
    raise AssertionError(f"tool {name} has no executor")


class EditError(Exception):
    pass


def _resolve(sandbox: Sandbox, path: Any) -> Path:
    if not isinstance(path, str) or not path:
        raise EditError("`path` must be a non-empty string")
    p = Path(os.path.normpath(sandbox.cwd / path))  # an absolute ``path`` replaces the base
    root = Path(os.path.realpath(sandbox.root))
    # Symlinks are resolved: a link the agent made to a file outside the sandbox (the prepared env,
    # hidden tests) must not be readable through the editor, which runs in the harness process.
    real = Path(os.path.realpath(p))
    if real != root and root not in real.parents:
        raise EditError(f"{path} is outside the working directory {sandbox.cwd}")
    return p


def _numbered(lines: list[str], start: int) -> str:
    return "\n".join(f"{i:6d}\t{line}" for i, line in enumerate(lines, start))


def _snippet(path: Path, text: str, first: int, last: int, context: int = 4) -> str:
    lines = text.split("\n")
    lo, hi = max(1, first - context), min(len(lines), last + context)
    return (f"The file {path} has been edited. Here is the result of `cat -n` on lines {lo}-{hi}:\n"
            f"{_numbered(lines[lo - 1:hi], lo)}\nReview the changes and make sure they are as expected.")


def edit(sandbox: Sandbox, args: dict[str, Any]) -> str:
    """Run one ``str_replace_editor`` command; raises :class:`EditError` with the message to show."""
    command, path = args.get("command"), _resolve(sandbox, args.get("path"))
    limit = sandbox.limits.output_chars
    if command == "view":
        if path.is_dir():
            if args.get("view_range"):
                raise EditError("`view_range` is not allowed when `path` is a directory")
            out = [str(path)]
            for dirpath, dirnames, filenames in os.walk(path):
                dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
                depth = Path(dirpath).relative_to(path).parts
                if len(depth) >= 2:
                    dirnames[:] = []
                out += [str(Path(dirpath, n)) for n in sorted(dirnames) + sorted(filenames) if not n.startswith(".")]
            return cap_output("\n".join(out), limit)
        if not path.is_file():
            raise EditError(f"{path} does not exist")
        lines = _read(path).split("\n")
        start, end = 1, len(lines)
        if args.get("view_range") is not None:
            vr = args["view_range"]
            if not (isinstance(vr, list) and len(vr) == 2 and all(isinstance(v, int) for v in vr)):
                raise EditError("`view_range` must be a list of two integers")
            start, end = vr[0], (len(lines) if vr[1] == -1 else vr[1])
            if not 1 <= start <= len(lines) or not start <= end <= len(lines):
                raise EditError(f"invalid `view_range` {vr}: the file has {len(lines)} lines")
        return cap_output(f"Here is the result of `cat -n` on {path}:\n{_numbered(lines[start - 1:end], start)}", limit)
    if command == "create":
        text = args.get("file_text")
        if not isinstance(text, str):
            raise EditError("`create` needs `file_text`")
        if path.exists():
            raise EditError(f"{path} already exists; `create` cannot overwrite files, use `str_replace`")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return f"File created successfully at: {path}"
    if command == "str_replace":
        old, new = args.get("old_str"), args.get("new_str", "")
        if not isinstance(old, str) or not old:
            raise EditError("`str_replace` needs a non-empty `old_str`")
        if not isinstance(new, str):
            raise EditError("`new_str` must be a string")
        text = _read(path)
        count = text.count(old)
        if count == 0:
            raise EditError(f"no replacement was performed: `old_str` did not appear verbatim in {path}")
        if count > 1:
            starts, i = [], text.find(old)
            while i != -1:
                starts.append(text.count("\n", 0, i) + 1)
                i = text.find(old, i + 1)
            raise EditError(f"no replacement was performed: `old_str` occurs {count} times in {path} (lines "
                            f"{starts}); include more context to make it unique")
        first = text[:text.index(old)].count("\n") + 1
        text = text.replace(old, new, 1)
        path.write_text(text)
        return _snippet(path, text, first, first + new.count("\n"))
    if command == "insert":
        new, line = args.get("new_str"), args.get("insert_line")
        if not isinstance(new, str) or not isinstance(line, int):
            raise EditError("`insert` needs `new_str` and an integer `insert_line`")
        lines = _read(path).split("\n")
        if not 0 <= line <= len(lines):
            raise EditError(f"invalid `insert_line` {line}: must be within [0, {len(lines)}]")
        new_lines = new.split("\n")
        lines[line:line] = new_lines
        text = "\n".join(lines)
        path.write_text(text)
        return _snippet(path, text, line + 1, line + len(new_lines))
    raise EditError(f"unknown command {command!r}; use view, create, str_replace or insert")


def _read(path: Path) -> str:
    if not path.is_file():
        raise EditError(f"{path} does not exist or is not a file")
    try:
        return path.read_text()
    except UnicodeDecodeError as exc:
        raise EditError(f"{path} is not a UTF-8 text file") from exc
