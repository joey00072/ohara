"""Agent tasks: prompt + tools, sandbox setup, submission and grading (reward in [0, 1]).

* :class:`CodeExecTask`: a stdin/stdout programming problem (``scripts/opd/agent/prep_code_tasks.py``
  converts CodeContests). Tools ``bash`` (python3 available, the model writes and runs its own
  tests) and ``submit(code)``; a final answer with a ```` ```python ```` block and no tool call is
  taken as the submission. Graded in a fresh sandbox against the hidden tests (fraction passing,
  or all-or-nothing with ``reward="all"``).
* :class:`SWETask`: a SWE-smith instance (``SWE-bench/SWE-smith-py``): the repo at its mirror
  commit with the bug ``patch`` applied, the FAIL_TO_PASS test files removed and git history
  reset to one commit (so neither ``git log`` nor the tree reveals the fix or the tests). Tools
  ``bash``, ``str_replace_editor``, ``submit()``; the harness takes ``git diff`` itself. Grading
  copies the clean broken state into a fresh sandbox with every F2P / P2P test file present, applies
  the model's diff minus those test files, and runs the F2P + P2P ids with pytest: reward 1 iff
  all pass (``info["f2p"]`` / ``info["p2p"]`` hold the passing fractions).

Per-repo environments come from ``scripts/opd/agent/prep_swe_env.py``::

    <env_root>/<repo>/repo    clean checkout of github.com/swesmith/<repo> (.git kept, not copied)
    <env_root>/<repo>/.venv   uv venv with the package (editable) and pytest
    <env_root>/<repo>/env.json  {"repo", "commit", "python", "status": "ok" | "failed", ...}

Commands run with that venv first on PATH and ``PYTHONPATH`` = the working copy (+ ``src``), so
imports resolve to the sandbox copy, not to the editable install's source.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import os
import re
import shlex
import time
from pathlib import Path
from typing import Any

from ohara.opd.agent import tools as T
from ohara.opd.agent.sandbox import Limits, Sandbox


class Task:
    """Interface used by ``episode.run_episode``."""

    id: str = ""
    domain: str = ""
    tools: list[dict] = []
    nudge: str = ("You did not call a tool. Continue working on the task with the tools; "
                  "when you are done, call `submit`.")

    def messages(self) -> list[dict]:
        raise NotImplementedError

    async def setup(self, scratch: Path | None = None) -> Sandbox:
        raise NotImplementedError

    def answer_submission(self, content: str) -> Any | None:
        """Submission taken from a final answer without tool calls (``None``: nudge / stop)."""
        return None

    async def submission(self, sandbox: Sandbox, arguments: dict) -> Any:
        """What a ``submit`` call hands to :meth:`grade`."""
        return arguments

    async def grade(self, sandbox: Sandbox, submission: Any) -> tuple[float, dict]:
        raise NotImplementedError


# ---------------------------------------------------------------------------------------------
# Competitive programming with execution


CODE_SYSTEM = ("You are an expert competitive programmer working in a Linux shell. Solve the problem "
               "with a Python 3 program that reads standard input and writes standard output. Use the "
               "`bash` tool to write files and run your program on the examples and your own tests "
               "(`python3` is available, there is no network). When you are confident, call `submit` "
               "with the complete program. Your submission is run against hidden tests.")

_CODE_BLOCK_RE = re.compile(r"```(?:python3?|py)?[ \t]*\n(.*?)```", re.S)


def outputs_match(got: str, expected: str, tol: float = 1e-6) -> bool:
    """Whitespace-token comparison; numeric tokens may differ by ``tol`` (absolute or relative)."""
    a, b = got.split(), expected.split()
    if a == b:
        return True
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x == y:
            continue
        try:
            fx, fy = float(x), float(y)
        except ValueError:
            return False
        if abs(fx - fy) > tol * max(1.0, abs(fy)):
            return False
    return True


class CodeExecTask(Task):
    domain = "code_exec"
    tools = [T.BASH, T.SUBMIT_CODE]

    def __init__(self, id: str, prompt: str, tests: list[dict], *, time_limit: float = 4.0,
                 reward: str = "fraction", python: str = "python3", limits: Limits | None = None,
                 max_grade_tests: int | None = None):
        if reward not in ("fraction", "all"):
            raise ValueError("reward must be fraction or all")
        self.id, self.prompt, self.tests = id, prompt, tests[:max_grade_tests] if max_grade_tests else tests
        self.time_limit, self.reward, self.python = time_limit, reward, python
        self.limits = limits or Limits(timeout=30, address_space=4 << 30, cpu_seconds=60)

    def messages(self) -> list[dict]:
        return [{"role": "system", "content": CODE_SYSTEM}, {"role": "user", "content": self.prompt}]

    async def setup(self, scratch=None) -> Sandbox:
        return Sandbox.create(scratch=scratch, limits=self.limits)

    def answer_submission(self, content: str) -> Any | None:
        blocks = _CODE_BLOCK_RE.findall(content or "")
        return {"code": blocks[-1]} if blocks else None

    async def grade(self, sandbox: Sandbox, submission: Any) -> tuple[float, dict]:
        code = submission.get("code") if isinstance(submission, dict) else None
        if not isinstance(code, str) or not code.strip():
            return 0.0, {"passed": 0, "total": len(self.tests), "error": "no code"}
        # A fresh sandbox, so nothing the agent left behind (sitecustomize, input files) is seen.
        grader = Sandbox.create(scratch=sandbox.root.parent, limits=Limits(
            timeout=self.time_limit, address_space=self.limits.address_space, cpu_seconds=int(self.time_limit) + 1,
            nproc=self.limits.nproc, file_size=64 << 20, output_chars=2000))
        try:
            (grader.cwd / "solution.py").write_text(code)
            passed, first_failure = 0, None
            for k, test in enumerate(self.tests):
                (grader.cwd / "input.txt").write_text(test["input"])
                rc, out = await grader.run(f"{shlex.quote(self.python)} solution.py < input.txt > output.txt")
                got = (grader.cwd / "output.txt").read_text(errors="replace") if rc == 0 else ""
                if rc == 0 and outputs_match(got, test["output"]):
                    passed += 1
                else:
                    first_failure = first_failure if first_failure is not None else {"test": k, "rc": rc, "stderr": out[-500:]}
                    if self.reward == "all":
                        break
        finally:
            grader.cleanup()
        total = len(self.tests)
        frac = passed / total if total else 0.0
        reward = frac if self.reward == "fraction" else float(passed == total and total > 0)
        return reward, {"passed": passed, "total": total, "first_failure": first_failure}


def load_code_tasks(path: str | Path, **kwargs) -> list[CodeExecTask]:
    """``CodeExecTask`` per JSONL row ``{id, prompt, tests: [{input, output}], time_limit?}``."""
    out = []
    with open(path) as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                kw = dict(kwargs)
                if row.get("time_limit"):
                    kw.setdefault("time_limit", float(row["time_limit"]))
                out.append(CodeExecTask(row["id"], row["prompt"], row["tests"], **kw))
    return out


# ---------------------------------------------------------------------------------------------
# SWE-smith


SWE_SYSTEM = ("You are a software engineer working in a Linux shell on a Python repository. You can "
              "run bash commands and view and edit files with the tools. Commands do not keep state "
              "between calls (`cd`, environment variables) and there is no network access.")

SWE_INSTANCE = """<pr_description>
{problem}
</pr_description>

The repository is checked out in the current directory, the working directory of every command. Make changes to non-test files in the repository so that the behaviour described in the PR description is fixed.

Rules:
- Edit source files only; do not modify existing tests or configuration (pyproject.toml, setup.cfg, tox.ini).
- A good workflow: find the relevant code, write a small script that reproduces the problem, fix the code, rerun the script, and think about edge cases.
- Do not use interactive tools (vi, nano, less) or anything that needs the network.
- When the fix is done, call `submit` (it takes no arguments; your changes are collected from the repository)."""

_GIT = "git -c user.name=agent -c user.email=agent@localhost -c commit.gpgsign=false"
_STATUSES = ("PASSED", "FAILED", "ERROR", "XFAIL", "XPASS", "SKIPPED")


def test_files(test_ids: list[str]) -> list[str]:
    """Files of pytest node ids (``tests/x.py::T::t[p]`` -> ``tests/x.py``), in first-seen order."""
    return list(dict.fromkeys(t.split("::", 1)[0] for t in test_ids))


def parse_pytest(output: str, ids: list[str] | None = None) -> dict[str, str]:
    """``{node id: status}`` from ``pytest -rA`` short test summary lines (``STATUS id[ - msg]``).

    Parametrized ids may contain `` - `` themselves, so with ``ids`` a line is matched to the
    longest known id it starts with; without, the message is cut at the first `` - ``."""
    known = set(ids or ())
    out = {}
    for line in output.splitlines():
        status, _, rest = line.strip().partition(" ")
        if status not in _STATUSES or not rest:
            continue
        parts = rest.split(" - ")
        for k in range(len(parts), 0, -1):
            cand = " - ".join(parts[:k])
            if cand in known:
                out[cand] = status
                break
        else:
            out[parts[0]] = status
    return out


class SWETask(Task):
    domain = "swe"
    tools = [T.BASH, T.EDITOR, T.SUBMIT]

    def __init__(self, instance: dict, env_root: str | Path, *, limits: Limits | None = None,
                 grade_timeout: float = 900.0, network: bool = False):
        self.inst = instance
        self.id = instance["instance_id"]
        self.env = Path(env_root) / instance["repo"].split("/")[-1]
        self.f2p, self.p2p = list(instance["FAIL_TO_PASS"]), list(instance["PASS_TO_PASS"])
        self.hidden = test_files(self.f2p)
        self.limits, self.grade_timeout, self.network = limits or Limits(), grade_timeout, network
        self.keep_status = False  # grade() info gets {"status": {test id: pytest status}} (env validation)

    def messages(self) -> list[dict]:
        # No sandbox path in the prompt: every rollout of a group shares one prompt.
        return [{"role": "system", "content": SWE_SYSTEM},
                {"role": "user", "content": SWE_INSTANCE.format(problem=self.inst["problem_statement"].strip())}]

    def _sandbox(self, scratch, limits: Limits | None = None) -> Sandbox:
        sb = Sandbox.create(self.env / "repo", scratch=scratch, exclude=(".git",), limits=limits or self.limits,
                            network=self.network, venv=self.env / ".venv")
        roots = import_roots(self.env)
        sb.pythonpath = [sb.cwd] + [sb.cwd / r for r in roots if r != "."]
        if "src" not in roots and (sb.cwd / "src").is_dir():
            sb.pythonpath.append(sb.cwd / "src")
        return sb

    async def _broken(self, sb: Sandbox):
        """Apply the bug patch in a fresh copy (harness-side command, not the agent's)."""
        (sb.root / "bug.patch").write_text(self.inst["patch"])
        rc, out = await sb.run(f"git apply --whitespace=nowarn {shlex.quote(str(sb.root / 'bug.patch'))}")
        (sb.root / "bug.patch").unlink()
        if rc != 0:
            raise RuntimeError(f"{self.id}: bug patch does not apply: {out[-1000:]}")

    async def setup(self, scratch=None) -> Sandbox:
        sb = self._sandbox(scratch)
        try:
            await self._broken(sb)
            for f in self.hidden:
                (sb.cwd / f).unlink(missing_ok=True)
            rc, out = await sb.run(f"git init -q && {_GIT} add -A && {_GIT} commit -qm initial --no-verify",
                                   timeout=600)
            if rc != 0:
                raise RuntimeError(f"{self.id}: git init failed: {out[-1000:]}")
        except BaseException:
            sb.cleanup()
            raise
        return sb

    async def diff(self, sandbox: Sandbox) -> str:
        """The model's changes against the initial commit (new files included)."""
        rc, _ = await sandbox.run(f"{_GIT} add -A", timeout=300)
        rc, out = await sandbox.run(f"git diff --cached --binary HEAD > {shlex.quote(str(sandbox.root / 'model.patch'))}",
                                    timeout=300)
        path = sandbox.root / "model.patch"
        return path.read_text(errors="replace") if rc == 0 and path.exists() else ""

    async def submission(self, sandbox: Sandbox, arguments: dict) -> Any:
        return await self.diff(sandbox)

    async def grade(self, sandbox: Sandbox, submission: Any) -> tuple[float, dict]:
        """Reward 1 iff every F2P and P2P test passes with ``submission`` (a diff) applied."""
        patch = submission if isinstance(submission, str) else ""
        grader = self._sandbox(sandbox.root.parent, dataclasses.replace(
            self.limits, cpu_seconds=max(self.limits.cpu_seconds, int(self.grade_timeout))))
        info: dict[str, Any] = {"patch_chars": len(patch)}
        try:
            await self._broken(grader)
            if patch.strip():
                (grader.root / "model.patch").write_text(patch)
                # Hunks on graded test files are dropped: the tests are the pristine ones.
                rc, out = await grader.run(_filtered_apply(grader.root / "model.patch", self.f2p + self.p2p),
                                           timeout=120)
                if rc != 0:
                    info["error"] = "patch does not apply: " + out[-500:]
                    return 0.0, info
            ids = self.f2p + self.p2p
            log = grader.root / "pytest.log"
            run_ids, missing, deadline = list(ids), [], time.monotonic() + self.grade_timeout
            for _ in range(3):
                # Ids from a file: thousands of P2P ids exceed the 128 KiB limit of one argv string.
                # Output to a file: the summary of hundreds of ids is far beyond the output cap.
                (grader.root / "test_ids.txt").write_text("".join(i + "\n" for i in run_ids))
                rc, out = await grader.run(
                    f"mapfile -t ids < {shlex.quote(str(grader.root / 'test_ids.txt'))}; python -m pytest -rA "
                    f"--tb=no -p no:cacheprovider --continue-on-collection-errors -q \"${{ids[@]}}\" "
                    f"> {shlex.quote(str(log))} 2>&1", timeout=max(1.0, deadline - time.monotonic()))
                text = log.read_text(errors="replace") if log.exists() else out
                # rc 4: pytest refused the whole session over ids it cannot find; drop those (they fail).
                bad = unknown_ids(text, run_ids, grader.cwd) if rc == 4 else []
                if not bad:
                    break
                missing += bad
                run_ids = [i for i in run_ids if i not in set(bad)]
            status = parse_pytest(text, ids)
            f2p = sum(status.get(i) in ("PASSED", "XFAIL") for i in self.f2p)
            p2p = sum(status.get(i) in ("PASSED", "XFAIL") for i in self.p2p)
            info.update(f2p=f2p / max(1, len(self.f2p)), p2p=p2p / max(1, len(self.p2p)), pytest_rc=rc,
                        f2p_pass=f2p, p2p_pass=p2p, missing=len(missing))
            if self.keep_status:
                info["status"], info["log_tail"] = status, text[-2000:]
            if rc == 124:
                info["error"] = "grading timed out"
            return float(f2p == len(self.f2p) and p2p == len(self.p2p)), info
        finally:
            grader.cleanup()


_UNKNOWN_RE = re.compile(r"^ERROR: (?:not found|found no collectors for): (.+?)\s*$|"
                         r"^ERROR: found no collectors for (.+?)\s*$", re.M)


def unknown_ids(output: str, ids: list[str], cwd: Path) -> list[str]:
    """Ids of ``ids`` that pytest reported as ``not found`` / ``found no collectors for`` (paths in
    the messages may be absolute, under ``cwd``; parametrized messages may omit the ``[...]``)."""
    prefix = str(cwd).rstrip("/") + "/"
    bad = []
    for m in _UNKNOWN_RE.finditer(output):
        ref = (m.group(1) or m.group(2)).strip()
        ref = ref[len(prefix):] if ref.startswith(prefix) else ref
        ref = ref.split(" (", 1)[0]
        for i in ids:
            if i == ref or i.startswith(ref + "[") or (ref.endswith(".py") and i.split("::", 1)[0] == ref):
                bad.append(i)
    return list(dict.fromkeys(bad))


_IMPORT_ROOTS: dict[Path, list[str]] = {}


def import_roots(env: Path) -> list[str]:
    """Directories (relative to ``repo/``) the editable install puts on ``sys.path``: absolute
    paths into ``env/repo`` from the venv's ``.pth`` files and setuptools ``__editable__`` finders.

    The sandbox puts their working-copy twins on ``PYTHONPATH``, so imports resolve to the copy for
    any layout (``src/``, ``lib/``, ``package_dir``), not to the prepared tree (hidden when isolated)."""
    if env in _IMPORT_ROOTS:
        return _IMPORT_ROOTS[env]
    repo = os.path.realpath(env / "repo")
    found: list[str] = []

    def add(path: str):
        path = os.path.realpath(path)
        if path == repo or path.startswith(repo + os.sep):
            rel = os.path.relpath(path, repo)
            if rel not in found:
                found.append(rel)

    for site in sorted((env / ".venv").glob("lib/python*/site-packages")):
        for pth in sorted(site.glob("*.pth")):
            for line in pth.read_text(errors="replace").splitlines():
                if line.startswith("/"):
                    add(line.strip())
        for finder in sorted(site.glob("__editable___*finder.py")):
            m = re.search(r"^MAPPING\s*(?::[^=]*)?=\s*(\{.*?\})\s*$", finder.read_text(errors="replace"), re.M | re.S)
            try:
                mapping = ast.literal_eval(m.group(1)) if m else {}
            except (ValueError, SyntaxError):
                mapping = {}
            for path in mapping.values():
                add(os.path.dirname(str(path).rstrip("/")))
    _IMPORT_ROOTS[env] = found
    return found


def _filtered_apply(patch: Path, test_ids: list[str]) -> str:
    """Shell that applies ``patch`` except its hunks on the graded test files (``git apply --exclude``)."""
    excludes = " ".join(f"--exclude={shlex.quote(f)}" for f in test_files(test_ids))
    return f"git apply --whitespace=nowarn {excludes} {shlex.quote(str(patch))}"


def load_swe_tasks(instances: str | Path, env_root: str | Path, *, only_ok: bool = True, **kwargs) -> list[SWETask]:
    """``SWETask`` per JSONL instance whose repo env exists (and validated, with ``only_ok``)."""
    env_root, out, status = Path(env_root), [], {}
    with open(instances) as f:
        for line in f:
            if not line.strip():
                continue
            inst = json.loads(line)
            for key in ("FAIL_TO_PASS", "PASS_TO_PASS"):
                if isinstance(inst[key], str):
                    inst[key] = json.loads(inst[key])
            repo = inst["repo"].split("/")[-1]
            if repo not in status:
                meta = env_root / repo / "env.json"
                status[repo] = json.loads(meta.read_text()).get("status") if meta.exists() else None
            if status[repo] == "ok" or (not only_ok and status[repo] is not None):
                out.append(SWETask(inst, env_root, **kwargs))
    return out
