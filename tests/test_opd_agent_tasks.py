import asyncio
import json
import subprocess
import sys

import pytest

from ohara.opd.agent import tasks as K
from ohara.opd.agent import tools as T

pytestmark = pytest.mark.filterwarnings("ignore:unshare -rn is not permitted")


def run(coro):
    return asyncio.run(coro)


ADD_TESTS = [{"input": "1 2\n", "output": "3\n"}, {"input": "-5 5\n", "output": "0"},
             {"input": "10 20\n", "output": "30\n"}]


def test_outputs_match():
    assert K.outputs_match("3 \n4\n", "3\n4")
    assert K.outputs_match("0.3333333", "0.33333334")
    assert not K.outputs_match("3", "3 4") and not K.outputs_match("yes", "YES")


def test_code_task_grade(tmp_path):
    task = K.CodeExecTask("add", "Print a+b.", ADD_TESTS, time_limit=5)
    sb = run(task.setup(tmp_path))
    try:
        good = {"code": "a, b = map(int, input().split())\nprint(a + b)\n"}
        assert run(task.grade(sb, good))[0] == 1.0
        wrong = {"code": "a, b = map(int, input().split())\nprint(a + b if a > 0 else 1)\n"}
        reward, info = run(task.grade(sb, wrong))
        assert reward == pytest.approx(2 / 3) and info["passed"] == 2 and info["first_failure"]["test"] == 1
        slow = {"code": "while True: pass\n"}
        task.time_limit = 1
        reward, info = run(task.grade(sb, slow))
        assert reward == 0.0 and info["first_failure"]["rc"] != 0
        task.reward = "all"
        assert run(task.grade(sb, wrong))[0] == 0.0
        assert run(task.grade(sb, None))[0] == 0.0
    finally:
        sb.cleanup()
    assert task.answer_submission("Here:\n```python\nprint(1)\n```\ndone") == {"code": "print(1)\n"}
    assert task.answer_submission("no code") is None


def test_load_code_tasks(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps({"id": "p1", "prompt": "x", "tests": ADD_TESTS, "time_limit": 2.5}) + "\n")
    (task,) = K.load_code_tasks(path)
    assert task.id == "p1" and task.time_limit == 2.5 and len(task.tests) == 3


def test_parse_pytest():
    out = ("..F\n=== short test summary info ===\nPASSED tests/a.py::test_x\n"
           "PASSED tests/a.py::test_p[1 - 2]\nFAILED tests/b.py::T::test_y - assert 1 == 2\nERROR tests/c.py\n")
    ids = ["tests/a.py::test_x", "tests/a.py::test_p[1 - 2]", "tests/b.py::T::test_y"]
    assert K.parse_pytest(out, ids) == {"tests/a.py::test_x": "PASSED", "tests/a.py::test_p[1 - 2]": "PASSED",
                                   "tests/b.py::T::test_y": "FAILED", "tests/c.py": "ERROR"}


def git(cwd, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True,
                          capture_output=True, text=True).stdout


@pytest.fixture
def swe_env(tmp_path):
    """env_root/<repo>/{repo, .venv, env.json} for a toy package, plus a SWE-smith-style instance."""
    env = tmp_path / "envs" / "toy__calc.abc123"
    repo = env / "repo"
    (repo / "calc").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "calc" / "__init__.py").write_text("def add(a, b):\n    return a + b\n\n\ndef sub(a, b):\n    return a - b\n")
    (repo / "tests" / "test_add.py").write_text("from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n")
    (repo / "tests" / "test_sub.py").write_text(
        "import pytest\nfrom calc import sub\n\n\n@pytest.mark.parametrize('a', [1, 2])\n"
        "def test_sub(a):\n    assert sub(a, a) == 0\n")
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "clean")
    (repo / "calc" / "__init__.py").write_text(
        "def add(a, b):\n    return a - b\n\n\ndef sub(a, b):\n    return a - b\n")
    patch = git(repo, "diff")
    git(repo, "checkout", "--", ".")
    bindir = env / ".venv" / "bin"
    bindir.mkdir(parents=True)
    (bindir / "python").write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n')
    (bindir / "python").chmod(0o755)
    (env / "env.json").write_text(json.dumps({"repo": "toy/calc", "status": "ok"}))
    inst = {"instance_id": "toy__calc.abc123.lm_modify__1", "repo": "swesmith/toy__calc.abc123", "patch": patch,
            "FAIL_TO_PASS": ["tests/test_add.py::test_add"],
            "PASS_TO_PASS": ["tests/test_sub.py::test_sub[1]", "tests/test_sub.py::test_sub[2]"],
            "problem_statement": "add() subtracts."}
    return tmp_path / "envs", inst


def test_swe_task(swe_env, tmp_path):
    env_root, inst = swe_env
    task = K.SWETask(inst, env_root, network=True)
    assert "add() subtracts." in task.messages()[1]["content"] and task.tools[-1] is T.SUBMIT
    sb = run(task.setup(tmp_path / "scratch"))
    try:
        assert "a - b" in (sb.cwd / "calc" / "__init__.py").read_text().split("def sub")[0]
        assert not (sb.cwd / "tests" / "test_add.py").exists() and (sb.cwd / "tests" / "test_sub.py").exists()
        rc, out = run(sb.run("git log --oneline | wc -l; git status --porcelain"))
        assert out.split() == ["1"]
        # Visible tests run against the sandbox copy through the env's python.
        rc, out = run(sb.run("python -m pytest -q tests/test_sub.py"))
        assert rc == 0, out

        reward, info = run(task.grade(sb, run(task.submission(sb, {}))))
        assert reward == 0.0 and info["f2p"] == 0.0 and info["p2p"] == 1.0

        # Fix the bug, tamper with a P2P test and plant a fake F2P test: both are discarded.
        T.edit(sb, {"command": "str_replace", "path": "calc/__init__.py", "old_str": "def add(a, b):\n    return a - b",
                    "new_str": "def add(a, b):\n    return a + b"})
        (sb.cwd / "tests" / "test_sub.py").write_text("def test_sub():\n    assert False\n")
        (sb.cwd / "tests" / "test_add.py").write_text("def test_add():\n    pass\n")
        patch = run(task.submission(sb, {}))
        assert "tests/test_add.py" in patch and "return a + b" in patch
        reward, info = run(task.grade(sb, patch))
        assert reward == 1.0 and info["f2p"] == 1.0 and info["p2p"] == 1.0, info

        reward, info = run(task.grade(sb, "diff --git a/nope b/nope\ngarbage\n"))
        assert reward == 0.0 and "does not apply" in info["error"]
    finally:
        sb.cleanup()
    assert [t.id for t in K.load_swe_tasks(_jsonl(tmp_path, inst), env_root)] == [inst["instance_id"]]


def _jsonl(tmp_path, inst):
    path = tmp_path / "inst.jsonl"
    path.write_text(json.dumps({**inst, "FAIL_TO_PASS": json.dumps(inst["FAIL_TO_PASS"])}) + "\n")
    return path


def test_import_roots(tmp_path):
    env = tmp_path / "env"
    site = env / ".venv" / "lib" / "python3.10" / "site-packages"
    site.mkdir(parents=True)
    (env / "repo" / "lib" / "pkg").mkdir(parents=True)
    (env / "repo" / "py").mkdir()
    (site / "_pkg.pth").write_text(f"{env / 'repo' / 'lib'}\nimport something\n/elsewhere\n")
    (site / "__editable___other_0_1_finder.py").write_text(
        f"import sys\nMAPPING: dict[str, str] = {{'other': '{env / 'repo' / 'py' / 'other'}'}}\nNAMESPACES = {{}}\n")
    assert K.import_roots(env) == ["lib", "py"]


def test_unknown_ids(tmp_path):
    ids = ["tests/a.py::t", "tests/b.py::T::u[1]", "tests/b.py::T::u[2]", "tests/c.py::v", "tests/d.py::w"]
    out = (f"ERROR: found no collectors for {tmp_path}/tests/a.py::t\n\n"
           "ERROR: not found: tests/b.py::T::u\n(no match in any of [<Module b.py>])\n"
           "ERROR: not found: /x/tests/d.py::zz\n")
    assert K.unknown_ids(out, ids, tmp_path) == ["tests/a.py::t", "tests/b.py::T::u[1]", "tests/b.py::T::u[2]"]
