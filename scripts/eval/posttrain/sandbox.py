"""Run untrusted generated Python in a subprocess sandbox: timeouts, resource limits, parallel.

Each program runs as ``python -I <file>`` in a fresh temporary directory (removed afterwards)
in its own session (the whole process group is SIGKILLed on timeout), with:

- ``RLIMIT_AS`` (address space, default 4 GiB), ``RLIMIT_CPU`` (timeout + 1 s),
  ``RLIMIT_FSIZE`` (64 MiB per file; stdout/stderr go to files, so they are capped too),
  ``RLIMIT_CORE`` 0;
- a minimal environment (no proxies, tokens or ``PYTHON*``; one BLAS/OpenMP thread);
- a prelude that imports numpy/math first, then disables process creation and destructive file
  system calls (``os.system``, ``os.fork``, ``subprocess.Popen``, ``os.kill``, ``shutil.rmtree``,
  ``os.remove`` ...) in the spirit of human-eval's ``reliability_guard``.

This is NOT a security boundary against hostile code (no network or mount namespace: the
GB300 pods do not allow unprivileged user namespaces); it protects the eval host from
accidents of model-written code. Run on compute nodes, never on the login pod.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

LIMITS = r'''
import resource as _resource
_resource.setrlimit(_resource.RLIMIT_AS, ({memory}, {memory}))
_resource.setrlimit(_resource.RLIMIT_CPU, ({cpu}, {cpu} + 1))
_resource.setrlimit(_resource.RLIMIT_FSIZE, ({fsize}, {fsize}))
_resource.setrlimit(_resource.RLIMIT_CORE, (0, 0))
del _resource
'''

PRELUDE = r'''
import sys as _sys, os as _os
_sys.setrecursionlimit(100000)
try:
    import numpy as _np  # noqa: F401  (tests use it; import before the guard)
except Exception:
    pass
import math, re, collections, itertools, functools, heapq, bisect, string, json, typing  # noqa
def _guard():
    import builtins, shutil, subprocess
    for _name in ("kill", "killpg", "system", "putenv", "remove", "removedirs", "rmdir", "fchdir",
                  "setuid", "fork", "forkpty", "rename", "renames", "truncate", "replace", "unlink",
                  "fchmod", "fchown", "chmod", "chown", "chroot", "lchown", "execv", "execve",
                  "execvp", "execvpe", "spawnv", "spawnve", "popen"):
        if hasattr(_os, _name):
            setattr(_os, _name, None)
    shutil.rmtree = shutil.move = shutil.chown = None
    subprocess.Popen = subprocess.run = subprocess.call = subprocess.check_output = None
    builtins.help = None
    for _mod in ("ipdb", "joblib", "resource", "psutil", "tkinter"):
        _sys.modules[_mod] = None
_guard()
del _guard
'''


@dataclass
class ExecResult:
    status: str  # "pass" (exit 0), "fail" (non-zero exit), "timeout"
    returncode: int | None
    stdout: str
    stderr: str
    seconds: float

    @property
    def passed(self):
        return self.status == "pass"


def _limits(memory_mb, cpu_seconds):
    """Set in the child's first lines (no ``preexec_fn``: it is unsafe with the grader threads)."""
    return LIMITS.format(memory=memory_mb * 1024 * 1024, cpu=cpu_seconds, fsize=64 * 1024 * 1024)


def _env():
    env = {"PATH": "/usr/bin:/bin", "HOME": "/tmp", "LANG": "C.UTF-8", "PYTHONHASHSEED": "0",
           "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
    return env


def run_program(code, *, stdin="", timeout=10.0, memory_mb=4096, guard=True, files=None,
                max_output=1 << 20):
    """Run ``code`` (the prelude first when ``guard``) with ``stdin``; ``files``: name -> text
    written next to the program (e.g. test data). Output is truncated to ``max_output`` chars."""
    workdir = tempfile.mkdtemp(prefix="ohara_sandbox_")
    started = time.monotonic()
    try:
        path = os.path.join(workdir, "program.py")
        with open(path, "w") as f:
            f.write(_limits(memory_mb, int(timeout) + 1) + (PRELUDE if guard else "") + "\n" + code)
        for name, text in (files or {}).items():
            with open(os.path.join(workdir, name), "w") as f:
                f.write(text)
        out_path, err_path = os.path.join(workdir, "stdout"), os.path.join(workdir, "stderr")
        with open(out_path, "wb") as out, open(err_path, "wb") as err:
            process = subprocess.Popen(
                [sys.executable, "-I", path], cwd=workdir, stdin=subprocess.PIPE, stdout=out, stderr=err,
                env=_env(), start_new_session=True)
            status = None
            try:
                process.communicate(stdin.encode() if isinstance(stdin, str) else stdin, timeout=timeout)
            except subprocess.TimeoutExpired:
                status = "timeout"
            except BrokenPipeError:
                pass
            finally:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                process.wait()
        returncode = process.returncode
        if status is None:
            status = "pass" if returncode == 0 else "fail"
        with open(out_path, "rb") as f:
            stdout = f.read(max_output).decode("utf-8", "replace")
        with open(err_path, "rb") as f:
            stderr = f.read(max_output).decode("utf-8", "replace")
        return ExecResult(status, returncode, stdout, stderr[-4000:], time.monotonic() - started)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def parallel_map(fn, items, workers=None):
    """``[fn(item) ...]`` in order, ``workers`` threads (each launching its own subprocesses)."""
    workers = workers or default_workers()
    if workers <= 1 or len(items) <= 1:
        return [fn(item) for item in items]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items))


def default_workers():
    return max(1, min(32, (os.cpu_count() or 2) - 1))


# -- graders built on run_program ------------------------------------------------------------------

LCB_IMPORTS = (
    "from string import *\nfrom re import *\nfrom datetime import *\nfrom collections import *\n"
    "from heapq import *\nfrom bisect import *\nfrom copy import *\nfrom math import *\nfrom random import *\n"
    "from statistics import *\nfrom itertools import *\nfrom functools import *\nfrom operator import *\n"
    "from io import *\nfrom sys import *\nfrom json import *\nfrom builtins import *\nfrom typing import *\n"
    "import string\nimport re\nimport datetime\nimport collections\nimport heapq\nimport bisect\nimport copy\n"
    "import math\nimport random\nimport statistics\nimport itertools\nimport functools\nimport operator\n"
    "import io\nimport sys\nimport json\nsys.setrecursionlimit(50000)\n")


def _decimals(line):
    try:
        return [Decimal(x) for x in line.split()]
    except InvalidOperation:
        return None


def outputs_match(prediction, expected):
    """LiveCodeBench's stdout comparison: same number of stripped lines; each line equal as text
    or as a list of decimals."""
    a, b = prediction.strip().split("\n"), expected.strip().split("\n")
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        x, y = x.strip(), y.strip()
        if x == y:
            continue
        dx, dy = _decimals(x), _decimals(y)
        if dx is None or dy is None or dx != dy:
            return False
    return True


def run_stdin_tests(code, tests, *, timeout=6.0, memory_mb=4096):
    """One process per test (stdin -> stdout), stop at the first failure.
    Returns ``(passed, detail)``."""
    program = LCB_IMPORTS + code
    for k, test in enumerate(tests):
        result = run_program(program, stdin=test["input"], timeout=timeout, memory_mb=memory_mb)
        if result.status == "timeout":
            return False, {"failed_test": k, "status": "timeout"}
        if result.status != "pass":
            return False, {"failed_test": k, "status": "runtime_error", "stderr": result.stderr[-1000:]}
        if not outputs_match(result.stdout, test["output"]):
            return False, {"failed_test": k, "status": "wrong_answer", "got": result.stdout[:300],
                           "expected": test["output"][:300]}
    return True, {"tests": len(tests)}


FUNCTIONAL_HARNESS = r'''
import json as _json, signal as _signal
def _alarm(signum, frame):
    raise TimeoutError("test timeout")
_signal.signal(_signal.SIGALRM, _alarm)
def _norm(x):
    if isinstance(x, tuple):
        x = list(x)
    if isinstance(x, list):
        return [_norm(v) for v in x]
    return x
with open("tests.json") as _f:
    _tests = _json.load(_f)
_solution = Solution()
_method = getattr(_solution, _FUNC_NAME)
for _k, _test in enumerate(_tests):
    _args = [_json.loads(_line) for _line in _test["input"].split("\n") if _line.strip()]
    _expected = _json.loads(_test["output"])
    _signal.setitimer(_signal.ITIMER_REAL, _PER_TEST)
    try:
        _got = _method(*_args)
    except TimeoutError:
        print(_json.dumps({"ok": False, "failed_test": _k, "status": "timeout"}))
        raise SystemExit(0)
    except Exception as _error:
        print(_json.dumps({"ok": False, "failed_test": _k, "status": "runtime_error", "error": repr(_error)[:300]}))
        raise SystemExit(0)
    finally:
        _signal.setitimer(_signal.ITIMER_REAL, 0)
    if _norm(_got) != _norm(_expected):
        print(_json.dumps({"ok": False, "failed_test": _k, "status": "wrong_answer",
                           "got": repr(_got)[:300], "expected": repr(_expected)[:300]}))
        raise SystemExit(0)
print(_json.dumps({"ok": True, "tests": len(_tests)}))
'''


def run_functional_tests(code, func_name, tests, *, timeout=6.0, memory_mb=4096):
    """LeetCode-style: ``Solution().<func_name>(*json args per line) == json output`` for every
    test in one process (per-test alarm ``timeout``). Returns ``(passed, detail)``."""
    program = (LCB_IMPORTS + code + f"\n\n_FUNC_NAME = {func_name!r}\n_PER_TEST = {float(timeout)!r}\n"
               + FUNCTIONAL_HARNESS)
    total = min(timeout * len(tests) + 10.0, 300.0)
    result = run_program(program, timeout=total, memory_mb=memory_mb,
                         files={"tests.json": json.dumps(tests)}, guard=True)
    if result.status == "timeout":
        return False, {"status": "timeout"}
    lines = [line for line in result.stdout.strip().split("\n") if line.startswith("{")]
    if result.status != "pass" or not lines:
        return False, {"status": "runtime_error", "stderr": result.stderr[-1000:]}
    try:
        detail = json.loads(lines[-1])
    except ValueError:
        return False, {"status": "bad_harness_output"}
    return bool(detail.pop("ok", False)), detail
