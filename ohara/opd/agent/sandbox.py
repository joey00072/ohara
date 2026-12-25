"""One rollout's sandbox: a private working copy plus stateless, resource-capped shell commands.

Layout under ``root`` (a fresh directory on node-local disk)::

    root/testbed   working copy (cwd of every command; ``cp -a --reflink=auto`` of a prepared tree)
    root/home      $HOME
    root/tmp       $TMPDIR

Every :meth:`Sandbox.run` is a fresh ``bash -c`` (mini-swe-agent style: no persistent shell, so
``cd`` / ``export`` do not carry over) started in its own session (``setsid``), under ``prlimit``
(address space, processes, file size, CPU seconds, open files). A wall-clock timeout SIGKILLs the whole
process group. Output (stdout + stderr) is read incrementally and capped to its first and last
``output_chars / 2`` characters, so a runaway printer cannot exhaust memory.

Isolation (``isolate``, default on when the node allows it, detected once): the command runs in a
new user + mount (+ network, unless ``network=True``) namespace (``unshare -rm[n]``) whose root is a
fresh tmpfs holding only ``/usr``, ``/etc``, ``/dev`` (own ``/dev/shm``), ``/sys``, the sandbox root
(read-write) and ``ro_paths`` (read-only: the venv and its Python install, see :meth:`ro_paths`), then
``pivot_root`` into it, the old root detached, and all capabilities dropped (``setpriv``), so the
agent cannot remount or escape. The prepared env store, other rollouts' sandboxes, ``$HOME`` and
``/data`` are not visible. There is no ``/proc`` on purpose: without a PID namespace (``unshare
--pid`` needs a new procfs, which the pods refuse) the host ``/proc`` would expose every process of
the user, and ``/proc/<pid>/root`` reaches the host filesystem. Consequences: ``ps``, ``/dev/fd``
(bash process substitution ``<(...)``) and ``/proc/self`` are unavailable in commands. Without
isolation support only ``unshare -rn`` is used (warns), and the filesystem is shared.

``RLIMIT_NPROC`` counts all processes of the real user on the node, so keep ``nproc`` well above
concurrent rollouts x processes per command.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import signal
import subprocess
import tempfile
import uuid
import warnings
from dataclasses import dataclass, field
from pathlib import Path

TIMEOUT_RC = 124  # what coreutils ``timeout`` returns

_NETNS_OK: bool | None = None
_ISOLATE_OK: bool | None = None

# Runs as root of a new user + mount namespace: build a minimal root on a tmpfs at $1, pivot into it,
# drop every capability, exec the command in $2. Args after the first two: "ro|rw <path>" pairs, "--",
# the command argv. Nothing here may leave the namespace; set -e aborts on any failed step.
_ISOLATE_SH = r"""set -e
nr=$1 cwd=$2; shift 2
saved_path=$PATH; PATH=/usr/sbin:/usr/bin:/sbin:/bin
if [ -n "$OHARA_SB_NETNS" ]; then ip link set lo up 2>/dev/null || true; fi
mkdir -p "$nr"
mount -t tmpfs -o size=1g,mode=755 ohara-sandbox "$nr"
for d in usr etc dev sys; do mkdir "$nr/$d"; mount --rbind "/$d" "$nr/$d"; done
for d in bin sbin lib lib32 lib64 libx32; do
  if [ -L "/$d" ]; then ln -s "$(readlink "/$d")" "$nr/$d"
  elif [ -d "/$d" ]; then mkdir "$nr/$d"; mount --rbind "/$d" "$nr/$d"; fi
done
mount -t tmpfs -o size=256m,mode=1777 ohara-shm "$nr/dev/shm"
mkdir -p "$nr/proc" "$nr/tmp" "$nr/run"; chmod 1777 "$nr/tmp"
while [ "$1" != -- ]; do
  mkdir -p "$nr$2"; mount --bind "$2" "$nr$2"
  if [ "$1" = ro ]; then mount -o remount,ro,bind "$nr$2"; fi
  shift 2
done
shift
cd "$nr"; mkdir .old; pivot_root . .old; umount -l /.old; rmdir /.old
PATH=$saved_path; unset OHARA_SB_NETNS
exec setpriv --bounding-set=-all --inh-caps=-all --no-new-privs -- /bin/sh -c 'cd "$0" && exec "$@"' "$cwd" "$@"
"""


def netns_supported() -> bool:
    """Whether ``unshare -rn`` works here (checked once per process)."""
    global _NETNS_OK
    if _NETNS_OK is None:
        try:
            _NETNS_OK = subprocess.run(["unshare", "-rn", "true"], capture_output=True, timeout=10).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            _NETNS_OK = False
    return _NETNS_OK


def isolation_supported() -> bool:
    """Whether the mount-namespace sandbox (:data:`_ISOLATE_SH`) works here (checked once per process)."""
    global _ISOLATE_OK
    if _ISOLATE_OK is None:
        _ISOLATE_OK = False
        if netns_supported():
            with tempfile.TemporaryDirectory() as d:
                try:
                    p = subprocess.run(["unshare", "-rmn", "sh", "-c", _ISOLATE_SH, "sh", f"{d}/.nr", d, "rw", d, "--",
                                        "sh", "-c", "test ! -e /proc/self && test -d /usr/bin"],
                                       capture_output=True, timeout=30, env={**os.environ, "OHARA_SB_NETNS": "1"})
                    _ISOLATE_OK = p.returncode == 0
                except (OSError, subprocess.TimeoutExpired):
                    pass
    return _ISOLATE_OK


def default_scratch() -> Path:
    """``$OHARA_AGENT_SCRATCH``, else node-local ``/mnt/local-scratch``, else the temp dir."""
    if os.environ.get("OHARA_AGENT_SCRATCH"):
        return Path(os.environ["OHARA_AGENT_SCRATCH"])
    if os.access("/mnt/local-scratch", os.W_OK):
        return Path("/mnt/local-scratch") / os.environ.get("USER", "ohara") / "opd_agent"
    return Path(tempfile.gettempdir()) / "ohara_opd_agent"


def cap_output(text: str, limit: int) -> str:
    """First and last ``limit // 2`` characters with an elision note (mini-swe-agent's rule)."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return (f"{text[:half]}\n\n<output elided: {len(text) - 2 * half} characters omitted; use head, "
            f"tail, grep or sed -n to see less output>\n\n{text[-half:]}")


@dataclass
class Limits:
    timeout: float = 60.0              # wall clock seconds per command
    address_space: int = 8 << 30       # RLIMIT_AS bytes (per process)
    nproc: int = 4096                  # RLIMIT_NPROC (per real user on the node, see module doc)
    file_size: int = 1 << 30           # RLIMIT_FSIZE bytes
    cpu_seconds: int = 600             # RLIMIT_CPU per process
    nofile: int = 4096
    output_chars: int = 10_000


@dataclass
class Sandbox:
    root: Path
    limits: Limits = field(default_factory=Limits)
    network: bool = False
    venv: Path | None = None           # its bin/ goes first on PATH
    pythonpath: list[Path] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    isolate: bool | None = None        # mount-namespace isolation; None: when the node supports it
    extra_ro: list[Path] = field(default_factory=list)  # more read-only paths visible when isolated

    @classmethod
    def create(cls, source: Path | str | None = None, *, scratch: Path | str | None = None,
               exclude: tuple[str, ...] = (), **kwargs) -> "Sandbox":
        """A new sandbox under ``scratch``; ``source`` (a directory) is copied into ``testbed``
        with ``cp -a --reflink=auto`` (top-level names in ``exclude`` are skipped, e.g. ``.git``)."""
        scratch = Path(scratch) if scratch is not None else default_scratch()
        scratch.mkdir(parents=True, exist_ok=True)
        root = scratch / f"sb-{uuid.uuid4().hex[:12]}"
        for sub in ("testbed", "home", "tmp"):
            (root / sub).mkdir(parents=True)
        if source is not None:
            entries = [str(p) for p in Path(source).iterdir() if p.name not in exclude]
            if entries:
                subprocess.run(["cp", "-a", "--reflink=auto", *entries, str(root / "testbed")], check=True)
        return cls(root=root, **kwargs)

    @property
    def cwd(self) -> Path:
        return self.root / "testbed"

    def _env(self) -> dict[str, str]:
        path = "/usr/local/bin:/usr/bin:/bin"
        env = {"HOME": str(self.root / "home"), "TMPDIR": str(self.root / "tmp"), "LANG": "C.UTF-8",
               "LC_ALL": "C.UTF-8", "TERM": "dumb", "PAGER": "cat", "MANPAGER": "cat", "GIT_PAGER": "cat",
               "LESS": "-R", "PIP_PROGRESS_BAR": "off", "PIP_NO_INPUT": "1", "TQDM_DISABLE": "1",
               "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "GIT_TERMINAL_PROMPT": "0",
               # git never looks above the sandbox for a repository (scratch may sit inside one).
               "GIT_CEILING_DIRECTORIES": str(self.root)}
        if self.venv is not None:
            env["VIRTUAL_ENV"] = str(self.venv)
            path = f"{self.venv}/bin:{path}"
        if self.pythonpath:
            env["PYTHONPATH"] = ":".join(str(p) for p in self.pythonpath)
        env["PATH"] = path
        if not self.network:
            env["OHARA_SB_NETNS"] = "1"  # read by _ISOLATE_SH (brings loopback up)
        env.update(self.env)
        return env

    def ro_paths(self) -> list[Path]:
        """Read-only paths an isolated command sees besides the system dirs: the venv, the directory
        holding its Python install (uv keeps every interpreter and its version links side by side),
        and ``extra_ro``."""
        out = list(self.extra_ro)
        if self.venv is not None:
            out.append(Path(self.venv))
            exe = Path(os.path.realpath(Path(self.venv) / "bin" / "python"))
            installs = exe.parents[2] if len(exe.parents) > 2 else None
            if installs is not None and installs != Path("/") and not exe.is_relative_to("/usr"):
                out.append(installs)
        return out

    def isolated(self) -> bool:
        if self.isolate is False:
            return False
        if isolation_supported():
            return True
        if self.isolate:
            raise RuntimeError("isolate=True but the mount-namespace sandbox does not work on this node")
        return False

    def _argv(self, command: str) -> list[str]:
        lim = self.limits
        argv = ["prlimit", f"--as={lim.address_space}", f"--nproc={lim.nproc}", f"--fsize={lim.file_size}",
                f"--cpu={lim.cpu_seconds}", f"--nofile={lim.nofile}", "--", "bash", "-c", command]
        if self.isolated():
            binds = [x for p in self.ro_paths() for x in ("ro", str(p))] + ["rw", str(self.root)]
            return ["unshare", "-rm" if self.network else "-rmn", "sh", "-c", _ISOLATE_SH, "sh",
                    str(self.root / ".nr"), str(self.cwd), *binds, "--", *argv]
        if not self.network:
            if netns_supported():
                argv = ["unshare", "-rn", "sh", "-c", 'ip link set lo up 2>/dev/null; exec "$@"', "sh", *argv]
            else:
                warnings.warn("unshare -rn is not permitted here: sandbox commands keep network access",
                              stacklevel=3)
        return argv

    async def run(self, command: str, timeout: float | None = None) -> tuple[int, str]:
        """``(returncode, output)`` of ``bash -c command`` in ``testbed``; on timeout the process
        group is killed, ``returncode`` is 124 and the output ends with a timeout note."""
        timeout = self.limits.timeout if timeout is None else timeout
        limit = self.limits.output_chars
        proc = await asyncio.create_subprocess_exec(
            *self._argv(command), cwd=self.cwd, env=self._env(), stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, start_new_session=True)
        head, tail, total = bytearray(), bytearray(), 0

        async def pump():
            nonlocal tail, total
            while chunk := await proc.stdout.read(65536):
                total += len(chunk)
                room = limit * 4 - len(head)  # bytes; a UTF-8 char is at most 4
                if room > 0:
                    head.extend(chunk[:room])
                    chunk = chunk[room:]
                tail = (tail + chunk)[-limit * 4:]

        reader = asyncio.ensure_future(pump())
        timed_out = False
        loop = asyncio.get_running_loop()
        deadline, delay = loop.time() + timeout, 0.002
        try:
            # ``proc.wait()`` also waits for the pipe to close, which a background job (``cmd &``)
            # holds open: watch the exit status instead (set by the child watcher), polling with
            # backoff while the reader drains output.
            while proc.returncode is None:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    timed_out = True
                    break
                if reader.done():  # pipe closed: wait() no longer depends on it
                    try:
                        await asyncio.wait_for(proc.wait(), remaining)
                    except asyncio.TimeoutError:
                        timed_out = True
                    break
                await asyncio.wait({reader}, timeout=min(delay, remaining))
                delay = min(delay * 2, 0.05)
        finally:
            _killpg(proc.pid)  # also reaps background jobs (``cmd &``) left in the group
            try:  # Processes that left the group may hold the pipe open: do not wait for them.
                await asyncio.wait_for(reader, 5)
            except asyncio.TimeoutError:
                reader.cancel()
            rc = await proc.wait()
        text = head.decode("utf-8", "replace")
        if tail:
            skipped = total - len(head) - len(tail)
            text += (f"\n[... {skipped} bytes ...]\n" if skipped > 0 else "") + tail.decode("utf-8", "replace")
        text = cap_output(text, limit)
        if timed_out:
            return TIMEOUT_RC, text + f"\n[command timed out after {timeout:g} s and was killed]"
        return rc, text

    def cleanup(self):
        shutil.rmtree(self.root, ignore_errors=True)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        self.cleanup()


def _killpg(pid: int):
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
