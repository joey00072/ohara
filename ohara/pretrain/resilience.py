"""Goodput for long runs: graceful preemption, hang detection and wall-clock accounting.

Pieces (docs/pretrain/goodput.md):

- ``Preemption``: SIGTERM / SIGUSR1 handlers that only set a flag, plus a ``STOP`` file in the run
  directory for a graceful stop by hand. ``Resilience.step_end`` all-reduces the flags (and
  rank 0's "temporary checkpoint due") over the default group's gloo backend: one tiny CPU
  collective per step, no device sync. The trainer then saves and raises ``Preempted`` (exit 143).
- ``Heartbeat``: every rank's last completed step, rewritten by a daemon thread to
  ``<run>/heartbeat/<job>/rank<r>.json``. ``watch`` (a sidecar in the batch script) kills the job
  when a rank makes no progress for ``max(min_s, factor x step time)`` (longer grace while starting
  up, restoring or saving), and names hosts whose heartbeat thread itself went silent.
- ``set_collective_timeout``: after the first step, lower every process group's timeout
  (30 min during init/compile -> 10 min).
- Goodput events go to ``<run>/goodput/<source>-<job>.jsonl`` (trainer, watchdog, batch script,
  supervisor each write their own file; NFS appends from several hosts are not atomic).
  ``goodput_report`` turns them into goodput = productive step time / wall time with a breakdown.

    python -m ohara.pretrain.resilience report <run_dir>
    python -m ohara.pretrain.resilience watch --run-dir <run_dir> --job $SLURM_JOB_ID

The module imports torch lazily so the report and the watchdog run with any Python 3.10+.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

PROCESS_START = time.time()
PREEMPTED_EXIT = 143  # 128 + SIGTERM: the scheduler / supervisor retries
STOP_FILE = "STOP"  # touch <run>/STOP: save and exit, the supervisor does not resubmit
PREEMPT_FILE = "PREEMPT"  # touch <run>/PREEMPT: save and exit 143 like a signal; the supervisor resubmits
DONE_FILE = "DONE"  # written when the planned steps are complete
NO_RETRY = ("done", "complete", "stopped", "health_stop")


class Preempted(SystemExit):
    """Raised after the preemption save; exits with 143 so the supervisor resubmits."""

    def __init__(self, reason):
        super().__init__(PREEMPTED_EXIT)
        self.reason = reason


class HealthStop(RuntimeError):
    """The health checker stopped training: the supervisor must not retry."""


def job_id():
    return os.environ.get("SLURM_JOB_ID", "local")


def _append(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record, default=str) + "\n")


def _atomic_json(path, payload):
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, default=str))
    temporary.replace(path)


class GoodputLog:
    """Append-only wall-clock events of one writer (``source``) for one job."""

    def __init__(self, run_dir, source, job=None, enabled=True):
        self.job = job or job_id()
        self.path = Path(run_dir) / "goodput" / f"{source}-{self.job}.jsonl" if enabled else None

    def event(self, name, /, **payload):
        if self.path is not None:
            _append(self.path, {"event": name, "time": time.time(), "job": self.job, **payload})


class Preemption:
    """Signal handlers that only record the signal; the loop decides when to stop."""

    def __init__(self, signals=("SIGTERM", "SIGUSR1"), stop_file=None, preempt_file=None):
        self.signal, self.stop_file = None, Path(stop_file) if stop_file else None
        self.preempt_file = Path(preempt_file) if preempt_file else None
        if threading.current_thread() is threading.main_thread():
            for name in signals:
                signal.signal(getattr(signal, name), self._handler)

    def _handler(self, signum, frame):
        self.signal = self.signal or signal.Signals(signum).name

    def local(self, check_file=True):
        """0 = run on, 1 = stop file (graceful stop), 2 = signal (preempted)."""
        if self.signal:
            return 2
        if check_file and self.preempt_file is not None and self.preempt_file.exists():
            self.preempt_file.unlink(missing_ok=True)  # consumed: the restarted job must not stop again
            self.signal = "PREEMPT_FILE"
            return 2
        return int(bool(check_file and self.stop_file is not None and self.stop_file.exists()))


class Heartbeat:
    """``beat`` only updates memory; a daemon thread writes ``rank<r>.json`` every ``every`` s.

    ``time`` is the last progress (a completed step or the start of a phase), ``written`` the
    thread's last write: a stale ``time`` with a fresh ``written`` is a stuck trainer, a stale
    ``written`` a stuck host (frozen node, hung filesystem).
    """

    def __init__(self, directory, rank, world, every=10.0):
        self.path = Path(directory) / f"rank{rank:05d}.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.every, self.closed = every, threading.Event()
        self.state = {"rank": rank, "world": world, "host": socket.gethostname(), "pid": os.getpid(),
                      "step": None, "time": time.time(), "phase": "startup", "grace": None, "step_time": None}
        self.lock = threading.Lock()
        self.write()
        self.thread = threading.Thread(target=self._loop, daemon=True, name="heartbeat")
        self.thread.start()

    def beat(self, step, step_time=None):
        with self.lock:
            self.state.update(step=step, time=time.time(), phase="train", grace=None)
            if step_time is not None:
                self.state["step_time"] = step_time

    def phase(self, name, grace=None):
        """Enter a phase with its own deadline (s) until the next ``beat``; ``exit`` ends watching."""
        with self.lock:
            self.state.update(phase=name, time=time.time(), grace=grace)
        self.write()

    def write(self):
        with self.lock:
            payload = {**self.state, "written": time.time()}
        try:
            _atomic_json(self.path, payload)
        except OSError:
            pass  # a filesystem hiccup must never stop training

    def _loop(self):
        while not self.closed.wait(self.every):
            self.write()

    def close(self, reason=None, error=None):
        self.closed.set()
        with self.lock:
            self.state.update(phase="exit", reason=reason, error=error, time=time.time())
        self.write()


def set_collective_timeout(minutes):
    """Set every process group's timeout (NCCL and gloo backends alike)."""
    import torch.distributed as dist
    from torch.distributed import distributed_c10d as c10d

    if not dist.is_initialized():
        return 0
    setter = getattr(dist, "set_timeout", None) or c10d._set_pg_timeout
    count = 0
    for group in list(c10d._world.pg_map):
        try:
            setter(timedelta(minutes=minutes), group)
            count += 1
        except (RuntimeError, ValueError, AssertionError):
            pass
    return count


@dataclass
class ResilienceConfig:
    """``PretrainConfig.resilience``."""

    enabled: bool = True
    signals: tuple = ("SIGTERM", "SIGUSR1")
    collective_timeout_minutes: float = 10.0  # after the first step; init/compile keep the mesh's 30
    heartbeat_every_s: float = 10.0
    progress_every_s: float = 60.0  # goodput "progress" events (rank 0)
    restore_grace_s: float = 1800.0  # watchdog deadlines while restoring / saving synchronously
    save_grace_s: float = 900.0


@dataclass
class StepFlags:
    stop: str | None = None  # None, "stopped" (STOP file) or "preempted" (signal)
    save: bool = False  # a time-based temporary checkpoint is due (agreed by every rank)


class Resilience:
    """The trainer's side: signals, heartbeat, goodput events, collective timeout."""

    def __init__(self, cfg: ResilienceConfig, run_dir, rank=0, world=1):
        self.cfg, self.rank, self.world = cfg, rank, world
        self.run_dir, self.job = Path(run_dir), job_id()
        self.goodput = GoodputLog(run_dir, "train", self.job, enabled=cfg.enabled and rank == 0)
        self.heartbeat = Heartbeat(self.run_dir / "heartbeat" / self.job, rank, world, cfg.heartbeat_every_s) \
            if cfg.enabled else None
        self.preemption = Preemption(cfg.signals if cfg.enabled else (), self.run_dir / STOP_FILE,
                                     self.run_dir / PREEMPT_FILE)
        self.first_step, self.last_end, self.window = None, None, (time.time(), 0)
        self.last_progress = 0.0
        # Its own gloo group: the per-step flag all-reduce must not interleave with collectives
        # that other threads (DCP's async writer) run on the default group.
        import torch.distributed as dist

        self.group = dist.new_group(backend="gloo") if world > 1 and dist.is_initialized() else None
        self.event("init", world=world, host=socket.gethostname(), process_start=PROCESS_START,
                   restart=os.environ.get("SLURM_RESTART_COUNT"))

    def event(self, name, /, **payload):
        self.goodput.event(name, **payload)

    def phase(self, name, grace=None, **payload):
        if self.heartbeat is not None:
            self.heartbeat.phase(name, grace)
        if payload:
            self.event(name, **payload)

    def restored(self, step, seconds, **payload):
        """After a load: log it and restart the startup deadline (compile and the first step follow)."""
        self.phase("startup")
        self.event("restore_done", step=step, seconds=seconds, **payload)

    def step_end(self, step, save_due=False):
        """After each optimizer step: heartbeat, then one gloo all-reduce of (stop, save)."""
        now = time.time()
        step_time = now - self.last_end if self.last_end is not None else None
        self.last_end = now
        if self.heartbeat is not None:
            self.heartbeat.beat(step, step_time)
        if self.first_step is None:
            self.first_step = step
            self.window = (now, step)
            self.event("first_step", step=step, since_start=now - PROCESS_START)
            if self.cfg.enabled and self.cfg.collective_timeout_minutes:
                set_collective_timeout(self.cfg.collective_timeout_minutes)
        elif now - self.last_progress >= self.cfg.progress_every_s and step > self.window[1]:
            start, start_step = self.window
            self.event("progress", step=step, step_time=(now - start) / (step - start_step))
            self.window, self.last_progress = (now, step), now
        if not self.cfg.enabled:
            return StepFlags(save=bool(save_due))
        flags = [self.preemption.local(check_file=self.rank == 0), int(bool(save_due) and self.rank == 0)]
        if self.world > 1:
            import torch
            import torch.distributed as dist

            tensor = torch.tensor(flags, dtype=torch.int32)  # CPU, this object's own gloo group
            dist.all_reduce(tensor, op=dist.ReduceOp.MAX, group=self.group)
            flags = tensor.tolist()
        return StepFlags(stop={0: None, 1: "stopped", 2: "preempted"}[flags[0]], save=bool(flags[1]))

    def close(self, error=None, *, step=None, done=False):
        """Exit event (rank 0) and heartbeat; ``DONE`` marker when the planned steps are done."""
        if isinstance(error, Preempted):
            reason = error.reason
        elif isinstance(error, HealthStop):
            reason = "health_stop"
        elif error is not None:
            reason = "crash"
        else:
            reason = "done" if done else "complete"
        message = None if error is None or isinstance(error, Preempted) else repr(error)[:2000]
        self.event("exit", reason=reason, step=step, error=message, signal=self.preemption.signal)
        if self.heartbeat is not None:
            self.heartbeat.close(reason, message)
        if reason == "done" and self.rank == 0:
            (self.run_dir / DONE_FILE).write_text(json.dumps({"step": step, "time": time.time()}) + "\n")
        return reason


# -- hang watchdog (sidecar) ------------------------------------------------------------------


def read_heartbeats(directory):
    beats = []
    for path in sorted(Path(directory).glob("rank*.json")):
        try:
            beats.append(json.loads(path.read_text()))
        except (OSError, json.JSONDecodeError):
            continue
    return beats


def stalled(beats, now, *, started, min_s=300.0, factor=20.0, startup_s=2700.0, silent_s=120.0):
    """``(stale ranks, suspect hosts)`` from the heartbeat files.

    A rank is stale when its last progress is older than its deadline: the phase's grace, the
    startup timeout before the first step, else ``max(min_s, factor x step time)`` (fixed, not
    adaptive: recompiles cause legitimate spikes). Missing ranks count as stale once the startup
    timeout has passed. Suspect hosts have heartbeat threads silent for ``silent_s`` while other
    hosts' threads still write.
    """
    stale = []
    for b in beats:
        if b.get("phase") == "exit":
            continue
        if b.get("grace"):
            limit = b["grace"]
        elif b.get("phase") == "startup" or b.get("step") is None:
            limit = startup_s
        else:
            limit = max(min_s, factor * (b.get("step_time") or 0.0))
        if now - b["time"] > limit:
            stale.append({"rank": b["rank"], "host": b.get("host"), "age": now - b["time"], "limit": limit,
                          "phase": b.get("phase"), "step": b.get("step")})
    world = max((b.get("world", 0) for b in beats), default=0)
    if now - started > startup_s:
        seen = {b["rank"] for b in beats}
        stale += [{"rank": r, "host": None, "age": now - started, "limit": startup_s, "phase": "missing"}
                  for r in range(world) if r not in seen]
    hosts = {}
    for b in beats:
        if b.get("phase") != "exit":
            fresh = now - b.get("written", 0) <= silent_s
            hosts[b.get("host")] = hosts.get(b.get("host"), False) or fresh
    suspects = sorted(h for h, fresh in hosts.items() if not fresh) if any(hosts.values()) else []
    return stale, suspects


def watch(run_dir, job, *, poll=30.0, min_s=300.0, factor=20.0, startup_s=2700.0, kill=None, clock=time.time,
          sleep=time.sleep, until=None, confirm=3):
    """Poll the job's heartbeats; on a stall log a ``hang`` event and kill the job.

    Returns the hang record, or None when every rank exited (or ``until()`` is true).
    """
    directory = Path(run_dir) / "heartbeat" / str(job)
    log = GoodputLog(run_dir, "watchdog", str(job))
    started = clock()
    kill = kill or (lambda: subprocess.run(["scancel", "--signal=KILL", "--full", str(job)], check=False))
    strikes = 0  # consecutive stale polls: one failed NFS read (file mid-replace) must not kill the run
    last = {}  # rank -> last beat read: a failed read keeps the previous one (S2 P7: with 64 ranks under NFS
    # load some rank's file was mid-replace on three polls in a row, so "missing" ranks killed a healthy run)
    while until is None or not until():
        for b in read_heartbeats(directory):
            last[b.get("rank")] = b
        beats = list(last.values())
        if beats and all(b.get("phase") == "exit" for b in beats) and len(beats) >= beats[0].get("world", 1):
            return None
        now = clock()
        stale, suspects = stalled(beats, now, started=started, min_s=min_s, factor=factor, startup_s=startup_s)
        strikes = strikes + 1 if stale else 0
        if stale and strikes < confirm:
            print(f"[watchdog] stale on poll {strikes}/{confirm}, re-checking: {json.dumps(stale[:4], default=str)}", flush=True)
        elif stale:
            record = {"stale": stale[:16], "stale_ranks": len(stale), "suspect_hosts": suspects,
                      "steps": sorted({b.get("step") for b in beats if b.get("step") is not None})[-4:]}
            log.event("hang", **record)
            print(f"[watchdog] hang: {json.dumps(record, default=str)}", flush=True)
            kill()
            return record
        sleep(poll)
    return None


# -- goodput report ---------------------------------------------------------------------------


def read_events(run_dir):
    events = []
    for path in sorted((Path(run_dir) / "goodput").glob("*.jsonl")):
        for line in path.read_text().splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return sorted(events, key=lambda e: e["time"])


def goodput_report(run_dir=None, events=None):
    """Goodput = (net steps x median step time) / wall time, and where the rest went.

    Per job: queue (submit -> batch start), startup (batch start -> first step, minus restore),
    restore, lost (steps redone after the next job resumed from an older checkpoint),
    checkpoint stall, shutdown (preemption -> exit), and gap (between a job's end and the next
    submit). "other" is whatever remains: slow steps, logging, evals, stragglers.
    """
    events = read_events(run_dir) if events is None else sorted(events, key=lambda e: e["time"])
    if not events:
        return {}
    jobs = {}
    for e in events:
        jobs.setdefault(str(e.get("job")), []).append(e)
    jobs.pop("supervisor", None)
    times = [e["step_time"] for e in events if e["event"] == "progress" and e.get("step_time")]
    ideal = statistics.median(times) if times else 0.0
    order = sorted(jobs, key=lambda j: jobs[j][0]["time"])
    out = {"jobs": [], "ideal_step_s": ideal}
    totals = dict.fromkeys(("queue", "startup", "restore", "lost", "checkpoint_stall", "shutdown", "gap"), 0.0)
    first_step = last_step = None
    previous_end, previous_max = None, None
    for job in order:
        ev = jobs[job]
        kinds = {}
        for e in ev:
            kinds.setdefault(e["event"], []).append(e)
        submit = kinds.get("submit", [None])[0]
        start = kinds.get("job_start", kinds.get("init", [ev[0]]))[0]
        restore = kinds.get("restore_done", [None])[0]
        first = kinds.get("first_step", [None])[0]
        end = max(e["time"] for e in ev)
        steps = [e["step"] for e in ev if e.get("step") is not None and e["event"] in
                 ("first_step", "progress", "exit", "checkpoint", "preempt")]
        resumed = restore["step"] if restore else (first["step"] - 1 if first else None)
        record = {"job": job, "start": start["time"], "end": end, "resumed_step": resumed,
                  "max_step": max(steps) if steps else None,
                  "exit": next((e["reason"] for e in reversed(ev) if e["event"] == "exit"), None),
                  "hang": any(e["event"] == "hang" for e in ev)}
        if record["exit"] is None and record["hang"]:
            record["exit"] = "hang"
        if submit is not None:
            totals["queue"] += start["time"] - submit["time"]
            if previous_end is not None:
                totals["gap"] += max(0.0, submit["time"] - previous_end)
        elif previous_end is not None:
            totals["gap"] += max(0.0, start["time"] - previous_end)
        restore_s = restore.get("seconds", 0.0) if restore else 0.0
        totals["restore"] += restore_s
        if first is not None:
            totals["startup"] += max(0.0, first["time"] - start["time"] - restore_s - ideal)
        else:
            totals["startup"] += max(0.0, end - start["time"] - restore_s)
        totals["checkpoint_stall"] += sum(e.get("stall_s", 0.0) for e in kinds.get("checkpoint", []))
        preempt = kinds.get("preempt", [None])[0]
        if preempt is not None:
            totals["shutdown"] += end - preempt["time"]
        if previous_max is not None and resumed is not None and previous_max > resumed:
            totals["lost"] += (previous_max - resumed) * ideal
        if first is not None:
            first_step = resumed if first_step is None else first_step
        if record["max_step"] is not None:
            last_step = max(last_step or 0, record["max_step"])
            previous_max = record["max_step"]
        previous_end = end
        out["jobs"].append(record)
    wall = events[-1]["time"] - events[0]["time"]
    productive = ((last_step or 0) - (first_step or 0)) * ideal
    totals = {k: round(v, 1) for k, v in totals.items()}
    out |= {"wall_s": round(wall, 1), "productive_s": round(productive, 1),
            "goodput": productive / wall if wall > 0 else 0.0, "steps": [first_step, last_step],
            "lost_s": totals, "other_s": round(wall - productive - sum(totals.values()), 1)}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    report = sub.add_parser("report", help="goodput breakdown of a run directory")
    report.add_argument("run_dir")
    w = sub.add_parser("watch", help="hang watchdog for one job (runs in the batch script)")
    w.add_argument("--run-dir", required=True)
    w.add_argument("--job", default=job_id())
    w.add_argument("--poll", type=float, default=30.0)
    w.add_argument("--min-s", type=float, default=300.0)
    w.add_argument("--factor", type=float, default=20.0)
    w.add_argument("--startup-s", type=float, default=2700.0)
    args = parser.parse_args(argv)
    if args.command == "report":
        print(json.dumps(goodput_report(args.run_dir), indent=2, default=str))
        return 0
    record = watch(args.run_dir, args.job, poll=args.poll, min_s=args.min_s, factor=args.factor,
                   startup_s=args.startup_s)
    return 124 if record else 0


if __name__ == "__main__":
    sys.exit(main())
