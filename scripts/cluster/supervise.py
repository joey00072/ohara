#!/usr/bin/env python3
"""Keep a pretraining run going: resubmit the Slurm job (resume=auto) until the run is DONE.

    setsid nohup python3 scripts/cluster/supervise.py --run-dir /data/.../runs/stage1 --name stage1 \\
        --pool 'worker-[0-17]' --nodes 18 --min-nodes 8 --max-micro-batch 12 --batch-tokens 7077888 \\
        --time 48:00:00 --upsize-after 1800 \\
        --pusher-cmd 'RUN_NAME=stage1 CODE=/data/.../ohara bash /data/.../ohara/scripts/launch/hf_pusher.sh' \\
        -- examples/pretrain_hybrid.py --preset fsdp_full --config run.yaml >> supervise.log 2>&1 &

Each round: read node states (``sinfo``), drop drained/down nodes and nodes excluded so far,
pick the largest node count in ``--min-nodes``..``--nodes`` over which the global batch splits
(``node_counts``) and that has free nodes, choose the micro-batch that keeps the global batch
(so the LR schedule and data order are unchanged), submit ``run_pretrain_resilient.sbatch`` and
wait. Then classify the end from the run's goodput events (ohara.pretrain.resilience):
done/complete/stopped/health_stop end the supervisor; preempted (143), hang (watchdog) and
crashes are retried. Before the next submit, hosts with NEW hard GPU-health events during the
job (or always-fatal ones, ``health_bad``), node-attributed fatal GPU errors in the job log,
and hosts the watchdog found frozen join ``<run>/excluded.json`` (edit it to readmit a node; it
is re-read every round). A job on fewer than ``--nodes`` nodes is asked to save and exit (USR1)
once a larger valid count of nodes is free again (``--upsize-after``).

HF pusher (``--pusher-cmd``, optional): a shell command that SUBMITS the pusher as a Slurm job
named ``--pusher-name`` (``hf_pusher.sh`` does, unless it already runs inside a job: the
command gets no ``SLURM_*`` variables and is killed if it has not returned in 120 s, so the
pusher can never run here on the login pod, I6/I22). It is submitted only while the training
job is RUNNING (never ahead of training's nodes, I3/I9/I10), with exponential backoff after
failures (capped; at most ``--pusher-max-per-hour`` submissions per hour), and cancelled when a
training job has pended ``--pusher-yield-after`` s (it resumes from ``hf_push/state.json``;
I10). After the run is DONE it is kept alive until it writes ``<run>/hf_push/IDLE`` (newer
than ``DONE``): the pusher's done-signal, "DONE and every checkpoint pushed".

Restart-safe: one supervisor per run dir (``flock`` on ``<run>/supervise.lock``; a duplicate
exits, I4), and a restarted supervisor adopts the live training job (``supervisor_job.json``,
else a live job named ``--name`` writing into this run's logs) and the live pusher job
instead of submitting new ones. A Slurm query that fails is retried, never read as "no job".

Pure standard library: runs with the login node's python3.
"""

from __future__ import annotations

import argparse
import fcntl
import getpass
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SBATCH = REPO / "scripts" / "cluster" / "run_pretrain_resilient.sbatch"
NO_RETRY = ("done", "complete", "stopped", "health_stop")  # as ohara.pretrain.resilience.NO_RETRY
ALIVE = ("PENDING", "CONFIGURING", "RUNNING", "COMPLETING", "SUSPENDED", "REQUEUED", "RESIZING")
HARD_HEALTH = {"gpu_xid", "gpu_ecc", "gpu_remap", "nvlink", "dcgm_health"}
APP_XIDS = {13, 31, 43, 45, 68, 69}  # application faults (NVIDIA XID catalog), not the node
# Need a GPU reset or RMA whenever they show up, even if they predate the job: 48 double-bit
# ECC, 64 row-remap failure, 79 fallen off the bus, 95 uncontained ECC, 119/120 GSP fault,
# 140 unrecovered ECC. (94, contained ECC, only needs the application restarted: hard() drops it.)
FATAL_XIDS = {48, 64, 79, 95, 119, 120, 140}
BAD_STATES = {"drain", "drng", "down", "fail", "failg", "maint", "inval", "futr", "boot", "npc", "unk"}
NODE_FAULTS = [re.compile(p, re.I) for p in (
    r"uncorrectable ECC", r"\bECC error", r"\bXid\b", r"GPU is lost", r"fallen off the bus",
    r"busy or unavailable", r"cudaErrorDevicesUnavailable", r"IMEX\b.*(error|fail|not ready)",
    r"nvlink\b.*(error|fault|down)", r"NVML_ERROR_GPU_IS_LOST")]
PUSHER_IDLE = Path("hf_push") / "IDLE"  # the pusher's done-signal: run DONE and everything pushed
PUSHER_SUBMIT_TIMEOUT = 120.0  # s; a command still running by then runs the pusher itself: kill it
PUSHER_HEALTHY_S = 600.0  # a pusher job alive this long resets the backoff
PUSHER_BACKOFF_CAP = 1800.0


# -- policy (unit-tested) -----------------------------------------------------------------------


def fit_micro_batch(batch_tokens, seq_len, world, max_micro, cp=1):
    """(micro_batch, accumulation) with the global batch unchanged, largest micro-batch first.
    With context parallelism the ``cp`` ranks of a group share each sequence: world / cp readers."""
    if world % cp or batch_tokens % (seq_len * (world // cp)):
        return None
    per_rank = batch_tokens // (seq_len * (world // cp))
    for micro in range(min(max_micro, per_rank), 0, -1):
        if per_rank % micro == 0:
            return micro, per_rank // micro
    return None


def node_counts(batch_tokens, seq_len, gpus_per_node, max_micro, lo, hi, cp=1):
    """Node counts in [lo, hi] over which the global batch splits, largest first."""
    return [n for n in range(hi, lo - 1, -1)
            if fit_micro_batch(batch_tokens, seq_len, n * gpus_per_node, max_micro, cp)]


def expand(hostlist):
    """``worker-[8-11,13],worker-17`` -> names (Slurm hostlist syntax, one bracket level)."""
    names = []
    for prefix, inner, plain in re.findall(r"([^,\[]+)\[([^\]]+)\]|([^,\[\]]+)", hostlist):
        if plain:
            names.append(plain.strip())
            continue
        for part in inner.split(","):
            lo, _, hi = part.partition("-")
            width = len(lo) if lo.startswith("0") else 0
            names += [f"{prefix}{i:0{width}d}" for i in range(int(lo), int(hi or lo) + 1)]
    return names


def parse_sinfo(text):
    """``sinfo -h -N -o '%N %t'`` -> {node: compact state with flags}."""
    states = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            states[parts[0]] = parts[1]
    return states


def _base(state):
    return state.rstrip("*~#!%$@^-+")


def unusable(states):
    return {n for n, s in states.items() if _base(s) in BAD_STATES or s.endswith("*")}


def free(states):
    # "mix" counts: in our pool that is our own small CPU-only HF pusher sharing a node (sbatch
    # --mem-per-gpu/--cpus still has to fit; a real conflict pends, the pusher yields, I10).
    return {n for n, s in states.items() if _base(s) in ("idle", "mix") and not s.endswith("*")}


def choose_nodes(pool, states, excluded, target, minimum, wait_for_busy=False, counts=None):
    """Nodes for the next job, in pool order, or None (fewer than ``minimum`` usable: wait).

    ``counts``: the node counts the batch splits over, largest first (default: every count in
    ``minimum..target``). Takes the largest count that free nodes cover, so 17 free nodes give
    16 (not ``minimum``); if none, queues for the largest count of usable nodes.
    """
    counts = [c for c in (counts or range(target, minimum - 1, -1)) if minimum <= c <= target]
    bad = unusable(states) | set(excluded)
    usable = [n for n in pool if n not in bad and n in states]
    idle = [n for n in usable if n in free(states)]
    busy_last = idle + [n for n in usable if n not in idle]
    if len(usable) < minimum or not counts:
        return None
    if wait_for_busy and len(usable) >= counts[0]:
        chosen = busy_last[:counts[0]]
    elif any(c <= len(idle) for c in counts):
        chosen = idle[:next(c for c in counts if c <= len(idle))]
    elif any(c <= len(usable) for c in counts):
        chosen = busy_last[:next(c for c in counts if c <= len(usable))]
    else:
        return None
    return [n for n in pool if n in set(chosen)]


def hard(event):
    """A GPU-health event that should take a node out. Not: DCGM's power/clock throttling
    ("... can still perform workload", on every loaded GB300), application-caused XIDs (43 after
    a killed job, 13/31/45 ...), and contained errors that only need the application restarted."""
    if event.get("check") not in HARD_HEALTH:
        return False
    message = str(event.get("message", ""))
    if event.get("check") == "dcgm_health" and ("still perform" in message or "clocks event" in message):
        return False
    if event.get("check") == "gpu_xid":
        xid = re.search(r"XID (\d+)", message)
        if (xid and int(xid[1]) in APP_XIDS) or "contained error" in message:
            return False
    return True


def fatal(event, sample=None):
    """A hard event that takes a node out even when it predates the job: uncorrected ECC, a
    failed row remap (``remapped_rows.failure`` of that GPU in the sample), a lost GPU and the
    ``FATAL_XIDS``. A pending row remap is not: the GPU keeps training until its reset (I8)."""
    if not hard(event):
        return False
    check, message = event.get("check"), str(event.get("message", ""))
    if check == "gpu_ecc" or re.search(r"GPU is lost|fallen off the bus", message, re.I):
        return True
    xid = re.search(r"XID (\d+)", message)
    if xid and int(xid[1]) in FATAL_XIDS:
        return True
    if check == "gpu_remap":
        gpu = re.search(r"GPU(\d+)", message)
        return any((g.get("remapped_rows.failure") or 0) > 0 for g in (sample or {}).get("gpus", [])
                   if gpu is None or str(g.get("index")).split(".")[0] == gpu[1])
    return False


def _jsonl(path):
    for line in Path(path).read_text(errors="replace").splitlines():
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue


def health_bad(directory, start, first_step=None):
    """Hosts to take out after a job that started at ``start`` (gpu_health.py sidecar files).

    Fatal events (``fatal``) during the job always count. Other hard events count only if they
    are new: an event (check + message) the host already reported up to the job's first step,
    or, without one, in the sidecar's first sample of the job (taken at job start, before the
    trainer touches the GPUs) or any earlier job, predates the failure. The sidecar re-reports
    standing conditions in every sample (row remap pending) or at every start (DCGM incidents,
    NVLink counters), so without this a GPU with a remap pending since before launch got its
    node excluded after every unrelated failure (I8).
    """
    bad = set()
    for path in Path(directory).glob("*.jsonl"):
        seen, cutoff = set(), first_step
        for sample in sorted(_jsonl(path), key=lambda r: r.get("time", 0)):
            t, host = sample.get("time", 0), sample.get("host", path.stem)
            events = [e for e in sample.get("events", []) if hard(e)]
            if t >= start and any(fatal(e, sample) for e in events):
                bad.add(host)
            if t >= start and cutoff is None:
                cutoff = t  # the job's first sample: baseline
            if t < start or t <= cutoff:
                seen.update((e.get("check"), e.get("message")) for e in events)
            elif any((e.get("check"), e.get("message")) not in seen for e in events):
                bad.add(host)
    return bad


def log_bad(log, nodes):
    """Nodes with fatal GPU errors in an ``srun --label`` log (task i runs on ``nodes[i]``)."""
    bad = set()
    path = Path(log)
    if not path.exists():
        return bad
    for line in path.read_text(errors="replace").splitlines():
        match = re.match(r"\s*(\d+): (.*)", line)
        if match and int(match[1]) < len(nodes) and any(p.search(match[2]) for p in NODE_FAULTS):
            bad.add(nodes[int(match[1])])
    return bad


def read_job_events(run_dir, job):
    events = []
    for path in sorted((Path(run_dir) / "goodput").glob(f"*-{job}.jsonl")):
        events += list(_jsonl(path))
    return events


def classify(run_dir, job):
    """(reason, suspect hosts) for a finished job; see the module docstring for the policy."""
    if (Path(run_dir) / "DONE").exists():
        return "done", set()
    events = read_job_events(run_dir, job)
    suspects = {h for e in events if e.get("event") == "hang" for h in e.get("suspect_hosts", [])}
    exits = [e["reason"] for e in events if e.get("event") == "exit"]
    if exits:
        return exits[-1], suspects
    if any(e.get("event") == "hang" for e in events):
        return "hang", suspects
    return "crash", suspects


def pusher_idle(run_dir):
    """The pusher signalled "run DONE and everything pushed" (``hf_push/IDLE`` newer than DONE)."""
    idle, done = Path(run_dir) / PUSHER_IDLE, Path(run_dir) / "DONE"
    return idle.exists() and (not done.exists() or idle.stat().st_mtime >= done.stat().st_mtime)


# -- Slurm -----------------------------------------------------------------------------------------


def slurm(command):
    """(returncode, stdout, stderr): every Slurm call goes through here (tests replace it)."""
    result = subprocess.run(command, capture_output=True, text=True)
    return result.returncode, result.stdout, result.stderr


def sh(command, check=False):
    code, out, err = slurm(command)
    if check and code:
        raise RuntimeError(f"{' '.join(command)}: {err.strip()}")
    return out


def job_info(job):
    """``scontrol show job -o`` fields; {"JobState": "GONE"} once Slurm forgot the job (MinJobAge);
    None if slurmctld did not answer. Unknown is not ended: reading a failed query as "no job"
    would submit a second training job next to a running one."""
    code, out, err = slurm(["scontrol", "show", "job", "-o", str(job)])
    if code:
        return {"JobState": "GONE"} if "Invalid job id" in err else None
    return dict(re.findall(r"(\w+)=(\S*)", out))


def squeue_jobs(name):
    """[(job, state)] of our live jobs named ``name``, oldest first, or None if squeue failed."""
    code, out, _ = slurm(["squeue", "-h", "-u", getpass.getuser(), "-n", name, "-o", "%i %T"])
    if code:
        return None
    jobs = [tuple(line.split()[:2]) for line in out.splitlines() if len(line.split()) >= 2]
    return sorted(jobs, key=lambda j: int(re.sub(r"\D.*", "", j[0]) or 0))


class Pusher:
    """Keeps the HF pusher job alive (module docstring); ``tick`` once per supervisor poll."""

    def __init__(self, supervisor, command, name, backoff=60.0, max_per_hour=6):
        self.sup, self.command, self.name = supervisor, command, name
        self.backoff, self.max_per_hour = backoff, max_per_hour
        self.job, self.since = None, None  # the live pusher job we track and when we first saw it
        self.failures, self.next_try, self.attempts = 0, 0.0, []
        self.throttled = self.cancelled = False

    def tick(self, wanted, now=None):
        """Track the live pusher job; submit one if ``wanted`` and none is queued or running."""
        if not self.command:
            return
        now = time.time() if now is None else now
        jobs = squeue_jobs(self.name)
        if jobs is None:
            return  # squeue failed: never submit blind (a duplicate pusher would double-push)
        if jobs:
            job = jobs[-1][0]
            for other, _ in jobs[:-1]:  # two pushers would both write hf_push/state.json
                sh(["scancel", other])
                self.sup.event("pusher_cancel", other, why=f"duplicate of {job}")
            if job != self.job:
                self.sup.event("pusher_seen", job, state=jobs[-1][1])
                self.job, self.since = job, now
            if now - self.since >= PUSHER_HEALTHY_S:
                self.failures = 0
            return
        if self.job is not None:
            lived = now - self.since
            self.sup.event("pusher_gone", self.job, lived_s=round(lived), cancelled_by_us=self.cancelled)
            if not self.cancelled and lived < PUSHER_HEALTHY_S:
                self.fail(now)
            self.job = None
        self.cancelled = False
        if not wanted or now < self.next_try:
            return
        self.attempts = [t for t in self.attempts if now - t < 3600]
        if len(self.attempts) >= self.max_per_hour:
            if not self.throttled:
                self.sup.event("pusher_throttled", attempts_last_hour=len(self.attempts))
                self.throttled = True
            return
        self.throttled = False
        self.attempts.append(now)
        self.submit(now)

    def fail(self, now):
        self.failures += 1
        self.next_try = now + min(PUSHER_BACKOFF_CAP, self.backoff * 2 ** (self.failures - 1))

    def submit(self, now):
        # No SLURM_* in its environment: hf_pusher.sh runs the pusher in-process when it sees
        # SLURM_JOB_ID, which would put it here (the login pod: 4 GiB, I6/I22), not in a job.
        env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}
        process = subprocess.Popen(self.command, shell=True, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, start_new_session=True)
        try:
            out, _ = process.communicate(timeout=PUSHER_SUBMIT_TIMEOUT)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            self.fail(now)
            self.sup.event("pusher_submit_failed", why="command did not return: it must submit a job, "
                           "not run the pusher", failures=self.failures)
            return
        if process.returncode:
            self.fail(now)
            self.sup.event("pusher_submit_failed", rc=process.returncode, output=out.strip()[-500:],
                           failures=self.failures, retry_in=round(self.next_try - now))
            return
        job = re.search(r"Submitted batch job (\d+)", out)
        self.job, self.since = (job[1] if job else None), now  # no id: the next squeue finds it
        self.sup.event("pusher_submit", self.job or "?", failures=self.failures)

    def cancel(self, why):
        """Free its node (it resumes from hf_push/state.json); the next RUNNING tick resubmits."""
        jobs = squeue_jobs(self.name) if self.command else None
        for job, _ in jobs or []:
            sh(["scancel", job])
            self.sup.event("pusher_cancel", job, why=why)
        self.cancelled = bool(jobs)


class Supervisor:
    def __init__(self, args):
        self.args, self.run_dir = args, Path(args.run_dir)
        self.pool = expand(args.pool)
        for sub in ("goodput", "logs", "gpu_health"):
            (self.run_dir / sub).mkdir(parents=True, exist_ok=True)
        self.excluded_file = self.run_dir / "excluded.json"
        self.excluded = self.read_excluded()
        self.state_file = self.run_dir / "supervisor_job.json"
        self.lock_file, self.lock_fd = self.run_dir / "supervise.lock", None
        self.counts = node_counts(args.batch_tokens, args.seq_len, args.gpus_per_node, args.max_micro_batch,
                                  args.min_nodes, args.nodes, args.cp)
        if not self.counts:
            raise SystemExit(f"batch {args.batch_tokens} splits over none of {args.min_nodes}..{args.nodes} nodes")
        self.pusher = Pusher(self, args.pusher_cmd, args.pusher_name or f"{self.run_dir.name}-hfpush",
                             args.pusher_backoff, args.pusher_max_per_hour)

    def read_excluded(self):
        return set(json.loads(self.excluded_file.read_text())) if self.excluded_file.exists() else set()

    # -- one supervisor per run dir (I4) --

    def lock(self):
        """Hold ``supervise.lock`` (flock) for our lifetime; refuse to start next to a live supervisor.

        flock is released when the holder dies (even kill -9). The JSON inside (host, pid,
        mtime refreshed every poll) also catches a supervisor on another login pod in case the
        filesystem does not share flocks between hosts.
        """
        fd = os.open(self.lock_file, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            raise SystemExit(f"another supervisor holds {self.lock_file}: {self.lock_file.read_text().strip()}") from None
        try:
            other = json.loads(os.pread(fd, 4096, 0) or b"{}")
        except json.JSONDecodeError:
            other = {}
        age = time.time() - os.fstat(fd).st_mtime
        host, pid = socket.gethostname(), os.getpid()
        if other.get("pid") and other.get("pid") != pid:
            if other.get("host") == host and _is_supervisor(other["pid"], self.run_dir):
                os.close(fd)
                raise SystemExit(f"supervisor pid {other['pid']} is running for {self.run_dir}")
            if other.get("host") != host and age < max(300.0, 3 * self.args.poll):
                os.close(fd)
                raise SystemExit(f"supervisor pid {other['pid']} on {other.get('host')} beat {age:.0f} s ago; "
                                 f"remove {self.lock_file} if it is gone")
        os.ftruncate(fd, 0)
        os.pwrite(fd, json.dumps({"host": host, "pid": pid, "started": time.time()}).encode(), 0)
        self.lock_fd = fd
        # Our own pid (not a wrapper shell's): stopping this process is what stops the supervisor.
        (self.run_dir / "supervise.pid").write_text(f"{pid}\n")

    def unlock(self):
        if self.lock_fd is not None:
            os.ftruncate(self.lock_fd, 0)  # a clean stop: a supervisor on another host may start at once
            os.close(self.lock_fd)
            self.lock_fd = None

    def beat(self):
        if self.lock_fd is not None:
            os.utime(self.lock_file)

    def nap(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            self.beat()
            time.sleep(max(0.0, min(self.args.poll, end - time.time())))

    # -- jobs --

    def adopt(self):
        """(job, nodes) of a live training job of this run (a previous supervisor's), else None.

        Waits out failed Slurm queries rather than guessing: a restart must never submit a
        second training job (I4).
        """
        record = json.loads(self.state_file.read_text()) if self.state_file.exists() else None
        while True:
            live = squeue_jobs(self.args.name)
            info = job_info(record["job"]) if record else {}
            if live is not None and info is not None:
                break
            self.event("slurm_unreachable", where="adopt")
            self.nap(self.args.poll)
        if record and info.get("JobState") in ALIVE:
            self.event("adopt", record["job"], state=info["JobState"], nodes=record["nodes"])
            return record["job"], record["nodes"]
        logs = str(self.run_dir / "logs") + "/"
        for job, state in reversed(live):  # newest first: one the state file missed (I4)
            info = job_info(job) or {}
            if info.get("StdOut", "").startswith(logs) and info.get("JobState") in ALIVE:
                nodes = expand(info.get("NodeList", "(null)")) if info.get("NodeList", "(null)") != "(null)" \
                    else expand(info.get("ReqNodeList", ""))
                self.event("adopt", job, state=state, nodes=nodes, source="squeue")
                self.state_file.write_text(json.dumps({"job": job, "nodes": nodes}) + "\n")
                return job, nodes
        return None

    def event(self, kind, job="supervisor", **payload):
        record = {"event": kind, "time": time.time(), "job": str(job), **payload}
        with open(self.run_dir / "goodput" / "supervisor.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {kind} {json.dumps(payload)} job={job}", flush=True)

    def exclude(self, nodes, why, job):
        new = set(nodes) - self.excluded
        if new:
            self.excluded |= new
            self.excluded_file.write_text(json.dumps(sorted(self.excluded)) + "\n")
            self.event("exclude", job, nodes=sorted(new), why=why)

    def submit(self, nodes):
        a = self.args
        valid = [n for n in self.counts if n <= len(nodes)]
        if not valid:
            raise SystemExit(f"batch {a.batch_tokens} does not split over {len(nodes)} or fewer nodes")
        nodes = nodes[:valid[0]]
        world = len(nodes) * a.gpus_per_node
        fit = fit_micro_batch(a.batch_tokens, a.seq_len, world, a.max_micro_batch, a.cp)
        if fit is None:
            raise SystemExit(f"batch {a.batch_tokens} does not split over {world} GPUs x {a.seq_len}")
        micro, accum = fit
        workdir = a.workdir or str(REPO)
        command = ["sbatch", "--parsable", "-N", str(len(nodes)), f"--nodelist={','.join(nodes)}",
                   f"--time={a.time}", "-J", a.name, "-o", str(self.run_dir / "logs" / "%x-%j.out"),
                   f"--export=ALL,OHARA_RUN_DIR={self.run_dir},OHARA_WORKDIR={workdir},PYTHONPATH={workdir}",
                   *a.sbatch_arg, str(Path(workdir) / "scripts" / "cluster" / SBATCH.name), *a.command,
                   "--set", f"logging.out_dir={self.run_dir}", "--set", f"batch.micro_batch={micro}",
                   "--set", f"batch.batch_tokens={a.batch_tokens}", "--set", "checkpoint.resume=auto"]
        if a.dry_run:
            print(" ".join(command))
            raise SystemExit(0)
        job = sh(command, check=True).strip().split(";")[0]
        self.event("submit", job, nodes=nodes, world=world, micro_batch=micro, accum=accum,
                   excluded=sorted(self.excluded))
        self.state_file.write_text(json.dumps({"job": job, "nodes": nodes}) + "\n")
        return job, nodes

    def wait(self, job, nodes):
        a, started, asked, submitted, yielded, unknown = self.args, None, False, time.time(), False, 0
        while True:
            self.beat()
            info = job_info(job)
            if info is None:  # slurmctld did not answer: the job is not over, ask again
                unknown += 1
                if unknown == 1:
                    self.event("slurm_unreachable", job, where="wait")
                time.sleep(a.poll)
                continue
            unknown = 0
            state = info.get("JobState", "UNKNOWN")
            if state in ALIVE:
                if state == "RUNNING" and started is None:
                    started = time.time()
                if state == "PENDING" and not yielded and time.time() - submitted > a.pusher_yield_after:
                    self.pusher.cancel(f"training pending: {info.get('Reason')}")  # I10
                    yielded = True
                if state == "PENDING" and a.pending_timeout and time.time() - submitted > a.pending_timeout:
                    # Our nodes were taken between sinfo and sbatch: cancel and plan again.
                    self.event("pending_timeout", job, reason=info.get("Reason"))
                    sh(["scancel", str(job)])
                    submitted = float("inf")
                self.pusher.tick(wanted=state == "RUNNING")
                target = None
                if started and not asked and len(nodes) < a.nodes and time.time() - started > a.upsize_after:
                    target = self.upsize_target(nodes)
                if target:
                    self.event("upsize", job, nodes=len(nodes), target=target)
                    sh(["scancel", "--batch", "--signal=USR1", str(job)])  # the batch shell forwards it
                    asked = True
                time.sleep(a.poll)
                continue
            return state, info.get("ExitCode", "?"), started

    def upsize_target(self, nodes):
        """The largest valid node count above ``len(nodes)`` that free nodes now cover, else None."""
        states = parse_sinfo(sh(["sinfo", "-h", "-N", "-o", "%N %t"]))
        spare = [n for n in self.pool if n not in nodes and n in free(states) and n not in self.excluded]
        bigger = [c for c in self.counts if len(nodes) < c <= len(nodes) + len(spare)]
        return bigger[0] if bigger else None

    def report(self):
        script = Path(self.args.workdir or REPO) / "ohara" / "pretrain" / "resilience.py"
        print(sh([sys.executable, str(script), "report", str(self.run_dir)]), flush=True)

    def drain(self, code):
        """Run DONE: keep the pusher alive until it signals IDLE (or STOP), then return ``code``."""
        if self.pusher.command and (self.run_dir / "DONE").exists():
            self.event("pusher_drain")
            while not pusher_idle(self.run_dir) and not (self.run_dir / "STOP").exists():
                self.pusher.tick(wanted=True)
                self.nap(self.args.poll)
            self.event("pusher_idle")
        return code

    def loop(self):
        self.lock()
        a, failures, retries = self.args, 0, 0
        adopted = self.adopt()
        while True:
            if (self.run_dir / "DONE").exists():
                self.event("finished")
                self.report()
                return self.drain(0)
            if (self.run_dir / "STOP").exists():
                self.event("stop_file")
                return 0
            if adopted:
                (job, nodes), adopted = adopted, None
            else:
                self.excluded = self.read_excluded()  # an operator may have readmitted a node
                states = parse_sinfo(sh(["sinfo", "-h", "-N", "-o", "%N %t"]))
                nodes = choose_nodes(self.pool, states, self.excluded, a.nodes, a.min_nodes, a.wait_for_busy,
                                     self.counts)
                if nodes is None or len(nodes) < self.counts[-1]:
                    self.event("waiting", usable=[n for n in self.pool if n not in unusable(states) | self.excluded])
                    self.nap(a.poll * 5)
                    continue
                job, nodes = self.submit(nodes)
            state, code, started = self.wait(job, nodes)
            self.event("job_end", job, state=state, exit_code=code)
            if state == "CANCELLED" and started is None:  # pending timeout: nothing ran, plan again
                self.nap(a.retry_delay)
                continue
            reason, suspects = classify(self.run_dir, job)
            log = self.run_dir / "logs" / f"{a.name}-{job}.out"
            events = read_job_events(self.run_dir, job)
            starts = [e["time"] for e in events if e.get("event") == "job_start"]  # batch script, epoch s
            firsts = [e["time"] for e in events if e.get("event") == "first_step"]
            start = min(starts) if starts else (started or time.time()) - 60
            first = min(firsts) if firsts else None
            self.exclude(suspects, "watchdog: heartbeat thread silent", job)
            self.exclude(health_bad(self.run_dir / "gpu_health", start, first) & set(nodes), "gpu_health", job)
            self.exclude(log_bad(log, nodes), "fatal GPU error in log", job)
            if reason in NO_RETRY:
                self.event("no_retry", job, reason=reason)
                self.report()
                return self.drain(0 if reason in ("done", "complete", "stopped") else 3)
            progressed = first is not None
            failures = 0 if progressed else failures + 1
            retries += 1
            if failures >= a.max_failures or retries > a.max_retries:
                self.event("give_up", job, failures=failures, retries=retries)
                return 1
            delay = a.retry_delay if reason == "preempted" else a.retry_delay * (1 + 2 * failures)
            self.event("retry", job, reason=reason, delay=delay)
            self.nap(delay)


def _is_supervisor(pid, run_dir):
    """A live process on this host running supervise.py for ``run_dir`` (/proc cmdline and cwd)."""
    try:
        argv = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace").split("\0")
        cwd = os.readlink(f"/proc/{pid}/cwd")
    except OSError:
        return False
    dirs = [b for a, b in zip(argv, argv[1:]) if a == "--run-dir"] + \
        [a.split("=", 1)[1] for a in argv if a.startswith("--run-dir=")]
    return any(a.endswith("supervise.py") for a in argv) and \
        any((Path(cwd) / d).resolve() == Path(run_dir).resolve() for d in dirs)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, help="logging.out_dir of the run (events, heartbeats, logs)")
    parser.add_argument("--pool", default="worker-[0-17]", help="candidate nodes (Slurm hostlist)")
    parser.add_argument("--nodes", type=int, default=18)
    parser.add_argument("--min-nodes", type=int, default=8)
    parser.add_argument("--gpus-per-node", type=int, default=4)
    parser.add_argument("--wait-for-busy", action="store_true",
                        help="queue for --nodes when a node is allocated to another job instead of falling back")
    parser.add_argument("--batch-tokens", type=int, default=7_077_888)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--max-micro-batch", type=int, default=12)
    parser.add_argument("--cp", type=int, default=1, help="context-parallel size (pass parallel.cp too)")
    parser.add_argument("--time", default="48:00:00")
    parser.add_argument("--name", default="ohara-run")
    parser.add_argument("--workdir", help="repo copy on the cluster (default: this script's repo)")
    parser.add_argument("--sbatch-arg", action="append", default=[], help="extra sbatch argument (repeatable)")
    parser.add_argument("--poll", type=float, default=60.0)
    parser.add_argument("--retry-delay", type=float, default=30.0)
    parser.add_argument("--max-failures", type=int, default=4, help="consecutive jobs without a step")
    parser.add_argument("--max-retries", type=int, default=100)
    parser.add_argument("--pending-timeout", type=float, default=900.0,
                        help="s a job may stay PENDING before it is cancelled and re-planned (0: never)")
    parser.add_argument("--upsize-after", type=float, default=1800.0, help="s on fewer than --nodes before upsizing")
    parser.add_argument("--pusher-cmd", help="shell command that submits the HF pusher Slurm job (hf_pusher.sh)")
    parser.add_argument("--pusher-name", help="Slurm job name of the pusher (default <run dir name>-hfpush)")
    parser.add_argument("--pusher-backoff", type=float, default=60.0,
                        help="s before resubmitting a failed pusher, doubled per failure (capped at 30 min)")
    parser.add_argument("--pusher-max-per-hour", type=int, default=6, help="pusher submissions per hour at most")
    parser.add_argument("--pusher-yield-after", type=float, default=120.0,
                        help="s a training job may pend before the pusher is cancelled to free its node")
    parser.add_argument("--dry-run", action="store_true", help="print the first sbatch command and exit")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- <train script> <args>")
    args = parser.parse_args(argv)
    args.command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not args.command:
        parser.error("missing the training command after --")
    return args


def main():
    supervisor = Supervisor(parse_args())
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # kill <pid> releases the lock cleanly
    try:
        return supervisor.loop()
    finally:
        supervisor.unlock()


if __name__ == "__main__":
    sys.exit(main())
