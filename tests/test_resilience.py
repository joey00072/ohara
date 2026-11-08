"""Goodput machinery on CPU: signals, agreed stop, heartbeat watchdog, checkpoint tiers,
goodput report, and the Slurm supervisor's policy (scripts/cluster/supervise.py)."""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp

from ohara.pretrain import checkpoint as ckpt
from ohara.pretrain import resilience as rs

ROOT = Path(__file__).resolve().parents[1]


def _supervise():
    spec = importlib.util.spec_from_file_location("supervise", ROOT / "scripts" / "cluster" / "supervise.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def restore_signals():
    saved = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGUSR1)}
    yield
    for s, handler in saved.items():
        signal.signal(s, handler)


def test_signal_sets_flag_only(tmp_path, restore_signals):
    p = rs.Preemption(stop_file=tmp_path / rs.STOP_FILE)
    assert p.local() == 0
    (tmp_path / rs.STOP_FILE).touch()
    assert p.local() == 1 and p.local(check_file=False) == 0
    os.kill(os.getpid(), signal.SIGUSR1)  # Slurm's --signal=USR1@<s>
    assert p.signal == "SIGUSR1" and p.local() == 2
    os.kill(os.getpid(), signal.SIGTERM)  # the first signal is kept
    assert p.signal == "SIGUSR1"


def test_resilience_single_rank(tmp_path, restore_signals, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "77")
    r = rs.Resilience(rs.ResilienceConfig(heartbeat_every_s=0.05, progress_every_s=0), tmp_path)
    assert r.step_end(1) == rs.StepFlags()
    assert r.step_end(2, save_due=True).save
    os.kill(os.getpid(), signal.SIGTERM)
    assert r.step_end(3).stop == "preempted"
    r.heartbeat.write()  # the thread writes every heartbeat_every_s
    beat = json.loads((tmp_path / "heartbeat" / "77" / "rank00000.json").read_text())
    assert beat["step"] == 3 and beat["phase"] == "train" and beat["step_time"] is not None
    assert r.close(rs.Preempted("preempted"), step=3) == "preempted"
    assert not (tmp_path / rs.DONE_FILE).exists()
    events = rs.read_events(tmp_path)
    assert [e["event"] for e in events] == ["init", "first_step", "progress", "progress", "exit"]
    assert events[-1]["signal"] == "SIGTERM"
    r2 = rs.Resilience(rs.ResilienceConfig(), tmp_path)
    assert r2.close(None, step=9, done=True) == "done" and (tmp_path / rs.DONE_FILE).exists()
    assert rs.Resilience(rs.ResilienceConfig(), tmp_path).close(rs.HealthStop("x")) == "health_stop"
    assert rs.Resilience(rs.ResilienceConfig(), tmp_path).close(ValueError("x")) == "crash"


def _agree_worker(rank, world, rendezvous, directory, out):
    import torch.distributed as dist

    dist.init_process_group("gloo", rank=rank, world_size=world, init_method=rendezvous)
    try:
        r = rs.Resilience(rs.ResilienceConfig(collective_timeout_minutes=5), directory, rank, world)
        flags = [r.step_end(1, save_due=True)]  # rank 0's clock decides; every rank saves
        if rank == 1:
            os.kill(os.getpid(), signal.SIGUSR1)  # only one rank is signalled
        flags.append(r.step_end(2))
        Path(out, f"{rank}.json").write_text(json.dumps([[f.stop, f.save] for f in flags]))
    finally:
        dist.destroy_process_group()


def test_ranks_agree_on_stop(tmp_path):
    mp.spawn(_agree_worker, args=(2, f"file://{tmp_path / 'pg'}", str(tmp_path / "run"), str(tmp_path)), nprocs=2)
    for rank in range(2):
        assert json.loads((tmp_path / f"{rank}.json").read_text()) == [[None, True], ["preempted", False]]


def _beat(rank, now, *, step=10, age=0.0, step_time=4.0, phase="train", grace=None, host="a", written=None, world=4):
    return {"rank": rank, "world": world, "host": host, "step": step, "time": now - age, "phase": phase,
            "grace": grace, "step_time": step_time, "written": now if written is None else written}


def test_stall_deadlines():
    now = 10_000.0
    ok = [_beat(r, now, age=200) for r in range(4)]
    assert rs.stalled(ok, now, started=0) == ([], [])  # 200 s < max(300, 20 x 4)
    slow = [_beat(r, now, age=500, step_time=30.0) for r in range(4)]
    assert rs.stalled(slow, now, started=0)[0] == []  # 20 x 30 s = 600 s
    hung = [_beat(r, now, age=400) for r in range(4)]
    stale, suspects = rs.stalled(hung, now, started=0)
    assert [s["rank"] for s in stale] == [0, 1, 2, 3] and suspects == []
    saving = [_beat(r, now, age=400, phase="save", grace=900) for r in range(4)]
    assert rs.stalled(saving, now, started=0)[0] == []
    startup = [_beat(r, now, age=2000, step=None, phase="startup") for r in range(4)]
    assert rs.stalled(startup, now, started=now - 2000)[0] == []
    assert len(rs.stalled(startup, now + 800, started=now - 2000)[0]) == 4
    # Rank 3 never wrote a heartbeat: stale once the startup timeout passed.
    assert [s["rank"] for s in rs.stalled(ok[:3], now, started=now - 3000)[0]] == [3]
    # Host b's heartbeat thread is silent while host a's writes: b is a suspect.
    frozen = [_beat(0, now, host="a"), _beat(1, now, host="a"),
              _beat(2, now, age=400, host="b", written=now - 400), _beat(3, now, age=400, host="b", written=now - 400)]
    stale, suspects = rs.stalled(frozen, now, started=0)
    assert [s["rank"] for s in stale] == [2, 3] and suspects == ["b"]
    done = [_beat(r, now, age=5000, phase="exit") for r in range(4)]
    assert rs.stalled(done, now, started=0) == ([], [])


def test_watchdog_kills_hung_job(tmp_path):
    directory = tmp_path / "heartbeat" / "5"
    beats = [rs.Heartbeat(directory, r, 2, every=3600) for r in range(2)]
    for b in beats:
        b.beat(7, step_time=2.0)
        b.write()
    clock = SimpleNamespace(now=time.time())
    killed = []

    def sleep(seconds):
        clock.now += seconds

    record = rs.watch(tmp_path, 5, poll=60, kill=lambda: killed.append(1), clock=lambda: clock.now, sleep=sleep)
    assert killed == [1] and record["stale_ranks"] == 2 and record["steps"] == [7]
    assert clock.now - beats[0].state["time"] > 300  # fixed floor, not 20 x 2 s
    hang = [e for e in rs.read_events(tmp_path) if e["event"] == "hang"]
    assert len(hang) == 1 and hang[0]["job"] == "5"
    for b in beats:
        b.close("done")
    assert rs.watch(tmp_path, 5, kill=lambda: killed.append(2), sleep=sleep) is None and killed == [1]


class _Mesh(SimpleNamespace):
    world, rank, is_main, device = 1, 0, True, torch.device("cpu")
    dims = SimpleNamespace(describe=dict)


def _checkpointer(directory, **kwargs):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 2))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    model(torch.randn(4, 8)).sum().backward()
    optimizer.step()
    events = []
    saver = ckpt.Checkpointer(directory, model, optimizer, _Mesh(), log=lambda name, /, **p: events.append(p), **kwargs)
    return saver, model, optimizer, events


def test_checkpoint_tiers_and_pruning(tmp_path):
    saver, model, optimizer, events = _checkpointer(
        tmp_path, async_save=False, every=5, every_kind="weights", keep_temporary=2, interval_minutes=10,
        milestones={10: "25pct", 20: "pre_decay"}, full_milestones=("pre_decay", "100pct"))
    assert [saver.kind_for(s, temporary=s == 3) for s in (1, 3, 5, 10, 20)] == \
        [None, "temporary", "weights", "weights", "full"]
    assert saver.kind_for(7, final=True) == "full"
    assert not saver.temporary_due() and saver.temporary_due(time.time() + 601)
    for step in (1, 2, 3):
        saver.save(step, {"tokens": step, "data": {}}, kind="temporary")
        saver.pruner.join()
    saver.save(5, {"tokens": 5, "data": {}}, kind="weights")
    assert [p.name for p in ckpt.completed(tmp_path / ckpt.TEMPORARY)] == ["step_00000002", "step_00000003"]
    assert not list((tmp_path / ckpt.TEMPORARY).glob(".trash-*"))
    assert [p.name for p in ckpt.completed(tmp_path)] == ["step_00000005"]  # what the eval watcher sees
    assert ckpt.latest(tmp_path) == tmp_path / ckpt.TEMPORARY / "step_00000003"  # weights-only never resumes
    from torch.distributed.checkpoint import FileSystemReader

    stored = FileSystemReader(str(tmp_path / "step_00000005")).read_metadata().state_dict_metadata
    assert not any(k.startswith("optim.") for k in stored)
    assert {m.properties.dtype for k, m in stored.items() if k.startswith("model.")} == {torch.bfloat16}
    assert [(e["step"], e["kind"]) for e in events] == [(1, "temporary"), (2, "temporary"), (3, "temporary"),
                                                       (5, "weights")]
    assert all(e["stall_s"] >= 0 and e["write_s"] >= e["stall_s"] for e in events)
    # A preemption save at a step that already has a full permanent checkpoint is skipped.
    saver.save(20, {"tokens": 20, "data": {}}, kind="full")
    saver.save(20, {"tokens": 20, "data": {}}, kind="temporary", sync=True, prune=False)
    assert not (tmp_path / ckpt.TEMPORARY / "step_00000020").exists()
    assert ckpt.latest(tmp_path) == tmp_path / "step_00000020"
    assert json.loads((tmp_path / ckpt.MANIFEST).read_text())["milestones"][0]["kind"] == "full"


def test_temporary_checkpoint_resumes(tmp_path):
    saver, model, optimizer, _ = _checkpointer(tmp_path)
    saver.save(4, {"tokens": 4, "data": {"sequences": 16}}, kind="temporary")
    saver.wait()
    expected = {k: v.clone() for k, v in model.state_dict().items()}
    moment = optimizer.state[model[0].weight]["exp_avg"].clone()
    other, model2, optimizer2, _ = _checkpointer(tmp_path / "unused")
    with torch.no_grad():
        for p in model2.parameters():
            p.add_(1.0)
    loader = ckpt.Checkpointer(tmp_path, model2, optimizer2, _Mesh())
    meta = loader.load(ckpt.latest(tmp_path))
    assert meta["kind"] == "temporary" and meta["data"] == {"sequences": 16}
    for k, v in model2.state_dict().items():
        assert torch.equal(v, expected[k])
    assert torch.equal(optimizer2.state[model2[0].weight]["exp_avg"], moment)


def _job(job, t0, *, resumed, steps, reason, step_time=4.0, submit=None, restore_s=60.0, compile_s=300.0,
         stall=1.0, preempt_s=None):
    events = []
    if submit is not None:
        events.append({"event": "submit", "time": submit, "job": job})
    events += [{"event": "job_start", "time": t0, "job": job},
               {"event": "init", "time": t0 + 30, "job": job},
               {"event": "restore_done", "time": t0 + 30 + restore_s, "job": job, "step": resumed,
                "seconds": restore_s}]
    first = t0 + 30 + restore_s + compile_s + step_time
    events.append({"event": "first_step", "time": first, "job": job, "step": resumed + 1})
    end = first + (steps - 1) * step_time
    events.append({"event": "progress", "time": end, "job": job, "step": resumed + steps, "step_time": step_time})
    events.append({"event": "checkpoint", "time": end, "job": job, "step": resumed + steps, "stall_s": stall})
    if preempt_s is not None:
        events.append({"event": "preempt", "time": end, "job": job, "step": resumed + steps})
        end += preempt_s
    events.append({"event": "exit", "time": end, "job": job, "step": resumed + steps, "reason": reason})
    return events, end


def test_goodput_report():
    a, end_a = _job("1", 0.0, resumed=0, steps=1000, reason="crash", submit=-100.0)
    # Job 2 resumes from step 900: 100 steps lost.
    b, end_b = _job("2", end_a + 200, resumed=900, steps=600, reason="preempted", submit=end_a + 50, preempt_s=40)
    c, end_c = _job("3", end_b + 100, resumed=1500, steps=500, reason="done", submit=end_b + 10)
    report = rs.goodput_report(events=a + b + c)
    assert report["steps"] == [0, 2000] and report["ideal_step_s"] == 4.0
    assert [j["exit"] for j in report["jobs"]] == ["crash", "preempted", "done"]
    lost = report["lost_s"]
    assert lost["lost"] == 400.0 and lost["queue"] == 100 + 150 + 90 and lost["gap"] == 50 + 10
    assert lost["restore"] == 180 and lost["checkpoint_stall"] == 3 and lost["shutdown"] == 40
    assert lost["startup"] == 3 * (30 + 300)
    assert report["productive_s"] == 8000.0
    assert report["wall_s"] == end_c + 100
    assert report["other_s"] == -3.0  # the synthetic timeline leaves no room for the 3 x 1 s stalls
    assert report["goodput"] == pytest.approx(8000 / (end_c + 100))


# -- supervisor policy (pure Python, runs on the login node) ------------------------------------


def test_fit_micro_batch_keeps_the_global_batch():
    sv = _supervise()
    assert sv.fit_micro_batch(8_257_536, 4096, 36, 8) == (8, 7)
    assert sv.fit_micro_batch(8_257_536, 4096, 32, 8) == (7, 9)  # 8 nodes: same batch, same schedule
    assert sv.fit_micro_batch(8_388_608, 4096, 32, 8) == (8, 8)
    # Context parallelism: 4 ranks share each 256k sequence, so 64 GPUs are 16 sequence readers.
    assert sv.fit_micro_batch(12_582_912, 262_144, 64, 1, cp=4) == (1, 3)
    assert sv.fit_micro_batch(12_582_912, 262_144, 48, 1, cp=4) == (1, 4)
    assert sv.fit_micro_batch(12_582_912, 262_144, 64, 1) is None
    assert sv.fit_micro_batch(12_582_912, 262_144, 30, 1, cp=4) is None  # world not a multiple of cp
    assert sv.node_counts(12_582_912, 262_144, 4, 1, 8, 16, cp=4) == [16, 12, 8]
    assert sv.node_counts(12_582_912, 32_768, 4, 1, 8, 16) == [16, 12, 8]
    assert sv.fit_micro_batch(8_388_608, 4096, 36, 8) is None


def test_node_counts_for_the_fallback():
    sv = _supervise()
    assert sv.node_counts(8_847_360, 4096, 4, 12, 6, 9) == [9, 6]  # no 8-node fallback
    assert sv.node_counts(7_077_888, 4096, 4, 12, 6, 9) == [9, 8, 6]
    assert sv.fit_micro_batch(7_077_888, 4096, 36, 12) == (12, 4)
    assert sv.fit_micro_batch(7_077_888, 4096, 32, 12) == (9, 6)


def test_hostlist_and_node_states():
    sv = _supervise()
    assert sv.expand("worker-[8-11,13],worker-17") == ["worker-8", "worker-9", "worker-10", "worker-11",
                                                         "worker-13", "worker-17"]
    assert sv.expand("worker-[08-09]") == ["worker-08", "worker-09"]
    states = sv.parse_sinfo("worker-8 idle\nworker-9 alloc\nworker-12 drain\nworker-13 down*\nworker-14 mix-\n")
    assert sv.unusable(states) == {"worker-12", "worker-13"}
    assert sv.free(states) == {"worker-8", "worker-14"}  # mix: our CPU-only pusher shares nodes


def test_whole_cluster_node_counts():
    sv = _supervise()
    counts = sv.node_counts(7_077_888, 4096, 4, 12, 8, 18)  # 1728 sequences of 4096
    assert counts == [18, 16, 12, 9, 8]
    assert [sv.fit_micro_batch(7_077_888, 4096, 4 * n, 12) for n in counts] == \
        [(12, 2), (9, 3), (12, 3), (12, 4), (9, 6)]
    pool = sv.expand("worker-[0-17]")
    states = dict.fromkeys(pool, "idle")

    def pick(states, excluded=()):
        nodes = sv.choose_nodes(pool, states, set(excluded), 18, 8, counts=counts)
        return None if nodes is None else len(nodes)

    assert pick(states) == 18
    states["worker-3"] = "drain"  # 17 usable: 16, not --min-nodes
    assert pick(states) == 16
    assert pick(states, ["worker-0", "worker-1", "worker-2", "worker-4", "worker-5"]) == 12  # 12 usable
    assert pick(states, [f"worker-{i}" for i in range(4, 12)]) == 9  # 9 usable
    assert pick(states, [f"worker-{i}" for i in range(4, 13)]) == 8
    assert pick(states, [f"worker-{i}" for i in range(4, 14)]) is None  # 7 usable: wait
    states["worker-3"], states["worker-17"] = "idle", "alloc"  # busy elsewhere: fall back, or queue
    assert pick(states) == 16
    assert len(sv.choose_nodes(pool, states, set(), 18, 8, wait_for_busy=True, counts=counts)) == 18


def test_choose_nodes_falls_back_to_min():
    sv = _supervise()
    pool = [f"worker-{i}" for i in range(8, 18) if i != 12]  # 9 nodes
    states = dict.fromkeys(pool, "idle")
    assert sv.choose_nodes(pool, states, set(), 9, 8) == pool
    states["worker-10"] = "drain"
    assert sv.choose_nodes(pool, states, set(), 9, 8) == [n for n in pool if n != "worker-10"]
    states["worker-10"], states["worker-11"] = "idle", "alloc"  # reserved by someone else
    assert sv.choose_nodes(pool, states, set(), 9, 8, wait_for_busy=False) == [n for n in pool if n != "worker-11"]
    assert sv.choose_nodes(pool, states, set(), 9, 8, wait_for_busy=True) == pool  # queue for the full set
    assert sv.choose_nodes(pool, states, {"worker-8", "worker-9"}, 9, 8) is None  # 7 usable: wait


def _health(directory, host, *samples):
    with open(directory / f"{host}.jsonl", "a") as f:
        for t, events, *gpus in samples:
            f.write(json.dumps({"host": host, "time": t, "events": events, "gpus": gpus[0] if gpus else []}) + "\n")


REMAP = {"check": "gpu_remap", "action": "alert", "message": "worker-14: GPU2 row remapping pending/failed (reset needed)"}


def test_bad_nodes_from_health_and_logs(tmp_path):
    sv = _supervise()
    health = tmp_path / "gpu_health"
    health.mkdir()
    # worker-9: an ECC alert in an earlier job (fatal, but before this one), then a temperature alert.
    _health(health, "worker-9", (50, [{"check": "gpu_ecc", "action": "alert"}]),
            (150, [{"check": "gpu_temp", "action": "alert"}]))
    # worker-10: a new XID after the job's first step.
    _health(health, "worker-10", (110, []), (150, [{"check": "gpu_xid", "action": "alert"}]))
    warning = ("worker-8: GPU0 Warning: Detected clocks event due to power violation in GPU 0. Monitor the power "
               "conditions. This GPU can still perform workload.")  # every loaded GB300 reports this
    _health(health, "worker-8", (110, []), (150, [
        {"check": "dcgm_health", "action": "alert", "message": warning},
        {"check": "gpu_xid", "action": "alert", "message": "worker-8: GPU0 Warning: Detected XID 43 for GPU 0"},
        {"check": "gpu_xid", "action": "alert", "message": "worker-8: GPU1 Warning: GPU had a contained error."}]))
    # worker-14: GPU2 row remap pending since before launch, re-reported in every sample (I8).
    _health(health, "worker-14", (20, [REMAP]), (110, [REMAP]), (150, [REMAP]))
    assert sv.health_bad(health, start=100, first_step=120) == {"worker-10"}
    log = tmp_path / "job.out"
    log.write_text("0: step 10 loss 3.1\n2: [rank9] RuntimeError: CUDA error: uncorrectable ECC error encountered\n"
                   "1: NCCL WARN remote process exited\n")
    assert sv.log_bad(log, ["worker-8", "worker-9", "worker-10"]) == {"worker-10"}


def test_health_counts_only_new_or_fatal_events(tmp_path):
    sv = _supervise()
    health = tmp_path / "gpu_health"
    health.mkdir()
    gpus = [{"index": 2, "remapped_rows.pending": 1, "remapped_rows.failure": 0}]
    # Pre-existing remap pending, first seen in this job's first sample (a node new to the run).
    _health(health, "worker-0", (100, [REMAP], gpus), (130, [REMAP], gpus), (500, [REMAP], gpus))
    assert sv.health_bad(health, start=100) == set()  # no first step: the first sample is the baseline
    assert sv.health_bad(health, start=100, first_step=200) == set()
    # A remap that appears only after the first step is new.
    _health(health, "worker-1", (100, []), (300, [REMAP]))
    assert sv.health_bad(health, start=100, first_step=200) == {"worker-1"}
    # A failed remap is fatal even if it was there before the job.
    failed = [{"index": 2, "remapped_rows.pending": 0, "remapped_rows.failure": 1}]
    _health(health, "worker-2", (20, [REMAP], failed), (100, [REMAP], failed))
    # Uncorrected ECC (re-reported at every sidecar start) and fatal XIDs: always.
    _health(health, "worker-3", (20, [{"check": "gpu_ecc", "message": "GPU0 uncorrected ECC errors: 2"}]),
            (100, [{"check": "gpu_ecc", "message": "GPU0 uncorrected ECC errors: 2"}]))
    xid79 = {"check": "gpu_xid", "message": "worker-4: GPU1 Error: Detected XID 79 for GPU 1"}
    _health(health, "worker-4", (20, [xid79]), (100, [xid79]))
    # NVLink counters are re-reported at every sidecar start ("0 -> 5"); only a new increment counts.
    old = {"check": "nvlink", "message": "worker-5: NVLink errors GPU0/Rx Errors: 0 -> 5"}
    _health(health, "worker-5", (20, [old]), (100, [old]))
    _health(health, "worker-6", (20, [old]), (100, [old]),
            (300, [{"check": "nvlink", "message": "worker-6: NVLink errors GPU0/Rx Errors: 5 -> 9"}]))
    assert sv.health_bad(health, start=100, first_step=200) == {"worker-1", "worker-2", "worker-3", "worker-4",
                                                                  "worker-6"}
    # Fatal events from earlier jobs do not count against this one.
    assert sv.health_bad(health, start=1000) == set()
    assert sv.fatal(xid79) and not sv.fatal(REMAP, {"gpus": gpus}) and sv.fatal(REMAP, {"gpus": failed})
    assert not sv.fatal({"check": "gpu_xid", "message": "worker-8: GPU0 Warning: Detected XID 43 for GPU 0"})


def test_classify_exit(tmp_path):
    sv = _supervise()
    goodput = tmp_path / "goodput"
    goodput.mkdir()
    (goodput / "train-11.jsonl").write_text(json.dumps({"event": "exit", "reason": "preempted", "job": "11"}) + "\n")
    (goodput / "watchdog-12.jsonl").write_text(json.dumps({"event": "hang", "suspect_hosts": ["worker-9"],
                                                           "job": "12"}) + "\n")
    (goodput / "train-13.jsonl").write_text(json.dumps({"event": "exit", "reason": "health_stop", "job": "13"}) + "\n")
    assert sv.classify(tmp_path, "11") == ("preempted", set())
    assert sv.classify(tmp_path, "12") == ("hang", {"worker-9"})
    assert sv.classify(tmp_path, "13") == ("health_stop", set())
    assert sv.classify(tmp_path, "14") == ("crash", set())
    assert "health_stop" in sv.NO_RETRY and "preempted" not in sv.NO_RETRY
    (tmp_path / "DONE").write_text("{}")
    assert sv.classify(tmp_path, "14") == ("done", set())


def test_startup_prune_keeps_the_resumed_checkpoint(tmp_path):
    saver, *_ = _checkpointer(tmp_path, async_save=False, keep_temporary=2)
    for step in (815, 1464, 1503, 1718):  # save-on-exit: no pruning (I31)
        saver.save(step, {"tokens": step, "data": {}}, kind="temporary", sync=True, prune=False)
    names = lambda: [p.name for p in ckpt.completed(tmp_path / ckpt.TEMPORARY)]  # noqa: E731
    assert len(names()) == 4
    resumed = tmp_path / ckpt.TEMPORARY / "step_00000815"  # an explicit, older resume path
    saver.prune(keep=[resumed])
    saver.pruner.join()
    assert names() == ["step_00000815", "step_00001503", "step_00001718"]
    saver.prune(keep=[ckpt.latest(tmp_path)])
    saver.pruner.join()
    assert names() == ["step_00001503", "step_00001718"]
    assert not list((tmp_path / ckpt.TEMPORARY).glob(".trash-*"))


# -- supervisor against a fake Slurm -------------------------------------------------------------


class FakeSlurm:
    """squeue/scontrol/sinfo/sbatch/scancel for ``supervise.slurm``; jobs: id -> fields."""

    def __init__(self, run_dir, nodes=()):
        self.run_dir, self.calls, self.jobs, self.next_id, self.down = Path(run_dir), [], {}, 100, False
        self.states = dict.fromkeys(nodes, "idle")
        self.pusher_marker = self.run_dir / "pusher-submitted"  # touched by the fake --pusher-cmd

    def add(self, name, state="RUNNING", nodes=(), ours=True):
        self.next_id += 1
        job = str(self.next_id)
        stdout = f"{self.run_dir}/logs/{name}-{job}.out" if ours else f"/elsewhere/{name}-{job}.out"
        self.jobs[job] = {"JobName": name, "JobState": state, "NodeList": ",".join(nodes) or "(null)",
                          "StdOut": stdout, "ExitCode": "0:0"}
        return job

    def submits(self):
        return [c for c in self.calls if c[0] == "sbatch"]

    def __call__(self, command):
        self.calls.append(command)
        tool = command[0]
        if self.pusher_marker.exists():  # the pusher command ran: its job appears
            self.pusher_marker.unlink()
            self.add(f"{self.run_dir.name}-hfpush")
        if self.down and tool in ("squeue", "scontrol"):
            return 1, "", "slurm_load_jobs error: Unable to contact slurm controller"
        if tool == "squeue":
            name = command[command.index("-n") + 1]
            return 0, "".join(f"{j} {f['JobState']}\n" for j, f in self.jobs.items()
                              if f["JobName"] == name and f["JobState"] in ("PENDING", "RUNNING", "COMPLETING")), ""
        if tool == "scontrol":
            job = command[-1]
            if job not in self.jobs:
                return 1, "", "slurm_load_jobs error: Invalid job id specified"
            return 0, f"JobId={job} " + " ".join(f"{k}={v}" for k, v in self.jobs[job].items()), ""
        if tool == "sinfo":
            return 0, "".join(f"{n} {s}\n" for n, s in self.states.items()), ""
        if tool == "sbatch":
            nodes = next(c.split("=", 1)[1] for c in command if c.startswith("--nodelist=")).split(",")
            return 0, self.add(command[command.index("-J") + 1], "PENDING", nodes) + "\n", ""
        if tool == "scancel":
            if "--signal=USR1" not in command:
                self.jobs[command[-1]]["JobState"] = "CANCELLED"
            return 0, "", ""
        return 0, "", ""  # resilience.py report


def _supervisor(sv, run_dir, monkeypatch, *extra, nodes=18):
    fake = FakeSlurm(run_dir, sv.expand("worker-[0-17]"))
    monkeypatch.setattr(sv, "slurm", fake)
    monkeypatch.setattr(sv.time, "sleep", lambda s: None)
    args = sv.parse_args(["--run-dir", str(run_dir), "--name", "stage1", "--pool", "worker-[0-17]",
                          "--nodes", str(nodes), "--min-nodes", "8", "--max-micro-batch", "12",
                          "--batch-tokens", "7077888", "--poll", "0", "--retry-delay", "0", *extra,
                          "--", "examples/pretrain_hybrid.py"])
    return sv.Supervisor(args), fake


def _events(run_dir, kind=None):
    events = list(map(json.loads, (run_dir / "goodput" / "supervisor.jsonl").read_text().splitlines()))
    return [e for e in events if kind is None or e["event"] == kind]


def test_job_info_unknown_is_not_ended(tmp_path, monkeypatch):
    sv = _supervise()
    sup, fake = _supervisor(sv, tmp_path / "stage1", monkeypatch)
    job = fake.add("stage1")
    assert sv.job_info(job)["JobState"] == "RUNNING"
    assert sv.job_info("999") == {"JobState": "GONE"}  # purged after MinJobAge: ended
    fake.down = True
    assert sv.job_info(job) is None and sv.squeue_jobs("stage1") is None  # unreachable: unknown


def test_pusher_kept_alive_with_backoff(tmp_path, monkeypatch):
    sv = _supervise()
    run = tmp_path / "stage1"
    marker = run / "pusher-submitted"
    env_dump = tmp_path / "env.txt"
    monkeypatch.setenv("SLURM_JOB_ID", "4242")  # e.g. a supervisor started inside an allocation
    sup, fake = _supervisor(sv, run, monkeypatch, "--pusher-cmd",
                            f"env > {env_dump}; touch {marker}; echo Submitted batch job 7",
                            "--pusher-backoff", "60", "--pusher-max-per-hour", "3")
    pusher = sup.pusher
    assert pusher.name == "stage1-hfpush"
    pusher.tick(wanted=False, now=0)  # training not RUNNING: never ahead of its nodes
    assert not marker.exists() and not env_dump.exists()
    pusher.tick(wanted=True, now=10)
    assert "SLURM_JOB_ID" not in env_dump.read_text()  # hf_pusher.sh must submit, not run here
    assert [e["job"] for e in _events(run, "pusher_submit")] == ["7"]
    pusher.tick(wanted=True, now=20)  # its job is queued now: adopted, not resubmitted
    (job,) = [j for j, f in fake.jobs.items() if f["JobName"] == "stage1-hfpush"]
    assert len(_events(run, "pusher_submit")) == 1 and _events(run, "pusher_seen")[-1]["job"] == job
    fake.jobs[job]["JobState"] = "FAILED"  # dies after 30 s: backoff 60 s
    pusher.tick(wanted=True, now=50)
    assert len(_events(run, "pusher_submit")) == 1 and pusher.next_try == 110
    pusher.tick(wanted=True, now=110)
    assert len(_events(run, "pusher_submit")) == 2
    pusher.tick(wanted=True, now=111)
    fake.jobs[max(fake.jobs)]["JobState"] = "FAILED"
    pusher.tick(wanted=True, now=120)  # second quick death: 120 s
    assert pusher.next_try == 240
    pusher.tick(wanted=True, now=240)
    pusher.tick(wanted=True, now=241)
    fake.jobs[max(fake.jobs)]["JobState"] = "FAILED"
    pusher.tick(wanted=True, now=250)  # third quick death: backoff 240 s, to 490
    assert pusher.next_try == 490
    pusher.tick(wanted=True, now=500)  # 3 submissions within the hour: the cap
    assert len(_events(run, "pusher_submit")) == 3 and len(_events(run, "pusher_throttled")) == 1
    pusher.tick(wanted=True, now=3611)  # the first one left the window
    assert len(_events(run, "pusher_submit")) == 4
    pusher.tick(wanted=True, now=3612)
    pusher.tick(wanted=True, now=3612 + sv.PUSHER_HEALTHY_S)  # alive long enough: backoff reset
    assert pusher.failures == 0
    # A failed squeue never submits blind (hf_pusher.sh's own duplicate check would be skipped too).
    fake.jobs[max(fake.jobs)]["JobState"] = "FAILED"
    fake.down = True
    pusher.tick(wanted=True, now=20_000)
    assert len(_events(run, "pusher_submit")) == 4


def test_pusher_hourly_cap_and_submit_timeout(tmp_path, monkeypatch):
    sv = _supervise()
    run = tmp_path / "stage1"
    sup, fake = _supervisor(sv, run, monkeypatch, "--pusher-cmd", "exit 1", "--pusher-backoff", "1",
                            "--pusher-max-per-hour", "2")
    for now in (0, 100, 200, 300):
        sup.pusher.tick(wanted=True, now=now)
    assert len(_events(run, "pusher_submit_failed")) == 2 and len(_events(run, "pusher_throttled")) == 1
    sup.pusher.tick(wanted=True, now=3700)  # the hour has passed
    assert len(_events(run, "pusher_submit_failed")) == 3
    # A command that does not return runs the pusher itself (on the login pod): killed.
    monkeypatch.setattr(sv, "PUSHER_SUBMIT_TIMEOUT", 0.5)
    sup2, _ = _supervisor(sv, tmp_path / "other", monkeypatch, "--pusher-cmd", "sleep 30")
    start = time.time()
    sup2.pusher.tick(wanted=True, now=0)
    assert time.time() - start < 10
    assert "did not return" in _events(tmp_path / "other", "pusher_submit_failed")[0]["why"]


def test_one_supervisor_per_run_dir(tmp_path, monkeypatch):
    sv = _supervise()
    run = tmp_path / "stage1"
    first, _ = _supervisor(sv, run, monkeypatch)
    second, _ = _supervisor(sv, run, monkeypatch)
    first.lock()
    assert (run / "supervise.pid").read_text().strip() == str(os.getpid())
    with pytest.raises(SystemExit, match="another supervisor"):
        second.lock()  # flock held (I4)
    first.unlock()
    second.lock()
    second.unlock()
    # Lock content left by a supervisor on another login pod that beat recently: refuse.
    (run / "supervise.lock").write_text(json.dumps({"host": "login-1", "pid": 12345}))
    with pytest.raises(SystemExit, match="login-1"):
        second.lock()
    os.utime(run / "supervise.lock", (time.time() - 3600,) * 2)  # stale: take over
    second.lock()
    second.unlock()


def test_restart_adopts_training_and_pusher(tmp_path, monkeypatch):
    sv = _supervise()
    run = tmp_path / "stage1"
    sup, fake = _supervisor(sv, run, monkeypatch, "--pusher-cmd", f"touch {run}/pusher-submitted")
    nodes = sv.expand("worker-[0-17]")
    job = fake.add("stage1", nodes=nodes)
    pusher = fake.add("stage1-hfpush")
    fake.add("stage1", ours=False)  # another run's job with the same name: never adopted
    (run / "supervisor_job.json").write_text(json.dumps({"job": job, "nodes": nodes}))
    assert sup.adopt() == (job, nodes)
    sup.pusher.tick(wanted=True)
    assert sup.pusher.job == pusher and not fake.submits() and not (run / "pusher-submitted").exists()
    # State file lost or overwritten (I4): adopt the live job writing into this run's logs.
    (run / "supervisor_job.json").write_text(json.dumps({"job": "1", "nodes": []}))
    assert sup.adopt() == (job, nodes)
    # Slurm unreachable at startup: wait, never submit.
    fake.down, naps = True, []

    def nap(seconds):
        naps.append(seconds)
        fake.down = len(naps) < 3

    monkeypatch.setattr(sup, "nap", nap)
    assert sup.adopt() == (job, nodes) and len(naps) == 3 and not fake.submits()


def test_upsize_back_to_the_full_cluster(tmp_path, monkeypatch):
    sv = _supervise()
    sup, fake = _supervisor(sv, tmp_path / "stage1", monkeypatch)
    pool = sv.expand("worker-[0-17]")
    running = pool[:12]
    for n in running:
        fake.states[n] = "alloc"
    for n in pool[12:]:
        fake.states[n] = "down*"
    assert sup.upsize_target(running) is None
    for n in pool[12:16]:
        fake.states[n] = "idle"
    assert sup.upsize_target(running) == 16
    for n in pool[16:]:
        fake.states[n] = "mix"  # the pusher shares a node: still free for training
    assert sup.upsize_target(running) == 18
    assert sup.upsize_target(pool[:16]) == 18
    sup.excluded = {"worker-17"}
    assert sup.upsize_target(pool[:16]) is None  # 17 is not a valid count


def test_supervisor_loop_end_to_end(tmp_path, monkeypatch):
    """Submit on 16 of 18 nodes, pusher only once training runs, crash -> exclusion -> relaunch,
    DONE -> keep the pusher until IDLE."""
    sv = _supervise()
    run = tmp_path / "stage1"
    sup, fake = _supervisor(sv, run, monkeypatch, "--pusher-cmd", f"touch {run}/pusher-submitted",
                            "--pusher-yield-after", "0")
    fake.states["worker-5"] = "drain"
    script = iter(["PENDING", "RUNNING", "RUNNING", "FAILED",  # job 1: GPU fault on worker-7
                   "RUNNING", "RUNNING", "COMPLETED"])          # job 2: finishes the run
    seen = []

    def step(command):
        out = fake(command)
        if command[0] == "scontrol":
            job = max(j for j, f in fake.jobs.items() if f["JobName"] == "stage1")
            state = next(script)
            seen.append((job, state))
            fake.jobs[job]["JobState"] = state
            if state == "FAILED":
                (run / "goodput" / f"batch-{job}.jsonl").write_text(
                    json.dumps({"event": "job_start", "time": time.time() - 100}) + "\n")
                (run / "logs" / f"stage1-{job}.out").write_text("6: RuntimeError: CUDA error: uncorrectable ECC error\n")  # task 6: worker-7
            if state == "COMPLETED":
                (run / "DONE").write_text("{}")
                (run / "hf_push").mkdir(exist_ok=True)
            out = fake(command)
        return out

    monkeypatch.setattr(sv, "slurm", step)
    pushes = []

    def nap(seconds):
        pushers = [j for j, f in fake.jobs.items() if f["JobName"] == "stage1-hfpush" and f["JobState"] == "RUNNING"]
        pushes.append(len(pushers))
        if len(pushes) == 2:
            time.sleep(0.01)
            (run / "hf_push" / "IDLE").write_text("{}")  # the pusher's done-signal

    monkeypatch.setattr(sup, "nap", nap)
    assert sup.loop() == 0
    first, second = fake.submits()
    assert len(next(c for c in first if c.startswith("--nodelist=")).split(",")) == 16  # 17 usable
    assert "batch.micro_batch=9" in first
    assert "worker-7" in json.loads((run / "excluded.json").read_text())
    assert "worker-7" not in next(c for c in second if c.startswith("--nodelist="))
    kinds = [e["event"] for e in _events(run)]
    # The pusher waited for the RUNNING state, then stayed up (no resubmit) through the relaunch.
    assert kinds.index("pusher_submit") > kinds.index("submit")
    assert kinds.count("pusher_submit") == 1 and "pusher_idle" in kinds
    assert "pusher_cancel" not in kinds  # it was not running while training pended
