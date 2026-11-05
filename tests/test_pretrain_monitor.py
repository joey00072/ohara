import json
import math
import os
import random

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from ohara.models.hybrid import Config, HybridCED
from ohara.pretrain.monitor import (
    Action,
    HealthChecker,
    HealthConfig,
    Monitor,
    MonitorConfig,
    Probe,
    SpikeDetector,
    StragglerDetector,
    UpdateTracker,
    gpu_events,
    grad_norms,
    moe_load_stats,
    parse_dcgm_health,
    parse_gpu_csv,
    parse_nvlink_errors,
    read_gpu_health,
    reduce_metrics,
    to_floats,
)


def tiny():
    return Config(vocab_size=300, hidden_size=64, layout="SSSFGPPP", encoder_layers=4, num_heads=2,
                  head_dim=32, window=8, topk=6, ngram_dim=64, ngram_vocab=101, num_experts=8, top_k=2,
                  expert_dim=32, backend="torch", selection_chunk=16, residual="mhc_identity",
                  quantile_balancing=True, mtp_steps=0)


def noisy(n, mean=3.0, scale=0.01, seed=0):
    rng = random.Random(seed)
    return [mean + rng.gauss(0, scale) for _ in range(n)]


def test_spike_detector_flags_outliers_and_keeps_them_out_of_the_baseline():
    detector = SpikeDetector(window=100, threshold=6.0, warmup=20)
    assert all(detector.update(v) is None for v in noisy(19))
    assert not any(detector.is_spike(detector.update(v)) for v in noisy(80, seed=1))
    z = detector.update(3.5)
    assert detector.is_spike(z) and z > 20
    assert 3.5 not in detector.values
    assert not detector.is_spike(detector.update(3.005))


def test_nan_guard_skips_then_rolls_back_then_stops():
    checker = HealthChecker(HealthConfig(max_nonfinite=2, max_rollbacks=1, rollback_window=100))
    seen = []
    checker.on(Action.ROLLBACK, seen.append)
    actions = lambda step, loss: {e.action for e in checker.check(step, {"loss": loss, "grad_norm": 1.0})}
    assert actions(1, float("nan")) == {Action.SKIP_STEP, Action.ALERT}
    assert checker.check(2, {"moe_max_load": 1.0}) == []  # Metrics-only call: the streak survives.
    assert actions(2, float("inf")) == {Action.SKIP_STEP, Action.ALERT}
    assert Action.ROLLBACK in actions(3, float("nan")) and len(seen) == 1
    assert actions(4, 2.0) == set()  # A finite step resets the counter.
    for step in (5, 6):
        actions(step, float("nan"))
    assert Action.STOP in actions(7, float("nan"))
    assert checker.check(8, {"loss": 2.0, "grad_norm": float("nan")})[0].action == Action.SKIP_STEP


def test_loss_spikes_alert_then_roll_back_after_patience():
    checker = HealthChecker(HealthConfig(warmup=20, loss_spike_patience=3, alert_every=1))
    for step, value in enumerate(noisy(50)):
        assert checker.check(step, {"loss": value, "grad_norm": 0.3}) == []
    events = [checker.check(50 + i, {"loss": 4.0, "grad_norm": 0.3}) for i in range(3)]
    assert [e.action for e in events[0]] == [Action.ALERT] and events[0][0].check == "loss_spike"
    assert Action.ROLLBACK in {e.action for e in events[2]}


def test_grad_spike_and_moe_alerts_are_rate_limited():
    checker = HealthChecker(HealthConfig(warmup=20, alert_every=100))
    for step, value in enumerate(noisy(40, mean=0.3, scale=0.02)):
        checker.check(step, {"grad_norm": value})
    events = checker.check(40, {"grad_norm": 30.0, "moe_dead/L3": 2.0, "moe_max_load/L1": 12.0,
                                "router_entropy/L2": 0.05})
    assert {e.check for e in events} == {"grad_spike", "moe_dead/L3", "moe_max_load/L1", "router_entropy/L2"}
    assert all(e.action == Action.ALERT for e in events)
    assert checker.check(41, {"moe_dead/L3": 2.0}) == []
    assert len(checker.check(141, {"moe_dead/L3": 2.0})) == 1


def test_metric_flattening_and_single_process_reduction():
    metrics = {"loss": torch.tensor(2.5), "perf": {"mfu": 0.3, "step_s": torch.tensor([1.0, 3.0])}, "skip": "x"}
    assert to_floats(metrics) == {"loss": 2.5, "perf/mfu": 0.3, "perf/step_s": 2.0}
    assert reduce_metrics(metrics) == to_floats(metrics)


def _reduce_worker(rank, world, port, queue):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        out = reduce_metrics({"loss": float(rank + 1), "grad_norm/dense": torch.tensor(float(rank))},
                             maxima=("grad_norm",))
        queue.put((rank, out))
    finally:
        dist.destroy_process_group()


def test_reduce_metrics_averages_and_takes_maxima_across_ranks():
    context = mp.get_context("spawn")
    queue = context.Queue()
    port = 29500 + random.Random().randint(0, 2000)
    processes = [context.Process(target=_reduce_worker, args=(r, 2, port, queue)) for r in range(2)]
    for p in processes:
        p.start()
    results = dict(queue.get(timeout=120) for _ in processes)
    for p in processes:
        p.join(30)
    assert results[0] == results[1] == {"loss": 1.5, "grad_norm/dense": 1.0}


def test_straggler_needs_patience():
    detector = StragglerDetector(threshold=1.2, patience=2)
    assert detector.update([1.0, 1.0, 1.5, 1.0])[0] == []
    stragglers, metrics = detector.update([1.0, 1.0, 1.6, 1.0])
    assert stragglers == [2] and metrics["time/slowest_rank"] == 2 and metrics["time/step_max_s"] == 1.6
    assert detector.update([1.0, 1.0, 1.0, 1.0])[0] == []
    pair = StragglerDetector(threshold=1.2, patience=1)
    assert pair.update([0.05, 0.15])[0] == [1]  # Two ranks: the slow one is still found.


def test_grad_norms_update_ratios_and_moe_load():
    torch.manual_seed(0)
    model = HybridCED(tiny()).train()
    tokens = torch.randint(0, 300, (2, 32))
    model(tokens, tokens.roll(-1, 1)).loss.backward()
    roles = model.optimizer_roles()
    groups = {"matrix": roles["matrix"], "experts": roles["stacked_matrix"]}
    norms = to_floats(grad_norms(groups))
    expected = torch.cat([p.grad.flatten() for p in roles["matrix"]]).norm().item()
    assert norms["grad_norm/matrix"] == pytest.approx(expected, rel=1e-5)
    tracker = UpdateTracker(groups, sample=4)
    tracker.before()
    with torch.no_grad():
        for p in tracker.groups["matrix"]:
            p.mul_(1.1)
    ratios = to_floats(tracker.after())
    assert ratios["update_ratio/matrix"] == pytest.approx(0.1, rel=1e-4)
    assert ratios["update_ratio/experts"] == 0.0
    load = to_floats(moe_load_stats(model))
    assert load["moe_max_load/L0"] >= 1.0 and "moe_dead/L7" in load
    assert to_floats(moe_load_stats(model))["moe_dead"] == 0  # Reset, no tokens since: nothing is dead.


def test_probe_collects_per_layer_stats_without_side_effects():
    torch.manual_seed(0)
    model = HybridCED(tiny()).train()
    samples = [b.shape for n, b in model.named_buffers() if n.endswith("qb_samples")]
    stats = to_floats(Probe(model).run(torch.randint(0, 300, (1, 24))))
    assert model.training and [b.shape for n, b in model.named_buffers() if n.endswith("qb_samples")] == samples
    for i in range(8):
        assert f"attn_max_logit/L{i}" in stats and 0 < stats[f"router_entropy/L{i}"] <= 1
        assert f"mixer_gate_mean/L{i}" in stats
    assert stats["attn_max_logit"] == max(stats[f"attn_max_logit/L{i}"] for i in range(8))
    assert "read" not in vars(model.layers[0].attention_mixer)


GB300_ROW = ("0, GPU-b586e15e, 32, 177.06, 1400.00, 120, 2070, 0, 3, 284208, 0, 0, No, No, "
             "0x0000000000000001")


def test_gpu_parsing_and_events():
    [gpu] = parse_gpu_csv(GB300_ROW)
    assert gpu["temperature.gpu"] == 32 and gpu["remapped_rows.pending"] == 0
    assert gpu["clocks_event_reasons.active"] == 1 and gpu["uuid"] == "GPU-b586e15e"
    base = {"host": "worker-16", "time": 1, "gpus": [gpu], "nvlink_errors": {"GPU0/Rx Errors": 0},
            "dcgm_incidents": ["GPU1 Warning: Detected XID 43"]}
    assert [e.check for e in gpu_events(base)] == ["gpu_xid"]
    assert gpu_events(base, previous=base) == []  # Persisting incidents are reported once.
    hot = dict(gpu, **{"temperature.gpu": 95.0, "clocks_event_reasons.active": 0x48,
                       "ecc.errors.uncorrected.volatile.total": 2.0})
    bad = dict(base, gpus=[hot], nvlink_errors={"GPU0/Rx Errors": 3})
    checks = {e.check for e in gpu_events(bad, previous=base)}
    assert checks == {"gpu_temp", "gpu_throttle", "gpu_ecc", "nvlink"}


def test_nvlink_and_dcgm_parsers():
    text = ("GPU 0: NVIDIA GB300 (UUID: x)\n\t Link 0: Rx Errors: 2\n\t Link 0: Effective BER: 15e-255\n"
            "\t Link 1: Rx Errors: 1\n\t Link 1: FEC Errors - 0: 1234\nGPU 1: NVIDIA GB300 (UUID: y)\n"
            "\t Link 0: Link recovery failed events: 4\n")
    assert parse_nvlink_errors(text) == {"GPU0/Rx Errors": 3, "GPU1/Link recovery failed events": 4}
    report = {"body": {"GPU": {"children": {"1": {"children": {"Errors": {"children": {"Memory system": {
        "overflow": ["Detected XID 43 for GPU 1", "(XID 43: Reset Channel Verif Error)"], "value": "Warning"}}}}}}}}}
    preamble = "WARNING: CUDA_VISIBLE_DEVICES is set\n"
    assert parse_dcgm_health(preamble + json.dumps(report)) == [
        "GPU1 Warning: Detected XID 43 for GPU 1 (XID 43: Reset Channel Verif Error)"]
    assert parse_dcgm_health("dcgmi: not running") == []


def test_read_gpu_health_reports_stale_nodes(tmp_path):
    [gpu] = parse_gpu_csv(GB300_ROW)
    event = {"action": "alert", "check": "gpu_xid", "message": "worker-12: XID 79", "step": 5, "value": None}
    (tmp_path / "worker-12.jsonl").write_text(json.dumps({"host": "worker-12", "time": 0, "gpus": [gpu],
                                                         "events": [event]}) + "\n")
    (tmp_path / "worker-13.jsonl").write_text(json.dumps({"host": "worker-13", "time": 990, "gpus": [gpu]}) + "\n")
    metrics, events = read_gpu_health(tmp_path, now=1000)
    assert metrics["gpu/worker-13/heartbeat_age_s"] == 10 and metrics["gpu/worker-13/temperature_max"] == 32
    assert {(e.check, e.message.split(":")[0]) for e in events} == {("heartbeat", "worker-12"), ("gpu_xid", "worker-12")}


def test_monitor_writes_jsonl_and_events_without_wandb(tmp_path):
    monitor = Monitor(MonitorConfig(mode="disabled", dir=str(tmp_path)))
    flat = monitor.log_step(3, {"loss": torch.tensor(2.0), "perf": {"mfu": 0.25}})
    assert flat == {"loss": 2.0, "perf/mfu": 0.25}
    checker = HealthChecker()
    checker.on(Action.ALERT, monitor.alert)
    checker.check(4, {"loss": math.nan})
    monitor.finish()
    record = json.loads((tmp_path / "metrics.jsonl").read_text())
    assert record["step"] == 3 and record["perf/mfu"] == 0.25
    assert json.loads((tmp_path / "events.jsonl").read_text())["check"] == "nonfinite"
    assert Monitor(MonitorConfig(mode="disabled", rank=1, dir=str(tmp_path / "r1"))).log_step(1, {"a": 1.0}) == {"a": 1.0}
    assert not (tmp_path / "r1").exists()


def test_gpu_health_reader_keeps_events_between_reads(tmp_path):
    from ohara.pretrain.monitor import GpuHealthReader

    def line(t, events=()):
        alerts = [{"action": "alert", "check": "nvlink", "message": m, "step": t, "value": None} for m in events]
        return json.dumps({"host": "w16", "time": t, "gpus": [], "events": alerts}) + "\n"

    path = tmp_path / "w16.jsonl"
    path.write_text(line(1, ["a"]) + line(2, ["b"]))
    reader = GpuHealthReader(tmp_path)
    assert [e.message for e in reader.read(now=3)[1]] == ["a", "b"]
    with open(path, "a") as f:
        f.write(line(4, ["c"]) + line(5) + '{"host": "w16", "ti')  # Last line still being written.
    metrics, events = reader.read(now=6)
    assert [e.message for e in events] == ["c"] and metrics["gpu/w16/heartbeat_age_s"] == 1
    assert reader.read(now=500)[1][0].check == "heartbeat"
