import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load():
    path = ROOT / "scripts" / "opd" / "eval" / "watch.py"
    spec = importlib.util.spec_from_file_location("opd_eval_watch", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


watch = _load()


def _ckpt(root, step, kind):
    path = root / f"step_{step:08d}"
    path.mkdir(parents=True)
    (path / "trainer.json").write_text(json.dumps({"step": step, "kind": kind}))
    return path


def test_weights_checkpoints_only_complete_weights(tmp_path):
    for step in (20, 40, 60):
        _ckpt(tmp_path, step, "weights")
    _ckpt(tmp_path, 80, "full")
    (tmp_path / "step_00000100").mkdir()  # in progress: no trainer.json
    (tmp_path / "temporary").mkdir()
    _ckpt(tmp_path / "temporary", 70, "temporary")
    (tmp_path / "config.json").write_text("{}")
    assert [s for s, _ in watch.weights_checkpoints(tmp_path)] == [20, 40, 60]


def test_pick_target_newest_and_skips_older():
    ckpts = [(s, Path(f"step_{s}")) for s in (20, 40, 60, 80)]
    (step, _), skip = watch.pick_target(ckpts, {20})
    assert step == 80 and skip == [40, 60]
    assert watch.pick_target(ckpts, {20, 40, 60, 80}) == (None, [])


def test_prune_keeps_newest_three_and_unfinished():
    ckpts = [(s, Path(f"step_{s}")) for s in (20, 40, 60, 80, 100)]
    # 40 not evaluated yet: kept; 60/80/100 newest: kept.
    assert watch.prune_candidates(ckpts, {20, 60, 80, 100}, keep=3) == [Path("step_20")]
    assert watch.prune_candidates(ckpts, {20, 40, 60, 80, 100}, keep=3) == [Path("step_20"), Path("step_40")]
    assert watch.prune_candidates(ckpts[:3], {20, 40, 60}, keep=3) == []


def test_stats_row_and_table():
    recs = [{"reasoning_tokens": n, "completion_tokens": n + 10, "finish_reason": "length" if n == 300 else "stop"}
            for n in (100, 200, 300)]
    result = {"metrics": {"acc": 0.5, "note": "x"}, "headline": "acc", "wall_seconds": 60}
    stats = watch.task_stats(result, recs)
    assert stats["score"] == 0.5 and stats["think_tokens_p50"] == 200 and abs(stats["truncated_frac"] - 1 / 3) < 1e-9
    summary = {"step": 20, "tasks": dict.fromkeys(watch.TASKS, stats), "wall_s": 600}
    row = watch.wandb_row(20, summary)
    assert row["train_step"] == 20 and row["eval/gsm8k/acc"] == 0.5 and row["eval/gsm8k/think_tokens_mean"] == 200
    assert row["eval/mean_score"] == 0.5
    table = watch.table_markdown({0: summary, 20: summary}, "/run")
    assert "| 20 | 50.0 |" in table and "200 / 200 / 280 (33.3%)" in table


def _hf(root, name, *, marker=True, shards=True):
    path = root / name
    path.mkdir()
    (path / "config.json").write_text('{"model_type":"ohara_hybrid"}')
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": "model-00001.safetensors"}}))
    if shards:
        (path / "model-00001.safetensors").write_bytes(b"0123456789abcdef")
    if marker:
        (path / ".complete").touch()
    return path


def test_hf_discovery_requires_all_shards_and_configurable_marker(tmp_path):
    good = _hf(tmp_path, "step_00000020")
    _hf(tmp_path, "step_00000040", marker=False)
    _hf(tmp_path, "step_00000060", shards=False)
    _ckpt(tmp_path, 80, "full")
    _hf(tmp_path, "step_00000100.tmp")
    assert watch.hf_checkpoints(tmp_path, complete_marker=".complete") == [(20, good)]


def test_interval_evaluates_each_twentieth_step_in_order():
    ckpts = [(step, Path(str(step))) for step in (1, 20, 21, 40, 60)]
    assert watch.select_interval(ckpts, {20}) == ((40, Path("40")), [])
    assert watch.select_interval(ckpts, {20}, newest=True) == ((60, Path("60")), [40])


def test_prune_hf_keeps_failed_skipped_and_newest_three(tmp_path):
    from types import SimpleNamespace

    for step in (20, 40, 60, 80, 100, 120):
        _hf(tmp_path, f"step_{step:08d}")
    state = watch.State(tmp_path / "run")
    state.data["skipped"] = [40]
    state.data["failed"] = [60]
    summary = state.dir / "step_00000020"
    summary.mkdir()
    (summary / "summary.json").write_text('{"step":20}')
    args = SimpleNamespace(checkpoint_format="hf", ckpt_dir=str(tmp_path), checkpoint_glob="step_*",
                           step_pattern=r"^step_(\d+)$", complete_marker=".complete", keep=3)
    watch.prune(args, state)
    assert not (tmp_path / "step_00000020").exists()
    assert all((tmp_path / f"step_{step:08d}").exists() for step in (40, 60, 80, 100, 120))
    assert "deleted" in (state.dir / "prune.log").read_text()


def test_primerl_discovery_uses_final_dcp_metadata(tmp_path):
    good = tmp_path / "step_20" / "trainer"
    good.mkdir(parents=True)
    (good / ".metadata").touch()
    (tmp_path / "step_40" / "trainer").mkdir(parents=True)
    assert watch.primerl_checkpoints(tmp_path) == [(20, good.parent)]


def test_primerl_model_export_reads_global_model_only_and_preserves_outer_head(tmp_path):
    import torch
    import torch.distributed.checkpoint as dcp

    embedding = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    head = torch.ones(2, 3)
    dcp.save({"app": {"model": {"model.embedding.weight": embedding, "lm_head.weight": head},
                       "optimizers": {"unrelated_momentum": torch.ones(100)}}}, checkpoint_id=str(tmp_path))
    state = watch.primerl_model_state(tmp_path)
    assert set(state) == {"embedding.weight", "lm_head.weight"}
    assert torch.equal(state["embedding.weight"], embedding)
    assert torch.equal(state["lm_head.weight"], head)


def test_primerl_prunes_only_evaluated_old_steps_and_keeps_three_resume_points(tmp_path):
    from types import SimpleNamespace

    for step in (20, 40, 60, 80, 100):
        trainer = tmp_path / f"step_{step}" / "trainer"
        trainer.mkdir(parents=True)
        (trainer / ".metadata").touch()
    state = watch.State(tmp_path / "run")
    summary = state.dir / "step_00000020"
    summary.mkdir()
    (summary / "summary.json").write_text('{"step":20}')
    args = SimpleNamespace(checkpoint_format="primerl", ckpt_dir=str(tmp_path), checkpoint_glob="step_*",
                           step_pattern=r"^step_(\d+)$", keep=3)
    watch.prune(args, state)
    assert not (tmp_path / "step_20").exists()
    assert all((tmp_path / f"step_{step}").exists() for step in (40, 60, 80, 100))


def test_primerl_native_checkpoint_to_hf_roundtrip(tmp_path):
    from dataclasses import asdict

    import torch
    import torch.distributed.checkpoint as dcp
    from safetensors.torch import load_file

    from ohara.models.hybrid import Config, HybridCED

    cfg = Config(vocab_size=300, hidden_size=64, layout="SSSFGPPP", encoder_layers=4,
                 num_heads=2, head_dim=32, window=8, topk=6, ngram_dim=64, ngram_vocab=101,
                 num_experts=8, top_k=2, expert_dim=32, backend="torch", selection_chunk=16,
                 residual="mhc_identity", quantile_balancing=True, ngram_layers=(2, 6), mtp_steps=0)
    model = HybridCED(cfg)
    state = model.state_dict()
    prime = {(key if key == "lm_head.weight" else "model." + key): value for key, value in state.items()}
    checkpoint = tmp_path / "step_20"
    dcp.save({"app": {"model": prime, "optimizers": {"unused": torch.ones(32)}}},
             checkpoint_id=str(checkpoint / "trainer"))
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    (baseline / "config.json").write_text(json.dumps(asdict(cfg)))
    output = tmp_path / "hf"
    watch.cmd_export(["--ckpt", str(checkpoint), "--checkpoint-format", "primerl", "--out", str(output),
                      "--tokenizer-from", str(baseline)])
    restored = {}
    for shard in output.glob("*.safetensors"):
        restored.update(load_file(str(shard)))
    assert torch.equal(restored["embedding.weight"], state["embedding.weight"].to(torch.bfloat16))
    assert torch.equal(restored["lm_head.weight"], state["lm_head.weight"].to(torch.bfloat16))
    assert all(value.dtype == torch.float32 for key, value in restored.items() if key.endswith("router_bias"))
    assert not any("optimizer" in key or key.startswith("model.") for key in restored)


def test_atomic_temporary_exports_ignored_even_with_permissive_step_pattern(tmp_path):
    good = _hf(tmp_path, "step_30")
    _hf(tmp_path, "step_60.tmp")
    trainer = tmp_path / "step_90.tmp" / "trainer"
    trainer.mkdir(parents=True)
    (trainer / ".metadata").write_bytes(b"complete trainer; unpublished step")
    assert watch.hf_checkpoints(tmp_path, step_pattern=r"step_(\d+).*", complete_marker=".complete") == [(30, good)]
    assert watch.primerl_checkpoints(tmp_path, step_pattern=r"step_(\d+).*") == []


def _suite_args(tmp_path, **overrides):
    from types import SimpleNamespace

    values = dict(tasks=list(watch.TASKS), baseline=str(tmp_path / "sft2"), cache=str(tmp_path / "cache"),
                  limit=None, seed=0, gpus=3, seqs=256, max_len=40960, presence_penalty=1.0,
                  pin_tag="1108e", venv_tag="1108a", every=10, trim_tasks=[], full_every=30,
                  max_new_tokens=None, aime_samples=8, gpqa_repeats=2)
    return SimpleNamespace(**(values | overrides))


def test_stderr_binomial_and_combined_delta_sigma():
    import math

    import pytest

    result = {"headline": "acc", "metrics": {"acc": 0.75}, "n_items": 100}
    current = watch.task_stats(result, [{"correct": i < 75, "id": str(i)} for i in range(100)])
    assert current["stderr"] == pytest.approx(math.sqrt(0.75 * 0.25 / 100))
    assert current["n_items"] == 100 and current["stderr_method"] == "binomial"
    baseline = {"score": 0.5, "stderr": 0.05}
    expected = 0.25 / math.sqrt(0.75 * 0.25 / 100 + 0.05 ** 2)
    assert watch.delta_sigma(current, baseline) == pytest.approx(expected)
    assert watch.delta_sigma(baseline, current) == pytest.approx(-expected)
    assert watch.delta_sigma(current, {"score": 0.5}) is None
    assert watch.delta_sigma({"score": 1, "stderr": 0}, {"score": 0, "stderr": 0}) is None


def test_avg_at_k_stderr_clusters_repeats_by_item():
    import math

    import pytest

    # Means [0, .5, 1]: sample variance .25, SEM sqrt(.25/3).
    recs = [{"id": item, "sample": sample, "correct": sample < hits}
            for item, hits in enumerate((0, 4, 8)) for sample in range(8)]
    result = {"headline": "avg@8", "metrics": {"avg@8": 0.5}, "n_items": 3, "config": {"samples": 8}}
    stats = watch.task_stats(result, recs)
    assert stats["stderr"] == pytest.approx(math.sqrt(0.25 / 3))
    assert stats["n_items"] == 3 and stats["n"] == 24
    assert stats["stderr_method"] == "item_mean"
    # GPQA reports acc over two draws; it must use the same clustered estimator.
    result.update(headline="acc", metrics={"acc": 0.5}, config={"samples": 2})
    recs = [{"id": item, "sample": sample, "correct": sample < hits}
            for item, hits in enumerate((0, 1, 2)) for sample in range(2)]
    assert watch.task_stats(result, recs)["stderr"] == pytest.approx(stats["stderr"])
    assert watch.task_stats(result | {"n_items": 1}, recs[:2])["stderr"] is None


def test_suite_hash_canonical_and_sensitive_to_effective_settings(tmp_path):
    import copy

    args = _suite_args(tmp_path)
    config = watch.suite_config(args)
    assert watch.suite_hash(config) == watch.suite_hash(dict(reversed(list(config.items()))))
    assert config["tasks"]["aime25"]["variant"]["samples"] == 8
    assert config["tasks"]["gpqa"]["variant"]["samples"] == 2
    for name, policy in config["tasks"].items():
        assert policy["variant"]["max_new_tokens"] == (8192 if name in {"ifeval", "bfcl"} else 16384)
        assert policy["variant"]["reasoning"] == "medium"
        assert policy["variant"]["temperature"] == 0.6
        assert policy["variant"]["top_p"] == 0.95
    assert config["tasks"]["humaneval"]["item_count"] is None  # all 164, no debug limit
    for task, field, value in (("aime25", "samples", 4), ("gpqa", "samples", 1),
                               ("gpqa", "max_new_tokens", 8192), ("mmlu_pro_chat", "max_new_tokens", 8192)):
        changed = copy.deepcopy(config)
        changed["tasks"][task]["variant"][field] = value
        assert watch.suite_hash(changed) != watch.suite_hash(config)
    for option, value in (("seed", 42), ("limit", 10), ("pin_tag", "1108d"),
                          ("max_new_tokens", 512), ("aime_samples", 4), ("gpqa_repeats", 1),
                          ("trim_tasks", watch.TRIM_TASKS)):
        assert watch.suite_hash(watch.suite_config(_suite_args(tmp_path, **{option: value}))) != watch.suite_hash(config)


def test_state_isolates_baseline_tasks_failures_skips_and_logging_by_hash(tmp_path):
    old = watch.State(tmp_path)
    old.data.update(logged=[0, 70], skipped=[80], failed=[90])
    old.save()
    for step in (0, 70):
        path = old.dir / f"step_{step:08d}"
        path.mkdir()
        (path / "summary.json").write_text(json.dumps({"step": step, "tasks": {}, "engine": "ohara.serve"}))
    config = watch.suite_config(_suite_args(tmp_path))
    current = watch.State(tmp_path, config)
    assert current.finished() == set()
    assert current.data == {"skipped": [], "logged": [], "failed": []}
    assert {s["step"] for s in current.legacy()} == {0, 70}
    baseline = current.dir / "step_00000000"
    baseline.mkdir()
    (baseline / "summary.json").write_text(json.dumps({"step": 0, "suite_hash": current.hash,
                                                     "tasks": dict.fromkeys(watch.TASKS, {})}))
    assert watch.State(tmp_path, config).evaluated() == {0}
    changed = watch.State(tmp_path, config | {"limit": 1})
    assert changed.evaluated() == set()
    assert len(changed.legacy()) == 3
    table = watch.table_markdown({}, tmp_path, current.legacy(), config)
    assert "legacy `unversioned`" in table and "excluded from comparisons" in table
    assert "Standard error" in table and "Δ vs step 0" in table
    # Old summary files were never rewritten.
    assert json.loads((old.dir / "step_00000000/summary.json").read_text())["engine"] == "ohara.serve"


def test_trim_cadence_and_retained_backfill(tmp_path):
    args = _suite_args(tmp_path, trim_tasks=watch.TRIM_TASKS)
    assert watch.round_tasks(args, 0) == watch.TASKS
    assert watch.round_tasks(args, 90) == watch.TASKS
    assert watch.round_tasks(args, 100) == watch.TRIM_TASKS
    assert watch.round_tasks(args, 70, full_steps=[70, 80]) == watch.TASKS
    assert watch.round_tasks(_suite_args(tmp_path), 100) == watch.TASKS
    config = watch.suite_config(args)
    state = watch.State(tmp_path, config)
    output = state.dir / "step_00000100"
    output.mkdir()
    (output / "summary.json").write_text(json.dumps({"step": 100, "suite_hash": state.hash,
                                                   "tasks": dict.fromkeys(watch.TRIM_TASKS, {})}))
    assert state.evaluated() == {100}
    state.data.update(logged=[100], failed=[110], skipped=[120])
    state.require_full([100, 110, 120])
    assert state.data["logged"] == state.data["failed"] == state.data["skipped"] == []
    assert watch.State(tmp_path, config).evaluated() == set()  # full backfill cannot reuse a trimmed summary


def test_evaluate_baseline_and_checkpoint_share_policy_and_validate_resume(tmp_path, monkeypatch):
    from dataclasses import dataclass

    from posttrain import engines, tasks

    sys.path.insert(0, str(ROOT / "scripts/opd/eval"))
    import vllm_engine

    calls = []

    @dataclass
    class ToyTask:
        name: str
        key: str
        modes: tuple = ("chat",)

        def load(self, cache):
            return [{"id": f"{self.name}/{i}"} for i in range(164 if self.name == "humaneval" else 3)]

        def variants(self, ctx, efforts, extras, budgets):
            return tasks.chat_variants(efforts, cap=8192)

        def run(self, ctx, items, variant):
            calls.append((self.name, len(items), variant.config()))
            recs = [{"id": item["id"], "sample": sample, "correct": bool(i % 2), "finish_reason": "length"}
                    for i, item in enumerate(items) for sample in range(variant.samples)]
            headline = f"avg@{variant.samples}" if self.name == "aime25" else "acc"
            return recs, {headline: sum(r["correct"] for r in recs) / len(recs)}, headline

    class FakeServers:
        urls = ["fake"]

        def __init__(self):
            self.starts = []

        def start(self, export, tag):
            self.starts.append(export)
            return 0.1

        def stop(self):
            pass

    class FakeEngine:
        def __init__(self, *args, **kwargs):
            pass

        def close(self):
            pass

    monkeypatch.setattr(engines, "load_tokenizer", lambda *args: engines.ByteTokenizer())
    monkeypatch.setattr(vllm_engine, "VLLMEngine", FakeEngine)
    monkeypatch.setattr(watch.time, "sleep", lambda _: None)
    monkeypatch.setattr(tasks, "_merge_extras", lambda: None)
    for name in ("aime25", "gpqa", "humaneval"):
        monkeypatch.setitem(tasks.REGISTRY, name, ToyTask(name, name))
    args = _suite_args(tmp_path, tasks=["aime25", "gpqa", "humaneval"])
    args.suite_config = watch.suite_config(args)
    args.suite_hash = watch.suite_hash(args.suite_config)
    args.run_dir = str(tmp_path)
    args.eval_dir = str(watch.State(tmp_path, args.suite_config).dir)
    args.workers = 2
    servers = FakeServers()
    baseline = watch.evaluate(args, 0, "/sft2", servers, "/sft2")
    before = sorted(calls)
    checkpoint = watch.evaluate(args, 70, "/weights/step_70", servers, "/weights/step_70")
    assert sorted(calls[3:]) == before
    assert not baseline["errors"] and not checkpoint["errors"]
    assert baseline["tasks"]["aime25"]["n"] == 24
    assert baseline["tasks"]["gpqa"]["n"] == 6
    assert baseline["tasks"]["humaneval"]["n_items"] == 164
    assert baseline["tasks"]["gpqa"]["truncated_frac"] == 1
    assert baseline["suite_hash"] == checkpoint["suite_hash"]
    watch.evaluate(args, 0, "/sft2", servers, "/sft2")
    assert len(calls) == 6 and servers.starts == ["/sft2", "/weights/step_70"]
    # A partial samples file must not suppress the engine startup or task rerun.
    samples = Path(args.eval_dir) / "step_00000000/samples/gpqa__medium.jsonl"
    samples.write_text(samples.read_text().splitlines()[0] + "\n")
    repaired = watch.evaluate(args, 0, "/sft2", servers, "/sft2")
    assert not repaired["errors"] and len(calls) == 7 and calls[-1][0] == "gpqa"
    assert servers.starts[-1] == "/sft2"


def test_failed_baseline_blocks_checkpoint_evaluation(tmp_path, monkeypatch):
    import pytest

    seen = []

    def failed(args, step, export, servers, source):
        seen.append(step)
        return {"step": step, "errors": {"gpqa": "test failure"}}

    monkeypatch.setattr(watch, "evaluate", failed)
    # No real Servers methods are reached; the finally's stop has no child processes.
    with pytest.raises(RuntimeError, match="Step 0 incomplete"):
        watch.cmd_watch(["--run-dir", str(tmp_path), "--baseline-export", "/sft2",
                         "--scratch", str(tmp_path / "scratch"), "--wandb", "off", "--once"])
    assert seen == [0, 0]


def test_suite_hash_tracks_engine_overrides_and_forces_sampling(tmp_path, monkeypatch):
    args = _suite_args(tmp_path)
    before = watch.suite_config(args)
    monkeypatch.setenv("MEM_UTIL", "0.75")
    assert watch.suite_hash(watch.suite_config(args)) != watch.suite_hash(before)
    monkeypatch.setenv("OHARA_EVAL_CHAT_DECODE", "greedy")
    variant = watch.suite_config(args)["tasks"]["gpqa"]["variant"]
    assert variant["temperature"] == 0.6 and variant["top_p"] == 0.95


def _pending_args(tmp_path, **overrides):
    args = _suite_args(tmp_path, trim_tasks=watch.TRIM_TASKS)
    args.__dict__.update(checkpoint_format="hf", ckpt_dir=str(tmp_path / "weights"),
                         checkpoint_glob="step_*", step_pattern=r"^step_(\d+)$",
                         complete_marker=".complete", min_step=70)
    args.__dict__.update(overrides)
    Path(args.ckpt_dir).mkdir(exist_ok=True)
    return args


def test_pending_hardlinks_survive_trainer_pruning_and_restart(tmp_path, capsys):
    import shutil

    args = _pending_args(tmp_path)
    state = watch.State(tmp_path, watch.suite_config(args))
    state.require_full([80])
    source = _hf(Path(args.ckpt_dir), "step_80")
    [(step, pending)] = watch.poll_pending(args, state)
    assert step == 80 and pending.parent == tmp_path / "eval/pending"
    assert (source / "model-00001.safetensors").stat().st_ino == \
        (pending / "model-00001.safetensors").stat().st_ino
    shutil.rmtree(source)
    restarted = watch.State(tmp_path, state.config)
    assert watch.poll_pending(args, restarted) == [(80, pending)]
    assert watch.round_tasks(args, 80, restarted.data["full_steps"]) == watch.TASKS
    assert (pending / "model-00001.safetensors").read_bytes() == b"0123456789abcdef"
    assert "pending count=1" in capsys.readouterr().out


def test_pending_cap_drops_oldest_trimmed_rounds_only_and_persists(tmp_path, capsys):
    args = _pending_args(tmp_path)
    state = watch.State(tmp_path, watch.suite_config(args))
    state.require_full([80])
    for step in (80, 90, 100, 110, 120, 130):
        _hf(Path(args.ckpt_dir), f"step_{step}")
    # 80 is startup full; 90 and 120 are cadence full. Trimmed 100/110/130 must go.
    assert [s for s, _ in watch.poll_pending(args, state)] == [80, 90, 120]
    assert state.data["skipped"] == [100, 110, 130]
    restarted = watch.State(tmp_path, state.config)
    assert [s for s, _ in watch.poll_pending(args, restarted)] == [80, 90, 120]
    assert all((Path(args.ckpt_dir) / f"step_{s}").exists() for s in (100, 110, 130))
    assert "WARNING: pending cap 3 exceeded; SKIPPING oldest trimmed rounds" in capsys.readouterr().out


def test_pending_cap_allows_protected_full_rounds_to_wait(tmp_path, capsys):
    args = _pending_args(tmp_path)
    state = watch.State(tmp_path, watch.suite_config(args))
    state.require_full([80, 100, 110])
    for step in (80, 90, 100, 110):
        _hf(Path(args.ckpt_dir), f"step_{step}")
    assert [s for s, _ in watch.poll_pending(args, state)] == [80, 90, 100, 110]
    assert state.data["skipped"] == []
    assert "cap exceeded by protected full rounds" in capsys.readouterr().out


def test_pending_current_backlog_drops_100_and_cleans_up_finished_links(tmp_path):
    args = _pending_args(tmp_path)
    state = watch.State(tmp_path, watch.suite_config(args))
    state.require_full([70, 80, 90])
    pending = state.root / "pending"
    pending.mkdir()
    for step in (80, 90, 100, 110):
        _hf(pending, f"step_{step}")
    assert [s for s, _ in watch.poll_pending(args, state)] == [80, 90, 110]
    assert state.data["skipped"] == [100]
    # A crash after marking failed but before unlinking is reconciled on restart.
    state.data["failed"] = [80]
    state.save()
    restarted = watch.State(tmp_path, state.config)
    assert [s for s, _ in watch.poll_pending(args, restarted)] == [90, 110]
    assert not (pending / "step_80").exists()


def test_pending_ignores_temporary_incomplete_and_ineligible_exports(tmp_path):
    args = _pending_args(tmp_path, step_pattern=r"step_(\d+).*", min_step=80)
    for name in ("step_70", "step_81", "step_90.tmp"):
        _hf(Path(args.ckpt_dir), name)
    _hf(Path(args.ckpt_dir), "step_100", shards=False)
    _hf(Path(args.ckpt_dir), "step_110", marker=False)
    _hf(Path(args.ckpt_dir), "step_80")
    state = watch.State(tmp_path, watch.suite_config(args))
    assert [s for s, _ in watch.poll_pending(args, state)] == [80]
    assert [p.name for p in (state.root / "pending").iterdir()] == ["step_80"]


def test_resume_suite_config_keeps_hash_but_rejects_policy_change(tmp_path):
    import pytest

    config = watch.suite_config(_suite_args(tmp_path))
    path = tmp_path / "suite_config.json"
    path.write_text(json.dumps(config))
    changed_source = config | {"evaluator_sha256": "scheduler-only edit"}
    resumed = watch.resume_suite_config(changed_source, path)
    assert resumed == config and watch.suite_hash(resumed) == watch.suite_hash(config)
    with pytest.raises(ValueError, match="effective evaluation settings"):
        watch.resume_suite_config(changed_source | {"seed": 42}, path)


def test_pending_cli_resumes_oldest_full_step_and_removes_completed_links(tmp_path, monkeypatch):
    import shutil

    args = _pending_args(tmp_path)
    # Use the real CLI's effective defaults for the migration fixture.
    args.gpus = 4
    config = watch.suite_config(args)
    state = watch.State(tmp_path, config)
    state.require_full([70, 80, 90])
    state.data["logged"] = [0, 70]
    state.save()

    def summary(step, names):
        value = {"step": step, "suite_hash": state.hash, "tasks": dict.fromkeys(names, {}),
                 "errors": {}, "wall_s": 1}
        out = state.dir / f"step_{step:08d}"
        out.mkdir(exist_ok=True)
        (out / "summary.json").write_text(json.dumps(value))
        return value

    summary(0, watch.TASKS)
    summary(70, watch.TASKS)
    pending = state.root / "pending"
    pending.mkdir()
    for step in (80, 90, 100):
        _hf(pending, f"step_{step}")
    weights = _hf(Path(args.ckpt_dir), "step_110")
    shutil.rmtree(weights)  # pre-existing pending entries are the only checkpoint sources
    seen = []

    def evaluate(args, step, export, servers, source, names):
        assert Path(export).parent == pending and export == source
        assert Path(export).exists()
        seen.append((step, names))
        return summary(step, names)

    monkeypatch.setattr(watch, "evaluate", evaluate)
    # Avoid generating a table from the minimal CPU fixture's empty task stats.
    monkeypatch.setattr(watch, "write_table", lambda *args: None)
    watch.cmd_watch(["--run-dir", str(tmp_path), "--baseline-export", args.baseline,
                     "--scratch", str(tmp_path / "scratch"), "--wandb", "off", "--once",
                     "--checkpoint-format", "hf", "--ckpt-dir", args.ckpt_dir,
                     "--every", "10", "--min-step", "70", "--complete-marker", ".complete",
                     "--trim-tasks", ",".join(watch.TRIM_TASKS), "--full-every", "30",
                     "--resume-suite-config", str(state.dir / "suite_config.json")])
    assert seen == [(80, watch.TASKS), (90, watch.TASKS), (100, watch.TRIM_TASKS)]
    assert list(pending.iterdir()) == []
    assert watch.State(tmp_path, config).data["logged"] == [0, 70]


def test_pending_links_removed_after_failed_retry(tmp_path, monkeypatch):
    args = _pending_args(tmp_path)
    _hf(Path(args.ckpt_dir), "step_80")
    seen = []

    def evaluate(args, step, export, servers, source, names=None):
        if step == 0:
            # Baseline succeeds; the mock intentionally doesn't persist its summary.
            return {"step": 0, "errors": {}}
        seen.append(step)
        raise RuntimeError("CPU fake server startup failure")

    monkeypatch.setattr(watch, "evaluate", evaluate)
    monkeypatch.setattr(watch, "write_table", lambda *args: None)
    monkeypatch.setattr(watch.time, "sleep", lambda *args: None)
    watch.cmd_watch(["--run-dir", str(tmp_path), "--baseline-export", args.baseline,
                     "--scratch", str(tmp_path / "scratch"), "--wandb", "off", "--once",
                     "--checkpoint-format", "hf", "--ckpt-dir", args.ckpt_dir, "--every", "10"])
    assert seen == [80, 80]
    assert list((tmp_path / "eval/pending").iterdir()) == []
    states = list((tmp_path / "eval/suites").glob("*/state.json"))
    assert len(states) == 1 and json.loads(states[0].read_text())["failed"] == [80]
    assert (Path(args.ckpt_dir) / "step_80").exists()
