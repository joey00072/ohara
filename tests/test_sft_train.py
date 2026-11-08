"""SFT training support (docs/posttraining_research/opus_sft_recipe.md §3, §7): masked SFT shards in
MixtureBatches, the global supervised-token loss normalization, the S1 -> S2 schedule slice,
special-token initialisation, checkpoint averaging and a tiny end-to-end CPU run of the Trainer."""

import importlib.util
import json
import math
import os
import socket
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from ohara.distributed.context_parallel import ContextParallel
from ohara.distributed.mesh import Mesh, ParallelConfig
from ohara.distributed.parallelize import parallelize
from ohara.models.hybrid import Config, HybridCED
from ohara.pretrain import checkpoint as ckpt
from ohara.pretrain import long_context
from ohara.pretrain.config import load_config
from ohara.pretrain.data import MixtureBatches
from ohara.pretrain.train import Trainer, decay_start, init_special_rows, lr_schedule, micro_loss, plan

from test_pretrain_distributed import assert_matches, gathered, init, local_slice

ROOT = Path(__file__).resolve().parents[1]
EOS, VOCAB, L = 96, 97, 32
SPECIAL, TRAINED = (40, 50, 90, 95), 80
DOC_MASK = "document_mask" in Config.__dataclass_fields__


def _script(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


synthetic = _script("make_synthetic", "scripts/sft/smoke/make_synthetic.py")
averaging = _script("average_checkpoints", "scripts/sft/average_checkpoints.py")
planner = _script("plan_steps", "scripts/sft/runs/plan_steps.py")


def tiny(**overrides):
    values = dict(
        vocab_size=VOCAB, hidden_size=32, layout="SFGP", encoder_layers=2, num_heads=2, head_dim=16,
        rotary_dim=8, window=4, topk=16, num_experts=4, top_k=2, expert_dim=16, quantile_balancing=True,
        ngram_layers=(1, 3), ngram_vocab=31, ngram_heads=2, ngram_dim=32, residual="mhc_identity",
        residual_rank=4, backend="torch", mtp_steps=0, optimizer_layout="qwen", gated_norm=True,
        bridge="last", global_rope=True, selection_chunk=8, eos_token_id=EOS,
    )
    return Config(**(values | overrides))


def conversations(rng, count):
    """Packed-SFT stand-ins: a prompt (masked) then its copy (supervised), then EOS (masked)."""
    out = []
    for _ in range(count):
        prompt = rng.integers(1, 89, rng.integers(2, 8)).tolist()
        ids = prompt + [89] + prompt + [EOS]
        mask = [0] * (len(prompt) + 1) + [1] * len(prompt) + [0]
        out.append((ids, mask))
    return out


def write_sft(root, source, row_len, count, seed, shards=1):
    rng = np.random.default_rng(seed)
    for index in range(shards):
        rows = synthetic.pack(conversations(rng, count), row_len, eos=EOS)
        synthetic.write_shard(root / source / "part-000", index, rows, row_len, eos=EOS)
    return [f"{source}/part-000"]


def write_plain(root, source, tokens, seed):
    rng = np.random.default_rng(seed)
    path = root / source / "part-000"
    path.mkdir(parents=True)
    data = rng.integers(50, 90, tokens).astype("<u4")
    data.tofile(path / "000000.bin")
    (path / "000000.json").write_text(json.dumps({"tokens": int(data.size)}))
    return [f"{source}/part-000"]


def sft_manifest(root, row_len=L, count=60, plain=False):
    sources = {"sft_a": write_sft(root, "sft_a", row_len, count, 0, shards=2),
               "sft_b": write_sft(root, "sft_b", row_len, count, 1)}
    weights = {"sft_a": 0.6, "sft_b": 0.4}
    if plain:
        sources["web"] = write_plain(root, "web", 40 * row_len + 1, 2)
        weights = {"sft_a": 0.4, "sft_b": 0.3, "web": 0.3}
    manifest = {"root": str(root), "sources": sources, "phases": [{"start_tokens": 0, "weights": weights}]}
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


# -- loader ------------------------------------------------------------------------------------


def test_loader_masks_targets_mixed_manifest_and_resume(tmp_path):
    path = sft_manifest(tmp_path, plain=True)
    loader = MixtureBatches(path, L, 4, 1, 2, seed=3)
    assert loader.sft
    for _ in range(6):
        g = loader.sequences + loader.rank * loader.micro_batch
        inputs, targets = loader.next_batch()
        for row in range(4):
            tokens, mask = loader.sequence_with_mask(g + row)
            assert torch.equal(inputs[row], torch.from_numpy(tokens[:-1].astype(np.int64)))
            if mask is None:  # the pretraining source: every target
                assert torch.equal(targets[row], torch.from_numpy(tokens[1:].astype(np.int64)))
            else:
                expected = np.where(mask[1:] == 1, tokens[1:].astype(np.int64), -1)
                assert torch.equal(targets[row], torch.from_numpy(expected))
                assert 0 < (targets[row] != -1).sum() < L
                assert (inputs[row] == EOS).any()  # packed conversations end with EOS
    # Resume: the same batches (inputs and masked targets) on any world size with the same global batch.
    state = json.loads(json.dumps(loader.state_dict()))
    expected = [loader.next_batch() for _ in range(3)]
    other = MixtureBatches(path, L, 4, 1, 2, seed=3)
    other.load_state_dict(state)
    for (a, b), (c, d) in zip(expected, [other.next_batch() for _ in range(3)]):
        assert torch.equal(a, c) and torch.equal(b, d)


def test_loader_validates_sft_shards(tmp_path):
    path = sft_manifest(tmp_path)
    with pytest.raises(ValueError, match="row_len"):
        MixtureBatches(path, 2 * L, 1, 0, 1)
    (tmp_path / "sft_b" / "part-000" / "000000.mask").unlink()
    with pytest.raises(ValueError, match="mask"):
        MixtureBatches(path, L, 1, 0, 1)


def test_pretraining_manifest_is_unchanged(tmp_path):
    root = tmp_path
    manifest = {"root": str(root), "sources": {"web": write_plain(root, "web", 20 * L + 1, 0)},
                "phases": [{"start_tokens": 0, "weights": {"web": 1.0}}]}
    loader = MixtureBatches(manifest, L, 2, 0, 1, prefetch=0)
    inputs, targets = loader.next_batch()
    assert not loader.sft and (targets != -1).all() and torch.equal(inputs[:, 1:], targets[:, :-1])


# -- global supervised-token normalization (2 and 4 ranks, accumulation 2) ---------------------


def _normalization_worker(rank, world, parallel, cp_forward, rendezvous):
    init(rank, world, rendezvous)
    try:
        cfg = tiny(quantile_balancing=False, router_aux_coef=0.0,
                   **({"document_mask": True} if DOC_MASK and not cp_forward else {}))
        mesh = Mesh(ParallelConfig(**parallel), torch.device("cpu"))
        run = parallelize(HybridCED, cfg, mesh, seed=5)
        context = ContextParallel.from_mesh(mesh.mesh) if cp_forward else None
        accum, readers = 2, mesh.dims.batch
        generator = torch.Generator().manual_seed(7)
        tokens = torch.randint(1, 89, (accum * readers, 2 * L + 1), generator=generator)
        tokens[:, 20] = EOS
        targets = tokens[:, 1:].clone()
        # Very different supervised counts per row (one row nearly empty): a mean of per-micro-batch
        # means would weight them wrongly.
        for row in range(targets.size(0)):
            keep = torch.rand(targets.size(1), generator=generator) < (0.9 if row % 2 else 0.05)
            targets[row, ~keep] = -1
        inputs = tokens[:, :-1]
        rows = [m * readers + mesh.batch_rank for m in range(accum)]
        weights, supervised = Trainer.sft_weights(SimpleNamespace(mesh=mesh), [targets[r:r + 1] for r in rows])
        assert int(supervised) == int((targets != -1).sum())
        for m, r in enumerate(rows):
            x, y = inputs[r:r + 1], targets[r:r + 1]
            with run.micro_batch(m == accum - 1):
                if context is None:
                    output = run.module(x, y)
                else:
                    output = long_context.forward(run.model, context.shard(x), context.shard(y), context,
                                                  recompute="selective")
                micro_loss(output, accum, weights[m]).backward()
        run.finish_gradients()
        with torch.random.fork_rng():
            torch.manual_seed(5)
            reference = HybridCED(cfg)
        reference(inputs, targets).loss.backward()  # one mean over every supervised token
        grads = {n: p.grad for n, p in reference.named_parameters()}
        for name, parameter in run.model.named_parameters():
            assert_matches(gathered(parameter.grad), local_slice(run.model, name, grads[ckpt.canonical(name)]),
                           0, f"{parallel} grad {name}")
        # Special-token rows: the same values as one process, on the sharded layout.
        init_special_rows(run.model, SPECIAL, TRAINED, 0.1, seed=3)
        init_special_rows(reference, SPECIAL, TRAINED, 0.1, seed=3)
        for name in ("embedding.weight", "lm_head.weight"):
            sharded = gathered(run.model.get_parameter(name).data)
            torch.testing.assert_close(sharded, reference.get_parameter(name).data, atol=1e-6, rtol=1e-6)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world,parallel,cp_forward", [
    (2, {"dense": "fsdp", "experts": "fsdp", "fsdp_impl": "step"}, False),
    (4, {"dp_shard": 2, "cp": 2, "dense": "fsdp", "experts": "fsdp", "fsdp_impl": "step"}, True),
])
def test_global_token_loss_matches_one_batch_mean(tmp_path, world, parallel, cp_forward):
    mp.spawn(_normalization_worker, args=(world, parallel, cp_forward, f"file://{tmp_path / 'pg'}"), nprocs=world)


def test_micro_loss_keeps_pretraining_scaling():
    output = SimpleNamespace(loss=torch.tensor(3.0), auxiliary_loss=torch.tensor(0.5))
    assert micro_loss(output, 4) == 0.75
    assert micro_loss(output, 4, torch.tensor(2.0)) == pytest.approx(2.5 * 2 + 0.5 / 4)


# -- schedule slice ----------------------------------------------------------------------------


def _stage(preset, rows, row_len, steps, offset, global_steps):
    batch = rows * row_len
    return load_config(preset=preset, overrides=[
        f"batch.seq_len={row_len}", f"batch.batch_tokens={batch}", f"batch.total_tokens={steps * batch}",
        f"schedule.global_total_steps={global_steps}", f"schedule.step_offset={offset}",
        f"schedule.global_step_tokens={72 * 32768}"])


def test_schedule_slice_s1_to_s2():
    p = planner.plan(13.6e9, 2.4e9)
    assert (p["S1_STEPS"], p["S2_STEPS"], p["GLOBAL_STEPS"], p["DECAY_START"]) == (5764, 1144, 6781, 4747)
    s1 = _stage("sft_s1", 72, 32768, p["S1_STEPS"], 0, p["GLOBAL_STEPS"])
    s2 = _stage("sft_s2", 16, 131072, p["S2_STEPS"], p["S2_OFFSET"], p["GLOBAL_STEPS"])
    f1, f2 = lr_schedule(s1, p["S1_STEPS"]), lr_schedule(s2, p["S2_STEPS"])
    lr = lambda f, step: f(step + 1)  # noqa: E731  (the trainer's multiplier for optimizer step `step`)
    assert lr(f1, 0) == pytest.approx(0.1 / 150) and lr(f1, 149) == pytest.approx(0.1)
    assert lr(f1, 4000) == lr(f1, 4747) == pytest.approx(0.1)  # constant up to the decay start
    assert lr(f1, 4748) < 0.1
    # Linear: equal decrements per global step.
    assert lr(f1, 5000) - lr(f1, 5001) == pytest.approx(lr(f1, 5300) - lr(f1, 5301))
    assert decay_start(s1, p["S1_STEPS"]) == 4747 and decay_start(s2, p["S2_STEPS"]) <= 0
    # Continuity at the boundary: S2's first step continues S1's last by about one global step.
    step = 0.1 / round(0.3 * p["GLOBAL_STEPS"])
    last, first = lr(f1, p["S1_STEPS"] - 1), lr(f2, 0)
    assert 0 < last - first <= step * 1.01
    assert lr(f1, p["S1_STEPS"] - 1) == pytest.approx(0.1 * (1 - (p["S1_STEPS"] - 1 - 4747 + 1) / 2034), abs=1e-4)
    assert lr(f2, p["S2_STEPS"] - 1) < 1e-4  # to ~0 at the end of S2
    assert all(lr(f2, s) >= lr(f2, s + 1) for s in range(p["S2_STEPS"] - 1))
    # pre_decay is a milestone of S1 only.
    with torch.device("meta"):
        info1, info2 = plan(tiny(), s1, 72), plan(tiny(), s2, 16)
    assert info1["milestones"][4747] == "pre_decay" and "pre_decay" not in info2["milestones"].values()
    with pytest.raises(ValueError, match="slice"):
        lr_schedule(_stage("sft_s2", 16, 131072, 2 * p["S2_STEPS"], p["S2_OFFSET"], p["GLOBAL_STEPS"]), 2288)


def test_sft_recipe_learning_rates():
    """0.1x every stage-1 group at d28; n-gram tables 0.05x, no weight decay."""
    from ohara.pretrain.train import build_optimizer

    cfg = load_config(preset="sft_s1")
    model_cfg = tiny()  # rates depend on width only through sqrt(768 / width)
    with torch.device("meta"):
        model = HybridCED(model_cfg)
    mesh = SimpleNamespace(dims=ParallelConfig(dp_shard=1).fit(1), data_group=None, expert_replica_group=None)
    optimizer = build_optimizer(model, cfg, mesh)
    width = math.sqrt(768 / model_cfg.hidden_size)
    peak = {g["name"]: g["initial_lr"] * cfg.schedule.lr_scale for g in optimizer.param_groups}
    assert peak["unembedding"] == pytest.approx(0.008 * width * 0.1)
    assert peak["embedding"] == pytest.approx(0.3 * width * 0.1)
    assert peak["adam_matrices"] == pytest.approx(0.004 * width * 0.1)
    assert peak["norms_and_scalars"] == pytest.approx(0.5 * 0.01 * 0.1)
    assert all(v == pytest.approx(3e-4) for k, v in peak.items() if k.startswith(("matrix", "head_matrix", "expert")))
    s = cfg.schedule
    assert (s.warmup_steps, s.decay_fraction, s.decay_shape, cfg.optim.grad_clip) == (150, 0.3, "linear", 0.5)
    assert cfg.sft.enabled and cfg.sft.init_special_tokens and not load_config(preset="sft_s2").sft.init_special_tokens


def test_init_special_rows_single_process():
    torch.manual_seed(0)
    model = HybridCED(tiny())
    before = {n: model.get_parameter(n).detach().clone() for n in ("embedding.weight", "lm_head.weight")}
    norms = init_special_rows(model, SPECIAL, TRAINED, 0.1, seed=1)
    for name, old in before.items():
        new = model.get_parameter(name).detach()
        others = [i for i in range(VOCAB) if i not in SPECIAL]
        assert torch.equal(new[others], old[others])
        mean, std = old[:TRAINED].mean(0), old[:TRAINED].std(0)
        deviation = (new[list(SPECIAL)] - mean) / std
        assert deviation.abs().max() < 0.6 and deviation.std() == pytest.approx(0.1, rel=0.35)
    assert len(norms["embedding"]["before"]) == len(SPECIAL) and norms["lm_head"]["after"][0] > 0
    again = HybridCED(tiny())
    for name, old in before.items():
        again.get_parameter(name).data.copy_(old)
    init_special_rows(again, SPECIAL, TRAINED, 0.1, seed=1)
    assert torch.equal(again.embedding.weight, model.embedding.weight)  # deterministic


# -- averaging ---------------------------------------------------------------------------------


def test_average_checkpoints_streams_groups(tmp_path):
    import torch.distributed.checkpoint as dcp

    states = []
    for i, kind in enumerate(("weights", "weights", "full")):
        state = {"model.a": torch.full((3, 4), float(i)), "model.b": torch.arange(5.0) * (i + 1),
                 "model.count": torch.tensor([7, 8]), "optim.a.exp_avg": torch.ones(3, 4)}
        if kind == "weights":
            state.pop("optim.a.exp_avg")
        path = tmp_path / "ckpt" / f"step_{(i + 1) * 10:08d}"
        dcp.save(state, checkpoint_id=str(path), no_dist=True)
        (path / ckpt.COMPLETE).write_text(json.dumps({"step": (i + 1) * 10, "kind": kind, "tokens": i}))
        states.append(state)
    (tmp_path / "ckpt" / "config.json").write_text("{}")
    paths = averaging.select(tmp_path / "ckpt", 3, None)
    meta = averaging.average(paths, tmp_path / "avg", group_gb=40e-9, log=lambda m: None)  # one tensor per group
    assert meta["kind"] == "weights" and meta["step"] == 30 and len(meta["averaged_from"]) == 3
    out = {"model.a": torch.empty(3, 4), "model.b": torch.empty(5), "model.count": torch.empty(2, dtype=torch.int64)}
    dcp.load(out, checkpoint_id=str(tmp_path / "avg"), no_dist=True)
    assert torch.equal(out["model.a"], torch.full((3, 4), 1.0))
    assert torch.allclose(out["model.b"], torch.arange(5.0) * 2)
    assert torch.equal(out["model.count"], torch.tensor([7, 8]))
    assert (tmp_path / "avg" / "config.json").exists() and not (tmp_path / "avg" / ".groups").exists()


# -- end to end: pretrain checkpoint -> SFT S1 (init_from, stop, resume) -> S2 -------------------


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _train_worker(rank, world, port, preset, overrides):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port), WANDB_MODE="disabled")
    torch.set_num_threads(1)
    from ohara.pretrain.train import run

    cfg = load_config(preset=preset, overrides=overrides)
    model_cfg = tiny(**{k: v for k, v in cfg.model.overrides.items()
                        if k in Config.__dataclass_fields__ and k not in ("fused_norm_rope",)})
    run(model_cfg, cfg)


def _train(tmp_path, preset, *overrides, world=2):
    common = ["runtime.compile=none", "runtime.cuda_graphs=False", "logging.wandb_mode=disabled",
              "logging.log_every=1", "checkpoint.async_save=False", "checkpoint.interval_minutes=0",
              "batch.micro_batch=1", f"batch.seq_len={L}", "optim.compile=False", "data.prefetch=0",
              "resilience.signals=()", "parallel.fsdp_param_dtype=fp32"]
    mp.spawn(_train_worker, args=(world, _free_port(), preset, [*common, *overrides]), nprocs=world)


def _metrics(out):
    return [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]


def test_end_to_end_sft_cpu(tmp_path, capfd):
    batch = 2 * L * 2  # 2 ranks x micro-batch 1 x accumulation 2
    pre = tmp_path / "pre"
    _train(tmp_path, "fsdp_full", "data.source=synthetic", f"batch.batch_tokens={batch}",
           f"batch.total_tokens={2 * batch}", f"checkpoint.dir={pre / 'ckpt'}", f"logging.out_dir={pre}",
           f"model.overrides.vocab_size={VOCAB}")
    source = ckpt.latest(pre / "ckpt")
    assert source is not None
    manifest = sft_manifest(tmp_path / "data")
    sft_common = [f"data.source={manifest}", f"batch.batch_tokens={batch}", f"model.overrides.eos_token_id={EOS}",
                  f"sft.special_token_ids={SPECIAL}", f"sft.trained_rows={TRAINED}", "schedule.warmup_steps=1",
                  "schedule.global_total_steps=6", "schedule.decay_fraction=0.67", f"schedule.global_step_tokens={batch}",
                  "runtime.precision=bf16", *([f"model.overrides.document_mask={True}"] if DOC_MASK else [])]
    s1 = tmp_path / "s1"
    s1_args = [*sft_common, f"batch.total_tokens={4 * batch}", "schedule.step_offset=0",
               f"checkpoint.dir={s1 / 'ckpt'}", f"logging.out_dir={s1}", f"checkpoint.init_from={source}",
               "checkpoint.every=1", "checkpoint.every_kind=weights"]
    _train(tmp_path, "sft_s1", *s1_args, "batch.max_steps=2")
    assert ckpt.latest(s1 / "ckpt").name == "step_00000002"
    _train(tmp_path, "sft_s1", *s1_args)  # resumes at step 2: no second init_from / special-token init
    final = ckpt.latest(s1 / "ckpt")
    assert final.name == "step_00000004"
    printed = capfd.readouterr().out
    assert printed.count('"event": "init_special_tokens"') == 1 and printed.count('"event": "init_from"') == 1
    assert '"event": "resume"' in printed
    rows = [r for r in _metrics(s1) if "loss" in r]
    assert [r["step"] for r in rows] == [1, 2, 3, 4]
    assert all(math.isfinite(r["loss"]) and 0.02 < r["train/supervised_frac"] < 0.9 for r in rows)
    assert rows[0]["lr"] == pytest.approx(0.1) and rows[-1]["lr"] < 0.1
    ngram = [k for k in rows[0] if k == "lr/ngram"]
    if ngram:  # n-gram tables at 0.05 / 0.1 of the embedding group's multiplier
        assert rows[0]["lr/ngram"] == pytest.approx(rows[0]["lr/embedding"] * 0.5)
    # init_from re-initialised the special rows on the FSDP-sharded tables: := mean of the trained rows
    # + small noise (the rows themselves then train at the SFT embedding LR, so compare at init time).
    event = next(json.loads(line[line.index("{"):]) for line in printed.splitlines()
                 if '"event": "init_special_tokens"' in line)
    payload = event.get("data", event)
    original = averaging._read(source, ["model.embedding.weight"], averaging._tensors(source))["model.embedding.weight"]
    mean_norm = float(original[:TRAINED].float().mean(0).norm())
    assert payload["ids"] == list(SPECIAL)
    after = payload["embedding"]["after"]
    assert payload["embedding"]["before"] == pytest.approx(original[list(SPECIAL)].float().norm(dim=-1).tolist(),
                                                           rel=1e-3, abs=1e-4)
    assert all(abs(a - mean_norm) < 0.5 * max(b, 1e-6) for a, b in zip(after, payload["embedding"]["before"]))
    assert len(payload["lm_head"]["after"]) == len(SPECIAL)
    stored = averaging._tensors(final)
    assert "model.embedding.weight" in stored
    # S2: a slice continuing the global schedule, from S1's final full checkpoint, on the CP=1 path.
    s2 = tmp_path / "s2"
    _train(tmp_path, "sft_s2", *sft_common, f"batch.total_tokens={2 * batch}", "schedule.step_offset=4",
           f"checkpoint.dir={s2 / 'ckpt'}", f"logging.out_dir={s2}", f"checkpoint.init_from={final}")
    rows2 = [r for r in _metrics(s2) if "loss" in r]
    assert len(rows2) == 2 and all(math.isfinite(r["loss"]) for r in rows2)
    assert rows2[-1]["lr"] < rows2[0]["lr"] < rows[-1]["lr"] < 0.1
    assert capfd.readouterr().out.count("init_special_tokens") == 0


def test_plan_reads_prep_manifest_stage_tokens(tmp_path):
    """prep.py manifest writes the stage budget as ``stage_tokens``; the planner must use it, not one
    pass over the packed rows."""
    import json as _json

    s1 = tmp_path / "s1.json"
    s1.write_text(_json.dumps({"root": str(tmp_path), "sources": {}, "phases": [], "stage_tokens": 13_600_000_000}))
    tokens, how = planner.budget(s1, planner.S1_LEN, None)
    assert tokens == 13.6e9 and how == "manifest stage_tokens"
    values = planner.plan(13.6e9, 2.4e9)
    assert values["S1_STEPS"] == round(13.6e9 / (72 * 32768)) and values["DECAY_START"] < values["S2_OFFSET"]
