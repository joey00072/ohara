"""Single-process pieces of ohara.pretrain / ohara.distributed: schedule, loaders, config, mesh
sizes, optimizer partition, entry point."""

import json
import math
from datetime import timedelta

import numpy as np
import pytest
import torch
import torch.distributed as dist

from ohara.distributed.expert_parallel import _floats, _keys
from ohara.distributed.mesh import ParallelConfig
from ohara.pretrain.config import load_config
from ohara.pretrain.loader import SyntheticBatches, TokenBinBatches
from ohara.scaling import WarmupStableDecayScheduler


def test_one_minus_sqrt_decay():
    schedule = WarmupStableDecayScheduler(1.0, 100, warmup_iters=10, warmdown_ratio=0.2,
                                          final_lr_fraction=0.0, decay_shape="1-sqrt")
    assert schedule(5) == pytest.approx(0.5)
    assert schedule(80) == 1.0
    # A quarter of the way into the decay: 1 - sqrt(1/4) = 0.5 (linear would give 0.75).
    assert schedule(86) == pytest.approx(1 - math.sqrt(5 / 20))
    assert schedule(100) == pytest.approx(1 - math.sqrt(19 / 20))
    linear = WarmupStableDecayScheduler(1.0, 100, warmup_iters=10, warmdown_ratio=0.2, final_lr_fraction=0.0)
    assert linear(86) == pytest.approx(15 / 20)


def test_sortable_keys_preserve_float_order():
    values = torch.tensor([-math.inf, -3e38, -1.5, -1e-40, -0.0, 0.0, 1e-40, 2.0, 3e38, math.inf])
    keys = _keys(values)
    assert torch.all(keys[1:] >= keys[:-1]) and keys[4] == keys[5]
    assert torch.equal(_floats(keys), values)  # -0.0 comes back as +0.0, which compares equal


def _write_bin(path, tokens):
    np.asarray(tokens, dtype=np.uint16).tofile(path)
    path.with_suffix(".json").write_text(json.dumps({"tokens": len(tokens), "dtype": "uint16", "vocab_size": 100}))


def test_token_bin_resume_and_reshard(tmp_path):
    path = tmp_path / "train.bin"
    _write_bin(path, np.arange(9 * 50) % 100)
    # Two ranks x 2 sequences, three micro-steps, versus one rank x 4 sequences.
    two = [TokenBinBatches(path, 8, 2, rank, 2, seed=3) for rank in range(2)]
    seen_two = [torch.cat([loader.next_batch()[0] for loader in two]) for _ in range(3)]
    one = TokenBinBatches(path, 8, 4, 0, 1, seed=3)
    assert all(torch.equal(one.next_batch()[0], expected) for expected in seen_two)
    resumed = TokenBinBatches(path, 8, 4, 0, 1, seed=3)
    resumed.load_state_dict(two[0].state_dict())
    assert torch.equal(resumed.next_batch()[0], one.next_batch()[0])
    # One epoch visits every block once.
    loader = TokenBinBatches(path, 8, 1, 0, 1, seed=1)
    firsts = {int(loader.next_batch()[0][0, 0]) for _ in range(50)}
    assert len(firsts) == 50


def test_token_bin_reads_w4_uint32_shards(tmp_path):
    path = tmp_path / "000000.bin"
    tokens = np.arange(3 * 17, dtype=np.uint32) + 100_000  # beyond uint16
    tokens.tofile(path)
    path.with_suffix(".json").write_text(json.dumps({"tokens": tokens.size, "documents": 1}))
    inputs, targets = TokenBinBatches(path, 16, 3, 0, 1, seed=0).next_batch()
    assert inputs.min() >= 100_000 and torch.equal(inputs[:, 1:], targets[:, :-1])


def test_synthetic_batches_are_deterministic_and_shifted():
    a, b = SyntheticBatches(50, 16, 2, 0, 1), SyntheticBatches(50, 16, 2, 0, 1)
    x, y = a.next_batch()
    assert torch.equal(x, b.next_batch()[0]) and torch.equal(x[:, 1:], y[:, :-1])


def test_parallel_config_fit_and_validation():
    dims = ParallelConfig(ep=8).fit(40)
    assert (dims.dp_shard, dims.data, dims.batch, dims.expert_shard) == (40, 40, 40, 5)
    dims = ParallelConfig(dp_replicate=-1, dp_shard=8, tp=2, ep=4, dense="fsdp").fit(32)
    assert (dims.dp_replicate, dims.data, dims.batch) == (2, 16, 16)
    dims = ParallelConfig(dp_shard=4, cp=-1, ep=8).fit(32)
    assert dims.cp == 8 and dims.batch == 4 and dims.data == 32
    for bad, world in [(dict(ep=3), 40), (dict(dp_shard=-1, cp=-1), 8), (dict(tp=2), 8),
                       (dict(dp_shard=3), 8), (dict(dense="zero"), 2)]:
        with pytest.raises(ValueError):
            ParallelConfig(**bad).fit(world)


def test_config_yaml_and_overrides(tmp_path):
    path = tmp_path / "run.yaml"
    path.write_text("parallel: {ep: 8, dense: fsdp}\nbatch: {total_tokens: 3.0e11}\n"
                    "model: {overrides: {window: 256}}\n")
    cfg = load_config(path, ["parallel.tp=2", "optim.matrix_lr=0.01", "model.overrides.gated_norm=False",
                             "checkpoint.dir=ckpt/a"])
    assert cfg.parallel.ep == 8 and cfg.parallel.tp == 2 and cfg.parallel.dense == "fsdp"
    assert cfg.batch.total_tokens == 300_000_000_000 and isinstance(cfg.batch.total_tokens, int)
    assert cfg.optim.matrix_lr == 0.01 and cfg.checkpoint.dir == "ckpt/a"
    assert cfg.model.overrides == {"optimizer_layout": "qwen", "gated_norm": False, "window": 256}
    with pytest.raises(ValueError):
        load_config(None, ["optim.lr=1"])
    # Presets apply first; the default is FSDP over every GPU with weights kept unsharded.
    assert load_config().parallel.experts == "fsdp" and not load_config().parallel.reshard_after_forward
    cfg = load_config(path, ["parallel.dense=replicate"], preset="ep8")
    assert cfg.parallel.ep == 8 and cfg.parallel.dense == "replicate"
    assert load_config(None, preset="hsdp").parallel.fit(16).dp_replicate == 4


def test_optimizer_partition(tmp_path):
    from ohara.distributed.mesh import Mesh
    from ohara.distributed.parallelize import parallelize
    from ohara.models.hybrid import HybridCED
    from ohara.pretrain.train import build_optimizer
    from tests.test_pretrain_distributed import tiny

    dist.init_process_group("gloo", rank=0, world_size=1, init_method=f"file://{tmp_path / 'pg'}",
                            timeout=timedelta(seconds=60))
    try:
        mesh = Mesh(ParallelConfig(), torch.device("cpu"))
        model = parallelize(HybridCED, tiny(), mesh).model
        optimizer = build_optimizer(model, load_config(overrides=["batch.batch_tokens=524288"]), mesh)
        groups = {g["name"]: g for g in optimizer.param_groups}
        owners = [id(p) for g in optimizer.param_groups for p in g["params"]]
        assert sorted(owners) == sorted(id(p) for p in model.parameters())
        assert groups["ngram"]["weight_decay"] == 0.0 and len(groups["ngram"]["params"]) == 2
        assert all(p.ndim == 2 for p in groups["embedding"]["params"])
        routers = {id(m.router.weight) for m in model.modules() if hasattr(m, "router")}
        assert routers <= {id(p) for p in groups["adam_matrices"]["params"]}
        experts = [g for g in optimizer.param_groups if g["name"].startswith("expert_")]
        assert len(experts) == 3 * 5 and all(g["update_scale"] == "moonlight" for g in experts)
        assert any(g.get("block_rows") == 16 for g in optimizer.param_groups)
    finally:
        dist.destroy_process_group()


def test_entry_point_describe(capsys, monkeypatch):
    import sys

    sys.path.insert(0, "examples")
    from examples import pretrain_hybrid

    pretrain_hybrid.main(["--describe", "--describe-world", "8", "--set", "model.depth=8",
                          "--set", "batch.batch_tokens=655360", "--set", "batch.micro_batch=4", "--set", "batch.total_tokens=1e9",
                          "--set", "parallel.ep=4"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["accum"] == 5 and plan["total_steps"] == 1525 and plan["parallel"]["dp_shard"] == 8
    assert set(plan["milestones"].values()) == {"25pct", "50pct", "75pct", "100pct", "pre_decay"}


def test_set_bool_words_are_parsed():
    """`--set bench.enabled=false` must disable (the string "false" is truthy; I35)."""
    from ohara.pretrain.config import _coerce

    for text, want in [("false", False), ("False", False), ("0", False), ("off", False),
                       ("true", True), ("True", True), ("yes", True)]:
        assert _coerce("bool", text) is want and _coerce(bool, text) is want
    assert _coerce("bool", False) is False
    import pytest

    with pytest.raises(ValueError):
        _coerce("bool", "maybe")
