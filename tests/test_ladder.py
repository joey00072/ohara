"""scripts/ladder/ladder.py: branch points and schedules (CPU, no process group)."""

import importlib.util
import sys
from pathlib import Path

import pytest

from ohara.scaling import WarmupStableDecayScheduler

ROOT = Path(__file__).resolve().parents[1]


def ladder():
    spec = importlib.util.spec_from_file_location("ladder", ROOT / "scripts/ladder/ladder.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["ladder"] = module
    spec.loader.exec_module(module)
    return module


def test_branches_decay_over_the_last_quarter():
    lad = ladder()
    branches = lad.parse_branches("1e9,0.25e9,0.5e9", 0.25, 2**19)
    assert [b["horizon_tokens"] for b in branches] == [0.25e9, 0.5e9, 1e9]
    for b in branches:
        assert b["start_step"] + b["decay_steps"] == b["total_steps"]
        assert b["decay_steps"] == round(0.25 * b["total_steps"])
        assert b["tokens"] == b["total_steps"] * 2**19


def test_trunk_schedule_is_the_prefix_of_every_branch_schedule():
    """Each branch is the WSD run of its horizon: before its start the LR equals the trunk's, after it
    the 1-sqrt decay reaches ~0 at the last step."""
    lad = ladder()
    trunk = lad.TrunkSchedule(1.0, warmup=20)
    for b in lad.parse_branches("2e7,8e7", 0.25, 2**17):
        wsd = WarmupStableDecayScheduler(learning_rate=1.0, max_iters=b["total_steps"], warmup_iters=20,
                                         warmdown_ratio=b["decay_steps"] / b["total_steps"],
                                         final_lr_fraction=0.0, decay_shape="1-sqrt")
        for it in range(1, b["start_step"] + 1):
            assert wsd(it) == pytest.approx(trunk(it))
        assert wsd(b["start_step"] + 2) < 1.0
        assert wsd(b["total_steps"]) < 0.25


def test_shapes_follow_the_marin_table():
    lad = ladder()
    for width, layers in lad.SHAPES.items():
        cfg = lad.hybrid_config(layers, lad.VARIANTS["kda_final_relsfg_moe"] | {"width": width})
        assert (cfg.hidden_size, cfg.num_layers, cfg.num_heads) == (width, layers, width // 128)
        assert cfg.num_heads % 2 == 0 and cfg.num_layers % 2 == 0
    with pytest.raises(ValueError):
        lad.hybrid_config(10, {"width": 640})  # 5 heads: odd


def test_shared_expert_width_can_be_pinned_or_removed():
    import torch

    from ohara.models.hybrid import HybridCED

    lad = ladder()
    base = lad.VARIANTS["kda_final_relsfg_moe"] | {"width": 512}
    with torch.device("meta"):
        default = HybridCED(lad.hybrid_config(6, base))
        pinned = HybridCED(lad.hybrid_config(6, base | {"expert_dim": 64, "shared_expert_dim": 128}))
        off = HybridCED(lad.hybrid_config(6, base | {"shared_expert_dim": -1}))
    experts = [m.layers[0].experts for m in (default, pinned, off)]
    assert experts[0].shared_up.weight.shape == (128, 512)  # expert_dim = width / 4
    assert experts[1].shared_up.weight.shape == (128, 512) and experts[1].w_down.shape[1] == 64
    assert experts[2].shared_output_gate is None and experts[2].num_shared_experts == 0
    assert "shared_up" not in dict(experts[2].named_modules())
    assert off.num_scaling_params()["active_transformer_matrices"] < default.num_scaling_params()[
        "active_transformer_matrices"]
