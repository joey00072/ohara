"""CPU tests for scripts/scaling_v2: every fit recovers the law the synthetic data came from."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "scaling_v2"))
import fit  # noqa: E402
import laws  # noqa: E402
import synthetic  # noqa: E402

TRUTH = synthetic.TRUTH
SHAPES = synthetic.SHAPES


def grid_points(noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    n, d = [], []
    for _, nn, _ in SHAPES.values():
        for dd in synthetic.branch_horizons(nn):
            n.append(nn)
            d.append(dd)
    n, d = np.array(n), np.array(d)
    return n, d, synthetic.true_loss(n, d) + rng.normal(0, noise, len(n)) * (noise > 0)


def flops():
    return laws.flops_model([v[1] for v in SHAPES.values()], [v[2] for v in SHAPES.values()])


def test_chinchilla_exact_recovery():
    n, d, y = grid_points()
    p = laws.fit_chinchilla(n, d, y)
    for k in ("E", "A", "alpha", "B", "beta"):
        assert p[k] == pytest.approx(TRUTH[k], rel=0.03), k
    assert p["rmse"] < 1e-4


def test_chinchilla_noisy_recovery_and_compute_optimum():
    n, d, y = grid_points(noise=0.001, seed=3)
    p = laws.fit_chinchilla(n, d, y)
    assert p["alpha"] == pytest.approx(TRUTH["alpha"], abs=0.05)
    assert p["beta"] == pytest.approx(TRUTH["beta"], abs=0.05)
    assert p["E"] == pytest.approx(TRUTH["E"], abs=0.03)
    f = flops()
    for c in (1e19, 1e21):
        true, est = laws.compute_optimal(TRUTH, c, f), laws.compute_optimal(p, c, f)
        assert est["N"] == pytest.approx(true["N"], rel=0.25)
        assert est["L"] == pytest.approx(true["L"], abs=0.01)


def test_compute_optimal_matches_closed_form_when_flops_proportional():
    # with F = 2N (C = 6ND) the Chinchilla optimum is N* ~ C^(beta/(alpha+beta))
    lin = lambda n: 2 * np.asarray(n, float)  # noqa: E731
    a = [laws.compute_optimal(TRUTH, c, lin)["N"] for c in (1e19, 1e21)]
    slope = math.log(a[1] / a[0]) / math.log(100)
    assert slope == pytest.approx(TRUTH["beta"] / (TRUTH["alpha"] + TRUTH["beta"]), abs=0.01)


def test_pooled_lr_law_recovers_exponents():
    rng = np.random.default_rng(1)
    groups, lrs, losses, cov = [], [], [], {"width": [], "tokens": []}
    for w in (768, 1280, 2048):
        for d in (0.5e9, 1e9, 2e9, 4e9):
            star = synthetic.true_lr(w, d)
            for m in 2.0 ** np.arange(-1.5, 1.51, 0.5):
                groups.append((w, d))
                lrs.append(star * m)
                losses.append(1.0 + synthetic.LR_TRUTH["k"] * math.log(m) ** 2 + rng.normal(0, 0.0005))
                cov["width"].append(w)
                cov["tokens"].append(d)
    law = laws.pooled_lr_law(groups, lrs, losses, cov, {"width": 768.0, "tokens": 1e9})
    assert law["exponents"]["width"] == pytest.approx(synthetic.LR_TRUTH["width"], abs=0.05)
    assert law["exponents"]["tokens"] == pytest.approx(synthetic.LR_TRUTH["tokens"], abs=0.04)
    assert math.exp(law["c"]) == pytest.approx(synthetic.LR_TRUTH["c"], rel=0.08)
    assert law["k"] == pytest.approx(synthetic.LR_TRUTH["k"], rel=0.15)
    assert laws.lr_law_predict(law, width=1792, tokens=3e11) == pytest.approx(
        synthetic.true_lr(1792, 3e11), rel=0.25)


def test_lr_vertex_bracketing():
    lrs = [1e-3 * 2 ** (i / 2) for i in range(7)]
    star = lrs[3]
    y = [1 + 0.01 * math.log(lr / star) ** 2 for lr in lrs]
    v = laws.lr_vertex(lrs, y)
    assert v["bracketed"] and v["lr"] == pytest.approx(star, rel=0.01)
    edge = laws.lr_vertex(lrs[:3], y[:3])  # optimum outside the grid
    assert not edge["bracketed"]


def test_isoflop_optimum_and_interpolation():
    ds = [1e9, 2e9, 4e9, 8e9]
    n = 1e8
    ys = [float(synthetic.true_loss(n, d)) for d in ds]
    assert laws.interpolate_loss(ds, ys, 3e9) == pytest.approx(float(synthetic.true_loss(n, 3e9)), abs=2e-4)
    assert laws.interpolate_loss(ds, ys, 16e9) is None  # never extrapolate
    ns = np.exp(np.linspace(math.log(3e7), math.log(3e9), 9))
    y = 1 + 0.02 * (np.log(ns) - math.log(3e8)) ** 2
    o = laws.isoflop_optimum(ns, y)
    assert o["N"] == pytest.approx(3e8, rel=0.01)
    assert laws.isoflop_optimum(ns[:4], y[:4]) is None  # vertex outside the sampled sizes


def test_power_law_and_saturating():
    c = np.array([1e18, 1e19, 1e20])
    k, a = laws.fit_power_law(c, 0.3 * c ** 0.52)
    assert a == pytest.approx(0.52, abs=1e-9) and k == pytest.approx(0.3, rel=1e-6)
    cs = np.logspace(17, 21, 9)
    s = laws.fit_saturating(cs, 0.6 + 0.4 * (cs / 1e18) ** -0.15)
    assert s["gamma"] == pytest.approx(0.15, abs=0.01) and s["E"] == pytest.approx(0.6, abs=0.01)


def test_batch_noise_recovery():
    d_min, b_noise = 1e9, 4e6
    bs = [0.5e6, 1e6, 2e6, 4e6, 8e6]
    out = laws.batch_token_cost(bs, [d_min * (1 + b / b_noise) for b in bs])
    assert out["B_noise"] == pytest.approx(b_noise, rel=1e-6) and out["D_min"] == pytest.approx(d_min, rel=1e-6)


def test_expert_helpers():
    s = [8, 16, 32, 64]
    f = laws.sparsity_fit(s, [1.0 - 0.006 * math.log2(x) for x in s])
    assert f["slope_per_doubling"] == pytest.approx(-0.006, abs=1e-6)
    n, d = 2e8, 4e9
    assert laws.effective_param_multiplier(TRUTH, n, d, float(synthetic.true_loss(n, d))) == pytest.approx(1.0, rel=1e-6)
    assert laws.effective_param_multiplier(TRUTH, n, d, float(synthetic.true_loss(2 * n, d))) == pytest.approx(2.0, rel=1e-6)


def test_end_to_end_recovers_truth(tmp_path):
    trunks = synthetic.make_records(noise=0.001, seed=5)
    synthetic.write(tmp_path / "results", trunks)
    (tmp_path / "results" / "broken.json").write_text("{not json")
    (tmp_path / "results" / "alias.json").write_text(json.dumps(  # alias names and no FLOPs fields
        {"study": "lr", "variant": "kda_final_relsfg", "hidden_size": 768, "lr": 0.01, "tokens": 1e9, "bpb": 1.2}))
    out = tmp_path / "out"
    text, fits = fit.run(fit.main.__globals__["argparse"].Namespace(
        results=[str(tmp_path / "results")], out=str(out), noise=0.002, draws=20, budgets=None,
        target_flops="1e21", target_n=1e9, target_d=3e11, baseline=None, batch_in_law=None, seed=0))
    assert (out / "summary.md").exists() and (out / "fits.json").exists()
    assert any(p.endswith("isoflop.svg") for p in fits["plots"])
    assert "unreadable" in text
    law = fits["lr_law"]
    assert law["exponents"]["width"] == pytest.approx(synthetic.LR_TRUTH["width"], abs=0.08)
    assert law["exponents"]["tokens"] == pytest.approx(synthetic.LR_TRUTH["tokens"], abs=0.06)
    surf = fits["loss_surface"]
    assert surf["alpha"] == pytest.approx(TRUTH["alpha"], abs=0.05)
    assert surf["beta"] == pytest.approx(TRUTH["beta"], abs=0.05)
    f = flops()
    true_1e21 = laws.compute_optimal(TRUTH, 1e21, f)
    assert surf["compute_optimal"][1e21]["N"] == pytest.approx(true_1e21["N"], rel=0.25)
    bracketed = {c: r["opt"] for c, r in fits["isoflop"].items() if r["opt"]}
    assert len(bracketed) >= 3
    for c, o in bracketed.items():
        assert o["N"] == pytest.approx(laws.compute_optimal(TRUTH, c, f)["N"], rel=0.2), c
    assert fits["frontier"]["N_law"]["a"] == pytest.approx(0.48, abs=0.06)
    # expert sweep: slope per doubling of E/k recovered at both widths
    slopes = [x["slope_per_doubling"] for x in fits["experts"]["fits"]]
    assert slopes and all(s == pytest.approx(synthetic.EXPERT_SLOPE, abs=0.002) for s in slopes)
    assert fits["gpu_hours"]["ladder"]["gpu_hours"] > 0


def test_trainer_schema_reader(tmp_path):
    """scripts/ladder/ladder.py writes one file per branch, gpu_hours cumulative over the trunk."""
    base = {"schema": "ohara.scaling.result/1", "tag": "lr_w768_lr1e-2", "arch": "kda_final_relsfg", "width": 768,
            "params_active_nonembed": 57.4e6, "fwd_flops_per_token_nonembed": 0.148e9, "matrix_lr": 1e-2,
            "batch_tokens": 2 ** 19, "tokens_per_s": 2e5, "val_sources": {"dclm": 1.0}}
    for tokens, start, steps, hours, train in ((1e9, 1526, 1907, 1.0, 0.9), (2e9, 3052, 3815, 2.0, 1.9)):
        rec = base | {"branch_tokens": tokens, "branch_start_step": start, "branch_steps": steps,
                      "gpu_hours": hours, "gpu_hours_train": train, "val_bpb": 1.1}
        (tmp_path / f"lr_w768_lr1e-2_T{tokens / 1e9:g}B.json").write_text(json.dumps(rec))
    rows, problems = fit.load([tmp_path])
    assert not problems and len(rows) == 2
    assert {r["study"] for r in rows} == {"lr"} and rows[0]["tokens_per_sec"] == 2e5
    assert rows[0]["val_bpb_by_source"] == {"dclm": 1.0}
    hours = fit.gpu_hours(rows)["lr"]
    assert hours["runs"] == 1
    assert hours["gpu_hours"] == pytest.approx(2.0 + 0.9 * (1907 - 1526) / 1907)
