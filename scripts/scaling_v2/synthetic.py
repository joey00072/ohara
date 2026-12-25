"""Synthetic study results from a known law, in the fit_inputs.md format (tests and dry runs).

    uv run python scripts/scaling_v2/synthetic.py /tmp/synth && \\
        uv run python scripts/scaling_v2/fit.py /tmp/synth

Truth: bpb = E + A (N/1e8)^-alpha + B (D/1e9)^-beta + k (ln lr - ln lr*)^2 + expert effect + noise,
ln lr* = ln c + a_w ln(width/768) + a_d ln(D/1e9). Shapes (N, F) are the kda_final_relsfg ladder
from shapes.py (meta-device counts, Nov 14), so the synthetic plan has realistic coverage.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

# width: (layers, N active non-embedding, fwd FLOPs/token non-embedding at 4k) -- shapes.py output
SHAPES = {512: (6, 20.3e6, 0.061e9), 768: (8, 57.4e6, 0.148e9), 1024: (10, 123.2e6, 0.293e9),
          1280: (14, 261.3e6, 0.607e9), 1536: (16, 423.8e6, 0.957e9), 1792: (18, 638.6e6, 1.437e9),
          2048: (20, 919.4e6, 2.026e9)}
TRUTH = {"E": 0.55, "A": 0.25, "alpha": 0.32, "B": 0.30, "beta": 0.30}
LR_TRUTH = {"c": 9.4e-3, "width": -0.35, "tokens": -0.16, "k": 0.008}
EXPERT_SLOPE = -0.006  # bpb per doubling of E/k at fixed active compute (synthetic)


def true_loss(n, d, truth=TRUTH):
    return truth["E"] + truth["A"] * (n / 1e8) ** -truth["alpha"] + truth["B"] * (d / 1e9) ** -truth["beta"]


def true_lr(width, d, lr_truth=LR_TRUTH):
    return lr_truth["c"] * (width / 768) ** lr_truth["width"] * (d / 1e9) ** lr_truth["tokens"]


def branch_horizons(n, d_max=24e9, ratio_lo=1.0, ratio_hi=400.0):
    out, d = [], 0.125e9
    while d <= d_max * 1.0001:
        if ratio_lo <= d / n <= ratio_hi:
            out.append(d)
        d *= 2
    return out


def make_records(*, noise=0.001, seed_noise=0.0, seed=0, lr_mults=(2 ** -0.5, 1.0, 2 ** 0.5),
                 widths=tuple(SHAPES), experts=True, seeds=(0,)):
    """One trunk per (width, lr, seed) with 1-sqrt branches; plus an expert sweep at two widths."""
    rng = np.random.default_rng(seed)
    trunks = []
    for width in widths:
        layers, n, f = SHAPES[width]
        ds = branch_horizons(n)
        if not ds:
            continue
        d_mid = math.sqrt(ds[0] * ds[-1])
        for s in seeds:
            shift = rng.normal(0, seed_noise) if seed_noise else 0.0
            for m in lr_mults:
                lr = true_lr(width, d_mid) * m
                branches = []
                for d in ds:
                    pen = LR_TRUTH["k"] * (math.log(lr) - math.log(true_lr(width, d))) ** 2
                    bpb = true_loss(n, d) + pen + shift + rng.normal(0, noise)
                    branches.append({"branch_tokens": d, "val_bpb": bpb, "decay_fraction": 0.2,
                                     "gpu_hours": 3 * f * d * 0.2 / (0.2 * 2.5e15) / 3600})
                trunks.append({
                    "study": "ladder", "run_id": f"w{width}_lr{lr:.3e}_s{s}", "arch": "kda_final_relsfg",
                    "width": width, "layers": layers, "heads": width // 128, "num_experts": 256, "top_k": 8,
                    "expert_dim": width // 4, "shared_expert_dim": width // 4, "params_active_nonembed": n,
                    "params_total": n * 20, "fwd_flops_per_token_nonembed": f, "seq_len": 4096,
                    "batch_tokens": 2 ** 19, "matrix_lr": lr, "seed": s, "mfu": 0.2,
                    "tokens_per_sec": 1e5 * (1 - 0.03 * math.log2(256 / 32)),
                    "trunk_gpu_hours": 3 * f * ds[-1] * 0.8 / (0.2 * 2.5e15) / 3600, "branches": branches})
    if experts:
        for width in (768, 1280):
            layers, n, f = SHAPES[width]
            for e in (32, 64, 128, 512):  # 256 is the ladder's baseline
                ds = [d for d in branch_horizons(n) if 10 <= d / n <= 100]
                lr = true_lr(width, math.sqrt(ds[0] * ds[-1]))
                branches = []
                for d in ds:
                    pen = LR_TRUTH["k"] * (math.log(lr) - math.log(true_lr(width, d))) ** 2
                    effect = EXPERT_SLOPE * math.log2(e / 256)
                    branches.append({"branch_tokens": d, "val_bpb": true_loss(n, d) + pen + effect + rng.normal(0, noise)})
                trunks.append({
                    "study": "experts", "run_id": f"w{width}_E{e}", "arch": "kda_final_relsfg", "width": width,
                    "layers": layers, "num_experts": e, "top_k": 8, "expert_dim": width // 4,
                    "shared_expert_dim": width // 4, "params_active_nonembed": n, "params_total": n * e / 12,
                    "fwd_flops_per_token_nonembed": f, "batch_tokens": 2 ** 19, "matrix_lr": lr, "seed": 0,
                    "tokens_per_sec": 1e5 * (1 - 0.03 * math.log2(e / 32)), "wall_clock_s": 3600.0, "gpu_count": 1,
                    "branches": branches})
    return trunks


def write(directory, trunks):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for t in trunks:
        (directory / f"{t['study']}_{t['run_id']}.json").write_text(json.dumps(t, indent=1))
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out")
    parser.add_argument("--noise", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    trunks = make_records(noise=args.noise, seed=args.seed)
    write(args.out, trunks)
    print(f"wrote {len(trunks)} trunks to {args.out}")


if __name__ == "__main__":
    main()
