"""The run matrix of docs/scaling/plan.md: shapes, branch horizons, coverage and GPU-hours.

    uv run python scripts/scaling_v2/plan_matrix.py [--mfu-today 0.096] [--mfu-target 0.20] [--json out.json]

Every number in plan.md's tables comes from this script (meta-device shapes from shapes.py, so it
needs torch but no GPU). GPU-hours count the training FLOPs the hardware actually executes:
3 x (forward non-embedding + 2 x width x vocab LM head) per token, at a given MFU of 2.5 PFLOPS
dense BF16 per GB300. A WSD trunk with branches at D_1 < ... < D_m (each branch a 20% 1-sqrt decay
from 0.8 D_i) costs 0.8 D_m + 0.2 sum(D_i) tokens.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shapes import QWEN3_VOCAB, build_config, stats  # noqa: E402

PEAK = 2.5e15
DATA_TOKENS = 25e9  # stage-1 sample (data agent); keep the last branch <= 24B, never repeat
MAX_BRANCH = 24e9
GRID = [0.25e9 * 2 ** i for i in range(7)] + [24e9]  # 0.25 .. 16B, then 24B
LADDER = {512: 6, 768: 8, 1024: 10, 1280: 14, 1536: 16, 1792: 18, 2048: 20, 2560: 26}
BUDGETS = [1e18, 3e18, 1e19, 3e19, 1e20]
# W7 LR law (Moonlight units, final_v2, FineWeb-Edu/gpt-neo); the stage-A sweep re-measures it.
W7 = {"c": 9.4e-3, "width": -0.35, "tokens": -0.16}


def w7_lr(width, tokens):
    return W7["c"] * (width / 768) ** W7["width"] * (tokens / 1e9) ** W7["tokens"]


def batch_for(width):
    return 2 ** 19 if width <= 1536 else 2 ** 20


def gpus_for(row):
    # bf16 weights + fp32 master + fp32 grads + one fp32 Muon/Adam moment (+1 for Adam tables): ~16 B/param
    need = row["params_total"] * 16 / 1e9 * 1.3 + 40  # GB, +30% and activations
    for g in (1, 2, 4, 8, 16):
        if need / g < 250:
            return g
    return 32


def ladder_branches(n, f):
    """Branches with 2 <= D/N <= 300 and 1e17 <= C <= 2e20, on the 2x grid."""
    out = []
    for d in GRID:
        c = 3 * f * d
        if 2 <= d / n <= 300 and 1e17 <= c <= 2e20 and d <= MAX_BRANCH:
            out.append(d)
    return out


def trunk_tokens(branches):
    return 0.8 * max(branches) + 0.2 * sum(branches)


def hours(tokens, row, mfu):
    train = 3 * (row["fwd_flops_per_token_nonembed"] + 2 * row["width"] * QWEN3_VOCAB)
    return tokens * train / (mfu * PEAK) / 3600


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mfu-today", type=float, default=0.096,
                        help="measured: kda_final_relsfg d12/w768 183k tok/s at 4k = 9.6%% incl. LM head")
    parser.add_argument("--mfu-target", type=float, default=0.20)
    parser.add_argument("--json")
    args = parser.parse_args()
    mfus = (args.mfu_today, args.mfu_target)
    shapes = {w: stats(build_config(w, layers)) for w, layers in LADDER.items()}
    md = ["## Shapes (kda_final_relsfg, Qwen3 vocab, 4k context)\n",
          "| width | layers | heads | layout | N active non-emb | total non-emb | total (all) | n-gram tables | "
          "fwd GFLOP/tok non-emb | attention share | C/(N D) | train GFLOP/tok incl. head | GPUs (memory) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for w, r in shapes.items():
        r["gpus"] = gpus_for(r)
        train = 3 * (r["fwd_flops_per_token_nonembed"] + 2 * w * QWEN3_VOCAB)
        md.append(f"| {w} | {r['layers']} | {r['heads']} | `{r['layout']}` | {r['params_active_nonembed'] / 1e6:.1f}M | "
                  f"{r['params_total_nonembed'] / 1e9:.2f}B | {r['params_total'] / 1e9:.2f}B | "
                  f"{r['params_ngram_tables'] / 1e9:.2f}B | {r['fwd_flops_per_token_nonembed'] / 1e9:.3f} | "
                  f"{r['attention_flop_fraction']:.0%} | {3 * r['fwd_flops_per_token_nonembed'] / r['params_active_nonembed']:.1f} | "
                  f"{train / 1e9:.2f} | {r['gpus']} |")
    # coverage: for each budget, which widths land inside the data and their D/N
    md += ["\n## Isoflop coverage (D = C / 3F; '-' = needs more than 24B tokens or D/N < 1)\n",
           "| C | " + " | ".join(f"w{w}" for w in shapes) + " |", "|---|" + "---|" * len(shapes)]
    for c in BUDGETS + [3e20]:
        cells = []
        for r in shapes.values():
            d = c / (3 * r["fwd_flops_per_token_nonembed"])
            ratio = d / r["params_active_nonembed"]
            cells.append(f"{d / 1e9:.1f}B ({ratio:.0f})" if d <= MAX_BRANCH and ratio >= 1 else "-")
        md.append(f"| {c:.0e} | " + " | ".join(cells) + " |")
    # ladder
    md += ["\n## Stage B ladder: 3 LR trunks per width at lr*(w, D_mid) x {2^-1/2, 1, 2^1/2}\n",
           "| width | batch | branches (B tokens) | D/N range | C range | trunk tokens | LR trunks | "
           f"GPU-h @ {mfus[0]:.0%} | GPU-h @ {mfus[1]:.0%} |", "|---|---|---|---|---|---|---|---|---|"]
    totals = {"ladder": [0.0, 0.0, 0]}
    plan = {"shapes": shapes, "ladder": {}}
    for w, r in shapes.items():
        n, f = r["params_active_nonembed"], r["fwd_flops_per_token_nonembed"]
        br = ladder_branches(n, f)
        if not br:
            continue
        toks = trunk_tokens(br)
        trunks = 3
        h = [trunks * hours(toks, r, m) for m in mfus]
        totals["ladder"][0] += h[0]
        totals["ladder"][1] += h[1]
        totals["ladder"][2] += trunks
        d_mid = math.sqrt(br[0] * br[-1])
        plan["ladder"][w] = {"branches": br, "trunk_tokens": toks, "lr_center": w7_lr(w, d_mid), "batch": batch_for(w)}
        md.append(f"| {w} | {batch_for(w) / 2 ** 20:.1f}M | {', '.join(f'{d / 1e9:g}' for d in br)} | "
                  f"{br[0] / n:.0f}-{br[-1] / n:.0f} | {3 * f * br[0]:.1e}-{3 * f * br[-1]:.1e} | {toks / 1e9:.1f}B | "
                  f"{trunks} (center {w7_lr(w, d_mid):.2e}) | {h[0]:.0f} | {h[1]:.0f} |")
    md.append(f"| **total** | | | | | | {totals['ladder'][2]} | **{totals['ladder'][0]:.0f}** | **{totals['ladder'][1]:.0f}** |")

    # stage A: wide LR sweep + batch + noise
    def study(name, items):
        rows = ["| run group | trunks | branches | trunk tokens | GPU-h today | GPU-h target |", "|---|---|---|---|---|---|"]
        tot = [0.0, 0.0, 0]
        for label, w, br, k in items:
            r = shapes[w]
            toks = trunk_tokens(br)
            h = [k * hours(toks, r, m) for m in mfus]
            tot = [tot[0] + h[0], tot[1] + h[1], tot[2] + k]
            rows.append(f"| {label} | {k} | {', '.join(f'{d / 1e9:g}' for d in br)}B | {toks / 1e9:.1f}B | {h[0]:.0f} | {h[1]:.0f} |")
        rows.append(f"| **total** | {tot[2]} | | | **{tot[0]:.0f}** | **{tot[1]:.0f}** |")
        totals[name] = tot
        return rows

    md += ["\n## Stage A: LR sweep (7 LRs at sqrt(2) spacing), batch study, seed noise\n"]
    md += study("stage_a", [
        ("LR w768 (0.5M batch), 7 LRs", 768, [0.25e9, 0.5e9, 1e9, 2e9, 4e9], 7),
        ("LR w1280 (0.5M), 7 LRs", 1280, [0.5e9, 1e9, 2e9, 4e9, 8e9], 7),
        ("LR w2048 (1M), 7 LRs", 2048, [2e9, 4e9, 8e9], 7),
        ("batch w1280: 0.25/1/2/4M x 3 LRs", 1280, [0.5e9, 1e9, 2e9, 4e9, 8e9], 12),
        ("seeds: w768 + w1280 center LR x 2 extra seeds", 768, [0.25e9, 0.5e9, 1e9, 2e9, 4e9], 2),
        ("", 1280, [0.5e9, 1e9, 2e9, 4e9, 8e9], 2),
    ])
    # expert sweep
    md += ["\n## Stage C: expert sweep (one LR from the law unless noted)\n"]
    md += study("stage_c", [
        ("w768 sparsity E in {32,64,128,512,1024}, k=8, ed=w/4", 768, [0.5e9, 1e9, 2e9, 4e9], 5),
        ("w768 granularity (64,2,w) (128,4,w/2) (512,16,w/8)", 768, [0.5e9, 1e9, 2e9, 4e9], 3),
        ("w768 shared w/2, w", 768, [0.5e9, 1e9, 2e9, 4e9], 2),
        ("w768 LR check E32/E512 x {2^-1/2, 2^1/2}", 768, [0.5e9, 1e9, 2e9, 4e9], 4),
        ("w1280 sparsity E in {32,64,128,512}", 1280, [2e9, 4e9, 8e9, 16e9], 4),
        ("w1280 granularity, 3 configs", 1280, [2e9, 4e9, 8e9, 16e9], 3),
        ("w1280 shared w/2, w", 1280, [2e9, 4e9, 8e9, 16e9], 2),
        ("w1792 confirmation: 2 finalists", 1792, [4e9, 8e9, 16e9], 2),
    ])
    grand = [sum(v[i] for v in totals.values()) for i in (0, 1)]
    md.append(f"\n**All studies: {grand[0]:.0f} GPU-h at {mfus[0]:.1%} MFU, {grand[1]:.0f} GPU-h at {mfus[1]:.0%} MFU** "
              f"({grand[0] / 72:.0f} h / {grand[1] / 72:.0f} h of 72 GB300 if perfectly packed).")
    # target run
    md += ["\n## Target: next stage-1 run on 72 GB300\n", "| C | hours on 72 GPUs @ today | @ 20% |", "|---|---|---|"]
    for c in (1e21, 2e21, 3e21):
        md.append(f"| {c:.0e} | {c * 1.25 / (72 * mfus[0] * PEAK) / 3600:.0f} h | {c * 1.25 / (72 * mfus[1] * PEAK) / 3600:.0f} h |")
    md.append("(x1.25 for the LM head and evals at a ~2.5B-active shape; C is non-embedding.)")
    text = "\n".join(md)
    print(text)
    if args.json:
        Path(args.json).write_text(json.dumps({"plan": plan, "totals": totals}, indent=1, default=float))


if __name__ == "__main__":
    main()
