"""Step plan of the two chained SFT runs (S1 32k rows -> S2 128k rows) on one global LR schedule.

    python scripts/sft/runs/plan_steps.py --s1 sft-prep/s1.json --s2 sft-prep/s2.json > runs/sft-chain/plan.env
    python scripts/sft/runs/plan_steps.py --s1-tokens 13.6e9 --s2-tokens 2.4e9          # no manifests yet

Token budget of a stage, first match: ``--sN-tokens``; the manifest's top-level ``budget_tokens`` /
``stage_tokens`` (scripts/sft/prep.py manifest) / ``tokens``; else every window of every source once (``MixtureBatches`` windows x row length, i.e.
one pass over the packed rows). Without either, the recipe's 16B token-passes split 85 / 15.

The global schedule counts steps of S1's batch (``--s1-rows`` x 32k tokens): S1 is global steps
[0, S1_STEPS), S2 continues at ``step_offset = S1_STEPS`` and each of its steps advances
S2_BATCH / S1_BATCH global steps. Warmup (150) and the linear decay over the last 30% are global, so
the decay starts inside S1 (~70%) and S2 (the last ~15%) decays to 0. Prints shell assignments
(sourced by scripts/sft/runs/*/launch_command.sh).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

S1_LEN, S2_LEN = 32_768, 131_072
TOTAL, S1_SHARE = 16e9, 0.85


def budget(manifest: Path | None, row_len: int, override: float | None) -> tuple[float | None, str]:
    if override:
        return float(override), "override"
    if manifest is None or not Path(manifest).exists():
        return None, "missing"
    values = json.loads(Path(manifest).read_text())
    for key in ("budget_tokens", "stage_tokens", "tokens"):  # prep.py manifest writes stage_tokens
        if values.get(key):
            return float(values[key]), f"manifest {key}"
    from ohara.pretrain.data import MixtureBatches

    loader = MixtureBatches(str(manifest), row_len, 1, 0, 1, prefetch=0)
    return float(sum(s.windows for s in loader.sources) * row_len), "windows"


def plan(s1_tokens, s2_tokens, s1_rows=72, s2_rows=16, warmup=150, decay_fraction=0.3, s2_saves=4):
    s1_batch, s2_batch = s1_rows * S1_LEN, s2_rows * S2_LEN
    s1_steps = max(1, round(s1_tokens / s1_batch))
    s2_steps = max(1, round(s2_tokens / s2_batch))
    global_steps = s1_steps + round(s2_steps * s2_batch / s1_batch)
    decay_start = global_steps - round(decay_fraction * global_steps)
    return {
        "S1_ROWS": s1_rows, "S1_LEN": S1_LEN, "S1_BATCH": s1_batch, "S1_STEPS": s1_steps,
        "S1_TOKENS": s1_steps * s1_batch,
        "S2_ROWS": s2_rows, "S2_LEN": S2_LEN, "S2_BATCH": s2_batch, "S2_STEPS": s2_steps,
        "S2_TOKENS": s2_steps * s2_batch,
        "GLOBAL_STEPS": global_steps, "GLOBAL_STEP_TOKENS": s1_batch, "S2_OFFSET": s1_steps,
        "WARMUP": warmup, "DECAY_FRACTION": decay_fraction,
        "DECAY_START": decay_start,  # global step = S1 local step (S1 starts at 0)
        # S2 weights checkpoints: s2_saves evenly spaced, the last one the final step (~250 global steps apart).
        "S2_EVERY": max(1, math.ceil(s2_steps / s2_saves)),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--s1", type=Path)
    parser.add_argument("--s2", type=Path)
    parser.add_argument("--s1-tokens", type=float)
    parser.add_argument("--s2-tokens", type=float)
    parser.add_argument("--s1-rows", type=int, default=72, help="32k rows per S1 step (72 = 2.36M tokens)")
    parser.add_argument("--s2-rows", type=int, default=16, help="128k rows per S2 step (cp=1: one per GPU)")
    parser.add_argument("--warmup", type=int, default=150)
    parser.add_argument("--decay-fraction", type=float, default=0.3)
    args = parser.parse_args(argv)
    s1, how1 = budget(args.s1, S1_LEN, args.s1_tokens)
    s2, how2 = budget(args.s2, S2_LEN, args.s2_tokens)
    if s1 is None:
        s1, how1 = TOTAL * S1_SHARE, "recipe default"
    if s2 is None:
        s2, how2 = s1 * (1 - S1_SHARE) / S1_SHARE, "recipe share of S1"
    values = plan(s1, s2, args.s1_rows, args.s2_rows, args.warmup, args.decay_fraction)
    print(f"# S1 budget {s1:.4g} tokens ({how1}), S2 {s2:.4g} ({how2}); decay starts at global step "
          f"{values['DECAY_START']} of {values['GLOBAL_STEPS']} "
          f"({values['DECAY_START'] / values['GLOBAL_STEPS']:.1%}); S2 starts at "
          f"{values['S2_OFFSET'] / values['GLOBAL_STEPS']:.1%}")
    for key, value in values.items():
        print(f"{key}={value}")


if __name__ == "__main__":
    main()
