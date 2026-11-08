#!/usr/bin/env python3
"""Top-k for ctx256k from the long-context eval of a ctx32k checkpoint at the default k and at k=1024
(docs/pretrain/stage2.md): 1024 if its mean accuracy over every task at >= 128k beats the default by
more than ``--margin`` (2 points), else the default. Pure standard library (login node python3).

    python3 topk_pick.py --default <out>/results.json --candidate <out-k1024>/results.json [--k 1024]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def long_accuracy(results: dict, min_length: int = 131_072) -> float | None:
    values = [cell["accuracy"] for by_length in results["summary"]["accuracy"].values()
              for length, cell in by_length.items() if int(length) >= min_length]
    return sum(values) / len(values) if values else None


def pick(default: dict, candidate: dict, k: int, fallback: int, margin: float) -> tuple[int, str]:
    a, b = long_accuracy(default), long_accuracy(candidate)
    if a is None or b is None:
        return fallback, f"no >= 128k results (default {a}, k={k} {b}); keep {fallback}"
    choice = k if b - a > margin else fallback
    return choice, f"mean accuracy >= 128k: default {a:.4f}, k={k} {b:.4f} -> {choice}"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--default", required=True)
    p.add_argument("--candidate", required=True)
    p.add_argument("--k", type=int, default=1024)
    p.add_argument("--fallback", type=int, default=256)
    p.add_argument("--margin", type=float, default=0.02)
    args = p.parse_args(argv)
    choice, why = pick(json.loads(Path(args.default).read_text()), json.loads(Path(args.candidate).read_text()),
                       args.k, args.fallback, args.margin)
    print(why, file=sys.stderr)
    print(choice)


if __name__ == "__main__":
    main()
