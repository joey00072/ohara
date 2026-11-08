"""Post-training eval suite for Ohara-D28-A1B: one checkpoint -> results.json + results.md.

    # BASE checkpoint (after mid-training / context extension): few-shot, no chat template
    uv run python scripts/eval/run_suite.py --ckpt <step dir or export> --mode base --tier lite --out <dir>
    # CHAT checkpoint (after SFT): Qwen3 template, reasoning off + medium (full tier adds low/high
    # and forced thinking budgets 1k/4k/16k for math and code)
    uv run python scripts/eval/run_suite.py --ckpt <dir> --mode chat --tier full \\
        --devices cuda:0,cuda:1,cuda:2,cuda:3 --out <dir>
    # datasets -> offline cache (a machine with internet); eval texts for decontamination
    HF_TOKEN=... uv run python scripts/eval/run_suite.py fetch [--cache DIR]
    uv run python scripts/eval/run_suite.py dump-texts --out eval_texts.jsonl

Tasks (``--tasks``, comma list): bench (7-task in-training bench, base), mmlu_ll (MMLU 5-shot
log-lik), mmlu (chat: 0-shot generated), gsm8k, math500, aime24/25/26, humaneval (HumanEval+),
mbpp (MBPP+), lcb (LiveCodeBench window, chat), bfcl (chat), ifeval (chat). See
scripts/eval/posttrain/ for prompts, settings and graders. Cache: ``--cache`` or
``$OHARA_EVAL_POSTTRAIN_CACHE`` or ``$OHARA_AR/eval_cache/posttrain``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Make ``posttrain`` importable without letting this directory shadow HF's ``evaluate``.
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != HERE] + [str(HERE)]
# This checkout's ``ohara`` first: the cluster venv may have another copy installed.
sys.path.insert(0, str(HERE.parents[1]))

from posttrain import data  # noqa: E402


def _list(value):
    return [v.strip() for v in value.split(",") if v.strip()] if value is not None else None


def cmd_fetch(argv):
    parser = argparse.ArgumentParser(prog="run_suite.py fetch", description="Download every eval dataset.")
    parser.add_argument("--cache", default=str(data.default_cache()))
    parser.add_argument("--repos", help="comma list of HF repos (default: all)")
    args = parser.parse_args(argv)
    for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[var] = "0"
    manifest = data.fetch(args.cache, token=os.environ.get("HF_TOKEN"), repos=_list(args.repos))
    if manifest["failed"]:
        print(f"[fetch] {len(manifest['failed'])} failure(s): {json.dumps(manifest['failed'], indent=1)}")
        raise SystemExit(1)
    print(f"[fetch] done -> {args.cache}")


def cmd_dump_texts(argv):
    from posttrain.tasks import dump_texts

    parser = argparse.ArgumentParser(prog="run_suite.py dump-texts",
                                     description="Every eval item's text as jsonl {benchmark, id, text}.")
    parser.add_argument("--cache", default=str(data.default_cache()))
    parser.add_argument("--out", required=True)
    parser.add_argument("--tasks", help="comma list (default: every task)")
    args = parser.parse_args(argv)
    counts = {}
    with open(args.out, "w") as f:
        for row in dump_texts(args.cache, _list(args.tasks)):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            counts[row["benchmark"]] = counts.get(row["benchmark"], 0) + 1
    print(f"[dump-texts] {sum(counts.values())} items -> {args.out}: {counts}")


def cmd_run(argv):
    import torch

    from posttrain.runner import run_suite

    parser = argparse.ArgumentParser(prog="run_suite.py", description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", required=True, help="training step dir (DCP), torch file or exported HF folder")
    parser.add_argument("--mode", required=True, choices=("base", "chat"))
    parser.add_argument("--tier", default="lite", choices=("lite", "full"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--tasks", help="comma list (default: the mode's default list for the tier)")
    parser.add_argument("--reasoning", default="off,medium", help="chat efforts for every task (off,low,medium,high)")
    parser.add_argument("--extra-reasoning", help="extra efforts for math/code (default: full low,high; lite none)")
    parser.add_argument("--budgets", help="forced thinking budgets for math/code, with effort high "
                                          "(default: full 1024,4096,16384; lite none; '' = none)")
    parser.add_argument("--devices", default="cuda:0" if torch.cuda.is_available() else "cpu",
                        help="comma list; several = one engine process per device (data parallel)")
    parser.add_argument("--cache", default=str(data.default_cache()))
    parser.add_argument("--engine", default="auto", choices=("auto", "serve", "fallback", "hf", "echo"),
                        help="auto: transformers (hf) for non-ohara models, else ohara.serve.Engine if "
                             "importable, else the full-recompute fallback")
    parser.add_argument("--max-batch", type=int, default=64)
    parser.add_argument("--max-seq-len", type=int, default=40960)
    parser.add_argument("--workers", type=int, default=None, help="code sandbox processes (default: CPUs - 1, <= 32)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, help="debug: at most this many items per task")
    parser.add_argument("--max-new-tokens", type=int, help="debug: override every generation budget")
    parser.add_argument("--overwrite", action="store_true", help="rerun (task, setting) pairs already in --out")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args(argv)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from posttrain.sandbox import default_workers

    run_suite(ckpt=args.ckpt, mode=args.mode, tier=args.tier, out=args.out, cache=args.cache,
              tasks=_list(args.tasks), efforts=_list(args.reasoning), extras=_list(args.extra_reasoning),
              budgets=[int(b) for b in _list(args.budgets)] if args.budgets is not None else None,
              devices=_list(args.devices), engine=args.engine, max_batch=args.max_batch, max_seq_len=args.max_seq_len,
              workers=args.workers or default_workers(), seed=args.seed, limit=args.limit,
              max_new_tokens=args.max_new_tokens, overwrite=args.overwrite, fail_fast=args.fail_fast)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    commands = {"fetch": cmd_fetch, "dump-texts": cmd_dump_texts, "run": cmd_run}
    if argv and argv[0] in commands:
        return commands[argv[0]](argv[1:])
    return cmd_run(argv)


if __name__ == "__main__":
    main()
