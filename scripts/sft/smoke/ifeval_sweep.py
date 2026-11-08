"""IFEval decode sweep (coordinator, Nov 8; INCIDENTS S23): the eval suite's IFEval task with an overridden decode.

    python scripts/sft/smoke/ifeval_sweep.py --temp-off 0.7 --top-p-off 0.8 --temp-think 0.6 --top-p-think 0.95 \
        [--presence 1.0] [--repetition 1.1] [--loop-guard] -- --ckpt C --devices cuda:0,... --out O --seed S

Everything after ``--`` goes to ``scripts/eval/run_suite.py run`` (``--mode chat --tier lite --tasks ifeval
--reasoning off,medium`` are added). The suite's IFEval variants keep their efforts and token caps; only
temperature / top_p change (``off`` uses the off pair, every thinking effort the think pair). Penalties and the loop
guard are ``ohara.serve.Engine`` defaults set through ``OHARA_SERVE_*`` env before the data-parallel workers spawn.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--temp-off", type=float, default=0.0)
    ap.add_argument("--top-p-off", type=float, default=1.0)
    ap.add_argument("--temp-think", type=float, default=0.0)
    ap.add_argument("--top-p-think", type=float, default=1.0)
    ap.add_argument("--presence", type=float, default=0.0)
    ap.add_argument("--repetition", type=float, default=1.0)
    ap.add_argument("--loop-guard", action="store_true")
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    args = ap.parse_args(argv)
    rest = args.rest[1:] if args.rest[:1] == ["--"] else args.rest
    os.environ["OHARA_SERVE_PRESENCE_PENALTY"] = str(args.presence)
    os.environ["OHARA_SERVE_REPETITION_PENALTY"] = str(args.repetition)
    os.environ["OHARA_SERVE_LOOP_GUARD"] = "1" if args.loop_guard else "0"

    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root / "scripts" / "eval"))
    import run_suite  # sets sys.path for ``posttrain`` and this checkout's ``ohara``

    from posttrain import tasks

    original = tasks.IFEvalTask.variants

    def variants(self, ctx, efforts, extras, budgets):
        out = []
        for v in original(self, ctx, efforts, extras, budgets):
            think = v.reasoning not in (None, "off")
            out.append(dataclasses.replace(v, temperature=args.temp_think if think else args.temp_off,
                                           top_p=args.top_p_think if think else args.top_p_off))
        return out

    tasks.IFEvalTask.variants = variants
    print(f"decode: off T={args.temp_off} top_p={args.top_p_off}; think T={args.temp_think} top_p={args.top_p_think}; "
          f"presence {args.presence}, repetition {args.repetition}, loop guard {args.loop_guard}", flush=True)
    return run_suite.main(["run", "--mode", "chat", "--tier", "lite", "--tasks", "ifeval", "--reasoning", "off,medium",
                           *rest])


if __name__ == "__main__":
    sys.exit(main())
