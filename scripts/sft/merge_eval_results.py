"""Merge sharded eval-suite runs that share one --out (one task per job): rebuild results.json / results.md from
<out>/tasks/*.json with the suite's own writer (scripts/eval/posttrain/runner.write_results). Each shard rewrote
results.json with only its own tasks; the per-task files are complete.

    python scripts/sft/merge_eval_results.py --out OUT [--out OUT2 ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "eval"))


def merge(out: Path):
    from posttrain import runner
    from posttrain.tasks import DEFAULT_TASKS

    header = json.loads((out / "results.json").read_text()) if (out / "results.json").exists() else {}
    order = list(DEFAULT_TASKS.get(header.get("mode", "chat"), []))
    files = sorted((out / "tasks").glob("*.json"), key=lambda p: (
        order.index(p.stem.split("__")[0]) if p.stem.split("__")[0] in order else 99, p.stem))
    tasks = {p.stem: json.loads(p.read_text()) for p in files}
    results = {k: v for k, v in header.items() if k != "tasks"} | {"tasks": tasks, "merged_from_shards": True}
    runner.write_results(out, results)
    print(f"{out}: merged {len(tasks)} task settings: {', '.join(tasks)}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", action="append", required=True)
    args = ap.parse_args(argv)
    for out in args.out:
        merge(Path(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
