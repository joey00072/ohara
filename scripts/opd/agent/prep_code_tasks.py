"""CodeContests (``deepmind/code_contests``, CC-BY-4.0) -> CodeExecTask JSONL, streamed (CPU only).

    python scripts/opd/agent/prep_code_tasks.py --split train --out code_tasks.jsonl --limit 5000
    python scripts/opd/agent/prep_code_tasks.py --split valid --out cc_valid.jsonl --validate

Row: ``{id, prompt, tests: [{input, output}], public_tests, time_limit, difficulty, cf_rating,
source, license}`` (+ ``reference``, the passing Python solution, and ``validation`` timings with
``--validate``). ``prompt`` is the problem statement (it carries the examples); ``tests`` are
the hidden ones: private tests first, then generated ones, deduplicated and capped at
``--max-tests`` (generated tests are mutated inputs with outputs from correct solutions).
Problems with file I/O, no hidden tests or oversized tests are skipped; ``time_limit`` is the
problem's limit x ``--time-scale`` (Python is slow), clamped to [2, 20] s.

``--validate`` runs a Python 3 reference solution (when the problem has one) through the
same grader (``ohara.opd.agent.tasks.CodeExecTask``) and keeps the problem only if it passes every
hidden test, so each kept problem is solvable in Python within the time limit. Needs ``python3``
and works without ``unshare`` (falls back to no network isolation, with a warning).

Sharding: ``--shard i --num-shards n`` splits the parquet shards of the split (``IterableDataset.shard``),
so array jobs can validate in parallel; ``--merge`` concatenates the shard outputs. Decontamination:
problems whose normalized title (``1548_A. Web of Lies`` -> ``web of lies``) matches a title of the
``--exclude-splits`` (default ``valid,test``) or of ``--exclude-titles`` files (JSONL with
``question_title`` / ``name``, e.g. our LiveCodeBench eval file) are dropped (``eval_title``).
Up to ``--max-refs`` Python 3 references are tried (the first ones are often too slow).

Why CodeContests: stdin/stdout tests for every problem, many hidden tests, permissive license.
TACO (Apache-2.0) mixes stdin and call-based (``fn_name``) tests and would need a second runner.
Streams from the Hub (``streaming=True``); set ``HF_HOME`` to big scratch, the parquet shards of
``solutions`` are large.
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ohara.opd.agent.tasks import CodeExecTask  # noqa: E402

PYTHON3 = 3  # code_contests Solution.language enum
SOURCES = {0: "unknown", 1: "codechef", 2: "codeforces", 3: "hackerearth", 4: "codejam", 5: "atcoder", 6: "aizu"}


def norm_title(name: str) -> str:
    """``1548_A. Web of Lies`` / ``p00123 Web of lies`` -> ``web of lies``."""
    name = re.sub(r"^\s*\d+_[A-Z]\d?\.\s*", "", name or "")
    return " ".join(re.sub(r"[^0-9a-z]+", " ", name.lower()).split())


def eval_titles(args) -> set[str]:
    from datasets import load_dataset
    titles: set[str] = set()
    for split in [s for s in (args.exclude_splits or "").split(",") if s]:
        try:
            ds = load_dataset(args.dataset, split=split, streaming=True, columns=["name"])
        except (TypeError, ValueError):
            ds = load_dataset(args.dataset, split=split, streaming=True)
        titles |= {norm_title(r["name"]) for r in ds}
    for path in args.exclude_titles or []:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line.startswith("{"):
                    r = json.loads(line)
                    line = r.get("question_title") or r.get("name") or r.get("title") or ""
                titles.add(norm_title(line))
    titles.discard("")
    return titles


def convert(row: dict, split: str, args) -> tuple[dict | None, str]:
    """``(record, "")`` or ``(None, skip reason)``."""
    if norm_title(row["name"]) in args.eval_titles:
        return None, "eval_title"
    if row.get("input_file") or row.get("output_file"):
        return None, "file_io"
    tests, seen = [], set()
    for key in ("private_tests", "generated_tests"):
        t = row.get(key) or {}
        for i, o in zip(t.get("input") or [], t.get("output") or []):
            if i in seen or len(i) + len(o) > args.max_test_chars:
                continue
            seen.add(i)
            tests.append({"input": i, "output": o})
    if len(tests) < args.min_tests:
        return None, "few_tests"
    pub = row.get("public_tests") or {}
    tl = row.get("time_limit") or {}
    seconds = (tl.get("seconds") or 0) + (tl.get("nanos") or 0) / 1e9 if isinstance(tl, dict) else 0
    sols = row.get("solutions") or {}
    py = [s for lang, s in zip(sols.get("language") or [], sols.get("solution") or []) if lang == PYTHON3]
    rec = {"id": f"code_contests/{split}/{row['name']}", "prompt": row["description"].strip(),
           "tests": tests[:args.max_tests],
           "public_tests": [{"input": i, "output": o} for i, o in zip(pub.get("input") or [], pub.get("output") or [])],
           "time_limit": round(min(20.0, max(2.0, (seconds or 2.0) * args.time_scale)), 2),
           "difficulty": row.get("difficulty"), "cf_rating": row.get("cf_rating"),
           "source": SOURCES.get(row.get("source"), str(row.get("source"))), "license": "cc-by-4.0"}
    if args.validate:
        if not py:
            return None, "no_python_reference"
        rec["_references"] = py[:args.max_refs]
    return rec, ""


async def validate_one(rec: dict, args) -> tuple[dict, str]:
    """Keep ``rec`` if one of its Python references passes every hidden test (all-or-nothing)."""
    scratch = Path(args.scratch) if args.scratch else None
    task = CodeExecTask(rec["id"], rec["prompt"], rec["tests"], time_limit=rec["time_limit"], reward="all")
    refs = rec.pop("_references")
    t0 = time.monotonic()
    for k, code in enumerate(refs):
        sb = await task.setup(scratch)
        try:
            t = time.monotonic()
            reward, info = await task.grade(sb, {"code": code})
        finally:
            sb.cleanup()
        if reward == 1.0:
            rec["reference"] = code  # never shown to the agent (tasks.jsonl is outside its sandbox)
            rec["validation"] = {"ref_index": k, "grade_s": round(time.monotonic() - t, 2),
                                 "total_s": round(time.monotonic() - t0, 2)}
            return rec, ""
    return rec, "reference_fails"


async def run(ds, args, out) -> tuple[int, Counter]:
    """Stream rows (in a thread), validate up to ``--jobs`` problems at once, write kept ones."""
    reasons, kept, t0, pending = Counter(), 0, time.time(), set()
    it = iter(ds)

    def take(done):
        nonlocal kept
        for fut in done:
            rec, why = fut.result()
            if why:
                reasons[why] += 1
            elif args.limit is None or kept < args.limit:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                kept += 1

    n = 0
    while args.limit is None or kept < args.limit:
        row = await asyncio.to_thread(next, it, None)
        if row is None:
            break
        n += 1
        rec, why = convert(row, args.split, args)
        if rec is None:
            reasons[why] += 1
        elif not args.validate:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
        else:
            pending.add(asyncio.ensure_future(validate_one(rec, args)))
            while len(pending) >= args.jobs:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                take(done)
        if n % 200 == 0:
            print(f"{n} rows, kept {kept}, in flight {len(pending)}, skipped {dict(reasons)} "
                  f"({time.time() - t0:.0f} s)", flush=True)
    if pending:
        done, _ = await asyncio.wait(pending)
        take(done)
    return kept, reasons


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="deepmind/code_contests")
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="stop after this many kept problems")
    ap.add_argument("--min-tests", type=int, default=5)
    ap.add_argument("--max-tests", type=int, default=50)
    ap.add_argument("--max-test-chars", type=int, default=200_000)
    ap.add_argument("--time-scale", type=float, default=3.0)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--scratch", default=None, help="sandbox scratch for --validate")
    ap.add_argument("--max-refs", type=int, default=3, help="Python 3 references tried per problem")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--exclude-splits", default="valid,test", help="drop problems titled like these splits'")
    ap.add_argument("--exclude-titles", nargs="*", default=[], help="JSONL / text files of eval problem titles")
    ap.add_argument("--merge", nargs="*", default=None, help="concatenate these shard outputs into --out")
    args = ap.parse_args()

    if args.merge is not None:
        seen, n = set(), 0
        with open(args.out, "w") as out:
            for path in sorted(p for pat in args.merge for p in glob.glob(pat)):
                for line in open(path):
                    if line.strip() and (rid := json.loads(line)["id"]) not in seen:
                        seen.add(rid)
                        out.write(line if line.endswith("\n") else line + "\n")
                        n += 1
        print(json.dumps({"merged": n, "out": args.out}))
        return

    from datasets import load_dataset
    args.eval_titles = eval_titles(args)
    print(f"{len(args.eval_titles)} eval titles excluded", flush=True)
    ds = load_dataset(args.dataset, split=args.split, streaming=True)
    if args.num_shards > 1:
        ds = ds.shard(num_shards=args.num_shards, index=args.shard)
    tmp = Path(args.out + ".partial")
    with open(tmp, "w") as out:
        kept, reasons = asyncio.run(run(ds, args, out))
    tmp.rename(args.out)  # complete outputs only: a rerun of a killed shard starts over
    print(json.dumps({"kept": kept, "skipped": dict(reasons), "out": args.out}))


if __name__ == "__main__":
    main()
