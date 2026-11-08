"""``prepare_long.py derive`` with buffered writes (P23): same selection, names and sidecars.

    python -I derive_fast.py --root R --out arxiv_dedup --source arxiv --min-tokens 1 --workers 3 --scratch S

prepare_long's ``derive_shard`` writes every kept run with its own ``tofile`` straight to NFS; when a
source stores documents twice back to back (arxiv, pdfs), runs are single documents and the job crawls
(a few MB per 20 min). Here kept runs are gathered into 256 MB buffers, written to local scratch and the
shard is copied to ``<root>/<out>/<part>/`` once (then the sidecar, so it only counts when complete).
Document selection is prepare_long's own ``long_documents`` (imported from the snapshot next to us).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_long as PL  # noqa: E402
from tokenize_range import _copy  # noqa: E402

BUFFER = 1 << 26  # tokens (256 MB)


def derive_shard(task: dict) -> dict:
    out = Path(task["out"])
    if out.with_suffix(".json").exists():
        return json.loads(out.with_suffix(".json").read_text())
    tokens = np.memmap(task["path"], dtype=PL.DTYPE, mode="r")
    keep, duplicates = PL.long_documents(tokens, task["min_tokens"])
    runs: list[list[int]] = []
    for start, end in keep:
        if runs and runs[-1][1] == start:
            runs[-1][1] = end
        else:
            runs.append([start, end])
    local = Path(task["scratch"]) / out.name
    local.parent.mkdir(parents=True, exist_ok=True)
    total, pending, size = 0, [], 0
    with open(local, "wb") as handle:
        for start, end in runs:
            pending.append(tokens[start:end])
            size += end - start
            if size >= BUFFER:
                np.concatenate(pending).tofile(handle)
                total, pending, size = total + size, [], 0
        if pending:
            np.concatenate(pending).tofile(handle)
            total += size
    del tokens
    out.parent.mkdir(parents=True, exist_ok=True)
    staged = out.with_name(f".{out.name}.tmp")
    _copy(local, staged)
    local.unlink()
    staged.replace(out)
    meta = {"source_file": task["path"], "min_tokens": task["min_tokens"], "documents": len(keep),
            "dropped_duplicates": duplicates, "tokens": int(total), "tokenizer": PL.TOKENIZER, "eos_id": PL.EOS_ID,
            "finished": time.time()}
    PL.write_sidecar(out, meta)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--parts", default="mid1-000")
    ap.add_argument("--part", default="part-000")
    ap.add_argument("--min-tokens", type=int, default=1)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--scratch", required=True)
    args = ap.parse_args()
    root = Path(args.root)
    tasks = []
    for part in args.parts.split(","):
        for p in sorted((root / args.source / part).glob("*.bin")):
            if p.with_suffix(".json").exists():
                tasks.append(dict(path=str(p), out=str(root / args.out / args.part / f"{args.source}-{part}-{p.stem}.bin"),
                                  min_tokens=args.min_tokens, scratch=os.path.abspath(args.scratch)))
    src_tokens = sum(json.loads(Path(t["path"]).with_suffix(".json").read_text())["tokens"] for t in tasks)
    with ProcessPoolExecutor(args.workers) as pool:
        metas = []
        for meta in pool.map(derive_shard, tasks):
            metas.append(meta)
            print(json.dumps({k: meta[k] for k in ("source_file", "tokens", "documents", "dropped_duplicates")}),
                  flush=True)
    kept = sum(m["tokens"] for m in metas)
    print(f"{args.source} -> {args.out}: {len(metas)} shards, {src_tokens / 1e9:.3f}B -> {kept / 1e9:.3f}B tokens "
          f"({sum(m['dropped_duplicates'] for m in metas)} duplicate documents dropped)", flush=True)


if __name__ == "__main__":
    main()
