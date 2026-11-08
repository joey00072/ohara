"""Tokens per Dolmino subset (top-level directory under data/): tokenized shards and the whole file list.

    python -I dolmino_subsets.py --root DATA/tokens
"""
import argparse
import collections
import json
import re
from pathlib import Path


def subset(path):
    name = path.split("/")[1] if path.startswith("data/") else path.split("/")[0]
    return re.sub(r"^ingredient\d-", "", name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    args = ap.parse_args()
    root = Path(args.root)
    for src in ("dolmino", "dolmino_i2"):
        files = json.loads((root / src / "files.json").read_text())
        size = collections.Counter()
        nfiles = collections.Counter()
        for f in files:
            size[subset(f["path"])] += f["size"]
            nfiles[subset(f["path"])] += 1
        tok = collections.Counter()
        byt = collections.Counter()
        docs = collections.Counter()
        for sc in (root / src / "mid1-000").glob("[0-9]*.json"):
            m = json.loads(sc.read_text())
            k = subset(m["source_file"])
            tok[k] += m["tokens"]
            byt[k] += m["file_bytes"]
            docs[k] += m["documents"]
        print(f"== {src}: {len(files)} files, {sum(size.values()) / 1e9:.1f} GB; mid1-000 {sum(tok.values()) / 1e9:.2f}B")
        print(f"{'subset':60s} {'files':>6s} {'GB':>7s} {'mid1_tok':>9s} {'tok/B':>6s} {'est_total':>9s} {'tok/doc':>8s}")
        for k in sorted(size, key=lambda k: -size[k]):
            r = tok[k] / byt[k] if byt[k] else 0
            print(f"{k:60s} {nfiles[k]:6d} {size[k] / 1e9:7.2f} {tok[k] / 1e9:8.2f}B {r:6.3f} "
                  f"{size[k] * r / 1e9:8.2f}B {tok[k] / max(docs[k], 1):8.0f}")


if __name__ == "__main__":
    main()
