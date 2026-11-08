"""Split Dolmino token parts into five category sources by symlinking shards (plan v2, "Data partition" rule 5).

    python -I split_dolmino.py --root DATA/tokens --out PLAN_V2/dolmino_split.json \
        --map dolmino/mid1-000=d1-000 --map dolmino_i2/mid1-000=d2-000 [--map dolmino/v2-001=d1-001]
    (item 6: d1-001 = ingredient-1 middle, qa/math/code/reason subsets only, tokenized with --path-regex)

Every shard of a source part comes from one Dolmino file; the file's subset directory (sidecar
``source_file``, ``data/ingredientN-<subset>/...``) decides its category. Each shard becomes, in
``<root>/dolmino_<category>/<new part>/``:

- ``<stem>.bin``: a symlink to the original shard (absolute path);
- ``<stem>.json``: a copy of the sidecar plus ``"symlink_of": "<source>/<part>/<stem>"``;
- ``assigned.txt`` (the stems, as prepare.py's manifest check expects) and ``CLOSED``.

Shard stems are kept, so a decontam exclusion key ``<source>/<part>/<stem>`` maps to
``dolmino_<category>/<new part>/<stem>``: the mapping is written to ``--out`` ({category: {part:
[{stem, target, tokens, source_file}]}}, plus ``"unused"`` for empty shards), merged with what is
already there. A source part must be CLOSED. Each new part is built in a temporary directory and
renamed, so it appears complete or not at all; an existing new part is left alone (idempotent).
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Subset (directory under data/, "ingredientN-" removed) -> category; plan_v2.md section 5 table.
EXACT = {
    "nemotron-synth-qa": "qa", "reddit_to_flashcards": "qa", "wiki_to_rcqa-part1": "qa",
    "wiki_to_rcqa-part2": "qa", "wiki_to_rcqa_part1": "qa", "wiki_to_rcqa_part2": "qa",
    "dolmino_1-flan": "qa", "tulu-3-sft": "qa",
    "cranemath": "math", "dolmino-math": "math", "megamatt": "math", "tinymath-mind": "math",
    "tinymath-pot": "math",
    "cranecode": "code",
    "general_reasoning_mix": "reason", "omr-rewrite-fullthoughts": "reason", "code-meta-reasoning": "reason",
    "math-meta-reasoning": "reason", "program_verifiable": "reason",
    "stem-heavy-crawl": "web",
}
PREFIX = {"stack_edu-fim_": "code", "common_crawl-high-quality_": "web", "olmocr_science_pdfs-": "web"}
CATEGORIES = ("qa", "math", "code", "reason", "web")
THREADS = 64  # NFS metadata latency bound: ~3 shards/s sequentially


def subset(path: str) -> str:
    name = path.split("/")[1] if path.startswith("data/") else path.split("/")[0]
    return re.sub(r"^ingredient\d-", "", name)


def category(path: str) -> str:
    s = subset(path)
    if s in EXACT:
        return EXACT[s]
    for prefix, cat in PREFIX.items():
        if s.startswith(prefix):
            return cat
    raise SystemExit(f"unmapped Dolmino subset {s!r} ({path}): add it to EXACT/PREFIX or to the unused list")


def split(root: Path, source: str, part: str, new: str, only=CATEGORIES) -> dict:
    src = root / source / part
    if not (src / "CLOSED").exists():
        raise SystemExit(f"{src} is not CLOSED")
    groups: dict = collections.defaultdict(list)
    unused = []

    def load(sidecar):
        if not sidecar.with_suffix(".bin").exists():
            return sidecar.stem, None
        return sidecar.stem, json.loads(sidecar.read_text())

    with ThreadPoolExecutor(THREADS) as pool:
        loaded = list(pool.map(load, sorted(src.glob("[0-9]*.json"))))
    for stem, meta in loaded:
        if meta is None:
            continue
        entry = {"stem": stem, "target": f"{source}/{part}/{stem}", "tokens": meta["tokens"],
                 "source_file": meta["source_file"]}
        if meta["tokens"] == 0:
            unused.append({**entry, "reason": "empty shard (0 tokens)"})
            continue
        groups[category(meta["source_file"])].append((entry, meta))
    for cat in only:
        out = root / f"dolmino_{cat}" / new
        if not groups.get(cat):  # e.g. web in d1-001 (that part's regex left web out): no empty part
            continue
        if (out / "CLOSED").exists():
            have = sorted(p.stem for p in out.glob("*.json"))
            want = sorted(e["stem"] for e, _ in groups.get(cat, []))
            if have != want:
                raise SystemExit(f"{out} exists with {len(have)} shards, expected {len(want)}")
            print(f"{out} already built ({len(have)} shards)")
            continue
        tmp = out.with_name(f".{new}.tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)

        def link(item, tmp=tmp):
            entry, meta = item
            os.symlink(str((src / f"{entry['stem']}.bin").absolute()), tmp / f"{entry['stem']}.bin")
            (tmp / f"{entry['stem']}.json").write_text(json.dumps({**meta, "symlink_of": entry["target"]}))

        with ThreadPoolExecutor(THREADS) as pool:
            list(pool.map(link, groups.get(cat, [])))
        (tmp / "assigned.txt").write_text("".join(f"{int(e['stem'])}\n" for e, _ in groups.get(cat, [])))
        (tmp / "CLOSED").touch()
        tmp.rename(out)
    result = {cat: {new: [e for e, _ in groups[cat]]} for cat in CATEGORIES if groups.get(cat)}
    result["unused"] = {new: unused}
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True, help="mapping JSON (merged with an existing one)")
    ap.add_argument("--map", action="append", required=True, help="<source>/<part>=<new part>")
    ap.add_argument("--categories", default=",".join(CATEGORIES),
                    help="build only these category parts (NFS creates in one directory are serialized per client, "
                         "so one job per category directory on different nodes, P22); --out is then not written")
    args = ap.parse_args()
    only = tuple(args.categories.split(","))
    root = Path(args.root)
    out = Path(args.out)
    mapping = json.loads(out.read_text()) if out.exists() else {}
    for spec in args.map:
        src, new = spec.split("=")
        source, part = src.split("/")
        for cat, parts in split(root, source, part, new, only).items():
            mapping.setdefault(cat, {}).update(parts)
    if only != CATEGORIES:
        return
    staged = out.with_name(f".{out.name}.tmp")
    staged.write_text(json.dumps(mapping, indent=1))
    staged.replace(out)
    print(f"{'category':10s} " + " ".join(f"{p:>9s}" for p in sorted({p for c in mapping.values() for p in c}))
          + "     total  shards")
    for cat in (*CATEGORIES, "unused"):
        parts = mapping.get(cat, {})
        cols = sorted({p for c in mapping.values() for p in c})
        tok = {p: sum(e["tokens"] for e in parts.get(p, [])) for p in cols}
        print(f"{cat:10s} " + " ".join(f"{tok[p] / 1e9:8.3f}B" for p in cols)
              + f" {sum(tok.values()) / 1e9:8.3f}B {sum(len(v) for v in parts.values()):7d}")


if __name__ == "__main__":
    main()
