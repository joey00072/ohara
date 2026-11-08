"""Split long-context sources into disjoint S3b / S4 shard sets (plan_v2.md §5 rule 4, §6 S3b/S4).

    python -I split_long.py --root DATA/tokens --split agent_swe=0.5,longmino_32k=0.7,... [--seed 0]

For each source, the shards of ``<source>/part-000`` are shuffled (seeded, by stem) and taken in that order into
``<source>/s3b-000`` until the S3b fraction of the source's tokens is reached; the rest go to ``<source>/s4-000``.
Each new part holds ``.bin`` symlinks (absolute) to the part-000 shards, copies of the sidecars (with
``symlink_of``) and ``CLOSED``. A rerun with the same arguments rebuilds identical parts; an existing part with
different contents is an error (a launched stage's part must never change).
"""

import argparse
import json
import random
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", required=True, help="source=fraction for S3b, comma-separated")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    root = Path(args.root)
    report = {}
    for item in args.split.split(","):
        name, frac = item.split("=")
        frac = float(frac)
        src = root / name / "part-000"
        shards = sorted(p for p in src.glob("*.bin") if p.with_suffix(".json").exists())
        metas = {p.stem: json.loads(p.with_suffix(".json").read_text()) for p in shards}
        order = sorted(metas)
        random.Random(f"{args.seed}:{name}").shuffle(order)
        total = sum(m["tokens"] for m in metas.values())
        take, acc = [], 0
        for stem in order:
            if acc >= frac * total:
                break
            take.append(stem)
            acc += metas[stem]["tokens"]
        groups = {"s3b-000": sorted(take), "s4-000": sorted(set(order) - set(take))}
        for part, stems in groups.items():
            dest = root / name / part
            if (dest / "CLOSED").exists():
                have = sorted(p.stem for p in dest.glob("*.bin"))
                if have != stems:
                    raise SystemExit(f"{dest} exists with different shards ({len(have)} vs {len(stems)})")
                continue
            dest.mkdir(parents=True, exist_ok=True)
            for stem in stems:
                link = dest / f"{stem}.bin"
                if not link.is_symlink():
                    link.symlink_to((src / f"{stem}.bin").resolve())
                meta = dict(metas[stem], symlink_of=f"{name}/part-000/{stem}")
                (dest / f"{stem}.json").write_text(json.dumps(meta))
            (dest / "CLOSED").touch()
        report[name] = {p: [len(s), sum(metas[x]["tokens"] for x in s) / 1e9] for p, s in groups.items()}
        print(f"{name:16s} total {total / 1e9:6.2f}B  s3b {report[name]['s3b-000'][0]:4d} shards "
              f"{report[name]['s3b-000'][1]:6.2f}B  s4 {report[name]['s4-000'][0]:4d} shards {report[name]['s4-000'][1]:6.2f}B")


if __name__ == "__main__":
    main()
