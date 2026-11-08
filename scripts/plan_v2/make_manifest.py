#!/usr/bin/env python3
"""Plan-v2 mixture manifests (docs/pretrain/plan_v2.md §6): data/v2-s2.json, later v2-s3a.json.

    python3 -I make_manifest.py --stage s2 --root DATA/tokens --exclude DATA/decontam-v2/exclude-v2.json \\
        --split $O/plan_v2/dolmino_split.json --out DATA/v2-s2.json [--phase-b-start 30e9] [--append fineweb_edu=v2-001]

A *logical* source (the manifest's name, which keys the loader's data state and exclusions) reads a list
of *physical* parts in order: e.g. ``stack_edu`` reads ``stack_edu_dedup/part-000`` then ``stack_edu/v2-001``
and ``dolmino_qa`` reads ``dolmino_qa/d1-000`` (symlinks into ``dolmino/mid1-000``). The loader keys a
part's exclusions as ``<logical>/<part dir name>/<stem>``, while decontam.py writes physical keys
``<physical source>/<part>/<stem>``; this script remaps them (symlinked shards through dolmino_split.json)
and writes ``<out stem>.exclude.json`` next to the manifest.

Checks: every listed part is CLOSED with every assigned shard complete (prepare.py's rule) or, for derived
and symlinked parts, has a .json sidecar for every .bin; no physical shard is read by two logical sources
or twice; part dir names are unique within a logical source; with ``--scanned``, every shard of every
listed part was decontam-scanned. Parts listed in PARTS that are not ready are dropped with a warning only
if marked optional (``?``); they are appended at a later restart (the loader allows appending until a
source wraps). Pure standard library (runs inside a small sbatch job; never on the login pod).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# Logical source -> physical parts in read order. "?" = optional (appended at a restart when ready).
PARTS = {
    "s2": {
        "dclm": ["dclm/mid1-000", "dclm/v2-001", "dclm/v2-002", "dclm/v2-003"],
        # fineweb_edu wrapped its only part at 44.3B (before the first restart could append), so its parts are
        # frozen; the fresh parts are a new logical source that takes over fineweb_edu's weight in phase B.
        "fineweb_edu": ["fineweb_edu/mid1-000"],
        "stack_edu": ["stack_edu_dedup/part-000", "?stack_edu/v2-001"],
        "code_web": ["code_web/mid1-000", "?code_web/v2-001"],
        "finemath": ["finemath/mid1-000", "?finemath/v2-001"],
        "megamath_web_pro": ["megamath_web_pro/mid1-000"],
        "finemath_4plus": ["finemath_4plus/mid1-000"],
        "pdfs": ["pdfs_dedup/part-000", "?pdfs/v2-001"],
        "stackexchange": ["stackexchange/mid1-000", "?stackexchange/v2-001"],
        "pes2o": ["pes2o/mid1-000", "?pes2o/v2-001"],
        "arxiv": ["arxiv_dedup/part-000"],
        "books": ["books/mid1-000", "?books/v2-001"],
        "wiki": ["wiki_dedup/part-000"],
        "dolmino_qa": ["dolmino_qa/d1-000", "dolmino_qa/d2-000", "?dolmino_qa/d1-001"],
        "dolmino_math": ["dolmino_math/d1-000", "dolmino_math/d2-000", "?dolmino_math/d1-001"],
        "dolmino_code": ["dolmino_code/d1-000", "dolmino_code/d2-000", "?dolmino_code/d1-001"],
        "dolmino_web": ["dolmino_web/d1-000", "?dolmino_web/d2-000"],
        "dolmino_reason": ["dolmino_reason/d1-000", "dolmino_reason/d2-000", "?dolmino_reason/d1-001"],
        # phase B (appended at a restart, weight 0 before its phase starts)
        "swallow_code_v2": ["?swallow_code_v2/v2-001"],
        "swallow_math_v2": ["?swallow_math_v2/v2-001"],
        "fineweb_edu_v2": ["?fineweb_edu/v2-001", "?fineweb_edu/v2-002", "?fineweb_edu/v2-003"],
    },
}

# S3a (plan §6): continues S2's data state (``--skip-from`` S2's final trainer.json: skip = consumed windows, same
# parts as S2's final manifest as a prefix), plus the S3a-only sources. fineweb_edu wrapped in S2: left out.
_S2_PARTS = {k: [p.lstrip("?") for p in v] for k, v in PARTS["s2"].items() if k != "fineweb_edu"}
PARTS["s3a"] = {
    **{k: v for k, v in _S2_PARTS.items() if not k.startswith("dolmino_")},
    "dolmino_qa": ["dolmino_qa/d1-000", "dolmino_qa/d2-000", "dolmino_qa/d1-001"],
    "dolmino_math": ["dolmino_math/d1-000", "dolmino_math/d2-000", "dolmino_math/d1-001"],
    "dolmino_code": ["dolmino_code/d1-000", "dolmino_code/d2-000", "dolmino_code/d1-001"],
    "dolmino_web": ["dolmino_web/d1-000", "dolmino_web/d2-000"],
    "dolmino_reason": ["dolmino_reason/d1-000", "dolmino_reason/d2-000", "dolmino_reason/d1-001"],
    "nemo_synth_qa": ["nemo_synth_qa/v2-001"],
    "nemo_stem_sft": ["nemo_stem_sft/v2-001"],
    "nemo_mcq": ["nemo_mcq/v2-001"],
    "nemo_math_textbooks": ["nemo_math_textbooks/v2-001"],
    "nemo_code_concepts": ["nemo_code_concepts/v2-001"],
    "nemo_rqa": ["nemo_rqa/v2-001"],
}

# S3b (32k) / S4 (128k), plan §6: long sources read their own disjoint halves (split_long.py: <src>/s3b-000,
# <src>/s4-000); replay = the S3a mix, same parts, each source continuing at the previous stage's token offset
# (--skip-tokens from end_skips.py; at another seq_len the windows of a partly read part may repeat some text).
PARTS["s3b"] = {**PARTS["s3a"], **{s: [f"{s}/s3b-000"] for s in (
    "agent_swe", "agent_swe_x", "longmino_32k", "arxiv_long", "synth_32k", "math_long", "books_long")}}
PARTS["s4a"] = None  # set below: S4's sources at 32k (fallback while the CP path is fixed)
PARTS["s4"] = {**PARTS["s3a"], "longmino_128k": ["longmino_128k/part-000"], "longmino_256k": ["longmino_256k/part-000"],
               **{s: [f"{s}/s4-000"] for s in ("agent_swe", "books_long", "arxiv_long", "synth_32k", "math_long",
                                               "longmino_32k")}}

PARTS["s4a"] = PARTS["s4"]
PARTS["s5a"] = PARTS["s4"]  # S5: gentle 64k -> 128k extension from S4a final (coordinator, Nov 8)
PARTS["s5b"] = PARTS["s4"]

# Phase weights in % (plan §6 S2). Phase A: Swallow's weight goes to dolmino_code / dolmino_math.
WEIGHTS = {
    "s2": {
        "A": {"dclm": 23, "fineweb_edu": 22, "stack_edu": 13.5, "code_web": 3, "finemath": 4,
              "megamath_web_pro": 2.5, "finemath_4plus": 2, "pdfs": 3.5, "stackexchange": 2.5, "pes2o": 1.5,
              "arxiv": 1, "books": 1, "wiki": 0.5,
              "dolmino_qa": 5, "dolmino_math": 5.5, "dolmino_code": 5.5, "dolmino_web": 2.5, "dolmino_reason": 1.5},
        "B": {"dclm": 23, "fineweb_edu": 0, "stack_edu": 13.5, "code_web": 3, "finemath": 4,
              "megamath_web_pro": 2.5, "finemath_4plus": 2, "pdfs": 3.5, "stackexchange": 2.5, "pes2o": 1.5,
              "arxiv": 1, "books": 1, "wiki": 0.5,
              "dolmino_qa": 5, "dolmino_math": 3.5, "dolmino_code": 3.5, "dolmino_web": 2.5, "dolmino_reason": 1.5,
              "swallow_code_v2": 2, "swallow_math_v2": 2, "fineweb_edu_v2": 22},
    },
    # plan §6 S3a; toucan (agentic 2%, not rendered yet) -> dolmino_qa until it is appended at a restart
    "s3a": {
        "A": {"dclm": 12, "fineweb_edu_v2": 15, "pdfs": 2.5, "stackexchange": 2.5, "pes2o": 1, "arxiv": 1, "books": 1,
              "wiki": 0.5,
              "stack_edu": 10, "code_web": 2,
              "finemath_4plus": 4, "megamath_web_pro": 3.5, "finemath": 3,
              "dolmino_qa": 8, "nemo_synth_qa": 3, "nemo_stem_sft": 3, "nemo_mcq": 1.5,
              "dolmino_math": 4.5, "swallow_math_v2": 3.5, "nemo_math_textbooks": 2,
              "dolmino_code": 4, "swallow_code_v2": 3, "nemo_code_concepts": 2.5,
              "dolmino_reason": 2.5, "nemo_rqa": 1.5,
              "dolmino_web": 3},
    },
}
_S3A = WEIGHTS["s3a"]["A"]
# S3b: 45% long (plan §6) + 55% x the S3a mix
WEIGHTS["s3b"] = {"A": {"agent_swe": 13, "agent_swe_x": 2, "longmino_32k": 8, "arxiv_long": 7, "synth_32k": 6,
                        "math_long": 5, "books_long": 4, **{k: 0.55 * v for k, v in _S3A.items()}}}
# S4: 60% long + 40% x the S3a mix; synth_128k (not built) -> synth_32k's S4 half (4 whole documents per window)
WEIGHTS["s4"] = {"A": {"longmino_128k": 22, "agent_swe": 8, "books_long": 7, "arxiv_long": 7, "longmino_256k": 5,
                       "synth_32k": 5, "math_long": 3, "longmino_32k": 3, **{k: 0.40 * v for k, v in _S3A.items()}}}
WEIGHTS["s4a"] = WEIGHTS["s4"]  # S4's mix at 32k
WEIGHTS["s5a"] = WEIGHTS["s4"]  # S4's long mix at 64k
WEIGHTS["s5b"] = WEIGHTS["s4"]  # ... and at 128k


def shards(part: Path) -> list[Path]:
    return sorted(p for p in part.glob("*.bin") if p.with_suffix(".json").exists())


def ready(part: Path) -> str | None:
    """None if the part is complete and frozen, else the reason it is not.

    Tokenized parts (assigned.txt): CLOSED and every assigned shard has its sidecar (prepare.py's rule).
    Symlinked parts (split_dolmino.py): CLOSED. Derived parts (prepare_long.py derive, stems
    ``<src>-<part>-<index>``, no marker): one finished shard per non-empty shard of a CLOSED origin part."""
    if not part.is_dir():
        return "missing"
    bins = sorted(part.glob("*.bin"))
    if not bins:
        return "no shards"
    if [p for p in bins if not p.with_suffix(".json").exists()]:
        return "shard without sidecar"
    if (part / "assigned.txt").exists() or any(p.is_symlink() for p in bins):
        if not (part / "CLOSED").exists():
            return "not CLOSED"
        if (part / "assigned.txt").exists():
            assigned = (part / "assigned.txt").read_text().split()
            done = sum((part / f"{int(i):06d}.json").exists() for i in assigned)
            if done != len(assigned):
                return f"{done}/{len(assigned)} shards"
        return None
    if list(part.glob("*.tmp")) or list(part.glob(".*.tmp")):
        return "still writing"
    origins = {}
    for b in bins:
        head, _ = b.stem.rsplit("-", 1)
        src, opart = head.split("-", 1)
        origins.setdefault((src, opart), set()).add(b.stem)
    for (src, opart), have in origins.items():
        origin = part.parent.parent / src / opart
        if not (origin / "CLOSED").exists():
            return f"origin {src}/{opart} not CLOSED"
        want = {f"{src}-{opart}-{s.stem}" for s in shards(origin)
                if json.loads(s.with_suffix(".json").read_text()).get("tokens", 0) > 0}
        if want - have:
            return f"derived {len(have)}/{len(want)} shards of {src}/{opart}"
    return None


def physical_key(path: Path, root: Path) -> str:
    """'<source>/<part>/<stem>' of the real file behind ``path`` (follows a symlink)."""
    real = Path(os.path.realpath(path))
    rel = real.relative_to(Path(os.path.realpath(root)))
    return f"{rel.parent.parent.name}/{rel.parent.name}/{rel.stem}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="s2", choices=sorted(PARTS))
    ap.add_argument("--root", required=True)
    ap.add_argument("--exclude", required=True, help="decontam.py exclude output (physical keys)")
    ap.add_argument("--scanned", help="optional JSON list (or dict keys) of physical shard keys that were scanned")
    ap.add_argument("--out", required=True)
    ap.add_argument("--phase-b-start", type=float, default=0.0,
                    help="token offset of phase B (0 = no phase B yet; its sources are listed with weight 0)")
    ap.add_argument("--scan-root", help="decontam symlink views, comma-separated (<dir>/<source>/<part>): a part not in it was not "
                    "scanned, so an optional one is dropped and a required one is an error")
    ap.add_argument("--skip-from", help="trainer.json of the previous run's final checkpoint: skip = its consumed windows")
    ap.add_argument("--tokens", type=float, default=1e11, help="this run's tokens (for the supply table)")
    ap.add_argument("--skip-tokens", help="end_skips.py output of the previous stage: skip = ceil(tokens / --seq-len)")
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--require", default="", help="comma list of optional parts that must be present")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    required = {p for p in args.require.split(",") if p}
    sources, dropped, seen = {}, [], {}
    for name, plist in PARTS[args.stage].items():
        names = set()
        for spec in plist:
            optional, rel = spec.startswith("?"), spec.lstrip("?")
            why = ready(root / rel)
            if not why and args.scan_root:
                # symlinked parts were scanned as their physical origin parts
                origins = {k.rsplit("/", 1)[0] for k in (physical_key(b, root) for b in shards(root / rel))}
                roots = [Path(r) for r in args.scan_root.split(",")]
                if missing_scan := sorted(o for o in origins if not any((r / o).exists() for r in roots)):
                    why = f"not decontam-scanned: {missing_scan}"
            if why:
                if optional and rel not in required:
                    dropped.append(f"{rel} ({why})")
                    continue
                raise SystemExit(f"{name}: part {rel} is not ready: {why}")
            pname = Path(rel).name
            if pname in names:
                raise SystemExit(f"{name}: two parts named {pname}; exclusion keys would collide")
            names.add(pname)
            for shard in shards(root / rel):
                key = physical_key(shard, root)
                if key in seen:
                    raise SystemExit(f"{key} read twice: {seen[key]} and {name}/{rel}")
                seen[key] = f"{name}/{rel}"
            sources.setdefault(name, []).append(rel)
    weights = WEIGHTS[args.stage]
    phases = [{"start_tokens": 0, "weights": {s: w / 100 for s, w in weights["A"].items()}}]
    if args.phase_b_start:
        phases.append({"start_tokens": int(args.phase_b_start),
                       "weights": {s: w / 100 for s, w in weights["B"].items()}})
    used = {s for ph in phases for s, w in ph["weights"].items() if w > 0}
    missing = sorted(s for s in used if s not in sources)
    if missing:
        raise SystemExit(f"weighted sources without any ready part: {missing}")
    # Sources with no ready part and no weight yet are left out (appended with their phase later).
    for ph in phases:
        ph["weights"] = {s: w for s, w in ph["weights"].items() if s in sources}
    # Logical order: phase-A sources first, then later ones (the loader only allows appending names).
    order = [s for s in PARTS[args.stage] if s in sources]
    sources = {s: sources[s] for s in order}

    # Exclusions: physical -> logical keys.
    phys = json.loads(Path(args.exclude).read_text())
    if args.scanned:
        scanned = set(json.loads(Path(args.scanned).read_text()))
        unscanned = sorted(k for k in seen if k not in scanned)
        if unscanned:
            raise SystemExit(f"{len(unscanned)} shards were not decontam-scanned, e.g. {unscanned[:5]}")
    to_logical = {}
    for name, rels in sources.items():
        for rel in rels:
            for shard in shards(root / rel):
                to_logical[physical_key(shard, root)] = f"{name}/{Path(rel).name}/{shard.stem}"
    logical, ranges = {}, 0
    for key, value in phys.items():
        if key in to_logical:
            logical[to_logical[key]] = value
            ranges += len(value)
    out = Path(args.out)
    exclude_path = out.with_name(out.stem + ".exclude.json")
    exclude_path.write_text(json.dumps(logical) + "\n")
    manifest = {"root": str(root), "sources": sources, "phases": phases, "exclude": str(exclude_path.resolve()),
                "plan": f"plan_v2 {args.stage}"}
    skip = {}
    if args.skip_from:
        prev_state = json.loads(Path(args.skip_from).read_text())["data"]
        # windows read in read order = the previous manifest's own skip + what that run consumed
        consumed = {n: c + int((prev_state.get("skip") or {}).get(n, 0)) for n, c in prev_state["consumed"].items()}
        # s3a continues every S2 source; later stages only the replay sources (long sources read fresh halves)
        keep = (lambda n: True) if args.stage == "s3a" else (lambda n: n in _S3A)
        skip = {n: int(consumed[n]) for n in sources if consumed.get(n) and keep(n)}
        manifest["skip"] = skip
    if args.skip_tokens:
        assert not args.skip_from, "--skip-from and --skip-tokens are exclusive"
        prev = json.loads(Path(args.skip_tokens).read_text())
        # replay sources only: a long source reads its own fresh half in each stage (s3b-000 / s4-000) from 0
        # S5 continues every source of the previous stage (same parts); earlier stages only the replay sources
        cont = args.stage in ("s5a", "s5b")
        skip = {n: -(-int(prev[n]) // args.seq_len) for n in sources if prev.get(n) and (cont or n in _S3A)}
        manifest["skip"] = skip
    out.write_text(json.dumps(manifest, indent=1) + "\n")
    tokens = {}
    for name, rels in sources.items():
        tokens[name] = sum(json.loads(s.with_suffix(".json").read_text())["tokens"]
                           for rel in rels for s in shards(root / rel))
    print(f"wrote {out}: {len(sources)} sources, {len(phases)} phases, {len(seen)} shards; "
          f"exclusions {len(logical)} shards / {ranges} ranges -> {exclude_path}")
    w = phases[-1]["weights"]
    for name in sources:
        need = w.get(name, 0) * args.tokens
        print(f"  {name:18s} w={w.get(name, 0):.3f} tokens={tokens[name] / 1e9:7.2f}B "
              f"need={need / 1e9:6.2f}B skip={skip.get(name, 0) * args.seq_len / 1e9:6.2f}B "
              f"left={(tokens[name] - skip.get(name, 0) * args.seq_len) / 1e9:6.2f}B  "
              f"{sources[name]}")
    if dropped:
        print("not ready yet (append at a restart):\n  " + "\n  ".join(dropped))


if __name__ == "__main__":
    main()
