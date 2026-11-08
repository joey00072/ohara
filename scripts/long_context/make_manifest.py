#!/usr/bin/env python3
"""Stage-2 manifests (data/ctx32k.json, data/ctx256k.json) with replay continuing after the previous run.

    python3 make_manifest.py --stage ctx32k  --prev runs/mid1/ckpt/step_00014128/trainer.json --out data/ctx32k.json
    python3 make_manifest.py --stage ctx256k --prev runs/ctx32k/ckpt/step_00001986/trainer.json --out data/ctx256k.json
    python3 make_manifest.py --stage ctx32k  --out /tmp/x.json      # no --prev: skips from the plan below

Skips. ``skip`` counts windows of the *new* sequence length. A source the previous run read
``skip_prev + consumed`` windows of length ``L_prev`` from continues at the same token offset:
``ceil((skip_prev + consumed) * L_prev / L)``. That offset is exact in token terms but not in
documents, since each run draws its windows from its own permutation: data the previous run read
in a part it had not finished can come back (replay is re-read data anyway), while parts it had
finished are never re-read. Sources new in a stage start at 0.

Weights. ``LONG[stage]`` (long documents and synthetic retrieval) plus ``REPLAY[stage]`` times the
mid-training mix (the mid1 manifest's weights). See docs/pretrain/stage2.md for the rationale.
Pure standard library: runs with the login node's python3.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

OHARA_AR = Path("/data/users/shubham/ohara-ar")
ROOT = OHARA_AR / "data/tokens"
# Stage-2 sources' removal list (scripts/long_context/decontam.sbatch STEP=exclude). The manifest's list is
# this merged with the mid1 manifest's own "exclude" (replay sources), written to data/decontam/exclude-<stage>.json.
EXCLUDE = OHARA_AR / "data/decontam/exclude-ctx-new.json"
MID1 = OHARA_AR / "data/mid1.json"

SEQ_LEN = {"ctx32k": 32_768, "ctx256k": 262_144}
TOKENS = {"ctx32k": 25e9, "ctx256k": 35e9}

# Long share. Sources are token shards with EOS-separated whole documents; prepare_long.py built the new ones.
LONG = {
    "ctx32k": {
        "agent_swe": 0.14,      # SWE agent traces (Open-SWE-Traces, resolved, >= 8k tokens): coding + agentic
        "agent_swe_x": 0.01,    # SWE-smith / nebius traces
        "longmino_32k": 0.13,   # Dolma 3 Longmino olmOCR PDFs, 8-64k
        "arxiv_long": 0.08,     # arXiv >= 8k, Dolma 3 back-to-back copies dropped
        "math_long": 0.07,      # FineMath / MegaMath documents >= 8k
        "books_long": 0.05,     # public-domain books >= 8k
        "longmino_128k": 0.02,  # 64-256k PDFs: a few windows from inside very long documents
        "synth_32k": 0.07,      # synthetic retrieval over real text/code, exactly 32k tokens each
    },
    "ctx256k": {
        "longmino_256k": 0.16,  # 256k-1M PDFs
        "longmino_128k": 0.10,  # 64-256k PDFs
        "agent_swe": 0.12,
        "agent_swe_x": 0.01,
        "books_long": 0.08,
        "arxiv_long": 0.06,
        "math_long": 0.05,
        "synth_256k": 0.04,     # 256k-token retrieval documents
        "synth_32k": 0.03,      # 32k ones: 8 whole documents per 256k window
    },
}
REPLAY = {"ctx32k": 0.43, "ctx256k": 0.35}
EPOCHS = 1.5  # a long/synthetic source never repeats more than this within one stage


def available(root: Path, name: str) -> int:
    """Tokens of a source's published shards (sidecars written last)."""
    total = 0
    for sidecar in root.glob(f"{name}/part-*/*.json"):
        try:
            total += int(json.loads(sidecar.read_text()).get("tokens", 0))
        except (OSError, ValueError):
            pass
    return total


def capped(long: dict, tokens: float, sizes: dict) -> dict:
    """Cap each source at ``EPOCHS`` passes over its data; the excess goes to the uncapped sources
    in proportion to their weights (repeated until nothing exceeds its cap)."""
    long, fixed = dict(long), {}
    while True:
        caps = {n: EPOCHS * sizes[n] / tokens for n in long}
        over = {n for n in long if n not in fixed and long[n] > caps[n] + 1e-12}
        if not over:
            return long
        excess = sum(long[n] - caps[n] for n in over)
        for n in over:
            long[n], fixed[n] = caps[n], True
        free = [n for n in long if n not in fixed]
        if not free:
            raise SystemExit(f"not enough long data: {excess:.4f} of the mix has no source left")
        share = sum(long[n] for n in free)
        for n in free:
            long[n] += excess * long[n] / share


# Dolma 3 stores stack_edu (Python/JS 4x) and arXiv (2-3x) records back to back (INCIDENTS I48): at 32k+
# a window would hold verbatim repeats. Their replay share reads these copies-dropped sources instead,
# when built (their skip restarts at 0: replay may re-read code mid1 saw, as replay does anyway).
DEDUP = {"stack_edu": "stack_edu_dedup", "arxiv": "arxiv_long"}


def replay_mix(mid1: dict, root: Path = ROOT) -> dict:
    weights = mid1["phases"][-1]["weights"]
    total = sum(weights.values())
    mix = {}
    for name, w in weights.items():
        name = DEDUP[name] if name in DEDUP and available(root, DEDUP[name]) else name
        mix[name] = mix.get(name, 0.0) + w / total
    return mix, mid1["sources"]


def build(stage: str, prev: dict | None, mid1: dict, root: Path = ROOT, exclude: Path | None = None) -> dict:
    seq_len = SEQ_LEN[stage]
    replay, replay_parts = replay_mix(mid1, root)
    weights = {name: REPLAY[stage] * w for name, w in replay.items()}
    long = capped(LONG[stage], TOKENS[stage], {n: available(root, n) for n in LONG[stage]})
    for name, w in long.items():
        if w * 4096 < 1:  # below one sequence per mixing block (data.BLOCK): leave the source out
            continue
        weights[name] = weights.get(name, 0.0) + w
    leftover = 1 - sum(weights.values())
    if leftover > 1e-9:  # a dropped source's share goes to the long sources kept
        kept = [n for n in long if n in weights]
        share = sum(long[n] for n in kept)
        for n in kept:
            weights[n] += leftover * long[n] / share
    if abs(sum(weights.values()) - 1) > 1e-9:
        raise ValueError(f"{stage} weights sum to {sum(weights.values())}")
    sources = {}
    for name in weights:
        if name in replay_parts:
            sources[name] = list(replay_parts[name])
        else:
            parts = sorted(p.name for p in (root / name).glob("part-*") if p.is_dir())
            sources[name] = [f"{name}/{p}" for p in parts]
        if not sources[name]:
            raise SystemExit(f"{name}: no parts under {root / name}")
    skip = {}
    if prev is not None:
        data = prev["data"]
        prev_len = int(data["seq_len"])
        prev_skip, consumed = data.get("skip", {}) or {}, data["consumed"]
        for name in weights:
            windows = int(prev_skip.get(name, 0)) + int(consumed.get(name, 0))
            if windows:
                skip[name] = math.ceil(windows * prev_len / seq_len)
    manifest = {"root": str(root), "sources": sources, "skip": skip,
                "phases": [{"start_tokens": 0, "weights": {k: round(v, 6) for k, v in weights.items()}}]}
    if exclude is not None:
        manifest["exclude"] = str(exclude)
    return manifest


def merged_exclude(mid1: dict, new: Path, root: Path) -> dict:
    """Removal lists of the replay sources (the mid1 manifest's ``exclude``) and of the stage-2 sources.
    Keys are ``<source>/<part>/<shard>``, so the two never collide; the stage-2 list wins if they do."""
    out = {}
    spec = mid1.get("exclude")
    if isinstance(spec, dict):
        out.update(spec)
    elif spec:
        path = Path(spec)
        out.update(json.loads((path if path.is_absolute() else root / path).read_text()))
    out.update(json.loads(new.read_text()))
    return dict(sorted(out.items()))


def describe(manifest: dict, stage: str) -> str:
    tokens = TOKENS[stage]
    lines = [f"{stage}: seq_len {SEQ_LEN[stage]}, {tokens / 1e9:.0f}B tokens"]
    for name, w in sorted(manifest["phases"][0]["weights"].items(), key=lambda kv: -kv[1]):
        lines.append(f"  {name:18s} {w:7.4f}  {w * tokens / 1e9:6.2f}B  skip {manifest['skip'].get(name, 0)}")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=sorted(SEQ_LEN), required=True)
    p.add_argument("--prev", help="trainer.json of the previous run's final checkpoint")
    p.add_argument("--mid1", default=str(MID1), help="mid-training manifest: replay sources and weights")
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--exclude", default=str(EXCLUDE), help="stage-2 sources' removal list (decontam.py exclude)")
    p.add_argument("--no-exclude", action="store_true", help="no removal list at all (tests only)")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    prev = json.loads(Path(args.prev).read_text()) if args.prev else None
    mid1 = json.loads(Path(args.mid1).read_text())
    out = Path(args.out).resolve()  # absolute: the loader resolves a relative "exclude" against the token root
    exclude = None
    if not args.no_exclude:
        new = Path(args.exclude)
        if not new.exists():
            raise SystemExit(f"{new} missing: run scripts/long_context/decontam.sbatch (STEP=scan, then exclude)")
        exclude = out.parent / "decontam" / f"exclude-{args.stage}.json"
        exclude.parent.mkdir(parents=True, exist_ok=True)
        tmp = exclude.with_name(f".{exclude.name}.tmp")
        tmp.write_text(json.dumps(merged_exclude(mid1, new, Path(mid1.get("root", args.root)))))
        tmp.replace(exclude)
    manifest = build(args.stage, prev, mid1, Path(args.root), exclude)
    tmp = out.with_name(f".{out.name}.tmp")
    tmp.write_text(json.dumps(manifest, indent=1) + "\n")
    tmp.replace(out)
    print(describe(manifest, args.stage))
    print(f"exclude {exclude}\nwrote {out}")


if __name__ == "__main__":
    main()
