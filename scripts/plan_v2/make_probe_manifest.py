"""Probe-decay manifest (plan_v2.md §9): an S3a-like mix that reads only data no probe has seen.

    python -I make_probe_manifest.py --base DATA/v2-s2.json --state RUN/ckpt/step_00007947/trainer.json \\
        --out RUN_DIR/probe.json

Same root, logical sources, parts and exclusions as the running S2 manifest, and per source ``skip`` = the
windows S2 had consumed at ``--state`` (same seq_len and seed, so the probe continues each source exactly where
S2 stood at that checkpoint). P50 (from that checkpoint) and P0 (from stage-1 pre_decay) read the identical
token stream, and neither has trained on it. Weights: plan §6 S3a, with sources not yet decontam-scanned
(nemo_*, toucan) folded into the nearest available ones (QA -> dolmino_qa, synthetic math/code -> Swallow,
reasoning -> dolmino_reason) and fineweb_edu -> fineweb_edu_v2 (fineweb_edu wrapped in S2).
"""

import argparse
import json
from pathlib import Path

WEIGHTS = {  # % ; groups as plan §6 S3a
    "dclm": 12, "fineweb_edu_v2": 15, "pdfs": 2.5, "stackexchange": 2.5, "pes2o": 1, "arxiv": 1, "books": 1,
    "wiki": 0.5,                                                   # web / academic 35.5
    "stack_edu": 10, "code_web": 2,                                # code 12
    "finemath_4plus": 4, "megamath_web_pro": 3.5, "finemath": 3,   # math 10.5
    "dolmino_qa": 15.5,                                            # QA 13.5 + agentic 2 (nemo QA, toucan)
    "dolmino_math": 4.5, "swallow_math_v2": 5.5,                   # synthetic math 10
    "dolmino_code": 4, "swallow_code_v2": 5.5,                     # synthetic code 9.5
    "dolmino_reason": 4,                                           # reasoning 4
    "dolmino_web": 3,                                              # HQ web 3
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    base = json.loads(Path(args.base).read_text())
    state = json.loads(Path(args.state).read_text())["data"]
    assert abs(sum(WEIGHTS.values()) - 100) < 1e-9, sum(WEIGHTS.values())
    missing = sorted(set(WEIGHTS) - set(base["sources"]))
    assert not missing, f"not in the base manifest: {missing}"
    consumed = state["consumed"]
    sources = {n: base["sources"][n] for n in WEIGHTS}
    skip = {n: int(consumed.get(n, 0)) for n in WEIGHTS}
    out = {"root": base["root"], "sources": sources, "skip": skip,
           "phases": [{"start_tokens": 0, "weights": {n: w / 100 for n, w in WEIGHTS.items()}}],
           "exclude": base["exclude"], "plan": "plan_v2 probe (S3a-like), skip = S2 consumed at "
           f"{Path(args.state).parent.name}"}
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {args.out}: {len(sources)} sources; S2 state seq_len {state['seq_len']} seed {state['seed']} "
          f"sequences {state['sequences']}")
    for n in WEIGHTS:
        print(f"  {n:18s} w={WEIGHTS[n]:5.1f}% skip={skip[n]}")


if __name__ == "__main__":
    main()
