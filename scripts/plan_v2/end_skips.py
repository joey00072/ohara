"""Tokens each source of a manifest will have supplied by the end of its run (skip included), from the loader.

    python -I end_skips.py --code RUN/code --manifest DATA/v2-s3a.json --seq-len 8192 --tokens 6e10 --out skips.json

The mixture is a pure function of the global sequence index, so a run's final consumption is known before it
ends. ``out`` = {source: tokens read in read order up to the end of that run, counting the manifest's skip}. The
next stage at another sequence length starts each source at ``ceil(tokens / seq_len)`` windows (same token
offset in read order; make_manifest.py --skip-tokens).
"""

import argparse
import json
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--seq-len", type=int, required=True)
    ap.add_argument("--tokens", type=float, required=True)
    ap.add_argument("--batch-tokens", type=int, default=0, help="round the run's length to whole steps (0: no)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sys.path.insert(0, args.code)
    from ohara.pretrain.data import MixtureBatches

    m = MixtureBatches(args.manifest, args.seq_len, 1, 0, 1, seed=0, prefetch=0)
    tokens = args.tokens
    if args.batch_tokens:  # the trainer runs total_tokens // batch_tokens steps (ohara.pretrain.train.plan)
        tokens = int(tokens // args.batch_tokens) * args.batch_tokens
    end = int(tokens // args.seq_len)
    consumed = m.consumed(end)
    out = {n: (consumed[n] + src.skip) * args.seq_len for n, src in zip(m.names, m.sources)}
    for n, src in zip(m.names, m.sources):
        print(f"{n:20s} skip {src.skip:9d} + consumed {consumed[n]:9d} windows of {src.windows:9d} "
              f"-> {out[n] / 1e9:7.2f}B tokens{'  (wrapped)' if src.skip + consumed[n] > src.windows else ''}")
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
