"""Check that a next-stage manifest (with ``skip``) continues the previous run's data exactly.

    python -I verify_continuation.py --code RUN/code --prev DATA/v2-s2.json --state RUN/ckpt/<final>/trainer.json \\
        --new DATA/v2-s3a.json [--seq-len 8192] [--samples 200]

For every source the two manifests share: skip == the previous run's consumed windows, the previous parts are a
prefix of the new ones with identical window counts and exclusion digests, and the new run's k-th window of the
source is the previous run's (consumed + k)-th window (token-identical, sampled k across the unread rest of the
previous parts). So nothing the previous run read comes back and nothing it had not read is skipped. Also builds
the full loader (weights, phases) and reads a few global sequences.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True)
    ap.add_argument("--prev", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--samples", type=int, default=200)
    args = ap.parse_args()
    sys.path.insert(0, args.code)
    from ohara.pretrain.data import MixtureBatches

    state = json.loads(Path(args.state).read_text())["data"]
    assert state["seq_len"] == args.seq_len and state["seed"] == 0, (state["seq_len"], state["seed"])
    mk = lambda m: MixtureBatches(m, args.seq_len, 1, 0, 1, seed=0, prefetch=0)  # noqa: E731
    old, new = mk(args.prev), mk(args.new)
    consumed = state["consumed"]
    lo, ln = old._layout(), new._layout()
    rng = np.random.default_rng(0)
    print(f"{'source':20s} {'consumed':>9s} {'skip':>9s} {'old win':>9s} {'new win':>9s} checked")
    for j, name in enumerate(new.names):
        src = new.sources[j]
        if name not in old.names:
            assert src.skip == 0, f"{name}: new source with skip {src.skip}"
            print(f"{name:20s} {'-':>9s} {0:9d} {'-':>9s} {src.windows:9d} new source")
            continue
        i = old.names.index(name)
        o = old.sources[i]
        assert src.skip == int(consumed.get(name, 0)), f"{name}: skip {src.skip} != consumed {consumed.get(name)}"
        assert ln[name][:len(lo[name])] == lo[name], f"{name}: parts not a prefix {lo[name]} -> {ln[name]}"
        left = o.windows - src.skip  # unread windows of the old parts in the old run's current epoch
        assert left > 0 or src.windows == o.windows, f"{name}: wrapped in the previous run and parts changed"
        ks = [0, 1] + rng.integers(0, max(left, 1), size=args.samples).tolist() if left > 0 else [0, 1, 2]
        for k in ks:
            assert np.array_equal(src.read(int(k)), o.read(src.skip + int(k))), f"{name}: window {k} differs"
        print(f"{name:20s} {consumed.get(name, 0):9d} {src.skip:9d} {o.windows:9d} {src.windows:9d} {len(ks)} ok")
    for g in range(0, 4096 * 3, 997):
        new.sequence(g)
    print("weights", {n: round(float(w), 4) for n, w in zip(new.names, new.phases[0])})
    print("OK")


if __name__ == "__main__":
    main()
