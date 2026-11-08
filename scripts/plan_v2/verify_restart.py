"""Check that a new manifest can replace the running one at a restart without repeating or skipping data.

    python -I verify_restart.py --code RUN/code --state RUN/ckpt/<step>/trainer.json \\
        --old DATA/v2-s2.json --new NEW.json --seq-len 8192 --micro 6 --world 64 [--samples 3000]

Loads the checkpoint's data state into loaders built from the old and the new manifest (the trainer's
own ``load_state_dict`` checks: same seq_len/seed/skip, started phases unchanged, sources only appended,
each source's saved parts a prefix of its new parts with identical window counts and exclusion digests,
no wrapped source changed). Then, from the saved position up to the new manifest's next phase start, it
compares the two loaders' block orders (which source and which source index every global sequence maps
to) and the tokens of a random sample of sequences whose source index is still inside the old parts.
Prints per-source consumption, windows (old -> new) and where each source wraps under the new manifest.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True, help="the run's code snapshot (imports its ohara.pretrain.data)")
    ap.add_argument("--state", required=True, help="trainer.json of the checkpoint the restart resumes from")
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--micro", type=int, default=6)
    ap.add_argument("--world", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--total-tokens", type=float, default=1e11)
    ap.add_argument("--samples", type=int, default=3000)
    args = ap.parse_args()
    sys.path.insert(0, args.code)
    from ohara.pretrain.data import BLOCK, MixtureBatches

    trainer = json.loads(Path(args.state).read_text())
    state = trainer.get("data") or trainer["state"]["data"]
    mk = lambda m: MixtureBatches(m, args.seq_len, args.micro, 0, args.world, seed=args.seed, prefetch=0)  # noqa: E731
    old, new = mk(args.old), mk(args.new)
    old.load_state_dict(state)
    new.load_state_dict(state)  # raises on any change to data already read
    g0 = int(state["sequences"])
    print(f"state: step {trainer.get('step')} sequences {g0} = {g0 * args.seq_len / 1e9:.2f}B tokens; "
          f"new phases at {[s * args.seq_len / 1e9 for s in new.phase_starts]}B")
    assert new.names[:len(old.names)] == old.names, "sources may only be appended"
    assert new.phase_starts[:len(old.phase_starts)] == old.phase_starts
    later = [s for s in new.phase_starts if s > g0 // BLOCK * BLOCK]
    for s in new.phase_starts[len(old.phase_starts):]:
        assert s > g0 + args.world * args.micro * 4, f"new phase at sequence {s} is not ahead of the state {g0}"
    # old parts unchanged (window counts + exclusion digests), as layout entries
    lo, ln = old._layout(), new._layout()
    for name, parts in lo.items():
        assert ln[name][:len(parts)] == parts, f"{name}: old parts changed {parts} -> {ln[name][:len(parts)]}"
    co, cn = old.consumed(g0), new.consumed(g0)
    assert all(co[n] == cn[n] for n in old.names), "consumed counts differ"
    # same block orders until the first new phase (or the end of the run)
    end = min(later) if later else int(args.total_tokens // args.seq_len)
    end = min(end, int(args.total_tokens // args.seq_len))
    nb = 0
    for g in range(g0 // BLOCK * BLOCK, end, BLOCK):
        po, pn = old._phase(g), new._phase(g)
        bo = old._block_order(po, (g - old.phase_starts[po]) // BLOCK)
        bn = new._block_order(pn, (g - new.phase_starts[pn]) // BLOCK)
        assert np.array_equal(bo[0], bn[0]) and np.array_equal(bo[1], bn[1]), f"block order differs at {g}"
        nb += 1
    print(f"block orders identical for {nb} blocks ({g0} -> {end} sequences, "
          f"{(end - g0) * args.seq_len / 1e9:.1f}B tokens)")
    rng = np.random.default_rng(0)
    same = beyond = 0
    for g in rng.integers(g0, max(g0 + 1, end), size=args.samples):
        s, k = old.locate(int(g))
        src = old.sources[s]
        if k + src.skip >= src.windows:  # past the old parts: the new manifest reads the appended part
            beyond += 1
            continue
        assert np.array_equal(old.sequence(int(g)), new.sequence(int(g))), f"tokens differ at g={g}"
        same += 1
    print(f"sampled sequences: {same} identical tokens, {beyond} past the old parts (new data)")
    total = int(args.total_tokens // args.seq_len)
    cend = new.consumed(total)
    print(f"{'source':18s} {'consumed':>10s} {'old win':>10s} {'new win':>10s} {'end-of-run':>10s}  wraps?")
    for i, n in enumerate(new.names):
        ow = old.sources[i].windows if i < len(old.names) else 0
        nw = new.sources[i].windows
        flag = "WRAPS" if cend[n] > nw else ""
        print(f"{n:18s} {cn.get(n, 0):10d} {ow:10d} {nw:10d} {cend[n]:10d}  {flag}")
    print("OK")


if __name__ == "__main__":
    main()
