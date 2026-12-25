"""Validate a stage-1 manifest with the real loader before (or during) a run.

    python scripts/data/check_manifest.py --manifest stage1.json --world 36 --micro-batch 12 \\
        --budget 300e9 --extend 400e9 --batches 2000

Checks: per-source data supply vs what the budget reads (and the tokens at which each source
would start a second epoch), mixture proportions per phase, the decay switch, elastic resume
across world sizes (same global batch: identical data), token ids, and read throughput.
"""

from __future__ import annotations

import argparse
import copy
import json
import time

import torch

from ohara.pretrain.data import BLOCK, EOS_ID, MixtureBatches, load_manifest

VOCAB = 151_669


def first_wrap(loader: MixtureBatches, limit: int) -> dict[str, int]:
    """Per source: the first global sequence at which it has supplied all its windows (or None)."""
    out = {}
    for i, name in enumerate(loader.names):
        have = loader.sources[i].windows
        if loader.consumed(limit)[name] < have:
            out[name] = None
            continue
        lo, hi = 0, limit
        while hi - lo > BLOCK:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if loader.consumed(mid)[name] < have else (lo, mid)
        out[name] = hi
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--world", type=int, default=36)
    p.add_argument("--micro-batch", type=int, default=12)
    p.add_argument("--budget", type=float, default=300e9)
    p.add_argument("--extend", type=float, default=400e9, help="tokens of an extended run (decay kept at 30%%)")
    p.add_argument("--batches", type=int, default=2000, help="global micro-batches for the proportion check")
    p.add_argument("--read-batches", type=int, default=20)
    args = p.parse_args()
    L, W, B = args.seq_len, args.world, args.micro_batch
    G = W * B
    manifest = load_manifest(args.manifest)
    t0 = time.time()
    loader = MixtureBatches(manifest, L, B, 0, W, prefetch=0)
    print(f"built loader in {time.time() - t0:.1f}s; phase starts (tokens): "
          f"{[s * L for s in loader.phase_starts]}")
    ok = True

    # ---- supply: tokens per source vs the budget, and where each source would wrap
    end = int(args.budget) // L
    used = loader.consumed(end)
    wraps = first_wrap(loader, 4 * end)
    print(f"\n{'source':18s} {'avail':>8s} {'excluded':>8s} {'used@budget':>11s} {'use':>5s} {'wraps at (total tokens)':>24s}")
    for i, name in enumerate(loader.names):
        src = loader.sources[i]
        excl = sum(part.excluded for part in src.parts)
        frac = used[name] / max(src.windows, 1)
        at = wraps[name]
        ok &= frac <= 1
        print(f"{name:18s} {src.windows * L / 1e9:7.2f}B {excl * L / 1e9:7.3f}B {used[name] * L / 1e9:10.2f}B "
              f"{frac:5.2f} {'never (<4x budget)' if at is None else f'{at * L / 1e9:.1f}B':>24s}")

    # Extended run: stable to 70% of --extend, decay over the last 30%; who runs out, by how much.
    ext = copy.deepcopy(manifest)
    ext["phases"][1]["start_tokens"] = int(0.7 * args.extend)
    ext_loader = MixtureBatches(ext, L, B, 0, W, prefetch=0)
    need = ext_loader.consumed(int(args.extend) // L)
    short = {n: (need[n] - s.windows) * L for n, s in zip(ext_loader.names, ext_loader.sources) if need[n] > s.windows}
    print(f"\nextension to {args.extend / 1e9:.0f}B (decay from {0.7 * args.extend / 1e9:.0f}B): "
          + ("enough data" if not short else "short: " + ", ".join(f"{n} {t / 1e9:.1f}B" for n, t in short.items())
             + " (append part-002 before the source wraps)"))

    # ---- proportions over the first --batches global micro-batches, and around the decay start
    for label, start in [("stable", 0), ("decay", loader.phase_starts[1] if len(loader.phases) > 1 else None)]:
        if start is None:
            continue
        stop = start + args.batches * G
        c0, c1 = loader.consumed(start), loader.consumed(stop)
        phase = loader._phase(start)
        dev = 0.0
        for i, name in enumerate(loader.names):
            got = (c1[name] - c0[name]) / (stop - start)
            dev = max(dev, abs(got - loader.phases[phase][i]))
        blocks = (stop - start) / BLOCK
        # Exact at block boundaries (one sequence); the partial last block is a shuffled draw.
        tol = (3 * BLOCK**0.5 + 2) / (stop - start)
        ok &= dev <= tol
        print(f"{label}: {args.batches} global micro-batches ({(stop - start) * L / 1e9:.2f}B tokens, {blocks:.0f} blocks): "
              f"max |share - weight| = {dev:.2e} (tolerance {tol:.1e})")

    # ---- the decay switch: decay-only sources appear exactly at the (block-rounded) phase start
    if len(loader.phases) > 1:
        s1 = loader.phase_starts[1]
        decay_only = [i for i in range(len(loader.names)) if loader.phases[0][i] == 0]
        before = {loader.locate(g)[0] for g in range(s1 - BLOCK, s1)}
        after = {loader.locate(g)[0] for g in range(s1, s1 + BLOCK)}
        switch_ok = not (set(decay_only) & before) and set(decay_only) <= after
        ok &= switch_ok
        print(f"decay switch at sequence {s1} = {s1 * L} tokens (global micro-batch {s1 / G:.1f} of {G}): decay-only sources {[loader.names[i] for i in decay_only]} absent before, present after: {switch_ok}")
        # No replay: a shared source continues where the stable phase stopped.
        c = loader.consumed(s1)
        k_first = {}
        for g in range(s1, s1 + BLOCK):
            src, k = loader.locate(g)
            k_first.setdefault(src, k)
        cont = all(k_first[i] == c[loader.names[i]] for i in k_first)
        ok &= cont
        print(f"shared sources continue at their stable-phase position (no replay): {cont}")

    # ---- real reads: elastic resume across world sizes, around the start and the decay switch
    def global_batch(world, micro, state, steps):
        """Every rank's part of ``steps`` global micro-batches after resuming ``state`` (one loader
        object re-pointed at each rank: building a loader per rank only re-stats the shards)."""
        lo = MixtureBatches(manifest, L, micro, 0, world, prefetch=0)
        lo.load_state_dict(state)
        out = []
        for _ in range(steps):
            rows = []
            for r in range(world):
                lo.rank = r
                rows.append(lo._read(lo.sequences)[0])
            out.append(torch.cat(rows))
            lo.sequences += world * micro
        return out, lo.state_dict()

    for label, g0 in [("start", 0), ("pre-decay", (loader.phase_starts[-1] // G - 1) * G)]:
        loader.sequences = g0
        state = json.loads(json.dumps(loader.state_dict()))
        ref, ref_state = global_batch(W, B, state, 2)
        same = True
        for world, micro in [(G // 24, 24), (G // 48, 48), (G // 108, 108)]:
            if world * micro != G:
                continue
            other, other_state = global_batch(world, micro, state, 2)
            same &= all(torch.equal(a, b) for a, b in zip(ref, other)) and other_state["sequences"] == ref_state["sequences"]
        ids = torch.cat(ref)
        ids_ok = int(ids.max()) < VOCAB and int(ids.min()) >= 0
        ok &= same and ids_ok
        print(f"{label} (g={g0}): resume on world {W}x{B} vs 18x24/9x48/4x108 identical: {same}; "
              f"ids in [0, {VOCAB}): {ids_ok}; EOS per seq {float((ids == EOS_ID).sum(1).float().mean()):.1f}")
    # Different global batch (e.g. 40 GPUs): continues the same global sequence stream.
    loader.sequences = 10 * G
    st = loader.state_dict()
    a = MixtureBatches(manifest, L, 1, 0, 1, prefetch=0)
    a.load_state_dict(st)
    b = MixtureBatches(manifest, L, 12, 0, 40, prefetch=0)
    b.load_state_dict(st)
    stream_ok = torch.equal(a.next_batch()[0][0], b.next_batch()[0][0])
    ok &= stream_ok
    print(f"resume on a different global batch (40x12) continues the global stream: {stream_ok}")

    # ---- throughput of one rank (NFS reads), with the default prefetch
    lo = MixtureBatches(manifest, L, B, 7, W)
    lo.sequences = 12345 * G
    lo.next_batch()
    t0 = time.time()
    for _ in range(args.read_batches):
        lo.next_batch()
    dt = (time.time() - t0) / args.read_batches
    print(f"rank read: {dt * 1e3:.0f} ms per micro-batch of {B}x{L} = {B * L / dt / 1e6:.2f}M tok/s per rank")
    print("ALL OK" if ok else "FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
