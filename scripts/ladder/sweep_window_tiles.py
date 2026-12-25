"""Tile sweep of the biased window kernels (``ohara.kernels.attention._WINDOW_TILES``) at the band shape
of an F/G layer: (B, T, H, HK, D) = (12, 4096, 8, 1, 128), extent = window = 1024, FP32 logits.

    uv run python scripts/ladder/sweep_window_tiles.py [--batch 12 --seq 4096 --heads 8 --extent 1024]
"""

import argparse
import itertools

import torch

from ohara.kernels import attention as A


def timed(fn, iters=10):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / iters


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--seq", type=int, default=4096)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--extent", type=int, default=1024)
    args = p.parse_args()
    torch.manual_seed(0)
    B, T, H, D, E = args.batch, args.seq, args.heads, 128, args.extent
    q = torch.randn(B, T, H, D, device="cuda", dtype=torch.bfloat16)
    k, v = (torch.randn(B, T, 1, D, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    bias = torch.randn(B, T, H, E, device="cuda")
    do = torch.randn_like(q)
    out, lse = A._window_forward(q, k, v, E, bias=bias)
    delta = A._delta(do, out)
    dq, dk, dv, dbias = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v), torch.zeros_like(bias)
    ref = {}
    kinds = {
        "fwd": lambda: A._window_forward(q, k, v, E, bias=bias),
        "dq": lambda: A._window_dq_into(q, k, v, do, lse, delta, dq, E, bias=bias, dbias=dbias),
        "dkv": lambda: A._window_dkv_into(q, k, v, do, lse, delta, dk, dv, E, bias=bias),
    }
    outputs = {"fwd": lambda: A._window_forward(q, k, v, E, bias=bias)[0].clone(), "dq": lambda: dq.clone(),
               "dkv": lambda: dk.clone()}
    for kind, fn in kinds.items():
        default = A._WINDOW_TILES[kind + "_bias"]
        fn()
        ref[kind] = outputs[kind]()
        results = []
        for bm, bn, warps, stages in itertools.product((64, 128, 256), (32, 64, 128), (4, 8), (1, 2, 3)):
            A._WINDOW_TILES[kind + "_bias"] = (bm, bn, warps, stages)
            try:
                ms = timed(fn)
                err = (outputs[kind]().float() - ref[kind].float()).abs().max().item()
                results.append((ms, (bm, bn, warps, stages), err))
            except Exception as e:  # out of shared memory etc.
                results.append((float("inf"), (bm, bn, warps, stages), type(e).__name__))
        A._WINDOW_TILES[kind + "_bias"] = default
        results.sort(key=lambda r: r[0])
        base = [r for r in results if r[1] == default][0]
        print(f"{kind}: default {default} {base[0]:.3f} ms", flush=True)
        for ms, tile, err in results[:6]:
            print(f"   {tile} {ms:.3f} ms  max|diff| {err}", flush=True)


if __name__ == "__main__":
    main()
