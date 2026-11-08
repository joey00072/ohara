"""Eval-only kernel patches for the ohara engines (never imported by training).

``ohara.kernels.rope._norm_rotary`` takes the sequence length, the strides and the row count as
``tl.constexpr``: Triton compiles a new kernel for every (batch, length) shape. Training has a few
fixed shapes; an eval engine prefills every prompt at its own length, and each new length cost
about 8 s of compile per process (job 4420: 432 variants in the first hour, the bench never
finished; INCIDENTS E4). ``patch_norm_rotary`` swaps in the same kernel with those arguments
as runtime values (only head count / head dim / rotary dim / eps / block sizes stay constexpr),
then checks on the GPU that it matches the original bit for bit. ``_NormRotary`` reads the
module-level ``_norm_rotary`` at call time, so the swap takes effect for every later forward.
The math is unchanged: it is the kernel body of ohara/kernels/rope.py with runtime ints.
"""

from __future__ import annotations

import torch

_PATCHED = False


def _build():
    import triton
    import triton.language as tl

    @triton.jit
    def _norm_rotary_dynamic(X, W, COS, SIN, OUT, T, H: tl.constexpr, D: tl.constexpr, SB, ST, SH,
                             R: tl.constexpr, EPS: tl.constexpr, ROWS, BD: tl.constexpr, BM: tl.constexpr):
        row = tl.program_id(0) * BM + tl.arange(0, BM)
        col = tl.arange(0, BD)
        pos = row // H % T
        base = row // (H * T) * SB + pos * ST + row % H * SH
        mask = (row < ROWS)[:, None] & (col < D)[None, :]
        x = tl.load(X + base[:, None] + col[None, :], mask, 0).to(tl.float32)
        r = tl.rsqrt(tl.sum(x * x, 1) / D + EPS)
        w = tl.load(W + col, col < D, 0).to(tl.float32) + 1
        y = (x * r[:, None] * w[None, :]).to(OUT.dtype.element_ty).to(tl.float32)
        partner = tl.where(col < R // 2, col + R // 2, col - R // 2)
        yp = tl.gather(y, tl.broadcast_to(partner[None, :], (BM, BD)), axis=1)
        pair = col % (R // 2)
        cmask = (row < ROWS)[:, None] & (col < R)[None, :]
        c = tl.load(COS + pos[:, None] * (R // 2) + pair[None, :], cmask, 0)
        s = tl.load(SIN + pos[:, None] * (R // 2) + pair[None, :], cmask, 0)
        rotated = y * c + tl.where(col < R // 2, -yp, yp) * s
        tl.store(OUT + row[:, None] * D + col[None, :], tl.where(col[None, :] < R, rotated, y), mask)

    return _norm_rotary_dynamic


def _self_check(rope, device):
    """Original vs patched kernel on two shapes (one strided, as q/k slices are): exact equality."""
    torch.manual_seed(0)
    for b, t, h, d, dim in ((2, 37, 3, 128, 32), (1, 300, 1, 128, 32)):
        base = torch.randn(b, t, h + 1, d, device=device, dtype=torch.bfloat16)
        x = base[:, :, :h]  # non-contiguous over heads, last dim contiguous
        weight = torch.randn(d, device=device, dtype=torch.bfloat16) * 0.1
        cos, sin = rope.rotary_table(torch.arange(t, device=device), dim, 10000.0)
        rope._norm_rotary = _ORIGINAL
        want = rope.norm_rotary(x, weight, cos, sin, dim)
        rope._norm_rotary = _DYNAMIC
        got = rope.norm_rotary(x, weight, cos, sin, dim)
        if not torch.equal(want, got):
            rope._norm_rotary = _ORIGINAL
            raise RuntimeError(f"patched _norm_rotary differs from the original on {(b, t, h, d, dim)}")


_ORIGINAL = _DYNAMIC = None


def patch_norm_rotary(device):
    """Install the runtime-shape kernel (CUDA devices only); returns True if installed."""
    global _PATCHED, _ORIGINAL, _DYNAMIC
    if _PATCHED or not str(device).startswith("cuda"):
        return _PATCHED
    from ohara.kernels import rope

    if getattr(rope, "triton", None) is None or not hasattr(rope, "_norm_rotary"):
        return False
    _ORIGINAL, _DYNAMIC = rope._norm_rotary, _build()
    _self_check(rope, torch.device(device))
    rope._norm_rotary = _DYNAMIC
    _PATCHED = True
    return True


def bucketed_loglikelihood(engine, requests, bucket=256):
    """``ohara.serve.Engine.loglikelihood`` with row widths rounded up to ``bucket`` (right padding,
    never scored) and fixed row counts per width, so the kernels see few distinct shapes, as in
    the trainer's bench (``BenchSection.bucket``). Same results as ``engine.loglikelihood``."""
    eos = engine.model.config.eos_token_id
    pad = 0 if getattr(engine.decoder, "document_mask", False) else eos  # an eos would split doc-masked rows
    items = []
    for i, (context, continuation) in enumerate(requests):
        context, continuation = [int(t) for t in context], [int(t) for t in continuation]
        if not context or not continuation:
            raise ValueError("loglikelihood needs a nonempty context and continuation")
        full = (context + continuation)[-engine.max_seq_len:]
        items.append((i, full, len(continuation)))
    items.sort(key=lambda item: -len(item[1]))
    results = [None] * len(items)
    start = 0
    while start < len(items):
        width = min(-(-len(items[start][1]) // bucket) * bucket, engine.max_seq_len)
        rows = max(1, min(engine.max_batch, engine.loglikelihood_tokens // width))
        batch = items[start:start + rows]
        start += len(batch)
        padded = [full + [pad] * (width - len(full)) for _, full, _ in batch]
        targets = [list(range(len(full) - n - 1, len(full) - 1)) for _, full, n in batch]
        while len(padded) < rows:  # a fixed row count per width: dummy rows, their score is dropped
            padded.append([pad] * width)
            targets.append([0])
        scored = engine._score_rows(padded, targets, top=0)
        for (i, _, _), (logprobs, greedy, _) in zip(batch, scored):
            results[i] = (float(sum(logprobs)), all(greedy))
    return results
