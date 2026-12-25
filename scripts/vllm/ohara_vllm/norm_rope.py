"""Engine-side copy of ``ohara.kernels.rope._norm_rotary`` (forward only) with shape-dependent values as runtime args.

The training kernel declares the token count ``T``, the row count ``ROWS`` and the strides as ``tl.constexpr``: every
new token count of an eager (mixed prefill) serving step compiles a new binary (hundreds of Triton compiles per
engine; a precompiled bundle can never cover them). This copy keeps the body *verbatim* (same arithmetic, same
rounding, ``enable_fp_fusion=False``, same launch geometry), so outputs match the training kernel bit for bit, but
passes ``T``, ``ROWS`` and the batch stride ``SB`` as runtime ints with ``do_not_specialize`` (one binary for all
token counts). Per-call-site constants (``H``, ``D``, ``ST``, ``SH``, ``R``, ``EPS``) stay specialized.
"""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["T", "SB", "ROWS"])
def _norm_rotary_rt(X, W, COS, SIN, OUT, T, H: tl.constexpr, D: tl.constexpr,
                    SB, ST: tl.constexpr, SH: tl.constexpr, R: tl.constexpr,
                    EPS: tl.constexpr, ROWS, BD: tl.constexpr, BM: tl.constexpr):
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


def norm_rotary(x, weight, cos, sin, dim, eps=1e-6):
    """``ohara.kernels.rope.norm_rotary`` forward (BF16 CUDA 4-D path) through the runtime-shape kernel; other
    inputs fall back to the training implementation."""
    if not (x.is_cuda and x.ndim == 4 and x.stride(-1) == 1 and x.dtype == torch.bfloat16 and dim > 0):
        from ohara.kernels.rope import norm_rotary as reference

        return reference(x, weight, cos, sin, dim, eps)
    b, t, h, d = x.shape
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    _norm_rotary_rt[(triton.cdiv(b * t * h, 8),)](
        x, weight, cos, sin, out, t, h, d, *x.stride()[:3], dim, eps,
        b * t * h, triton.next_power_of_2(d), 8, num_warps=4, enable_fp_fusion=False)
    return out
