"""Memory-bound fusions the compiler does not find on its own; each has a torch fallback.

``swiglu(h13)``: ``silu(gate) * up`` for ``h13 = [gate | up]`` (rows, 2h). Inductor's backward
for the chunk + cat reads each input three times; here each pass reads it once. Module-level
launch constants keep it traceable by ``torch.compile(fullgraph=True)``.

``gather_rows(x, source, position)``: ``x[source]`` (the MoE permute), backward summing each
token's rows. As an opaque kernel it reads the materialized ``x`` once per copy; inductor fuses
the producer's elementwise tail into an ``index_select`` and recomputes it for every copy.
"""

import torch
import torch.nn.functional as F

from ohara.kernels._specialization import no_specialize

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs.
    triton = None

SWIGLU_ROWS, SWIGLU_WARPS = 8, 8
GATHER_ROWS, GATHER_WARPS = 4, 4

if triton is not None:
    @triton.jit(do_not_specialize=no_specialize('M'))
    def _swiglu_forward(H13, OUT, M, H: tl.constexpr, BM: tl.constexpr, BH: tl.constexpr):
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        cols = tl.arange(0, BH)
        mask = (rows < M)[:, None] & (cols < H)[None, :]
        base = rows.to(tl.int64)[:, None] * (2 * H) + cols[None, :]
        gate = tl.load(H13 + base, mask, 0.).to(tl.float32)
        up = tl.load(H13 + base + H, mask, 0.).to(tl.float32)
        out = (gate * tl.sigmoid(gate)).to(OUT.dtype.element_ty).to(tl.float32) * up  # As F.silu(gate) * up.
        tl.store(OUT + rows.to(tl.int64)[:, None] * H + cols[None, :], out.to(OUT.dtype.element_ty), mask)

    @triton.jit(do_not_specialize=no_specialize('M'))
    def _swiglu_backward(GRAD, H13, DH13, M, H: tl.constexpr, BM: tl.constexpr, BH: tl.constexpr):
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        cols = tl.arange(0, BH)
        mask = (rows < M)[:, None] & (cols < H)[None, :]
        base = rows.to(tl.int64)[:, None] * (2 * H) + cols[None, :]
        gate = tl.load(H13 + base, mask, 0.).to(tl.float32)
        up = tl.load(H13 + base + H, mask, 0.).to(tl.float32)
        g = tl.load(GRAD + rows.to(tl.int64)[:, None] * H + cols[None, :], mask, 0.).to(tl.float32)
        sig = tl.sigmoid(gate)
        silu = (gate * sig).to(DH13.dtype.element_ty).to(tl.float32)
        tl.store(DH13 + base, (g * up * sig * (1 + gate * (1 - sig))).to(DH13.dtype.element_ty), mask)
        tl.store(DH13 + base + H, (g * silu).to(DH13.dtype.element_ty), mask)

    @triton.jit(do_not_specialize=no_specialize('P'))
    def _gather(X, SOURCE, OUT, P, D: tl.constexpr, BR: tl.constexpr, BD: tl.constexpr):
        rows = tl.program_id(0) * BR + tl.arange(0, BR)
        cols = tl.arange(0, BD)
        live = rows < P
        source = tl.load(SOURCE + rows, live, 0).to(tl.int64)
        mask = live[:, None] & (cols < D)[None, :]
        values = tl.load(X + source[:, None] * D + cols[None, :], mask, 0.)
        tl.store(OUT + rows.to(tl.int64)[:, None] * D + cols[None, :], values, mask)

    @triton.jit(do_not_specialize=no_specialize('T'))
    def _sum_rows(GRAD, POSITION, OUT, T, D: tl.constexpr, K: tl.constexpr, BR: tl.constexpr, BD: tl.constexpr):
        rows = tl.program_id(0) * BR + tl.arange(0, BR)
        cols = tl.arange(0, BD)
        live = rows < T
        mask = live[:, None] & (cols < D)[None, :]
        total = tl.zeros((BR, BD), tl.float32)
        for j in tl.static_range(K):
            position = tl.load(POSITION + rows * K + j, live, 0).to(tl.int64)
            total += tl.load(GRAD + position[:, None] * D + cols[None, :], mask, 0.).to(tl.float32)
        tl.store(OUT + rows.to(tl.int64)[:, None] * D + cols[None, :], total.to(OUT.dtype.element_ty), mask)


class _Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, source, position):
        out = x.new_empty(source.numel(), x.size(1))
        _gather[(triton.cdiv(source.numel(), GATHER_ROWS),)](
            x, source, out, source.numel(), D=x.size(1), BR=GATHER_ROWS, BD=triton.next_power_of_2(x.size(1)),
            num_warps=GATHER_WARPS)
        ctx.save_for_backward(position)
        return out

    @staticmethod
    def backward(ctx, grad):
        (position,) = ctx.saved_tensors
        tokens, dim = position.size(0), grad.size(1)
        out = grad.new_empty(tokens, dim)
        _sum_rows[(triton.cdiv(tokens, GATHER_ROWS),)](
            grad.contiguous(), position, out, tokens, D=dim, K=position.size(1), BR=GATHER_ROWS,
            BD=triton.next_power_of_2(dim), num_warps=GATHER_WARPS)
        return out, None, None


def gather_rows(x, source, position):
    """``x[source]`` for (tokens, dim) ``x``; ``position`` (tokens, k) lists each token's rows in
    the result (every row exactly once), for the backward sum."""
    if triton is not None and x.is_cuda and x.dim() == 2:
        return _Gather.apply(x.contiguous(), source, position.contiguous())
    return x[source]


class _SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h13):
        rows, hidden = h13.size(0), h13.size(1) // 2
        out = h13.new_empty(rows, hidden)
        _swiglu_forward[(triton.cdiv(rows, SWIGLU_ROWS),)](
            h13, out, rows, H=hidden, BM=SWIGLU_ROWS, BH=triton.next_power_of_2(hidden), num_warps=SWIGLU_WARPS)
        ctx.save_for_backward(h13)
        return out

    @staticmethod
    def backward(ctx, grad):
        (h13,) = ctx.saved_tensors
        rows, hidden = h13.size(0), h13.size(1) // 2
        grad_h13 = torch.empty_like(h13)
        _swiglu_backward[(triton.cdiv(rows, SWIGLU_ROWS),)](
            grad.contiguous(), h13, grad_h13, rows, H=hidden, BM=SWIGLU_ROWS, BH=triton.next_power_of_2(hidden),
            num_warps=SWIGLU_WARPS)
        return grad_h13


def swiglu(h13):
    """``silu(gate) * up`` of a (rows, 2h) ``[gate | up]`` tensor."""
    if triton is not None and h13.is_cuda and h13.is_contiguous() and h13.dim() == 2:
        return _SwiGLU.apply(h13)
    gate, up = h13.chunk(2, -1)
    return F.silu(gate) * up
