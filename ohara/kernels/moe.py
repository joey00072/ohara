"""Single-GPU MoE compute: token permutation, grouped SwiGLU experts, weighted combine.

A token's top-k (token, expert) pairs are sorted by expert so each expert owns a
contiguous span of rows (``route_plan``). ``permute`` gathers token rows into that
order, ``grouped_expert_ffn`` runs every expert with two grouped GEMMs (fused
gate/up, then down) and a fused SwiGLU, and ``combine`` sums each token's k
expert rows weighted by its router weights. Everything is dropless and sync-free:
shapes depend only on (tokens, k), so nothing waits for the GPU and the layer
compiles and captures into CUDA graphs. Backward passes are gathers, not
atomics, so they are deterministic.

Rows at or past ``offsets[-1]`` are padding (EP capacity buffers): SwiGLU writes
zeros there and the grouped GEMMs skip them.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ohara.kernels._specialization import no_specialize
from ohara.kernels.moe_quack_configs import pinned_config_kwargs

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs
    triton = None


@dataclass
class RoutePlan:
    """Expert-sorted order of the (token, expert) pairs of one top-k routing.

    ``source[p]`` is the token row of sorted pair ``p``; ``position[t, j]`` is the
    sorted row of token ``t``'s ``j``-th expert; ``offsets`` are cumulative
    expert ends (int32, the ``torch._grouped_mm`` convention).
    """

    source: torch.Tensor  # (T*k,) int64
    position: torch.Tensor  # (T, k) int64
    counts: torch.Tensor  # (E,) int64
    offsets: torch.Tensor  # (E,) int32


if triton is not None:

    @triton.jit(do_not_specialize=no_specialize('P'))
    def _route_plan_kernel(ids, position, source, counts, ends, P, K: tl.constexpr, BLOCK: tl.constexpr):
        # One program per expert: count the pairs below and at it, then write the stable
        # sorted rows of its pairs. Deterministic, no atomics, one launch.
        e = tl.program_id(0)
        below_v = tl.zeros((BLOCK,), tl.int32)
        count_v = tl.zeros((BLOCK,), tl.int32)
        for start in range(0, P, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            v = tl.load(ids + offs, offs < P, other=2**30)
            below_v += (v < e).to(tl.int32)
            count_v += (v == e).to(tl.int32)
        below = tl.sum(below_v, 0)
        count = tl.sum(count_v, 0)
        tl.store(counts + e, count.to(tl.int64))
        tl.store(ends + e, below + count)
        run = below
        for start in range(0, P, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            hit = tl.load(ids + offs, offs < P, other=2**30) == e
            h = hit.to(tl.int32)
            row = tl.cumsum(h, 0) - h + run
            tl.store(position + offs, row.to(tl.int64), hit)
            tl.store(source + row, (offs // K).to(tl.int64), hit)
            run += tl.sum(h, 0)


def route_plan(indices: torch.Tensor, num_experts: int) -> RoutePlan:
    """Sort top-k pairs by expert (stable) without a host sync (no bincount, no .item())."""
    tokens, k = indices.shape
    if _use_triton(indices) and indices.numel():
        ids = indices.reshape(-1).contiguous()
        position, source = torch.empty_like(ids, dtype=torch.int64), torch.empty_like(ids, dtype=torch.int64)
        counts = torch.empty(num_experts, device=ids.device, dtype=torch.int64)
        ends = torch.empty(num_experts, device=ids.device, dtype=torch.int32)
        _route_plan_kernel[(num_experts,)](ids, position, source, counts, ends, ids.numel(), K=k,
                                           BLOCK=2048, num_warps=8)
        return RoutePlan(source, position.view(tokens, k), counts, ends)
    return _route_plan_sort(indices, num_experts)


def _route_plan_sort(indices, num_experts):
    tokens, k = indices.shape
    # 16-bit keys halve the radix passes; counts come from the sorted keys, since a
    # scatter-add into a few hundred bins serializes on atomics.
    key_dtype = torch.int16 if num_experts <= torch.iinfo(torch.int16).max else torch.int32
    keys, order = torch.sort(indices.reshape(-1).to(key_dtype), stable=True)
    position = torch.empty_like(order)
    position[order] = torch.arange(order.numel(), device=order.device)
    ends = torch.searchsorted(keys, torch.arange(num_experts, device=keys.device, dtype=key_dtype), right=True)
    counts = torch.diff(ends, prepend=ends.new_zeros(1))
    return RoutePlan(order // k, position.view(tokens, k), counts, ends.to(torch.int32))


def _use_triton(*tensors: torch.Tensor) -> bool:
    return triton is not None and all(t.is_cuda for t in tensors)


# -- weighted gather-sum: out[t] = sum_j w[t, j] * rows[position[t, j]] ----------------------

if triton is not None:

    @triton.jit
    def _gather_sum_kernel(rows, position, weight, out, D, K: tl.constexpr,
                           HAS_WEIGHT: tl.constexpr, BLOCK: tl.constexpr):
        token = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < D
        acc = tl.zeros((BLOCK,), tl.float32)
        for j in tl.static_range(K):
            row = tl.load(position + token * K + j)
            value = tl.load(rows + row * D + cols, mask & (row >= 0), 0.0).to(tl.float32)
            if HAS_WEIGHT:
                value = value * tl.load(weight + token * K + j).to(tl.float32)
            acc += value
        tl.store(out + token * D + cols, acc.to(out.dtype.element_ty), mask)

    @triton.jit
    def _combine_backward_kernel(grad, rows, position, weight, grad_rows, grad_weight, D,
                                 K: tl.constexpr, BLOCK: tl.constexpr):
        token = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < D
        g = tl.load(grad + token * D + cols, mask, 0.0).to(tl.float32)
        for j in tl.static_range(K):
            row = tl.load(position + token * K + j)
            w = tl.load(weight + token * K + j).to(tl.float32)
            live = mask & (row >= 0)
            value = tl.load(rows + row * D + cols, live, 0.0).to(tl.float32)
            tl.store(grad_rows + row * D + cols, (g * w).to(grad_rows.dtype.element_ty), live)
            tl.store(grad_weight + token * K + j, tl.sum(g * value, 0))


def _gather_sum(rows, position, weight=None, out_dtype=None):
    tokens, k = position.shape
    dim = rows.size(1)
    out = rows.new_empty((tokens, dim), dtype=out_dtype or rows.dtype)
    if tokens == 0:
        return out
    if not _use_triton(rows):
        gathered = torch.where(position[..., None] >= 0, rows[position.clamp_min(0)].float(), 0)
        if weight is not None:
            gathered = gathered * weight.float().unsqueeze(-1)
        return out.copy_(gathered.sum(1))
    block = 1024
    _gather_sum_kernel[(tokens, triton.cdiv(dim, block))](
        rows, position, weight if weight is not None else rows, out, dim, K=k,
        HAS_WEIGHT=weight is not None, BLOCK=block, num_warps=4)
    return out


class _Permute(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, source, position):
        position = position.contiguous()
        ctx.save_for_backward(position)
        return x.index_select(0, source)

    @staticmethod
    def backward(ctx, grad):
        (position,) = ctx.saved_tensors
        return _gather_sum(grad.contiguous(), position), None, None


class _Combine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, weight, position, out_dtype, exact):
        rows = rows.contiguous()
        ctx.save_for_backward(rows, weight, position)
        ctx.exact = exact
        return _gather_sum(rows, position, weight, out_dtype)

    @staticmethod
    def backward(ctx, grad):
        rows, weight, position = ctx.saved_tensors
        grad = grad.contiguous()
        # Rows not referenced by any token (EP capacity padding) get zero gradient.
        grad_rows = torch.empty_like(rows) if ctx.exact else torch.zeros_like(rows)
        grad_weight = torch.empty(position.shape, device=grad.device, dtype=torch.float32)
        if position.numel() and _use_triton(rows):
            _combine_backward_kernel[(position.size(0),)](
                grad, rows, position, weight, grad_rows, grad_weight, rows.size(1),
                K=position.size(1), BLOCK=triton.next_power_of_2(rows.size(1)), num_warps=8)
        elif position.numel():
            g = grad.float().unsqueeze(1)
            live = (position >= 0).reshape(-1)
            values = (g * weight.float().unsqueeze(-1)).reshape(-1, rows.size(1)).to(rows.dtype)
            grad_rows[position.reshape(-1)[live]] = values[live]
            grad_weight = (g * rows[position.clamp_min(0)].float()).sum(-1) * (position >= 0)
        return grad_rows, grad_weight.to(weight.dtype), None, None, None


def permute(x: torch.Tensor, plan: RoutePlan) -> torch.Tensor:
    """(T, d) tokens -> (T*k, d) rows sorted by expert. Backward sums each token's k rows."""
    return _Permute.apply(x, plan.source, plan.position)


def combine(rows: torch.Tensor, weights: torch.Tensor, position: torch.Tensor,
            out_dtype: torch.dtype | None = None, exact: bool = False) -> torch.Tensor:
    """out[t] = sum_j weights[t, j] * rows[position[t, j]], accumulated in FP32 into ``out_dtype``
    (default: rows' dtype).

    Negative positions (pairs dropped by a capacity) contribute nothing. Pass ``exact=True`` only
    when position is a permutation of all rows: backward then skips zeroing unreferenced rows.
    """
    # The Triton kernels index weights and positions as dense (T, k).
    return _Combine.apply(rows, weights.contiguous(), position.contiguous(), out_dtype, exact)


# -- fused SwiGLU over a [gate | up] row --------------------------------------------------------

if triton is not None:

    @triton.jit(do_not_specialize=no_specialize('M', 'E'))
    def _swiglu_forward_kernel(h13, offsets, out, M, H, E, BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr):
        rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = tl.arange(0, BLOCK_H)
        valid = rows < tl.load(offsets + E - 1)
        mask = (rows < M)[:, None] & (cols < H)[None, :]
        load = mask & valid[:, None]
        base = rows[:, None] * (2 * H) + cols[None, :]
        gate = tl.load(h13 + base, load, 0.0).to(tl.float32)
        up = tl.load(h13 + base + H, load, 0.0).to(tl.float32)
        act = gate * tl.sigmoid(gate) * up
        tl.store(out + rows[:, None] * H + cols[None, :], act.to(out.dtype.element_ty), mask)

    @triton.jit(do_not_specialize=no_specialize('M', 'E'))
    def _swiglu_backward_kernel(grad, h13, offsets, grad_h13, M, H, E,
                                BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr):
        rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = tl.arange(0, BLOCK_H)
        valid = rows < tl.load(offsets + E - 1)
        mask = (rows < M)[:, None] & (cols < H)[None, :]
        load = mask & valid[:, None]
        base = rows[:, None] * (2 * H) + cols[None, :]
        gate = tl.load(h13 + base, load, 0.0).to(tl.float32)
        up = tl.load(h13 + base + H, load, 0.0).to(tl.float32)
        g = tl.load(grad + rows[:, None] * H + cols[None, :], load, 0.0).to(tl.float32)
        sig = tl.sigmoid(gate)
        silu = gate * sig
        d_gate = g * up * sig * (1 + gate * (1 - sig))
        tl.store(grad_h13 + base, d_gate.to(grad_h13.dtype.element_ty), mask)
        tl.store(grad_h13 + base + H, (g * silu).to(grad_h13.dtype.element_ty), mask)


def _swiglu_reference(h13, offsets):
    gate, up = h13.float().chunk(2, dim=-1)
    act = F.silu(gate) * up
    valid = torch.arange(h13.size(0), device=h13.device) < offsets[-1]
    return torch.where(valid[:, None], act, 0).to(h13.dtype)


SWIGLU_BLOCK_M = 16  # module constant: a class attribute read in forward breaks fullgraph compile


class _SwiGLU(torch.autograd.Function):

    @staticmethod
    def forward(ctx, h13, offsets):
        ctx.save_for_backward(h13, offsets)
        if not _use_triton(h13):
            return _swiglu_reference(h13, offsets)
        m, hidden = h13.size(0), h13.size(1) // 2
        out = h13.new_empty((m, hidden))
        if m:
            _swiglu_forward_kernel[(triton.cdiv(m, SWIGLU_BLOCK_M),)](
                h13, offsets, out, m, hidden, offsets.numel(),
                BLOCK_M=SWIGLU_BLOCK_M, BLOCK_H=triton.next_power_of_2(hidden))
        return out

    @staticmethod
    def backward(ctx, grad):
        h13, offsets = ctx.saved_tensors
        if not _use_triton(h13):
            with torch.enable_grad():
                h = h13.detach().requires_grad_()
                (result,) = torch.autograd.grad(_swiglu_reference(h, offsets), h, grad)
            return result, None
        grad = grad.contiguous()
        m, hidden = h13.size(0), h13.size(1) // 2
        grad_h13 = torch.empty_like(h13)
        if m:
            _swiglu_backward_kernel[(triton.cdiv(m, SWIGLU_BLOCK_M),)](
                grad, h13, offsets, grad_h13, m, hidden, offsets.numel(),
                BLOCK_M=SWIGLU_BLOCK_M, BLOCK_H=triton.next_power_of_2(hidden))
        return grad_h13, None


def swiglu(h13: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """silu(gate) * up for h13 = [gate | up]; rows at or past offsets[-1] become zero."""
    return _SwiGLU.apply(h13.contiguous(), offsets)


# -- grouped expert FFN -------------------------------------------------------------------------


def _grouped_reference(x, w, offsets):
    out = x.new_zeros((x.size(0), w.size(-1)))
    start = 0
    for expert, end in enumerate(offsets.tolist()):
        out[start:end] = x[start:end] @ w[expert]
        start = end
    return out


def _grouped_mm(x, w, offsets):
    if x.is_cuda and x.dtype == torch.bfloat16 and hasattr(torch, "_grouped_mm"):
        return torch._grouped_mm(x, w, offs=offsets)
    return _grouped_reference(x, w, offsets)


def grouped_expert_ffn(x: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """SwiGLU experts over expert-sorted rows.

    x: (M, d) rows sorted by expert; w13: (E, d, 2h) = [gate | up]; w2: (E, h, d);
    offsets: (E,) int32 cumulative expert ends. Weights are cast to x's dtype, so keep a
    BF16 copy of FP32 masters rather than casting every micro-batch. Rows past
    offsets[-1] produce unspecified values and receive zero gradient.
    """
    h13 = _grouped_mm(x, w13.to(x.dtype), offsets)
    return _grouped_mm(swiglu(h13, offsets), w2.to(x.dtype), offsets)


def fuse_gate_up(w_gate: torch.Tensor, w_up: torch.Tensor) -> torch.Tensor:
    """(E, d, h) x 2 -> (E, d, 2h) in the [gate | up] layout grouped_expert_ffn expects."""
    return torch.cat((w_gate, w_up), dim=-1)


def append_shared(indices: torch.Tensor, weights: torch.Tensor, shared_weights: torch.Tensor,
                  num_routed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse S shared experts into the routed grouped GEMMs.

    Shared experts of the routed width are stored after the routed ones (ids num_routed ..
    num_routed+S-1 of w13/w2); every token is routed to all of them with ``shared_weights``
    (T, S), e.g. the sigmoid output gate. A wider shared expert of width S*h is S such experts
    (SwiGLU is separable over its hidden units). Returns (T, k+S) indices and weights.
    """
    tokens, shared = shared_weights.shape
    ids = torch.arange(num_routed, num_routed + shared, device=indices.device, dtype=indices.dtype)
    return (torch.cat((indices, ids.expand(tokens, shared)), 1),
            torch.cat((weights, shared_weights.to(weights.dtype)), 1))


def moe_experts(x: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor,
                w13: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    """Routed-expert output of one single-GPU MoE layer: permute -> experts -> combine.

    x: (T, d); indices/weights: (T, k) global expert ids and router weights.
    """
    plan = route_plan(indices, w13.size(0))
    rows = grouped_expert_ffn(permute(x, plan), w13, w2, plan.offsets)
    return combine(rows, weights, plan.position, exact=True)


def moe_experts_reference(x, indices, weights, w_gate, w_up, w_down):
    """Per-expert FP32 loop; the correctness oracle."""
    out = torch.zeros(x.shape, device=x.device, dtype=torch.float32)
    for expert in range(w_gate.size(0)):
        token, slot = torch.where(indices == expert)
        if token.numel() == 0:
            continue
        xe = x[token].float()
        ye = (F.silu(xe @ w_gate[expert].float()) * (xe @ w_up[expert].float())) @ w_down[expert].float()
        out.index_add_(0, token, ye * weights[token, slot].float().unsqueeze(-1))
    return out.to(x.dtype)


# -- fused routed experts (no EP: all experts local) --------------------------------------------
#
# One autograd function for permute -> gate/up -> SwiGLU -> down -> combine with a hand-written
# backward. The GEMMs are torch._grouped_mm (CUTLASS, 1.2-1.5 PFLOPS here; Triton grouped GEMMs
# with fused gathers measured 3x slower, docs/pretrain/kernels_moe.md). Backward folds the
# combine into the down projection: d(act) = g[src] @ w2^T unweighted, the router-weight
# gradient is <act, d(act)> per row, and the weight scales act for the w2 gradient. So neither
# the expert outputs nor act are saved, and no (rows, d) combine gradient is written. Gate and up
# gradients come from strided GEMMs straight into their own tensors (no split copy); pass a
# per-step BF16 ``w13 = [gate | up]`` to also skip the forward concat. Deterministic.

if triton is not None:

    @triton.jit(do_not_specialize=no_specialize('P'))
    def _gather_rows_kernel(X, SRC, OUT, P, D: tl.constexpr, BR: tl.constexpr, BD: tl.constexpr):
        rows = tl.program_id(0) * BR + tl.arange(0, BR)
        cols = tl.arange(0, BD)
        live = rows < P
        src = tl.load(SRC + rows, live, 0).to(tl.int64)
        mask = live[:, None] & (cols < D)[None, :]
        values = tl.load(X + src[:, None] * D + cols[None, :], mask, 0.0)
        tl.store(OUT + rows.to(tl.int64)[:, None] * D + cols[None, :], values, mask)

    @triton.jit(do_not_specialize=no_specialize('T'))
    def _scatter_rows_kernel(X, POSITION, OUT, T, D: tl.constexpr, K: tl.constexpr, BR: tl.constexpr,
                             BD: tl.constexpr):
        # Write-once dispatch: read each token row once, store it to its k sorted rows.
        rows = tl.program_id(0) * BR + tl.arange(0, BR)
        cols = tl.program_id(1) * BD + tl.arange(0, BD)
        live = rows < T
        mask = live[:, None] & (cols < D)[None, :]
        values = tl.load(X + rows.to(tl.int64)[:, None] * D + cols[None, :], mask, 0.0)
        for j in tl.static_range(K):
            dest = tl.load(POSITION + rows * K + j, live, 0).to(tl.int64)
            tl.store(OUT + dest[:, None] * D + cols[None, :], values, mask)

    @triton.jit(do_not_specialize=no_specialize('P'))
    def _swiglu_combine_backward_kernel(H13, DA, W, ORDER, DH13, AW, DW, P, H, BM: tl.constexpr, BH: tl.constexpr):
        # da is the unweighted d(act) = g[src] @ w2^T. Router weight gradient <act, da>, then the
        # SwiGLU backward of w * da; aw = w * act feeds the w2 gradient.
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        cols = tl.arange(0, BH)
        live = rows < P
        mask = live[:, None] & (cols < H)[None, :]
        base = rows.to(tl.int64)[:, None] * (2 * H) + cols[None, :]
        gate = tl.load(H13 + base, mask, 0.0).to(tl.float32)
        up = tl.load(H13 + base + H, mask, 0.0).to(tl.float32)
        da = tl.load(DA + rows.to(tl.int64)[:, None] * H + cols[None, :], mask, 0.0).to(tl.float32)
        pair = tl.load(ORDER + rows, live, 0)
        w = tl.load(W + pair, live, 0.0).to(tl.float32)
        sig = tl.sigmoid(gate)
        silu = gate * sig  # act as the forward kernels compute it: FP32, one rounding at the end
        act = (silu * up).to(AW.dtype.element_ty).to(tl.float32)
        tl.store(DW + pair, tl.sum(act * da, 1), live)
        dact = da * w[:, None]
        tl.store(DH13 + base, (dact * up * sig * (1 + gate * (1 - sig))).to(DH13.dtype.element_ty), mask)
        tl.store(DH13 + base + H, (dact * silu).to(DH13.dtype.element_ty), mask)
        tl.store(AW + rows.to(tl.int64)[:, None] * H + cols[None, :], (act * w[:, None]).to(AW.dtype.element_ty), mask)


GATHER_BLOCK_ROWS, SWIGLU_BWD_ROWS = 4, 8


@torch.library.custom_op("ohara::moe_gather", mutates_args=())
def _gather_op(x: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """x[src] for (T, d) x and int32 src."""
    if not x.is_cuda:
        return x[src.long()]
    out = x.new_empty(src.numel(), x.size(1))
    if src.numel():
        _gather_rows_kernel[(triton.cdiv(src.numel(), GATHER_BLOCK_ROWS),)](
            x, src, out, src.numel(), D=x.size(1), BR=GATHER_BLOCK_ROWS, BD=triton.next_power_of_2(x.size(1)),
            num_warps=4)
    return out


@_gather_op.register_fake
def _(x, src):
    return x.new_empty(src.numel(), x.size(1))


def scatter_rows(x: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
    """out[position[t, j]] = x[t]: the permute as a write-once scatter (no autograd; benchmarks)."""
    tokens, k = position.shape
    out = x.new_empty(tokens * k, x.size(1))
    if not x.is_cuda:
        out[position.reshape(-1)] = x.repeat_interleave(k, 0)
        return out
    block = min(512, triton.next_power_of_2(x.size(1)))
    _scatter_rows_kernel[(triton.cdiv(tokens, 4), triton.cdiv(x.size(1), block))](
        x.contiguous(), position.contiguous(), out, tokens, D=x.size(1), K=k, BR=4, BD=block, num_warps=4)
    return out


@torch.library.custom_op("ohara::moe_swiglu", mutates_args=())
def _swiglu_op(h13: torch.Tensor) -> torch.Tensor:
    if not h13.is_cuda:
        gate, up = h13.float().chunk(2, -1)
        return (F.silu(gate) * up).to(h13.dtype)
    rows, hidden = h13.size(0), h13.size(1) // 2
    out = h13.new_empty(rows, hidden)
    if rows:
        ends = torch.full((1,), rows, device=h13.device, dtype=torch.int32)
        _swiglu_forward_kernel[(triton.cdiv(rows, SWIGLU_BLOCK_M),)](
            h13, ends, out, rows, hidden, 1, BLOCK_M=SWIGLU_BLOCK_M, BLOCK_H=triton.next_power_of_2(hidden))
    return out


@_swiglu_op.register_fake
def _(h13):
    return h13.new_empty(h13.size(0), h13.size(1) // 2)


@torch.library.custom_op("ohara::moe_swiglu_combine_backward", mutates_args=())
def _swiglu_combine_backward(h13: torch.Tensor, da: torch.Tensor, weights: torch.Tensor,
                             order: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, hidden = da.shape
    if not h13.is_cuda:
        gate, up = h13.float().chunk(2, 1)
        w = weights.reshape(-1)[order.long()].float()[:, None]
        act = (F.silu(gate) * up).to(h13.dtype).float()
        dw = torch.empty(weights.numel(), dtype=torch.float32)
        dw[order.long()] = (act * da.float()).sum(1)
        dact = da.float() * w
        sig = torch.sigmoid(gate)
        dh13 = torch.cat((dact * up * sig * (1 + gate * (1 - sig)), dact * F.silu(gate)), 1).to(h13.dtype)
        return dh13, (act * w).to(h13.dtype), dw.view_as(weights)
    dh13, aw = torch.empty_like(h13), torch.empty_like(da)
    dw = torch.empty(weights.shape, device=h13.device, dtype=torch.float32)
    if rows:
        _swiglu_combine_backward_kernel[(triton.cdiv(rows, SWIGLU_BWD_ROWS),)](
            h13, da, weights, order, dh13, aw, dw, rows, hidden, BM=SWIGLU_BWD_ROWS,
            BH=triton.next_power_of_2(hidden), num_warps=8)
    return dh13, aw, dw


@_swiglu_combine_backward.register_fake
def _(h13, da, weights, order):
    return torch.empty_like(h13), torch.empty_like(da), weights.new_empty(weights.shape, dtype=torch.float32)


@torch.library.custom_op("ohara::moe_gather_sum", mutates_args=())
def _gather_sum_op(rows: torch.Tensor, position: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
    """out[t] = sum_j weight[t, j] * rows[position[t, j]], FP32 accumulation."""
    return _gather_sum(rows, position, weight)


@_gather_sum_op.register_fake
def _(rows, position, weight):
    return rows.new_empty(position.size(0), rows.size(1))


def _starts(ends):
    return torch.cat((ends.new_zeros(1), ends[:-1])).tolist()


def _gmm(a, b, ends):
    """Rows of expert e of a (P, K) times b[e] (K, N)."""
    if a.is_cuda:
        return torch._grouped_mm(a, b, offs=ends)
    out = a.new_zeros(a.size(0), b.size(-1))
    for e, (s, t) in enumerate(zip(_starts(ends), ends.tolist())):
        out[s:t] = a[s:t] @ b[e]
    return out


def _gmm_wgrad(a, g, ends):
    """(E, Ka, N): a_e^T @ g_e for the row groups of a (P, Ka) and g (P, N)."""
    if a.is_cuda:
        return torch._grouped_mm(a.t(), g, offs=ends)
    return torch.stack([a[s:t].t() @ g[s:t] for s, t in zip(_starts(ends), ends.tolist())])


class _RoutedExperts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weights, w_gate, w_up, w_down, w13, src, order, position, ends):
        # w_gate None: w13 is the interleaved gate/up parameter (``routed_experts_w13``).
        ctx.fused = w_gate is None
        if ctx.fused:
            w13 = w13.unflatten(-1, (-1, 2)).transpose(-1, -2).flatten(-2)
            w_gate, w_up = w13.chunk(2, -1)
        ctx.cached = w13 is not None
        if w13 is None:
            w13 = torch.cat((w_gate, w_up), -1)
        xp = torch.ops.ohara.moe_gather(x, src)
        h13 = _gmm(xp, w13, ends)
        y = _gmm(torch.ops.ohara.moe_swiglu(h13), w_down, ends)
        # A per-step cache costs nothing to keep; otherwise backward redoes the concat.
        ctx.save_for_backward(xp, weights, w_gate, w_up, w_down, w13 if ctx.cached else None, src, order,
                              position, ends, h13)
        return torch.ops.ohara.moe_gather_sum(y, position, weights)

    @staticmethod
    def backward(ctx, grad):
        xp, weights, w_gate, w_up, w_down, w13, src, order, position, ends, h13 = ctx.saved_tensors
        hidden = w_gate.size(-1)
        gp = torch.ops.ohara.moe_gather(grad.contiguous(), src)
        da = _gmm(gp, w_down.transpose(1, 2), ends)
        dh13, aw, dweights = torch.ops.ohara.moe_swiglu_combine_backward(h13, da, weights, order)
        dw_down = _gmm_wgrad(aw, gp, ends)
        dw_gate = _gmm_wgrad(xp, dh13[:, :hidden], ends)
        dw_up = _gmm_wgrad(xp, dh13[:, hidden:], ends)
        if w13 is None:
            w13 = torch.cat((w_gate, w_up), -1)
        dx = torch.ops.ohara.moe_gather_sum(_gmm(dh13, w13.transpose(1, 2), ends), position, None)
        if ctx.fused:
            return dx, dweights.to(weights.dtype), None, None, dw_down, interleave_gate_up(dw_gate, dw_up), *[None] * 4
        return dx, dweights.to(weights.dtype), dw_gate, dw_up, dw_down, None, None, None, None, None


# quack (CuTe DSL, SM90/SM100) grouped GEMMs gather token rows through the TMA and run SwiGLU in
# the epilogue (forward) and its derivative with the router-weight scale and gradient (backward):
# the SonicMoE recipe on our sort and weight layout. Gate/up are interleaved per column pair.
try:
    from quack.gemm_config import GemmConfig as _QuackConfig
    from quack.gemm_interface import gemm as _quack_gemm
    from quack.gemm_interface import gemm_act as _quack_gemm_act
    from quack.gemm_interface import gemm_dact as _quack_gemm_dact
    from quack.gemm_interface import gemm_tuned as _quack_gemm_tuner
except ImportError:  # optional: CPU installs and pre-Hopper GPUs use the torch._grouped_mm path
    _quack_gemm = None


def _dact_config(device: torch.device, hidden: int):
    """SM100 dSwiGLU config for modes 0/1; None follows the selected tuning mode.
    The epilogue-mod autotuner never tries TMA gathers; with them this GEMM is 4-5% faster at
    16k-32k tokens, h 448/512, load skew 1.8-25 (scripts/bench/moe/tune_quack.py). The other
    GEMMs' autotuned picks are within run-to-run noise of the best swept config."""
    tile_n = 224 if hidden % 224 == 0 else 256 if hidden % 256 == 0 else 0
    if not tile_n or torch.cuda.get_device_capability(device)[0] != 10:
        return None
    return _QuackConfig(tile_m=128, tile_n=tile_n, cluster_m=2, cluster_n=1, pingpong=False,
                        is_dynamic_persistent=True, device_capacity=10, use_tma_gather=True)


@torch.compiler.assume_constant_result
def _sm90_plus(index: int) -> bool:
    return torch.cuda.get_device_capability(index)[0] >= 9


def quack_available(device: torch.device) -> bool:
    return _quack_gemm is not None and device.type == "cuda" and _sm90_plus(device.index or 0)


def _quack_tuned() -> bool:
    """0 uses defaults; pinned uses offline configs; 1 (the default) tunes live."""
    return os.environ.get("OHARA_QUACK_AUTOTUNE", "1") not in ("0", "pinned")


def _quack_config(op, x, rows, experts, dim, hidden):
    if os.environ.get("OHARA_QUACK_AUTOTUNE", "1") != "pinned" or x.dtype != torch.bfloat16:
        return None
    kwargs = pinned_config_kwargs(op, rows, experts, dim, hidden,
                                 torch.cuda.get_device_capability(x.device)[0])
    return None if kwargs is None else _QuackConfig(**kwargs)


def _quack_mm(a, b, out, config, **kwargs):
    # Quack's plain gemm wrapper has no config argument. Its undecorated function
    # accepts one and launches the same kernel, bypassing the exact-shape tuner.
    # These calls run inside our opaque custom ops, including under torch.compile.
    if config is not None and a.numel() and out.numel():
        _quack_gemm_tuner.fn(a, b, out, config=config, **kwargs)
    else:
        _quack_gemm(a, b, out=out, tuned=_quack_tuned(), **kwargs)


@torch.library.custom_op("ohara::moe_quack_up", mutates_args=())
def _quack_up(x: torch.Tensor, w13: torch.Tensor, src: torch.Tensor,
              cu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    h13 = x.new_empty(src.numel(), w13.size(-1))
    act = x.new_empty(src.numel(), w13.size(-1) // 2)
    _quack_gemm_act(x, w13, activation="swiglu", preact_out=h13, postact_out=act, cu_seqlens_m=cu, A_idx=src,
                    config=_quack_config("up", x, src.numel(), cu.numel() - 1, x.size(1), w13.size(-1) // 2),
                    tuned=_quack_tuned())
    return h13, act


@_quack_up.register_fake
def _(x, w13, src, cu):
    return x.new_empty(src.numel(), w13.size(-1)), x.new_empty(src.numel(), w13.size(-1) // 2)


@torch.library.custom_op("ohara::moe_quack_down", mutates_args=())
def _quack_down(a: torch.Tensor, w: torch.Tensor, cu: torch.Tensor) -> torch.Tensor:
    """Rows of expert e times w[e] (K, N)."""
    out = a.new_empty(a.size(0), w.size(-1))
    op = "dx" if w.stride(-1) != 1 else "down"
    hidden = w.size(-2) // 2 if op == "dx" else w.size(-2)
    config = _quack_config(op, a, a.size(0), cu.numel() - 1, w.size(-1), hidden)
    _quack_mm(a, w, out, config, cu_seqlens_m=cu)
    return out


@_quack_down.register_fake
def _(a, w, cu):
    return a.new_empty(a.size(0), w.size(-1))


@torch.library.custom_op("ohara::moe_quack_dact", mutates_args=())
def _quack_dact(grad: torch.Tensor, w_down: torch.Tensor, h13: torch.Tensor, scale: torch.Tensor, src: torch.Tensor,
                cu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """d(h13) of scale * swiglu(h13) @ w_down given grad[src]; also scale * act and <act, grad[src] @ w_down^T>."""
    dh13, aw = torch.empty_like(h13), h13.new_empty(h13.size(0), h13.size(1) // 2)
    config = _quack_config("dact", grad, src.numel(), cu.numel() - 1, grad.size(1), w_down.size(1))
    *_, dscale = _quack_gemm_dact(grad, w_down.transpose(1, 2), PreAct=h13, activation="swiglu", dx_out=dh13,
                                  postact_out=aw, colvec_scale=scale, colvec_reduce=True, cu_seqlens_m=cu,
                                  A_idx=src, config=config or _dact_config(grad.device, w_down.size(1)),
                                  tuned=_quack_tuned())
    return dh13, aw, dscale.float()


@_quack_dact.register_fake
def _(grad, w_down, h13, scale, src, cu):
    return torch.empty_like(h13), h13.new_empty(h13.size(0), h13.size(1) // 2), scale.new_empty(scale.shape)


@torch.library.custom_op("ohara::moe_quack_wgrad", mutates_args=())
def _quack_wgrad(a: torch.Tensor, g: torch.Tensor, src: torch.Tensor, cu: torch.Tensor,
                 transposed: bool) -> torch.Tensor:
    """(E, d, N): a[src_e]^T @ g_e for a (T, d) gathered through src and g (P, N) grouped by cu;
    ``transposed`` returns its (E, N, d) transpose, written directly (M-major epilogue)."""
    experts = cu.numel() - 1
    op = "wgrad_down" if transposed else "wgrad_up"
    hidden = g.size(1) if transposed else g.size(1) // 2
    config = _quack_config(op, a, src.numel(), experts, a.size(1), hidden)
    if transposed:
        out = a.new_empty(experts, g.size(1), a.size(1))
        _quack_mm(a.t(), g, out.transpose(1, 2), config, cu_seqlens_k=cu, A_idx=src)
    else:
        out = a.new_empty(experts, a.size(1), g.size(1))
        _quack_mm(a.t(), g, out, config, cu_seqlens_k=cu, A_idx=src)
    return out


@_quack_wgrad.register_fake
def _(a, g, src, cu, transposed):
    shape = (cu.numel() - 1, g.size(1), a.size(1)) if transposed else (cu.numel() - 1, a.size(1), g.size(1))
    return a.new_empty(shape)


if triton is not None:

    @triton.jit(do_not_specialize=no_specialize('R'))
    def _deinterleave_kernel(X, A, B, R, H: tl.constexpr, BR: tl.constexpr, BH: tl.constexpr):
        rows = tl.program_id(0) * BR + tl.arange(0, BR)
        live = rows < R
        pairs = tl.arange(0, 2 * BH)
        x = tl.load(X + rows.to(tl.int64)[:, None] * (2 * H) + pairs[None, :], live[:, None] & (pairs < 2 * H)[None, :])
        a, b = tl.split(tl.reshape(x, (BR, BH, 2)))
        cols = tl.arange(0, BH)
        out = rows.to(tl.int64)[:, None] * H + cols[None, :]
        mask = live[:, None] & (cols < H)[None, :]
        tl.store(A + out, a, mask)
        tl.store(B + out, b, mask)


@torch.library.custom_op("ohara::moe_deinterleave", mutates_args=())
def _deinterleave(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(..., 2h) with alternating columns -> the even and the odd columns, contiguous."""
    if not x.is_cuda:
        return x[..., 0::2].contiguous(), x[..., 1::2].contiguous()
    hidden = x.size(-1) // 2
    a, b = x.new_empty(*x.shape[:-1], hidden), x.new_empty(*x.shape[:-1], hidden)
    rows = x.numel() // x.size(-1)
    _deinterleave_kernel[(triton.cdiv(rows, 8),)](x, a, b, rows, H=hidden, BR=8, BH=triton.next_power_of_2(hidden),
                                                  num_warps=8)
    return a, b


@_deinterleave.register_fake
def _(x):
    shape = (*x.shape[:-1], x.size(-1) // 2)
    return x.new_empty(shape), x.new_empty(shape)


class _RoutedExpertsQuack(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weights, w_gate, w_up, w_down, w13, src, order, position, ends):
        ctx.fused, ctx.cached = w_gate is None, w13 is not None
        if w13 is None:
            w13 = interleave_gate_up(w_gate, w_up)
        cu = F.pad(ends, (1, 0))
        h13, act = torch.ops.ohara.moe_quack_up(x, w13, src, cu)
        y = torch.ops.ohara.moe_quack_down(act, w_down, cu)
        ctx.save_for_backward(x, weights, w_gate, w_up, w_down, w13 if ctx.cached else None, src, order,
                              position, cu, h13)
        return torch.ops.ohara.moe_gather_sum(y, position, weights)

    @staticmethod
    def backward(ctx, grad):
        x, weights, w_gate, w_up, w_down, w13, src, order, position, cu, h13 = ctx.saved_tensors
        grad = grad.contiguous()
        dh13, aw, dscale = torch.ops.ohara.moe_quack_dact(grad, w_down, h13, weights.reshape(-1)[order], src, cu)
        dweights = torch.empty_like(dscale).index_copy_(0, order.long(), dscale).view_as(weights)
        dw_down = torch.ops.ohara.moe_quack_wgrad(grad, aw, src, cu, True)
        dw13 = torch.ops.ohara.moe_quack_wgrad(x, dh13, src, cu, False)
        if w13 is None:
            w13 = interleave_gate_up(w_gate, w_up)
        dx = torch.ops.ohara.moe_gather_sum(torch.ops.ohara.moe_quack_down(dh13, w13.transpose(1, 2), cu),
                                            position, None)
        if ctx.fused:  # the interleaved parameter takes the GEMM's output as its gradient: no split
            return dx, dweights.to(weights.dtype), None, None, dw_down, dw13, None, None, None, None
        dw_gate, dw_up = torch.ops.ohara.moe_deinterleave(dw13)
        return dx, dweights.to(weights.dtype), dw_gate, dw_up, dw_down, None, None, None, None, None


def interleave_gate_up(w_gate: torch.Tensor, w_up: torch.Tensor) -> torch.Tensor:
    """(E, d, h) x 2 -> (E, d, 2h) with gate and up in alternating columns (the quack layout)."""
    return torch.stack((w_gate, w_up), -1).flatten(-2)


def gate_up_cache(w_gate: torch.Tensor, w_up: torch.Tensor, backend: str = "auto") -> torch.Tensor:
    """The fused gate/up copy ``routed_experts(..., w13=)`` expects for ``backend``; build it once per
    optimizer step (weights are constant across micro-batches)."""
    if _resolve_backend(backend, w_gate.device) == "quack":
        return interleave_gate_up(w_gate.detach(), w_up.detach())
    return fuse_gate_up(w_gate.detach(), w_up.detach())


def _resolve_backend(backend, device):
    if backend == "auto":
        return "quack" if quack_available(device) else "torch"
    if backend == "quack" and not quack_available(device):
        raise RuntimeError("quack grouped GEMMs need quack-kernels and a SM90+ GPU")
    return backend


def routed_experts(x: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor, w_gate: torch.Tensor,
                   w_up: torch.Tensor, w_down: torch.Tensor, w13: torch.Tensor | None = None,
                   backend: str = "auto") -> torch.Tensor:
    """Weighted sum of each token's top-k SwiGLU experts, all experts local (no EP).

    x: (T, d); indices/weights: (T, k) expert ids and router weights; w_gate/w_up: (E, d, h);
    w_down: (E, h, d). Computes in the autocast dtype if autocast is on, else w_gate's dtype. ``w13``: optional ``gate_up_cache(w_gate, w_up, backend)`` made once per
    optimizer step (not differentiated: gradients go to w_gate/w_up). ``backend``: "quack" (fused
    gathers and SwiGLU in the GEMMs), "torch" (torch._grouped_mm and Triton glue), or "auto"
    (quack when installed on SM90+). Keep BF16 weights so nothing is cast per call; FP32
    accumulation; returns the compute dtype. Sync-free, deterministic, fullgraph-compilable.
    """
    tokens, k = indices.shape
    dtype = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else w_gate.dtype
    w_gate, w_up, w_down = (w.to(dtype) for w in (w_gate, w_up, w_down))  # no-ops for BF16 weights
    order, position, ends = sorted_pairs(indices, w_gate.size(0))
    fn = _RoutedExpertsQuack if _resolve_backend(backend, x.device) == "quack" else _RoutedExperts
    return fn.apply(x.to(dtype).contiguous(), weights.float().contiguous(), w_gate, w_up, w_down,
                    w13, order // k, order, position, ends)


def routed_experts_w13(x: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor, w13: torch.Tensor,
                       w_down: torch.Tensor, backend: str = "auto") -> torch.Tensor:
    """``routed_experts`` for a single gate/up parameter ``w13`` (E, d, 2h) stored interleaved
    (column 2j is gate j, 2j+1 is up j; ``interleave_gate_up``). quack reads it as is and writes
    its gradient straight from the wgrad GEMM: no per-step cache, no gradient split copy.
    The torch backend permutes to [gate | up] per call (fallback only)."""
    tokens, k = indices.shape
    dtype = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else w13.dtype
    w13, w_down = w13.to(dtype), w_down.to(dtype)
    order, position, ends = sorted_pairs(indices, w13.size(0))
    fn = _RoutedExpertsQuack if _resolve_backend(backend, x.device) == "quack" else _RoutedExperts
    return fn.apply(x.to(dtype).contiguous(), weights.float().contiguous(), None, None, w_down, w13, order // k,
                    order, position, ends)


def sorted_pairs(indices: torch.Tensor, num_experts: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stable expert sort of the (token, slot) pairs: order (T*k,) int32 pair of each sorted row,
    position (T, k) sorted row of each pair, ends (E,) int32 cumulative expert ends. Sync-free."""
    key_dtype = torch.int16 if num_experts <= torch.iinfo(torch.int16).max else torch.int32
    keys, order = torch.sort(indices.reshape(-1).to(key_dtype), stable=True)
    position = torch.empty_like(order)
    position[order] = torch.arange(order.numel(), device=order.device)
    ends = torch.searchsorted(keys, torch.arange(num_experts, device=keys.device, dtype=key_dtype), right=True)
    return order.to(torch.int32), position.view(indices.shape), ends.to(torch.int32)


# -- router top-k --------------------------------------------------------------------------------

if triton is not None:

    @triton.jit(do_not_specialize=no_specialize('T'))
    def _topk_kernel(X, VALUES, INDICES, T, N, K: tl.constexpr, BR: tl.constexpr, BN: tl.constexpr):
        rows = tl.program_id(0) * BR + tl.arange(0, BR)
        cols = tl.arange(0, BN)
        live = rows < T
        x = tl.load(X + rows.to(tl.int64)[:, None] * N + cols[None, :], live[:, None] & (cols < N)[None, :],
                    float("-inf")).to(tl.float32)
        for j in tl.static_range(K):
            value, index = tl.max(x, 1, return_indices=True, return_indices_tie_break_left=True)
            tl.store(VALUES + rows * K + j, value, live)
            tl.store(INDICES + rows * K + j, index.to(tl.int64), live)
            x = tl.where(cols[None, :] == index[:, None], float("-inf"), x)


TOPK_ROWS = 16


@torch.library.custom_op("ohara::moe_topk", mutates_args=())
def _topk_op(scores: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    if not scores.is_cuda or scores.size(-1) > 1024:
        return torch.topk(scores, k, dim=-1)
    rows, n = scores.shape
    values = scores.new_empty(rows, k)
    indices = torch.empty(rows, k, device=scores.device, dtype=torch.int64)
    if rows:
        _topk_kernel[(triton.cdiv(rows, TOPK_ROWS),)](scores, values, indices, rows, n, K=k, BR=TOPK_ROWS,
                                                     BN=triton.next_power_of_2(n), num_warps=4)
    return values, indices


@_topk_op.register_fake
def _(scores, k):
    return scores.new_empty(scores.size(0), k), scores.new_empty(scores.size(0), k, dtype=torch.int64)


def _topk_backward(ctx, grad_values, grad_indices):
    return torch.zeros(ctx.shape, device=grad_values.device, dtype=grad_values.dtype).scatter(
        -1, ctx.indices, grad_values), None


def _topk_setup(ctx, inputs, output):
    ctx.shape, ctx.indices = inputs[0].shape, output[1]


_topk_op.register_autograd(_topk_backward, setup_context=_topk_setup)


def topk(scores: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``torch.topk(scores, k, dim=-1)`` (sorted, ties to the lower index) for (T, E) router scores,
    E <= 1024: one pass in registers instead of torch's radix select (0.31 ms at 32k x 256 x 9 on
    GB300)."""
    return torch.ops.ohara.moe_topk(scores.contiguous(), k)


# -- FP8 hooks: MXFP8 outputs for the low-precision path (ohara/kernels/moe_fp8.py, W20) -----------
#
# Same format as ``moe_fp8.moe_gather_quantize``: E4M3 data, 1x32 blocks along the row (RCEIL E8M0
# exponents), scales written straight into cuBLAS's 128x4-swizzled layout at scale row ``srow`` of
# each sorted row, every expert group starting at a multiple of 128 scale rows (``mx_group_rows``).

if triton is not None:

    @triton.jit
    def mx_exponent(amax):
        """Bit-exact RCEIL E8M0 exponent ceil(log2(amax / 448)) clamped to [-127, 127] (as
        ``moe_fp8.mx_quantize`` in torch: IEEE division, no approximate log2), and 2^-exponent."""
        bits = tl.math.div_rn(amax, 448.0).to(tl.int32, bitcast=True)
        field = (bits >> 23) & 0xFF
        exponent = tl.where(field == 0, -127, field - 127 + ((bits & 0x7FFFFF) != 0).to(tl.int32))
        exponent = tl.minimum(tl.maximum(exponent, -127), 127)
        return exponent, ((127 - exponent) << 23).to(tl.float32, bitcast=True)

    @triton.jit(do_not_specialize=no_specialize('P'))
    def _swiglu_quantize_kernel(H13, SROW, OB, OQ, OE, P, H: tl.constexpr, C: tl.constexpr, CP: tl.constexpr,
                                BR: tl.constexpr, BH: tl.constexpr):
        rows = tl.program_id(0) * BR + tl.arange(0, BR)
        live = rows < P
        cols = tl.arange(0, BH)
        mask = live[:, None] & (cols < H)[None, :]
        base = rows.to(tl.int64)[:, None] * (2 * H) + cols[None, :]
        gate = tl.load(H13 + base, mask, 0.0).to(tl.float32)
        up = tl.load(H13 + base + H, mask, 0.0).to(tl.float32)
        act = (gate * tl.sigmoid(gate) * up).to(OB.dtype.element_ty)
        out = rows.to(tl.int64)[:, None] * H + cols[None, :]
        tl.store(OB + out, act, mask)
        blocks = tl.reshape(act.to(tl.float32), (BR, BH // 32, 32))
        amax = tl.maximum(tl.max(tl.abs(blocks), 2), 2.0**-126)
        exponent, inverse = mx_exponent(amax)
        q = tl.clamp(blocks * inverse[:, :, None], -448.0, 448.0)
        tl.store(OQ + out, tl.reshape(q, (BR, BH)).to(OQ.dtype.element_ty), mask)
        srow = tl.load(SROW + rows, live, 0).to(tl.int64)
        c = tl.arange(0, BH // 32)
        cmask = live[:, None] & (c < C)[None, :]
        tile = (srow // 128)[:, None] * (CP // 4) + (c // 4)[None, :]
        inner = ((srow % 32) * 16 + ((srow % 128) // 32) * 4)[:, None] + (c % 4)[None, :]
        tl.store(OE + tile * 512 + inner, (exponent + 127).to(tl.uint8), cmask)


@torch.library.custom_op("ohara::moe_swiglu_quantize", mutates_args=())
def _swiglu_quantize(h13: torch.Tensor, srow: torch.Tensor,
                     scale_rows: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SwiGLU of [gate | up] rows -> act (BF16, as ``moe_swiglu``), act in 1x32 MXFP8 (E4M3), and its
    E8M0 exponents at swizzled scale row ``srow`` of a (scale_rows, ceil4(h/32)) uint8 tensor."""
    rows, hidden = h13.size(0), h13.size(1) // 2
    if hidden % 32:
        raise ValueError("MXFP8 needs the expert width to be a multiple of 32")
    c = hidden // 32
    cp = -(-c // 4) * 4
    if not h13.is_cuda:
        from ohara.kernels.moe_fp8 import mx_quantize, swizzle  # format owner; lazy (it imports this module)
        act = _swiglu_op(h13)
        q, e = mx_quantize(act)
        dense = e.new_zeros(scale_rows, c).index_copy_(0, srow.long(), e)
        return act, q, swizzle(dense).view(scale_rows, cp)
    act = h13.new_empty(rows, hidden)
    q = torch.empty(rows, hidden, dtype=torch.float8_e4m3fn, device=h13.device)
    e = torch.zeros(scale_rows, cp, dtype=torch.uint8, device=h13.device)
    if rows:
        _swiglu_quantize_kernel[(triton.cdiv(rows, 8),)](h13, srow, act, q, e, rows, H=hidden, C=c, CP=cp, BR=8,
                                                         BH=triton.next_power_of_2(hidden), num_warps=8)
    return act, q, e


@_swiglu_quantize.register_fake
def _(h13, srow, scale_rows):
    rows, hidden = h13.size(0), h13.size(1) // 2
    cp = -(-(hidden // 32) // 4) * 4
    return (h13.new_empty(rows, hidden), h13.new_empty(rows, hidden, dtype=torch.float8_e4m3fn),
            h13.new_empty(scale_rows, cp, dtype=torch.uint8))


def swiglu_quantize(h13: torch.Tensor, srow: torch.Tensor, scale_rows: int):
    """``moe_swiglu`` that also emits the down projection's MXFP8 input in one pass (see the op)."""
    return torch.ops.ohara.moe_swiglu_quantize(h13.contiguous(), srow, scale_rows)


def group_padding(ends: torch.Tensor, rows: int, multiple: int = 128) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Expert groups padded to a multiple of ``multiple`` rows, sync-free.

    Returns dest (rows,) int32, the padded row of each sorted row; padded ends (E,) int32; and a
    static padded row count (rows + E * (multiple - 1), rounded up to ``multiple``). Use dest as
    the scale row (``srow``) of ``swiglu_quantize`` / ``moe_gather_quantize`` (data unpadded,
    scales per-group aligned, total = scale_rows), or as the destination row for grouped GEMMs
    that need aligned groups (padding rows past each group's count are zero).
    """
    counts = torch.diff(ends, prepend=ends.new_zeros(1))
    padded = (counts + multiple - 1) // multiple * multiple
    padded_ends = padded.cumsum(0).to(torch.int32)
    row = torch.arange(rows, device=ends.device, dtype=ends.dtype)
    expert = torch.searchsorted(ends, row, right=True).clamp_max(ends.numel() - 1)
    dest = row + (padded_ends - padded - (ends - counts))[expert]
    total = -(-(rows + ends.numel() * (multiple - 1)) // multiple) * multiple
    return dest.to(torch.int32), padded_ends, total
