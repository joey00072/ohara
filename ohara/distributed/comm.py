"""Expert-parallel dispatch and combine for top-k MoE.

Experts are split into contiguous blocks over the EP group (rank r owns global experts
[r*ne, (r+1)*ne)). Every backend has the same interface:

    comm = ExpertComm(group, num_experts, backend="auto", pad_multiple=1)
    plan = comm.plan(indices)                      # sort pairs, start the count exchange
    pending = comm.dispatch(x, weights, plan, async_op=True)
    shared = shared_expert(x)                      # overlaps the transfer
    rows, offsets, handle = pending.wait()         # (R, d) grouped by local expert
    y = grouped_expert_ffn(rows, w13_local, w2_local, offsets)
    out = comm.combine(y, handle) + shared         # weighted sum per source token

Sorting (token, expert) pairs by global expert also sorts them by owner rank, so the
send side is the single-GPU permutation (ohara.kernels.moe); receivers regroup their
(source, expert) blocks expert-major, optionally padding each expert to ``pad_multiple``
rows (32/128 for MXFP8 grouped GEMMs; padding rows are zero and get zero gradient).
Router weights stay at the source and are applied in combine, in FP32.

Backends (``backend="auto"`` resolves to the first one that works, see ``resolve_backend``):
  ``nccl``           all_to_all_single with exact splits. Dropless. Needs the splits on the
                     host: one D2H copy per layer forward, started by ``plan`` so the wait
                     hides behind other work; backward reuses the splits.
  ``nccl_dedup``     as ``nccl``, but a token goes once to each destination rank (not once per
                     expert) with its router weights; the receiver expands it to its local
                     experts and sums their weighted outputs before sending one row back.
                     Top-8 over 256 experts: ~2.2x fewer bytes at EP=4, ~1.5x at EP=8.
  ``nccl_capacity``  all_to_all_single with a fixed ``capacity`` rows per (source, dest) pair
                     of ranks and no size exchange on the host: sync-free and CUDA-graph
                     capturable. Pairs past the capacity are dropped (``plan.dropped``).
  ``symm``           torch symmetric memory (NVSHMEM) ``all_to_all_vdev``: device-side splits,
                     no padding traffic, same capacity/drop rule as ``nccl_capacity``.
  ``hybridep``       DeepEP HybridEP (out-of-tree build, docs/pretrain/kernels_moe.md). Sends
                     each token once per destination rank and expands it on arrival.
With a group of size 1 (or None) every backend is the local permutation only.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import torch
import torch.distributed as dist

from ohara.kernels.moe import RoutePlan, _Permute, combine, permute, route_plan

BACKENDS = ("nccl", "nccl_dedup", "nccl_capacity", "symm", "hybridep")


def _world(group) -> tuple[int, int]:
    if group is None or not dist.is_initialized():
        return 1, 0
    return dist.get_world_size(group), dist.get_rank(group)


def backend_available(backend: str, group=None, device: torch.device | None = None) -> bool:
    """Whether ``backend`` can run here (process group type, device, optional packages)."""
    world, _ = _world(group)
    if backend not in BACKENDS:
        return False
    if world == 1 or backend.startswith("nccl"):
        return True
    cuda = (device is None or device.type == "cuda") and torch.cuda.is_available()
    if not cuda or dist.get_backend(group) != "nccl":
        return False
    if backend == "symm":
        try:
            import torch.distributed._symmetric_memory as symm

            return symm.is_nvshmem_available() and hasattr(torch.ops.symm_mem, "all_to_all_vdev")
        except (ImportError, AttributeError, RuntimeError):
            return False
    try:
        from deep_ep import HybridEPBuffer  # noqa: F401
    except ImportError:
        return False
    return True


def resolve_backend(backend: str, group=None, device: torch.device | None = None,
                    order: tuple[str, ...] = ("nccl",)) -> str:
    """``auto`` -> the first available backend of ``order``; an unavailable explicit backend
    falls back to ``nccl`` with a warning. The default order is ``nccl`` only: it is the fastest
    measured layer on GB300 at our shapes (docs/pretrain/kernels_moe.md)."""
    if backend == "auto":
        return next((b for b in order if backend_available(b, group, device)), "nccl")
    if backend not in BACKENDS:
        raise ValueError(f"unknown EP backend {backend!r}; choose from auto, {', '.join(BACKENDS)}")
    if not backend_available(backend, group, device):
        warnings.warn(f"EP backend {backend!r} is unavailable here; falling back to 'nccl'", stacklevel=2)
        return "nccl"
    return backend


# -- autograd building blocks ------------------------------------------------------------------


class _AllToAll(torch.autograd.Function):
    """Variable-row all_to_all_single; backward is the reverse exchange. With ``pending`` (a
    list) the forward is asynchronous and its Work is appended there: wait before reading."""

    @staticmethod
    def forward(ctx, x, send, recv, group, pending):
        ctx.send, ctx.recv, ctx.group = send, recv, group
        out = x.new_empty((sum(recv), *x.shape[1:]))
        work = dist.all_to_all_single(out, x.contiguous(), recv, send, group=group, async_op=pending is not None)
        if pending is not None:
            pending.append(work)
        return out

    @staticmethod
    def backward(ctx, grad):
        out = grad.new_empty((sum(ctx.send), *grad.shape[1:]))
        dist.all_to_all_single(out, grad.contiguous(), ctx.send, ctx.recv, group=ctx.group)
        return out, None, None, None, None


def _place_rows(x, dest, rows):
    out = x.new_empty((rows, *x.shape[1:])) if rows == x.size(0) else x.new_zeros((rows, *x.shape[1:]))
    return out.index_copy_(0, dest, x)


class _Place(torch.autograd.Function):
    """out[dest[i]] = x[i] into ``rows`` rows (zeros elsewhere); backward gathers."""

    @staticmethod
    def forward(ctx, x, dest, rows):
        ctx.save_for_backward(dest)
        return _place_rows(x, dest, rows)

    @staticmethod
    def backward(ctx, grad):
        (dest,) = ctx.saved_tensors
        return grad.index_select(0, dest), None, None


class _Take(torch.autograd.Function):
    """x[dest]; backward places the gradient back (zeros on rows not taken)."""

    @staticmethod
    def forward(ctx, x, dest):
        ctx.save_for_backward(dest)
        ctx.rows = x.size(0)
        return x.index_select(0, dest)

    @staticmethod
    def backward(ctx, grad):
        (dest,) = ctx.saved_tensors
        return _place_rows(grad, dest, ctx.rows), None


def _grouped_layout(counts, block_start, rows, pad):
    """Regroup received rows expert-major.

    counts (blocks, ne): rows per (source block, local expert); block b's rows start at
    ``block_start[b]`` of a buffer of ``rows`` rows, ordered by expert within the block;
    rows outside every block are unused. Returns ``dest`` (rows,) into a buffer of ``total``
    rows where each expert's rows are contiguous and padded to a multiple of ``pad``,
    ``offsets`` (ne,) int32 cumulative ends, and ``total`` (static). Unused rows go past
    offsets[-1]. Sync-free: everything but ``total`` stays on the device.
    """
    blocks, ne = counts.shape
    device = counts.device
    per_expert = counts.sum(0)
    padded = (per_expert + pad - 1) // pad * pad
    ends = padded.cumsum(0)
    target = (ends - padded)[None, :] + counts.cumsum(0) - counts  # (blocks, ne) start in the output
    flat_end = (block_start[:, None] + counts.cumsum(1)).reshape(-1)
    flat_start = flat_end - counts.reshape(-1)
    i = torch.arange(rows, device=device)
    pair = torch.searchsorted(flat_end, i, right=True).clamp_max(blocks * ne - 1)
    used = i >= flat_start[pair]
    used &= i < flat_end[pair]
    spare = ends[-1] + torch.cumsum(~used, 0) - 1
    dest = torch.where(used, target.reshape(-1)[pair] + i - flat_start[pair], spare)
    total = rows + (ne * (pad - 1) if pad > 1 else 0)
    return dest, ends.to(torch.int32), total


# -- symmetric memory (NVSHMEM) transport ------------------------------------------------------

_SYMM: dict = {}


def _symm_buffers(group, rows, dim, dtype, device):
    import torch.distributed._symmetric_memory as symm

    if not _SYMM:
        symm.set_backend("NVSHMEM")  # before the first symmetric allocation of the process
    key = (group.group_name, dim, dtype)
    ring = _SYMM.get(key)
    if ring is None or ring["rows"] < rows:
        world = dist.get_world_size(group)
        make = lambda *shape, dt=dtype: symm.empty(*shape, dtype=dt, device=device)  # noqa: E731
        ring = _SYMM[key] = {"rows": rows, "step": 0, "sets": [
            (make(rows, dim), make(rows, dim), make(world, dt=torch.int64), make(2, world, dt=torch.int64))
            for _ in range(2)]}
    ring["step"] += 1
    return ring["sets"][ring["step"] % 2]


def _symm_exchange(x, splits, rows, group):
    """all_to_all_vdev: x's leading rows go to peers by ``splits`` (device); the output has
    ``rows`` rows, packed by source. Returns (out, received splits)."""
    inp, out, in_splits, out_so = _symm_buffers(group, max(rows, x.size(0)), x.size(1), x.dtype, x.device)
    inp[: x.size(0)].copy_(x)
    in_splits.copy_(splits)
    torch.ops.symm_mem.all_to_all_vdev(inp, out, in_splits, out_so, group.group_name)
    return out[:rows].clone(), out_so[0].clone()


class _SymmAllToAll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, splits, rows, group):
        out, received = _symm_exchange(x, splits, rows, group)
        ctx.received, ctx.rows, ctx.group = received, x.size(0), group
        ctx.mark_non_differentiable(received)
        return out, received

    @staticmethod
    def backward(ctx, grad, _):
        out, _ = _symm_exchange(grad.contiguous(), ctx.received, ctx.rows, ctx.group)
        return out, None, None, None


# -- plan / dispatch / combine -----------------------------------------------------------------


@dataclass
class DispatchPlan:
    route: RoutePlan | None
    indices: torch.Tensor
    num_experts: int
    group: object
    world: int
    num_local: int
    backend: str
    pad_multiple: int
    capacity: int = 0  # rows per (source, dest) rank pair, capacity backends
    recv_counts: torch.Tensor | None = None  # (world, ne) pairs received per (source, local expert)
    host_counts: torch.Tensor | None = None  # pinned (2, world): send / recv rows per peer (nccl)
    ready: torch.cuda.Event | None = None
    send_dest: torch.Tensor | None = None  # sorted pair -> send-buffer row, capacity backends
    send_splits: torch.Tensor | None = None  # (world,) rows sent per peer (device), symm
    position: torch.Tensor | None = None  # (T, k) send-buffer row of each pair, -1 if dropped
    dropped: torch.Tensor | None = None  # () pairs dropped on this rank (device), capacity backends
    unit: torch.Tensor | None = None  # (T, k) send row of each pair's (token, dest rank) unit, nccl_dedup
    unit_source: torch.Tensor | None = None  # (T*k,) token of each unit (first U valid), nccl_dedup


@dataclass
class DispatchHandle:
    plan: DispatchPlan
    weights: torch.Tensor | None = None
    send: list[int] | None = None
    recv: list[int] | None = None
    dest: torch.Tensor | None = None  # received row -> row of the grouped layout
    hybrid: object = None
    scores: torch.Tensor | None = None
    unit_weights: torch.Tensor | None = None  # (U_recv, k) received router weights, nccl_dedup
    unit_position: torch.Tensor | None = None  # (U_recv, k) grouped row of each received pair or -1


@dataclass
class Pending:
    """An in-flight transfer: ``wait()`` makes the current stream wait for it (the host does not
    block) and returns the result. Enqueue independent work before calling it to overlap."""

    finish: object
    works: list = field(default_factory=list)

    def wait(self):
        for work in self.works:
            work.wait()
        return self.finish()


_PINNED: dict = {}


def _pinned(like: torch.Tensor) -> torch.Tensor:
    """A host staging buffer from a small ring; pinned allocation itself would stall the GPU."""
    key = (tuple(like.shape), like.dtype)
    ring, step = _PINNED.setdefault(key, ([torch.empty(like.shape, dtype=like.dtype, pin_memory=True)
                                           for _ in range(8)], [0]))
    step[0] += 1
    return ring[step[0] % len(ring)]


def default_capacity(tokens: int, k: int, world: int, capacity_factor: float, multiple: int = 8) -> int:
    """Rows per (source, dest) rank pair: ``capacity_factor`` x the balanced share T*k/world."""
    return max(multiple, math.ceil(capacity_factor * tokens * k / world / multiple) * multiple)


def moe_dispatch_plan(indices: torch.Tensor, num_experts: int, group=None, *, backend: str = "nccl",
                      pad_multiple: int = 1, capacity_factor: float = 2.0,
                      capacity: int | None = None) -> DispatchPlan:
    """Sort pairs and start the count exchange (and, for ``nccl``, the counts' copy to the host).

    For the capacity backends every rank must use the same ``capacity`` (default: from
    ``capacity_factor`` and this rank's token count, so equal micro-batches give equal values).
    """
    world, _ = _world(group)
    if num_experts % world:
        raise ValueError(f"{num_experts} experts do not split over an EP group of {world}")
    if backend not in BACKENDS:
        raise ValueError(f"unknown EP backend {backend!r}")
    if pad_multiple < 1:
        raise ValueError("pad_multiple must be >= 1")
    if world == 1:
        backend = "nccl"
    route = route_plan(indices, num_experts) if backend not in ("hybridep", "nccl_dedup") else None
    plan = DispatchPlan(route, indices, num_experts, group, world, num_experts // world, backend, pad_multiple)
    if backend == "nccl_dedup" and world == 1:
        plan.route, plan.backend = route_plan(indices, num_experts), "nccl"
    if world == 1 or backend == "hybridep":
        return plan
    if backend == "nccl_dedup":
        return _dedup_plan(plan, indices)
    send_counts = route.counts.view(world, plan.num_local)
    if backend == "nccl":
        plan.recv_counts = torch.empty_like(send_counts)
        dist.all_to_all_single(plan.recv_counts, send_counts, group=group)
        _start_host_copy(plan, torch.stack((send_counts.sum(1), plan.recv_counts.sum(1))))
        return plan
    # Capacity backends: keep the first ``capacity`` pairs (lowest experts first) per dest rank.
    tokens, k = indices.shape
    cap = plan.capacity = capacity or default_capacity(tokens, k, world, capacity_factor)
    kept = send_counts.cumsum(1).clamp_max(cap)
    kept = torch.diff(kept, dim=1, prepend=kept.new_zeros(world, 1))
    totals = kept.sum(1)
    plan.dropped = route.counts.sum() - totals.sum()
    rank_start = route.counts.view(world, -1).sum(1).cumsum(0)
    rank_start = rank_start - route.counts.view(world, -1).sum(1)
    if backend == "nccl_capacity":
        block = torch.arange(world, device=indices.device) * cap
    else:
        plan.send_splits = totals
        block = totals.cumsum(0) - totals
    rank = torch.repeat_interleave(torch.arange(world, device=indices.device),
                                   route.counts.view(world, -1).sum(1), output_size=tokens * k)
    slot = torch.arange(tokens * k, device=indices.device) - rank_start[rank]
    plan.send_dest = torch.where(slot < cap, block[rank] + slot, -1)
    plan.position = plan.send_dest[route.position]
    plan.recv_counts = torch.empty_like(kept)
    dist.all_to_all_single(plan.recv_counts, kept, group=group)
    return plan


def _start_host_copy(plan, sizes):
    if sizes.is_cuda:
        plan.host_counts = _pinned(sizes)
        plan.host_counts.copy_(sizes, non_blocking=True)
        plan.ready = torch.cuda.Event()
        plan.ready.record()
    else:
        plan.host_counts = sizes


def _dedup_plan(plan, indices):
    """Units are (token, dest rank) pairs, ordered rank-major then by token. Sync-free."""
    world, ne = plan.world, plan.num_local
    tokens, k = indices.shape
    owner = indices.div(ne, rounding_mode="floor")
    first = torch.ones_like(owner, dtype=torch.bool)  # first slot of each (token, rank) unit
    for j in range(1, k):
        first[:, j] = (owner[:, :j] != owner[:, j : j + 1]).all(1)
    token = torch.arange(tokens, device=indices.device)[:, None].expand(tokens, k)
    key = (owner * tokens + token).reshape(-1)
    present = torch.zeros(world * tokens, device=indices.device, dtype=torch.int32).scatter_(0, key, 1)
    plan.unit = (present.cumsum(0) - 1)[key].view(tokens, k)
    plan.position = torch.where(first, plan.unit, -1)
    plan.unit_source = torch.zeros(tokens * k, device=indices.device, dtype=torch.long).scatter_(
        0, plan.unit.reshape(-1), token.reshape(-1))
    pairs = torch.zeros(plan.num_experts, device=indices.device, dtype=torch.long)
    pairs.scatter_add_(0, indices.reshape(-1), torch.ones_like(key))
    send = torch.cat((pairs.view(world, ne), present.view(world, tokens).sum(1, dtype=torch.long)[:, None]), 1)
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=plan.group)
    plan.recv_counts = recv[:, :ne]
    _start_host_copy(plan, torch.cat((send[:, ne], recv[:, ne], plan.recv_counts.sum().view(1))))
    return plan


def _dedup_dispatch(x, weights, plan, async_op):
    world, ne, k = plan.world, plan.num_local, plan.indices.size(1)
    if plan.ready is not None:
        plan.ready.synchronize()
    sizes = plan.host_counts.tolist()
    handle = DispatchHandle(plan, weights, send=sizes[:world], recv=sizes[world : 2 * world])
    units, pairs = sum(handle.send), sizes[-1]
    rows = _Permute.apply(x, plan.unit_source[:units], plan.position)
    # Per unit, its token's k slots: router weight and local expert id (or 0 / -1 elsewhere).
    slot = (plan.unit * k + torch.arange(k, device=x.device)).reshape(-1)
    owner = plan.indices.div(ne, rounding_mode="floor")
    unit_w = weights.float().new_zeros(units * k).scatter(0, slot, weights.float().reshape(-1))
    unit_id = torch.full((units * k,), -1.0, device=x.device).scatter_(
        0, slot, (plan.indices - owner * ne).reshape(-1).float())
    meta = torch.cat((unit_w.view(units, k), unit_id.view(units, k)), 1)
    pending = Pending(None)
    works = pending.works if async_op else None
    received = _AllToAll.apply(rows, handle.send, handle.recv, plan.group, works)
    meta = _AllToAll.apply(meta, handle.send, handle.recv, plan.group, works)

    def finish():
        ids = meta[:, k:].long()
        valid = ids >= 0
        route = route_plan(torch.where(valid, ids, ne), ne + 1)
        position = torch.where(valid, route.position, -1)
        grouped = _Permute.apply(received, route.source[:pairs], position)
        offsets = route.offsets[:ne]
        if plan.pad_multiple > 1:
            dest, offsets, total = _grouped_layout(route.counts[:ne][None], route.counts.new_zeros(1), pairs,
                                                   plan.pad_multiple)
            grouped = _Place.apply(grouped, dest, total)
            position = torch.where(valid, dest[position.clamp_min(0)], -1)
        handle.unit_weights, handle.unit_position = meta[:, :k], position
        return grouped, offsets, handle

    if async_op:
        pending.finish = finish
        return pending
    return finish()


def _dedup_combine(rows, handle, out_dtype, async_op):
    plan = handle.plan
    unit_rows = combine(rows, handle.unit_weights, handle.unit_position, exact=False)
    pending = Pending(None)
    back = _AllToAll.apply(unit_rows, handle.recv, handle.send, plan.group, pending.works if async_op else None)
    ones = back.new_ones(plan.position.shape, dtype=torch.float32)

    def finish():
        return combine(back, ones, plan.position, out_dtype, exact=False)

    if async_op:
        pending.finish = finish
        return pending
    return finish()


def moe_dispatch(x: torch.Tensor, weights: torch.Tensor, plan: DispatchPlan, *, async_op: bool = False):
    """Send each token to the ranks owning its experts.

    x: (T, d); weights: (T, k) router weights (kept at the source; gradients flow to them in
    combine). Returns ``(rows, offsets, handle)``, or a ``Pending`` whose ``wait()`` returns them
    when ``async_op``. rows (R, d) are grouped by local expert; offsets (ne,) int32 are cumulative
    ends for ``grouped_expert_ffn``. Rows at or past offsets[-1] are zero.
    """
    if plan.backend == "hybridep":
        result = _hybrid_dispatch(x, weights, plan)
        return Pending(lambda: result) if async_op else result
    if plan.backend == "nccl_dedup":
        return _dedup_dispatch(x, weights, plan, async_op)
    rows = permute(x, plan.route)
    handle = DispatchHandle(plan, weights)
    if plan.world == 1:
        if plan.pad_multiple == 1:
            result = rows, plan.route.offsets, handle
        else:
            handle.dest, offsets, total = _grouped_layout(
                plan.route.counts[None], plan.route.counts.new_zeros(1), rows.size(0), plan.pad_multiple)
            result = _Place.apply(rows, handle.dest, total), offsets, handle
        return Pending(lambda: result) if async_op else result
    if plan.backend == "nccl":
        if plan.ready is not None:
            plan.ready.synchronize()
        handle.send, handle.recv = (row.tolist() for row in plan.host_counts)
        block = plan.recv_counts.sum(1)
        block = block.cumsum(0) - block
        recv_rows = sum(handle.recv)
    else:
        cap = plan.capacity
        # Dropped pairs land on one spare row past the send buffer, sliced away.
        dest = torch.where(plan.send_dest >= 0, plan.send_dest, plan.world * cap)
        rows = _Place.apply(rows, dest, plan.world * cap + 1)[: plan.world * cap]
        handle.send = handle.recv = [cap] * plan.world
        recv_rows = plan.world * cap
        block = plan.recv_counts.sum(1)
        block = torch.arange(plan.world, device=x.device) * cap if plan.backend == "nccl_capacity" else \
            block.cumsum(0) - block
    pending = Pending(None)
    if plan.backend == "symm":
        received, _ = _SymmAllToAll.apply(rows[: x.size(0) * plan.indices.size(1)], plan.send_splits,
                                          recv_rows, plan.group)
    else:
        received = _AllToAll.apply(rows, handle.send, handle.recv, plan.group, pending.works if async_op else None)
    # Received rows arrive in (source, expert) blocks; regroup them expert-major.
    handle.dest, offsets, total = _grouped_layout(plan.recv_counts, block, recv_rows, plan.pad_multiple)

    def finish():
        return _Place.apply(received, handle.dest, total), offsets, handle

    if async_op:
        pending.finish = finish
        return pending
    return finish()


def moe_combine(rows: torch.Tensor, handle: DispatchHandle, *, out_dtype: torch.dtype | None = None,
                async_op: bool = False):
    """Return expert outputs to their source tokens: out[t] = sum_j w[t, j] * y[t, j], summed in
    FP32 into ``out_dtype`` (default rows' dtype). Pairs dropped by a capacity contribute zero."""
    plan = handle.plan
    if plan.backend == "hybridep":
        out = _hybrid_combine(rows, handle)
        out = out if out_dtype is None else out.to(out_dtype)
        return Pending(lambda: out) if async_op else out
    if plan.backend == "nccl_dedup":
        return _dedup_combine(rows, handle, out_dtype, async_op)
    if handle.dest is not None:
        rows = _Take.apply(rows, handle.dest)
    pending = Pending(None)
    position, exact = plan.route.position, True  # every returned row belongs to exactly one pair
    if plan.world > 1:
        if plan.backend == "symm":
            rows, _ = _SymmAllToAll.apply(rows, plan.recv_counts.sum(1), plan.indices.numel(), plan.group)
        else:
            rows = _AllToAll.apply(rows, handle.recv, handle.send, plan.group, pending.works if async_op else None)
        if plan.backend != "nccl":
            position, exact = plan.position, False

    def finish():
        return combine(rows, handle.weights, position, out_dtype, exact)

    if async_op:
        pending.finish = finish
        return pending
    return finish()


# -- HybridEP backend ---------------------------------------------------------------------------

_HYBRID: dict = {}


def _hybrid_buffer(group, dim, tokens, num_local):
    from deep_ep import HybridEPBuffer

    key = (id(group), dim, num_local)
    buffer = _HYBRID.get(key)
    if buffer is None or buffer.configurer.buffer_config.max_num_of_tokens_per_rank < tokens:
        buffer = _HYBRID[key] = HybridEPBuffer(group, dim, tokens, num_local)
    return buffer


class _HybridDispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weights, indices, buffer, num_experts, pad):
        from deep_ep.hybrid_ep_buffer import indices_to_map

        routing_map, probs = indices_to_map(indices, weights.float(), x.size(0), num_experts)
        rows, scores, _, per_expert, handle = buffer.dispatch_with_permute(
            hidden=x, routing_map=routing_map, probs=probs, scaling_factor=None,
            num_of_experts_per_rank=num_experts // buffer.group_size,
            pad_multiple=pad if pad > 1 else None)
        ctx.buffer, ctx.handle, ctx.dtype = buffer, handle, weights.dtype
        ctx.save_for_backward(indices)
        per_expert = per_expert.to(x.device)
        ctx.mark_non_differentiable(per_expert)
        return rows, scores, per_expert, handle

    @staticmethod
    def backward(ctx, grad_rows, grad_scores, _, __):
        (indices,) = ctx.saved_tensors
        grad_x, grad_probs = ctx.buffer.combine_with_unpermute(
            hidden=grad_rows.contiguous(), probs=grad_scores.contiguous().float(), handle=ctx.handle)
        return grad_x, grad_probs.gather(1, indices).to(ctx.dtype), None, None, None, None


class _HybridCombine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, buffer, handle, pad):
        ctx.buffer, ctx.handle, ctx.rows, ctx.pad = buffer, handle, rows.size(0), pad
        out, _ = buffer.combine_with_unpermute(hidden=rows, handle=handle)
        return out

    @staticmethod
    def backward(ctx, grad):
        grad_rows, _, _, _, _ = ctx.buffer.dispatch_with_permute(
            hidden=grad.contiguous(), scaling_factor=None, handle=ctx.handle,
            num_permuted_tokens=ctx.rows, pad_multiple=ctx.pad if ctx.pad > 1 else None)
        return grad_rows, None, None, None


def _hybrid_dispatch(x, weights, plan):
    buffer = _hybrid_buffer(plan.group, x.size(1), x.size(0), plan.num_local)
    rows, scores, per_expert, hybrid = _HybridDispatch.apply(
        x, weights, plan.indices, buffer, plan.num_experts, plan.pad_multiple)
    handle = DispatchHandle(plan, weights, hybrid=(buffer, hybrid), scores=scores)
    return rows, per_expert.cumsum(0).to(torch.int32), handle


def _hybrid_combine(rows, handle):
    buffer, hybrid = handle.hybrid
    weighted = rows * handle.scores.unsqueeze(-1).to(rows.dtype)
    return _HybridCombine.apply(weighted, buffer, hybrid, handle.plan.pad_multiple)


# -- configured front end -----------------------------------------------------------------------


class ExpertComm:
    """EP dispatch/combine with the backend and its options fixed by config.

    ``backend``: auto | nccl | nccl_capacity | symm | hybridep (unavailable -> nccl, warned).
    ``pad_multiple``: pad each local expert's rows to this multiple (1, 32 or 128).
    ``capacity_factor``/``capacity``: per rank-pair capacity of the capacity backends.
    """

    def __init__(self, group, num_experts: int, *, backend: str = "auto", pad_multiple: int = 1,
                 capacity_factor: float = 2.0, capacity: int | None = None, device=None):
        self.group, self.num_experts = group, num_experts
        self.world, self.rank = _world(group)
        if num_experts % self.world:
            raise ValueError(f"{num_experts} experts do not split over an EP group of {self.world}")
        self.num_local = num_experts // self.world
        self.backend = resolve_backend(backend, group, device)
        self.pad_multiple, self.capacity_factor, self.capacity = pad_multiple, capacity_factor, capacity

    @property
    def local_experts(self) -> range:
        return range(self.rank * self.num_local, (self.rank + 1) * self.num_local)

    def plan(self, indices: torch.Tensor) -> DispatchPlan:
        return moe_dispatch_plan(indices, self.num_experts, self.group, backend=self.backend,
                                 pad_multiple=self.pad_multiple, capacity_factor=self.capacity_factor,
                                 capacity=self.capacity)

    def dispatch(self, x, weights, plan, *, async_op=False):
        return moe_dispatch(x, weights, plan, async_op=async_op)

    def combine(self, rows, handle, *, out_dtype=None, async_op=False):
        return moe_combine(rows, handle, out_dtype=out_dtype, async_op=async_op)


class PairDispatcher(ExpertComm):
    """Adapter for the dispatcher contract of ``ohara.pretrain.parallel.AllToAllDispatcher``:

    ``dispatch(x, indices, weights) -> (tokens, local_ids, routed_weights, plan)`` and
    ``combine(y, plan, dtype)``. Router weights are applied here in combine, so
    ``routed_weights`` are ones (zeros on padding rows); tokens arrive already grouped by local
    expert, so a caller that uses ``ExpertComm`` directly can skip its own sort and call
    ``grouped_expert_ffn(tokens, w13, w2, offsets)``.
    """

    def __init__(self, group, local_experts: int, **options):
        super().__init__(group, local_experts * _world(group)[0], **options)

    def dispatch(self, x, indices, weights):
        handle_plan = self.plan(indices)
        rows, offsets, handle = moe_dispatch(x, weights, handle_plan)
        i = torch.arange(rows.size(0), device=rows.device)
        local_ids = torch.searchsorted(offsets, i.to(offsets.dtype), right=True).clamp_max(self.num_local - 1)
        routed = (i < offsets[-1]).to(rows.dtype)
        return rows, local_ids.long(), routed, handle

    def combine(self, y, plan, dtype):
        return moe_combine(y, plan, out_dtype=dtype)
