"""Expert parallelism for the hybrid's ``Experts``: sharded routed experts, token exchange,
expert gradient sync and exact quantile balancing over any number of ranks.

``shard_experts`` converts a constructed ``Experts`` in place: routing (softmax top-k with the
quantile-balancing bias), the gated shared expert and the auxiliary loss stay the dense
module's; the routed experts move to a ``RoutedExperts`` child (``routed_experts``) holding experts
[ep_rank * E/ep, (ep_rank + 1) * E/ep) (a child module, so FSDP2 can shard it on its own
mesh). Tokens travel through a dispatcher:

    tokens, local_ids, routed_weights, plan = dispatcher.dispatch(x, indices, weights)
    out = dispatcher.combine(routed(tokens, local_ids, routed_weights), plan, dtype)

``dispatch`` sends each (token, expert) route to the expert's owner; ``combine`` returns the
(already weighted) expert outputs and sums them per source token in ``dtype``. Both are
differentiable. ``AllToAllDispatcher`` (one variable-size ``all_to_all_single`` each way) is
the reference; ``make_dispatcher`` picks ``ohara.distributed.comm`` backends by name.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from ohara.models.qwen38.model import Experts


def compute_dtype(x):
    return torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype


class _AllToAll(torch.autograd.Function):
    """Variable-row ``all_to_all_single``; backward is the reverse exchange."""

    @staticmethod
    def forward(ctx, x, send, recv, group):
        ctx.send, ctx.recv, ctx.group = send, recv, group
        out = x.new_empty((sum(recv), *x.shape[1:]))
        dist.all_to_all_single(out, x.contiguous(), list(recv), list(send), group=group)
        return out

    @staticmethod
    def backward(ctx, grad):
        out = grad.new_empty((sum(ctx.send), *grad.shape[1:]))
        dist.all_to_all_single(out, grad.contiguous(), list(ctx.send), list(ctx.recv), group=ctx.group)
        return out, None, None, None


class AllToAllDispatcher:
    """Reference exchange: rows carry [hidden | weight | local expert id] in one message."""

    def __init__(self, group, local_experts):
        self.group, self.local_experts = group, local_experts
        self.size = dist.get_world_size(group)
        if local_experts > 256:
            raise ValueError("expert IDs travel as bf16-exact integers, so at most 256 per rank")

    def dispatch(self, x, indices, weights):
        k = indices.size(-1)
        ids = indices.reshape(-1)
        owners = ids.div(self.local_experts, rounding_mode="floor")
        order = torch.argsort(owners, stable=True)
        rows = order.div(k, rounding_mode="floor")
        local_ids = (ids - owners * self.local_experts)[order]
        # The id is an exact small integer in any float dtype and has no gradient.
        packed = torch.cat((x.index_select(0, rows), weights.reshape(-1)[order, None].to(x.dtype),
                            local_ids[:, None].to(x.dtype)), dim=-1)
        send = torch.bincount(owners, minlength=self.size)
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=self.group)
        send_sizes, recv_sizes = tuple(send.tolist()), tuple(recv.tolist())
        received = _AllToAll.apply(packed, send_sizes, recv_sizes, self.group)
        tokens, routed_weights, expert_ids = received.split((x.size(-1), 1, 1), dim=-1)
        plan = (rows, send_sizes, recv_sizes, x.size(0))
        return tokens, expert_ids.squeeze(-1).detach().long(), routed_weights.squeeze(-1), plan

    def combine(self, y, plan, dtype):
        rows, send_sizes, recv_sizes, num_tokens = plan
        returned = _AllToAll.apply(y, recv_sizes, send_sizes, self.group)
        # Sum a token's k routes in ``dtype`` (FP32 under autocast), as the dense module does.
        return returned.new_zeros((num_tokens, y.size(-1)), dtype=dtype).index_add(0, rows, returned.to(dtype))


class LocalDispatcher:
    """ep = 1: every route stays here."""

    def dispatch(self, x, indices, weights):
        k = indices.size(-1)
        rows = torch.arange(indices.numel(), device=x.device).div(k, rounding_mode="floor")
        return x.index_select(0, rows), indices.reshape(-1), weights.reshape(-1).to(x.dtype), (rows, x.size(0))

    def combine(self, y, plan, dtype):
        rows, num_tokens = plan
        return y.new_zeros((num_tokens, y.size(-1)), dtype=dtype).index_add(0, rows, y.to(dtype))


def make_dispatcher(backend, group, local_experts, **options):
    """``all_to_all`` (reference) or an ``ohara.distributed.comm`` backend name (nccl, symm, ...)."""
    if group is None or dist.get_world_size(group) == 1:
        return LocalDispatcher()
    if backend == "all_to_all":
        return AllToAllDispatcher(group, local_experts)
    from ohara.distributed.comm import PairDispatcher

    return PairDispatcher(group, local_experts, backend=backend, **options)


def _grouped(tokens, expert_ids, weights, w_gate, w_up, w_down):
    order = torch.argsort(expert_ids, stable=True)
    offsets = torch.bincount(expert_ids, minlength=w_gate.size(0)).cumsum(0).to(torch.int32)
    dtype = compute_dtype(tokens)
    x = tokens.index_select(0, order).to(dtype)
    gate = torch._grouped_mm(x, w_gate.to(dtype), offs=offsets)
    up = torch._grouped_mm(x, w_up.to(dtype), offs=offsets)
    y = torch._grouped_mm(F.silu(gate) * up, w_down.to(dtype), offs=offsets)
    y = y * weights.index_select(0, order).to(y.dtype).unsqueeze(-1)
    return torch.zeros_like(tokens).index_add(0, order, y.to(tokens.dtype))


def _reference(tokens, expert_ids, weights, w_gate, w_up, w_down):
    out = torch.zeros_like(tokens)
    for expert in range(w_gate.size(0)):
        rows = torch.where(expert_ids == expert)[0]
        if rows.numel():
            x = tokens.index_select(0, rows)
            y = (F.silu(x @ w_gate[expert]) * (x @ w_up[expert])) @ w_down[expert]
            out.index_add_(0, rows, (y * weights.index_select(0, rows).to(y.dtype).unsqueeze(-1)).to(out.dtype))
    # Ranks that receive nothing still join the graph so their reverse exchange runs.
    return out + (w_gate.sum() + w_up.sum() + w_down.sum() + weights.sum()).to(out.dtype) * 0


class RoutedExperts(nn.Module):
    """This rank's routed experts; ``forward`` evaluates already-dispatched rows.

    A precision recipe may set ``_local(tokens, expert_ids, weights)`` on the owning
    ``Experts`` (ohara.quantization); it runs here, inside FSDP's unsharded window.
    """

    def __init__(self, w_gate, w_up, w_down, grouped, ep):
        super().__init__()
        self.w_gate, self.w_up, self.w_down = (nn.Parameter(w) for w in (w_gate, w_up, w_down))
        self.grouped = grouped
        # Distinct shards of each parameter outside any DTensor placement (gradient norms).
        self.shard_factor = dict.fromkeys(("w_gate", "w_up", "w_down"), ep)

    def forward(self, tokens, expert_ids, weights, owner=None, whole=False):
        if whole:
            # ep = 1: the model's own routed path (W9's fused permute / grouped GEMM / combine,
            # or a precision recipe's override) on all experts, inside this FSDP unit.
            return Experts.routed(owner, tokens, expert_ids, weights)
        override = vars(owner).get("_local") if owner is not None else None
        if override is not None:
            return override(tokens, expert_ids, weights)
        w = (self.w_gate, self.w_up, self.w_down)
        if tokens.is_cuda and self.grouped:
            if compute_dtype(tokens) != torch.bfloat16 or tokens.size(-1) % 8 or self.w_gate.size(-1) % 8:
                raise ValueError("grouped CUDA experts require BF16 and dimensions divisible by 8")
            return _grouped(tokens, expert_ids, weights, *w)
        return _reference(tokens, expert_ids, weights, *w)


class ExpertParallelExperts(Experts):
    """``Experts`` whose routed experts are ``routed_experts`` (one EP shard) behind a dispatcher.

    Only ``Experts.routed`` (the model's EP hook) and the balancing-sample buffer change;
    routing, the shared expert and the loss are the model's forward.
    """

    w_gate = property(lambda self: self.routed_experts.w_gate)
    w_up = property(lambda self: self.routed_experts.w_up)
    w_down = property(lambda self: self.routed_experts.w_down)

    balanced = False  # benchmark mode: token t goes to experts (t*k .. t*k+k-1) mod E, router ignored

    def routed(self, flat, indices, weights):
        if self.balanced:
            indices = torch.arange(indices.numel(), device=indices.device).view_as(indices) % self.num_experts
        if self.ep_size == 1:
            return self.routed_experts(flat, indices, weights, self, True)
        # Grouped GEMMs cast their input to the autocast dtype anyway; casting before the
        # exchange halves the bytes and leaves the result unchanged.
        values = flat.to(compute_dtype(flat))
        tokens, local_ids, routed_weights, plan = self.dispatcher.dispatch(values, indices, weights)
        return self.dispatcher.combine(self.routed_experts(tokens, local_ids, routed_weights, self), plan, flat.dtype)

    @torch.no_grad()
    def _accumulate_qb(self, logits, alpha, valid=None):
        # A list, not a growing buffer: concatenated once per optimizer step by the solver.
        samples = logits - alpha
        # Stored as sortable int32 keys: the solver bisects on them (same bytes as FP32).
        self.qb_parts.append(_keys((samples if valid is None else samples[valid]).float()))

    @torch.no_grad()
    def reset_qb_stats(self):
        self.qb_parts = []


def shard_experts(module, ep_rank, ep, group, *, dispatcher="all_to_all", **options):
    """Convert an ``Experts`` in place to hold experts [ep_rank * E/ep, (ep_rank + 1) * E/ep)."""
    if module.num_experts % ep:
        raise ValueError(f"{module.num_experts} experts do not split over ep={ep}")
    local = module.num_experts // ep
    start = ep_rank * local
    weights = [module._parameters.pop(name).detach()[start:start + local].clone()
               for name in ("w_gate", "w_up", "w_down")]
    module.__class__ = ExpertParallelExperts
    module.routed_experts = RoutedExperts(*weights, grouped=module.backend != "torch", ep=ep)
    module.ep_size, module.expert_start, module.local_num_experts = ep, start, local
    module.dispatcher = make_dispatcher(dispatcher, group if ep > 1 else None, local, **options)
    module.qb_parts = []
    return module


def moe_modules(model):
    return [m for m in model.modules() if isinstance(m, ExpertParallelExperts)]


class ExpertGradients:
    """Average expert gradients over the data ranks, overlapping the reduce with backward.

    The reverse all-to-all already summed every EP peer's routes into the owner's shard. Plain
    (not FSDP) experts then sum over the shard's replicas (data ranks with the same EP rank)
    and divide by the number of data ranks. FSDP-managed experts are averaged by FSDP over the
    replicas, which leaves a factor 1/ep. Call ``arm(True)`` before the last micro-batch's
    backward and ``finish()`` after it.
    """

    def __init__(self, model, mesh):
        self.mesh, self.armed, self.pending = mesh, False, []
        self.modules = moe_modules(model)
        self.params = [p for m in self.modules for p in m.routed_experts.parameters()
                       if not hasattr(p, "device_mesh")]
        self.replicas = mesh.dims.data // mesh.ep
        if self.replicas > 1:
            for parameter in self.params:
                parameter.register_post_accumulate_grad_hook(self._reduce)

    def _reduce(self, parameter):
        if self.armed:
            self.pending.append(dist.all_reduce(parameter.grad, group=self.mesh.expert_replica_group,
                                                async_op=True))

    def arm(self, armed):
        self.armed = armed

    @torch.no_grad()
    def finish(self):
        for work in self.pending:
            work.wait()
        self.pending, self.armed = [], False
        grads = [p.grad for p in self.params if p.grad is not None]
        if grads and self.mesh.dims.data > 1:
            torch._foreach_div_(grads, self.mesh.dims.data)
        sharded = [p.grad.to_local() for m in self.modules for p in m.routed_experts.parameters()
                   if hasattr(p, "device_mesh") and p.grad is not None]
        if sharded and self.mesh.ep > 1:
            torch._foreach_div_(sharded, self.mesh.ep)


# -- quantile balancing -----------------------------------------------------------------------
# ``ohara.modules.quantile.update_bias`` all-gathers every token's (logit - threshold) samples:
# gigabytes per layer per step at 40 GPUs. The bias only needs, per expert, the r-th largest
# sample over the data ranks, r = ceil(N k / E). Map FP32 samples to integers with the same
# order and search on that integer, 16-ary: each round counts 15 thresholds in one pass over the
# keys and all-reduces a (layers, 15, experts) count tensor; 8 rounds cover 32 bits. The result
# is the exact order statistic, so the bias is bitwise the gathered solver's.

_LOW, _HIGH = -(1 << 31), 1 << 31


def _keys(x):
    """FP32 -> int32 with the same order (-0.0 and +0.0 both map to 0); int32 math only."""
    bits = x.contiguous().view(torch.int32)
    return torch.where(bits < 0, -(bits & 0x7FFFFFFF), bits)


def _floats(keys):
    keys = keys.int()
    return torch.where(keys < 0, -keys | torch.iinfo(torch.int32).min, keys).view(torch.float32)


WAYS = 16


def _count_at_least_eager(keys, thresholds):
    """keys (layers, samples, experts), thresholds (layers, WAYS - 1, experts) -> counts like
    thresholds. Sibling reductions over the same keys: compiled, one read of the keys."""
    return torch.stack([(keys >= thresholds[:, s, None, :]).sum(1) for s in range(WAYS - 1)], 1)


_count_kernel = None


def _build_count_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def count(keys, thresholds, out, samples, experts, chunk, WAYS: tl.constexpr, BLOCK_N: tl.constexpr,
              BLOCK_E: tl.constexpr):
        # Each program reads `chunk` rows of BLOCK_E expert columns once and counts WAYS - 1
        # thresholds per column in registers; one atomic add per (threshold, column) at the end.
        layer, block_e, block_n = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        cols = block_e * BLOCK_E + tl.arange(0, BLOCK_E)
        col_mask = cols < experts
        ways = tl.arange(0, 16)
        edges = tl.load(thresholds + (layer * (WAYS - 1) + ways[:, None]) * experts + cols[None, :],
                        mask=(ways[:, None] < WAYS - 1) & col_mask[None, :], other=2147483647)
        hits = tl.zeros((16, BLOCK_E), dtype=tl.int32)
        for start in range(block_n * chunk, tl.minimum(block_n * chunk + chunk, samples), BLOCK_N):
            rows = start + tl.arange(0, BLOCK_N)
            mask = (rows[:, None] < samples) & col_mask[None, :]
            tile = tl.load(keys + (layer * samples + rows[:, None]) * experts + cols[None, :], mask=mask,
                           other=-2147483648)
            hits += tl.sum((tile[None, :, :] >= edges[:, None, :]).to(tl.int32), axis=1)
        tl.atomic_add(out + (layer * (WAYS - 1) + ways[:, None]) * experts + cols[None, :], hits,
                      mask=(ways[:, None] < WAYS - 1) & col_mask[None, :])

    return count


def _count_at_least(keys, thresholds):
    """Samples >= each threshold per (layer, expert): one pass over the keys on CUDA."""
    global _count_kernel
    if not keys.is_cuda:
        return _count_at_least_eager(keys, thresholds)
    if _count_kernel is None:
        _count_kernel = _build_count_kernel()
    layers, samples, experts = keys.shape
    out = torch.zeros(thresholds.shape, dtype=torch.int32, device=keys.device)
    block_n, block_e, chunk = 32, 64, 8192
    grid = (layers, -(-experts // block_e), -(-samples // chunk))
    _count_kernel[grid](keys, thresholds.contiguous(), out, samples, experts, chunk, WAYS=WAYS, BLOCK_N=block_n,
                        BLOCK_E=block_e)
    return out.long()


@torch.no_grad()
def solve_router_bias(modules, group=None):
    """Update ``router_bias`` of every quantile-balanced module from its ``qb_parts``.

    ``group``: the ranks whose tokens are distinct (``Mesh.data_group``). Layers with the same
    number of local samples (all but the MTP block) are solved together: each bisection round
    is one fused count and one all-reduce for every layer.
    """
    modules = [m for m in modules if m.quantile_balancing]
    if not modules:
        return
    device = modules[0].router_bias.device
    experts, k = modules[0].num_experts, modules[0].num_experts_per_tok
    distributed = dist.is_available() and dist.is_initialized() and dist.get_world_size(group) > 1
    # Groups of equal local sample count, each one (layers, samples, experts) int32 key buffer
    # filled part by part (no FP32 or int64 copies of the ~N x E samples).
    parts = [[p if p.dtype == torch.int32 else _keys(p.float()) for p in m.qb_parts] for m in modules]
    groups = {}
    for index, module_parts in enumerate(parts):
        groups.setdefault(sum(p.size(0) for p in module_parts), []).append(index)
    order = [i for indices in groups.values() for i in indices]
    keys = []
    for size, indices in groups.items():
        buffer = torch.empty((len(indices), size, experts), dtype=torch.int32, device=device)
        for row, index in enumerate(indices):
            if size:
                torch.cat(parts[index], out=buffer[row])
            parts[index] = None  # free each layer's samples as soon as they are copied
            modules[index].reset_qb_stats()
        keys.append(buffer)
    del parts
    # Pinned + non-blocking: a pageable host tensor would sync with the backward tail.
    local = torch.tensor([size for size, indices in groups.items() for _ in indices]).pin_memory() \
        .to(device, non_blocking=True) if device.type == "cuda" else \
        torch.tensor([size for size, indices in groups.items() for _ in indices])
    totals = local.clone()
    if distributed:
        dist.all_reduce(totals, group=group)
    # Ceil gives the first order statistic reaching the desired token share.
    needed = ((totals * k + experts - 1) // experts)[:, None, None]
    low = torch.full((len(order), experts), _LOW, device=device, dtype=torch.long)
    high = torch.full_like(low, _HIGH)
    splits = [len(indices) for indices in groups.values()]
    steps = torch.arange(WAYS + 1, device=device)[None, :, None]
    # Invariant: count(>= low) >= needed > count(>= high). Each round splits [low, high) into
    # WAYS equal parts; 2^32 / 16^8 = 1, so after 8 rounds low and high are adjacent.
    for _ in range(8):
        edges = low[:, None] + (high - low)[:, None] * steps // WAYS  # (rows, WAYS + 1, experts)
        inner = edges[:, 1:-1].int()
        at_least = torch.cat([_count_at_least(key, edge) for key, edge in zip(keys, inner.split(splits))])
        if distributed:
            dist.all_reduce(at_least, group=group)
        chosen = (at_least >= needed).sum(1, keepdim=True)  # thresholds meeting the count (monotone)
        low = edges.gather(1, chosen).squeeze(1)
        high = edges.gather(1, chosen + 1).squeeze(1)
    bias = -_floats(low)
    bias = torch.where(totals[:, None] > 0, bias - bias.mean(-1, keepdim=True), 0.0)
    for row, index in enumerate(order):
        module = modules[index]
        if module.router_bias.numel():
            module.router_bias.copy_(torch.where(totals[row] > 0, bias[row], module.router_bias))


@torch.no_grad()
def expert_imbalance(model, group=None):
    """Max/mean routed load per MoE layer over ``group`` since the last call (1.0 = balanced)."""
    counts = [m.expert_load(reset=True) for m in model.modules() if isinstance(m, Experts)]
    if not counts:
        return None
    counts = torch.stack(counts).float()
    if dist.is_initialized() and dist.get_world_size(group) > 1:
        dist.all_reduce(counts, group=group)
    return counts.amax(1) / counts.mean(1).clamp_min(1e-9)
