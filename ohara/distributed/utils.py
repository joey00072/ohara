"""Shared pieces: row-sharded lookup tables, gradient norms over any mesh, local views."""

from __future__ import annotations

import math

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import DTensor, Shard


def local(tensor):
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


class _Lookup(torch.autograd.Function):
    """Owner-routed rows: requests go to the rank holding each row, rows come back.

    The table gradient is the routed row gradients divided by the group size, the same
    mean-over-ranks convention as data-parallel gradients.
    """

    @staticmethod
    def forward(ctx, weight, ids, group, start, rows_per_rank):
        world = dist.get_world_size(group)
        flat = ids.reshape(-1)
        owners = flat.div(rows_per_rank, rounding_mode="floor")
        order = owners.argsort(stable=True)
        # bincount would sync for its max; one host sync per lookup for both count lists.
        send_counts = torch.zeros(world, dtype=torch.long, device=flat.device).index_add_(
            0, owners, torch.ones_like(owners))
        recv_counts = torch.empty_like(send_counts)
        dist.all_to_all_single(recv_counts, send_counts, group=group)
        counts = torch.cat((send_counts, recv_counts)).tolist()
        send, recv = counts[:world], counts[world:]
        received = flat.new_empty(sum(recv))
        dist.all_to_all_single(received, flat[order], recv, send, group=group)
        local_ids = received - start
        returned = weight.new_empty((flat.numel(), weight.size(1)))
        dist.all_to_all_single(returned, weight[local_ids].contiguous(), send, recv, group=group)
        result = torch.empty_like(returned)
        result[order] = returned
        ctx.save_for_backward(local_ids, order)
        ctx.group, ctx.send, ctx.recv, ctx.shape, ctx.world = group, send, recv, weight.shape, world
        return result.reshape(*ids.shape, weight.size(1))

    @staticmethod
    def backward(ctx, gradient):
        local_ids, order = ctx.saved_tensors
        gradient = gradient.reshape(-1, gradient.size(-1))[order].contiguous()
        received = gradient.new_empty((sum(ctx.recv), gradient.size(-1)))
        dist.all_to_all_single(received, gradient, ctx.recv, ctx.send, group=ctx.group)
        result = gradient.new_zeros(ctx.shape)
        result.index_add_(0, local_ids, received / ctx.world)
        return result, None, None, None, None


class RowShardedEmbedding(nn.Module):
    """Rows [rank * ceil(N/world), ...) of a lookup table; requests go to the owning rank.

    ``weight`` is a plain local tensor (the optimizer sees an ordinary parameter); checkpoints
    wrap it as a ``Shard(0)`` DTensor over the world, whose chunking uses the same ceil split.
    """

    def __init__(self, full, group):
        super().__init__()
        world, rank = dist.get_world_size(group), dist.get_rank(group)
        self.group = group
        self.num_embeddings, self.embedding_dim = full.shape
        self.rows_per_rank = math.ceil(self.num_embeddings / world)
        self.start = min(rank * self.rows_per_rank, self.num_embeddings)
        self.weight = nn.Parameter(full.detach()[self.start:self.start + self.rows_per_rank].clone())
        # Rows are distinct on every rank: no replica divides its gradient norm.
        self.shard_factor = {"weight": world}

    def forward(self, ids):
        return _Lookup.apply(self.weight, ids, self.group, self.start, self.rows_per_rank)


def shard_count(module, name, parameter):
    """Distinct shards of ``parameter`` over the world: manual sharding x DTensor sharding."""
    count = getattr(module, "shard_factor", {}).get(name, 1)
    if isinstance(parameter, DTensor):
        for size, placement in zip(parameter.device_mesh.shape, parameter.placements):
            # FSDP's _StridedShard (FSDP x TP on one dim) is not a Shard subclass in every version.
            if isinstance(placement, Shard) or hasattr(placement, "split_factor"):
                count *= size
    return count


def named_shard_counts(model):
    """``[(name, parameter, shards)]``: each element of a parameter lives on world/shards ranks."""
    out = []
    for module_name, module in model.named_modules():
        for name, parameter in module.named_parameters(recurse=False):
            out.append((f"{module_name}.{name}" if module_name else name, parameter,
                        shard_count(module, name, parameter)))
    return out


@torch.no_grad()
def group_weight_norms(model, groups, world_group=None):
    """``{"weight_norm/<name>": tensor}`` for named lists of parameters, any mesh."""
    norms = group_grad_norms(model, groups, world_group, attribute=None)
    return {f"weight_norm/{k.partition('/')[2]}": v for k, v in norms.items()}


@torch.no_grad()
def group_grad_norms(model, groups, world_group=None, attribute="grad"):
    """``{"grad_norm/<name>": tensor}`` for named lists of parameters (e.g. optimizer groups);
    ``attribute=None`` measures the parameters themselves."""
    shards = {id(p): s for _, p, s in named_shard_counts(model)}
    world = dist.get_world_size(world_group) if dist.is_initialized() else 1
    names, squares = [], []
    for name, params in groups.items():
        values = [(p if attribute is None else getattr(p, attribute), p) for p in params]
        grads = [(local(v), shards.get(id(p), 1)) for v, p in values if v is not None]
        if grads:
            names.append(name)
            squares.append(sum(g.float().square().sum() * (s / world) for g, s in grads))
    if not squares:
        return {}
    total = torch.stack(squares)
    if world > 1:
        dist.all_reduce(total, group=world_group)
    return {f"grad_norm/{name}": value for name, value in zip(names, total.sqrt())}


def _sum_squares(grads_and_shards, world):
    """Sum of squares of local gradients weighted by shards / world: one foreach norm per weight."""
    buckets = {}
    for grad, shards in grads_and_shards:
        buckets.setdefault((shards, grad.dtype, grad.device), []).append(grad)
    total = None
    for (shards, _, _), grads in buckets.items():
        norms = torch.stack(torch._foreach_norm(grads, dtype=torch.float32))
        part = norms.square().sum() * (shards / world)
        total = part if total is None else total + part
    return total


@torch.no_grad()
def grad_norm(model, world_group=None):
    """Global L2 norm of every gradient, each distinct element counted once, any mesh.

    A rank adds its local squares divided by the number of ranks holding the same values
    (world / shards), so one scalar all-reduce over the world gives the exact total.
    """
    world = dist.get_world_size(world_group) if dist.is_initialized() else 1
    grads = [(local(p.grad), shards) for _, p, shards in named_shard_counts(model) if p.grad is not None]
    total = _sum_squares(grads, world) if grads else torch.zeros(())
    if world > 1:
        dist.all_reduce(total, group=world_group)
    return total.sqrt()


@torch.no_grad()
def clip_grad_norm_(model, max_norm, world_group=None):
    """Clip every gradient by the global norm (when ``max_norm`` > 0); returns the norm."""
    norm = grad_norm(model, world_group)
    if max_norm and max_norm > 0:
        grads = [local(p.grad) for p in model.parameters() if p.grad is not None]
        if grads:
            torch._foreach_mul_(grads, (max_norm / (norm + 1e-6)).clamp(max=1).to(grads[0].dtype))
    return norm
