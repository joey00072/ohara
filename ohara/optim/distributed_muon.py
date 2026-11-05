"""Splitting Muon's Newton-Schulz work across ranks.

Muon's update needs whole matrices. How a group gets them depends on how its parameters
are laid out; MuonAdamW picks one of three paths per group:

* local: plain tensors (single GPU, EP-local expert stacks, or replicated matrices whose
  group is not flagged ``distributed``). Exact, no communication.
* replicated (:func:`orthogonalize_replicated`): plain tensors with identical gradients on
  every rank of a process group (DDP-replicated matrices, or expert stacks replicated over
  the data-parallel ranks of one EP index). The matrices, taken in a fixed global order,
  are split into contiguous runs of near-equal cost; each rank orthogonalizes its run and
  one ``all_gather`` returns every result to every rank. Work is split instead of repeated.
* sharded (:func:`orthogonalize_sharded`): DTensor parameters sharded along a matrix
  dimension (FSDP2 ``Shard(0)``, TP ``Shard(0)``/``Shard(1)``, or both). The stack is
  redistributed so each rank of the sharding sub-mesh owns whole matrices (an all-to-all),
  orthogonalized there, and redistributed back. Mesh dimensions that shard the batch
  dimension (EP experts, ``Shard(0)`` of a 3-D stack) stay local; replicated dimensions
  (HSDP replicas) repeat the work.

All three produce the same numbers as one process running the whole stack, up to the batch
size the matrix multiplications see.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch import Tensor

try:
    from torch.distributed.tensor import DTensor, Replicate, Shard
except ImportError:  # pragma: no cover
    DTensor = None


def is_dtensor(tensor: Any) -> bool:
    return DTensor is not None and isinstance(tensor, DTensor)


def local(tensor: Tensor) -> Tensor:
    """The local shard of a DTensor (sharing storage), or the tensor itself."""
    return tensor._local_tensor if is_dtensor(tensor) else tensor


def local_grad(parameter: Tensor) -> Tensor:
    """The gradient's local shard in the parameter's layout (reduces Partial gradients)."""
    grad = parameter.grad
    if is_dtensor(grad) and tuple(grad.placements) != tuple(parameter.placements):
        grad = grad.redistribute(parameter.device_mesh, parameter.placements)
    return local(grad)


def layout(parameter: Tensor) -> tuple:
    """Distribution layout: matrices only stack with others laid out the same way."""
    if not is_dtensor(parameter):
        return ()
    mesh = parameter.device_mesh
    return (mesh.mesh_dim_names, tuple(mesh.mesh.flatten().tolist()), tuple(map(str, parameter.placements)))


def is_shard(placement) -> bool:
    """Shard, including FSDP2's strided shard (not a ``Shard`` subclass in every torch)."""
    return placement.is_shard() or type(placement).__name__ == "_StridedShard"


def _shard(placement, dim: int):
    """``placement`` moved to tensor dim ``dim`` (keeps FSDP2+TP strided sharding)."""
    if type(placement) is Shard:
        return Shard(dim)
    from torch.distributed.tensor.placement_types import _StridedShard

    return _StridedShard(dim, split_factor=placement.split_factor)


def stacked_placements(parameter: Tensor, pre_stacked: bool) -> tuple:
    """Placements of a parameter seen as a 3-D (batch, rows, columns) stack."""
    placements = []
    for placement in parameter.placements:
        if is_shard(placement) and not pre_stacked:
            placement = _shard(placement, placement.dim % 2 + 1)
        placements.append(placement)
    return tuple(placements)


def matrix_mesh_dims(placements: Sequence) -> list[int]:
    """Mesh dimensions that split a matrix (shard rows or columns of the stack)."""
    return [index for index, p in enumerate(placements) if is_shard(p) and p.dim != 0]


def state_placements(placements: Sequence) -> list:
    """Placements of per-matrix NorMuon state: batch sharding kept, matrix sharding replicated."""
    return [p if is_shard(p) and p.dim == 0 else Replicate() for p in placements]


def wrap(tensor: Tensor, mesh, placements: Sequence, shape: Sequence[int]):
    """A DTensor over ``tensor`` (shares storage) with the given global shape."""
    shape = torch.Size(shape)
    stride = torch.empty(shape, device="meta").stride()
    return DTensor.from_local(tensor, mesh, list(placements), run_check=False, shape=shape, stride=stride)


def submesh(mesh, dims: Sequence[int]):
    if len(dims) == mesh.ndim:
        return mesh
    names = mesh.mesh_dim_names
    if names is None:
        raise ValueError("sharded Muon on a multi-dimensional mesh needs named mesh dimensions")
    return mesh[tuple(names[d] for d in dims)]


def orthogonalize_sharded(
    stack: Tensor,
    mesh,
    placements: Sequence,
    rows: int,
    columns: int,
    orthogonalize: Callable[[Tensor], tuple[Tensor, Tensor]],
) -> tuple[Tensor, Tensor]:
    """Orthogonalize a matrix-sharded local stack (batch, local rows, local columns).

    ``orthogonalize`` maps whole matrices ``(n, rows, columns)`` to ``(result, statistic)``
    where ``statistic`` has a leading batch dimension too. Returns the result as the local
    shard of the input layout and the statistic for every local matrix (gathered).
    """
    dims = matrix_mesh_dims(placements)
    sub = submesh(mesh, dims)
    sharded = [placements[d] for d in dims]
    owned = [Shard(0)] * len(dims)
    # Strided (FSDP2 x TP on one dim) shards go through Replicate: always supported.
    via = [Replicate()] * len(dims) if any(type(p) is not Shard for p in sharded) else None
    batch = stack.size(0)
    whole = wrap(stack, sub, sharded, (batch, rows, columns))
    whole = (whole.redistribute(sub, via) if via else whole).redistribute(sub, owned).to_local()
    result, statistic = orthogonalize(whole)
    result = wrap(result, sub, owned, (batch, rows, columns))
    result = (result.redistribute(sub, via) if via else result).redistribute(sub, sharded).to_local()
    statistic = wrap(statistic, sub, owned, (batch, *statistic.shape[1:])).full_tensor()
    return result, statistic


def local_scale(
    scale: Tensor, mesh, placements: Sequence, rows: int, columns: int, block: int, per_row: bool
) -> Tensor:
    """This rank's slice of a per-matrix NorMuon scale, broadcastable against its shard.

    ``scale`` is ``(n, rows, 1)`` (per-row) or ``(n, heads, columns)`` and covers whole
    matrices; slicing goes through DTensor (Replicate -> placements: local, no comm), so it
    is right for strided shards too.
    """
    dims = matrix_mesh_dims(placements)
    sub = submesh(mesh, dims)
    sharded = [placements[d] for d in dims]
    n = scale.size(0)
    if per_row:
        full, target = scale, [p if p.dim == 1 else Replicate() for p in sharded]
    elif block == rows:
        full, target = scale, [p if p.dim == 2 else Replicate() for p in sharded]
    else:
        heads = rows // block
        full = scale.reshape(n, heads, 1, columns).expand(n, heads, block, columns).reshape(n, rows, columns)
        target = sharded
    replicated = wrap(full, sub, [Replicate()] * len(dims), full.shape)
    return replicated.redistribute(sub, target).to_local()


def ownership(items: list[tuple[int, int]], world: int) -> list[list[tuple[int, int]]]:
    """Split matrices, taken in order, into ``world`` contiguous runs of near-equal cost.

    ``items`` holds ``(count, cost per matrix)`` per stack. Returns ``plan[rank][item] =
    (start, end)``. Because each rank owns one contiguous run of the global order, the
    concatenation of every rank's outputs is the concatenation of every stack's outputs.
    """
    total = sum(count * cost for count, cost in items)
    target = max(total / world, 1e-30)
    plan = [[(0, 0)] * len(items) for _ in range(world)]
    done = 0.0
    for item, (count, cost) in enumerate(items):
        owners = [min(world - 1, int((done + (index + 0.5) * cost) / target)) for index in range(count)]
        done += count * cost
        for rank in set(owners):
            plan[rank][item] = (owners.index(rank), len(owners) - owners[::-1].index(rank))
    return plan


def ns_cost(rows: int, columns: int, block_rows: int, steps: int) -> int:
    """Relative Newton-Schulz FLOPs for one (rows, columns) matrix."""
    block = block_rows or rows
    small, large = sorted((block, columns))
    return steps * (rows // block) * small * small * (2 * large + small)


_PLANS: dict[Any, list[list[tuple[int, int]]]] = {}


def orthogonalize_replicated(
    stacks: list[Tensor],
    costs: list[int],
    orthogonalize: list[Callable[[Tensor], Tensor]],
    process_group,
    dtype: torch.dtype,
) -> list[Tensor]:
    """Orthogonalize stacks that are identical on every rank of ``process_group``.

    Each rank runs ``orthogonalize[i]`` on its contiguous run of ``stacks[i]``; results
    (in ``dtype``) are all-gathered, so every rank returns every stack's full result.
    """
    import torch.distributed as dist

    world, rank = dist.get_world_size(process_group), dist.get_rank(process_group)
    key = (tuple(stack.size(0) for stack in stacks), tuple(costs), world)
    plan = _PLANS.get(key)
    if plan is None:
        plan = _PLANS[key] = ownership([(stack.size(0), cost) for stack, cost in zip(stacks, costs)], world)
    device = stacks[0].device
    matrix = [math.prod(stack.shape[1:]) for stack in stacks]
    sizes = [sum((end - start) * m for m, (start, end) in zip(matrix, owned)) for owned in plan]
    width = max(sizes)
    send = torch.empty(width, dtype=dtype, device=device)
    offset = 0
    for stack, function, (start, end) in zip(stacks, orthogonalize, plan[rank]):
        if end > start:
            result = function(stack[start:end])
            send[offset:offset + result.numel()].view(result.shape).copy_(result)
            offset += result.numel()
    gathered = torch.empty(world * width, dtype=dtype, device=device)
    if dist.get_backend(process_group) == "gloo":
        dist.all_gather(list(gathered.chunk(world)), send, group=process_group)
    else:
        dist.all_gather_into_tensor(gathered, send, group=process_group)
    # Ranks own contiguous runs in stack order, so dropping each rank's padding leaves
    # every stack's result back to back.
    flat = torch.cat([gathered[r * width:r * width + size] for r, size in enumerate(sizes)])
    numels = [stack.numel() for stack in stacks]
    return [chunk.view(stack.shape) for chunk, stack in zip(flat.split(numels), stacks, strict=True)]
