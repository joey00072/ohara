"""Data parallelism for dense parameters: FSDP2 / HSDP wrapping or DDP, chosen by config.

FSDP2 units (one all-gather / reduce-scatter each): every ``Layer``, the MTP block and the
root (embedding, n-gram projections, readouts, LM head). With ``param_dtype="bf16"`` each
attention module and each routed-expert unit all-gathers BF16, the rest of a layer stays FP32
(the quantile router needs FP32 logits). ``reshard_after_forward=False`` keeps every unit
unsharded for the whole optimizer step (see ``sync_context``): with ``ep=1, experts="fsdp"``
each GPU then holds all experts in BF16 and MoE compute needs no all-to-all. Routed experts are their own unit on the expert mesh when
``experts="fsdp"`` (sharded on the expert dim, so Muon still sees whole experts), otherwise
ignored here and synced by ``ExpertGradients``. Row-sharded n-gram tables are always ignored.

Gradients are means over the data ranks: FSDP divides by its mesh size (the data ranks for
dense units); for expert units ``ExpertGradients`` divides by ep afterwards, because the
reverse all-to-all already summed each EP group's routes before FSDP averaged the rest.
"""

from __future__ import annotations

from contextlib import nullcontext

import torch
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import Shard
from torch.nn.parallel import DistributedDataParallel

from ohara.models.hybrid import model as hybrid

from .expert_parallel import moe_modules
from .utils import RowShardedEmbedding

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def _unmanaged(model, experts_sharded):
    """Parameters FSDP/DDP must not touch: n-gram row shards and (unless FSDP'd) experts."""
    params = [m.weight for m in model.modules() if isinstance(m, RowShardedEmbedding)]
    if not experts_sharded:
        params += [p for m in moe_modules(model) for p in m.routed_experts.parameters()]
    return params


def apply_fsdp(model, mesh, *, param_dtype="fp32", reduce_dtype="fp32", reshard_after_forward=True):
    """FSDP2 units as described above; ``reduce_dtype`` is the gradient reduce-scatter dtype."""
    dims = mesh.dims
    experts_sharded = dims.experts == "fsdp"
    ignored = set(_unmanaged(model, experts_sharded))
    fp32 = MixedPrecisionPolicy(param_dtype=None, reduce_dtype=DTYPES[reduce_dtype])
    low = MixedPrecisionPolicy(param_dtype=DTYPES[param_dtype], reduce_dtype=DTYPES[reduce_dtype])
    dense_mesh = mesh.fsdp_mesh()
    if experts_sharded:
        expert_mesh = mesh.fsdp_mesh(experts=True)
        for module in moe_modules(model):
            if module.local_num_experts % dims.expert_shard:
                raise ValueError(f"{module.local_num_experts} local experts do not split over efsdp={dims.expert_shard}")
            fully_shard(module.routed_experts, mesh=expert_mesh, reshard_after_forward=reshard_after_forward,
                        shard_placement_fn=lambda _: Shard(0), mp_policy=low)
    blocks = list(model.layers) + ([model.mtp] if model.mtp is not None else [])
    for block in blocks:
        if param_dtype != "fp32":
            for attention in [m for m in block.modules() if isinstance(m, hybrid.Attention)]:
                fully_shard(attention, mesh=dense_mesh, reshard_after_forward=reshard_after_forward, mp_policy=low)
        fully_shard(block, mesh=dense_mesh, reshard_after_forward=reshard_after_forward, mp_policy=fp32,
                    ignored_params=ignored)
    # The root is used right after the last layer: keep it unsharded between forward and backward.
    model.keep_unsharded = not reshard_after_forward
    fully_shard(model, mesh=dense_mesh, reshard_after_forward=False, mp_policy=fp32, ignored_params=ignored)
    return model


def apply_ddp(model, mesh, *, bucket_cap_mb=100):
    """DDP over the data ranks for dense parameters; shards and transient buffers ignored."""
    names = {id(p): n for n, p in model.named_parameters()}
    ignored = [names[id(p)] for p in _unmanaged(model, False)]
    ignored += [n for n, _ in model.named_buffers()]
    DistributedDataParallel._set_params_and_buffers_to_ignore_for_model(model, ignored)
    return DistributedDataParallel(
        model, device_ids=[mesh.device.index] if mesh.device.type == "cuda" else None,
        process_group=mesh.data_group, broadcast_buffers=False, bucket_cap_mb=bucket_cap_mb,
        gradient_as_bucket_view=True,
    )


def sync_context(wrapped, sync):
    """Context for one micro-batch's forward/backward: gradient sync only when ``sync``.

    FSDP with ``reshard_after_forward=False`` also keeps parameters unsharded after backward
    until the last micro-batch: one all-gather and one reduce-scatter per optimizer step.
    """
    if isinstance(wrapped, DistributedDataParallel):
        return nullcontext() if sync else wrapped.no_sync()
    if isinstance(wrapped, FSDPModule):
        wrapped.set_requires_gradient_sync(sync)
        if getattr(wrapped, "keep_unsharded", False):
            wrapped.set_reshard_after_backward(sync)
    return nullcontext()
