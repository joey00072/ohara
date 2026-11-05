"""Tensor parallelism for the hybrid's dense parts: attention heads and the shared expert.

DTensor plans (``parallelize_module``) with local outputs, so the model code runs on plain
tensors holding this rank's heads:

- Attention: ``q``, ``gate``, ``local_gate`` (or the fused ``q_gate``) column-parallel by
  heads, ``output`` row-parallel (one all-reduce). The module's config is replaced by one with
  ``num_heads / tp`` heads. The MQA ``kv`` / ``local_kv`` projections and the q/k norms stay
  replicated: their inputs pass through ``copy_to_tp`` (identity forward, all-reduce of the
  input gradient) and their weight gradients, which only see this rank's heads, are summed
  over TP by ``TensorParallelGradients``.
- Token selection (P layers' oracle) averages probabilities over all heads, so selecting
  layers all-gather their queries over TP before ``select_tokens``.
- Shared expert: ``shared_gate`` / ``shared_up`` column-parallel, ``shared_down`` row-parallel.

Routed experts are replicated over TP (EP runs inside each TP index); the router, norms,
mixers, embeddings and the LM head are replicated. FSDP2 composes with these DTensor
parameters when its mesh and the TP mesh come from one root (``Mesh.dense_mesh``).
"""

from __future__ import annotations

import contextvars
import dataclasses

import torch
import torch.distributed as dist
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

from ohara.models.hybrid import model as hybrid
from ohara.models.qwen38.model import Experts

from .utils import local

_SELECT_GROUP = contextvars.ContextVar("tp_select_group", default=None)
_select_tokens = hybrid.select_tokens


class _CopyToTP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        return x

    @staticmethod
    def backward(ctx, grad):
        grad = grad.contiguous()
        dist.all_reduce(grad, group=ctx.group)
        return grad, None


def copy_to_tp(x, group):
    """Identity forward; sums the input gradient over ``group`` (Megatron's f)."""
    return _CopyToTP.apply(x, group)


def _gather_heads(x, group):
    parts = [torch.empty_like(x) for _ in range(dist.get_world_size(group))]
    dist.all_gather(parts, x.contiguous(), group=group)
    return torch.cat(parts, dim=2)


def select_tokens(q, k, *args, **kwargs):
    """``hybrid.select_tokens`` over every head when called from a TP-sharded attention."""
    group = _SELECT_GROUP.get()
    if group is not None:
        q = _gather_heads(q, group)
    return _select_tokens(q, k, *args, **kwargs)


def _input_hook(group):
    def hook(module, args):
        return (copy_to_tp(args[0], group), *args[1:])
    return hook


def _selection_hooks(module, group):
    def enter(module, args):
        module._select_token = _SELECT_GROUP.set(group)

    def leave(module, args, output):
        _SELECT_GROUP.reset(module._select_token)

    module.register_forward_pre_hook(enter)
    module.register_forward_hook(leave)


def apply_tensor_parallel(model, mesh):
    """Shard attention heads and the shared expert over ``mesh.tp``; returns the modules whose
    parameter gradients must be summed over TP (pass them to ``TensorParallelGradients``)."""
    tp_mesh, group, size = mesh.tp_mesh, mesh.tp_group, mesh.tp
    partial = []
    hybrid.select_tokens = select_tokens  # Idempotent: a no-op outside TP-sharded selection.
    for module in model.modules():
        if isinstance(module, hybrid.Attention):
            cfg = module.cfg
            if cfg.num_heads % size:
                raise ValueError(f"{cfg.num_heads} heads do not split over tp={size}")
            if (module.kind == "S" and cfg.swa_kv_heads != 1) or (module.kind in "FG" and cfg.global_kv_heads != 1):
                raise ValueError("tensor parallelism expects single-head (MQA) keys and values")
            names = ["q", "gate"] if cfg.optimizer_layout == "qwen" else ["q_gate"]
            names += ["local_gate"] if module.local else []
            plan = {name: ColwiseParallel() for name in names} | {"output": RowwiseParallel()}
            parallelize_module(module, tp_mesh, plan)
            module.cfg = dataclasses.replace(cfg, num_heads=cfg.num_heads // size)
            for name in ("kv", "local_kv"):
                if hasattr(module, name):
                    getattr(module, name).register_forward_pre_hook(_input_hook(group))
                    partial.append(getattr(module, name))
            partial += [getattr(module, name) for name in ("q_norm", "k_norm", "local_k_norm") if hasattr(module, name)]
            if module.selects:
                _selection_hooks(module, group)
        elif isinstance(module, Experts) and hasattr(module, "shared_gate"):
            parallelize_module(module, tp_mesh, {"shared_gate": ColwiseParallel(), "shared_up": ColwiseParallel(),
                                                 "shared_down": RowwiseParallel()})
    return partial


class TensorParallelGradients:
    """Sum the TP-partial gradients of replicated parameters (one flat all-reduce).

    Holds modules, not parameters: FSDP2 replaces parameter objects when it shards them.
    """

    def __init__(self, modules, mesh):
        self.modules, self.group = list(modules), mesh.tp_group if mesh.tp > 1 else None

    @torch.no_grad()
    def finish(self):
        if self.group is None:
            return
        grads = [local(p.grad) for m in self.modules for p in m.parameters() if p.grad is not None]
        if not grads:
            return
        flat = torch.cat([g.reshape(-1) for g in grads])
        dist.all_reduce(flat, group=self.group)
        for grad, value in zip(grads, flat.split([g.numel() for g in grads])):
            grad.copy_(value.view_as(grad))
