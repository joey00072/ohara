"""Build a parallel HybridCED from config: EP, row-sharded tables, TP, then FSDP2/HSDP or DDP.

    mesh = init_distributed(ParallelConfig(ep=8))
    run = parallelize(HybridCED, model_cfg, mesh, seed=0)
    with run.micro_batch(last):                # gradient sync only on the last micro-batch
        run.module(inputs, targets).loss.backward()
    run.finish_gradients()                     # expert replicas, TP partial sums
    clip_grad_norm_(run.model, 0.5, mesh.world_group)

The model is built whole from one seed on every rank (so each shard equals the single-process
model's slice) and then converted in place; nothing inside the model knows about the mesh.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field

import torch

from ohara.models.qwen38.model import Experts

from .expert_parallel import ExpertGradients, moe_modules, shard_experts
from .fsdp import apply_ddp, apply_fsdp, sync_context
from .tensor_parallel import TensorParallelGradients, apply_tensor_parallel
from .utils import RowShardedEmbedding
from .zero import StepSharded


@dataclass
class ParallelRun:
    model: torch.nn.Module  # parameters (possibly DTensor shards) for optimizer and checkpoints
    module: torch.nn.Module  # what to call: the DDP wrapper or the FSDP root
    mesh: object
    expert_grads: ExpertGradients
    tp_grads: TensorParallelGradients
    step_sharded: StepSharded | None = None
    weight_hooks: list = field(default_factory=list)  # (on_gather, on_release) without step sharding
    _hooked: bool = False

    def add_weight_hooks(self, on_gather=None, on_release=None):
        """Per-step weight transforms (FP8 copies, fused layouts), any layout.

        ``on_gather(modules)`` runs once per optimizer step after the step's compute weights exist:
        per unit as soon as it is all-gathered with step sharding, otherwise for all modules
        before the first micro-batch. ``on_release()`` runs after the last backward (before
        clipping and the optimizer update), so caches never outlive the weights they were made
        from. Not for FSDP2 units (their weights are unsharded only inside each unit's forward).
        """
        if self.step_sharded is not None:
            self.step_sharded.add_hooks(on_gather, on_release)
        else:
            self.weight_hooks.append((on_gather, on_release))

    @contextmanager
    def micro_batch(self, last):
        self.expert_grads.arm(last)
        if self.weight_hooks and not self._hooked:
            self._hooked = True
            modules = list(self.model.modules())
            for on_gather, _ in self.weight_hooks:
                if on_gather is not None:
                    on_gather(modules)
        if self.step_sharded is not None:
            self.step_sharded.gather()
            yield
            self.step_sharded.end_micro_batch()
            return
        with sync_context(self.module, last):
            yield

    def prefetch(self):
        """Start the next step's first all-gathers (step sharding; a no-op otherwise)."""
        if self.step_sharded is not None:
            self.step_sharded.prefetch()

    def discard_prefetch(self):
        """Drop prefetched weights, e.g. before loading a checkpoint into the masters."""
        if self.step_sharded is not None:
            self.step_sharded.discard()

    def finish_gradients(self):
        if self.step_sharded is not None:
            self.step_sharded.release()
        if self._hooked:
            self._hooked = False
            for _, on_release in self.weight_hooks:
                if on_release is not None:
                    on_release()
        self.expert_grads.finish()
        self.tp_grads.finish()

    @property
    def moe(self):
        return moe_modules(self.model)


def parallelize(build, model_cfg, mesh, *, seed=0, precision="bf16", ep_options=None, compile_fn=None):
    """``build(model_cfg)`` -> nn.Module, parallelized per ``mesh.dims``; returns a ``ParallelRun``.

    ``dims.init_device`` defaults to the training device (fast; briefly holds the whole FP32
    model); use "cpu" when the full model does not fit one GPU. ``precision`` names an
    ``ohara.quantization`` recipe ("bf16" leaves the GEMMs alone). ``compile_fn(model)`` runs
    after TP and before FSDP/DDP wrapping.
    """
    dims = mesh.dims
    device = torch.device(dims.init_device) if dims.init_device else mesh.device
    devices = [mesh.device] if mesh.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices), torch.device(device):
        torch.manual_seed(seed)
        model = build(model_cfg)
    if precision != "bf16":
        from ohara.quantization.recipes import apply_recipe

        apply_recipe(model, precision)  # before sharding: overrides live on the instances
    for module in list(model.modules()):
        if isinstance(module, Experts):
            shard_experts(module, mesh.ep_rank, dims.ep, mesh.ep_group if dims.ep > 1 else None,
                          dispatcher=dims.ep_backend, **(ep_options or {}))
    for ngram in getattr(model, "ngrams", []):
        ngram.embedding = RowShardedEmbedding(ngram.embedding.weight, mesh.world_group)
    if device != mesh.device:
        model.to(mesh.device)
    if mesh.device.type == "cuda":
        torch.cuda.empty_cache()
    partial = apply_tensor_parallel(model, mesh) if dims.tp > 1 else []
    if compile_fn is not None:
        compile_fn(model)
    step_sharded = None
    if dims.dense == "fsdp" and dims.fsdp_impl == "step":
        module = model
        step_sharded = StepSharded(model, mesh, param_dtype=dims.fsdp_param_dtype, reduce_dtype=dims.fsdp_reduce_dtype)
    elif dims.dense == "fsdp":
        module = apply_fsdp(model, mesh, param_dtype=dims.fsdp_param_dtype, reduce_dtype=dims.fsdp_reduce_dtype,
                            reshard_after_forward=dims.reshard_after_forward)
    elif dims.data > 1:
        module = apply_ddp(model, mesh, bucket_cap_mb=dims.ddp_bucket_mb)
    else:
        module = model
    run = ParallelRun(model, module, mesh, ExpertGradients(model, mesh), TensorParallelGradients(partial, mesh),
                      step_sharded)
    hooks = gate_up_cache_hooks(run.moe) if dims.ep == 1 and (step_sharded or dims.dense == "replicate") else None
    if hooks:
        run.add_weight_hooks(*hooks)
    return run


def gate_up_cache_hooks(moe):
    """W18's fused gate/up weights (``ohara.kernels.moe.gate_up_cache``), built once per step for
    models whose ``Experts`` carry a ``gate_up_cache`` slot (ep = 1: the model's routed path)."""
    def on_gather(modules):
        from ohara.kernels import moe as kernels

        for module in modules:
            if module in owners:
                module.gate_up_cache = kernels.gate_up_cache(module.w_gate, module.w_up)

    def on_release():
        for module in owners:
            module.gate_up_cache = None

    owners = {m for m in moe if hasattr(m, "gate_up_cache")}
    return (on_gather, on_release) if owners else None
