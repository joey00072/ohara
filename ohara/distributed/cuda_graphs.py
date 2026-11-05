"""CUDA graphs for the per-block compiled forward and backward (inductor cudagraph trees).

    cuda_graphs.compile_model(model)    # instead of compile_model(model, "blocks"), before sharding
    cuda_graphs.attach(step_sharded)    # with ohara.distributed.zero.StepSharded

Each block of ``model.blocks()`` is replayed as CUDA graphs: one per inductor partition of
its forward and of its backward. This needs what step sharding gives: no module hooks inside
a block, parameters at fixed addresses for the whole run, static shapes and no host syncs in
the block. Work that depends on host-side state runs eagerly between the graphed parts: the
P layers' sparse attention (a dynamo graph break; its plan is cached per selection and sized
from pinned counts) and the quantile-balancing sample appends (an inductor partition).

Graph outputs live in the cudagraph pool and are overwritten by the next replay, so a new
generation starts at every model forward (a pre-hook) and nothing produced inside a block may
outlive its micro-batch:
- quantile samples: ``compile_model`` routes ``_accumulate_qb`` of the expert-parallel module
  through an opaque op that stores them outside the pool;
- sparse attention plans: cached by the selection's address, which a replay reuses, so
  every generation clears the cache (it would otherwise silently attend to the previous
  micro-batch's selection);
- parameter gradients: the backward graphs write them into the pool. ``StepSharded``
  reduce-scatters an expert stack straight from its gradient, so ``attach`` makes each new
  generation first wait for the reduce-scatters still in flight (only the tail of the last
  backward). Without it the trees see live pool tensors, re-record, and run out of memory.
The n-gram modules and readouts (host syncs) are compiled without graphs.
"""

from __future__ import annotations

import types
import weakref

import torch

from .expert_parallel import ExpertParallelExperts, _keys

PARTITION_OPS = ["ohara::qb_append", "ohara_graphs::qb_store"]
_QB_MODULES: dict[int, ExpertParallelExperts] = {}
_SHARDED = weakref.WeakSet()


@torch.library.custom_op("ohara_graphs::qb_store", mutates_args=())
def _qb_store(samples: torch.Tensor, valid: torch.Tensor | None, anchor: torch.Tensor) -> None:
    module = _QB_MODULES[anchor.data_ptr()]
    module.qb_parts.append(_keys((samples if valid is None else samples[valid]).float()))


@_qb_store.register_fake
def _(samples, valid, anchor):
    return None


torch.fx.node.has_side_effect(torch.ops.ohara_graphs.qb_store.default)


def _accumulate_qb(self, logits, alpha, valid=None):
    # The module is found by its router_bias storage, a tensor input: layers keep sharing one graph.
    torch.ops.ohara_graphs.qb_store((logits - alpha).detach(), valid, self.router_bias)


def _eager_sparse_attention():
    """Run the P layers' sparse attention between two graphs (a dynamo graph break) instead of as
    an inductor partition: torch 2.15's partitioning then fails the cudagraph pool check on its
    outputs (saved for backward but allocated outside the pool)."""
    from ohara.kernels import attention

    if not getattr(attention.sparse_index_attention, "_eager", False):
        eager = torch._dynamo.disable(attention.sparse_index_attention)
        eager._eager, eager._original = True, attention.sparse_index_attention
        attention.sparse_index_attention = eager


def configure():
    config = torch._inductor.config
    config.graph_partition = True
    config.custom_should_partition_ops = sorted({*config.custom_should_partition_ops, *PARTITION_OPS})
    config.triton.cudagraph_trees = True


def compile_block(fn, **kwargs):
    """``torch.compile(fn)`` whose forward and backward graphs replay as CUDA graphs."""
    configure()
    return torch.compile(fn, mode="reduce-overhead", **kwargs)


def attach(step_sharded):
    """Drain ``step_sharded``'s in-flight reduce-scatters at every new generation, and keep the
    per-step fused gate/up weights (``gate_up_cache``, rebuilt after every all-gather) at fixed
    addresses: a buffer at a new address makes every graph re-record (and keep the old one)."""
    _SHARDED.add(step_sharded)
    for unit in step_sharded.units[1:]:
        owners = [m for m in unit if hasattr(m, "gate_up_cache")]
        if owners:
            # Registered after StepSharded's own pre-hook, which gathers and builds the caches.
            unit[0].register_forward_pre_hook(_pin_caches(owners))


def _pin_caches(owners):
    pinned = {}

    @torch.no_grad()
    def hook(*_):
        for module in owners:
            cache = module.gate_up_cache
            if cache is None or cache is pinned.get(module):
                continue
            target = pinned.get(module)
            if target is None or target.shape != cache.shape or target.dtype != cache.dtype:
                target = pinned[module] = cache  # the first step's cache becomes the fixed buffer
            else:
                target.copy_(cache)
            module.gate_up_cache = target
    return hook


def step_begin(*_):
    """Start a new cudagraph generation (before each micro-batch's forward)."""
    from ohara.kernels import attention

    # The sparse plans are cached per selection tensor address; a replayed G layer writes the
    # next micro-batch's selection to the same pool address, which would hit the stale plan.
    attention.clear_plans()
    for shard in _SHARDED:
        while shard.pending:
            shard._accumulate(*shard.pending.popleft())
    if torch.cuda.is_available():
        torch.compiler.cudagraph_mark_step_begin()


def compile_model(model):
    """``runtime.compile="blocks"`` with CUDA graphs; call where ``compile_model(model, "blocks")``
    is called (after expert sharding, before ``StepSharded``)."""
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
    _eager_sparse_attention()
    for module in model.modules():
        if isinstance(module, ExpertParallelExperts):
            _QB_MODULES[module.router_bias.data_ptr()] = module
            module._accumulate_qb = types.MethodType(_accumulate_qb, module)
    blocks = model.blocks()
    for module in [*blocks, *model.ngrams, model.readout, model.encoder_readout]:
        if module is not None:
            graphed = any(module is block for block in blocks)
            module.forward = compile_block(module.forward) if graphed else torch.compile(module.forward)
    model.register_forward_pre_hook(step_begin)
