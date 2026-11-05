"""Quantized weights made once per weight update, not per GEMM call.

A module that registers here (``register(module, sources, build)``) gets FP8 copies of its weights
in ``module.fp8_weights``: ``build(*sources())`` runs whenever the weights may have changed, i.e.
after an optimizer step (a global ``torch.optim`` post-step hook), when a parameter is swapped
(FSDP / ``ohara.distributed.zero`` put unsharded parameters in place for a step) or modified in
place, or after ``invalidate()`` (call it after loading a checkpoint into the parameters). The copies
are refreshed in place, so compiled graphs keep reading the same tensors.

Refreshes run in forward pre-hooks outside any compiled graph: on the root module, or, when a
block has pre-hooks of its own (zero's all-gather wait, FSDP2), on that block after them, so the
weights are complete when they are read. Micro-batches and the backward reuse the copies.
"""

from __future__ import annotations

import torch
from torch.optim.optimizer import register_optimizer_step_post_hook
from torch import nn

_epoch = 0
_hooked = False


def invalidate(*_):
    """Mark every cached copy stale (also run after each optimizer step)."""
    global _epoch
    _epoch += 1


def _key(tensors):
    return (_epoch, *((id(t), t._version, t.data_ptr()) for t in tensors))


@torch.no_grad()
def refresh(module):
    sources = module._fp8_sources()
    key = _key(sources)
    if module._fp8_key == key:
        return
    with torch.autocast(sources[0].device.type, enabled=False):
        fresh = module._fp8_build(*(s.to_local() if hasattr(s, "to_local") else s for s in sources))
    old = module.fp8_weights
    if old is not None and all(a.shape == b.shape and a.dtype == b.dtype for a, b in zip(old, fresh)):
        for a, b in zip(old, fresh):
            a.copy_(b)
    else:
        module.fp8_weights = tuple(fresh)
    module._fp8_key = key


def register(module: nn.Module, sources, build) -> None:
    """``sources()`` -> the weights to quantize; ``build(*weights)`` -> tuple of quantized tensors."""
    global _hooked
    if not _hooked:
        register_optimizer_step_post_hook(invalidate)
        _hooked = True
    module._fp8_sources, module._fp8_build = sources, build
    module._fp8_key, module.fp8_weights = None, None


def unregister(module: nn.Module) -> None:
    for name in ("_fp8_sources", "_fp8_build", "_fp8_key", "fp8_weights"):
        vars(module).pop(name, None)


def cached(module: nn.Module) -> bool:
    return "_fp8_build" in vars(module)


class _Hooks:
    """Root pre-hook that refreshes the cached modules, or delegates a block's modules to a
    pre-hook of that block kept after the block's other pre-hooks."""

    def __init__(self, model):
        blocks = list(model.blocks()) if hasattr(model, "blocks") else []
        owner = {id(m): b for b in blocks for m in b.modules()}
        self.groups = {}
        for module in model.modules():
            if cached(module):
                self.groups.setdefault(owner.get(id(module)), []).append(module)
        self.block_hooks = {}

    @torch._dynamo.disable
    def __call__(self, model, args, kwargs=None):
        for block, modules in self.groups.items():
            if block is None:
                for module in modules:
                    refresh(module)
                continue
            handle = self.block_hooks.get(id(block))
            foreign = len(block._forward_pre_hooks) - (handle is not None)
            if handle is None and foreign == 0:
                for module in modules:
                    refresh(module)
                continue
            if handle is None:
                handle = self.block_hooks[id(block)] = block.register_forward_pre_hook(_refresh_all(modules))
            block._forward_pre_hooks.move_to_end(handle.id)


def _refresh_all(modules):
    @torch._dynamo.disable
    def hook(_block, _args):
        for module in modules:
            refresh(module)
    return hook


def install(model: nn.Module):
    """Attach the refresh hooks to ``model`` (idempotent; call after the recipe is applied)."""
    old = vars(model).pop("_fp8_hook", None)
    if old is not None:
        old[1].remove()
        for handle in old[0].block_hooks.values():
            handle.remove()
    hooks = _Hooks(model)
    if hooks.groups:
        model._fp8_hook = (hooks, model.register_forward_pre_hook(hooks))


def attach(run) -> None:
    """Drive the refreshes from ``ohara.distributed``'s per-step weight hooks (``ParallelRun``):
    quantize each unit right after its all-gather, mark everything stale after the last backward.
    The pre-hooks above stay as a fallback and find the copies current."""
    def on_gather(modules):
        for module in modules:
            if cached(module):
                refresh(module)
    run.add_weight_hooks(on_gather, invalidate)
