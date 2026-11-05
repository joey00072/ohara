"""Activation-memory policies: which saved activations to drop and recompute in backward.

    apply_activation(model, "moe_full")   # after compile_model, before the first forward

A policy is a comma list of components (all optional; "none" or "" is a no-op):

- ``ngram``: recompute the n-gram blocks (they save the 4-branch residual and several
  per-branch tensors; no parameters outside the block feed them).
- ``layers[=k]``: recompute whole layers (the first k of ``model.blocks()``; all if no k).
  Only each layer's inputs stay alive; the attention core runs twice.
- ``sac[=k]``: op-level selective recompute in the first k layers: matmul and attention
  outputs and the routing (top-k, sorts, quantile samples) are saved, everything elementwise
  (norms, mHC, SwiGLU, gather/combine) is recomputed. ``sac_attn[=k]`` saves only attention outputs (matmuls recomputed too).
- ``moe[=k]`` / ``moe_full[=k]``: recompute inside ``Experts.routed`` only (a pure function:
  no state, no statistics), first k layers. ``moe`` saves the grouped-GEMM outputs and
  recomputes the gather/SwiGLU/combine; ``moe_full`` saves only its inputs.
- ``mixers[=k]``: recompute the mHC/GatedNorm residual reads and writes (pure) of the first k layers.
- ``budget=f``: inductor's min-cut partitioner may recompute until the compiled graphs save at
  most fraction f of their activations (``torch._functorch.config.activation_memory_budget``);
  compile only, no wrappers, no side-effect questions.

Where to call: after ``compile_model`` and before the first forward (the trainer's
``compile_fn``). ``layers``/``sac*``/``ngram`` then wrap the compiled block forwards (eager
checkpoint around compiled graphs: measured faster than tracing the checkpoint into them);
``moe``/``mixers`` patch methods that the lazily compiled blocks trace, so their recompute runs
inside the compiled backward. All exact. Measurements and the recommended policy per layout:
docs/pretrain/activation_memory.md (fsdp_full at 4k: "none" with micro-batch 8).

Side effects. Recomputing a layer would re-run ``Experts`` statistics (``expert_counts``,
quantile samples via ``qb_append``) and the per-pass ``state`` writes (``kv``, ``selection``,
``sources``). Inside compiled graphs recompute never repeats them (mutations and the
side-effecting op stay in the forward graph). Eager recompute restores them: the wrapper
re-installs the layer's forward-time ``state`` before replaying and afterwards resets the
counts and truncates the quantile samples to their pre-replay length. No model change needed.
"""

from __future__ import annotations

import functools
from contextlib import contextmanager

import torch
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

aten = torch.ops.aten
MATMULS = {aten.mm.default, aten.addmm.default, aten.bmm.default, aten.linear.default}
if hasattr(aten, "_grouped_mm"):
    MATMULS.add(aten._grouped_mm.default)
# Routing decisions and statistics are never replayed (prime-rl's rule): a recompute reuses them.
STATEFUL = {aten.topk.default, aten.sort.default, aten.sort.stable, aten.argsort.default, aten.argsort.stable}
ATTENTION_PREFIXES = ("ohara_attention::", "aten::_scaled_dot_product", "aten::_flash_attention",
                      "aten::_efficient_attention", "aten::_cudnn_attention", "flash_attn")


def _must_save(op):
    return op in STATEFUL or str(getattr(op, "name", lambda: op)()) == "ohara::qb_append"


def _is_attention(op):
    name = str(getattr(op, "name", lambda: op)())
    return name.startswith(ATTENTION_PREFIXES) or "attention" in name or "fa4" in name


def _policy(save_matmuls):
    def policy(ctx, op, *args, **kwargs):
        if _must_save(op) or _is_attention(op) or (save_matmuls and op in MATMULS):
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE
    return policy


def parse(spec):
    """``"ngram,layers=8"`` -> {"ngram": None, "layers": 8}; values are ints or floats."""
    parts = {}
    for item in filter(None, (s.strip() for s in (spec or "").split(","))):
        if item == "none":
            continue
        name, _, value = item.partition("=")
        if name not in ("ngram", "layers", "sac", "sac_attn", "moe", "moe_full", "mixers", "budget"):
            raise ValueError(f"unknown activation component {name!r} in {spec!r}")
        parts[name] = (float(value) if name == "budget" else int(value)) if value else None
    if "layers" in parts and ("sac" in parts or "sac_attn" in parts):
        raise ValueError("layers and sac* both wrap layers; pick one")
    return parts


class _Replay:
    """Undo a layer's side effects when eager checkpointing re-runs it in backward."""

    def __init__(self, module):
        self.experts = [m for m in module.modules() if hasattr(m, "expert_counts")]

    @staticmethod
    def snapshot(args, kwargs):
        state = kwargs.get("state", args[1] if len(args) > 1 else None)
        if state is None or not hasattr(state, "kv"):
            return None, None
        return state, (state.kv, state.selection, len(state.sources))

    @contextmanager
    def replay(self, state, saved):
        if state is not None:
            current = (state.kv, state.selection, len(state.sources))
            state.kv, state.selection = saved[0], saved[1]
            del state.sources[saved[2]:]
        counts = [m.expert_counts.clone() for m in self.experts]
        samples = [m.qb_samples.size(0) if hasattr(m, "qb_samples") else 0 for m in self.experts]
        try:
            yield
        finally:
            for m, c, n in zip(self.experts, counts, samples):
                m.expert_counts.copy_(c)
                if hasattr(m, "qb_samples"):
                    m.qb_samples = m.qb_samples[:n]
            if state is not None:
                state.kv, state.selection = current[0], current[1]
                del state.sources[current[2]:]


def checkpoint_module(module, policy=None):
    """Replace ``module.forward`` (compiled or not) by a non-reentrant checkpoint of it.
    ``policy``: None recomputes everything, else a SAC policy function."""
    forward = module.forward
    replay = _Replay(module)
    context_fn = (lambda: create_selective_checkpoint_contexts(policy)) if policy else None
    extra = {"context_fn": context_fn} if context_fn else {}

    @functools.wraps(forward)
    def wrapped(*args, **kwargs):
        if not torch.is_grad_enabled():
            return forward(*args, **kwargs)
        if torch.compiler.is_compiling():  # traced: the compiled backward recomputes, once
            return checkpoint(forward, *args, use_reentrant=False, **extra, **kwargs)
        state, saved = replay.snapshot(args, kwargs)
        calls = [0]

        def run(*a, **k):
            calls[0] += 1
            if calls[0] == 1:
                return forward(*a, **k)
            with replay.replay(state, saved):
                return forward(*a, **k)

        return checkpoint(run, *args, use_reentrant=False, **extra, **kwargs)

    module.forward = wrapped
    return module


def checkpoint_method(obj, name, policy=None):
    """Checkpoint the bound method ``obj.<name>`` (must be free of side effects)."""
    method = getattr(obj, name)
    context_fn = (lambda: create_selective_checkpoint_contexts(policy)) if policy else None
    extra = {"context_fn": context_fn} if context_fn else {}

    @functools.wraps(method)
    def wrapped(*args, **kwargs):
        if not torch.is_grad_enabled():
            return method(*args, **kwargs)
        return checkpoint(method, *args, use_reentrant=False, **extra, **kwargs)

    setattr(obj, name, wrapped)


def apply_activation(model, spec):
    """Apply the policy ``spec`` (see module docstring) to a ``HybridCED``-like model in place.
    Returns the parsed components."""
    parts = parse(spec)
    if "budget" in parts:
        import torch._functorch.config as functorch_config

        functorch_config.activation_memory_budget = parts["budget"]
    if "ngram" in parts:
        for block in getattr(model, "ngrams", []):
            checkpoint_module(block)
    blocks = list(model.blocks())
    for name, policy in (("layers", None), ("sac", _policy(True)), ("sac_attn", _policy(False))):
        if name in parts:
            count = len(blocks) if parts[name] is None else parts[name]
            for block in blocks[:count]:
                checkpoint_module(block, policy)
    for name, policy in (("moe", _policy(True)), ("moe_full", None)):
        if name in parts:
            for block in blocks[:len(blocks) if parts[name] is None else parts[name]]:
                for m in block.modules():
                    if hasattr(m, "routed") and hasattr(m, "expert_counts"):
                        checkpoint_method(m, "routed", policy)
    if "mixers" in parts:
        for block in blocks[:len(blocks) if parts["mixers"] is None else parts["mixers"]]:
            for mixer in (getattr(block, "attention_mixer", None), getattr(block, "expert_mixer", None)):
                if mixer is not None:
                    for method in ("read", "write", "write_read"):
                        checkpoint_method(mixer, method)
    return parts
