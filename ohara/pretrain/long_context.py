"""Stage 2 (long-context extension 4k -> 32k -> 128k -> 256k) recipe glue; see
docs/pretrain/long_context.md.

- Recipe: ``STAGES``, ``LongContextConfig`` (YaRN, LR re-warm / constant / decay, token budgets),
  ``lr_multiplier``, ``stage_at``, ``batch_layout`` and the ``DataHook`` signature for W4.
- ``forward``: ``HybridCED`` on this rank's contiguous sequence shard, every exchange done by
  ``ohara.distributed.context_parallel``; YaRN on F/G/P layers only, with the query temperature.
  It is the reference W2's ``HybridCED.forward(context=...)`` must match.
- Memory policy: ``recompute="selective"`` keeps each layer's input, the attention core's
  saved tensors (q, k, v, output, LSE, gathered KV, selection) and recomputes projections,
  norms, mixers, the MoE and the n-gram blocks in backward; ``offload=True`` keeps those layer inputs in pinned
  host memory (Grace) instead of HBM.
"""

import math
import weakref
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Callable, Iterator

import torch

from ohara.distributed.context_parallel import Local
from ohara.kernels.attention import document_ends, document_starts
from ohara.kernels.rope import YaRN, rope


@dataclass(frozen=True)
class Stage:
    name: str
    seq_len: int
    cp: int  # default CP size; any size dividing the world and seq_len works
    tokens: float
    long_share: float  # fraction of sequences drawn from long documents
    min_long_doc: int  # shortest document that counts as long at this stage


STAGES = (
    Stage("32k", 32_768, 1, 30e9, 0.6, 8_192),
    Stage("128k", 131_072, 2, 20e9, 0.7, 32_768),
    Stage("256k", 262_144, 4, 20e9, 0.7, 65_536),
)


@dataclass
class LongContextConfig:
    stages: tuple = STAGES
    batch_tokens: int = 10 * 2**20
    rope_scaling: YaRN | None = field(default_factory=lambda: YaRN(factor=64, original_length=4096))
    lr_scale: float = 0.1  # x stage-1 peak, for Muon and AdamW groups alike
    rewarm_steps: int = 100  # linear from 0 at the start of the first stage only
    decay_fraction: float = 0.3  # of the last stage's steps, 1-sqrt to 0
    recompute: str = "selective"
    offload: bool = False


def stage_steps(cfg, stage):
    return max(1, round(stage.tokens / cfg.batch_tokens))


def stage_at(cfg, step):
    """(stage, step within the stage) for a stage-2 optimizer step; the last stage absorbs overrun."""
    for stage in cfg.stages:
        steps = stage_steps(cfg, stage)
        if step < steps or stage is cfg.stages[-1]:
            return stage, step
        step -= steps


def total_steps(cfg):
    return sum(stage_steps(cfg, s) for s in cfg.stages)


def lr_multiplier(cfg, step):
    """Multiplier on stage-1 peak rates: re-warm, constant, then 1-sqrt decay to 0 at the end."""
    total = total_steps(cfg)
    decay = round(cfg.decay_fraction * stage_steps(cfg, cfg.stages[-1]))
    scale = cfg.lr_scale * min(1.0, (step + 1) / cfg.rewarm_steps) if cfg.rewarm_steps else cfg.lr_scale
    if decay and step >= total - decay:
        scale *= 1 - math.sqrt(min(1.0, (step - (total - decay) + 1) / decay))
    return scale


def batch_layout(cfg, stage, world, micro_batch=1, cp=None):
    """Sequences per step, data-parallel ranks and gradient-accumulation steps for a stage."""
    cp = cp or stage.cp
    if world % cp or stage.seq_len % (2 * cp):
        raise ValueError(f"cp={cp} must divide world={world} and seq_len/2={stage.seq_len // 2}")
    sequences = max(1, cfg.batch_tokens // stage.seq_len)
    data_ranks = world // cp
    accumulation = max(1, sequences // (data_ranks * micro_batch))
    return SimpleNamespace(cp=cp, sequences=sequences, data_ranks=data_ranks, accumulation=accumulation,
                           tokens_per_step=accumulation * data_ranks * micro_batch * stage.seq_len)


# W4 implements this: full (micro_batch, stage.seq_len) token/target batches for one data rank;
# every CP rank of the group receives the same batch and keeps ``context.shard(...)`` of it.
DataHook = Callable[[Stage, int, int, int], Iterator[tuple[torch.Tensor, torch.Tensor]]]  # stage, data_rank, data_ranks, seed


class _HostCache:
    """Pinned host copies of activations (Grace memory over C2C), shared by every recompute block
    that saves the same tensor. Copies run on a side stream: device-to-host during forward,
    and in backward each fetch also prefetches the previous offloaded tensor."""

    def __init__(self):
        self.entries, self.order = {}, []
        self.stream = torch.cuda.Stream() if torch.cuda.is_available() else None

    def put(self, x):
        entry = self.entries.get(id(x))
        if entry is not None and entry.ref() is x:
            entry.users += 1
            return entry
        entry = SimpleNamespace(ref=weakref.ref(x), device=x.device, users=1, gpu=None, index=len(self.order),
                                host=torch.empty(x.shape, dtype=x.dtype, pin_memory=x.is_cuda))
        self.entries[id(x)] = entry
        self.order.append(entry)
        if x.is_cuda:
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                entry.host.copy_(x, non_blocking=True)
            x.record_stream(self.stream)
        else:
            entry.host.copy_(x)
        return entry

    def _load(self, entry):
        if entry.gpu is None:
            if entry.device.type != "cuda":
                entry.gpu = entry.host.clone()
                return
            with torch.cuda.stream(self.stream):
                entry.gpu = entry.host.to(entry.device, non_blocking=True)

    def fetch(self, entry):
        self._load(entry)
        x = entry.gpu
        if x.is_cuda:
            torch.cuda.current_stream().wait_stream(self.stream)
            x.record_stream(torch.cuda.current_stream())
        entry.users -= 1
        if entry.users == 0:
            entry.gpu = entry.host = None
            if entry.index:
                self._load(self.order[entry.index - 1])
        return x


@contextmanager
def _quiet(fn):
    """The replay in backward must not count routing twice: restore ``expert_counts`` and drop the
    quantile-balancing samples it appends (``fn.experts``: the MoE modules ``fn`` runs)."""
    experts = getattr(fn, "experts", ())
    counts = [m.expert_counts.clone() for m in experts]
    samples = [m.qb_samples.size(0) if hasattr(m, "qb_samples") else 0 for m in experts]
    # The trainer's quantile solve reads ``qb_parts`` (a list of per-call sample blocks, ohara.distributed.
    # expert_parallel); restoring only ``qb_samples`` let the replay append every sample a second time (P29).
    parts = [len(m.qb_parts) if isinstance(getattr(m, "qb_parts", None), list) else None for m in experts]
    try:
        yield
    finally:
        for m, c, n, p in zip(experts, counts, samples, parts):
            m.expert_counts.copy_(c)
            if hasattr(m, "qb_samples"):
                m.qb_samples = m.qb_samples[:n]
            if p is not None:
                del m.qb_parts[p:]


class _Recompute(torch.autograd.Function):
    """Run ``fn`` without a graph; in backward re-run it with one and backpropagate (reentrant
    checkpointing). ``offload[i]`` moves input i to pinned host memory between the passes."""

    @staticmethod
    def forward(ctx, fn, offload, host, *inputs):
        ctx.fn, ctx.offload = fn, offload
        device = inputs[0].device.type
        ctx.autocast = (device, torch.is_autocast_enabled(device), torch.get_autocast_dtype(device))
        with torch.no_grad():
            outputs = fn(*inputs)
        ctx.host = host
        ctx.hosted = [host.put(x) if move else None for x, move in zip(inputs, offload)]
        ctx.save_for_backward(*[None if move else x for x, move in zip(inputs, offload)])
        ctx.requires = [x.requires_grad for x in inputs]
        return outputs

    @staticmethod
    def backward(ctx, *grads):
        inputs = [x if entry is None else ctx.host.fetch(entry) for x, entry in zip(ctx.saved_tensors, ctx.hosted)]
        inputs = [x.detach().requires_grad_(r) for x, r in zip(inputs, ctx.requires)]
        device, enabled, dtype = ctx.autocast
        with torch.enable_grad(), torch.autocast(device, dtype, enabled=enabled), _quiet(ctx.fn):
            outputs = ctx.fn(*inputs)
        pairs = [(o, g) for o, g in zip(outputs, grads) if g is not None and o.requires_grad]
        torch.autograd.backward([o for o, _ in pairs], [g for _, g in pairs])
        ctx.fn = ctx.host = None  # Closures may reach tensors whose graph leads back here.
        return (None, None, None, *[x.grad if r else None for x, r in zip(inputs, ctx.requires)])


def _backend(cfg):
    return "torch" if cfg.backend == "torch" else getattr(cfg, "attention_backend", "auto")


def _rope(x, positions, dim, theta, scaling=None):
    """``rope`` that also takes (B, T) per-token positions (document masking restarts them)."""
    if positions.ndim == 1:
        return rope(x, positions, dim, theta, scaling)
    return rope(x.flatten(0, 1)[None], positions.flatten(), dim, theta, scaling).view(x.shape)


def _documents(state):
    starts = getattr(state, "starts", None)
    return {} if starts is None else dict(starts=starts, ends=state.ends)


def _project(module, x, source, positions, scaling):
    """Queries (and keys/values unless P) with RoPE; YaRN and its temperature on F/G/P only."""
    cfg = module.cfg
    if cfg.optimizer_layout == "qwen":
        q = module.q(x).unflatten(-1, (cfg.num_heads, cfg.head_dim))
    else:
        q = module.q_gate(x).unflatten(-1, (cfg.num_heads, 2 * cfg.head_dim)).chunk(2, -1)[0]
    q = module.q_norm(q)
    if module.kind == "S":
        k, v = module._kv(module.kv, module.k_norm, x)
        return (_rope(q, positions, cfg.rotary_dim, cfg.rope_theta),
                _rope(k, positions, cfg.rotary_dim, cfg.rope_theta), v)
    theta = getattr(cfg, "long_rope_theta", 0.0) or cfg.rope_theta  # ABF on F/G/P only
    if cfg.global_rope:
        q = _rope(q, positions, cfg.rotary_dim, theta, scaling)
        if scaling is not None:
            q = scaling.scale_query(q)
    if module.kind == "P":
        return (q,)
    k, v = module._kv(module.kv, module.k_norm, source)
    if cfg.global_rope:
        k = _rope(k, positions, cfg.rotary_dim, theta, scaling)
    return q, k, v


def _core(module, qkv, state, context):
    """The only part with sequence exchanges; never recomputed."""
    cfg, backend = module.cfg, _backend(module.cfg)
    docs = _documents(state)
    if module.kind == "S":
        return context.window_attention(*qkv, cfg.window, backend, **docs)
    if module.kind == "P":
        return context.sparse_attention(qkv[0], *state.kv, state.selection, cfg.window, backend, **docs)
    q, k, v = qkv
    k, v = context.gather_kv(k, v)
    state.kv = (k, v)
    if not module.selects:
        return context.causal_attention(q, k, v, backend=backend, **docs)
    y, state.selection = context.causal_attention(q, k, v, (cfg.window, cfg.topk), backend, **docs)
    return y


def _finish(layer, residual, x, mixing, y, context):
    """Output gate and projection, residual write, MoE block."""
    module, cfg = layer.attention, layer.attention.cfg
    if cfg.optimizer_layout == "qwen":
        gate = module.gate(x).unflatten(-1, (cfg.num_heads, cfg.head_dim))
    else:
        gate = module.q_gate(x).unflatten(-1, (cfg.num_heads, 2 * cfg.head_dim)).chunk(2, -1)[1]
    residual = layer.attention_mixer.write(residual, module.output((y * gate.sigmoid()).flatten(-2)), mixing)
    x, mixing = layer.expert_mixer.read(residual)
    output, router_loss = layer.experts(x, context)
    return layer.expert_mixer.write(residual, output, mixing), router_loss


def _source(module, state):
    """Input of a G layer's KV projection when it is not the layer's own input (bridges)."""
    cfg = module.cfg
    if module.kind != "G" or cfg.bridge not in ("fa", "last"):
        return None
    return state.sources[module.source] if cfg.bridge == "fa" else state.encoder_output


def _run_pre_hooks(layer):
    """Fire ``layer``'s forward pre-hooks: the CP path calls the layer's submodules, never ``Layer.forward``, so
    hooks a wrapper put on the block (StepSharded's per-block all-gather of this step's weights) would not run
    and the layer would compute with stale unsharded buffers (S4 job 4699: loss 9.5 from init-time weights).
    Hooks that take kwargs (FSDP2's unshard/reshard) cannot be driven this way: refuse them."""
    if layer._forward_pre_hooks_with_kwargs:
        raise NotImplementedError("context.forward=cp supports fsdp_impl='step' (StepSharded) or no sharding; "
                                  "FSDP2 per-block hooks are not driven by the CP forward")
    for hook in list(layer._forward_pre_hooks.values()):
        hook(layer, ())


def _layer(layer, residual, state, context, scaling, recompute, host):
    _run_pre_hooks(layer)
    module = layer.attention
    if module.exclusive or module.local:
        raise NotImplementedError("XSA and the own-KV decoder SWA branch are not wired for CP")
    if recompute == "none":
        x, mixing = layer.attention_mixer.read(residual)
        if module.kind == "F":
            state.sources.append(x)
        source = _source(module, state)
        y = _core(module, _project(module, x, x if source is None else source, state.positions, scaling),
                  state, context)
        return _finish(layer, residual, x, mixing, y, context)
    if recompute != "selective":
        raise ValueError(f"recompute must be none or selective, got {recompute!r}")
    if module.kind == "F" and module.cfg.bridge == "fa":
        raise NotImplementedError("bridge='fa' keeps every F input; use recompute='none'")
    source = _source(module, state)
    extra = () if source is None else (source,)
    offload = host is not None

    positions = state.positions  # Not ``state``: it holds outputs whose graph leads back here.

    def project(residual, *extra):
        x = layer.attention_mixer.read(residual)[0]
        return _project(module, x, extra[0] if extra else x, positions, scaling)

    def finish(residual, y):
        return _finish(layer, residual, *layer.attention_mixer.read(residual), y, context)

    finish.experts = [m for m in layer.modules() if hasattr(m, "expert_counts")]

    qkv = _Recompute.apply(project, (offload,) + (False,) * len(extra), host, residual, *extra)
    y = _core(module, qkv, state, context)
    return _Recompute.apply(finish, (offload, False), host, residual, y)


def _ngram(module, residual, lookup, context, recompute, host, positions=None):
    """The n-gram block keeps many FP32 4-branch tensors; recompute it under the selective policy.
    ``positions``: in-document positions under document masking."""
    within = {} if positions is None else dict(positions=positions)
    if recompute == "none":
        return module(residual, lookup, context, **within)
    return _Recompute.apply(lambda r, e: (module(r, e, context, **within),), (host is not None, False), host,
                            residual, lookup)[0]


def forward(model, tokens, targets=None, context=None, scaling=None, *, recompute="none",
            offload=False, loss_chunk_size=128, ignore_index=-1):
    """``HybridCED.forward`` on this rank's contiguous shard of ``tokens``.

    Returns logits (no targets) or the per-rank loss whose mean over CP ranks is the global
    loss; replicated gradients then need an average over CP ranks (DDP/FSDP over dp x cp, or
    ``context_parallel.synchronize_gradients``). MTP is not supported. ``cfg.document_mask``
    (packed documents) is supported at CP=1 (``Local``) only.
    """
    cfg = model.config
    if cfg.mtp_steps and targets is not None and model.training:
        raise NotImplementedError("MTP is off in final_v2 and not wired for CP")
    context = context or Local()
    document_mask = getattr(cfg, "document_mask", False)
    if document_mask and context.size > 1:
        raise NotImplementedError("document masking is not wired for context parallelism (cp > 1)")
    host = _HostCache() if offload else None
    embeddings = model.embedding(tokens)
    if torch.is_autocast_enabled(tokens.device.type) and not getattr(cfg, "fp32_residual", True):
        embeddings = embeddings.to(torch.get_autocast_dtype(tokens.device.type))
    residual = embeddings.unsqueeze(-2).expand(-1, -1, cfg.branches, -1)
    lookups = [ngram.lookup(tokens, context) for ngram in model.ngrams]
    state = SimpleNamespace(positions=context.local_positions(tokens.size(1), tokens.device), kv=None,
                            selection=None, sources=[], encoder_output=None)
    if document_mask:
        state.starts = document_starts(tokens, cfg.eos_token_id)
        state.ends = document_ends(state.starts)
        state.positions = state.positions - state.starts
    router_losses = []
    for i, layer in enumerate(model.layers):
        if i == cfg.encoder_layers and model.encoder_readout is not None:
            state.encoder_output = model.encoder_readout(residual)
        for slot, at in enumerate(cfg.ngram_layers):
            if at == i + 1:
                residual = _ngram(model.ngrams[slot], residual, lookups[slot], context, recompute, host,
                                  state.positions if document_mask else None)
        residual, router_loss = _layer(layer, residual, state, context, scaling, recompute, host)
        router_losses.append(router_loss)
    hidden = model.readout(residual)
    auxiliary = cfg.router_aux_coef * torch.stack(router_losses).mean()
    if targets is None:
        return SimpleNamespace(logits=model.lm_head(hidden), loss=None, auxiliary_loss=auxiliary)
    count = (targets != ignore_index).sum()
    local_sum = model._loss(hidden, targets, loss_chunk_size, ignore_index) * count.clamp_min(1)
    loss = context.mean_loss(local_sum, count)
    return SimpleNamespace(logits=None, loss=loss + auxiliary, auxiliary_loss=auxiliary)
