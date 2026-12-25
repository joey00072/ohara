"""vLLM model for ohara ``HybridCED`` (Ohara-D28-A1B): our modules and kernels on vLLM's paged KV cache.

The network is ``ohara.models.hybrid.HybridCED`` itself (weights loaded from the HF export) and the
layer loop is ``Decoder._run`` (``ohara.models.hybrid.decode``); only attention and the n-gram
convolution history are re-plumbed onto vLLM's paged caches. All tokens of a step form one
(N, 1, ...) batch, like ``Decoder.decode``; per-token modules (mHC mixers, GatedNorm, MoE,
readouts) run unchanged.

Per layer kind:

- S (sliding window): vLLM ``Attention`` with ``per_layer_sliding_window=window`` (keys
  p-window < j <= p, as ours), q/k RMSNorm + partial RoPE (base ``rope_theta``) with our kernels.
- F (encoder global): vLLM ``Attention`` (full), RoPE base ``long_rope_theta``.
- G (decoder global, bridge=last): K/V projected from the encoder readout; written into the
  layer's own vLLM cache, then attention runs in our code over the gathered cache: prefill
  chunks with ``kernels.causal_attention`` (+ LSE) and ``kernels.select_topk``, as
  ``Decoder._prefill``; single-token decode rows batched with ``decode._dense`` / ``decode._top``,
  as ``Decoder.decode``. The selection and the gathered K/V are kept for the P layers.
- P (sparse): no cache of their own; ``kernels.sparse_index_attention`` (prefill) or the dense
  gather over selection + forced window (decode) on the preceding G layer's K/V.
- n-gram modules: their convolution needs, for the 9 previous tokens, the token ids (hashes,
  values) and a per-branch FP32 scale that depends on the residual. Those live in one extra
  sliding-window "attention" layer (``vllm_attn.<num_layers>``) that is never attended:
  per token slot its K half holds [token id (int32), scales of module 0 (4 x fp32), module 1].
  The math is ``NGramBlock.rearranged`` (the FP32 oracle of ``ohara.kernels.ngram``).

Limits: eager only (``enforce_eager``: the G/P/n-gram paths read host-side lengths), TRITON_ATTN
backend (its cache layout is assumed), TP=1, no document reset inside a prompt (token
``eos_token_id`` inside a prompt does not restart positions as the reference does).
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention.attention import Attention

from ohara.kernels import attention as kernels
from ohara.kernels.rope import apply_rotary
from ohara.models.hybrid import HybridCED
from ohara.models.hybrid.decode import Decoder, _dense, _top
from ohara.pretrain.export import KEEP_FP32, config_from_dict

from .kernels import global_decode
from .norm_rope import norm_rotary  # runtime-shape copy of the training kernel (no per-token-count compiles)
from .specialization import unspecialize

_STATS = os.environ.get("OHARA_VLLM_STATS", "0") == "1"
_G_PREFILL_SDPA = os.environ.get("OHARA_VLLM_G_PREFILL") == "sdpa"
# Mixed prefill+decode steps: "loop" (default) runs prefill chunks through the training-style prefill kernels
# (closest to the trainer's forward); "uniform" runs every token as a row of one paged G launch + one gathered P
# attention (no loop over requests; throughput-neutral in tests, opt-in).
_MIXED_LOOP = os.environ.get("OHARA_VLLM_MIXED", "loop") != "uniform"

# n-gram state slot layout in FP32 units (the K half of a 128-dim BF16 head = 64 FP32 units).
_TOKEN = 0
_SCALE = 1  # module s: units _SCALE + 4 s .. _SCALE + 4 s + 3 (branches)


def _layer_cache(layer):
    """(key_cache, value_cache) as (blocks, block_size, kv_heads, head_dim) views of a TRITON_ATTN
    layer cache (logical (blocks, kv_heads, block_size, 2 * head_dim))."""
    cache = layer.kv_cache
    if isinstance(cache, (list, tuple)):
        cache = cache[0]
    return cache.transpose(1, 2).split(layer.head_size, dim=-1)


class _Batch:
    """Per-step request layout from the attention metadata (host copies of the lengths)."""

    def __init__(self, metadata, full_name, side_name, positions):
        full, side = metadata[full_name], metadata[side_name]
        self.tokens = int(full.num_actual_tokens)
        self.starts = full.query_start_loc.tolist()
        self.seq_lens = full.seq_lens.tolist()
        self.requests = len(self.seq_lens)
        device = positions.device
        lengths = [self.starts[r + 1] - self.starts[r] for r in range(self.requests)]
        self.request = torch.repeat_interleave(torch.arange(self.requests, device=device),
                                               torch.tensor(lengths, device=device), output_size=self.tokens)
        self.positions = positions[:self.tokens].long()
        self.full_table = full.block_table
        self.side_table = side.block_table
        self.seq_lens_tensor = full.seq_lens
        self.max_seq_len = int(full.max_seq_len)
        self.decode_only = False
        self.decode = [r for r in range(self.requests) if lengths[r] == 1]
        self.prefill = [r for r in range(self.requests) if lengths[r] > 1]
        if self.decode:
            self.decode_requests = torch.tensor(self.decode, device=device)
            self.decode_tokens = torch.tensor([self.starts[r] for r in self.decode], device=device)
            self.max_keys = max(self.seq_lens[r] for r in self.decode)


class _DecodeBatch:
    """Uniform decode step (one token per request; token i is request i), device metadata only, so
    the step can run inside a FULL CUDA graph (rows past the live requests have seq_len 0)."""

    decode_only = True

    def __init__(self, metadata, full_name, side_name, positions):
        full, side = metadata[full_name], metadata[side_name]
        self.seq_lens = full.seq_lens
        rows = self.tokens = self.seq_lens.numel()
        self.request = torch.arange(rows, device=positions.device)
        self.positions = positions[:rows].long()
        self.full_table = full.block_table[:rows]
        self.side_table = side.block_table[:rows]


class OharaHybridForCausalLM(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        from ohara.serve import _expert_layout

        hf = vllm_config.model_config.hf_config
        device = torch.device("cuda", torch.cuda.current_device())
        values = dict(hf.ohara_config)
        cfg = config_from_dict(values | {"expert_layout": _expert_layout(device), "mtp_steps": 0})
        if cfg.bridge == "fa" and "G" in cfg.layout or cfg.decoder_local != "forced" or cfg.xsa != "none":
            raise NotImplementedError("vLLM path: bridge last/none, decoder_local=forced, xsa=none only")
        if vllm_config.parallel_config.tensor_parallel_size != 1:
            raise NotImplementedError("vLLM path: tensor_parallel_size=1 only")
        self.cfg = cfg
        unspecialize()  # one Triton binary per kernel over varying token counts (identical in builds and serving)
        dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)  # as ohara.serve.load_model builds it
        try:
            with torch.device("meta"):
                self.model = HybridCED(cfg)
        finally:
            torch.set_default_dtype(dtype)
        cache_config = vllm_config.cache_config
        scale = cfg.head_dim ** -0.5
        layers = {}
        for i, kind in enumerate(cfg.layout):
            if kind == "P":
                continue
            layers[str(i)] = Attention(cfg.num_heads, cfg.head_dim, scale,
                                       num_kv_heads=cfg.swa_kv_heads if kind == "S" else cfg.global_kv_heads,
                                       cache_config=cache_config,
                                       per_layer_sliding_window=cfg.window if kind == "S" else None,
                                       prefix=f"vllm_attn.{i}")
        self.side_index = len(cfg.layout)
        if self.model.ngrams:  # n-gram history: one never-attended sliding-window layer
            layers[str(self.side_index)] = Attention(cfg.num_heads, cfg.head_dim, scale,
                                                     num_kv_heads=cfg.swa_kv_heads, cache_config=cache_config,
                                                     per_layer_sliding_window=cfg.window,
                                                     prefix=f"vllm_attn.{self.side_index}")
            if cfg.head_dim // 2 < _SCALE + 4 * len(self.model.ngrams) or cfg.branches != 4:
                raise NotImplementedError("n-gram state does not fit one K slot")
        self.vllm_attn = nn.ModuleDict(layers)
        # vLLM's weight-transfer engines (NCCL / IPC) wrap updates in initialize/finalize_layerwise_reload,
        # which moves modules to meta and reloads them through per-parameter weight loaders. Our
        # parameters have none; skip our modules there, so their tensors stay live and load_weights
        # copies into them in place (CUDA graphs keep their addresses).
        from vllm.model_executor.model_loader.reload import meta as reload_meta

        reload_meta.SKIP_MODULES.update(type(m).__name__ for m in self.model.modules())
        self.full_name = f"vllm_attn.{next(i for i, k in enumerate(cfg.layout) if k in 'FG')}"
        self.side_name = f"vllm_attn.{self.side_index}"
        self.decoder = None
        self._batch = self._state = None
        self.max_len = vllm_config.model_config.max_model_len
        self._stats = {}
        self._pending = {}  # expert gate/up halves waiting for their partner (live weight updates)

    # -- weights ----------------------------------------------------------------------------------

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """First call: build the model from the export (meta -> device, as ``ohara.serve.load_model``).
        Later calls (RL weight refresh on a live engine, any subset of tensors): copy in place, so
        parameter addresses and the captured CUDA graphs stay valid."""
        from ohara.serve import _fuse_gate_up

        device = torch.device("cuda", torch.cuda.current_device())
        state = {}
        for name, tensor in weights:
            name = name.removeprefix("model.")  # export keys, or this wrapper's parameter names
            if name.startswith("mtp."):
                continue
            keep = name.endswith(KEEP_FP32) or not tensor.is_floating_point()
            state[name] = tensor.to(device=device, dtype=None if keep else torch.bfloat16)
        model = self.model
        if self.decoder is not None:
            # Weight transfer sends one tensor (or chunk) per call: with the fused w13 expert layout the
            # gate and up halves are held back until both have arrived, then converted together.
            accepted = {f"model.{k}" for k in state}
            for key in [k for k in state if k.endswith((".w_gate", ".w_up"))]:
                prefix = key.rsplit(".", 1)[0]
                if getattr(model.get_submodule(prefix), "expert_layout", "split") != "w13":
                    continue
                self._pending[key] = state.pop(key)
                gate, up = prefix + ".w_gate", prefix + ".w_up"
                if gate in self._pending and up in self._pending:
                    state[gate], state[up] = self._pending.pop(gate), self._pending.pop(up)
            with torch.no_grad():
                result = model.load_state_dict(state, strict=False)  # copy_ into the live tensors
                if result.unexpected_keys:
                    raise KeyError(f"unknown weights {result.unexpected_keys[:5]}")
                from ohara.kernels import moe

                # Only the expert blocks whose gate/up arrived in this call (NCCL transfer sends ~50
                # chunks per sync); with quack (w13 layout, GB300) there is no cache at all.
                touched = {k.rsplit(".", 1)[0] for k in state if k.endswith((".w_gate", ".w_up", ".w13"))}
                for name in touched:
                    module = model.get_submodule(name)
                    cache = getattr(module, "gate_up_cache", None)
                    if cache is not None:
                        cache.copy_(moe.gate_up_cache(module.w_gate, module.w_up))
            return accepted
        model.load_state_dict(state, strict=False, assign=True)
        stale = [k for k, v in model.state_dict().items() if v.is_meta and not k.endswith("expert_counts")]
        if stale:
            raise KeyError(f"checkpoint lacks {len(stale)} tensors, e.g. {stale[:3]}")
        for module in model.modules():  # transient MoE statistics are not saved
            if "expert_counts" in module._buffers:
                module.expert_counts = torch.zeros(module.num_experts, dtype=torch.long, device=device)
                module.qb_samples = torch.empty(0, module.num_experts, device=device)
        model.to(device).eval()
        _fuse_gate_up(model, device)
        self.decoder = Decoder(model)
        if _PROFILE:  # time the per-token modules too (MoE, vLLM S/F attention, n-gram math)
            for layer in model.layers:
                layer.experts.forward = _profiled("moe", self, layer.experts.forward)
            for name, attn in self.vllm_attn.items():
                attn.forward = _profiled("vattn", self, attn.forward)
            self._ngram = _profiled("ngram", self, self._ngram)
        from . import moe_configs

        if moe_configs.pin(device):  # fixed MoE GEMM configs: no quack autotuning while serving
            moe_configs.warm(model.layers[0].experts, device)
        return {name for name, _ in self.named_parameters()}

    # -- vLLM interface ---------------------------------------------------------------------------

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embedding(input_ids)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", torch.bfloat16):
            return self.model.lm_head(hidden_states).float()

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
        if _CPROFILE and not torch.cuda.is_current_stream_capturing():
            return _cprofiled(self._forward_autocast, input_ids, positions)
        if _TORCHPROF and not torch.cuda.is_current_stream_capturing() and input_ids.size(0) > 1024:
            return _torchprofiled(self._forward_autocast, input_ids, positions)
        return self._forward_autocast(input_ids, positions)

    def _forward_autocast(self, input_ids, positions):
        with torch.autocast("cuda", torch.bfloat16):  # the reference runs under BF16 autocast
            if not _PROFILE or torch.cuda.is_current_stream_capturing():
                return self._forward(input_ids, positions)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            hidden = self._forward(input_ids, positions)
            end.record()
            batch = self._batch
            kind = "none" if batch is None else "decode" if batch.decode_only else (
                "prefill" if not batch.decode else "mixed")
            _EVENTS.append((f"forward/{kind}", start, end))
            return hidden

    # -- forward ----------------------------------------------------------------------------------
    #
    # Breakable CUDA graphs (VLLM_USE_BREAKABLE_CUDAGRAPH=1, cudagraph_mode PIECEWISE): everything
    # here is captured per token count except the ``_op_*`` functions (and vLLM's own attention ops),
    # which end the graph segment, run eagerly on every replay with that step's metadata (host-side
    # request layout included) and write into output buffers allocated by the captured segments.

    def _forward(self, input_ids, positions):
        cfg, dec = self.cfg, self.decoder
        n = input_ids.size(0)
        pos = positions.long()
        cos, sin = dec._rope_table(pos)
        cos_l, sin_l = dec._rope_table(pos, long=True)
        history = torch.empty(n, 12, dtype=torch.long, device=input_ids.device)
        _op_begin(self, input_ids, positions, history)  # step layout, token ids into the n-gram state
        embeddings = []
        for ngram in self.model.ngrams:
            index = ngram.indices(history)[:, 2::3]  # hashes of p-9, p-6, p-3, p
            embeddings.append(ngram.embedding(index.to(ngram.embedding.weight.device)).flatten(-2))

        def rows(x):  # (N, 1, H, D) -> (1, N, H, D): one sequence of N tokens with per-token tables
            return x.reshape(1, n, *x.shape[2:])

        def attend(i, attention, x, encoder_output):
            kind = attention.kind
            q, gate = dec._projections(attention, x)  # (N, 1, H, D)
            q = rows(q)
            if kind == "S":
                k, v = attention.kv(x).chunk(2, -1)
                k, v = rows(k.unflatten(-1, (-1, cfg.head_dim))), v.reshape(n, -1)
                if cfg.fused_norm_rope and cfg.rotary_dim:
                    q = norm_rotary(q, attention.q_norm.weight, cos, sin, cfg.rotary_dim, attention.q_norm.eps)
                    k = norm_rotary(k, attention.k_norm.weight, cos, sin, cfg.rotary_dim, attention.k_norm.eps)
                else:
                    q = apply_rotary(attention.q_norm(q), cos, sin, cfg.rotary_dim)
                    k = apply_rotary(attention.k_norm(k), cos, sin, cfg.rotary_dim)
                y = self.vllm_attn[str(i)](q.reshape(n, -1), k.reshape(n, -1), v).view(n, 1, cfg.num_heads, -1)
            else:
                q = attention.q_norm(q)
                if cfg.global_rope:
                    q = apply_rotary(q, cos_l, sin_l, cfg.rotary_dim)
                y = torch.empty(n, 1, cfg.num_heads, cfg.head_dim, dtype=q.dtype, device=q.device)
                if kind == "P":
                    _op_sparse(self, q, y)
                else:
                    source = encoder_output if kind == "G" and cfg.bridge == "last" else x
                    k, v = attention.kv(source).chunk(2, -1)
                    k = attention.k_norm(rows(k.unflatten(-1, (-1, cfg.head_dim))))
                    if cfg.global_rope:
                        k = apply_rotary(k, cos_l, sin_l, cfg.rotary_dim)
                    v = v.reshape(n, -1)
                    if kind == "F":
                        y = self.vllm_attn[str(i)](q.reshape(n, -1), k.reshape(n, -1), v)
                        y = y.view(n, 1, cfg.num_heads, -1)
                    else:
                        _op_global(self, i, q, k.reshape(n, -1, cfg.head_dim).contiguous(),
                                   v.view(n, -1, cfg.head_dim).contiguous(), y)
            y = y * gate.sigmoid()
            return attention.output(y.flatten(-2))

        def ngram_step(slot, ngram, residual, _lookup):
            return self._ngram(slot, ngram, residual, embeddings[slot])

        residual = dec._embed(input_ids[:, None])
        hidden = dec._run(residual, [None] * len(self.model.ngrams), ngram_step, attend)
        return hidden[:, 0]

    def _caches_bound(self):
        """False in dummy runs before the KV caches exist (memory profiling)."""
        cache = self.vllm_attn[str(self.side_index)].kv_cache
        cache = cache[0] if isinstance(cache, (list, tuple)) else cache
        return cache.numel() > 0

    # -- eager parts ------------------------------------------------------------------------------

    def _begin(self, input_ids, positions, history):
        """Step layout from the attention metadata; this step's token ids into the n-gram state;
        ``history`` (N, 12) = tokens p-11 .. p of each token (eos before the start)."""
        kernels.clear_plans()
        self._batch, self._state = None, None
        history.fill_(self.cfg.eos_token_id)
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if metadata is None or not self._caches_bound() or self.full_name not in metadata:
            return
        uniform = getattr(metadata[self.full_name], "max_query_len", 0) == 1
        if _STATS:  # steps that reach Python (FULL graph replays never do)
            context = get_forward_context()
            key = (uniform, str(context.cudagraph_runtime_mode), input_ids.size(0) if uniform else "mixed")
            self._stats[key] = self._stats.get(key, 0) + 1
            if sum(self._stats.values()) % 200 == 0:
                print("ohara_vllm python-side steps:", dict(sorted(self._stats.items(), key=str)), flush=True)
        batch = self._batch = (_DecodeBatch if uniform else _Batch)(metadata, self.full_name, self.side_name,
                                                                     positions)
        if not self.model.ngrams:
            return
        cache = self._side()
        size, n = cache.size(1), batch.tokens
        slots = self._slots(n)
        ids = input_ids[:n].to(torch.int32)[:, None].view(torch.bfloat16)  # (N, 2) raw int32 bits
        cache[slots // size, slots % size, 0, 2 * _TOKEN:2 * _TOKEN + 2] = ids
        blocks, offsets, valid = self._side_slots(batch, torch.arange(11, -1, -1, device=input_ids.device))
        tokens = cache[blocks, offsets, 0, 2 * _TOKEN:2 * _TOKEN + 2].contiguous().view(torch.int32)[..., 0]
        history[:n] = torch.where(valid, tokens, self.cfg.eos_token_id)

    def _scales(self, slot, scale, out):
        """Write this step's n-gram ``scale`` (N, branches) FP32; ``out`` (N, taps, branches) = the
        scales at p-9, p-6, p-3, p (0 before the start)."""
        out.zero_()
        batch = self._batch
        if batch is None:
            return
        cache, n = self._side(), batch.tokens
        size = cache.size(1)
        lo = 2 * (_SCALE + 4 * slot)
        slots = self._slots(n)
        cache[slots // size, slots % size, 0, lo:lo + 8] = scale[:n].contiguous().view(torch.bfloat16)
        conv = self.model.ngrams[slot].conv
        width = conv.kernel_size[0]
        offsets = torch.arange(width - 1, -1, -1, device=scale.device) * conv.dilation[0]  # 9, 6, 3, 0
        blocks, inner, valid = self._side_slots(batch, offsets)
        scales = cache[blocks, inner, 0, lo:lo + 8].contiguous().view(torch.float32)
        out[:n] = torch.where(valid[..., None], scales, 0.0)

    def _global(self, i, q, k, v, y):
        """G layer: write K/V (N, kv, D) into the layer cache, attend over the cache, select."""
        cfg = self.cfg
        y.zero_()
        batch = self._batch
        if batch is None:
            return
        selects = self.model.layers[i].attention.selects
        layer = self.vllm_attn[str(i)]
        slots = get_forward_context().slot_mapping[layer.layer_name][:batch.tokens]
        cache = layer.kv_cache[0] if isinstance(layer.kv_cache, (list, tuple)) else layer.kv_cache
        layer.impl.do_kv_cache_update(layer, k[:batch.tokens], v[:batch.tokens], cache, slots)
        key_cache, value_cache = _layer_cache(layer)
        size = key_cache.size(1)
        table = batch.full_table
        if batch.decode_only:
            rows = batch.tokens
            out, selection = global_decode(q[0, :rows], key_cache, value_cache, table, batch.seq_lens, cfg.window,
                                           cfg.topk, self.max_len, selects)
            y[:rows, 0] = out
            if selects:  # the P layers' keys: selection + forced window, gathered once per G layer
                self._state = {"gathered": self._gather_selected(table, batch.seq_lens.long() - 1, selection,
                                                                 key_cache, value_cache)}
            return
        if not _MIXED_LOOP:
            rows = batch.tokens
            width = max(64, -(-batch.max_seq_len // 64) * 64)
            out, selection = global_decode(q[0, :rows], key_cache, value_cache, table[batch.request],
                                           batch.positions + 1, cfg.window, cfg.topk, width, selects)
            y[:rows, 0] = out
            if selects:
                self._state = {"gathered": self._gather_selected(table, batch.positions, selection, key_cache,
                                                                 value_cache, request=batch.request)}
            return
        state = {"prefill": {}, "decode": None}
        for r in batch.prefill:
            a, b = batch.starts[r], batch.starts[r + 1]
            index = torch.arange(batch.seq_lens[r], device=q.device)
            blocks = table[r, index // size]
            keys, values = key_cache[blocks, index % size][None], value_cache[blocks, index % size][None]
            query = q[:, a:b]
            # Causal attention + LSE in one Triton pass, bottom-right aligned for chunks after a cached
            # prefix. (SDPA with a lower-right mask has no fused kernel and falls back to the dense MATH
            # path: seconds per long chunk, stalling every request in the batch.)
            if _G_PREFILL_SDPA:  # the old path, for A/B only
                out, lse = kernels.causal_attention(query, keys, values, return_lse=True, backend="sdpa")
            else:
                out, lse = kernels._window_forward(*kernels._check_triton(query, keys, values), keys.size(1))
            selection = kernels.select_topk(query, keys, cfg.window, cfg.topk, lse=lse) if selects else None
            y[a:b, 0] = out[0]
            state["prefill"][r] = (keys, values, selection)
        if batch.decode:
            reqs, toks = batch.decode_requests, batch.decode_tokens
            rows_table, rows_lens = table[reqs], batch.seq_lens_tensor[reqs]
            out, selection = global_decode(q[0, toks], key_cache, value_cache, rows_table, rows_lens, cfg.window,
                                           cfg.topk, self.max_len, selects)
            y[toks, 0] = out
            if selects:
                state["decode"] = self._gather_selected(rows_table, rows_lens.long() - 1, selection, key_cache,
                                                        value_cache)
        self._state = state

    def _gather_selected(self, table, position, selection, key_cache, value_cache, request=None):
        """K/V (B, topk + window, kv, D) of each row's selection plus forced window (keys p-window+1..p),
        and validity. ``request`` (B,): the row's block-table row (default: row b)."""
        window, size = self.cfg.window, key_cache.size(1)
        position = position.long()
        recent = position[:, None] - torch.arange(window, device=position.device)
        index = torch.cat((selection.long().clamp_min(0), recent.clamp_min(0)), 1)
        valid = torch.cat((selection >= 0, recent >= 0), 1)
        if request is None:
            blocks = table.gather(1, (index // size).to(table.dtype)).long()
        else:
            blocks = table[request[:, None], index // size].long()
        inner = index % size
        return key_cache[blocks, inner], value_cache[blocks, inner], valid

    def _sparse(self, q, y):
        """P layer: selection + forced window over the latest G layer's K/V."""
        cfg = self.cfg
        y.zero_()
        batch, state = self._batch, self._state
        if batch is None or state is None:
            return
        if "gathered" in state:  # uniform rows (decode-only or mixed)
            keys, values, valid = state["gathered"]
            rows = batch.tokens
            y[:rows] = _dense(q[0, :rows][:, None], keys, values, valid[:, None])[0]
            return
        for r, (keys, values, selection) in state["prefill"].items():
            a, b = batch.starts[r], batch.starts[r + 1]
            query = q[:, a:b]
            if selection is None or selection.size(-1) == 0:
                out = kernels.sliding_window_attention(query, keys, values, cfg.window, "triton")
            else:
                out = kernels.sparse_index_attention(query, keys, values, selection, cfg.window, "auto")
            y[a:b, 0] = out[0]
        if state["decode"] is not None:
            keys, values, valid = state["decode"]
            toks = batch.decode_tokens
            y[toks] = _dense(q[0, toks][:, None], keys, values, valid[:, None])[0]

    def _slots(self, n):
        """n-gram state slots of this step's first ``n`` tokens; padding (-1) goes to the null block 0."""
        slots = get_forward_context().slot_mapping[self.side_name][:n].long()
        return slots.clamp_min(0)

    def _side(self):
        return _layer_cache(self.vllm_attn[str(self.side_index)])[0]  # (blocks, size, 1, D) BF16

    def _side_slots(self, batch, offsets):
        """(blocks, in-block offsets, valid) of positions ``p - offsets`` of each token."""
        size = self._side().size(1)
        t = batch.positions[:, None] - offsets
        valid = t >= 0
        t = t.clamp_min(0)
        return batch.side_table[batch.request[:, None], t // size], t % size, valid

    # -- n-gram modules (captured math) -----------------------------------------------------------

    def _ngram(self, slot, ngram, residual, embeddings):
        """``NGramBlock.rearranged`` for one token per row; the convolution's history scales come
        from the n-gram state (``_op_scales``), its history values are recomputed from token ids."""
        cfg, conv = self.cfg, ngram.conv
        branches, dim = cfg.branches, cfg.hidden_size
        r = residual[:, 0].float()  # (N, branches, dim)
        key = ngram.key(embeddings[:, 3]).unflatten(-1, (branches, dim)).float()
        gain = (1 + ngram.key_norm.weight.float()) * (1 + ngram.query_norm.weight.float())
        raw = ((key * r * gain).sum(-1) * torch.rsqrt(key.square().mean(-1) + ngram.key_norm.eps)
               * torch.rsqrt(r.square().mean(-1) + ngram.query_norm.eps) / math.sqrt(dim))
        gate = (raw.sign() * raw.abs().clamp_min(1e-6).sqrt()).sigmoid()  # (N, branches)
        value = ngram.value(embeddings).float()  # (N, 4 taps, dim)
        now = value[:, 3]
        scale = gate * torch.rsqrt(gate.square() * now.square().mean(-1, keepdim=True) + ngram.conv_norm.eps)
        width = conv.kernel_size[0]
        scales = torch.empty(r.size(0), width, branches, dtype=torch.float32, device=r.device)
        _op_scales(self, slot, scale.contiguous(), scales)
        weight = conv.weight[:, 0].float().unflatten(0, (branches, dim)) * (1 + ngram.conv_norm.weight.float())[..., None]
        taps = sum(value[:, k, None, :] * scales[:, k, :, None] * weight[..., k] for k in range(width))
        return (r + now[:, None, :] * gate[..., None] + F.silu(taps)).to(residual.dtype)[:, None]


# Eager breaks of the breakable CUDA graph capture (no-ops wrappers outside a capture).
# OHARA_VLLM_PROFILE=1: CUDA-event time per op kind and per prefill/decode/mixed step, printed every 100 steps.

_PROFILE = os.environ.get("OHARA_VLLM_PROFILE", "0") == "1"
# OHARA_VLLM_CPROFILE=1: cProfile of every Python-side forward (non-FULL-graph steps); every 100 calls the top
# cumulative entries go to $OHARA_VLLM_STACK_DIR/ohara_vllm_cprofile.<pid>.txt.
_CPROFILE = os.environ.get("OHARA_VLLM_CPROFILE", "0") == "1"
_CPROF = {"profile": None, "calls": 0}
# OHARA_VLLM_TORCHPROF=1: torch.profiler (CPU + CUDA) over Python-side forwards of > 1024 tokens (mixed/prefill
# steps) #40-#42; tables to $OHARA_VLLM_STACK_DIR/ohara_vllm_torchprof.<pid>.txt.
_TORCHPROF = os.environ.get("OHARA_VLLM_TORCHPROF", "0") == "1"
_TPROF = {"calls": 0, "prof": None, "walls": []}


def _torchprofiled(fn, *args):
    import time as _time

    from torch.profiler import ProfilerActivity, profile

    _TPROF["calls"] += 1
    n = _TPROF["calls"]
    if n < 40 or n > 42:
        return fn(*args)
    if n == 40:
        _TPROF["prof"] = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False)
        _TPROF["prof"].__enter__()
    torch.cuda.synchronize()
    begin = _time.perf_counter()
    out = fn(*args)
    torch.cuda.synchronize()
    _TPROF["walls"].append((args[0].size(0), round(_time.perf_counter() - begin, 3)))
    if n == 42:
        prof = _TPROF["prof"]
        prof.__exit__(None, None, None)
        averages = prof.key_averages()
        path = os.path.join(os.environ.get("OHARA_VLLM_STACK_DIR", "/tmp"), f"ohara_vllm_torchprof.{os.getpid()}.txt")
        with open(path, "w") as f:
            f.write(f"3 forwards (tokens, wall s incl. sync): {_TPROF['walls']}\n\n")
            f.write(averages.table(sort_by="self_device_time_total", row_limit=40, max_name_column_width=70))
            f.write("\n\n")
            f.write(averages.table(sort_by="self_cpu_time_total", row_limit=40, max_name_column_width=70))
    return out


def _cprofiled(fn, *args):
    import cProfile
    import io
    import pstats

    if _CPROF["profile"] is None:
        _CPROF["profile"] = cProfile.Profile()
    prof = _CPROF["profile"]
    prof.enable()
    try:
        return fn(*args)
    finally:
        prof.disable()
        _CPROF["calls"] += 1
        if _CPROF["calls"] % 100 == 0:
            buf = io.StringIO()
            pstats.Stats(prof, stream=buf).sort_stats("cumulative").print_stats(45)
            path = os.path.join(os.environ.get("OHARA_VLLM_STACK_DIR", "/tmp"), f"ohara_vllm_cprofile.{os.getpid()}.txt")
            with open(path, "w") as f:
                f.write(f"calls {_CPROF['calls']}\n" + buf.getvalue())
_TIMES: dict = {}
_EVENTS: list = []


def _timed(name, fn, model, *args):
    if not _PROFILE or torch.cuda.is_current_stream_capturing():
        return fn(*args)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    fn(*args)
    end.record()
    batch = model._batch
    kind = "none" if batch is None else "decode" if batch.decode_only else (
        "prefill" if not batch.decode else "mixed")
    _EVENTS.append((f"{name}/{kind}", start, end))
    if name == "begin":
        _EVENTS.append(("steps/" + kind, None, None))
        if sum(1 for e in _EVENTS if e[1] is None) >= 100:
            torch.cuda.synchronize()
            for key, a, b in _EVENTS:
                total, count = _TIMES.get(key, (0.0, 0))
                _TIMES[key] = (total + (a.elapsed_time(b) if a is not None else 0.0), count + 1)
            _EVENTS.clear()
            print("ohara_vllm op ms (total, calls):",
                  {k: (round(t), c) for k, (t, c) in sorted(_TIMES.items(), key=lambda x: -x[1][0])}, flush=True)


def _profiled(name, model, fn):
    def wrapper(*args, **kwargs):
        if torch.cuda.is_current_stream_capturing():
            return fn(*args, **kwargs)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        out = fn(*args, **kwargs)
        end.record()
        batch = model._batch
        kind = "none" if batch is None else "decode" if batch.decode_only else (
            "prefill" if not batch.decode else "mixed")
        _EVENTS.append((f"{name}/{kind}", start, end))
        return out
    return wrapper


@eager_break_during_capture
def _op_begin(model, input_ids, positions, history):
    _timed("begin", model._begin, model, input_ids, positions, history)


@eager_break_during_capture
def _op_scales(model, slot, scale, out):
    _timed("ngram_scales", model._scales, model, slot, scale, out)


@eager_break_during_capture
def _op_global(model, i, q, k, v, y):
    _timed("global", model._global, model, i, q, k, v, y)


@eager_break_during_capture
def _op_sparse(model, q, y):
    _timed("sparse", model._sparse, model, q, y)
