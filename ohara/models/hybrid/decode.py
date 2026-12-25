"""KV-cache incremental decoding for ``HybridCED`` (reuses the model's modules and weights).

    decoder = Decoder(model)
    cache = decoder.new_cache(rows=4, max_len=8192, dtype=torch.bfloat16)
    hidden = decoder.prefill(cache, prompt[None], row=0)            # (1, T, d); chunk it for long prompts
    logits = decoder.logits(hidden[:, -1])
    hidden = decoder.decode(cache, next_tokens, active, max_keys=1024)  # rows 0..B-1, one token each

The cache holds, per row (a sequence slot), what each layer kind needs to process later tokens:

- S layers: a ring buffer of the last ``window`` keys/values (slot ``position % window``);
- F and G layers: every key/value, indexed by position (G layers' are projected once per token
  from the encoder readout, ``bridge=last``, or from the layer input, ``bridge=none``);
- P layers: nothing of their own; per new query they gather the latest F/G layer's keys at its
  top-k selection (head-mean softmax probability over keys ``j <= p - window``, the semantics of
  ``kernels.select_topk``) plus the forced window ``p - window < j <= p``;
- n-gram modules: the last two token ids (hash history) and the last ``dilation * (size - 1)``
  residuals and lookup embeddings at the module (the causal convolution's history; the module
  itself runs on history + new tokens, zero history being exactly its zero padding);
- mHC mixers, GatedNorm, MoE, readouts: per token, nothing cached.

Two paths. ``prefill`` runs a chunk of ``T`` tokens for rows that share one start position with
the model's own kernels (bottom-right aligned keys: ``sliding_window_attention`` with the ring
history in front, ``causal_attention`` / ``select_topk`` / ``sparse_index_attention`` over the
cached prefix), so a whole prompt in one chunk performs the same operations as ``model(tokens)``.
``decode`` runs one token for each of the first ``B`` rows at their own positions (no padding:
each row writes key ``p`` at cache index ``p``) with dense masked attention over a static key
bound ``max_keys``; it reads no host state, so it can be captured in a CUDA graph per
``(B, max_keys)``. Rows marked inactive write to scratch slots and keep their state.

Supported: the production configuration (``bridge`` last or none, ``decoder_local=forced``, any
residual, GatedNorm, n-gram modules, global or NoPE F/G/P layers, fused norm/RoPE, XSA) and
``Config.document_mask``: there each document's logits equal running it alone (RoPE positions,
attention and the n-gram convolution restart after every ``eos_token_id``), so a row simply
restarts at position 0 after an eos (``prefill`` splits its chunk there; ``decode`` resets the
row's length and n-gram history). Track host-side lengths with ``Decoder.advance``.
Unsupported options raise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ohara.kernels import attention as kernels
from ohara.kernels.rope import apply_rotary, norm_rotary

from .model import HybridCED, exclude_own


def check_supported(cfg):
    """Raise ``NotImplementedError`` for configurations ``Decoder`` does not implement."""
    if cfg.decoder_local != "forced":
        raise NotImplementedError("decoding supports decoder_local=forced only (no own-KV SWA branch)")
    if cfg.bridge == "fa" and "G" in cfg.layout:
        raise NotImplementedError("decoding supports bridge=last or bridge=none, not bridge=fa")
    if getattr(cfg, "short_conv", "none") != "none":
        raise NotImplementedError("decoding does not implement short_conv (no convolution state cache)")
    if getattr(cfg, "rel_bias", False):
        raise NotImplementedError("decoding does not implement rel_bias")
    if "K" in cfg.layout:
        raise NotImplementedError("decoding does not implement K (Kimi Delta) layers")


@dataclass
class KVCache:
    """Static per-row decoding state; see the module docstring. Index ``max_len`` of the F/G
    caches and ``window`` of the rings are scratch slots for inactive rows."""

    rows: int
    max_len: int
    lengths: torch.Tensor  # (rows,) int64: tokens cached per row
    full: dict  # layer -> (k, v), each (rows, max_len + 1, kv_heads, head_dim)
    ring: dict  # layer -> (k, v), each (rows, window + 1, kv_heads, head_dim)
    tokens: torch.Tensor  # (rows, 2) int64: the last two token ids (eos before the start)
    ngram_residual: list  # per module: (rows, width, branches, hidden)
    ngram_lookup: list  # per module: (rows, width, ngram_dim)
    eos: int = 0

    def reset(self, row):
        """Forget row ``row`` (the next prefill starts at position 0)."""
        self.lengths[row] = 0
        self.tokens[row] = self.eos
        for history in (*self.ngram_residual, *self.ngram_lookup):
            history[row] = 0

    def memory_bytes(self):
        tensors = [t for pair in (*self.full.values(), *self.ring.values()) for t in pair]
        tensors += [*self.ngram_residual, *self.ngram_lookup]
        return sum(t.numel() * t.element_size() for t in tensors)


class Decoder:
    """Incremental forward passes of a ``HybridCED`` in eval mode (call under ``torch.no_grad``
    or ``inference_mode``, and under the same autocast as the full forward it should match)."""

    def __init__(self, model: HybridCED):
        cfg = model.config
        check_supported(cfg)
        self.model, self.cfg = model, cfg
        self.document_mask = bool(getattr(cfg, "document_mask", False))
        layout = cfg.layout
        self.attentions = [layer.attention for layer in model.layers]
        # The F/G layer whose KV and selection each P layer reuses.
        self.source = {}
        latest = None
        for i, kind in enumerate(layout):
            if kind in "FG":
                latest = i
            elif kind == "P":
                self.source[i] = latest
        device = model.embedding.weight.device
        base = model._rope_frequencies
        split = 4096  # model.rope_table's exact position split
        self._rope_low = torch.tensor(base, device=device) if cfg.rotary_dim else None
        self._rope_high = (torch.tensor([split * f % (2 * math.pi) for f in base], device=device)
                           if cfg.rotary_dim else None)
        self._rope_split = split
        long_base = getattr(model, "_rope_frequencies_long", None) or base  # F/G/P (ABF) table
        self._rope_low_long = torch.tensor(long_base, device=device) if cfg.rotary_dim else None
        self._rope_high_long = (torch.tensor([split * f % (2 * math.pi) for f in long_base], device=device)
                                if cfg.rotary_dim else None)

    # -- cache ----------------------------------------------------------------------------------

    def new_cache(self, rows, max_len, *, device=None, dtype=None) -> KVCache:
        """Preallocated caches for ``rows`` sequences of at most ``max_len`` tokens. ``dtype`` is
        the activation dtype (the autocast dtype, or the weights' without autocast)."""
        cfg, model = self.cfg, self.model
        device = device or model.embedding.weight.device
        dtype = dtype or model.embedding.weight.dtype
        full, ring = {}, {}
        for i, kind in enumerate(cfg.layout):
            if kind == "S":
                shape = (rows, cfg.window + 1, cfg.swa_kv_heads, cfg.head_dim)
                ring[i] = (torch.zeros(shape, device=device, dtype=dtype), torch.zeros(shape, device=device, dtype=dtype))
            elif kind in "FG":
                shape = (rows, max_len + 1, cfg.global_kv_heads, cfg.head_dim)
                full[i] = (torch.zeros(shape, device=device, dtype=dtype), torch.zeros(shape, device=device, dtype=dtype))
        residuals, lookups = [], []
        for ngram in model.ngrams:
            width = self._conv_width(ngram)
            residuals.append(torch.zeros(rows, width, cfg.branches, cfg.hidden_size, device=device, dtype=dtype))
            lookups.append(torch.zeros(rows, width, cfg.ngram_dim, device=device, dtype=ngram.embedding.weight.dtype))
        cache = KVCache(rows=rows, max_len=max_len,
                        lengths=torch.zeros(rows, dtype=torch.long, device=device),
                        full=full, ring=ring,
                        tokens=torch.full((rows, 2), cfg.eos_token_id, dtype=torch.long, device=device),
                        ngram_residual=residuals, ngram_lookup=lookups, eos=cfg.eos_token_id)
        return cache

    @staticmethod
    def _conv_width(ngram):
        return ngram.conv.dilation[0] * (ngram.conv.kernel_size[0] - 1)

    # -- shared pieces --------------------------------------------------------------------------

    def _rope_table(self, positions, long=False):
        """``model.rope_table`` for arbitrary (N,) positions, without host tensors (graph-safe). ``long``: the
        F/G/P layers' table (ABF base)."""
        split = self._rope_split
        high, low = (self._rope_high_long, self._rope_low_long) if long else (self._rope_high, self._rope_low)
        angles = ((positions // split).float()[:, None] * high + (positions % split).float()[:, None] * low)
        return angles.cos(), angles.sin()

    def _backend(self, device):
        cfg = self.cfg
        return "torch" if cfg.backend == "torch" or device.type != "cuda" else cfg.attention_backend

    def _embed(self, tokens):
        embeddings = self.model.embedding(tokens)
        if torch.is_autocast_enabled(tokens.device.type) and not self.cfg.fp32_residual:
            embeddings = embeddings.to(torch.get_autocast_dtype(tokens.device.type))
        return embeddings.unsqueeze(-2).expand(-1, -1, self.cfg.branches, -1)

    def _projections(self, attention, x):
        cfg = self.cfg
        if cfg.optimizer_layout == "qwen":
            return (p(x).unflatten(-1, (cfg.num_heads, cfg.head_dim)) for p in (attention.q, attention.gate))
        return attention.q_gate(x).unflatten(-1, (cfg.num_heads, 2 * cfg.head_dim)).chunk(2, -1)

    def _run(self, residual, lookups, ngram_step, attend):
        """``HybridCED.forward``'s layer loop with ``attend(i, attention, x, encoder_output)`` as the
        attention and ``ngram_step(slot, ngram, residual, lookup)`` as the n-gram modules."""
        cfg, model = self.cfg, self.model
        pending, encoder_output = None, None
        for i, layer in enumerate(model.layers):
            readout = i == cfg.encoder_layers and model.encoder_readout is not None
            if pending is not None and (readout or i + 1 in cfg.ngram_layers):
                residual, pending = layer.expert_mixer.write(residual, *pending), None
            if readout:
                encoder_output = model.encoder_readout(residual)
            for slot, at in enumerate(cfg.ngram_layers):
                if at == i + 1:
                    residual = ngram_step(slot, model.ngrams[slot], residual, lookups[slot])
            # Layer.forward with this module's attention.
            if pending is None:
                x, mixing = layer.attention_mixer.read(residual)
            else:
                residual, x, mixing = layer.attention_mixer.write_read(residual, *pending)
            output = attend(i, layer.attention, x, encoder_output)
            residual, x, mixing = layer.expert_mixer.write_read(residual, output, mixing)
            output, _ = layer.experts(x)
            pending = (output, mixing)
        return model.readout(model.layers[-1].expert_mixer.write(residual, *pending))

    def logits(self, hidden):
        return self.model.lm_head(hidden)

    # -- prefill: T tokens for rows row..row+B-1, all starting at ``start`` ----------------------

    def advance(self, length, tokens):
        """A row's cached length after feeding ``tokens`` (ints) at ``length``: with document
        masking it restarts at 0 after every eos."""
        if not self.document_mask:
            return length + len(tokens)
        for token in tokens:
            length = 0 if token == self.cfg.eos_token_id else length + 1
        return length

    @torch.no_grad()
    def prefill(self, cache: KVCache, tokens, *, row=0, start=None, lengths=None):
        """Process ``tokens`` (B, T) for cache rows ``row .. row + B - 1`` (or the rows listed in
        ``row``), which must all hold ``start`` tokens (default: read from ``cache.lengths`` of
        the first row, a host sync). ``lengths`` (B,) int64: ragged rows, right-padded; row b
        keeps only its first ``lengths[b]`` tokens (padding leaves nothing that is ever read).
        Returns the final hidden states (B, T, d); apply ``logits`` to the positions you need.
        With document masking and an eos inside the chunk, rows run one at a time from their own
        lengths (``lengths`` is then unsupported)."""
        eos = self.cfg.eos_token_id
        if not isinstance(row, int):
            row = torch.as_tensor(row, dtype=torch.long, device=tokens.device)
        if self.document_mask and lengths is not None:
            raise NotImplementedError("ragged prefill with document masking")
        if self.document_mask and bool((tokens[:, :-1] == eos).any()):
            if not isinstance(row, int):
                raise NotImplementedError("document masking with a row list")
        if self.document_mask and bool((tokens[:, :-1] == eos).any()):
            hidden = []
            for b in range(tokens.size(0)):
                ids, pieces, begin = tokens[b].tolist(), [], 0
                for end in [i + 1 for i, t in enumerate(ids) if t == eos] + [len(ids)]:
                    if end > begin:
                        pieces.append(self._prefill(cache, tokens[b:b + 1, begin:end], row + b, None))
                    begin = end
                hidden.append(torch.cat(pieces, 1))
            return torch.cat(hidden)
        return self._prefill(cache, tokens, row, start, lengths)

    def _prefill(self, cache, tokens, row, start, lengths=None):
        cfg = self.cfg
        batch, length = tokens.shape
        device = tokens.device
        listed = not isinstance(row, int)
        rows = row if listed else slice(row, row + batch)  # F/G caches: views for a row range
        row_index = row if listed else torch.arange(row, row + batch, device=device)
        if start is None:
            start = int(cache.lengths[row_index[0]])
        if start + length > cache.max_len:
            raise ValueError(f"cache holds {cache.max_len} tokens per row; {start} + {length} do not fit")
        positions = torch.arange(start, start + length, device=device)
        cos, sin = self._rope_table(positions) if cfg.rotary_dim else (None, None)
        cos_l, sin_l = self._rope_table(positions, long=True) if cfg.rotary_dim else (None, None)
        backend = self._backend(device)
        state = {"kv": None, "selection": None}

        def rotate(x):
            return apply_rotary(x, cos, sin, cfg.rotary_dim) if cfg.rotary_dim else x

        def rotate_long(x):  # F/G/P layers (ABF)
            return apply_rotary(x, cos_l, sin_l, cfg.rotary_dim) if cfg.rotary_dim else x

        def attend(i, attention, x, encoder_output):
            kind = attention.kind
            q, gate = self._projections(attention, x)
            fuse = cfg.fused_norm_rope and kind == "S" and cfg.rotary_dim > 0
            if fuse:
                q = norm_rotary(q, attention.q_norm.weight, cos, sin, cfg.rotary_dim, attention.q_norm.eps)
            else:
                q = attention.q_norm(q)
            if kind == "S":
                k, v = attention.kv(x).chunk(2, -1)
                k, v = (a.unflatten(-1, (-1, cfg.head_dim)) for a in (k, v))
                if fuse:
                    k = norm_rotary(k, attention.k_norm.weight, cos, sin, cfg.rotary_dim, attention.k_norm.eps)
                else:
                    q, k = rotate(q), rotate(attention.k_norm(k))
                ring_k, ring_v = cache.ring[i]
                history = min(start, cfg.window - 1)
                slots = torch.arange(start - history, start, device=device) % cfg.window
                keys = torch.cat((ring_k[row_index[:, None], slots], k), 1)
                values = torch.cat((ring_v[row_index[:, None], slots], v), 1)
                if lengths is None:
                    keep = min(length, cfg.window)
                    ring_k[row_index[:, None], positions[-keep:] % cfg.window] = k[:, -keep:]
                    ring_v[row_index[:, None], positions[-keep:] % cfg.window] = v[:, -keep:]
                else:  # each row's last window positions before its own end
                    last = (start + lengths)[:, None] - cfg.window + torch.arange(cfg.window, device=device)
                    fresh = (last >= start)[..., None, None]
                    take = (last - start).clamp(0, length - 1)[..., None, None].expand(-1, -1, *k.shape[2:])
                    slot = last % cfg.window
                    for ring, new in ((ring_k, k), (ring_v, v)):
                        ring[row_index[:, None], slot] = torch.where(fresh, new.gather(1, take),
                                                                     ring[row_index[:, None], slot])
                y = kernels.sliding_window_attention(q, keys, values, cfg.window, backend)
                y = exclude_own(y, v) if attention.exclusive else y
            elif kind == "P":
                keys, values = state["kv"]
                if cfg.global_rope:
                    q = rotate_long(q)
                if state["selection"].size(-1) == 0:
                    y = kernels.sliding_window_attention(q, keys, values, cfg.window, backend)
                else:
                    y = kernels.sparse_index_attention(q, keys, values, state["selection"], cfg.window,
                                                       "torch" if backend == "torch" else "auto")
                y = exclude_own(y, values[:, start:]) if attention.exclusive else y
            else:
                source = encoder_output if kind == "G" and cfg.bridge == "last" else x
                k, v = attention.kv(source).chunk(2, -1)
                k, v = (a.unflatten(-1, (-1, cfg.head_dim)) for a in (k, v))
                k = attention.k_norm(k)
                if cfg.global_rope:
                    q, k = rotate_long(q), rotate_long(k)
                cache_k, cache_v = cache.full[i]
                cache_k[rows, start:start + length] = k
                cache_v[rows, start:start + length] = v
                keys, values = cache_k[rows, :start + length], cache_v[rows, :start + length]
                state["kv"] = (keys, values)
                causal = "auto" if backend in ("auto", "fa4") else "sdpa"
                if attention.selects:
                    y, lse = kernels.causal_attention(q, keys, values, return_lse=True, backend=causal)
                    state["selection"] = kernels.select_topk(q, keys, cfg.window, cfg.topk, lse=lse)
                else:
                    y = kernels.causal_attention(q, keys, values, backend=causal)
                y = exclude_own(y, v) if attention.exclusive else y
            y = y * gate.sigmoid()
            return attention.output(y.flatten(-2))

        history_tokens = cache.tokens[rows]
        lookups = [ngram.lookup(torch.cat((history_tokens, tokens), 1))[:, 2:] for ngram in self.model.ngrams]

        def ngram_step(slot, ngram, residual, lookup):
            width = self._conv_width(ngram)
            residuals = torch.cat((cache.ngram_residual[slot][rows], residual), 1)
            embeddings = torch.cat((cache.ngram_lookup[slot][rows], lookup.to(cache.ngram_lookup[slot].dtype)), 1)
            cache.ngram_residual[slot][rows] = _tail(residuals, width, lengths)
            cache.ngram_lookup[slot][rows] = _tail(embeddings, width, lengths)
            # contiguous: the time slice is a view whose batch stride spans the history; the mHC
            # kernels read the residual as (rows, branches * dim) with row stride branches * dim
            # (S19 / INCIDENTS E7: rows 1.. of a batched decode read shifted memory).
            return ngram(residuals, embeddings)[:, width:].contiguous()

        hidden = self._run(self._embed(tokens), lookups, ngram_step, attend)
        cache.tokens[rows] = _tail(torch.cat((history_tokens, tokens), 1), 2, lengths)
        cache.lengths[rows] = start + (length if lengths is None else lengths)
        if self.document_mask:  # a row whose chunk ends in eos starts a new document next
            for b in (tokens[:, -1] == cfg.eos_token_id).nonzero()[:, 0].tolist():
                cache.reset(int(row_index[b]))
        return hidden

    # -- decode: one token for each of rows 0..B-1 ------------------------------------------------

    @torch.no_grad()
    def decode(self, cache: KVCache, tokens, active, *, max_keys):
        """One token per row for rows ``0 .. B-1`` (``tokens`` and ``active`` of shape (B,)), each
        at its own position ``cache.lengths[b]``. Attention reads keys ``< max_keys`` (a static
        bound >= every active row's length + 1). Inactive rows compute garbage, write only to
        scratch slots and keep their lengths and histories. Returns hidden states (B, d)."""
        cfg = self.cfg
        batch = tokens.size(0)
        device = tokens.device
        max_keys = min(max_keys, cache.max_len)
        rows = torch.arange(batch, device=device)
        position = cache.lengths[:batch]
        write = torch.where(active, position, cache.max_len)
        ring_write = torch.where(active, position % cfg.window, cfg.window)
        cos, sin = self._rope_table(position) if cfg.rotary_dim else (None, None)
        cos_l, sin_l = self._rope_table(position, long=True) if cfg.rotary_dim else (None, None)

        def rotate(x):  # (B, 1, H, D) as one sequence of B tokens with per-token positions
            if not cfg.rotary_dim:
                return x
            return apply_rotary(x.reshape(1, batch, *x.shape[2:]), cos, sin, cfg.rotary_dim).view_as(x)

        def rotate_long(x):  # F/G/P layers (ABF)
            if not cfg.rotary_dim:
                return x
            return apply_rotary(x.reshape(1, batch, *x.shape[2:]), cos_l, sin_l, cfg.rotary_dim).view_as(x)

        def norm_rotate(x, norm):
            flat = x.reshape(1, batch, *x.shape[2:])
            return norm_rotary(flat, norm.weight, cos, sin, cfg.rotary_dim, norm.eps).view_as(x)

        window_offsets = torch.arange(cfg.window, device=device)
        ring_positions = position[:, None] - (position[:, None] - window_offsets) % cfg.window
        ring_valid = ring_positions >= 0
        key_index = torch.arange(max_keys, device=device)
        causal_valid = key_index <= position[:, None]
        candidates = causal_valid & (key_index <= position[:, None] - cfg.window)
        recent = position[:, None] - window_offsets  # the forced window, (B, window)
        recent_valid = recent >= 0
        state = {"kv": None, "selection": None}

        def attend(i, attention, x, encoder_output):
            kind = attention.kind
            q, gate = self._projections(attention, x)
            fuse = cfg.fused_norm_rope and kind == "S" and cfg.rotary_dim > 0
            q = norm_rotate(q, attention.q_norm) if fuse else attention.q_norm(q)
            if kind == "S":
                k, v = attention.kv(x).chunk(2, -1)
                k, v = (a.unflatten(-1, (-1, cfg.head_dim)) for a in (k, v))
                if fuse:
                    k = norm_rotate(k, attention.k_norm)
                else:
                    q, k = rotate(q), rotate(attention.k_norm(k))
                ring_k, ring_v = cache.ring[i]
                ring_k[rows, ring_write] = k[:, 0]
                ring_v[rows, ring_write] = v[:, 0]
                y = _dense(q, ring_k[:batch, :cfg.window], ring_v[:batch, :cfg.window], ring_valid[:, None])[0]
                y = exclude_own(y, v) if attention.exclusive else y
            elif kind == "P":
                keys, values = state["kv"]
                if cfg.global_rope:
                    q = rotate_long(q)
                selection = state["selection"]
                index = torch.cat((selection.clamp_min(0), recent.clamp(0, max_keys - 1)), 1)
                valid = torch.cat((selection >= 0, recent_valid), 1)
                gather = index[:, :, None, None].expand(-1, -1, *keys.shape[2:])
                y = _dense(q, keys.gather(1, gather), values.gather(1, gather), valid[:, None])[0]
                if attention.exclusive:
                    y = exclude_own(y, values[rows, position.clamp_max(max_keys - 1)][:, None])
            else:
                source = encoder_output if kind == "G" and cfg.bridge == "last" else x
                k, v = attention.kv(source).chunk(2, -1)
                k, v = (a.unflatten(-1, (-1, cfg.head_dim)) for a in (k, v))
                k = attention.k_norm(k)
                if cfg.global_rope:
                    q, k = rotate_long(q), rotate_long(k)
                cache_k, cache_v = cache.full[i]
                cache_k[rows, write] = k[:, 0]
                cache_v[rows, write] = v[:, 0]
                keys, values = cache_k[:batch, :max_keys], cache_v[:batch, :max_keys]
                state["kv"] = (keys, values)
                y, probabilities = _dense(q, keys, values, causal_valid[:, None], probabilities=attention.selects)
                if attention.selects:
                    state["selection"] = _top(probabilities, candidates[:, None], cfg.topk)[:, 0]
                y = exclude_own(y, v) if attention.exclusive else y
            y = y * gate.sigmoid()
            return attention.output(y.flatten(-2))

        history_tokens = cache.tokens[:batch]
        step_tokens = torch.cat((history_tokens, tokens[:, None]), 1)
        lookups = [ngram.lookup(step_tokens)[:, 2:] for ngram in self.model.ngrams]
        keep = active[:, None, None, None]

        def ngram_step(slot, ngram, residual, lookup):
            width = self._conv_width(ngram)
            history_r, history_l = cache.ngram_residual[slot], cache.ngram_lookup[slot]
            residuals = torch.cat((history_r[:batch], residual), 1)
            embeddings = torch.cat((history_l[:batch], lookup.to(history_l.dtype)), 1)
            history_r[:batch] = torch.where(keep, residuals[:, 1:], history_r[:batch])
            history_l[:batch] = torch.where(keep[..., 0], embeddings[:, 1:], history_l[:batch])
            return ngram(residuals, embeddings)[:, width:].contiguous()  # see _prefill's ngram_step

        hidden = self._run(self._embed(tokens[:, None]), lookups, ngram_step, attend)[:, 0]
        cache.tokens[:batch] = torch.where(active[:, None], step_tokens[:, 1:], history_tokens)
        advanced = position + active.long()
        if self.document_mask:  # after an eos the row restarts as a fresh sequence
            ended = active & (tokens == cfg.eos_token_id)
            advanced = torch.where(ended, 0, advanced)
            cache.tokens[:batch] = torch.where(ended[:, None], cfg.eos_token_id, cache.tokens[:batch])
            for history in (*cache.ngram_residual, *cache.ngram_lookup):
                mask = ended.view(-1, *[1] * (history.dim() - 1))
                history[:batch] = torch.where(mask, 0, history[:batch])
        cache.lengths[:batch] = advanced
        return hidden


def _tail(x, width, lengths=None):
    """The last ``width`` entries along dim 1 of ``x`` = (``width`` history entries, chunk); for
    ragged rows the ``width`` entries before each row's end, index ``width + lengths[b]``."""
    if lengths is None:
        return x[:, -width:]
    index = lengths[:, None] + torch.arange(width, device=x.device)
    index = index.view(*index.shape, *[1] * (x.dim() - 2)).expand(-1, -1, *x.shape[2:])
    return x.gather(1, index)


def _scores(q, k):
    """(B, G, Lq*g, S) FP32 scaled scores of q (B, Lq, H, D) against k (B, S, G, D), G KV heads,
    with q's heads grouped per KV head: rows are (query, head-in-group) pairs."""
    batch, length, heads, dim = q.shape
    groups = k.size(2)
    query = q.unflatten(2, (groups, heads // groups)).permute(0, 2, 1, 3, 4).reshape(batch * groups, -1, dim)
    keys = k.permute(0, 2, 3, 1).reshape(batch * groups, dim, k.size(1))
    if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16) and k.dtype == q.dtype:
        try:  # BF16 products with FP32 accumulation and output, as the kernels.
            scores = torch.bmm(query, keys, out_dtype=torch.float32)
        except (TypeError, RuntimeError):
            scores = torch.bmm(query, keys).float()
    else:
        scores = torch.bmm(query.float(), keys.float())
    return scores.view(batch, groups, -1, k.size(1)) * dim ** -0.5


def _dense(q, k, v, mask, probabilities=False):
    """Masked attention of q (B, Lq, H, D) over k/v (B, S, G, D) with ``mask`` (B, Lq, S) (or
    broadcastable). Returns (y (B, Lq, H, D), head probabilities (B, G, Lq, g, S) FP32 or None).
    Softmax in FP32; the PV product in v's dtype with FP32 accumulation, as the kernels."""
    with torch.autocast(q.device.type, enabled=False):
        batch, length, heads, dim = q.shape
        groups = k.size(2)
        group = heads // groups
        scores = _scores(q, k.to(q.dtype)).view(batch, groups, length, group, -1)
        scores = scores.masked_fill(~mask[:, None, :, None, :], -torch.inf)
        # nan_to_num: rows with no visible key (only inactive decode rows) output zeros, not NaN.
        weights = (scores - scores.logsumexp(-1, keepdim=True)).exp().nan_to_num_(0.0)
        values = v.permute(0, 2, 1, 3).reshape(batch * groups, -1, dim)
        y = torch.bmm(weights.to(v.dtype).view(batch * groups, length * group, -1), values)
        y = y.view(batch, groups, length, group, dim).permute(0, 2, 1, 3, 4).reshape(batch, length, heads, dim)
        return y.to(q.dtype), (weights if probabilities else None)


def _top(probabilities, candidates, topk):
    """``select_topk`` from head probabilities (B, G, Lq, g, S) and a candidate mask (B, Lq, S):
    (B, Lq, min(topk, S)) int32 key indices by head-mean probability, -1 where no candidate."""
    mean = probabilities.mean((1, 3))
    ranked = mean.masked_fill(~candidates, -1.0)
    count = min(topk, ranked.size(-1))
    values, indices = ranked.topk(count, dim=-1, sorted=False)
    return torch.where(values >= 0, indices, -1).to(torch.int32)
