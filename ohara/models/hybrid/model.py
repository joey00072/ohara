"""Hybrid causal encoder-decoder: HySparse2 attention, DeepSeek-V4.1 CED, Qwen3.8 MoE.

The encoder mixes sliding-window (S) and full (F) attention. Decoder G layers
take their KV from encoder hidden states (KV bridging), so prefill can stop
after the encoder; P layers reuse the latest F/G layer's KV and its oracle
token selection. Each attention kind has one entry point (``window_attention``,
``causal_attention``, ``selected_attention``) backed by ``ohara.kernels.attention``;
``Config.attention_backend="torch"`` runs the dense masked SDPA references instead.

Under autocast the residual stream is stored in the compute dtype (``fp32_residual``
keeps FP32); mixing weights, norms and the residual add itself run in FP32.

The model holds no parallelism or quantization code. Hooks for applying them from
outside: ``blocks()`` (wrap/checkpoint units), the ``Experts`` modules (expert
parallelism), ``optimizer_roles()``, ``estimate_flops()``, the module-level attention
entry points, and ``init_weights()`` after a meta-device build.
"""

import dataclasses
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ohara.kernels import attention as kernels
from ohara.kernels import mhc
from ohara.kernels import ngram as ngram_kernels
from ohara.kernels.cross_entropy import linear_cross_entropy
from ohara.kernels.rope import apply_rotary, norm_rotary
from ohara.kernels.rope import frequencies as rotary_frequencies
from ohara.models.qwen38.model import Experts, GatedResidual
from ohara.models.qwen38.ngram import NGram, hash_multipliers, prime_sizes
from ohara.models.qwen38.ops import RMSNorm

from .config import Config


def exclude_own(y, v):
    """XSA: remove each head's output component along its token's own value vector."""
    own = F.normalize(v, dim=-1).unsqueeze(3)
    y = y.unflatten(2, (v.size(2), -1))
    return (y - (y * own).sum(-1, keepdim=True) * own).flatten(2, 3)


def attend(q, k, v, mask=None, causal=False, exclusive=False):
    """Dense SDPA over (batch, time, heads, dim) with shared KV heads: the reference path."""
    y = F.scaled_dot_product_attention(*(a.transpose(1, 2) for a in (q, k, v)), attn_mask=mask,
                                       is_causal=causal, enable_gqa=q.size(2) != k.size(2)).transpose(1, 2)
    return exclude_own(y, v) if exclusive else y


def documents(state):
    """Keyword arguments restricting attention to packed documents (``Config.document_mask``)."""
    starts = getattr(state, "starts", None)
    return {} if starts is None else dict(starts=starts, ends=state.ends)


def window_attention(q, k, v, state, exclusive=False):
    """S layers and the gated local branch: causal sliding window of ``state.window``."""
    y = kernels.sliding_window_attention(q, k, v, state.window, state.backend, **documents(state))
    return exclude_own(y, v) if exclusive else y


def causal_attention(q, k, v, state, exclusive=False, return_lse=False):
    """F and G layers: full causal attention, optionally with the (B, T, H) FP32 log-sum-exp."""
    # With FA4 allowed, one pass returns the LSE for selection; else cuDNN SDPA plus a Triton LSE pass.
    backend = "auto" if state.backend in ("auto", "fa4") else "sdpa"
    if state.backend == "torch" and documents(state):
        backend = "torch"  # Document masks run Triton on CUDA unless the reference is asked for.
    y = kernels.causal_attention(q, k, v, return_lse=return_lse, backend=backend, **documents(state))
    y, lse = y if return_lse else (y, None)
    y = exclude_own(y, v) if exclusive else y
    return (y, lse) if return_lse else y


def selected_attention(q, k, v, state, exclusive=False):
    """P layers: the forced recent window plus the ``state.selection`` indices."""
    if state.selection.size(-1) == 0:
        return window_attention(q, k, v, state, exclusive)
    backend = "torch" if state.backend == "torch" else "auto"
    y = kernels.sparse_index_attention(q, k, v, state.selection, state.window, backend, **documents(state))
    return exclude_own(y, v) if exclusive else y


@torch.no_grad()
def select_tokens(q, k, positions, window, topk, chunk):
    """Dense (B, T, T) mask of the forced window plus the top-k earlier tokens by head-mean
    attention probability: the reference for ``kernels.select_topk``, which the model uses."""
    batch, length, heads, dim = q.shape
    keys = k.transpose(1, 2)
    count = min(topk, length)
    rows = []
    for start in range(0, length, chunk):
        stop = min(start + chunk, length)
        query = q[:, start:stop].transpose(1, 2).unflatten(1, (k.size(2), heads // k.size(2)))
        logits = torch.einsum("bhgcd,bhtd->bhgct", query, keys).float() / math.sqrt(dim)
        distance = positions[start:stop, None] - positions[None, :]
        probabilities = logits.masked_fill(distance < 0, -torch.inf).softmax(-1).mean((1, 2))
        row = ((distance >= 0) & (distance < window)).expand(batch, -1, -1)
        if count:
            ranked = probabilities.masked_fill(distance < window, -1.0)
            values, indices = ranked.topk(count, dim=-1)
            row = row | torch.zeros_like(row).scatter_(-1, indices, values >= 0)
        rows.append(row)
    return torch.cat(rows, dim=1)


def rope_table(positions, base, split=4096):
    """(cos, sin) of shape (T, len(base)) for the rotary frequencies ``base`` (Python floats, from
    ``kernels.rope.frequencies``): ``kernels.rope.rotary_table`` without float64 on the device.

    Positions split exactly into ``hi * split + lo`` with (split * frequency) mod 2pi taken in
    float64 on the host, so the angle error stays at the 4k FP32 level at any length and no
    float64 math enters the compiled graph (inductor recomputes the table in every consumer).
    """
    low = torch.tensor(base, device=positions.device)
    high = torch.tensor([split * f % (2 * math.pi) for f in base], device=positions.device)
    angles = (positions // split).float()[:, None] * high + (positions % split).float()[:, None] * low
    return angles.cos(), angles.sin()


def document_depthwise(conv, x, positions):
    """``qwen38.ngram.causal_depthwise`` with taps that never reach before the token's document
    start (``positions``: (B, T) position within the document): each document as if alone."""
    dilation, size = conv.dilation[0], conv.kernel_size[0]
    width = dilation * (size - 1)
    content, length, weight = F.pad(x, (0, 0, width, 0)), x.size(1), conv.weight[:, 0].float()
    taps = (torch.where((positions >= (size - 1 - k) * dilation)[..., None],
                        content[:, k * dilation:k * dilation + length].float() * weight[:, k], 0.)
            for k in range(size))
    return sum(taps).to(x.dtype)


class NGramBlock(NGram):
    """``NGram`` with its math rearranged for memory traffic; same parameters and outputs.

    ``conv_norm`` of the rank-one value ``v * a_i`` (``a`` the per-branch sigmoid gate) is
    ``v * c_i * (1 + w_i)`` with ``c_i = a_i / sqrt(a_i^2 mean(v^2) + eps)``, so the depthwise
    convolution runs on the (tokens, dim) value and (tokens, branches) scalars, and the key/query
    norms reduce to per-branch scalars of one fused dot product: no 4-branch FP32 intermediates.
    Computed in FP32 without the reference's intermediate BF16 roundings, in the Triton kernels of
    ``ohara.kernels.ngram`` (CUDA, BF16 residual); ``rearranged`` is the same math in torch.
    """

    def forward(self, residual, embeddings, context=None, positions=None):
        """``positions`` (B, T): each token's position in its packed document (document masking)."""
        if positions is not None and context is not None and context.size > 1:
            raise NotImplementedError("document masking is not wired for context parallelism")
        # The reference elsewhere (CPU, FP32, context parallelism's halo exchange): its sqrt(|score|)
        # gate amplifies rounding differences, so CP and single-process runs must share the math.
        if context is not None or not ngram_kernels.supported(residual):
            if positions is not None:
                return self.reference(residual, embeddings, positions)
            return super().forward(residual, embeddings, context)
        conv = self.conv
        eps = (self.key_norm.eps, self.query_norm.eps, self.conv_norm.eps)
        return ngram_kernels.ngram_mix(residual, self.key(embeddings), self.value(embeddings),
                                       self.key_norm.weight, self.query_norm.weight, self.conv_norm.weight,
                                       conv.weight, eps, conv.dilation[0], positions)

    def reference(self, residual, embeddings, positions):
        """``NGram.forward`` (no context) with the convolution kept inside each document."""
        cfg = self.cfg
        key = self.key_norm(self.key(embeddings).unflatten(-1, (cfg.branches, cfg.hidden_size)))
        query = self.query_norm(residual)
        score = (key.float() * query.float()).sum(-1, keepdim=True) / math.sqrt(cfg.hidden_size)
        score = score.sign() * score.abs().clamp_min(1e-6).sqrt()
        value = self.value(embeddings).unsqueeze(-2) * score.sigmoid().to(residual.dtype)
        conv_input = self.conv_norm(value).flatten(-2)
        local = F.silu(document_depthwise(self.conv, conv_input, positions)).reshape_as(value)
        return (residual.float() + value + local).to(residual.dtype)

    def rearranged(self, residual, embeddings, positions=None):
        """The kernels' math in torch (FP32): the oracle for ``ohara.kernels.ngram``."""
        cfg, conv = self.cfg, self.conv
        branches, dim = cfg.branches, cfg.hidden_size
        key = self.key(embeddings).unflatten(-1, (branches, dim)).float()
        r = residual.float()
        gain = (1 + self.key_norm.weight.float()) * (1 + self.query_norm.weight.float())
        raw = ((key * r * gain).sum(-1) * torch.rsqrt(key.square().mean(-1) + self.key_norm.eps)
               * torch.rsqrt(r.square().mean(-1) + self.query_norm.eps) / math.sqrt(dim))
        gate = (raw.sign() * raw.abs().clamp_min(1e-6).sqrt()).sigmoid()
        value = self.value(embeddings).float()
        scale = gate * torch.rsqrt(gate.square() * value.square().mean(-1, keepdim=True) + self.conv_norm.eps)
        weight = conv.weight[:, 0].float().unflatten(0, (branches, dim)) * (1 + self.conv_norm.weight.float())[..., None]
        dilation, size, length = conv.dilation[0], conv.kernel_size[0], value.size(1)
        width = dilation * (size - 1)
        value_pad, scale_pad = F.pad(value, (0, 0, width, 0)), F.pad(scale, (0, 0, width, 0))
        taps = [value_pad[:, k * dilation:k * dilation + length, None, :]
                * scale_pad[:, k * dilation:k * dilation + length, :, None] * weight[..., k] for k in range(size)]
        if positions is not None:
            taps = [torch.where((positions >= (size - 1 - k) * dilation)[..., None, None], tap, 0.)
                    for k, tap in enumerate(taps)]
        return (r + value.unsqueeze(-2) * gate.unsqueeze(-1) + F.silu(sum(taps))).to(residual.dtype)


class Pass:
    """Per-forward state shared across layers: RoPE table, reusable KV and selection, bridge sources.

    ``starts`` (B, T) int32 (``kernels.document_starts``) packs documents: positions restart at
    each document start (per-token RoPE tables of B * T rows) and attention stays inside them.
    """

    def __init__(self, length, device, window, rotary_dim=0, rope_theta=10_000.0, backend="auto", frequencies=None,
                 starts=None, long_frequencies=None):
        self.positions = torch.arange(length, device=device)
        self.window, self.rotary_dim, self.backend = window, rotary_dim, backend
        self.starts = starts
        self.ends = None if starts is None else kernels.document_ends(starts)
        self.document_positions = None if starts is None else self.positions - starts
        if rotary_dim:
            if frequencies is None:
                frequencies = rotary_frequencies(rotary_dim, rope_theta)
            table = self.positions if starts is None else self.document_positions.flatten()
            self.cos, self.sin = rope_table(table, frequencies)
            # F/G/P layers' table (ABF: HybridConfig.long_rope_theta); the same table when not set
            self.cos_long, self.sin_long = (self.cos, self.sin) if long_frequencies is None else \
                rope_table(table, long_frequencies)
        self.kv = None
        self.selection = None
        self.sources = []
        self.encoder_output = None

    def rope(self, x):
        """Partial RoPE on the first ``rotary_dim`` channels, as ``qwen38.ops.rope``."""
        return self._rotate(x, self.cos if self.rotary_dim else None, self.sin if self.rotary_dim else None)

    def rope_long(self, x):
        """``rope`` with the F/G/P layers' table (ABF base when ``long_rope_theta`` is set)."""
        return self._rotate(x, self.cos_long if self.rotary_dim else None, self.sin_long if self.rotary_dim else None)

    def _rotate(self, x, cos, sin):
        if not self.rotary_dim:
            return x
        if self.starts is None:
            return apply_rotary(x, cos, sin, self.rotary_dim)
        return apply_rotary(x.flatten(0, 1)[None], cos, sin, self.rotary_dim).view(x.shape)


def norm_rope(x, weight, state, dim, eps):
    """``norm_rotary`` with ``state``'s tables (per-token tables under document masking)."""
    if getattr(state, "starts", None) is None:
        return norm_rotary(x, weight, state.cos, state.sin, dim, eps)
    return norm_rotary(x.flatten(0, 1)[None], weight, state.cos, state.sin, dim, eps).view(x.shape)


class Attention(nn.Module):
    def __init__(self, cfg, kind, selects=False, source=None, exclusive=False):
        super().__init__()
        self.cfg, self.kind, self.selects, self.source = cfg, kind, selects, source
        self.exclusive = exclusive
        width = cfg.num_heads * cfg.head_dim
        if cfg.optimizer_layout == "qwen":
            self.q = nn.Linear(cfg.hidden_size, width, bias=False)
            self.gate = nn.Linear(cfg.hidden_size, width, bias=False)
        else:
            self.q_gate = nn.Linear(cfg.hidden_size, 2 * width, bias=False)
        self.q_norm = RMSNorm(cfg.head_dim, cfg.rms_eps)
        if kind != "P":
            kv_heads = cfg.swa_kv_heads if kind == "S" else cfg.global_kv_heads
            self.kv = nn.Linear(cfg.hidden_size, 2 * kv_heads * cfg.head_dim, bias=False)
            self.k_norm = RMSNorm(cfg.head_dim, cfg.rms_eps)
        self.local = kind in "GP" and cfg.decoder_local == "gated"
        if self.local:
            self.local_kv = nn.Linear(cfg.hidden_size, 2 * cfg.swa_kv_heads * cfg.head_dim, bias=False)
            self.local_k_norm = RMSNorm(cfg.head_dim, cfg.rms_eps)
            self.local_gate = nn.Linear(cfg.hidden_size, width, bias=False)
        self.output = nn.Linear(width, cfg.hidden_size, bias=False)

    def _kv(self, projection, norm, x, state=None):
        k, v = projection(x).chunk(2, -1)
        k, v = (a.unflatten(-1, (-1, self.cfg.head_dim)) for a in (k, v))
        if state is not None:
            return norm_rope(k, norm.weight, state, self.cfg.rotary_dim, norm.eps), v
        return norm(k), v

    def forward(self, x, state):
        cfg = self.cfg
        if cfg.optimizer_layout == "qwen":
            q, gate = (p(x).unflatten(-1, (cfg.num_heads, cfg.head_dim)) for p in (self.q, self.gate))
        else:
            q, gate = self.q_gate(x).unflatten(-1, (cfg.num_heads, 2 * cfg.head_dim)).chunk(2, -1)
        fuse_rope = cfg.fused_norm_rope and self.kind == "S" and cfg.rotary_dim > 0
        if fuse_rope:
            q = norm_rope(q, self.q_norm.weight, state, cfg.rotary_dim, self.q_norm.eps)
            rotate = lambda x: x
        else:
            q = self.q_norm(q)
            rotate = state.rope if self.kind == "S" else state.rope_long  # ABF on F/G/P only
        if self.kind == "S":
            k, v = self._kv(self.kv, self.k_norm, x, state if fuse_rope else None)
            y = window_attention(rotate(q), rotate(k), v, state, self.exclusive)
        elif self.kind == "P":
            k, v = state.kv  # Already rotated by the F/G layer when global_rope is set.
            y = selected_attention(rotate(q) if cfg.global_rope else q, k, v, state, self.exclusive)
        else:
            if self.kind == "F":
                state.sources.append(x)
                source = x
            elif cfg.bridge == "fa":
                source = state.sources[self.source]
            elif cfg.bridge == "last":
                source = state.encoder_output
            else:
                source = x
            k, v = self._kv(self.kv, self.k_norm, source)
            if cfg.global_rope:
                q, k = rotate(q), rotate(k)
            state.kv = (k, v)
            if self.selects:
                y, lse = causal_attention(q, k, v, state, self.exclusive, return_lse=True)
                state.selection = kernels.select_topk(q.detach(), k.detach(), cfg.window, cfg.topk, lse=lse,
                                                      starts=getattr(state, "starts", None))
            else:
                y = causal_attention(q, k, v, state, self.exclusive)
        y = y * gate.sigmoid()
        if self.local:
            k, v = self._kv(self.local_kv, self.local_k_norm, x)
            local_q = q if cfg.global_rope and self.kind == "G" else rotate(q)
            local = window_attention(local_q, rotate(k), v, state, self.exclusive)
            y = y + local * self.local_gate(x).unflatten(-1, (cfg.num_heads, cfg.head_dim)).sigmoid()
        return self.output(y.flatten(-2))


class GatedNorm(nn.Module):
    """Qwen3.8 GatedNorm: RMSNorm(u) * sigmoid(W2 SiLU(W1 RMSNorm(u))) through a d/8 bottleneck."""

    def __init__(self, cfg):
        super().__init__()
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_eps)
        self.down = nn.Linear(cfg.hidden_size, cfg.residual_rank, bias=False)
        self.up = nn.Linear(cfg.residual_rank, cfg.hidden_size, bias=False)

    def forward(self, x):
        y = self.norm(x)
        return y * self.up(F.silu(self.down(y))).sigmoid()


def block_norm(cfg):
    return GatedNorm(cfg) if cfg.gated_norm else RMSNorm(cfg.hidden_size, cfg.rms_eps)


class Mixer(nn.Module):
    """A residual read/write pair. ``write`` has no parameters, so a pending write of any mixer
    of the same kind can be applied by the next one: ``write_read`` does both."""

    def write_read(self, residual, output, mixing):
        """``read(write(residual, output, mixing))``, returning (residual, x, mixing)."""
        residual = self.write(residual, output, mixing)
        return residual, *self.read(residual)


class GatedMixer(Mixer):
    """Qwen3.8's gated multi-branch residual: a low-rank gated read, a per-branch write."""

    def __init__(self, cfg):
        super().__init__()
        self.residual = GatedResidual(cfg)

    def read(self, residual):
        return self.residual(residual)

    def write(self, residual, output, write):
        return (residual.float() + output.unsqueeze(-2) * write.unsqueeze(-1)).to(residual.dtype)


class HyperMixer(Mixer):
    """DeepSeek mHC: X' = comb^T X + post * F(norm(pre X)), comb doubly stochastic by Sinkhorn."""

    def __init__(self, cfg, identity=False):
        super().__init__()
        n = cfg.branches
        self.n, self.identity, self.iters, self.eps = n, identity, cfg.sinkhorn_iters, cfg.rms_eps
        mixes = 2 * n + (0 if identity else n * n)
        self.fn = nn.Parameter(torch.empty(mixes, n * cfg.hidden_size))
        self.base = nn.Parameter(torch.empty(mixes))
        self.scale = nn.Parameter(torch.empty(3))
        self.norm = block_norm(cfg)

    def reset_parameters(self):
        for parameter in (self.fn, self.base, self.scale):
            nn.init.trunc_normal_(parameter, std=0.02)

    def read(self, residual):
        n = self.n
        scale, base = self.scale.float(), self.base.float()
        if mhc.supported(residual):
            x, mixes = mhc.mhc_read(residual, self.fn, scale[0], base[:n], self.eps)
        else:
            flat = residual.flatten(-2)
            # Autocast runs this GEMM in BF16 whatever the residual dtype; the RMS stays FP32.
            rms = torch.rsqrt(flat.float().square().mean(-1, keepdim=True) + self.eps)
            mixes = F.linear(flat, self.fn) * rms
            pre = torch.sigmoid(mixes[..., :n] * scale[0] + base[:n]) + 1e-6
            x = (pre.unsqueeze(-1) * residual.float()).sum(-2).to(residual.dtype)
        return self._mixing(x, mixes)

    def write_read(self, residual, output, mixing):
        # Identity mixing: one kernel adds the update and reads the result. An instance-level
        # ``read`` (the monitor's eager probe) opts out of fusion.
        probed = not torch.compiler.is_compiling() and "read" in vars(self)
        if mixing[1] is not None or not mhc.supported(residual) or probed:
            return super().write_read(residual, output, mixing)
        n = self.n
        scale, base = self.scale.float(), self.base.float()
        residual, x, mixes = mhc.mhc_write_read(residual, output, mixing[0], self.fn, scale[0], base[:n], self.eps)
        return residual, *self._mixing(x, mixes)

    def _mixing(self, x, mixes):
        n, scale, base = self.n, self.scale.float(), self.base.float()
        post = 2 * torch.sigmoid(mixes[..., n:2 * n] * scale[1] + base[n:2 * n])
        comb = None
        if not self.identity:
            comb = (mixes[..., 2 * n:] * scale[2] + base[2 * n:]).unflatten(-1, (n, n)).softmax(-1)
            comb = comb / (comb.sum(-2, keepdim=True) + 1e-6)
            for _ in range(self.iters - 1):
                comb = comb / (comb.sum(-1, keepdim=True) + 1e-6)
                comb = comb / (comb.sum(-2, keepdim=True) + 1e-6)
        return self.norm(x), (post, comb)

    def write(self, residual, output, mixing):
        post, comb = mixing
        update = post.unsqueeze(-1).to(output.dtype) * output.unsqueeze(-2)
        if comb is not None:
            return (torch.einsum("btij,btid->btjd", comb, residual.float()) + update.float()).to(residual.dtype)
        return (residual.float() + update.float()).to(residual.dtype)


class PlainMixer(Mixer):
    def __init__(self, cfg):
        super().__init__()
        self.norm = block_norm(cfg)

    def read(self, residual):
        return self.norm(residual[..., 0, :]), None

    def write(self, residual, output, _):
        return (residual.float() + output.unsqueeze(-2).float()).to(residual.dtype)


def make_mixer(cfg):
    if cfg.residual == "gated":
        return GatedMixer(cfg)
    if cfg.residual == "plain":
        return PlainMixer(cfg)
    return HyperMixer(cfg, identity=cfg.residual == "mhc_identity")


class Readout(nn.Module):
    """Collapse the residual branches into one normalized hidden state."""

    def __init__(self, cfg):
        super().__init__()
        self.kind = cfg.residual
        if self.kind == "gated":
            self.residual = GatedResidual(cfg, write=False)
        else:
            self.norm = RMSNorm(cfg.hidden_size, cfg.rms_eps)
            if self.kind != "plain":
                self.fn = nn.Linear(cfg.branches * cfg.hidden_size, cfg.branches, bias=False)
                self.base = nn.Parameter(torch.zeros(cfg.branches))

    def forward(self, residual):
        if self.kind == "gated":
            return self.residual(residual)[0]
        if self.kind == "plain":
            return self.norm(residual[..., 0, :])
        flat = residual.flatten(-2)
        rms = torch.rsqrt(flat.float().square().mean(-1, keepdim=True) + 1e-6)
        pre = torch.sigmoid(self.fn(flat).float() * rms + self.base.float()) + 1e-6
        return self.norm((pre.unsqueeze(-1) * residual.float()).sum(-2).to(residual.dtype))


class Layer(nn.Module):
    def __init__(self, cfg, kind, selects=False, source=None, exclusive=False):
        super().__init__()
        self.kind = kind
        self.attention = Attention(cfg, kind, selects, source, exclusive)
        self.attention_mixer = make_mixer(cfg)
        self.experts = Experts(cfg)
        self.expert_mixer = make_mixer(cfg)

    def forward(self, residual, state, pending=None, defer=False):
        """``pending`` is the previous layer's (output, mixing) expert write, applied here fused
        with the first read; ``defer=True`` returns this layer's own as a third value instead."""
        if pending is None:
            x, mixing = self.attention_mixer.read(residual)
        else:
            residual, x, mixing = self.attention_mixer.write_read(residual, *pending)
        residual, x, mixing = self.expert_mixer.write_read(residual, self.attention(x, state), mixing)
        output, auxiliary = self.experts(x)
        if defer:
            return residual, auxiliary, (output, mixing)
        return self.expert_mixer.write(residual, output, mixing), auxiliary


class MultiTokenPrediction(nn.Module):
    """One SWA + MoE block predicting token t+2 from the backbone state and token t+1."""

    def __init__(self, cfg):
        super().__init__()
        self.hidden_norm = RMSNorm(cfg.hidden_size, cfg.rms_eps)
        self.embedding_norm = RMSNorm(cfg.hidden_size, cfg.rms_eps)
        self.project = nn.Linear(2 * cfg.hidden_size, cfg.hidden_size, bias=False)
        self.attention_norm = RMSNorm(cfg.hidden_size, cfg.rms_eps)
        self.attention = Attention(cfg, "S")
        self.expert_norm = RMSNorm(cfg.hidden_size, cfg.rms_eps)
        self.experts = Experts(cfg)
        self.output_norm = RMSNorm(cfg.hidden_size, cfg.rms_eps)

    def forward(self, hidden, next_embeddings, state):
        h = self.project(torch.cat((self.hidden_norm(hidden), self.embedding_norm(next_embeddings)), -1))
        h = h + self.attention(self.attention_norm(h), state)
        output, auxiliary = self.experts(self.expert_norm(h))
        return self.output_norm(h + output), auxiliary


@dataclass
class Output:
    logits: torch.Tensor | None
    loss: torch.Tensor | None
    auxiliary_loss: torch.Tensor


class HybridCED(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.config = cfg
        layout, encoder = cfg.layout, cfg.encoder_layers
        encoder_fa = layout[:encoder].count("F")
        decoder_g = layout.count("G")
        layers, g_seen = [], 0
        for i, kind in enumerate(layout):
            following = layout[i + 1:]
            stop = min((following.find(c) for c in "FG" if c in following), default=len(following))
            selects = kind in "FG" and "P" in following[:stop]
            source = None
            if kind == "G":
                # Spread G layers evenly over the encoder's F layers, in order.
                source = min(g_seen * max(encoder_fa, 1) // decoder_g, max(encoder_fa - 1, 0))
                g_seen += 1
            layers.append(Layer(cfg, kind, selects, source, cfg.exclusive(i)))
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.ngrams = nn.ModuleList(NGramBlock(dataclasses.replace(cfg, ngram_seed=cfg.ngram_seed + i))
                                    for i in range(len(cfg.ngram_layers)))
        self.layers = nn.ModuleList(layers)
        needs_encoder_output = cfg.bridge == "last" and "G" in layout
        self.encoder_readout = Readout(cfg) if needs_encoder_output else None
        self.readout = Readout(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.mtp = MultiTokenPrediction(cfg) if cfg.mtp_steps else None
        # Python floats: the compiled graph sees constants, not a float64 computation.
        with torch.device("cpu"):  # Also under a meta-device build.
            self._rope_frequencies = rotary_frequencies(cfg.rotary_dim, cfg.rope_theta).tolist()
            long_theta = getattr(cfg, "long_rope_theta", 0.0)
            self._rope_frequencies_long = (rotary_frequencies(cfg.rotary_dim, long_theta).tolist()
                                           if long_theta and long_theta != cfg.rope_theta else None)
        self.init_weights()

    @torch.no_grad()
    def init_weights(self):
        """Initialize every parameter and buffer from the current RNG state.

        Construction calls it. For a meta-device build, ``model.to_empty(device=...)`` then
        seed and call it again; the same seed gives the same weights on every rank.
        """
        std = self.config.init_std
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding, nn.Conv1d)):
                nn.init.normal_(module.weight, std=std)
                if getattr(module, "bias", None) is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, RMSNorm):
                nn.init.zeros_(module.weight)
            elif isinstance(module, HyperMixer):
                module.reset_parameters()
            elif isinstance(module, Readout) and module.kind not in ("gated", "plain"):
                nn.init.zeros_(module.base)
            elif isinstance(module, Experts):
                for weight in module.expert_parameters():
                    nn.init.normal_(weight, std=std)
                module.router_bias.zero_()
                module.expert_counts.zero_()
                module.reset_qb_stats()
            elif isinstance(module, NGram):
                cfg = module.cfg
                sizes = torch.tensor(prime_sizes(cfg.ngram_vocab, 2 * cfg.ngram_heads))
                module.sizes.copy_(sizes)
                module.offsets.copy_(sizes.cumsum(0) - sizes)
                module.multipliers.copy_(hash_multipliers(cfg.vocab_size, cfg.ngram_seed))

    def blocks(self):
        """Repeated blocks: the units to wrap (FSDP), checkpoint or compile one at a time."""
        return [*self.layers, *([self.mtp] if self.mtp is not None else [])]

    def optimizer_roles(self):
        experts = [m for m in self.modules() if isinstance(m, Experts)]
        linears = [m for m in self.modules() if isinstance(m, nn.Linear) and m is not self.lm_head]
        roles = {
            "embedding": [self.embedding.weight] + [ngram.embedding.weight for ngram in self.ngrams],
            "unembedding": [self.lm_head.weight],
            "matrix": [m.weight for m in linears],
            "stacked_matrix": [w for m in experts for w in m.expert_parameters()],
            # w13 holds gate and up interleaved: Muon orthogonalizes the two halves separately.
            "interleave": [(m.w13, 2) for m in experts if m.expert_layout == "w13"],
            "hidden_size": self.config.hidden_size,
        }
        if self.config.optimizer_layout == "qwen":
            # Qwen3.8 §3.1: AdamW for routers, gates and low-rank projections (Muon
            # destabilizes the router); Muon orthogonalizes q/k/v one head at a time.
            attention = [m for m in self.modules() if isinstance(m, Attention)]
            adam = [m.router for m in experts] + [m.shared_output_gate for m in experts]
            adam += [m.gate for m in attention] + [m.local_gate for m in attention if m.local]
            adam += [m.fn for m in self.modules() if isinstance(m, Readout) and m.kind not in ("gated", "plain")]
            adam += [p for m in self.modules() if isinstance(m, GatedNorm) for p in (m.down, m.up)]
            heads = [m.q for m in attention] + [m.kv for m in attention if m.kind != "P"]
            heads += [m.local_kv for m in attention if m.local]
            special = {id(m) for m in adam + heads}
            roles["matrix"] = [m.weight for m in linears if id(m) not in special]
            roles["adam_matrix"] = [m.weight for m in adam]
            roles["adam_matrix"] += [m.fn for m in self.modules() if isinstance(m, HyperMixer)]
            roles["head_matrix"] = [m.weight for m in heads]
            roles["head_rows"] = self.config.head_dim
        return roles

    @staticmethod
    def _matmul_parameters(modules, active):
        total = 0
        for module in modules:
            for child in module.modules():
                if isinstance(child, nn.Linear):
                    total += child.weight.numel()
                elif isinstance(child, HyperMixer):
                    total += child.fn.numel()
                elif isinstance(child, Experts):
                    routed = sum(w.numel() for w in child.expert_parameters())
                    total += routed * child.num_experts_per_tok // child.num_experts if active else routed
        return total

    def _backbone(self):
        return [m for m in (self.ngrams, self.layers, self.encoder_readout, self.readout) if m is not None]

    def num_scaling_params(self):
        """Same convention as Qwen38: lookup tables and MTP excluded from N."""
        lm_head = self.lm_head.weight.numel()
        matrices = self._matmul_parameters(self._backbone(), active=False)
        active = self._matmul_parameters(self._backbone(), active=True)
        return {
            "token_embeddings": self.embedding.weight.numel(),
            "ngram_tables": sum(ngram.embedding.weight.numel() for ngram in self.ngrams),
            "lm_head": lm_head,
            "transformer_matrices": matrices,
            "active_transformer_matrices": active,
            "mtp": sum(p.numel() for p in self.mtp.parameters()) if self.mtp else 0,
            "total": sum(p.numel() for p in self.parameters()),
            "effective": matrices + lm_head,
            "active_effective": active + lm_head,
        }

    def estimate_flops(self, sequence_length):
        """Forward+backward FLOPs per token, counting the sparse attention work, MTP included."""
        cfg, length = self.config, sequence_length
        matmul = self._matmul_parameters(self._backbone(), active=True) + self.lm_head.weight.numel()
        kinds = list(cfg.layout)
        if self.mtp is not None:
            matmul += cfg.mtp_steps * (self._matmul_parameters([self.mtp], active=True) + self.lm_head.weight.numel())
            kinds += ["S"] * cfg.mtp_steps
        window = min(cfg.window, length)
        keys = {"S": window, "F": length, "G": length, "P": min(cfg.topk + cfg.window, length)}
        per_key = 12 * cfg.num_heads * cfg.head_dim
        mixing = sum(per_key * keys[kind] for kind in kinds)
        if cfg.decoder_local == "gated":
            mixing += per_key * window * sum(kind in "GP" for kind in cfg.layout)
        # Oracle selection rescores every causal key once, forward only.
        mixing += sum(2 * cfg.num_heads * cfg.head_dim * length for layer in self.layers if layer.attention.selects)
        return float(6 * matmul + mixing)

    def forward(self, tokens, targets=None, *, loss_chunk_size=128, ignore_index=-1):
        cfg = self.config
        if tokens.ndim != 2 or tokens.size(1) < 1:
            raise ValueError("tokens must have shape (batch, nonempty sequence)")
        embeddings = self.embedding(tokens)
        if torch.is_autocast_enabled(tokens.device.type) and not cfg.fp32_residual:
            embeddings = embeddings.to(torch.get_autocast_dtype(tokens.device.type))
        residual = embeddings.unsqueeze(-2).expand(-1, -1, cfg.branches, -1)
        lookups = [ngram.lookup(tokens) for ngram in self.ngrams]
        starts = kernels.document_starts(tokens, cfg.eos_token_id) if cfg.document_mask else None
        state = self._pass(tokens.size(1), tokens.device, starts)
        within = {} if starts is None else dict(positions=state.document_positions)
        router_losses, pending = [], None
        for i, layer in enumerate(self.layers):
            readout = i == cfg.encoder_layers and self.encoder_readout is not None
            if pending is not None and (readout or i + 1 in cfg.ngram_layers):
                residual, pending = layer.expert_mixer.write(residual, *pending), None
            if readout:
                state.encoder_output = self.encoder_readout(residual)
            for slot, at in enumerate(cfg.ngram_layers):
                if at == i + 1:
                    residual = self.ngrams[slot](residual, lookups[slot], **within)
            # Each layer's last write is fused with the next layer's first read.
            residual, router_loss, pending = layer(residual, state, pending, defer=True)
            router_losses.append(router_loss)
        hidden = self.readout(self.layers[-1].expert_mixer.write(residual, *pending))
        auxiliary = cfg.router_aux_coef * torch.stack(router_losses).mean()
        if targets is None:
            return Output(self.lm_head(hidden), None, auxiliary)
        loss = self._loss(hidden, targets, loss_chunk_size, ignore_index)
        if self.mtp is not None and self.training and tokens.size(1) > 1:
            mtp_targets = targets[:, 1:]
            if starts is not None:
                # Position t reads hidden t and token t + 1: ignore it where they straddle documents.
                mtp_targets = mtp_targets.masked_fill(tokens[:, :-1] == cfg.eos_token_id, ignore_index)
            state = self._pass(tokens.size(1) - 1, tokens.device, None if starts is None else starts[:, :-1])
            draft, router_loss = self.mtp(hidden[:, :-1], self.embedding(tokens[:, 1:]), state)
            mtp_loss = self._loss(draft, mtp_targets, loss_chunk_size, ignore_index)
            auxiliary = auxiliary + cfg.mtp_loss_coef * (mtp_loss + cfg.router_aux_coef * router_loss)
        return Output(None, loss + auxiliary, auxiliary)

    def _pass(self, length, device, starts=None):
        cfg = self.config
        backend = "torch" if cfg.backend == "torch" or device.type != "cuda" else cfg.attention_backend
        if starts is not None:
            starts = starts.contiguous()
        return Pass(length, device, cfg.window, cfg.rotary_dim, cfg.rope_theta, backend, self._rope_frequencies,
                    starts=starts, long_frequencies=self._rope_frequencies_long)

    def _loss(self, hidden, targets, loss_chunk_size, ignore_index):
        """Mean cross-entropy; ``loss_chunk_size`` is the smallest row chunk of the fused loss."""
        return linear_cross_entropy(hidden.flatten(0, 1), self.lm_head.weight, targets.flatten(),
                                    ignore_index, loss_chunk_size,
                                    precision=getattr(self.lm_head, "ce_precision", "bf16"),
                                    z_loss=self.config.z_loss if self.training else 0.0)
