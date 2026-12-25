"""Partial RoPE with optional YaRN scaling; a drop-in for ``ohara.models.qwen38.ops.rope``.

The first ``dim`` channels rotate as two halves (the qwen38 / HF rotate-half layout); the
rest pass through. YaRN (Peng et al. 2023, arXiv:2309.00071) changes the frequency of each
rotary pair and sharpens attention:

- ``ramp="index"`` (default) is the reference implementation shared by HF transformers,
  vLLM and DeepSeek-V3: a linear ramp over pair indices between floor/ceil of the
  "correction dims" where a pair makes ``beta`` and ``alpha`` turns over the original length.
- ``ramp="ratio"`` is the paper's equation: the ramp is linear in r = L / wavelength.

Both keep pairs with r > beta unchanged and divide pairs with r < alpha by ``factor``.
The temperature sqrt(1/t) = 0.1 ln(factor) + 1 multiplies whole attention logits by
``logit_scale`` = (0.1 ln(factor) + 1)^2. HF folds it into cos/sin, which with partial RoPE
would scale only the rotary channels, so we scale the query instead (as DeepSeek-V3 scales
its softmax). Angles are computed in float64: at 256k positions an FP32 angle is off by
up to ~0.02 rad on the fastest pair.
"""

import math
from dataclasses import dataclass

import torch

from ohara.kernels._specialization import no_specialize, runtime_scalars


@dataclass(frozen=True)
class YaRN:
    factor: float = 64.0
    original_length: int = 4096
    alpha: float = 1.0  # beta_slow: pairs with fewer turns than this are fully interpolated.
    beta: float = 32.0  # beta_fast: pairs with more turns than this are left alone.
    ramp: str = "index"

    def __post_init__(self):
        if self.factor < 1 or self.alpha >= self.beta or self.ramp not in {"index", "ratio"}:
            raise ValueError("YaRN needs factor >= 1, alpha < beta and ramp in {index, ratio}")

    @property
    def attention_factor(self):
        """sqrt(1/t) from the paper: 1 at factor 1, 1.416 at factor 64."""
        return 0.1 * math.log(self.factor) + 1 if self.factor > 1 else 1.0

    @property
    def logit_scale(self):
        return self.attention_factor ** 2

    def scale_query(self, q):
        """Apply the temperature to whole queries (all head dims), after RoPE."""
        return q * self.logit_scale

    @classmethod
    def from_dict(cls, values):
        """From a config dict (our field names or HF ``rope_parameters``); None stays None."""
        if not values:
            return None
        names = {"original_max_position_embeddings": "original_length", "beta_slow": "alpha",
                 "beta_fast": "beta"}
        values = {names.get(k, k): v for k, v in values.items()}
        return cls(**{k: values[k] for k in ("factor", "original_length", "alpha", "beta", "ramp")
                      if k in values})

    def to_hf(self, theta, rotary_dim, head_dim):
        """HF ``rope_parameters`` with the same frequencies. HF applies ``attention_factor`` to
        cos/sin, i.e. to the rotary channels only, so it is set to 1 here: an export must scale
        whole queries by ``logit_scale`` in its own attention."""
        if self.ramp != "index":
            raise ValueError("HF implements only the index ramp")
        return {"rope_type": "yarn", "rope_theta": theta, "partial_rotary_factor": rotary_dim / head_dim,
                "factor": self.factor, "original_max_position_embeddings": self.original_length,
                "beta_fast": self.beta, "beta_slow": self.alpha, "attention_factor": 1.0}

    def correction_range(self, dim, theta):
        """Pair indices bounding the ramp (HF ``find_correction_range`` with truncation)."""
        def pair(turns):
            return dim * math.log(self.original_length / (turns * 2 * math.pi)) / (2 * math.log(theta))
        return max(math.floor(pair(self.beta)), 0), min(math.ceil(pair(self.alpha)), dim - 1)

    def extrapolation(self, dim, theta):
        """Weight of the original frequency per pair: 1 keeps it, 0 divides it by ``factor``."""
        pairs = torch.arange(dim // 2, dtype=torch.float64)
        if self.ramp == "index":
            low, high = self.correction_range(dim, theta)
            ramp = ((pairs - low) / (high - low if high > low else 1e-3)).clamp(0, 1)
            return 1 - ramp
        turns = self.original_length / (2 * math.pi * theta ** (2 * pairs / dim))
        return ((turns - self.alpha) / (self.beta - self.alpha)).clamp(0, 1)


def frequencies(dim, theta, scaling=None):
    """Angular frequency of each of the ``dim // 2`` rotary pairs, float64."""
    base = theta ** (-torch.arange(0, dim, 2, dtype=torch.float64) / dim)
    if scaling is None or scaling.factor == 1:
        return base
    keep = scaling.extrapolation(dim, theta)
    return base / scaling.factor * (1 - keep) + base * keep


def rotary_table(positions, dim, theta, scaling=None):
    """(cos, sin) of shape (T, dim // 2) in FP32; cache this per forward pass."""
    angles = positions.to(torch.float64)[:, None] * frequencies(dim, theta, scaling).to(positions.device)
    angles = torch.remainder(angles, 2 * math.pi)
    return angles.cos().float(), angles.sin().float()


def apply_rotary(x, cos, sin, dim):
    """Rotate the first ``dim`` channels of (B, T, H, D) ``x`` with a (T, dim // 2) table."""
    if dim == 0:
        return x
    cos, sin = cos[None, :, None], sin[None, :, None]
    left, right = x[..., :dim].float().chunk(2, dim=-1)
    rotated = torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)
    return torch.cat((rotated.to(x.dtype), x[..., dim:]), dim=-1)


def rope(x, positions, dim, theta, scaling=None):
    """Same signature as qwen38 ``rope`` plus ``scaling``; positions are global token indices."""
    if dim == 0:
        return x
    return apply_rotary(x, *rotary_table(positions, dim, theta, scaling), dim)


try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit(do_not_specialize=no_specialize('T', 'SB', 'ROWS'))
    @runtime_scalars('T', 'SB', 'ROWS')
    def _norm_rotary(X, W, COS, SIN, OUT, T: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                     SB: tl.constexpr, ST: tl.constexpr, SH: tl.constexpr, R: tl.constexpr,
                     EPS: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr, BM: tl.constexpr):
        row = tl.program_id(0) * BM + tl.arange(0, BM)
        col = tl.arange(0, BD)
        pos = row // H % T
        base = row // (H * T) * SB + pos * ST + row % H * SH
        mask = (row < ROWS)[:, None] & (col < D)[None, :]
        x = tl.load(X + base[:, None] + col[None, :], mask, 0).to(tl.float32)
        r = tl.rsqrt(tl.sum(x * x, 1) / D + EPS)
        w = tl.load(W + col, col < D, 0).to(tl.float32) + 1
        y = (x * r[:, None] * w[None, :]).to(OUT.dtype.element_ty).to(tl.float32)
        partner = tl.where(col < R // 2, col + R // 2, col - R // 2)
        yp = tl.gather(y, tl.broadcast_to(partner[None, :], (BM, BD)), axis=1)
        pair = col % (R // 2)
        cmask = (row < ROWS)[:, None] & (col < R)[None, :]
        c = tl.load(COS + pos[:, None] * (R // 2) + pair[None, :], cmask, 0)
        s = tl.load(SIN + pos[:, None] * (R // 2) + pair[None, :], cmask, 0)
        rotated = y * c + tl.where(col < R // 2, -yp, yp) * s
        tl.store(OUT + row[:, None] * D + col[None, :], tl.where(col[None, :] < R, rotated, y), mask)

    @triton.jit(do_not_specialize=no_specialize('T', 'SB', 'ROWS'))
    @runtime_scalars('T', 'SB', 'ROWS')
    def _norm_rotary_backward(X, W, COS, SIN, DY, DX, DW, T: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                              SB: tl.constexpr, ST: tl.constexpr, SH: tl.constexpr, R: tl.constexpr,
                              EPS: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr, BM: tl.constexpr):
        row = tl.program_id(0) * BM + tl.arange(0, BM)
        col = tl.arange(0, BD)
        pos = row // H % T
        base = row // (H * T) * SB + pos * ST + row % H * SH
        mask = (row < ROWS)[:, None] & (col < D)[None, :]
        x = tl.load(X + base[:, None] + col[None, :], mask, 0).to(tl.float32)
        dy = tl.load(DY + row[:, None] * D + col[None, :], mask, 0).to(tl.float32)
        partner = tl.where(col < R // 2, col + R // 2, col - R // 2)
        pair = col % (R // 2)
        cmask = (row < ROWS)[:, None] & (col < R)[None, :]
        other = tl.gather(dy, tl.broadcast_to(partner[None, :], (BM, BD)), axis=1)
        c = tl.load(COS + pos[:, None] * (R // 2) + pair[None, :], cmask, 0)
        s = tl.load(SIN + pos[:, None] * (R // 2) + pair[None, :], cmask, 0)
        dz = tl.where(col[None, :] < R, dy * c + tl.where(col < R // 2, other, -other) * s, dy)
        dz = dz.to(DY.dtype.element_ty).to(tl.float32)
        r = tl.rsqrt(tl.sum(x * x, 1) / D + EPS)
        normalized = x * r[:, None]
        w = tl.load(W + col, col < D, 0).to(tl.float32) + 1
        dn = dz * w[None, :]
        dx = (dn - normalized * (tl.sum(dn * normalized, 1) / D)[:, None]) * r[:, None]
        tl.store(DX + row[:, None] * D + col[None, :], dx, mask)
        partial = tl.sum(tl.where(mask, dz * normalized, 0.), 0)
        tl.store(DW + tl.program_id(0) * D + col, partial, col < D)


class _NormRotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, cos, sin, dim, eps):
        b, t, h, d = x.shape
        out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        _norm_rotary[(triton.cdiv(b * t * h, 8),)](
            x, weight, cos, sin, out, t, h, d, *x.stride()[:3], dim, eps,
            b * t * h, triton.next_power_of_2(d), 8, num_warps=4, enable_fp_fusion=False)
        ctx.save_for_backward(x, weight, cos, sin)
        ctx.dim, ctx.eps = dim, eps
        return out

    @staticmethod
    def backward(ctx, grad):
        x, weight, cos, sin = ctx.saved_tensors
        b, t, h, d = x.shape
        rows = b * t * h
        dx = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        partial = torch.empty(triton.cdiv(rows, 32), d, device=x.device, dtype=torch.float32)
        _norm_rotary_backward[(triton.cdiv(rows, 32),)](
            x, weight, cos, sin, grad.contiguous(), dx, partial, t, h, d, *x.stride()[:3], ctx.dim, ctx.eps,
            rows, triton.next_power_of_2(d), 32, num_warps=4, enable_fp_fusion=False)
        return dx, partial.sum(0).to(weight.dtype), None, None, None, None


def norm_rotary(x, weight, cos, sin, dim, eps=1e-6):
    """Zero-centered RMSNorm followed by partial RoPE, with a single forward read.

    Norm output is rounded before rotation, matching RMSNorm + apply_rotary. Tables
    remain caller-owned, including YaRN frequencies and any query temperature scaling.
    """
    if (triton is not None and x.is_cuda and x.ndim == 4 and x.stride(-1) == 1
            and x.dtype == torch.bfloat16 and dim > 0):
        return _NormRotary.apply(x, weight, cos, sin, dim, eps)
    normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
    normalized = (normalized * (1 + weight.float())).to(x.dtype)
    return apply_rotary(normalized, cos, sin, dim)
