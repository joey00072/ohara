"""FP8 training GEMMs: tensorwise, rowwise and MXFP8 (1x32 E8M0 blocks).

Every GEMM of a linear layer (forward, input grad, weight grad) quantizes both operands along
its contraction dim with the current amax (no delayed scaling, no state) and runs
``torch._scaled_mm`` with BF16 output. Off CUDA the same quantization is emulated (dequantize,
FP32 matmul), so CPU tests see the real rounding. Under ``torch.compile`` the amax/cast passes
fuse into one kernel per operand.

Routed experts use torchao's MXFP8 grouped GEMM (SM100 only): it needs K and every group's row
count to be multiples of 128, and ``wgrad_with_hp`` (BF16 weight gradients) because it returns
garbage weight gradients for empty groups otherwise.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

E4M3, E5M2 = torch.float8_e4m3fn, torch.float8_e5m2
SCALINGS = ("tensorwise", "rowwise", "mxfp8")
MX_BLOCK = 32


def _blocked(scales: torch.Tensor) -> torch.Tensor:
    """(rows, cols) scale bytes -> cuBLAS's 128x4-tiled layout (rows padded to 128, cols to 4)."""
    rows, cols = scales.shape
    pad_rows, pad_cols = -rows % 128, -cols % 4
    if pad_rows or pad_cols:
        scales = F.pad(scales, (0, pad_cols, 0, pad_rows))
    r, c = (rows + pad_rows) // 128, (cols + pad_cols) // 4
    blocks = scales.view(r, 128, c, 4).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).flatten()


def quantize(x: torch.Tensor, scaling: str, dtype=E4M3):
    """Quantize ``x`` (rows, K) along K; returns (data, scale) with x ~ data * scale.

    tensorwise: one FP32 scale. rowwise: one power-of-two FP32 scale per row, shape (rows, 1).
    mxfp8: one power-of-two scale per 32 elements, shape (rows, K / 32), FP32.
    """
    fmax = torch.finfo(dtype).max
    x = x.float()
    if scaling == "tensorwise":
        scale = x.abs().amax().clamp_min(1e-12) / fmax
    else:
        blocks = x.view(x.shape[0], -1, MX_BLOCK) if scaling == "mxfp8" else x.unsqueeze(1)
        amax = blocks.abs().amax(-1, keepdim=True)
        # Power of two rounded up (torchao's RCEIL), so amax never saturates; E8M0 range.
        scale = torch.exp2(torch.ceil(torch.log2(amax.clamp_min(2.0**-126) / fmax)).clamp(-127, 127))
        data = (blocks / scale).clamp(-fmax, fmax).to(dtype).view_as(x)
        return data, scale.squeeze(-1)
    return (x / scale).clamp(-fmax, fmax).to(dtype), scale


def _dequantize(data, scale, scaling):
    if scaling == "mxfp8":
        return (data.float().view(data.shape[0], -1, MX_BLOCK) * scale.unsqueeze(-1)).view(data.shape)
    return data.float() * scale


def scaled_mm(a: torch.Tensor, b: torch.Tensor, scaling: str, a_dtype=E4M3, b_dtype=E4M3) -> torch.Tensor:
    """``a @ b.T`` for a (M, K), b (N, K), both quantized along K; BF16 result."""
    qa, sa = quantize(a, scaling, a_dtype)
    qb, sb = quantize(b, scaling, b_dtype)
    if not a.is_cuda:
        return (_dequantize(qa, sa, scaling) @ _dequantize(qb, sb, scaling).T).to(torch.bfloat16)
    if scaling == "mxfp8":
        exponent = lambda s: (torch.log2(s).round() + 127).to(torch.uint8)  # noqa: E731 (E8M0 bytes)
        sa = _blocked(exponent(sa)).view(torch.float8_e8m0fnu)
        sb = _blocked(exponent(sb)).view(torch.float8_e8m0fnu)
    elif scaling == "rowwise":
        sb = sb.T
    return torch._scaled_mm(qa, qb.T, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)


class _FP8Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, scaling, wgrad_hp):
        ctx.save_for_backward(x, weight)
        ctx.scaling, ctx.wgrad_hp = scaling, wgrad_hp
        return scaled_mm(x, weight, scaling)

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        scaling = ctx.scaling
        # Tensorwise follows torchao: E5M2 gradients (range); the block formats keep E4M3.
        grad_dtype = E5M2 if scaling == "tensorwise" else E4M3
        grad = grad.to(torch.bfloat16)
        dx = scaled_mm(grad, weight.T.contiguous(), scaling, grad_dtype)
        if ctx.wgrad_hp:
            dw = grad.T @ x
        else:
            dw = scaled_mm(grad.T.contiguous(), x.T.contiguous(), scaling, grad_dtype)
        return dx, dw, None, None


class _MXFP8Linear(torch.autograd.Function):
    """torchtitan's MXFP8 linear (SM100): 1x32 activation/gradient scales from torchao's fused
    CUDA quantizer, the weight cast once per forward with square 32x32 tiles (transpose
    invariant, so forward and dgrad share one E4M3 copy), cuBLAS block-scaled GEMMs."""

    @staticmethod
    def forward(ctx, x, weight, wgrad_hp):
        from torchao.prototype.mx_formats.kernels import (
            mxfp8_quantize_cuda,
            triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale,
        )

        with torch.no_grad():
            w_nk, w_scale_fprop, w_scale_dgrad = triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale(weight)
        x_row, _, x_scale, _ = mxfp8_quantize_cuda(x, rowwise=True, colwise=False, scaling_mode="rceil")
        ctx.save_for_backward(x, w_nk, w_scale_dgrad)
        ctx.wgrad_hp, ctx.weight_dtype = wgrad_hp, weight.dtype
        return _mx_mm(x_row, _rearrange(x_scale), w_nk.t(), w_scale_fprop)

    @staticmethod
    def backward(ctx, grad):
        from torchao.prototype.mx_formats.kernels import mxfp8_quantize_cuda

        x, w_nk, w_scale_dgrad = ctx.saved_tensors
        grad = grad.to(torch.bfloat16).contiguous()
        g_row, g_col, g_row_scale, g_col_scale = mxfp8_quantize_cuda(
            grad, rowwise=True, colwise=not ctx.wgrad_hp, scaling_mode="rceil")
        dx = _mx_mm(g_row, _rearrange(g_row_scale), w_nk, w_scale_dgrad)
        if ctx.wgrad_hp:
            dw = grad.t() @ x
        else:
            _, x_col, _, x_col_scale = mxfp8_quantize_cuda(x, rowwise=False, colwise=True, scaling_mode="rceil")
            dw = _mx_mm(g_col.t(), _rearrange(g_col_scale), x_col, _rearrange(x_col_scale))
        return dx, dw.to(ctx.weight_dtype), None


def _rearrange(scale):
    from torchao.prototype.mx_formats.kernels import triton_mx_block_rearrange

    return triton_mx_block_rearrange(scale)


def _mx_mm(a, scale_a, b, scale_b):
    return F.scaled_mm(a, b, scale_a=scale_a, scale_recipe_a=F.ScalingType.BlockWise1x32, scale_b=scale_b,
                       scale_recipe_b=F.ScalingType.BlockWise1x32, swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
                       swizzle_b=F.SwizzleType.SWIZZLE_32_4_4, output_dtype=torch.bfloat16)


if hasattr(torch, "_dynamo"):
    _MXFP8Linear = torch._dynamo.allow_in_graph(_MXFP8Linear)  # opaque to compile: custom kernels


def linear(x: torch.Tensor, weight: torch.Tensor, scaling: str, wgrad_hp: bool = False) -> torch.Tensor:
    """``x @ weight.T`` (weight (out, in)) with every GEMM in FP8 ``scaling``; BF16 output.

    MXFP8 on CUDA uses the torchao kernels (``_MXFP8Linear``); tensorwise and rowwise are plain
    torch ops that ``torch.compile`` fuses, as in torchao's Float8Linear; off CUDA every scaling is
    emulated.
    """
    with torch.autocast(x.device.type, enabled=False):
        flat = x.reshape(-1, x.shape[-1]).to(torch.bfloat16)
        rows = flat.shape[0]
        # The weight-grad GEMM contracts over rows: pad them to the block size with zeros.
        flat = F.pad(flat, (0, 0, 0, -rows % MX_BLOCK))
        weight = weight.to(torch.bfloat16)
        if scaling == "mxfp8" and x.is_cuda:
            y = _MXFP8Linear.apply(flat, weight, wgrad_hp)
        else:
            y = _FP8Linear.apply(flat, weight, scaling, wgrad_hp)
    return y[:rows].view(*x.shape[:-1], -1)


def grouped_mm(x: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor, wgrad_hp: bool = False) -> torch.Tensor:
    """MXFP8 ``x[g] @ weight[e]`` for weight (E, K, N); rows of expert e end at offsets[e].

    torchtitan's MoE path: torchao's ``_quantize_then_scaled_grouped_mm`` with the MXFP8 RCEIL
    recipe. Groups must be padded to 128 rows (SM100 CuTe quantizer); the padded dispatch in
    ``recipes`` gives every expert at least one block, which avoids torchao's garbage weight
    gradient for empty groups.
    """
    from torchao.prototype.moe_training.config import MXFP8TrainingOpConfig, MXFP8TrainingRecipe
    from torchao.prototype.moe_training.utils import _quantize_then_scaled_grouped_mm

    recipe = MXFP8TrainingRecipe.MXFP8_RCEIL_WGRAD_WITH_HP if wgrad_hp else MXFP8TrainingRecipe.MXFP8_RCEIL
    # Each expert's (K, N) block column-major: (E, N, K) contiguous, transposed.
    weight = weight.mT.to(torch.bfloat16).contiguous().mT
    return _quantize_then_scaled_grouped_mm(x.to(torch.bfloat16), weight,
                                            config=MXFP8TrainingOpConfig.from_recipe(recipe), offs=offsets)


try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs.
    triton = None

if triton is not None:
    @triton.jit
    def _scale_cast(X, OUT, AMAX, N, fmax, BLOCK: tl.constexpr):
        offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        scale = fmax / tl.maximum(tl.load(AMAX).to(tl.float32), 1e-12)
        x = tl.load(X + offsets, offsets < N).to(tl.float32) * scale
        x = tl.minimum(tl.maximum(x, -fmax), fmax)
        tl.store(OUT + offsets, x.to(OUT.dtype.element_ty, fp_downcast_rounding="rtne"), offsets < N)


def quantize_tensorwise(x: torch.Tensor, dtype=E4M3) -> tuple[torch.Tensor, torch.Tensor]:
    """``(data, scale)`` with x ~ data * scale and one FP32 decode scale (0-d).

    Two passes over ``x`` on CUDA (an inf-norm reduction, then one fused scale-and-cast kernel)
    and no FP32 temporaries, so a 151936 x 1792 FP32 head weight costs ~2 reads of it.
    """
    fmax = torch.finfo(dtype).max
    amax = torch.linalg.vector_norm(x, float("inf"), dtype=torch.float32)
    if triton is None or not x.is_cuda:
        scale = amax.clamp_min(1e-12) / fmax
        return (x.float() / scale).clamp(-fmax, fmax).to(dtype), scale
    x = x.contiguous()
    data = torch.empty(x.shape, dtype=dtype, device=x.device)
    block = 4096
    _scale_cast[(triton.cdiv(x.numel(), block),)](x, data, amax, x.numel(), fmax, BLOCK=block, num_warps=8)
    return data, amax.clamp_min(1e-12) / fmax


# -- cached-weight FP8 linear (weights quantized once per optimizer step, see ``cache``) ----------

CACHED = ("fp8", "mxfp8")  # tensorwise (E4M3 forward, E5M2 gradients) or 1x32 MXFP8


@torch.no_grad()
def quantize_weight(weight: torch.Tensor, scaling: str) -> tuple:
    """(w_q, w_s, wt_q, wt_s): weight (N, K) quantized along K for the forward and along N for the
    input gradient (wt_q is (K, N)). Tensorwise shares one scale and transposes the bytes."""
    from ohara.kernels.moe_fp8 import quantize_rows

    weight = weight.to(torch.bfloat16)
    if scaling == "mxfp8":
        return (*quantize_rows(weight), *quantize_rows(weight.t()))
    w_q, scale = quantize_tensorwise(weight)
    return w_q, scale.float(), w_q.t().contiguous(), scale.float().clone()  # distinct: autograd.Function inputs


def _quantize_act(x, scaling, dtype=E4M3):
    from ohara.kernels.moe_fp8 import E8M0, mx_quantize, swizzle

    if scaling == "mxfp8":
        q, e = mx_quantize(x)
        return q, swizzle(e).view(E8M0)
    fmax = torch.finfo(dtype).max
    scale = x.abs().amax().float().clamp_min(1e-12) / fmax
    return (x.float() / scale).clamp(-fmax, fmax).to(dtype), scale


def _cached_mm(a_q, a_s, b_q, b_s, scaling):
    """``a @ b_q.T`` for b_q (N, K) row-major (so ``b_q.t()`` is the column-major operand)."""
    if not a_q.is_cuda:
        if scaling == "mxfp8":
            raise NotImplementedError("cached MXFP8 needs CUDA")
        return (a_q.float() * a_s) @ (b_q.float() * b_s).t()
    if scaling == "mxfp8":
        return _mx_mm(a_q, a_s, b_q.t(), b_s)
    return torch._scaled_mm(a_q, b_q.t(), scale_a=a_s, scale_b=b_s, out_dtype=torch.bfloat16)


class _CachedLinear(torch.autograd.Function):
    """FP8 forward and input gradient from cached weights; BF16 weight gradient. Plain torch ops
    around ``_scaled_mm``, so ``torch.compile`` fuses the activation/gradient quantization into
    the kernels that produce them."""

    @staticmethod
    def forward(ctx, x, weight, w_q, w_s, wt_q, wt_s, scaling):
        ctx.save_for_backward(x, wt_q, wt_s)
        ctx.scaling = scaling
        a_q, a_s = _quantize_act(x, scaling)
        return _cached_mm(a_q, a_s, w_q, w_s, scaling).to(torch.bfloat16)

    @staticmethod
    def backward(ctx, grad):
        x, wt_q, wt_s = ctx.saved_tensors
        grad = grad.to(torch.bfloat16)
        g_q, g_s = _quantize_act(grad, ctx.scaling, E4M3 if ctx.scaling == "mxfp8" else E5M2)
        dx = _cached_mm(g_q, g_s, wt_q, wt_s, ctx.scaling).to(torch.bfloat16)
        return dx, grad.t() @ x, None, None, None, None, None


def cached_linear(x: torch.Tensor, weight: torch.Tensor, cached: tuple, scaling: str) -> torch.Tensor:
    """``x @ weight.T`` with ``cached = quantize_weight(weight, scaling)``; BF16 output."""
    with torch.autocast(x.device.type, enabled=False):
        flat = x.reshape(-1, x.shape[-1]).to(torch.bfloat16)
        y = _CachedLinear.apply(flat, weight, *cached, scaling)
    return y.view(*x.shape[:-1], -1)
