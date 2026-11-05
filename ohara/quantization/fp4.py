"""NVFP4 training GEMMs (E2M1 values, 1x16 E4M3 block scales, FP32 tensor scale).

On SM100 this is torchao's recipe after NVIDIA's NVFP4 pretraining paper: 16x16 2D weight
blocks, a random Hadamard transform on the weight-gradient GEMM and stochastic rounding of
gradients. Off CUDA the forward rounding is emulated (1x16 blocks, round to nearest, BF16
gradients), enough for CPU tests of the plumbing. Shapes need K and N divisible by 128.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

BLOCK = 16
E2M1_MAX, E4M3_MAX = 6.0, 448.0
# A fixed random +-1 vector for the 16-point Hadamard transform on weight gradients.
SIGN_VECTOR = (1, -1, 1, 1, -1, 1, -1, -1, 1, 1, -1, -1, -1, 1, 1, -1)
_E2M1_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _sr_seed(device):
    return torch.full((1,), 0x5EED, dtype=torch.int64, device=device)


def fake_quantize(x: torch.Tensor) -> torch.Tensor:
    """Round ``x`` (.., K) to NVFP4 along K and back to FP32 (round to nearest)."""
    x = x.float()
    blocks = x.reshape(*x.shape[:-1], -1, BLOCK)
    global_scale = (x.abs().amax() / (E2M1_MAX * E4M3_MAX)).clamp_min(1e-12)
    block_scale = (blocks.abs().amax(-1, keepdim=True) / E2M1_MAX / global_scale)
    scale = block_scale.clamp(max=E4M3_MAX).to(torch.float8_e4m3fn).float() * global_scale
    scaled = (blocks / scale.clamp_min(1e-30)).clamp(-E2M1_MAX, E2M1_MAX)
    grid = torch.tensor(_E2M1_GRID, device=x.device)
    index = (scaled.abs().unsqueeze(-1) - grid).abs().argmin(-1)
    return (grid[index] * scaled.sign() * scale).reshape(x.shape)


class _Emulated(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(x, weight)
        return (fake_quantize(x) @ fake_quantize(weight).T).to(torch.bfloat16)

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        grad = grad.to(torch.bfloat16)
        return grad @ weight, grad.T @ x


def linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x @ weight.T`` (weight (out, in)) in NVFP4; BF16 output."""
    with torch.autocast(x.device.type, enabled=False):
        flat = x.reshape(-1, x.shape[-1]).to(torch.bfloat16)
        rows = flat.shape[0]
        weight = weight.to(torch.bfloat16)
        if not x.is_cuda:
            return _Emulated.apply(flat, weight).view(*x.shape[:-1], -1)
        from torchao.prototype.moe_training.nvfp4_training.nvfp4_linear import nvfp4_linear

        flat = F.pad(flat, (0, 0, 0, -rows % 128))  # NVFP4 also blocks the token dim by 128
        y = nvfp4_linear(flat, weight, sign_vector=SIGN_VECTOR, sr_seed=_sr_seed(x.device))
        return y[:rows].view(*x.shape[:-1], -1)


def grouped_mm(x: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """NVFP4 ``x[g] @ weight[e]`` for weight (E, K, N); group sizes must be multiples of 128."""
    from torchao.prototype.moe_training.nvfp4_training.nvfp4_grouped_mm import (
        _to_nvfp4_rht_rs_then_scaled_grouped_mm,
    )

    return _to_nvfp4_rht_rs_then_scaled_grouped_mm(x.to(torch.bfloat16), weight.mT.to(torch.bfloat16).contiguous(),
                                                   SIGN_VECTOR, _sr_seed(x.device), offsets)
