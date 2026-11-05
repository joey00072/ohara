# Copyright (c) 2026, ohara contributors.
# SPDX-License-Identifier: Apache-2.0
"""MXFP8 gathered varlen GEMMs and fused MoE epilogues (quack 0.6.5)."""

import torch
from cutlass import BFloat16, Float32

from quack.activation import dswiglu, swiglu
from quack.epilogue.math import F2, pack, unpack
from quack.epilogue.ops import ColVecLoad, ColVecReduce, TileStore
from quack.epilogue.quantize_out import BlockScaleFactorStore

from .frontend import gemm_epilogue


def bf16(x):
    if isinstance(x, tuple):
        return F2(*(BFloat16(v).to(Float32) for v in x))
    return BFloat16(x).to(Float32)


@gemm_epilogue()
def plain(acc):
    return {"D": acc}


@gemm_epilogue(
    outputs=("act", TileStore("postact", gated=True,
                              quant=BlockScaleFactorStore("postact_sf", output="postact"))),
    mode="acc_pair",
)
def up(acc):
    gate, value = unpack(acc)
    act = bf16(swiglu(gate, value))
    return {"D": pack(gate, value), "act": act, "postact": act}


@gemm_epilogue(outputs=("postact",), ops={"score": ColVecLoad("score")},
               reduces={"dscore": ColVecReduce("dscore", scaled=True)}, mode="packed_cd_b16x2")
def down_backward(acc, c, score):
    gate, value = unpack(c)
    dg, du, act = dswiglu(gate, value, acc * score)
    act = bf16(act)
    return {"D": pack(dg, du), "postact": act * score, "dscore": (act, acc)}


def gemm(a, a_s, b, b_s, out, cu, src=None, *, epilogue=plain, epi_args=None, preact=None,
         tile_m=256, tile_n=256, cluster_m=2):
    """A and B are (rows,K), (E,N,K). SFA is token-indexed when src is set,
    otherwise expert-padded; SFB is per expert. Both scales use 128x4 atoms."""
    if a.dtype != torch.float8_e4m3fn or b.dtype != a.dtype or a.size(-1) % 32:
        raise ValueError("MXFP8 needs E4M3 operands and K divisible by 32")
    e, _, k = b.shape
    if cu.numel() != e + 1:
        raise ValueError("cu must have one prefix entry per expert plus the initial zero")
    kt = (k + 127) // 128
    sfa = a_s.view(torch.float8_e8m0fnu).view(1, -1, kt, 32, 4, 4)
    sfb = b_s.view(torch.float8_e8m0fnu).view(e, -1, kt, 32, 4, 4)
    epilogue.gemm(a, b, out, preact, epi_args=epi_args or {}, cu_seqlens_m=cu, A_idx=src,
                  tile_M=tile_m, tile_N=tile_n, cluster_M=cluster_m, cluster_N=1,
                  is_dynamic_persistent=True, use_tma_gather=src is not None, SFA=sfa, SFB=sfb,
                  bs_format_a="mxfp8_e4m3", bs_format_b="mxfp8_e4m3")


@gemm_epilogue(outputs=("gate", "up"), mode="acc_pair")
def split_grad(acc):
    gate, value = unpack(acc)
    return {"gate": gate, "up": value}


_split_plans = {}


def split_wgrad(x, grad, src, cu):
    """Varlen-K BF16 GEMM with two half-width output stores; no split copy."""
    from .host import build_gemm_epi_plan, run_gemm_epi_plan
    from quack.rounding import RoundingMode
    from quack.cute_dsl_utils import get_device_capacity

    experts, dim, hidden = cu.numel()-1, x.size(1), grad.size(1)//2
    if x.dtype != torch.bfloat16 or grad.dtype != x.dtype:
        raise ValueError("split_wgrad expects BF16 inputs")
    if not src.numel():
        return x.new_zeros(experts, dim, hidden), x.new_zeros(experts, dim, hidden)
    gate, up_ = (x.new_empty(experts, dim, hidden) for _ in range(2))
    a, b = x.t(), grad.t()
    key = (x.device, x.dtype, tuple(x.shape), x.stride(), grad.dtype, tuple(grad.shape), grad.stride(), experts)
    plan = _split_plans.get(key)
    args = {"gate": gate, "up": up_}
    if plan is None:
        mk = ((), 10, True, False, (), RoundingMode.RN, (), False)
        cls = split_grad._mint(*mk)
        plan = build_gemm_epi_plan(cls, get_device_capacity(x.device), a, b, None, None,
                                   epi_values=args, tile_M=256, tile_N=256, cluster_M=2, cluster_N=1,
                                   persistent=True, is_dynamic_persistent=True, varlen_k=True, gather_A=True,
                                   use_tma_gather=True, gemm_cls_ref=split_grad._class_ref(mk))
        _split_plans[key] = plan
    run_gemm_epi_plan(plan, a, b, None, None, args, cu_seqlens_k=cu, A_idx=src)
    return gate, up_
