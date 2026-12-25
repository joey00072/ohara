"""MXFP8 routed experts with gathered varlen GEMMs and fused SwiGLU epilogues.

On SM100/SM103, the quack backend quantizes each token once, gathers values and
E8M0 scales in the GEMM prologue, and emits the SwiGLU activation and its MXFP8
copy from the epilogue. The backward GEMM fuses dSwiGLU, router-score scaling and
reduction. Weight gradients stay BF16; gate/up gradients are written directly
into separate tensors by a varlen-K epilogue. Weights are quantized in both
orientations once per optimizer step, without a BF16 gate/up concatenation.

The installed quack and ``kernels.moe`` BF16 path are unchanged. ``quack_unfused``
retains W20's materialized gathers and activation passes; ``torch`` retains its
scaled-grouped-mm fallback. Build cached weights with the matching backend.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ohara.kernels import moe

from ohara.kernels._specialization import no_specialize, runtime_scalars

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs
    triton = None

E4M3, E8M0 = torch.float8_e4m3fn, torch.float8_e8m0fnu
BLOCK, FMAX = 32, 448.0


def mx_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """1x32 MXFP8 along the last dim (torchao's RCEIL): E4M3 data and uint8 E8M0 exponents (.., K/32).

    Plain torch ops: under ``torch.compile`` they fuse into the kernel that produces ``x``.
    """
    blocks = x.float().unflatten(-1, (-1, BLOCK))
    amax = blocks.abs().amax(-1, keepdim=True).clamp_min(2.0**-126)
    exponent = torch.ceil(torch.log2(amax / FMAX)).clamp(-127, 127)
    data = (blocks * torch.exp2(-exponent)).clamp(-FMAX, FMAX).to(E4M3).flatten(-2)
    return data, (exponent.squeeze(-1) + 127).to(torch.uint8)


def mx_dequantize(data: torch.Tensor, exponents: torch.Tensor) -> torch.Tensor:
    return (data.float().unflatten(-1, (-1, BLOCK)) * torch.exp2(exponents.float() - 127)[..., None]).flatten(-2)


def swizzle(scales: torch.Tensor) -> torch.Tensor:
    """(.., rows, cols) scale bytes -> cuBLAS's 128x4-tiled layout, flattened per leading index
    (rows padded to 128, cols to 4, with zeros)."""
    *lead, rows, cols = scales.shape
    pad_rows, pad_cols = -rows % 128, -cols % 4
    if pad_rows or pad_cols:
        scales = torch.nn.functional.pad(scales, (0, pad_cols, 0, pad_rows))
    r, c = (rows + pad_rows) // 128, (cols + pad_cols) // 4
    tiles = scales.reshape(*lead, r, 4, 32, c, 4).movedim(-2, -4)  # (.., r, c, 4, 32, 4)
    return tiles.transpose(-3, -2).reshape(*lead, r * c * 512)


def quantize_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(.., rows, K) -> contiguous E4M3 data and E8M0 scales in the blocked layout, one block per
    leading index (rows padded to 128). Any strides (a transposed weight view is read in place):
    one Triton kernel on CUDA, ``mx_quantize`` + ``swizzle`` elsewhere."""
    *lead, rows, k = x.shape
    if not x.is_cuda:
        q, e = mx_quantize(x.to(torch.bfloat16))
        return q.contiguous(), swizzle(e).view(E8M0)
    x3 = x.reshape(-1, rows, k) if lead else x.unsqueeze(0)
    groups, padded, cp = x3.size(0), -(-rows // 128) * 128, -(-(k // BLOCK) // 4) * 4
    q = torch.empty(groups, rows, k, dtype=E4M3, device=x.device)
    e = torch.zeros(groups, padded * cp, dtype=torch.uint8, device=x.device)
    _quantize_rows_kernel[(groups, triton.cdiv(rows, QUANT_ROWS))](
        x3, q, e, rows, k, x3.stride(0), x3.stride(1), x3.stride(2), PADDED=padded, CP=cp, BR=QUANT_ROWS,
        BK=QUANT_COLS, num_warps=4)
    return q.view(x.shape), (e.view(*lead, -1) if lead else e.view(-1)).view(E8M0)


@torch.no_grad()
def quantize_weights(w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor, backend: str = "auto"):
    """Four (E,N,K) operands, each quantized along its GEMM's contraction K:
    gate/up forward and dgrad, down forward and dgrad. The fused SM100 backend
    interleaves gate/up; fallback backends use [gate | up]. Pass the same
    ``backend`` to ``routed_experts_fp8``. Both orientations are produced in two
    Triton kernels on SM100; arbitrary source strides and FP32 masters work.
    """
    quack = _resolve(backend, w_gate.device)
    fused = quack and _fused_backend(backend, w_gate.device)
    if fused:
        from ohara.kernels.quack_mx.weights import quantize
        return quantize(w_gate, w_up, w_down)
    w13 = (moe.interleave_gate_up(w_gate, w_up) if fused
           else torch.cat((w_gate, w_up), -1))
    return (*quantize_rows(w13.mT), *quantize_rows(w13), *quantize_rows(w_down.mT), *quantize_rows(w_down))


if triton is not None:
    from ohara.kernels.moe import mx_exponent

    @triton.jit(do_not_specialize=no_specialize('P'))
    def _gather_quantize_kernel(X, SRC, SROW, OB, OQ, OE, P, D: tl.constexpr, C: tl.constexpr, CP: tl.constexpr,
                                BR: tl.constexpr, BD: tl.constexpr, GATHER: tl.constexpr, WRITE_B: tl.constexpr):
        # Rows x[src] (or x) in 1x32 MXFP8 (RCEIL), scales straight into the swizzled layout at row
        # srow; with GATHER the gathered BF16 rows too.
        rows = tl.program_id(0) * BR + tl.arange(0, BR)
        live = rows < P
        src = tl.load(SRC + rows, live, 0).to(tl.int64) if GATHER else rows.to(tl.int64)
        cols = tl.arange(0, BD)
        mask = live[:, None] & (cols < D)[None, :]
        values = tl.load(X + src[:, None] * D + cols[None, :], mask, 0.0)
        out = rows.to(tl.int64)[:, None] * D + cols[None, :]
        if WRITE_B:
            tl.store(OB + out, values, mask)
        blocks = tl.reshape(values.to(tl.float32), (BR, BD // 32, 32))
        amax = tl.maximum(tl.max(tl.abs(blocks), 2), 2.0**-126)
        exponent, inverse = mx_exponent(amax)
        q = tl.clamp(blocks * inverse[:, :, None], -448.0, 448.0)
        tl.store(OQ + out, tl.reshape(q, (BR, BD)).to(OQ.dtype.element_ty), mask)
        srow = tl.load(SROW + rows, live, 0).to(tl.int64)
        c = tl.arange(0, BD // 32)
        cmask = live[:, None] & (c < C)[None, :]
        tile = (srow // 128)[:, None] * (CP // 4) + (c // 4)[None, :]
        inner = ((srow % 32) * 16 + ((srow % 128) // 32) * 4)[:, None] + (c % 4)[None, :]
        tl.store(OE + tile * 512 + inner, (exponent + 127).to(tl.uint8), cmask)

    @triton.jit(do_not_specialize=no_specialize('R', 'sg', 'PADDED'))
    @runtime_scalars('PADDED')
    def _quantize_rows_kernel(X, OQ, OE, R, K, sg, sr, sk, PADDED: tl.constexpr, CP: tl.constexpr,
                              BR: tl.constexpr, BK: tl.constexpr):
        # (G, R, K) with any strides -> contiguous E4M3 (G, R, K) + per-group swizzled E8M0 scales.
        g = tl.program_id(0).to(tl.int64)
        rows = tl.program_id(1) * BR + tl.arange(0, BR)
        live = rows < R
        for k0 in range(0, K, BK):
            cols = k0 + tl.arange(0, BK)
            mask = live[:, None] & (cols < K)[None, :]
            values = tl.load(X + g * sg + rows.to(tl.int64)[:, None] * sr + cols[None, :] * sk, mask, 0.0)
            # Round to BF16 first (FP32 masters): the same bytes as quantizing the BF16 copy.
            blocks = tl.reshape(values.to(tl.bfloat16).to(tl.float32), (BR, BK // 32, 32))
            amax = tl.maximum(tl.max(tl.abs(blocks), 2), 2.0**-126)
            exponent, inverse = mx_exponent(amax)
            q = tl.clamp(blocks * inverse[:, :, None], -448.0, 448.0)
            out = (g * R + rows)[:, None] * K + cols[None, :]
            tl.store(OQ + out, tl.reshape(q, (BR, BK)).to(OQ.dtype.element_ty), mask)
            c = k0 // 32 + tl.arange(0, BK // 32)
            cmask = live[:, None] & (c < K // 32)[None, :]
            tile = (rows // 128)[:, None] * (CP // 4) + (c // 4)[None, :]
            inner = ((rows % 32) * 16 + ((rows % 128) // 32) * 4)[:, None] + (c % 4)[None, :]
            tl.store(OE + g * (PADDED * CP) + tile * 512 + inner, (exponent + 127).to(tl.uint8), cmask)


GATHER_ROWS = 4
QUANT_ROWS, QUANT_COLS = 64, 256


@torch.library.custom_op("ohara::moe_gather_quantize", mutates_args=())
def _gather_quantize(x: torch.Tensor, src: torch.Tensor, srow: torch.Tensor, scale_rows: int,
                     bf16: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rows ``x[src]`` (BF16; an empty tensor unless ``bf16``), the same rows in MXFP8, and their
    exponents written to swizzled row ``srow`` of a (scale_rows, ceil4(K/32)) blocked scale tensor
    (zeros elsewhere)."""
    rows, d = src.numel(), x.size(1)
    c = d // BLOCK
    cp = -(-c // 4) * 4
    if not x.is_cuda:
        gathered = x[src.long()]
        q, e = mx_quantize(gathered)
        dense = e.new_zeros(scale_rows, c).index_copy_(0, srow.long(), e)
        return gathered if bf16 else x.new_empty(0), q, swizzle(dense).view(scale_rows, cp)
    out_b = torch.empty(rows if bf16 else 0, d, dtype=x.dtype, device=x.device)
    out_q = torch.empty(rows, d, dtype=E4M3, device=x.device)
    out_e = torch.zeros(scale_rows, cp, dtype=torch.uint8, device=x.device)
    if rows:
        _gather_quantize_kernel[(triton.cdiv(rows, GATHER_ROWS),)](
            x, src, srow, out_b, out_q, out_e, rows, D=d, C=c, CP=cp, BR=GATHER_ROWS,
            BD=triton.next_power_of_2(d), GATHER=True, WRITE_B=bf16, num_warps=4)
    return out_b, out_q, out_e


@_gather_quantize.register_fake
def _(x, src, srow, scale_rows, bf16=True):
    cp = -(-(x.size(1) // BLOCK) // 4) * 4
    return (x.new_empty(src.numel() if bf16 else 0, x.size(1)), x.new_empty(src.numel(), x.size(1), dtype=E4M3),
            x.new_empty(scale_rows, cp, dtype=torch.uint8))


@torch.library.custom_op("ohara::moe_quantize_varlen", mutates_args=())
def _quantize_varlen(x: torch.Tensor, srow: torch.Tensor, scale_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows of x (P, K) in MXFP8, exponents at swizzled row ``srow`` (the producer's BF16 stays)."""
    rows, d = x.shape
    c = d // BLOCK
    cp = -(-c // 4) * 4
    if not x.is_cuda:
        q, e = mx_quantize(x)
        return q, swizzle(e.new_zeros(scale_rows, c).index_copy_(0, srow.long(), e)).view(scale_rows, cp)
    out_q = torch.empty(rows, d, dtype=E4M3, device=x.device)
    out_e = torch.zeros(scale_rows, cp, dtype=torch.uint8, device=x.device)
    if rows:
        _gather_quantize_kernel[(triton.cdiv(rows, GATHER_ROWS),)](
            x, srow, srow, x, out_q, out_e, rows, D=d, C=c, CP=cp, BR=GATHER_ROWS,
            BD=triton.next_power_of_2(d), GATHER=False, WRITE_B=False, num_warps=4)
    return out_q, out_e


@_quantize_varlen.register_fake
def _(x, srow, scale_rows):
    cp = -(-(x.size(1) // BLOCK) // 4) * 4
    return x.new_empty(x.shape, dtype=E4M3), x.new_empty(scale_rows, cp, dtype=torch.uint8)


try:
    from quack.blockscaled.operand import MXFP8_E4M3, BlockScaledOperand
    from quack.gemm_interface import gemm as _quack_gemm
except ImportError:
    _quack_gemm = None


def quack_available(device: torch.device) -> bool:
    return _quack_gemm is not None and device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 10


@torch.compiler.assume_constant_result
def _sm100(index: int) -> bool:
    return torch.cuda.get_device_capability(index)[0] == 10


def _fused_backend(backend: str, device: torch.device) -> bool:
    return backend != "quack_unfused" and device.type == "cuda" and _sm100(device.index or 0)


def _resolve(backend: str, device: torch.device) -> bool:
    if backend not in ("auto", "quack", "quack_unfused", "torch"):
        raise ValueError(f"unknown backend {backend!r}")
    return backend in ("quack", "quack_unfused") or (backend == "auto" and quack_available(device))


@torch.library.custom_op("ohara::moe_mx_gemm_quack", mutates_args=())
def _quack_mx(a: torch.Tensor, a_s: torch.Tensor, b: torch.Tensor, b_s: torch.Tensor, cu: torch.Tensor) -> torch.Tensor:
    """quack varlen-M block-scaled GEMM: rows of a in group e times b[e].mT (b: (E, N, K))."""
    A, B = _operands(a, a_s, b, b_s)
    out = torch.empty(a.size(0), b.size(1), dtype=torch.bfloat16, device=a.device)
    _quack_gemm(A, B, out=out, cu_seqlens_m=cu)
    return out


@_quack_mx.register_fake
def _(a, a_s, b, b_s, cu):
    return a.new_empty(a.size(0), b.size(1), dtype=torch.bfloat16)


def _operands(a, a_s, b, b_s):
    experts, k = b.size(0), b.size(-1)
    tiles = -(-(k // BLOCK) // 4)
    A = BlockScaledOperand.from_parts(a, a_s.view(E8M0).view(1, -1, tiles, 32, 4, 4), MXFP8_E4M3)
    B = BlockScaledOperand.from_parts(b.mT, b_s.view(E8M0).view(experts, -1, tiles, 32, 4, 4), MXFP8_E4M3,
                                      quant_dim=-2)
    return A, B


def _mx_gmm(a_q, a_s, b_q, b_s, ends, quack):
    """``a[g] @ b_q[e].mT`` for row groups of a (P, K) and b_q (E, N, K), both 1x32 along K."""
    if quack:
        return torch.ops.ohara.moe_mx_gemm_quack(a_q, a_s, b_q, b_s, F.pad(ends, (1, 0)))
    if a_q.is_cuda:
        return torch._scaled_grouped_mm(a_q, b_q.mT, a_s.view(E8M0), b_s, offs=ends, out_dtype=torch.bfloat16)
    raise NotImplementedError("MXFP8 grouped GEMMs need SM100")


class _RoutedExpertsFP8(torch.autograd.Function):
    """Every expert GEMM but the two weight gradients in MXFP8 (weight gradients BF16)."""

    @staticmethod
    def forward(ctx, x, weights, w_gate, w_up, w_down, w13f_q, w13f_s, w13d_q, w13d_s, w2f_q, w2f_s, w2d_q, w2d_s,
                src, order, position, ends, srow, scale_rows, quack):
        xp, xp_q, xp_s = torch.ops.ohara.moe_gather_quantize(x, src, srow, scale_rows)
        h13 = _mx_gmm(xp_q, xp_s, w13f_q, w13f_s, ends, quack)
        _, act_q, act_s = torch.ops.ohara.moe_swiglu_quantize(h13, srow, scale_rows)  # W18: one pass
        y = _mx_gmm(act_q, act_s, w2f_q, w2f_s, ends, quack)
        ctx.save_for_backward(xp, weights, w_gate, w13d_q, w13d_s, w2d_q, w2d_s, src, order, position, ends, srow,
                              h13)
        ctx.scale_rows, ctx.quack = scale_rows, quack
        return torch.ops.ohara.moe_gather_sum(y, position, weights)

    @staticmethod
    def backward(ctx, grad):
        xp, weights, w_gate, w13d_q, w13d_s, w2d_q, w2d_s, src, order, position, ends, srow, h13 = ctx.saved_tensors
        hidden, rows, quack = w_gate.size(-1), ctx.scale_rows, ctx.quack
        grad = grad.to(torch.bfloat16).contiguous()
        gp, gp_q, gp_s = torch.ops.ohara.moe_gather_quantize(grad, src, srow, rows)
        da = _mx_gmm(gp_q, gp_s, w2d_q, w2d_s, ends, quack)
        dh13, aw, dweights = torch.ops.ohara.moe_swiglu_combine_backward(h13, da, weights, order)
        dw_down = moe._gmm_wgrad(aw, gp, ends)
        dw_gate = moe._gmm_wgrad(xp, dh13[:, :hidden], ends)
        dw_up = moe._gmm_wgrad(xp, dh13[:, hidden:], ends)
        dh_q, dh_s = torch.ops.ohara.moe_quantize_varlen(dh13, srow, rows)
        dx = torch.ops.ohara.moe_gather_sum(_mx_gmm(dh_q, dh_s, w13d_q, w13d_s, ends, quack), position, None)
        return (dx, dweights.to(weights.dtype), dw_gate, dw_up, dw_down) + (None,) * 15


class _RoutedExpertsFP8Quack(torch.autograd.Function):
    """quack backend: varlen block-scaled GEMMs, and BF16 weight gradients from quack GEMMs that
    gather the token rows themselves (``kernels.moe``), so no BF16 copy of the routed rows exists.
    quack's block-scaled GEMMs support neither row gathers nor varlen SwiGLU epilogues yet, so the
    permutation and SwiGLU stay Triton kernels (``moe_gather_quantize``, ``kernels.moe``)."""

    @staticmethod
    def forward(ctx, x, weights, w_gate, w_up, w_down, w13f_q, w13f_s, w13d_q, w13d_s, w2f_q, w2f_s, w2d_q, w2d_s,
                src, order, position, ends, srow, scale_rows):
        cu = F.pad(ends, (1, 0))
        _, xp_q, xp_s = torch.ops.ohara.moe_gather_quantize(x, src, srow, scale_rows, False)
        h13 = torch.ops.ohara.moe_mx_gemm_quack(xp_q, xp_s, w13f_q, w13f_s, cu)
        _, act_q, act_s = torch.ops.ohara.moe_swiglu_quantize(h13, srow, scale_rows)  # W18: one pass
        y = torch.ops.ohara.moe_mx_gemm_quack(act_q, act_s, w2f_q, w2f_s, cu)
        ctx.save_for_backward(x, weights, w_gate, w13d_q, w13d_s, w2d_q, w2d_s, src, order, position, cu, srow, h13)
        ctx.scale_rows = scale_rows
        return torch.ops.ohara.moe_gather_sum(y, position, weights)

    @staticmethod
    def backward(ctx, grad):
        x, weights, w_gate, w13d_q, w13d_s, w2d_q, w2d_s, src, order, position, cu, srow, h13 = ctx.saved_tensors
        hidden, rows = w_gate.size(-1), ctx.scale_rows
        grad = grad.to(torch.bfloat16).contiguous()
        _, gp_q, gp_s = torch.ops.ohara.moe_gather_quantize(grad, src, srow, rows, False)
        da = torch.ops.ohara.moe_mx_gemm_quack(gp_q, gp_s, w2d_q, w2d_s, cu)
        dh13, aw, dweights = torch.ops.ohara.moe_swiglu_combine_backward(h13, da, weights, order)
        dw_down = torch.ops.ohara.moe_quack_wgrad(grad, aw, src, cu, True)
        dw_gate = torch.ops.ohara.moe_quack_wgrad(x, dh13[:, :hidden], src, cu, False)
        dw_up = torch.ops.ohara.moe_quack_wgrad(x, dh13[:, hidden:], src, cu, False)
        dh_q, dh_s = torch.ops.ohara.moe_quantize_varlen(dh13, srow, rows)
        dx = torch.ops.ohara.moe_gather_sum(torch.ops.ohara.moe_mx_gemm_quack(dh_q, dh_s, w13d_q, w13d_s, cu),
                                            position, None)
        return (dx, dweights.to(weights.dtype), dw_gate, dw_up, dw_down) + (None,) * 14


@torch.library.custom_op("ohara::moe_mx_up", mutates_args=())
def _mx_up(x: torch.Tensor, b: torch.Tensor, bs: torch.Tensor, src: torch.Tensor,
           cu: torch.Tensor, scale_rows: int, write_activation: bool = True
           ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from ohara.kernels.quack_mx import ops

    rows, hidden = src.numel(), b.size(1) // 2
    if hidden % BLOCK:
        raise ValueError("MXFP8 needs an expert width divisible by 32")
    cp = -(-(hidden // BLOCK) // 4) * 4
    h13, act = x.new_empty(rows, 2 * hidden), x.new_empty(rows if write_activation else 0, hidden)
    aq = x.new_empty(rows, hidden, dtype=E4M3)
    scales = torch.zeros(scale_rows, cp, dtype=torch.uint8, device=x.device)
    if rows:
        xq, xs = quantize_rows(x)
        ops.gemm(xq, xs, b, bs, h13, cu, src, epilogue=ops.up, tile_m=128, cluster_m=1,
                 epi_args={"act": act if write_activation else None, "postact": aq,
                           "postact_sf": scales.view(E8M0).view(1, -1, cp // 4, 32, 4, 4)})
    return h13, act, aq, scales


@_mx_up.register_fake
def _(x, b, bs, src, cu, scale_rows, write_activation=True):
    hidden = b.size(1) // 2
    cp = -(-(hidden // BLOCK) // 4) * 4
    return (x.new_empty(src.numel(), 2 * hidden), x.new_empty(src.numel() if write_activation else 0, hidden),
            x.new_empty(src.numel(), hidden, dtype=E4M3), x.new_empty(scale_rows, cp, dtype=torch.uint8))


@torch.library.custom_op("ohara::moe_mx_dact", mutates_args=())
def _mx_dact(grad: torch.Tensor, b: torch.Tensor, bs: torch.Tensor, h13: torch.Tensor,
             scale: torch.Tensor, src: torch.Tensor, cu: torch.Tensor
             ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from ohara.kernels.quack_mx import ops

    hidden = b.size(1)
    dh13, aw = torch.empty_like(h13), h13.new_empty(h13.size(0), hidden)
    partial = torch.empty(src.numel(), triton.cdiv(hidden, 256), dtype=torch.float32, device=grad.device)
    if src.numel():
        gq, gs = quantize_rows(grad)
        ops.gemm(gq, gs, b, bs, dh13, cu, src, epilogue=ops.down_backward, preact=h13,
                 epi_args={"score": scale, "postact": aw, "dscore": partial})
    return dh13, aw, partial.sum(-1)


@_mx_dact.register_fake
def _(grad, b, bs, h13, scale, src, cu):
    return torch.empty_like(h13), h13.new_empty(src.numel(), b.size(1)), scale.new_empty(scale.shape)


@torch.library.custom_op("ohara::moe_mx_wgrad_split", mutates_args=())
def _mx_wgrad_split(x: torch.Tensor, grad: torch.Tensor, src: torch.Tensor, cu: torch.Tensor
                    ) -> tuple[torch.Tensor, torch.Tensor]:
    from ohara.kernels.quack_mx.ops import split_wgrad
    return split_wgrad(x, grad, src, cu)


@_mx_wgrad_split.register_fake
def _(x, grad, src, cu):
    shape = (cu.numel()-1, x.size(1), grad.size(1)//2)
    return x.new_empty(shape), x.new_empty(shape)


class _RoutedExpertsMX(torch.autograd.Function):
    """Gather token MXFP8 rows in-GEMM; fuse SwiGLU+quantization and dSwiGLU."""

    @staticmethod
    def forward(ctx, x, weights, w_gate, w_up, w_down, w13f_q, w13f_s, w13d_q, w13d_s, w2f_q, w2f_s, w2d_q, w2d_s,
                src, order, position, ends, srow, scale_rows):
        cu = F.pad(ends, (1, 0))
        h13, _, aq, scales = torch.ops.ohara.moe_mx_up(x, w13f_q, w13f_s, src, cu, scale_rows, False)
        y = torch.ops.ohara.moe_mx_gemm_quack(aq, scales, w2f_q, w2f_s, cu)
        ctx.save_for_backward(x, weights, w13d_q, w13d_s, w2d_q, w2d_s, src, order, position, cu, srow, h13)
        ctx.scale_rows = scale_rows
        return torch.ops.ohara.moe_gather_sum(y, position, weights)

    @staticmethod
    def backward(ctx, grad):
        x, weights, w13d_q, w13d_s, w2d_q, w2d_s, src, order, position, cu, srow, h13 = ctx.saved_tensors
        grad = grad.to(torch.bfloat16).contiguous()
        dh13, aw, ds = torch.ops.ohara.moe_mx_dact(grad, w2d_q, w2d_s, h13, weights.reshape(-1)[order], src, cu)
        dweights = torch.empty_like(ds).index_copy_(0, order.long(), ds).view_as(weights)
        dw_down = torch.ops.ohara.moe_quack_wgrad(grad, aw, src, cu, True)
        dw_gate, dw_up = torch.ops.ohara.moe_mx_wgrad_split(x, dh13, src, cu)
        dh_q, dh_s = torch.ops.ohara.moe_quantize_varlen(dh13, srow, ctx.scale_rows)
        dx = torch.ops.ohara.moe_gather_sum(torch.ops.ohara.moe_mx_gemm_quack(dh_q, dh_s, w13d_q, w13d_s, cu),
                                            position, None)
        return (dx, dweights.to(weights.dtype), dw_gate, dw_up, dw_down) + (None,) * 14


def routed_experts_fp8(x: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor, w_gate: torch.Tensor,
                       w_up: torch.Tensor, w_down: torch.Tensor, cached: tuple, backend: str = "auto") -> torch.Tensor:
    """``kernels.moe.routed_experts`` with the four non-weight-gradient GEMMs in MXFP8 (SM100).

    ``cached = quantize_weights(w_gate, w_up, w_down)``, refreshed whenever the weights change.
    ``backend``: "quack" (fused gathers/epilogues on SM100/SM103), "quack_unfused"
    (W20), "torch" (``torch._scaled_grouped_mm``), or "auto" (quack when installed). Returns BF16. Gradients flow to x, weights and the (BF16 or
    FP32) expert weights; the weight gradients are BF16 GEMMs.
    """
    tokens, k = indices.shape
    experts = w_gate.size(0)
    quack = _resolve(backend, x.device)
    order, position, ends = moe.sorted_pairs(indices, experts)
    counts = torch.diff(ends, prepend=ends.new_zeros(1))
    starts = ends - counts
    rows = tokens * k
    if quack:  # quack's varlen layout: group e's scale rows start at (start_e // 128 + e) * 128
        base = (starts // 128 + torch.arange(experts, device=x.device, dtype=starts.dtype)) * 128
        scale_rows = (rows // 128 + experts) * 128
    else:  # torch's: group e's scale rows start at the sum of the earlier groups rounded up to 128
        padded = (counts + 127) // 128 * 128
        base = padded.cumsum(0) - padded
        scale_rows = -(-(rows + experts * 128) // 128) * 128
    row_expert = indices.reshape(-1)[order.long()]
    srow = ((base - starts)[row_expert] + torch.arange(rows, device=x.device)).to(torch.int32)
    args = (x.to(torch.bfloat16).contiguous(), weights.float().contiguous(), w_gate, w_up, w_down, *cached,
            order // k, order, position, ends, srow, scale_rows)
    if quack:
        fn = _RoutedExpertsMX if _fused_backend(backend, x.device) else _RoutedExpertsFP8Quack
        return fn.apply(*args)
    return _RoutedExpertsFP8.apply(*args, False)
