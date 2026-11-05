# Copyright (c) 2026, ohara contributors.
# SPDX-License-Identifier: Apache-2.0
"""Read expert weights once, emitting both MXFP8 orientations without a BF16 concatenation."""
import torch
import triton
import triton.language as tl

from ohara.kernels.moe import mx_exponent


@triton.jit
def _offset(r, c, CP: tl.constexpr):
    return (r // 128 * (CP // 4) + c // 4) * 512 + r % 32 * 16 + r % 128 // 32 * 4 + c % 4


@triton.jit
def _gateup(G, U, FQ, FS, DQ, DS, D: tl.constexpr, H: tl.constexpr,
            sg: tl.constexpr, sr: tl.constexpr, sk: tl.constexpr,
            ug: tl.constexpr, ur: tl.constexpr, uk: tl.constexpr,
            BM: tl.constexpr, BH: tl.constexpr):
    e = tl.program_id(0).to(tl.int64)
    r0, h0 = tl.program_id(1) * BM, tl.program_id(2) * BH
    r, c = r0 + tl.arange(0, BM), h0 + tl.arange(0, BH)
    live = (r < D)[:, None] & (c < H)[None, :]
    g = tl.load(G + e*sg + r[:, None]*sr + c[None, :]*sk, live, 0).to(tl.bfloat16).to(tl.float32)
    u = tl.load(U + e*ug + r[:, None]*ur + c[None, :]*uk, live, 0).to(tl.bfloat16).to(tl.float32)
    CD: tl.constexpr = triton.cdiv(D // 32, 4) * 4
    CH: tl.constexpr = triton.cdiv(2 * H // 32, 4) * 4
    PF: tl.constexpr = triton.cdiv(2 * H, 128) * 128
    PD: tl.constexpr = triton.cdiv(D, 128) * 128
    # Forward: each gate/up output column gets its own 32-D scale.
    gf = tl.reshape(g, (BM // 32, 32, BH))
    uf = tl.reshape(u, (BM // 32, 32, BH))
    eg, ig = mx_exponent(tl.maximum(tl.max(tl.abs(gf), 1), 2.0**-126))
    eu, iu = mx_exponent(tl.maximum(tl.max(tl.abs(uf), 1), 2.0**-126))
    qg = tl.reshape(tl.clamp(gf * ig[:, None, :], -448., 448.), (BM, BH))
    qu = tl.reshape(tl.clamp(uf * iu[:, None, :], -448., 448.), (BM, BH))
    fp = e * (2*H*D) + (2*c)[None, :]*D + r[:, None]
    tl.store(FQ + fp, qg.to(FQ.dtype.element_ty), live)
    tl.store(FQ + fp + D, qu.to(FQ.dtype.element_ty), live)
    fc = r0//32 + tl.arange(0, BM//32)
    fm = (fc < D//32)[:, None] & (c < H)[None, :]
    tl.store(FS + e*(PF*CD) + _offset((2*c)[None, :], fc[:, None], CD), (eg+127).to(tl.uint8), fm)
    tl.store(FS + e*(PF*CD) + _offset((2*c+1)[None, :], fc[:, None], CD), (eu+127).to(tl.uint8), fm)
    # Input gradient: one scale covers sixteen interleaved gate/up pairs.
    gb, ub = tl.reshape(g, (BM, BH//16, 16)), tl.reshape(u, (BM, BH//16, 16))
    am = tl.maximum(tl.max(tl.abs(gb), 2), tl.max(tl.abs(ub), 2))
    ed, inv = mx_exponent(tl.maximum(am, 2.0**-126))
    qg = tl.reshape(tl.clamp(gb * inv[:, :, None], -448., 448.), (BM, BH))
    qu = tl.reshape(tl.clamp(ub * inv[:, :, None], -448., 448.), (BM, BH))
    q = tl.reshape(tl.join(qg, qu), (BM, 2*BH))
    cc = 2*h0 + tl.arange(0, 2*BH)
    tl.store(DQ + e*(D*2*H) + r[:, None]*(2*H) + cc[None, :], q.to(DQ.dtype.element_ty),
             (r < D)[:, None] & (cc < 2*H)[None, :])
    dc = h0//16 + tl.arange(0, BH//16)
    tl.store(DS + e*(PD*CH) + _offset(r[:, None], dc[None, :], CH), (ed+127).to(tl.uint8),
             (r < D)[:, None] & (dc < H//16)[None, :])


@triton.jit
def _down(X, RQ, RS, CQ, CS, H: tl.constexpr, D: tl.constexpr,
          sg: tl.constexpr, sr: tl.constexpr, sk: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    e = tl.program_id(0).to(tl.int64)
    r0, k0 = tl.program_id(1)*BM, tl.program_id(2)*BK
    r, k = r0 + tl.arange(0, BM), k0 + tl.arange(0, BK)
    live = (r < H)[:, None] & (k < D)[None, :]
    v = tl.load(X + e*sg + r[:, None]*sr + k[None, :]*sk, live, 0).to(tl.bfloat16).to(tl.float32)
    CD: tl.constexpr = triton.cdiv(D // 32, 4) * 4
    CH: tl.constexpr = triton.cdiv(H // 32, 4) * 4
    PH: tl.constexpr = triton.cdiv(H, 128) * 128
    PD: tl.constexpr = triton.cdiv(D, 128) * 128
    vb = tl.reshape(v, (BM, BK//32, 32))
    er, inv = mx_exponent(tl.maximum(tl.max(tl.abs(vb), 2), 2.0**-126))
    q = tl.reshape(tl.clamp(vb * inv[:, :, None], -448., 448.), (BM, BK))
    tl.store(RQ + e*(H*D) + r[:, None]*D + k[None, :], q.to(RQ.dtype.element_ty), live)
    rc = k0//32 + tl.arange(0, BK//32)
    tl.store(RS + e*(PH*CD) + _offset(r[:, None], rc[None, :], CD), (er+127).to(tl.uint8),
             (r < H)[:, None] & (rc < D//32)[None, :])
    vb = tl.reshape(v, (BM//32, 32, BK))
    ec, inv = mx_exponent(tl.maximum(tl.max(tl.abs(vb), 1), 2.0**-126))
    q = tl.reshape(tl.clamp(vb * inv[:, None, :], -448., 448.), (BM, BK))
    tl.store(CQ + e*(D*H) + k[None, :]*H + r[:, None], q.to(CQ.dtype.element_ty), live)
    rc = r0//32 + tl.arange(0, BM//32)
    tl.store(CS + e*(PD*CH) + _offset(k[None, :], rc[:, None], CH), (ec+127).to(tl.uint8),
             (k < D)[None, :] & (rc < H//32)[:, None])


def quantize(g, u, down):
    e, d, h = g.shape

    def alloc(rows, k):
        q = torch.empty(e, rows, k, dtype=torch.float8_e4m3fn, device=g.device)
        s = torch.zeros(e, triton.cdiv(rows, 128)*128 * (triton.cdiv(k//32, 4)*4),
                        dtype=torch.uint8, device=g.device)
        return q, s
    qf, sf = alloc(2*h, d)
    qd, sd = alloc(d, 2*h)
    q2f, s2f = alloc(d, h)
    q2d, s2d = alloc(h, d)
    _gateup[(e, triton.cdiv(d,64), triton.cdiv(h,64))](g,u,qf,sf,qd,sd,d,h,*g.stride(),*u.stride(),BM=64,BH=64,num_warps=4)
    _down[(e, triton.cdiv(h,64), triton.cdiv(d,64))](down,q2d,s2d,q2f,s2f,h,d,*down.stride(),BM=64,BK=64,num_warps=4)
    return qf, sf.view(torch.float8_e8m0fnu), qd, sd.view(torch.float8_e8m0fnu), q2f, s2f.view(torch.float8_e8m0fnu), q2d, s2d.view(torch.float8_e8m0fnu)
