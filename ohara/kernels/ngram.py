"""The n-gram block's elementwise part (``qwen38.ngram.NGram.forward`` after the two projections).

For residual ``R`` (tokens, n, d), key projection ``K`` (tokens, n * d) and value projection
``V`` (tokens, d), with RMSNorm gains ``1 + w`` and per-branch scalars

    raw_i = rk_i rq_i sum_d K_id R_id (1 + wk_id)(1 + wq_id) / sqrt(d)    (rk, rq: RMS of K_i, R_i)
    a_i   = sigmoid(sign(raw_i) sqrt(max(|raw_i|, 1e-6)))                  (value gate)
    c_i   = a_i / sqrt(a_i^2 mean(V^2) + eps)                              (conv_norm of V a_i)

the block returns ``R + V a_i + silu(z)`` with the causal dilated depthwise convolution
``z_tid = sum_j cw[i d, j] (1 + wc_id) V_(t - (size-1-j) dilation),d c_(t - ...),i`` inside each
sequence. Forward: one kernel for the per-token scalars (one pass over R and K), one for the
output. Backward: three kernels (dz and the value-gate reduction; the convolution transpose; the
key, residual and value gradients); the (tokens, n) algebra and the parameter gradients (sums
over tokens) stay in torch. Everything accumulates in FP32; tensors are stored in BF16.
"""

import math

import torch

from ohara.kernels._specialization import no_specialize

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs.
    triton = None

CONFIGS = {  # Best of scripts/bench/bench_ngram.py on GB300 at width 1792.
    "stats": dict(BT=16, BK=128, num_warps=4),
    "output": dict(BT=8, BK=64, num_warps=2),
    "dz": dict(BT=8, BK=128, num_warps=4),
    "transpose": dict(BT=16, BK=256, num_warps=8),
    "grads": dict(BT=8, BK=256, num_warps=2),
}

if triton is not None:
    @triton.jit
    def _conv(V, C, CW, wc, rows, pos, live, k, i, NB: tl.constexpr, D: tl.constexpr,
              SIZE: tl.constexpr, DIL: tl.constexpr):
        z = tl.zeros((rows.shape[0], k.shape[0]), tl.float32)
        for j in tl.static_range(SIZE):
            shift = (SIZE - 1 - j) * DIL
            ok = live & (pos >= shift)
            source = (rows - shift).to(tl.int64)
            value = tl.load(V + source[:, None] * D + k[None, :], ok[:, None], 0.).to(tl.float32)
            scale = tl.load(C + source * NB + i, ok, 0.)
            weight = tl.load(CW + (i * D + k) * SIZE + j) * wc
            z += weight[None, :] * value * scale[:, None]
        return z

    @triton.jit(do_not_specialize=no_specialize('N'))
    def _stats(R, K, V, WK, WQ, A, C, RK, RQ, P, N, eps_k, eps_q, eps_c, inv_sqrt_d,
               NB: tl.constexpr, NBP: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr):
        rows = tl.program_id(0) * BT + tl.arange(0, BT)
        live = rows < N
        wide = rows.to(tl.int64)[:, None]
        k = tl.arange(0, BK)
        branches = tl.arange(0, NBP)[None, :]
        key_squares = tl.zeros((BT, NBP), tl.float32)
        query_squares = tl.zeros((BT, NBP), tl.float32)
        dots = tl.zeros((BT, NBP), tl.float32)
        value_squares = tl.zeros((BT,), tl.float32)
        for start in range(0, D, BK):
            v = tl.load(V + wide * D + start + k[None, :], live[:, None], 0.).to(tl.float32)
            value_squares += tl.sum(v * v, 1)
            for i in tl.static_range(NB):
                offsets = wide * (NB * D) + i * D + start + k[None, :]
                key = tl.load(K + offsets, live[:, None], 0.).to(tl.float32)
                r = tl.load(R + offsets, live[:, None], 0.).to(tl.float32)
                gain = (1 + tl.load(WK + i * D + start + k)) * (1 + tl.load(WQ + i * D + start + k))
                key_squares += tl.where(branches == i, tl.sum(key * key, 1)[:, None], 0.)
                query_squares += tl.where(branches == i, tl.sum(r * r, 1)[:, None], 0.)
                dots += tl.where(branches == i, tl.sum(key * r * gain[None, :], 1)[:, None], 0.)
        rk = 1 / tl.sqrt(key_squares / D + eps_k)
        rq = 1 / tl.sqrt(query_squares / D + eps_q)
        raw = rk * rq * dots * inv_sqrt_d
        sign = tl.where(raw > 0, 1., tl.where(raw < 0, -1., 0.))
        a = tl.sigmoid(sign * tl.sqrt(tl.maximum(tl.abs(raw), 1e-6)))
        c = a / tl.sqrt(a * a * (value_squares / D)[:, None] + eps_c)
        out = rows[:, None] * NB + branches
        mask = live[:, None] & (branches < NB)
        tl.store(A + out, a, mask)
        tl.store(C + out, c, mask)
        tl.store(RK + out, rk, mask)
        tl.store(RQ + out, rq, mask)
        tl.store(P + out, dots, mask)

    @triton.jit(do_not_specialize=no_specialize('N', 'L'))
    def _output(R, V, A, C, CW, WC, OUT, N, L, NB: tl.constexpr, D: tl.constexpr, SIZE: tl.constexpr,
                DIL: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr, POS, DOC: tl.constexpr):
        rows = tl.program_id(0) * BT + tl.arange(0, BT)
        live = rows < N
        pos = rows % L
        if DOC:  # Position within the token's document: taps never cross a document start.
            pos = tl.load(POS + rows, live, 0)
        wide = rows.to(tl.int64)[:, None]
        k = tl.program_id(1) * BK + tl.arange(0, BK)
        v = tl.load(V + wide * D + k[None, :], live[:, None], 0.).to(tl.float32)
        for i in tl.static_range(NB):
            z = _conv(V, C, CW, 1 + tl.load(WC + i * D + k), rows, pos, live, k, i, NB, D, SIZE, DIL)
            a = tl.load(A + rows * NB + i, live, 0.)
            offsets = wide * (NB * D) + i * D + k[None, :]
            r = tl.load(R + offsets, live[:, None], 0.).to(tl.float32)
            tl.store(OUT + offsets, (r + v * a[:, None] + z * tl.sigmoid(z)).to(OUT.dtype.element_ty), live[:, None])

    @triton.jit(do_not_specialize=no_specialize('N', 'L'))
    def _dz(G, V, C, CW, WC, DZ, DA, N, L, NB: tl.constexpr, NBP: tl.constexpr, D: tl.constexpr,
            SIZE: tl.constexpr, DIL: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr, POS, DOC: tl.constexpr):
        rows = tl.program_id(0) * BT + tl.arange(0, BT)
        live = rows < N
        pos = rows % L
        if DOC:
            pos = tl.load(POS + rows, live, 0)
        wide = rows.to(tl.int64)[:, None]
        branches = tl.arange(0, NBP)[None, :]
        grad_a = tl.zeros((BT, NBP), tl.float32)
        for start in range(0, D, BK):
            k = start + tl.arange(0, BK)
            v = tl.load(V + wide * D + k[None, :], live[:, None], 0.).to(tl.float32)
            for i in tl.static_range(NB):
                z = _conv(V, C, CW, 1 + tl.load(WC + i * D + k), rows, pos, live, k, i, NB, D, SIZE, DIL)
                offsets = wide * (NB * D) + i * D + k[None, :]
                g = tl.load(G + offsets, live[:, None], 0.).to(tl.float32)
                sig = tl.sigmoid(z)
                tl.store(DZ + offsets, (g * sig * (1 + z * (1 - sig))).to(DZ.dtype.element_ty), live[:, None])
                grad_a += tl.where(branches == i, tl.sum(g * v, 1)[:, None], 0.)
        tl.store(DA + rows[:, None] * NB + branches, grad_a, live[:, None] & (branches < NB))

    @triton.jit(do_not_specialize=no_specialize('N', 'L'))
    def _transpose(DZ, V, C, CW, WC, DVC, DC, N, L, NB: tl.constexpr, NBP: tl.constexpr, D: tl.constexpr,
                   SIZE: tl.constexpr, DIL: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr, POS,
                   DOC: tl.constexpr):
        rows = tl.program_id(0) * BT + tl.arange(0, BT)
        live = rows < N
        pos = rows % L
        wide = rows.to(tl.int64)[:, None]
        branches = tl.arange(0, NBP)[None, :]
        grad_c = tl.zeros((BT, NBP), tl.float32)
        for start in range(0, D, BK):
            k = start + tl.arange(0, BK)
            v = tl.load(V + wide * D + k[None, :], live[:, None], 0.).to(tl.float32)
            grad_v = tl.zeros((BT, BK), tl.float32)
            for i in tl.static_range(NB):
                wc = 1 + tl.load(WC + i * D + k)
                grad_u = tl.zeros((BT, BK), tl.float32)
                for j in tl.static_range(SIZE):
                    shift = (SIZE - 1 - j) * DIL
                    ok = live & (pos + shift < L)
                    target = (rows + shift).to(tl.int64)
                    if DOC:  # The target's tap reaches back to this token only within its document.
                        ok = ok & (tl.load(POS + target, ok, 0) >= shift)
                    dz = tl.load(DZ + target[:, None] * (NB * D) + i * D + k[None, :], ok[:, None], 0.)
                    weight = tl.load(CW + (i * D + k) * SIZE + j) * wc
                    grad_u += weight[None, :] * dz.to(tl.float32)
                c = tl.load(C + rows * NB + i, live, 0.)
                grad_v += grad_u * c[:, None]
                grad_c += tl.where(branches == i, tl.sum(grad_u * v, 1)[:, None], 0.)
            tl.store(DVC + wide * D + k[None, :], grad_v, live[:, None])
        tl.store(DC + rows[:, None] * NB + branches, grad_c, live[:, None] & (branches < NB))

    @triton.jit(do_not_specialize=no_specialize('N'))
    def _grads(R, K, G, V, A, E, CK, CQ, DM, DVC, WK, WQ, DR, DK, DV, N, NB: tl.constexpr, D: tl.constexpr,
               BT: tl.constexpr, BK: tl.constexpr):
        rows = tl.program_id(0) * BT + tl.arange(0, BT)
        live = rows < N
        wide = rows.to(tl.int64)[:, None]
        k = tl.program_id(1) * BK + tl.arange(0, BK)
        v = tl.load(V + wide * D + k[None, :], live[:, None], 0.).to(tl.float32)
        dm = tl.load(DM + rows, live, 0.)
        grad_v = tl.load(DVC + wide * D + k[None, :], live[:, None], 0.) + v * (2 * dm / D)[:, None]
        for i in tl.static_range(NB):
            offsets = wide * (NB * D) + i * D + k[None, :]
            key = tl.load(K + offsets, live[:, None], 0.).to(tl.float32)
            r = tl.load(R + offsets, live[:, None], 0.).to(tl.float32)
            g = tl.load(G + offsets, live[:, None], 0.).to(tl.float32)
            gain = ((1 + tl.load(WK + i * D + k)) * (1 + tl.load(WQ + i * D + k)))[None, :]
            e = tl.load(E + rows * NB + i, live, 0.)[:, None]
            ck = tl.load(CK + rows * NB + i, live, 0.)[:, None]
            cq = tl.load(CQ + rows * NB + i, live, 0.)[:, None]
            tl.store(DK + offsets, (e * gain * r - ck * key).to(DK.dtype.element_ty), live[:, None])
            tl.store(DR + offsets, (g + e * gain * key - cq * r).to(DR.dtype.element_ty), live[:, None])
            grad_v += g * tl.load(A + rows * NB + i, live, 0.)[:, None]
        tl.store(DV + wide * D + k[None, :], grad_v.to(DV.dtype.element_ty), live[:, None])

    @triton.jit(do_not_specialize=no_specialize('N', 'L', 'chunk'))
    def _param_grads(R, K, DZ, V, C, E, SKR, STAPS, N, L, chunk, NB: tl.constexpr, D: tl.constexpr,
                     SIZE: tl.constexpr, SIZEP: tl.constexpr, DIL: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr,
                     POS, DOC: tl.constexpr):
        # Per (column block, token split): sum_t e K R for the norm gains and the convolution taps
        # sum_t dz_t V_(t-shift) c_(t-shift); torch adds up the splits.
        k = tl.program_id(0) * BK + tl.arange(0, BK)
        split = tl.program_id(1)
        first = split * chunk
        last = tl.minimum(first + chunk, N)
        taps = tl.arange(0, SIZEP)[:, None]
        for i in tl.static_range(NB):
            products = tl.zeros((BK,), tl.float32)
            total = tl.zeros((SIZEP, BK), tl.float32)
            for start in range(first, last, BT):
                rows = start + tl.arange(0, BT)
                live = rows < last
                pos = rows % L
                if DOC:
                    pos = tl.load(POS + rows, live, 0)
                offsets = rows.to(tl.int64)[:, None] * (NB * D) + i * D + k[None, :]
                e = tl.load(E + rows * NB + i, live, 0.)
                key = tl.load(K + offsets, live[:, None], 0.).to(tl.float32)
                r = tl.load(R + offsets, live[:, None], 0.).to(tl.float32)
                products += tl.sum(e[:, None] * key * r, 0)
                dz = tl.load(DZ + offsets, live[:, None], 0.).to(tl.float32)
                for j in tl.static_range(SIZE):
                    shift = (SIZE - 1 - j) * DIL
                    ok = live & (pos >= shift)
                    source = (rows - shift).to(tl.int64)
                    value = tl.load(V + source[:, None] * D + k[None, :], ok[:, None], 0.).to(tl.float32)
                    scale = tl.load(C + source * NB + i, ok, 0.)
                    total += tl.where(taps == j, tl.sum(dz * value * scale[:, None], 0)[None, :], 0.)
            tl.store(SKR + (split * NB + i) * D + k, products)
            tl.store(STAPS + ((split * NB + i) * D + k[None, :]) * SIZE + taps, total, taps < SIZE)


SPLITS = 256  # token splits of the parameter-gradient reduction
PARAM_GRADS = dict(BT=32, BK=128, num_warps=4)


def _launch(kernel, name, rows, dim, *args, columns=False, **constants):
    config = dict(CONFIGS[name])
    while dim % config["BK"]:
        config["BK"] //= 2
    grid = (triton.cdiv(rows, config["BT"]),) + ((dim // config["BK"],) if columns else ())
    kernel[grid](*args, **constants, **config)


class _NGram(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, key, value, key_weight, query_weight, conv_norm_weight, conv_weight, eps, dilation,
                positions=None):
        shape, (branches, dim), length = residual.shape, residual.shape[-2:], residual.size(-3)
        r = residual.reshape(-1, branches * dim)
        k, v = key.reshape(r.shape).contiguous(), value.reshape(-1, dim).contiguous()
        rows, size = r.size(0), conv_weight.size(-1)
        # Separate tensors, not views of one: the compiler functionalizes the kernels' writes.
        a, c, rk, rq, dots = (torch.empty(rows, branches, device=r.device, dtype=torch.float32) for _ in range(5))
        wk, wq, wc = (w.float().contiguous() for w in (key_weight, query_weight, conv_norm_weight))
        cw = conv_weight.reshape(branches * dim, size).float().contiguous()
        common = dict(NB=branches, D=dim)
        doc = dict(POS=v if positions is None else positions, DOC=positions is not None)
        _launch(_stats, "stats", rows, dim, r, k, v, wk, wq, a, c, rk, rq, dots, rows, *eps, 1 / math.sqrt(dim),
                NBP=triton.next_power_of_2(branches), **common)
        out = torch.empty_like(r)
        _launch(_output, "output", rows, dim, r, v, a, c, cw, wc, out, rows, length, columns=True, SIZE=size,
                DIL=dilation, **common, **doc)
        ctx.save_for_backward(r, k, v, wk, wq, wc, cw, a, c, rk, rq, dots, positions)
        ctx.shape, ctx.dims, ctx.eps = shape, (branches, dim, length, size, dilation), eps
        ctx.shapes = key.shape, value.shape
        ctx.dtypes = key.dtype, value.dtype, key_weight.dtype, query_weight.dtype, conv_norm_weight.dtype
        return out.view(shape)

    @staticmethod
    def backward(ctx, grad):
        r, k, v, wk, wq, wc, cw, a, c, rk, rq, dots, positions = ctx.saved_tensors
        branches, dim, length, size, dilation = ctx.dims
        rows = r.size(0)
        g = grad.reshape(rows, -1).to(r.dtype).contiguous()
        doc = dict(POS=v if positions is None else positions, DOC=positions is not None)
        common = dict(NB=branches, NBP=triton.next_power_of_2(branches), D=dim, SIZE=size, DIL=dilation, **doc)
        dz, grad_a, grad_c = torch.empty_like(r), torch.empty_like(a), torch.empty_like(c)
        _launch(_dz, "dz", rows, dim, g, v, c, cw, wc, dz, grad_a, rows, length, **common)
        grad_v_conv = torch.empty(rows, dim, device=r.device, dtype=torch.float32)
        _launch(_transpose, "transpose", rows, dim, dz, v, c, cw, wc, grad_v_conv, grad_c, rows, length, **common)
        # (tokens, branches) algebra: through c = a / sqrt(a^2 m + eps), the sigmoid, the signed
        # square root and raw = rk rq dots / sqrt(d).
        eps_c = ctx.eps[2]
        m = v.float().square().mean(-1, keepdim=True)
        q = (a * a * m + eps_c).rsqrt() ** 3
        grad_a = grad_a + grad_c * eps_c * q
        grad_m = (grad_c * -0.5 * a ** 3 * q).sum(-1)
        raw = rk * rq * dots / math.sqrt(dim)
        root = raw.abs().clamp_min(1e-6).sqrt()
        grad_raw = torch.where(raw.abs() > 1e-6, grad_a * a * (1 - a) * 0.5 / root, 0.)
        e = grad_raw * rk * rq / math.sqrt(dim)
        coef_k, coef_q = e * dots * rk * rk / dim, e * dots * rq * rq / dim
        grad_r, grad_k = torch.empty_like(r), torch.empty_like(k)
        grad_v = torch.empty_like(v)
        _launch(_grads, "grads", rows, dim, r, k, g, v, a, e, coef_k, coef_q, grad_m, grad_v_conv, wk, wq, grad_r,
                grad_k, grad_v, rows, columns=True, NB=branches, D=dim)
        # Parameter gradients: sums over tokens.
        splits = min(SPLITS, rows)
        partial_products = torch.empty(splits, branches, dim, device=r.device, dtype=torch.float32)
        partial_taps = torch.empty(splits, branches, dim, size, device=r.device, dtype=torch.float32)
        config = dict(PARAM_GRADS)
        while dim % config["BK"]:
            config["BK"] //= 2
        _param_grads[(dim // config["BK"], splits)](r, k, dz, v, c, e, partial_products, partial_taps, rows, length,
                                                    triton.cdiv(rows, splits), NB=branches, D=dim, SIZE=size,
                                                    SIZEP=triton.next_power_of_2(size), DIL=dilation, **doc, **config)
        products, taps = partial_products.sum(0), partial_taps.sum(0)
        grad_wk, grad_wq = products * (1 + wq), products * (1 + wk)
        cw4 = cw.view(branches, dim, size)
        grad_wc = (taps * cw4).sum(-1)
        grad_cw = (taps * (1 + wc)[..., None]).reshape(branches * dim, 1, size)
        key_dtype, value_dtype, *weight_dtypes = ctx.dtypes
        key_shape, value_shape = ctx.shapes
        return (grad_r.view(ctx.shape), grad_k.view(key_shape).to(key_dtype), grad_v.view(value_shape).to(value_dtype),
                *(w.to(t) for w, t in zip((grad_wk, grad_wq, grad_wc), weight_dtypes)), grad_cw, None, None, None)


def supported(residual):
    return triton is not None and residual.is_cuda and residual.dtype in (torch.bfloat16, torch.float16)


def ngram_mix(residual, key, value, key_weight, query_weight, conv_norm_weight, conv_weight, eps, dilation,
              positions=None):
    """The n-gram block output for residual (batch, time, n, d), key (batch, time, n * d) and value
    (batch, time, d); ``eps`` = (key_norm, query_norm, conv_norm) epsilons; ``conv_weight``
    (n * d, 1, size) with the given dilation. ``positions`` (batch, time): each token's position
    within its packed document; convolution taps then never reach before the document start."""
    if positions is not None:
        positions = positions.to(torch.int32).reshape(-1).contiguous()
    return _NGram.apply(residual, key, value, key_weight, query_weight, conv_norm_weight, conv_weight,
                        tuple(eps), dilation, positions)
