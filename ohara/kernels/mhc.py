"""Fused mHC residual kernels: the read, and a residual write fused with the next read.

``mhc_read(residual, fn, scale, base, eps)`` returns ``x = sum_i pre_i * residual_i`` and the
RMS-scaled mixing logits ``mixes`` (all columns, for the caller's post/comb weights), where

    mixes = bf16(residual.flatten @ fn.T) * rsqrt(mean(residual**2) + eps)
    pre   = sigmoid(mixes[:, :n] * scale + base) + 1e-6

exactly as ``HyperMixer.read`` computes them under BF16 autocast.
``mhc_write_read(residual, output, post, ...)`` first applies the identity-mixing write
``residual + post[..., None] * output`` (FP32 math, BF16 storage), then reads the new residual
(its logits and RMS from the FP32 sum), and returns it as well. One kernel streams the residual
in column tiles for the logits and the sum of squares, writing the new residual on the way;
a small kernel reduces the partials and a third streams the branch sum. The backward computes the pre-weight gradients in one pass
and everything else (residual, output and post gradients, plus the incoming residual gradient)
in a second that also accumulates the ``fn`` gradient; the (tokens, mixes)-sized algebra stays
in torch. At most 4 branches.
"""

import torch

from ohara.kernels._specialization import no_specialize

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs.
    triton = None


def _chunk(dim):
    return next(c for c in (256, 128, 64, 32, 16) if dim % c == 0)


if triton is not None:
    @triton.jit(do_not_specialize=no_specialize('N'))
    def _mix(R, OUT, POST, FN, SCALE, BASE, NEW, MIX, H, RMS, PRE, N, eps,
             NB: tl.constexpr, D: tl.constexpr, M: tl.constexpr, MP: tl.constexpr,
             BT: tl.constexpr, BK: tl.constexpr, WRITE: tl.constexpr):
        # The dot operands come straight from loads, so they pipeline into shared memory; the
        # write's contribution is post * (out @ fn_i.T), and the sum of squares uses FP32 rows.
        rows = tl.program_id(0) * BT + tl.arange(0, BT)
        live = rows < N
        wide = rows.to(tl.int64)[:, None]
        cols = tl.arange(0, MP)
        k = tl.arange(0, BK)
        acc = tl.zeros((BT, MP), tl.float32)
        squares = tl.zeros((BT,), tl.float32)
        for start in range(0, D, BK):
            if WRITE:
                out = tl.load(OUT + wide * D + start + k[None, :], live[:, None], 0.)
            for i in tl.static_range(NB):
                offsets = wide * (NB * D) + i * D + start + k[None, :]
                r = tl.load(R + offsets, live[:, None], 0.)
                f = tl.load(FN + cols[:, None] * (NB * D) + i * D + start + k[None, :], (cols < M)[:, None], 0.)
                acc = tl.dot(r, tl.trans(f), acc)
                new = r.to(tl.float32)
                if WRITE:
                    post = tl.load(POST + rows * NB + i, live, 0.)
                    acc += post[:, None] * tl.dot(out, tl.trans(f))
                    new += post[:, None] * out.to(tl.float32)
                    tl.store(NEW + offsets, new.to(NEW.dtype.element_ty), live[:, None])
                squares += tl.sum(new * new, 1)
        h = acc.to(NEW.dtype.element_ty).to(tl.float32)  # The BF16 autocast GEMM output.
        rms = 1 / tl.sqrt(squares / (NB * D) + eps)
        mixes = h * rms[:, None]
        out = rows[:, None] * M + cols[None, :]
        tl.store(MIX + out, mixes, live[:, None] & (cols < M)[None, :])
        tl.store(H + out, h, live[:, None] & (cols < M)[None, :])
        tl.store(RMS + rows, rms, live)
        base = tl.load(BASE + cols, cols < NB, 0.)
        pre = tl.sigmoid(mixes * tl.load(SCALE) + base[None, :]) + 1e-6
        tl.store(PRE + rows[:, None] * NB + cols[None, :], pre, live[:, None] & (cols < NB)[None, :])

    @triton.jit(do_not_specialize=no_specialize('N'))
    def _mix_partial(R, OUT, POST, FN, NEW, PART, SQ, N,
             NB: tl.constexpr, D: tl.constexpr, M: tl.constexpr, MP: tl.constexpr,
             BT: tl.constexpr, BK: tl.constexpr, WRITE: tl.constexpr):
        # Split columns so each block reads a short contiguous slice of every stream.
        rows = tl.program_id(0) * BT + tl.arange(0, BT)
        live = rows < N
        wide = rows.to(tl.int64)[:, None]
        cols = tl.arange(0, MP)
        k = tl.arange(0, BK)
        acc = tl.zeros((BT, MP), tl.float32)
        squares = tl.zeros((BT,), tl.float32)
        start = tl.program_id(1) * BK
        if WRITE:
            out = tl.load(OUT + wide * D + start + k[None, :], live[:, None], 0.)
        for i in tl.static_range(NB):
            offsets = wide * (NB * D) + i * D + start + k[None, :]
            r = tl.load(R + offsets, live[:, None], 0.)
            f = tl.load(FN + cols[:, None] * (NB * D) + i * D + start + k[None, :], (cols < M)[:, None], 0.)
            acc = tl.dot(r, tl.trans(f), acc)
            new = r.to(tl.float32)
            if WRITE:
                post = tl.load(POST + rows * NB + i, live, 0.)
                acc += post[:, None] * tl.dot(out, tl.trans(f))
                new += post[:, None] * out.to(tl.float32)
                tl.store(NEW + offsets, new.to(NEW.dtype.element_ty), live[:, None])
            squares += tl.sum(new * new, 1)
        part = tl.program_id(1)
        tl.store(PART + (rows[:, None] * (D // BK) + part) * M + cols[None, :], acc,
                 live[:, None] & (cols < M)[None, :])
        tl.store(SQ + rows * (D // BK) + part, squares, live)

    @triton.jit(do_not_specialize=no_specialize('N'))
    def _mix_finish(PART, SQ, SCALE, BASE, MIX, H, RMS, PRE, N, eps,
                    NB: tl.constexpr, D: tl.constexpr, M: tl.constexpr, S: tl.constexpr,
                    SP: tl.constexpr, MP: tl.constexpr, BT: tl.constexpr):
        rows = tl.program_id(0) * BT + tl.arange(0, BT)
        splits = tl.arange(0, SP)
        cols = tl.arange(0, MP)
        live = rows < N
        acc = tl.load(PART + (rows[:, None, None] * S + splits[None, :, None]) * M + cols[None, None, :],
                      live[:, None, None] & (splits < S)[None, :, None] & (cols < M)[None, None, :], 0.)
        h = tl.sum(acc, 1).to(tl.bfloat16).to(tl.float32)
        squares = tl.sum(tl.load(SQ + rows[:, None] * S + splits[None, :],
                                 live[:, None] & (splits < S)[None, :], 0.), 1)
        rms = tl.rsqrt(squares / (NB * D) + eps)
        mixes = h * rms[:, None]
        offsets = rows[:, None] * M + cols[None, :]
        mask = live[:, None] & (cols < M)[None, :]
        tl.store(H + offsets, h, mask)
        tl.store(MIX + offsets, mixes, mask)
        tl.store(RMS + rows, rms, live)
        base = tl.load(BASE + cols, cols < NB, 0.)
        pre = tl.sigmoid(mixes * tl.load(SCALE) + base[None, :]) + 1e-6
        tl.store(PRE + rows[:, None] * NB + cols[None, :], pre, live[:, None] & (cols < NB)[None, :])

    @triton.jit(do_not_specialize=no_specialize('N'))
    def _branch_sum(NEW, PRE, X, N, NB: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr):
        rows = tl.program_id(0) * BT + tl.arange(0, BT)
        live = rows < N
        wide = rows.to(tl.int64)[:, None]
        k = tl.program_id(1) * BK + tl.arange(0, BK)
        x = tl.zeros((BT, BK), tl.float32)
        for i in tl.static_range(NB):
            weight = tl.load(PRE + rows * NB + i, live, 0.)
            x += weight[:, None] * tl.load(NEW + wide * (NB * D) + i * D + k[None, :], live[:, None], 0.).to(tl.float32)
        tl.store(X + wide * D + k[None, :], x.to(X.dtype.element_ty), live[:, None])

    @triton.jit(do_not_specialize=no_specialize('N'))
    def _pre_grad(R, DX, DPRE, N, NB: tl.constexpr, NBP: tl.constexpr, D: tl.constexpr,
                  BT: tl.constexpr, BK: tl.constexpr):
        rows = tl.program_id(0) * BT + tl.arange(0, BT)
        live = rows < N
        wide = rows.to(tl.int64)[:, None]
        k = tl.arange(0, BK)
        branches = tl.arange(0, NBP)
        total = tl.zeros((BT, NBP), tl.float32)
        for start in range(0, D, BK):
            g = tl.load(DX + wide * D + start + k[None, :], live[:, None], 0.).to(tl.float32)
            for i in tl.static_range(NB):
                r = tl.load(R + wide * (NB * D) + i * D + start + k[None, :], live[:, None], 0.)
                total += tl.where(branches[None, :] == i, tl.sum(g * r.to(tl.float32), 1)[:, None], 0.)
        tl.store(DPRE + rows[:, None] * NB + branches[None, :], total, live[:, None] & (branches < NB)[None, :])

    @triton.jit(do_not_specialize=no_specialize('N', 'chunk'))
    def _backward(R, OUT, POST, FN, DX, DH, PRE, COEF, DNEW, DR, DOUT, DPOST, DFN, N, chunk,
                  NB: tl.constexpr, NBP: tl.constexpr, D: tl.constexpr, M: tl.constexpr, MP: tl.constexpr,
                  BT: tl.constexpr, BK: tl.constexpr, WRITE: tl.constexpr, GRAD_IN: tl.constexpr,
                  DOT: tl.constexpr):
        # A program owns one column block of every branch and walks a split of the tokens, so the
        # fn gradient (dh.T @ residual, up to 4 branches) accumulates in registers. dh @ fn has only
        # M (~8) terms per element: CUDA-core FMAs beat a padded tensor-core dot there.
        column, chunks, split = tl.program_id(0), tl.num_programs(0), tl.program_id(1)
        k = column * BK + tl.arange(0, BK)
        cols = tl.arange(0, MP)
        branches = tl.arange(0, NBP)
        first = split * chunk
        last = tl.minimum(first + chunk, N)
        fn0 = tl.zeros((MP, BK), tl.float32)
        fn1 = tl.zeros((MP, BK), tl.float32)
        fn2 = tl.zeros((MP, BK), tl.float32)
        fn3 = tl.zeros((MP, BK), tl.float32)
        if DOT:  # The fn tiles of this column block are loop-invariant: load them once.
            weight = FN + cols[:, None] * (NB * D) + k[None, :]
            f0 = tl.load(weight, (cols < M)[:, None], 0.)
            f1 = tl.load(weight + D, (cols < M)[:, None] & (NB > 1), 0.)
            f2 = tl.load(weight + 2 * D, (cols < M)[:, None] & (NB > 2), 0.)
            f3 = tl.load(weight + 3 * D, (cols < M)[:, None] & (NB > 3), 0.)
        for start in range(first, last, BT):
            rows = start + tl.arange(0, BT)
            live = rows < last
            wide = rows.to(tl.int64)[:, None]
            coef = tl.load(COEF + rows, live, 0.)
            g = tl.load(DX + wide * D + k[None, :], live[:, None], 0.).to(tl.float32)
            dh_t = tl.load(DH + rows[None, :] * M + cols[:, None], live[None, :] & (cols < M)[:, None], 0.)
            if WRITE:
                out = tl.load(OUT + wide * D + k[None, :], live[:, None], 0.).to(tl.float32)
                grad_out = tl.zeros((BT, BK), tl.float32)
                grad_post = tl.zeros((BT, NBP), tl.float32)
            for i in tl.static_range(NB):
                offsets = wide * (NB * D) + i * D + k[None, :]
                raw = tl.load(R + offsets, live[:, None], 0.)
                part = tl.dot(dh_t, raw)
                if i == 0:
                    fn0 += part
                elif i == 1:
                    fn1 += part
                elif i == 2:
                    fn2 += part
                else:
                    fn3 += part
                pre = tl.load(PRE + rows * NB + i, live, 0.)
                grad = coef[:, None] * raw.to(tl.float32) + pre[:, None] * g
                if GRAD_IN:
                    grad += tl.load(DNEW + offsets, live[:, None], 0.).to(tl.float32)
                if DOT:
                    dh_rows = tl.trans(dh_t)
                    if i == 0:
                        grad = tl.dot(dh_rows, f0, grad)
                    elif i == 1:
                        grad = tl.dot(dh_rows, f1, grad)
                    elif i == 2:
                        grad = tl.dot(dh_rows, f2, grad)
                    else:
                        grad = tl.dot(dh_rows, f3, grad)
                else:
                    for m in tl.static_range(M):
                        dh = tl.load(DH + rows * M + m, live, 0.).to(tl.float32)
                        f = tl.load(FN + m * (NB * D) + i * D + k).to(tl.float32)
                        grad += dh[:, None] * f[None, :]
                tl.store(DR + offsets, grad.to(DR.dtype.element_ty), live[:, None])
                if WRITE:
                    post = tl.load(POST + rows * NB + i, live, 0.)
                    grad_out += post[:, None] * grad
                    grad_post += tl.where(branches[None, :] == i, tl.sum(grad * out, 1)[:, None], 0.)
            if WRITE:
                tl.store(DOUT + wide * D + k[None, :], grad_out.to(DOUT.dtype.element_ty), live[:, None])
                tl.store(DPOST + (rows[:, None] * chunks + column) * NB + branches[None, :], grad_post,
                         live[:, None] & (branches < NB)[None, :])
        base = DFN + (split * MP + cols[:, None]) * (NB * D) + k[None, :]
        tl.store(base, fn0)
        if NB > 1:
            tl.store(base + D, fn1)
        if NB > 2:
            tl.store(base + 2 * D, fn2)
        if NB > 3:
            tl.store(base + 3 * D, fn3)

# Launch configs per kernel: best of scripts/bench/bench_mhc.py on GB300 at width 1792.
SPLIT_MIX = True

CONFIGS = {
    "mix_partial": dict(BT=64, BK=128, num_warps=4, num_stages=1),
    "mix": dict(BT=32, BK=128, num_warps=8, num_stages=2),  # 3 stages overflow shared memory for reads
    "branch_sum": dict(BT=4, BK=256, num_warps=4),
    "pre_grad": dict(BT=16, BK=128, num_warps=8, num_stages=1),
    "backward": dict(BT=64, BK=64, num_warps=4, num_stages=2, splits=32, DOT=False),
}


def _launch(kernel, name, rows, dim, *args, columns=False, **constants):
    config = dict(CONFIGS[name])
    while dim % config["BK"]:
        config["BK"] //= 2
    grid = (triton.cdiv(rows, config["BT"]),) + ((dim // config["BK"],) if columns else ())
    kernel[grid](*args, rows, **constants, **config)


def _forward_pass(flat, output, post, fn, scale, base, eps, branches, dim):
    rows, mixes_count = flat.size(0), fn.size(0)
    write = output is not None
    new = torch.empty_like(flat) if write else flat
    x = flat.new_empty(rows, dim)
    mixes, h = (flat.new_empty(rows, mixes_count, dtype=torch.float32) for _ in range(2))
    rms = flat.new_empty(rows, dtype=torch.float32)
    pre = flat.new_empty(rows, branches, dtype=torch.float32)
    if SPLIT_MIX:
        config = dict(CONFIGS["mix_partial"])
        while dim % config["BK"]:
            config["BK"] //= 2
        bk = config["BK"]
        parts = dim // bk
        partial = flat.new_empty(rows, parts, mixes_count, dtype=torch.float32)
        squares = flat.new_empty(rows, parts, dtype=torch.float32)
        _mix_partial[(triton.cdiv(rows, config["BT"]), parts)](
            flat, output if write else flat, post if write else flat, fn,
            new, partial, squares, rows, NB=branches, D=dim, M=mixes_count,
            MP=max(16, triton.next_power_of_2(mixes_count)), WRITE=write, **config)
        _mix_finish[(triton.cdiv(rows, 32),)](
            partial, squares, scale, base, mixes, h, rms, pre, rows, eps,
            NB=branches, D=dim, M=mixes_count, S=parts, SP=triton.next_power_of_2(parts),
            MP=triton.next_power_of_2(mixes_count), BT=32, num_warps=4)
    else:
        _launch(_mix, "mix", rows, dim, flat, output if write else flat, post if write else flat, fn, scale, base,
                new, mixes, h, rms, pre, eps=eps, NB=branches, D=dim, M=mixes_count,
                MP=max(16, triton.next_power_of_2(mixes_count)), WRITE=write)
    _launch(_branch_sum, "branch_sum", rows, dim, new, pre, x, columns=True, NB=branches, D=dim)
    return new, x, mixes, h, rms


def _backward_pass(ctx, grad_new, grad_x, grad_mixes):
    new, output, post, weight, scale, base, mixes, h, rms = ctx.saved_tensors
    rows, (branches, dim) = new.size(0), ctx.shape[-2:]
    write = ctx.write
    grad_x = grad_x.reshape(rows, dim).to(new.dtype).contiguous()
    grad_pre = new.new_empty(rows, branches, dtype=torch.float32)
    constants = dict(NB=branches, NBP=triton.next_power_of_2(branches), D=dim)
    _launch(_pre_grad, "pre_grad", rows, dim, new, grad_x, grad_pre, **constants)
    logits = mixes[:, :branches] * scale + base
    gate = logits.sigmoid()
    grad_logits = grad_pre * gate * (1 - gate)
    grad_mix = (torch.zeros_like(mixes) if grad_mixes is None else grad_mixes.reshape(rows, -1).float().clone())
    grad_mix[:, :branches] += grad_logits * scale
    grad_h = (grad_mix * rms[:, None]).to(new.dtype)
    coef = -(grad_mix * h).sum(1) * rms.pow(3) / (branches * dim)
    grad_residual = torch.empty_like(new)
    config = dict(CONFIGS["backward"])
    splits = min(config.pop("splits"), rows)
    while dim % config["BK"]:
        config["BK"] //= 2
    chunks, mixes_padded = dim // config["BK"], max(16, triton.next_power_of_2(mixes.size(1)))
    grad_output = torch.empty_like(output) if write else None
    grad_post = new.new_empty(rows, chunks, branches, dtype=torch.float32) if write else None
    grad_fn = new.new_empty(splits, mixes_padded, branches * dim, dtype=torch.float32)
    if grad_new is not None:
        grad_new = grad_new.reshape(rows, -1).to(new.dtype).contiguous()
    _backward[(chunks, splits)](
        new, output if write else new, post if write else new, weight, grad_x, grad_h.contiguous(),
        (gate + 1e-6).contiguous(), coef.contiguous(), new if grad_new is None else grad_new, grad_residual,
        grad_output if write else new, grad_post if write else new, grad_fn, rows, triton.cdiv(rows, splits),
        M=mixes.size(1), MP=mixes_padded, WRITE=write, GRAD_IN=grad_new is not None, **constants, **config)
    grad_fn = grad_fn.sum(0)[:mixes.size(1)].to(ctx.fn_dtype)
    grad_post = grad_post.sum(1) if write else None
    grad_scale = (grad_logits * mixes[:, :branches]).sum().reshape(scale.shape)
    return grad_residual.view(ctx.shape), grad_output, grad_post, grad_fn, grad_scale, grad_logits.sum(0)


class _Read(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, fn, scale, base, eps):
        shape, branches, dim = residual.shape, residual.size(-2), residual.size(-1)
        flat = residual.reshape(-1, branches * dim)
        weight = fn.to(residual.dtype).contiguous()
        scale, base = scale.float().contiguous(), base.float().contiguous()
        _, x, mixes, h, rms = _forward_pass(flat, None, None, weight, scale, base, eps, branches, dim)
        ctx.save_for_backward(flat, None, None, weight, scale, base, mixes, h, rms)
        ctx.shape, ctx.fn_dtype, ctx.write = shape, fn.dtype, False
        return x.view(*shape[:-2], dim), mixes.view(*shape[:-2], -1)

    @staticmethod
    def backward(ctx, grad_x, grad_mixes):
        grad_residual, _, _, grad_fn, grad_scale, grad_base = _backward_pass(ctx, None, grad_x, grad_mixes)
        return grad_residual, grad_fn, grad_scale, grad_base, None


class _WriteRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, output, post, fn, scale, base, eps):
        shape, branches, dim = residual.shape, residual.size(-2), residual.size(-1)
        flat = residual.reshape(-1, branches * dim)
        ctx.output_shape, ctx.output_dtype, ctx.post_shape, ctx.post_dtype = output.shape, output.dtype, post.shape, post.dtype
        output = output.reshape(-1, dim).to(residual.dtype).contiguous()
        post_flat = post.reshape(-1, branches).float().contiguous()
        weight = fn.to(residual.dtype).contiguous()
        scale, base = scale.float().contiguous(), base.float().contiguous()
        new, x, mixes, h, rms = _forward_pass(flat, output, post_flat, weight, scale, base, eps, branches, dim)
        ctx.save_for_backward(new, output, post_flat, weight, scale, base, mixes, h, rms)
        ctx.shape, ctx.fn_dtype, ctx.write = shape, fn.dtype, True
        return new.view(shape), x.view(*shape[:-2], dim), mixes.view(*shape[:-2], -1)

    @staticmethod
    def backward(ctx, grad_new, grad_x, grad_mixes):
        grad_residual, grad_output, grad_post, grad_fn, grad_scale, grad_base = _backward_pass(
            ctx, grad_new, grad_x, grad_mixes)
        return (grad_residual, grad_output.view(ctx.output_shape).to(ctx.output_dtype),
                grad_post.view(ctx.post_shape).to(ctx.post_dtype), grad_fn, grad_scale, grad_base, None)


def supported(residual):
    """The kernels reproduce BF16 autocast numerics, so they run only there."""
    return (triton is not None and residual.is_cuda and residual.dtype == torch.bfloat16 and residual.size(-2) <= 4
            and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and residual.size(-1) % 16 == 0)


def mhc_read(residual, fn, scale, base, eps):
    """(x, mixes) for ``residual`` (..., branches, dim); ``scale`` scalar and ``base`` (branches,)."""
    return _Read.apply(residual, fn, scale, base, eps)


def mhc_write_read(residual, output, post, fn, scale, base, eps):
    """``mhc_read(residual + post[..., None] * output[..., None, :], ...)``, also returning the new
    residual: (residual, x, mixes). ``output`` is (..., dim) and ``post`` (..., branches)."""
    return _WriteRead.apply(residual, output, post, fn, scale, base, eps)
