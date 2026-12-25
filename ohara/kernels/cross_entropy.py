"""Linear + cross-entropy without materializing the full logits or recomputing them.

The forward pass walks row chunks: logits in the compute dtype, FP32 log-softmax,
and, when gradients are needed, the logit gradient right away, folded into the
hidden and weight gradients. Backward only scales those by the upstream gradient.
That is one output-head GEMM fewer than checkpointing each chunk, and the chunk
count stays small, so whole-model torch.compile unrolls a short loop.

On CUDA one Triton kernel per chunk turns the BF16 logits into the per-row loss and the
logit gradient (an online log-sum-exp pass, then a gradient pass), and the FP32 weight
gradient accumulates inside the GEMM.

``precision="fp8"`` runs the three head GEMMs in FP8 with tensorwise scales: the weight
(E4M3) is quantized once per call and the hidden states once per call, the logits come out
in BF16, and the softmax kernel writes the logit gradient straight to E5M2 with a static
scale (|softmax - onehot| <= 1, so no amax pass). ``"fp8_hp_wgrad"`` keeps the weight
gradient GEMM in BF16. Loss and log-sum-exp stay FP32 either way.
"""

import torch
import torch.nn.functional as F

from ohara.quantization.fp8 import E4M3, E5M2, quantize_tensorwise

from ohara.kernels._specialization import no_specialize

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs.
    triton = None

CHUNK_BYTES = 2**31  # compute-dtype logits per chunk (plus as much again for their gradient)
# FP8 for the (logits, hidden-gradient, weight-gradient) GEMMs.
PRECISIONS = {"bf16": (False, False, False), "fp8": (True, True, True), "fp8_hp_wgrad": (True, True, False),
              "fp8_fwd": (True, False, False), "fp8_dgrad": (False, True, False)}
# Static encode scale of the FP8 logit gradient: |softmax - onehot| <= 1, and 2x headroom keeps the
# z-loss term (softmax * (1 + 2 z lse)) in range.
GRAD_Q = torch.finfo(E5M2).max / 2

if triton is not None:
    @triton.jit(do_not_specialize=no_specialize('V', 'ignore_index'))
    def _softmax_grad(LOGITS, TARGETS, GRAD, GRAD8, LOSS, SCALE, V, ignore_index, Q, Z, BV: tl.constexpr,
                      HP: tl.constexpr, LP: tl.constexpr):
        row = tl.program_id(0)
        base = row.to(tl.int64) * V
        cols = tl.arange(0, BV)
        peak = tl.full((BV,), -1e30, tl.float32)
        total = tl.zeros((BV,), tl.float32)
        for start in range(0, V, BV):
            x = tl.load(LOGITS + base + start + cols, start + cols < V, -1e30).to(tl.float32)
            high = tl.maximum(peak, x)
            total = total * tl.exp(peak - high) + tl.exp(x - high)
            peak = high
        top = tl.max(peak, 0)
        lse = top + tl.log(tl.sum(total * tl.exp(peak - top), 0))
        target = tl.load(TARGETS + row).to(tl.int32)
        valid = target != ignore_index
        target = tl.where(valid, target, 0)
        loss = lse - tl.load(LOGITS + base + target).to(tl.float32) + Z * lse * lse
        tl.store(LOSS + row, tl.where(valid, loss, 0.))
        z_grad = 1 + 2 * Z * lse  # d(Z * lse^2)/dlogits = 2 Z lse softmax
        scale = tl.where(valid, tl.load(SCALE), 0.)
        encode = tl.where(valid, Q, 0.)
        for start in range(0, V, BV):
            index = start + cols
            x = tl.load(LOGITS + base + index, index < V, 0.).to(tl.float32)
            grad = tl.exp(x - lse) * z_grad - (index == target).to(tl.float32)
            if HP:
                tl.store(GRAD + base + index, (grad * scale).to(GRAD.dtype.element_ty), index < V)
            if LP:
                grad8 = tl.minimum(tl.maximum(grad * encode, -2 * Q), 2 * Q)
                tl.store(GRAD8 + base + index,
                         grad8.to(GRAD8.dtype.element_ty, fp_downcast_rounding="rtne"), index < V)


def _compute_dtype(x):
    return torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype


def _chunks(rows, vocab, min_rows, itemsize, align=1):
    size = max(min_rows, CHUNK_BYTES // (itemsize * vocab))
    size = -(-size // align) * align
    return range(0, rows, size), size


@torch.library.custom_op("ohara::addmm_fp32", mutates_args=())
def _addmm_fp32(total: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``total + a @ b`` with the FP32 sum in the GEMM epilogue (inductor cannot lower out_dtype)."""
    return torch.addmm(total, a, b, out_dtype=torch.float32)


@_addmm_fp32.register_fake
def _(total, a, b):
    return torch.empty_like(total)


def _accumulate(total, a, b):
    return _addmm_fp32(total, a, b) if a.is_cuda else total + (a @ b).float()


@torch.library.custom_op("ohara::scaled_mm", mutates_args=())
def _scaled_mm_cuda(a: torch.Tensor, b: torch.Tensor, scale_a: torch.Tensor, scale_b: torch.Tensor,
                    out_dtype: torch.dtype) -> torch.Tensor:
    """cuBLAS FP8 GEMM; opaque to the compiler, whose meta check still demands the TN layout
    that SM100 cuBLAS no longer needs (dgrad and wgrad use row-major / transposed operands)."""
    return torch._scaled_mm(a, b, scale_a, scale_b, out_dtype=out_dtype)


@_scaled_mm_cuda.register_fake
def _(a, b, scale_a, scale_b, out_dtype):
    return a.new_empty((a.size(0), b.size(1)), dtype=out_dtype)


def _scaled_mm(a, b, scale_a, scale_b, out_dtype=torch.bfloat16):
    """``(a * scale_a) @ (b * scale_b)`` for FP8 a (M, K), b (K, N) in any layout; CPU emulates."""
    if a.is_cuda:
        return _scaled_mm_cuda(a, b, scale_a, scale_b, out_dtype)
    return ((a.float() * scale_a) @ (b.float() * scale_b)).to(out_dtype)


@torch.library.custom_op("ohara::scaled_addmm_fp32", mutates_args=())
def _scaled_addmm_fp32(total: torch.Tensor, a: torch.Tensor, b: torch.Tensor, scale_a: torch.Tensor,
                       scale_b: torch.Tensor) -> torch.Tensor:
    """``total + (a * scale_a) @ (b * scale_b)`` with the FP32 sum in the GEMM epilogue."""
    if hasattr(F, "scaled_addmm"):
        tensorwise = F.ScalingType.TensorWise
        return F.scaled_addmm(total, a, b, scale_a, tensorwise, scale_b, tensorwise)
    return total + torch._scaled_mm(a, b, scale_a, scale_b, out_dtype=torch.float32)


@_scaled_addmm_fp32.register_fake
def _(total, a, b, scale_a, scale_b):
    return torch.empty_like(total)


def _accumulate_fp8(total, a, b, scale_a, scale_b):
    if a.is_cuda:
        return _scaled_addmm_fp32(total, a, b, scale_a, scale_b)
    return total + _scaled_mm(a, b, scale_a, scale_b, torch.float32)


class _LinearCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, ignore_index, min_rows, precision, z_loss):
        dtype = _compute_dtype(hidden)
        kernel = triton is not None and hidden.is_cuda
        fwd8, dgrad8, wgrad8 = PRECISIONS[precision]
        grad_hp, grad_lp = not (dgrad8 and wgrad8), dgrad8 or wgrad8
        rows = hidden.size(0)
        with torch.autocast(hidden.device.type, enabled=False):
            if wgrad8 and rows % 16:
                # The FP8 weight-gradient GEMM contracts over rows: pad to 16 with ignored rows.
                hidden = F.pad(hidden, (0, 0, 0, -rows % 16))
                targets = F.pad(targets, (0, -rows % 16), value=ignore_index)
            h = hidden.to(dtype) if not (fwd8 and wgrad8) else None
            w = weight.to(dtype) if not (fwd8 and dgrad8) else None
            if fwd8 or wgrad8:
                hq, h_scale = quantize_tensorwise(hidden, E4M3)
            if fwd8 or dgrad8:
                wq, w_scale = quantize_tensorwise(weight, E4M3)
            scale = 1 / (targets != ignore_index).sum().clamp_min(1).float()
            grad_scale = scale / GRAD_Q
            grad_hidden = torch.empty(hidden.shape, dtype=dtype, device=hidden.device)
            grad_weight = torch.zeros(weight.shape, dtype=torch.float32, device=weight.device)
            loss = hidden.new_zeros((), dtype=torch.float32)
            itemsize = torch.finfo(dtype).bits // 8 if kernel else 4
            starts, size = _chunks(hidden.size(0), weight.size(0), min_rows, itemsize, 16 if wgrad8 else 1)
            for start in starts:
                part, labels = slice(start, start + size), targets[start:start + size]
                logits = _scaled_mm(hq[part], wq.t(), h_scale, w_scale, dtype) if fwd8 else h[part] @ w.t()
                grad = grad8 = None
                if kernel:
                    row_loss = logits.new_empty(logits.size(0), dtype=torch.float32)
                    if grad_hp:
                        grad = torch.empty_like(logits)
                    if grad_lp:
                        grad8 = torch.empty(logits.shape, dtype=E5M2, device=logits.device)
                    # An output the flags switch off is never touched; any tensor stands in for it.
                    _softmax_grad[(logits.size(0),)](logits, labels, logits if grad is None else grad,
                                                     logits if grad8 is None else grad8, row_loss, scale.reshape(1),
                                                     logits.size(1), ignore_index, GRAD_Q, z_loss, BV=4096,
                                                     HP=grad_hp, LP=grad_lp, num_warps=8)
                    loss = loss + row_loss.sum()
                else:
                    logits = logits.float()
                    valid = labels != ignore_index
                    safe = labels.where(valid, 0)
                    lse = logits.logsumexp(-1)
                    row_loss = lse - logits.gather(1, safe[:, None]).squeeze(1) + z_loss * lse.square()
                    loss = loss + (row_loss * valid).sum()
                    full = (logits - lse[:, None]).exp_() * (1 + 2 * z_loss * lse[:, None])
                    full.scatter_add_(1, safe[:, None], -torch.ones_like(full[:, :1]))
                    full = full * valid.float()[:, None]
                    if grad_hp:
                        grad = (full * scale).to(dtype)
                    if grad_lp:
                        grad8 = (full * GRAD_Q).clamp(-2 * GRAD_Q, 2 * GRAD_Q).to(E5M2)
                grad_hidden[part] = _scaled_mm(grad8, wq, grad_scale, w_scale, dtype) if dgrad8 else grad @ w
                if wgrad8:
                    grad_weight = _accumulate_fp8(grad_weight, grad8.t(), hq[part], grad_scale, h_scale)
                else:
                    grad_weight = _accumulate(grad_weight, grad.t(), h[part])
        ctx.save_for_backward(grad_hidden[:rows], grad_weight)
        ctx.dtypes = hidden.dtype, weight.dtype
        return loss * scale

    @staticmethod
    def backward(ctx, grad_output):
        grad_hidden, grad_weight = ctx.saved_tensors
        return ((grad_hidden * grad_output).to(ctx.dtypes[0]), (grad_weight * grad_output).to(ctx.dtypes[1]),
                None, None, None, None, None)


def linear_cross_entropy(hidden, weight, targets, ignore_index=-1, min_rows=512, precision="bf16", z_loss=0.0):
    """Mean cross-entropy of ``hidden @ weight.T`` over targets not equal to ``ignore_index``.

    ``hidden`` is (rows, dim) and ``weight`` (vocab, dim). In BF16 it matches
    ``F.cross_entropy`` on FP32 copies of compute-dtype logits; the logit gradient is rounded
    to the compute dtype before the two backward GEMMs, as autocast's linear backward does.
    ``precision`` (one of ``PRECISIONS``) applies to training calls; without gradients the
    head always runs in the compute dtype, so evaluation is exact. A vocabulary or width not
    divisible by 16 runs in BF16.

    ``z_loss`` > 0 adds ``z_loss * logsumexp(logits)^2`` per token to the training loss (PaLM's
    z-loss; it keeps the output-head logits from drifting), from the log-sum-exp the kernel
    already computes. No-grad calls return the plain cross-entropy (exact validation numbers).
    """
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {tuple(PRECISIONS)}, got {precision!r}")
    if weight.size(0) % 16 or weight.size(1) % 16:
        precision = "bf16"  # FP8 GEMMs need every dimension divisible by 16
    if torch.is_grad_enabled() and (hidden.requires_grad or weight.requires_grad):
        return _LinearCrossEntropy.apply(hidden, weight, targets, ignore_index, min_rows, precision, float(z_loss))
    total = hidden.new_zeros((), dtype=torch.float32)
    starts, size = _chunks(hidden.size(0), weight.size(0), min_rows, 4)
    for start in starts:
        logits = F.linear(hidden[start:start + size], weight).float()
        total = total + F.cross_entropy(logits, targets[start:start + size], reduction="sum",
                                        ignore_index=ignore_index)
    return total / (targets != ignore_index).sum().clamp_min(1)
