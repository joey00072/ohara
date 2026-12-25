"""Linear + per-token policy-gradient loss for on-policy distillation (OPD) and RL.

Same structure as :mod:`ohara.kernels.cross_entropy` (row chunks, logits never materialized
whole, the logit gradient folded into the hidden / weight gradients during the forward), but the
per-token weight is computed in the kernel from the student's own log-probability:

    lp_t   = log pi_theta(x_t)                        (this forward, FP32 log-softmax)
    adv_t  = clamp(ref_t - lp_t, -clip, clip)         (``mode="opd"``: ref = teacher log-prob)
           = ref_t                                    (``mode="adv"``: ref = a given advantage)
    r_t    = exp(lp_t - old_t)                        (trainer / rollout-engine ratio, if ``old``)
    w_t    = coef * adv_t * c(r_t)                    c = 1 (``correction="none"``)
                                                      c = min(r, hi)               (``"tis"``)
                                                      c = r if lo <= r <= hi else 0  (``"icepop"``)
    loss_t = -w_t * lp_t                              (w_t treated as a constant)

``old`` is the engine's log-prob of the sampled token. With one optimizer step per rollout batch,
r_t measures only the trainer-inference mismatch (kernels, bf16, MoE routing ties in vLLM vs our
trainer); with async rollouts it also covers the policy lag. TIS (truncated importance sampling,
Yao et al. 2025, "Your efficient RL framework secretly brings you off-policy RL training") caps the
weight; IcePop (Ling team, Ring-1T 2025) masks tokens whose ratio leaves [lo, hi] entirely, which
matters for MoE models where routing flips make a few tokens wildly off-policy.

so d loss_t / d logits = w_t * (softmax - onehot(x_t)). With ``mode="opd"`` this is the
sampled-token reverse-KL policy gradient of Thinking Machines' on-policy distillation (per-token
advantage = -(log pi_student - log pi_teacher), discount 0): the gradient of
E_{x~pi}[sum_t log pi(x_t) - log pi_T(x_t)] when x was sampled from the current policy.

The returned loss is the mean of ``loss_t`` over targets != ``ignore_index`` (like
``linear_cross_entropy``), so the trainer's per-micro-batch token weighting applies unchanged.
Its value is a surrogate; the second output (detached FP32 per-row ``lp_t``, 0 on ignored rows)
is what metrics such as the reverse-KL estimate ``mean(lp - ref)`` are computed from.
"""

from __future__ import annotations

import torch

from ohara.kernels.cross_entropy import _accumulate, _chunks, _compute_dtype

from ohara.kernels._specialization import no_specialize

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs.
    triton = None

MODES = ("opd", "adv")
CORRECTIONS = ("none", "tis", "icepop")  # index = the kernel's IS constexpr

if triton is not None:
    @triton.jit(do_not_specialize=no_specialize('V', 'ignore_index'))
    def _policy_grad(LOGITS, TARGETS, REF, OLD, GRAD, LOSS, LOGP, SCALE, V, ignore_index, coef, clip, lo, hi,
                     BV: tl.constexpr, OPD: tl.constexpr, IS: tl.constexpr):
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
        lp = tl.load(LOGITS + base + target).to(tl.float32) - lse
        ref = tl.load(REF + row).to(tl.float32)
        if OPD:
            adv = tl.minimum(tl.maximum(ref - lp, -clip), clip)
        else:
            adv = ref
        w = coef * adv
        if IS == 1:
            w = w * tl.minimum(tl.exp(lp - tl.load(OLD + row).to(tl.float32)), hi)
        if IS == 2:
            ratio = tl.exp(lp - tl.load(OLD + row).to(tl.float32))
            w = tl.where((ratio >= lo) & (ratio <= hi), w * ratio, 0.)
        w = tl.where(valid, w, 0.)
        tl.store(LOSS + row, -w * lp)
        tl.store(LOGP + row, tl.where(valid, lp, 0.))
        scale = w * tl.load(SCALE)
        for start in range(0, V, BV):
            index = start + cols
            x = tl.load(LOGITS + base + index, index < V, 0.).to(tl.float32)
            grad = tl.exp(x - lse) - (index == target).to(tl.float32)
            tl.store(GRAD + base + index, (grad * scale).to(GRAD.dtype.element_ty), index < V)


def _rows_torch(logits, labels, ref, old, ignore_index, coef, clip, lo, hi, mode, correction, scale, dtype):
    """Reference / CPU path of ``_policy_grad`` for one chunk: (row loss, row logp, logit grad)."""
    logits = logits.float()
    valid = labels != ignore_index
    safe = labels.where(valid, 0)
    lse = logits.logsumexp(-1)
    lp = logits.gather(1, safe[:, None]).squeeze(1) - lse
    ref = ref.float()
    adv = (ref - lp).clamp(-clip, clip) if mode == "opd" else ref
    w = coef * adv
    if old is not None and correction != "none":
        ratio = (lp - old.float()).exp()
        if correction == "tis":
            w = w * ratio.clamp(max=hi)
        else:
            w = torch.where((ratio >= lo) & (ratio <= hi), w * ratio, torch.zeros_like(w))
    w = torch.where(valid, w, torch.zeros_like(w))
    full = (logits - lse[:, None]).exp_()
    full.scatter_add_(1, safe[:, None], -torch.ones_like(full[:, :1]))
    grad = (full * (w * scale)[:, None]).to(dtype)
    return -w * lp, torch.where(valid, lp, torch.zeros_like(lp)), grad


class _LinearPolicyLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, ref, old, ignore_index, min_rows, coef, clip, lo, hi, mode,
                correction):
        dtype = _compute_dtype(hidden)
        kernel = triton is not None and hidden.is_cuda
        with torch.autocast(hidden.device.type, enabled=False):
            h, w = hidden.to(dtype), weight.to(dtype)
            scale = 1 / (targets != ignore_index).sum().clamp_min(1).float()
            grad_hidden = torch.empty(hidden.shape, dtype=dtype, device=hidden.device)
            grad_weight = torch.zeros(weight.shape, dtype=torch.float32, device=weight.device)
            loss = hidden.new_zeros((), dtype=torch.float32)
            logp = torch.empty(hidden.size(0), dtype=torch.float32, device=hidden.device)
            itemsize = torch.finfo(dtype).bits // 8 if kernel else 4
            starts, size = _chunks(hidden.size(0), weight.size(0), min_rows, itemsize)
            for start in starts:
                part = slice(start, start + size)
                labels, r = targets[part], ref[part].float().contiguous()
                o = None if old is None else old[part].float().contiguous()
                logits = h[part] @ w.t()
                if kernel:
                    row_loss = torch.empty(logits.size(0), dtype=torch.float32, device=logits.device)
                    grad = torch.empty_like(logits)
                    _policy_grad[(logits.size(0),)](logits, labels, r, r if o is None else o, grad, row_loss,
                                                    logp[part], scale.reshape(1), logits.size(1), ignore_index,
                                                    coef, clip, lo, hi, BV=4096, OPD=mode == "opd",
                                                    IS=0 if o is None else CORRECTIONS.index(correction),
                                                    num_warps=8)
                else:
                    row_loss, logp[part], grad = _rows_torch(logits, labels, r, o, ignore_index, coef, clip, lo,
                                                             hi, mode, correction, scale, dtype)
                loss = loss + row_loss.sum()
                grad_hidden[part] = grad @ w
                grad_weight = _accumulate(grad_weight, grad.t(), h[part])
        ctx.save_for_backward(grad_hidden, grad_weight)
        ctx.dtypes = hidden.dtype, weight.dtype
        ctx.mark_non_differentiable(logp)
        return loss * scale, logp

    @staticmethod
    def backward(ctx, grad_output, _grad_logp):
        grad_hidden, grad_weight = ctx.saved_tensors
        return ((grad_hidden * grad_output).to(ctx.dtypes[0]), (grad_weight * grad_output).to(ctx.dtypes[1]),
                None, None, None, None, None, None, None, None, None, None, None)


def linear_policy_loss(hidden, weight, targets, ref, old=None, *, mode="opd", coef=1.0, clip=10.0,
                       correction="icepop", lo=0.5, hi=2.0, ignore_index=-1, min_rows=512):
    """Per-token policy-gradient loss of ``hidden @ weight.T`` (see the module docstring).

    ``hidden`` (rows, dim), ``weight`` (vocab, dim), ``targets`` (rows,) with ``ignore_index`` on
    rows without a loss. ``ref`` (rows,): teacher log-probs of the targets (``mode="opd"``) or
    advantages (``mode="adv"``). ``old`` (rows,) optional: the rollout engine's log-probs of the
    targets, for the mismatch ``correction`` (``none`` / ``tis`` / ``icepop``, bounds ``lo``, ``hi``).
    Returns ``(loss, logp)``: the mean surrogate loss and the detached FP32 target log-probs.
    BF16 head only (the FP8 head precisions are a pretraining throughput option).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if correction not in CORRECTIONS:
        raise ValueError(f"correction must be one of {CORRECTIONS}, got {correction!r}")
    if old is None or correction == "none":
        old, correction = None, "none"
    if torch.is_grad_enabled() and (hidden.requires_grad or weight.requires_grad):
        return _LinearPolicyLoss.apply(hidden, weight, targets, ref, old, ignore_index, min_rows, float(coef),
                                       float(clip), float(lo), float(hi), mode, correction)
    with torch.no_grad():
        dtype = _compute_dtype(hidden)
        total = hidden.new_zeros((), dtype=torch.float32)
        logp = torch.empty(hidden.size(0), dtype=torch.float32, device=hidden.device)
        starts, size = _chunks(hidden.size(0), weight.size(0), min_rows, 4)
        for start in starts:
            part = slice(start, start + size)
            logits = hidden[part].to(dtype) @ weight.to(dtype).t()
            row_loss, logp[part], _ = _rows_torch(logits, targets[part], ref[part],
                                                  None if old is None else old[part], ignore_index, coef, clip,
                                                  lo, hi, mode, correction, 1.0, dtype)
            total = total + row_loss.sum()
        return total / (targets != ignore_index).sum().clamp_min(1), logp
