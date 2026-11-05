"""QK-clip (MuonClip, Kimi K2 https://arxiv.org/abs/2507.20534): cap attention logits by
rescaling the query/key weights after each optimizer step.

For head h with largest pre-softmax logit S_h over the step's batch and threshold tau,
gamma_h = min(1, tau / S_h); the query rows of h are multiplied by gamma_h ** alpha and the
key rows by gamma_h ** (1 - alpha), so the next step's logits of h shrink by gamma_h. With
grouped KV heads, a key head takes the smallest factor of the query heads that share it
(no head ends above tau). Targets whose scale is shared across heads (QK-norm gain vectors)
use the layer's smallest gamma.

Model hook (the model owns it; nothing here imports a model): every attention layer exposes
a :class:`QKClipTarget` whose ``max_logits`` returns the per-query-head maximum of
``scale * q . k`` over the positions it attended to during the last forward passes (keep a
running max across micro-batches, reset after :meth:`QKClip.step`), or ``None`` when not
recorded. :func:`max_attention_logits` is a chunked reference for layers whose fused kernel
cannot report it; :func:`qk_norm_logit_bound` is a free upper bound for QK-norm layers.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from .distributed_muon import DTensor, is_dtensor


@dataclass
class QKClipTarget:
    """One attention layer.

    ``q``/``k``: tensors scaled along dim 0. With ``per_head`` the rows
    ``[offset + h * head_dim, offset + (h + 1) * head_dim)`` belong to head h (``q_offset``,
    ``k_offset``; e.g. the K half of a fused KV projection starts at 0). Without it the
    whole tensor takes one factor (a QK-norm gain shared by all heads). ``k=None`` scales
    only the query side (the keys are shared with another layer).
    """

    max_logits: Callable[[], Tensor | None]
    q: Tensor
    k: Tensor | None
    num_heads: int
    num_kv_heads: int
    head_dim: int
    per_head: bool = True
    q_offset: int = 0
    k_offset: int = 0


class QKClip:
    """Apply QK-clip to ``targets`` after ``optimizer.step()``: ``clip.step()``.

    ``process_group``: max logits are all-reduced (MAX) over it so every replica applies
    the same factors (pass the world group; ranks that did not compute a head report -inf).
    """

    def __init__(self, targets: list[QKClipTarget], tau: float = 100.0, alpha: float = 0.5, process_group=None):
        if tau <= 0 or not 0 <= alpha <= 1:
            raise ValueError("QK-clip needs tau > 0 and alpha in [0, 1]")
        self.targets, self.tau, self.alpha, self.process_group = list(targets), float(tau), float(alpha), process_group

    @torch.no_grad()
    def step(self) -> dict[str, float]:
        recorded = [(target, target.max_logits()) for target in self.targets]
        recorded = [(target, logits) for target, logits in recorded if logits is not None]
        if not recorded:
            return {}
        logits = torch.cat([value.detach().float().reshape(-1) for _, value in recorded])
        if self.process_group is not None or _distributed():
            import torch.distributed as dist

            dist.all_reduce(logits, op=dist.ReduceOp.MAX, group=self.process_group)
        gammas = (self.tau / logits.clamp_min(self.tau)).split([value.numel() for _, value in recorded])
        for (target, _), gamma in zip(recorded, gammas, strict=True):
            self._clip(target, gamma)
        clipped = (logits > self.tau).sum()
        stats = torch.stack([logits.max(), clipped.float()]).tolist()  # one sync, for logging
        return {"qk_clip/max_logit": stats[0], "qk_clip/clipped_heads": stats[1]}

    def _clip(self, target: QKClipTarget, gamma: Tensor) -> None:
        alpha = self.alpha if target.k is not None else 1.0
        if not target.per_head:
            factor = gamma.min()
            _scale_rows(target.q, factor.pow(alpha).expand(target.q.size(0)))
            if target.k is not None:
                _scale_rows(target.k, factor.pow(1 - alpha).expand(target.k.size(0)))
            return
        q_rows = _row_factors(target.q.size(0), target.q_offset, gamma.pow(alpha), target.head_dim)
        _scale_rows(target.q, q_rows)
        if target.k is not None:
            group = target.num_heads // target.num_kv_heads
            k_gamma = gamma.view(target.num_kv_heads, group).amin(-1).pow(1 - alpha)
            _scale_rows(target.k, _row_factors(target.k.size(0), target.k_offset, k_gamma, target.head_dim))


def _distributed() -> bool:
    import torch.distributed as dist

    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def _row_factors(rows: int, offset: int, per_head: Tensor, head_dim: int) -> Tensor:
    factors = torch.ones(rows, dtype=torch.float32, device=per_head.device)
    factors[offset:offset + per_head.numel() * head_dim] = per_head.repeat_interleave(head_dim)
    return factors


def _scale_rows(tensor: Tensor, factors: Tensor) -> None:
    factors = factors.to(tensor.device).view(-1, *([1] * (tensor.ndim - 1)))
    if is_dtensor(tensor):
        from torch.distributed.tensor import Replicate

        factors = DTensor.from_local(factors, tensor.device_mesh, [Replicate()] * tensor.device_mesh.ndim)
    tensor.mul_(factors.to(tensor.dtype))


@torch.no_grad()
def max_attention_logits(
    q: Tensor,
    k: Tensor,
    scale: float,
    *,
    causal: bool = True,
    window: int | None = None,
    chunk: int = 1024,
) -> Tensor:
    """Per-query-head max of ``scale * q . k`` over attended positions.

    ``q``: (batch, queries, heads, dim); ``k``: (batch, keys, kv_heads, dim), keys aligned
    to the last queries (decode/prefix offsets as in causal attention). Chunked over queries
    so memory stays at ``batch * chunk * keys * heads`` floats.
    """
    batch, queries, heads, dim = q.shape
    keys, kv_heads = k.size(1), k.size(2)
    k = k.repeat_interleave(heads // kv_heads, dim=2).float()
    offset = keys - queries
    best = torch.full((heads,), float("-inf"), device=q.device)
    key_positions = torch.arange(keys, device=q.device)
    for start in range(0, queries, chunk):
        part = q[:, start:start + chunk].float()
        logits = torch.einsum("bqhd,bkhd->bhqk", part, k) * scale
        query_positions = torch.arange(start, start + part.size(1), device=q.device)[:, None] + offset
        valid = torch.ones_like(logits[0, 0], dtype=torch.bool)
        if causal:
            valid &= key_positions[None] <= query_positions
        if window is not None:
            valid &= key_positions[None] > query_positions - window
        logits = logits.masked_fill(~valid, float("-inf"))
        best = torch.maximum(best, logits.amax(dim=(0, 2, 3)))
    return best


def qk_norm_logit_bound(q_gain: Tensor, k_gain: Tensor, head_dim: int, scale: float) -> Tensor:
    """Upper bound on |logit| for RMS-normalized q and k: max|g_q| max|g_k| * head_dim * scale.

    RMSNorm leaves ||q|| = sqrt(head_dim) before the gain, so Cauchy-Schwarz bounds every
    logit without running attention. Conservative (it assumes aligned q and k).
    """
    bound = q_gain.detach().abs().max().float() * k_gain.detach().abs().max().float() * head_dim * scale
    return bound.reshape(1)
