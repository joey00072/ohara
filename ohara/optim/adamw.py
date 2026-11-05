"""AdamW pieces of MuonAdamW: fused/foreach AdamW, AdamH, and the plain-AdamW builder."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch
from torch import Tensor, optim

from .distributed_muon import local, local_grad


def build_adamw(
    model: torch.nn.Module,
    *,
    learning_rate: float,
    weight_decay: float,
    betas: tuple[float, float] = (0.9, 0.95),
) -> optim.AdamW:
    """Build AdamW with decay on matrix weights, excluding norms and scalars."""
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    if weight_decay < 0:
        raise ValueError("weight_decay cannot be negative")

    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        (decay if parameter.ndim >= 2 else no_decay).append(parameter)
    if not decay:
        raise ValueError("model has no trainable matrix parameters")

    return optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=learning_rate,
        betas=betas,
    )


def _hypersphere_update_(
    params: list[Tensor],
    directions: list[Tensor],
    learning_rate: float,
    *,
    eps: float = 1e-10,
) -> None:
    """Apply a relative step and restore each parameter's Frobenius norm.

    For parameter p and update direction u::

        p_new = p - lr * u * ||p|| / ||u||
        p_new *= ||p|| / ||p_new||

    Uses device-side foreach operations. Constant scaling of u cancels.
    """
    if not params:
        return
    param_norms = torch._foreach_norm(params)
    direction_norms = torch._foreach_clamp_min(torch._foreach_norm(directions), eps)

    scales = torch._foreach_div(param_norms, direction_norms)
    torch._foreach_mul_(scales, learning_rate)
    torch._foreach_add_(params, torch._foreach_mul(directions, scales), alpha=-1)

    new_norms = torch._foreach_clamp_min(torch._foreach_norm(params), eps)
    torch._foreach_mul_(params, torch._foreach_div(param_norms, new_norms))


def _hypersphere_update_stacked_(
    stacked: Tensor,
    updates: Tensor,
    learning_rate: float,
    *,
    eps: float = 1e-10,
) -> None:
    """Batched :func:`_hypersphere_update_` for one stack of same-shaped matrices.

    ``stacked`` is ``(num_params, rows, columns)``; norms are taken per matrix, so
    this matches the per-parameter behaviour of the foreach version exactly while
    running as single batched kernels.
    """
    param_norms = torch.linalg.matrix_norm(stacked, keepdim=True)
    update_norms = torch.linalg.matrix_norm(updates, keepdim=True).clamp_min(eps)

    stacked.sub_(updates * (param_norms * learning_rate / update_norms))

    new_norms = torch.linalg.matrix_norm(stacked, keepdim=True).clamp_min(eps)
    stacked.mul_(param_norms / new_norms)


def _fusable(parameter: Tensor) -> bool:
    return parameter.device.type == "cuda" and parameter.dtype in (torch.float32, torch.bfloat16, torch.float16)


def adamw_init_state(entry: dict, parameter: Tensor, fused: bool | None) -> bool:
    """Create (or fix up after a load) one parameter's AdamW state; returns whether it is fused."""
    use_fused = fused is not False and _fusable(parameter)
    step_device = parameter.device if use_fused else torch.device("cpu")
    if not entry:
        entry["step"] = torch.zeros((), dtype=torch.float32, device=step_device)
        entry["exp_avg"] = torch.zeros_like(parameter)
        entry["exp_avg_sq"] = torch.zeros_like(parameter)
    elif not torch.is_tensor(entry["step"]) or entry["step"].device != step_device:
        # Older checkpoints store an int; load_state_dict leaves tensors on the CPU.
        entry["step"] = torch.as_tensor(local(entry["step"]), dtype=torch.float32).to(step_device)
    return use_fused


def adamw_group_step(state: dict, group: dict[str, Any], fused: bool | None) -> None:
    """AdamW over a whole group: ``torch._fused_adamw_`` on CUDA, foreach elsewhere.

    DTensor parameters are stepped through their local shards (AdamW is elementwise); their
    state stays DTensor so checkpoints see the parameter's placements.
    """
    params = [parameter for parameter in group["params"] if parameter.grad is not None]
    if not params:
        return
    if any(parameter.grad.is_sparse for parameter in params):
        raise RuntimeError("MuonAdamW does not support sparse gradients")
    buckets: defaultdict[tuple[Any, ...], list[Tensor]] = defaultdict(list)
    for parameter in params:
        use_fused = adamw_init_state(state[parameter], parameter, fused)
        buckets[(use_fused, parameter.device, parameter.dtype)].append(parameter)

    beta1, beta2 = group["betas"]
    learning_rate = float(group["lr"])
    weight_decay = float(group["weight_decay"])
    eps = float(group["eps"])
    for (use_fused, _, _), bucket in buckets.items():
        entries = [state[parameter] for parameter in bucket]
        weights = [local(parameter) for parameter in bucket]
        gradients = [local_grad(parameter) for parameter in bucket]
        exp_avgs = [local(entry["exp_avg"]) for entry in entries]
        exp_avg_sqs = [local(entry["exp_avg_sq"]) for entry in entries]
        steps = [entry["step"] for entry in entries]
        torch._foreach_add_(steps, 1)
        if use_fused:
            torch._fused_adamw_(
                weights, gradients, exp_avgs, exp_avg_sqs, [], steps,
                lr=learning_rate, beta1=beta1, beta2=beta2, weight_decay=weight_decay,
                eps=eps, amsgrad=False, maximize=False,
            )
            continue
        if weight_decay:
            torch._foreach_mul_(weights, 1.0 - learning_rate * weight_decay)
        torch._foreach_lerp_(exp_avgs, gradients, 1.0 - beta1)
        torch._foreach_lerp_(exp_avg_sqs, torch._foreach_mul(gradients, gradients), 1.0 - beta2)
        counts = [float(step) for step in steps]  # CPU tensors: no device sync
        denominators = torch._foreach_div(exp_avg_sqs, [1.0 - beta2**count for count in counts])
        torch._foreach_sqrt_(denominators)
        torch._foreach_add_(denominators, eps)
        torch._foreach_addcdiv_(
            weights, exp_avgs, denominators, [-learning_rate / (1.0 - beta1**count) for count in counts]
        )


def adamh_group_step(state: dict, group: dict[str, Any]) -> None:
    """AdamH: the Adam direction, applied as a constant-norm step (https://arxiv.org/abs/2603.28743)."""
    params = [parameter for parameter in group["params"] if parameter.grad is not None]
    if not params:
        return
    gradients = [parameter.grad for parameter in params]
    if any(gradient.is_sparse for gradient in gradients):
        raise RuntimeError("MuonAdamW does not support sparse gradients")

    entries = [state[parameter] for parameter in params]
    for parameter, entry in zip(params, entries, strict=True):
        if not entry:
            entry["step"] = torch.zeros((), dtype=torch.float32)
            entry["exp_avg"] = torch.zeros_like(parameter)
            entry["exp_avg_sq"] = torch.zeros_like(parameter)
        entry["step"] = torch.as_tensor(entry["step"], dtype=torch.float32, device="cpu") + 1

    beta1, beta2 = group["betas"]
    eps = float(group["eps"])
    exp_avgs = [entry["exp_avg"] for entry in entries]
    exp_avg_sqs = [entry["exp_avg_sq"] for entry in entries]

    torch._foreach_lerp_(exp_avgs, gradients, 1.0 - beta1)
    torch._foreach_lerp_(exp_avg_sqs, torch._foreach_mul(gradients, gradients), 1.0 - beta2)

    # Bias-corrected Adam direction: m_hat / (sqrt(v_hat) + eps).
    counts = [float(entry["step"]) for entry in entries]
    denominators = torch._foreach_sqrt(torch._foreach_div(exp_avg_sqs, [1.0 - beta2**c for c in counts]))
    torch._foreach_add_(denominators, eps)
    directions = torch._foreach_div(torch._foreach_div(exp_avgs, [1.0 - beta1**c for c in counts]), denominators)

    if len(params) == 1 and params[0].ndim == 3:
        _hypersphere_update_stacked_(params[0], directions[0], float(group["lr"]))
    else:
        _hypersphere_update_(params, directions, float(group["lr"]))
