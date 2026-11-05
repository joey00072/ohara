"""Top-k MoE with grouped expert matmuls and optional shared experts.

CUDA BF16 permutes tokens by expert and runs two grouped matmuls (fused gate/up, down;
see ohara.kernels.moe); other configurations use a per-expert reference loop. Routing uses FP32 logits and optional quantile balancing,
applied once per optimizer step. Every op has a static output shape, so the
layer compiles without graph breaks: expert counts use scatter-add instead of
bincount, and quantile samples leave the graph through a side-effecting op.

Shared experts follow DeepSeekMoE: https://arxiv.org/abs/2401.06066.
"""

from __future__ import annotations

import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DTensor

from ohara.kernels.fused import gather_rows, swiglu
from ohara.kernels.moe import _route_plan_sort, combine, topk
from ohara.modules.router import RouterLinear
from ohara.modules.quantile import update_bias, valid_tokens


def _grouped_mm_available() -> bool:
    return hasattr(torch, "_grouped_mm")


@torch.compiler.assume_constant_result
def _pre_hopper(index: int) -> bool:
    return torch.cuda.get_device_capability(index)[0] < 9


def count_experts(
    indices: torch.Tensor, num_experts: int, valid: torch.Tensor | None = None
) -> torch.Tensor:
    """bincount with a static output shape, so it traces without a graph break."""
    ones = torch.ones_like(indices) if valid is None else valid[:, None].expand_as(indices).long()
    return indices.new_zeros(num_experts).scatter_add_(0, indices.reshape(-1), ones.reshape(-1))


# Quantile samples grow by a different amount each micro-batch. Appending them to a
# module buffer inside a compiled graph would recompile every step, so the append
# runs as an opaque op the compiler keeps but does not trace. The module is found by
# its ``router_bias`` storage: a tensor input, so layers can share one compiled graph
# (a Python id would be a per-layer constant and recompile each layer).
_QB_MODULES = weakref.WeakSet()


@torch.library.custom_op("ohara::qb_append", mutates_args=())
def _qb_append(samples: torch.Tensor, valid: torch.Tensor | None, anchor: torch.Tensor) -> None:
    module = next(m for m in _QB_MODULES if m.router_bias.data_ptr() == anchor.data_ptr())
    samples = samples.float() if valid is None else samples[valid].float()
    module.qb_samples = torch.cat((module.qb_samples, samples), dim=0)


@_qb_append.register_fake
def _(samples, valid, anchor):
    return None


torch.fx.node.has_side_effect(torch.ops.ohara.qb_append.default)


class _GateUp(torch.autograd.Function):
    """``cat((w_gate, w_up), -1).to(dtype)`` whose backward hands each parameter a contiguous
    gradient: slices of the fused gradient make gradient accumulation take the strided path."""

    @staticmethod
    def forward(ctx, w_gate, w_up, dtype):
        ctx.dtypes = w_gate.dtype, w_up.dtype
        return torch.cat((w_gate, w_up), dim=-1).to(dtype)

    @staticmethod
    def backward(ctx, grad):
        gate, up = grad.chunk(2, dim=-1)
        return gate.to(ctx.dtypes[0]).contiguous(), up.to(ctx.dtypes[1]).contiguous(), None


def interleave_gate_up(w_gate: torch.Tensor, w_up: torch.Tensor) -> torch.Tensor:
    """(E, d, h) x 2 -> (E, d, 2h) with gate and up in alternating columns (the "w13" layout)."""
    return torch.stack((w_gate, w_up), -1).flatten(-2)


def split_gate_up(w13: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Contiguous (w_gate, w_up) from an interleaved (E, d, 2h) ``w13``."""
    return w13[..., 0::2].contiguous(), w13[..., 1::2].contiguous()


def convert_expert_layout(state_dict: dict, layout: str, prefix: str = "") -> dict:
    """Rewrite routed-expert keys under ``prefix`` in place to ``layout`` ("split" or "w13")."""
    gate, up, fused = prefix + "w_gate", prefix + "w_up", prefix + "w13"
    if layout == "w13" and gate in state_dict and up in state_dict and fused not in state_dict:
        state_dict[fused] = interleave_gate_up(state_dict.pop(gate), state_dict.pop(up))
    elif layout == "split" and fused in state_dict and gate not in state_dict:
        state_dict[gate], state_dict[up] = split_gate_up(state_dict.pop(fused))
    return state_dict


class GroupedMoE(nn.Module):
    """Top-k routed experts with optional always-on shared experts.

    Args:
        dim: Model width.
        hidden_dim: Width of each expert.
        num_experts: Number of routed experts.
        num_experts_per_tok: Number of routed experts selected per token.
        num_shared_experts: Number of shared experts.
        gate_fn: Router weighting function: sigmoid or softmax.
        normalize_weights: Normalize selected sigmoid weights for top-k > 1.
            Softmax always normalizes for top-k > 1. Top-1 keeps its probability.
        quantile_balancing: Update routing bias from per-step global quantiles.
        shared_exclusive: Remove the routed output's projection onto the shared
            output before adding them. Requires shared experts.
        expert_layout: "split" keeps ``w_gate`` / ``w_up`` (E, d, h) parameters; "w13" keeps
            one ``w13`` (E, d, 2h) with gate and up in alternating columns (column 2j is gate
            j, 2j+1 up j), the layout quack's grouped GEMMs read and write directly. In "w13",
            ``w_gate`` / ``w_up`` are strided views of it, and checkpoints of either layout load.
    """

    EXPERT_LAYOUTS = ("split", "w13")

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        num_experts: int = 256,
        num_experts_per_tok: int = 8,
        num_shared_experts: int = 1,
        gate_fn: str = "sigmoid",
        normalize_weights: bool = True,
        quantile_balancing: bool = True,
        shared_exclusive: bool = False,
        expert_layout: str = "split",
    ) -> None:
        super().__init__()
        if expert_layout not in self.EXPERT_LAYOUTS:
            raise ValueError("expert_layout must be split or w13")
        if not 1 <= num_experts_per_tok <= num_experts:
            raise ValueError("num_experts_per_tok must be in [1, num_experts]")
        if num_shared_experts < 0:
            raise ValueError("num_shared_experts cannot be negative")
        if gate_fn not in ("softmax", "sigmoid"):
            raise ValueError("gate_fn must be 'softmax' or 'sigmoid'")
        if quantile_balancing and num_experts_per_tok >= num_experts:
            raise ValueError(
                "quantile balancing reads the (k+1)-th logit as a threshold, so it "
                "needs num_experts_per_tok < num_experts"
            )

        self.dim = dim
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.num_shared_experts = num_shared_experts
        self.gate_fn = gate_fn
        self.normalize_weights = normalize_weights
        self.quantile_balancing = quantile_balancing
        if shared_exclusive and num_shared_experts == 0:
            raise ValueError("shared_exclusive needs at least one shared expert to reject against")
        self.shared_exclusive = shared_exclusive
        self.expert_layout = expert_layout

        # Routed experts, stacked. SwiGLU: down(silu(gate(x)) * up(x)).
        if expert_layout == "w13":
            self.w13 = nn.Parameter(torch.empty(num_experts, dim, 2 * hidden_dim))
        else:
            self.w_gate = nn.Parameter(torch.empty(num_experts, dim, hidden_dim))
            self.w_up = nn.Parameter(torch.empty(num_experts, dim, hidden_dim))
        self.w_down = nn.Parameter(torch.empty(num_experts, hidden_dim, dim))

        # Shared experts process every token as one dense projection.
        if num_shared_experts > 0:
            shared_hidden = hidden_dim * num_shared_experts
            self.shared_gate = nn.Linear(dim, shared_hidden, bias=False)
            self.shared_up = nn.Linear(dim, shared_hidden, bias=False)
            self.shared_down = nn.Linear(shared_hidden, dim, bias=False)

        self.router = RouterLinear(dim, num_experts, bias=False)

        # Checkpoint the solved bias; optimizer-step statistics are transient.
        self.register_buffer("router_bias", torch.zeros(num_experts))
        self.register_buffer("qb_samples", torch.empty(0, num_experts), persistent=False)
        self.register_buffer(
            "expert_counts", torch.zeros(num_experts, dtype=torch.long), persistent=False
        )
        self.reset_parameters()
        _QB_MODULES.add(self)

    def __setstate__(self, state):
        super().__setstate__(state)
        _QB_MODULES.add(self)

    # A registered parameter wins in "split"; in "w13" these are views, so reads, in-place
    # init and the reference paths work in both layouts (gradients reach w13 through them).
    def _gate_up(self, name: str, column: int) -> torch.Tensor:
        weight = self._parameters.get(name)
        if weight is None:
            fused = self._parameters.get("w13")
            if fused is None:  # AttributeError keeps hasattr() and register_parameter working
                raise AttributeError(name)
            weight = fused[..., column::2]
        return weight

    w_gate = property(lambda self: self._gate_up("w_gate", 0))
    w_up = property(lambda self: self._gate_up("w_up", 1))

    def expert_parameters(self) -> tuple[nn.Parameter, ...]:
        """The routed-expert stacks as registered: (w13, w_down) or (w_gate, w_up, w_down)."""
        if self.expert_layout == "w13":
            return self.w13, self.w_down
        return self.w_gate, self.w_up, self.w_down

    def _apply(self, fn, recurse: bool = True):
        """Move balancing state without applying reduced-precision casts to it."""
        fp32_buffers = {
            name: self._buffers[name].detach().clone()
            for name in ("router_bias", "qb_samples")
            if self._buffers.get(name) is not None
        }
        result = super()._apply(fn, recurse=recurse)
        for name, value in fp32_buffers.items():
            converted = self._buffers[name]
            self._buffers[name] = (
                converted.float()
                if value.is_meta
                else value.to(device=converted.device, dtype=torch.float32)
            )
        return result

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        key = prefix + "router_bias"
        if key in state_dict and state_dict[key].dtype != torch.float32:
            state_dict[key] = state_dict[key].float()
        convert_expert_layout(state_dict, self.expert_layout, prefix)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    # -- routing ---------------------------------------------------------

    def _route(self, flat_x: torch.Tensor):
        """Return (expert_indices, expert_weights, logits, alpha) for each token."""
        # fp32 for the router: quantile balancing works on quantiles of logit
        # differences, and in bf16 too many of those differences collide.
        logits = self.router(flat_x)

        alpha = None
        if self.quantile_balancing:
            # Take k+1; the extra one is not a routed expert, it is the threshold.
            # One-pass Triton top-k on CUDA (E <= 1024), torch.topk otherwise.
            values, top = topk(logits + self.router_bias, self.num_experts_per_tok + 1)
            alpha = values[:, -1:]
            expert_indices = top[:, : self.num_experts_per_tok]
        else:
            expert_indices = torch.topk(logits, self.num_experts_per_tok, dim=-1).indices

        # Weights come from the *unbiased* logits: the bias decides which experts
        # run, letting it through here would also change their outputs. This is
        # the router's only gradient path, since top-k itself is not differentiable.
        selected = logits.gather(-1, expert_indices)
        if self.gate_fn == "softmax":
            weights = (
                logits.softmax(dim=-1).gather(-1, expert_indices)
                if self.num_experts_per_tok == 1
                else selected.softmax(dim=-1)
            )
        else:
            weights = torch.sigmoid(selected)
            if self.normalize_weights and self.num_experts_per_tok > 1:
                weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        return expert_indices, weights, logits, alpha

    # -- dispatch --------------------------------------------------------

    def _dispatch_grouped(
        self, flat_x: torch.Tensor, expert_indices: torch.Tensor, expert_weights: torch.Tensor
    ) -> torch.Tensor:
        """Permute tokens by expert, run gate+up as one grouped GEMM and down as another, combine.

        The kernels are sync-free and their backward passes are gathers (ohara.kernels.moe).
        The FP32 -> BF16 weight cast (with the gate/up concat) fuses into one copy under compile.
        """
        if flat_x.is_cuda and _pre_hopper(flat_x.device.index or 0):
            # Before Hopper, _grouped_mm is a loop of one small GEMM per expert.
            return self._dispatch_padded(flat_x, expert_indices, expert_weights)
        # _grouped_mm has no AutocastCUDA registration. Pick the autocast dtype
        # explicitly or BF16-mixed training silently runs these GEMMs in FP32.
        dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else flat_x.dtype
        # The sort-based plan compiles into a radix sort: 1.3-1.9x faster than the per-expert
        # scan kernel at 32-256 experts (scripts/bench/bench_hybrid.py profile, GB300).
        plan = _route_plan_sort(expert_indices, self.num_experts)
        if self.expert_layout == "w13":  # [gate | up] for the SwiGLU kernel: one permuting copy
            w13 = self.w13.to(dtype).unflatten(-1, (-1, 2)).transpose(-1, -2).flatten(-2)
        else:
            w13 = _GateUp.apply(self.w_gate, self.w_up, dtype)
        h13 = torch._grouped_mm(gather_rows(flat_x.to(dtype), plan.source, plan.position), w13, offs=plan.offsets)
        rows = torch._grouped_mm(swiglu(h13), self.w_down.to(dtype), offs=plan.offsets)
        # Each token sums its k weighted expert rows in FP32. Dropless: every row is referenced,
        # so the backward need not zero unreferenced rows.
        return combine(rows, expert_weights, plan.position, exact=True).to(flat_x.dtype)

    def _dispatch_padded(
        self, flat_x: torch.Tensor, expert_indices: torch.Tensor, expert_weights: torch.Tensor
    ) -> torch.Tensor:
        """Run every expert in three batched matmuls over slots padded to the busiest expert.

        Exact, not capacity-dropping: padding rows are zero, so they produce zero
        output and zero weight gradient. The waste is the busiest expert's excess
        over the mean, which balanced routing keeps small.
        """
        flat_indices = expert_indices.reshape(-1)
        order = torch.argsort(flat_indices, stable=True)
        rows = order // self.num_experts_per_tok
        experts = flat_indices[order]
        counts = torch.bincount(flat_indices, minlength=self.num_experts)
        slots = torch.arange(order.numel(), device=flat_x.device) - (counts.cumsum(0) - counts)[experts]
        compute_dtype = (
            torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else flat_x.dtype
        )
        x = flat_x.new_zeros((self.num_experts, int(counts.max()), self.dim), dtype=compute_dtype)
        x[experts, slots] = flat_x[rows].to(compute_dtype)
        gate = torch.bmm(x, self.w_gate.to(compute_dtype))
        up = torch.bmm(x, self.w_up.to(compute_dtype))
        y = torch.bmm(F.silu(gate) * up, self.w_down.to(compute_dtype))[experts, slots]
        y = y * expert_weights.reshape(-1)[order].unsqueeze(-1).to(y.dtype)
        out = torch.zeros_like(flat_x)
        out.index_add_(0, rows, y.to(out.dtype))
        return out

    def _dispatch_reference(
        self, flat_x: torch.Tensor, expert_indices: torch.Tensor, expert_weights: torch.Tensor
    ) -> torch.Tensor:
        """Readable per-expert loop. Used on CPU and as the correctness oracle."""
        out = torch.zeros_like(flat_x)
        flat_indices = expert_indices.reshape(-1)
        flat_weights = expert_weights.reshape(-1)
        rows = torch.arange(flat_indices.numel(), device=flat_x.device) // self.num_experts_per_tok
        for expert in range(self.num_experts):
            mask = flat_indices == expert
            if not bool(mask.any()):
                continue
            token_rows = rows[mask]
            xe = flat_x[token_rows]
            hidden = F.silu(xe @ self.w_gate[expert]) * (xe @ self.w_up[expert])
            ye = (hidden @ self.w_down[expert]) * flat_weights[mask].unsqueeze(-1).to(xe.dtype)
            out.index_add_(0, token_rows, ye.to(out.dtype))
        return out

    def _shared(self, x: torch.Tensor) -> torch.Tensor:
        if isinstance(self.shared_gate.weight, DTensor):
            # Tensor parallel: each column-parallel module returns its local shard of gate / up.
            h13 = torch.cat((self.shared_gate(x), self.shared_up(x)), dim=-1)
        else:
            # One GEMM for gate and up: x is read once and backward has one input-gradient GEMM.
            h13 = F.linear(x, torch.cat((self.shared_gate.weight, self.shared_up.weight)))
        return self.shared_down(swiglu(h13.reshape(-1, h13.size(-1))).view(*x.shape[:-1], -1))

    @staticmethod
    def _reject(target: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
        """Remove the component of target along basis, per token, in FP32.

        A zero basis leaves target unchanged, including at zero-initialized startup.
        """
        unit = F.normalize(basis.float(), dim=-1)
        projection = (target.float() * unit).sum(dim=-1, keepdim=True) * unit
        return (target.float() - projection).to(target.dtype)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        valid = valid_tokens(x, padding_mask)
        batch, seq_len, dim = x.shape
        flat_x = x.reshape(batch * seq_len, dim)

        expert_indices, expert_weights, logits, alpha = self._route(flat_x)

        compute_dtype = (
            torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else flat_x.dtype
        )
        # CUDA grouped GEMMs require bf16 and 16-byte aligned row strides.
        # Other configurations remain valid through the reference dispatcher.
        use_grouped = (
            flat_x.is_cuda
            and _grouped_mm_available()
            and compute_dtype == torch.bfloat16
            and self.dim % 8 == 0
            and self.hidden_dim % 8 == 0
        )
        dispatch = self._dispatch_grouped if use_grouped else self._dispatch_reference
        out = dispatch(flat_x, expert_indices, expert_weights.to(flat_x.dtype))

        if self.num_shared_experts > 0:
            shared = self._shared(flat_x)
            if self.shared_exclusive:
                out = self._reject(out, shared)
            out = out + shared

        if self.training:
            if self.quantile_balancing:
                self._accumulate_qb(logits.detach(), alpha.detach(), valid)
            self.expert_counts += count_experts(expert_indices.detach(), self.num_experts, valid)
        return out.view(batch, seq_len, dim)

    # -- balancing -------------------------------------------------------

    @torch.no_grad()
    def _accumulate_qb(
        self, logits: torch.Tensor, alpha: torch.Tensor, valid: torch.Tensor | None = None
    ) -> None:
        torch.ops.ohara.qb_append((logits - alpha).detach(), valid, self.router_bias)

    @torch.no_grad()
    def reset_qb_stats(self) -> None:
        self.qb_samples = self.qb_samples.new_empty((0, self.num_experts))

    @torch.no_grad()
    def apply_qb_update(self, process_group=None) -> None:
        """Solve over all valid tokens once per optimizer step."""
        update_bias(self, process_group)

    @torch.no_grad()
    def expert_load(self, reset: bool = True) -> torch.Tensor:
        counts = self.expert_counts.clone()
        if reset:
            self.expert_counts.zero_()
        return counts

    # -- init ------------------------------------------------------------

    @torch.no_grad()
    def reset_parameters(self, init_std: float | None = None) -> None:
        bound = (3.0**0.5) * (init_std if init_std else self.dim**-0.5)
        # Match the dense init: inputs uniform, output projection zero, so a fresh
        # expert starts as a no-op on the residual stream.
        for weight in self.expert_parameters()[:-1]:  # gate and up: i.i.d. uniform in either layout
            nn.init.uniform_(weight, -0.4 * bound, 0.4 * bound)
        nn.init.zeros_(self.w_down)
        if self.num_shared_experts > 0:
            nn.init.uniform_(self.shared_gate.weight, -0.4 * bound, 0.4 * bound)
            nn.init.uniform_(self.shared_up.weight, -0.4 * bound, 0.4 * bound)
            nn.init.zeros_(self.shared_down.weight)
        nn.init.normal_(self.router.weight, mean=0.0, std=self.dim**-0.5)
        self.router_bias.zero_()
