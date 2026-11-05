"""Named precision recipes, applied to a built model from outside: ``apply_recipe(model, name)``.

A recipe only changes how chosen GEMMs compute. Parameters keep their objects, names, dtypes
and optimizer roles; each call casts its operands to BF16 and quantizes them on the fly, so
the FP32 masters, Muon and checkpoints are untouched. Routers, embeddings, n-gram tables,
norms, mixers, gates and low-rank side projections are never converted. The LM head is not
converted either: ``Recipe.head`` sets ``lm_head.ce_precision``, which the model passes to its
fused linear cross-entropy (``kernels.cross_entropy``).

Composition: call it after the model is built and before parallelizing or compiling it.
- FSDP2 all-gathers the BF16 weights and the forward quantizes the gathered weight
  (quantize after all-gather; the all-gather itself stays BF16).
- TP: ``QuantLinear`` is an ``nn.Linear`` subclass, so ``parallelize_module`` styles apply;
  with a DTensor weight it runs the local GEMM and returns the DTensor that ``F.linear``
  would (Shard(0) weight -> Shard(-1) output, Shard(1) -> Partial).
- EP: the expert overrides live on the instance (``_dispatch_grouped`` for the dense path,
  ``_local`` for ``ExpertParallelExperts``), so they survive ``shard_experts``.

Formats: "bf16"; "fp8" (tensorwise, E4M3 fwd / E5M2 grads); "fp8_rowwise"; "mxfp8"
(1x32 E8M0 blocks); "nvfp4". A GEMM a format cannot run falls back nvfp4 -> mxfp8 -> bf16
(for example the expert down projection at width 448 runs BF16 under every format).
"""

from __future__ import annotations

import math
import re
import types
from dataclasses import dataclass, fields

import torch
import torch.nn.functional as F
from torch import nn

from ohara.quantization import cache, fp4, fp8

FORMATS = ("bf16", "fp8", "fp8_rowwise", "mxfp8", "nvfp4")
GROUP_ALIGN = {"bf16": 1, "mxfp8": 128, "nvfp4": 128}  # rows per expert group (torchao)
ATTENTION = ("q", "gate", "q_gate", "output", "local_gate")
ATTENTION_KV = ("kv", "local_kv")
HEAD_PRECISIONS = ("bf16", "fp8", "fp8_hp_wgrad", "fp8_fwd", "fp8_dgrad")  # kernels.cross_entropy.PRECISIONS


@dataclass(frozen=True)
class Recipe:
    """Format per GEMM group; ``keep_first`` / ``keep_last`` layers stay BF16 throughout."""

    experts: str = "bf16"  # routed experts (grouped GEMMs)
    shared: str = "bf16"  # shared expert
    attention: str = "bf16"  # q, gate, output (and the gated local branch if present)
    attention_kv: str = "bf16"  # k/v projections (1-2 KV heads: N = 256-512, too small to gain)
    wgrad_hp: bool = False  # FP8/MXFP8: weight gradients in BF16
    # Weights quantized once per optimizer step (``cache``), BF16 weight gradients; fp8/mxfp8 dense
    # linears and the fused MXFP8 experts (``kernels.moe_fp8``).
    cache: bool = False
    keep_first: int = 0
    keep_last: float = 0.0  # fraction of the final layers, rounded; MTP counts as last
    head: str = "bf16"  # LM head + loss: a kernels.cross_entropy precision (HEAD_PRECISIONS)

    def __post_init__(self):
        for f in fields(self):
            value = getattr(self, f.name)
            allowed = HEAD_PRECISIONS if f.name == "head" else FORMATS
            if isinstance(value, str) and value not in allowed:
                raise ValueError(f"{f.name}: unknown format {value!r}")


RECIPES = {
    "bf16": Recipe(),
    "fp8_dense": Recipe(attention="fp8", shared="fp8"),
    "fp8_rowwise_dense": Recipe(attention="fp8_rowwise", shared="fp8_rowwise"),
    "mxfp8_dense": Recipe(attention="mxfp8", shared="mxfp8"),
    # The run default if it passes the gates: only q / gate / output, the GEMMs MXFP8 speeds up.
    "mxfp8_attention": Recipe(attention="mxfp8"),
    # torchtitan's MXFP8 (RCEIL scales, MXFP8 weight gradients) for the expert grouped GEMMs, and
    # for every dense projection as well.
    "mxfp8_experts": Recipe(experts="mxfp8"),
    "mxfp8": Recipe(experts="mxfp8", shared="mxfp8", attention="mxfp8"),
    "mxfp8_hp_wgrad": Recipe(experts="mxfp8", shared="mxfp8", attention="mxfp8", wgrad_hp=True),
    # NVIDIA's NVFP4 recipe: attention stays high precision, and the last ~15% of layers.
    "nvfp4_experts": Recipe(experts="nvfp4", keep_last=0.15),
    "nvfp4": Recipe(experts="nvfp4", shared="nvfp4", keep_last=0.15),
    # FP8 tensorwise LM head inside the fused linear cross-entropy (docs/pretrain/fp8_head.md).
    "fp8_head": Recipe(head="fp8"),
    # W20: weights quantized once per optimizer step, quantization fused into producers, BF16 wgrad.
    "fp8_moe": Recipe(experts="mxfp8", cache=True),
    "fp8_attention": Recipe(attention="fp8", cache=True),
    "mxfp8_attention_cached": Recipe(attention="mxfp8", cache=True),
    "fp8_moe_attention": Recipe(experts="mxfp8", attention="fp8", cache=True),
    "fp8": Recipe(experts="mxfp8", attention="mxfp8", cache=True),
}


def fits(fmt: str, k: int, n: int, grouped: bool = False) -> bool:
    """Whether a (.., k) x (k, n) GEMM can run in ``fmt`` (forward and backward contract k and n)."""
    if fmt == "bf16":
        return True
    if fmt == "fp8":
        return not grouped and k % 16 == 0 and n % 16 == 0
    if fmt == "fp8_rowwise":
        # torchao's grouped FP8 rowwise GEMM dies with a launch failure on SM100 (torch 2.15).
        return not grouped and k % 16 == 0 and n % 16 == 0
    if fmt == "mxfp8" and not grouped:
        return k % fp8.MX_BLOCK == 0 and n % fp8.MX_BLOCK == 0
    return k % 128 == 0 and n % 128 == 0  # torchao's grouped MXFP8 and every NVFP4 kernel


def resolve(fmt: str, k: int, n: int, grouped: bool = False) -> str:
    if fits(fmt, k, n, grouped):
        return fmt
    return resolve("mxfp8", k, n, grouped) if fmt == "nvfp4" else "bf16"


def linear(x, weight, fmt, wgrad_hp=False):
    """``x @ weight.T`` with weight (out, in) computed in ``fmt``.

    The result has the dtype ``F.linear`` would give: the autocast dtype, else ``x.dtype``.
    """
    device = x.device.type
    dtype = torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else x.dtype
    if fmt == "bf16":
        with torch.autocast(device, enabled=False):
            y = F.linear(x.to(torch.bfloat16), weight.to(torch.bfloat16))
    elif fmt == "nvfp4":
        y = fp4.linear(x, weight)
    else:
        y = fp8.linear(x, weight, "tensorwise" if fmt == "fp8" else fmt.removeprefix("fp8_"), wgrad_hp)
    return y.to(dtype)


def grouped_mm(x, weight, offsets, fmt, wgrad_hp=False):
    """Grouped ``x[g] @ weight[e]`` for weight (E, K, N); rows of expert e end at offsets[e].

    Off CUDA every format runs as a BF16 loop (no grouped kernels or their backward there).
    """
    with torch.autocast(x.device.type, enabled=False):
        x = x.to(torch.bfloat16)
        if not x.is_cuda:
            starts = F.pad(offsets[:-1], (1, 0)).tolist()
            return torch.cat([x[a:b] @ w.to(torch.bfloat16) for a, b, w in zip(starts, offsets.tolist(), weight)])
        if fmt == "mxfp8":
            return fp8.grouped_mm(x, weight, offsets, wgrad_hp)
        if fmt == "nvfp4":
            return fp4.grouped_mm(x, weight, offsets)
        return torch._grouped_mm(x, weight.to(torch.bfloat16), offs=offsets)


class QuantLinear(nn.Linear):
    """An nn.Linear whose GEMMs run in ``self.fmt``; same parameters and state dict."""

    fmt = "bf16"
    wgrad_hp = False

    def _linear(self, x, weight):
        if cache.cached(self):
            if self.fp8_weights is None:  # no hook ran yet (a bare module call)
                cache.refresh(self)
            dtype = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
            return fp8.cached_linear(x, weight, self.fp8_weights, self.fmt).to(dtype)
        return linear(x, weight, self.fmt, self.wgrad_hp)

    def forward(self, x):
        weight = self.weight
        if isinstance(weight, torch.distributed.tensor.DTensor):
            return self._forward_dtensor(x, weight)
        y = self._linear(x, weight)
        return y if self.bias is None else y + self.bias.to(y.dtype)

    def _forward_dtensor(self, x, weight):
        from torch.distributed.tensor import DTensor, Partial, Replicate, Shard

        if self.bias is not None or len(weight.placements) != 1:
            raise NotImplementedError("QuantLinear supports bias-free 1D tensor parallelism")
        local = x.to_local() if isinstance(x, DTensor) else x
        y = self._linear(local, weight.to_local())
        placement = {Shard(0): Shard(y.dim() - 1), Shard(1): Partial()}.get(weight.placements[0], Replicate())
        return DTensor.from_local(y, weight.device_mesh, (placement,), run_check=False)


class _PaddedPermute(torch.autograd.Function):
    """Rows ``x[source]`` with ``source == len(x)`` reading a zero row; backward gathers each
    token's k rows (``position``), deterministic and atomic-free like ``kernels.moe.permute``."""

    @staticmethod
    def forward(ctx, x, source, position):
        ctx.save_for_backward(position)
        return F.pad(x, (0, 0, 0, 1)).index_select(0, source)

    @staticmethod
    def backward(ctx, grad):
        from ohara.kernels.moe import _gather_sum

        (position,) = ctx.saved_tensors
        return _gather_sum(grad.contiguous(), position), None, None


def _experts(module, x, indices, weights):
    """Routed-expert output ``sum_j weights[t, j] * ffn_{indices[t, j]}(x[t])`` with quantized GEMMs.

    ohara.kernels.moe's sync-free route plan, re-laid out so each expert's rows start on a
    multiple of the block size its formats need (torchao asserts 128) inside a buffer of static
    size; every expert gets at least one block (torchao mis-handles empty groups). Padding rows
    read a zero row, are never combined, and so add nothing to any gradient.
    """
    from ohara.kernels.moe import combine, route_plan, swiglu

    fc1, fc2 = module.quant_formats
    align = max(GROUP_ALIGN[fc1], GROUP_ALIGN[fc2])
    experts = module.w_gate.shape[0]
    tokens, k = indices.shape
    plan = route_plan(indices, experts)
    padded = ((plan.counts + align - 1) // align).clamp_min(1) * align
    ends = padded.cumsum(0)
    shift = ends - padded - (plan.offsets.long() - plan.counts)  # padded start minus packed start
    position = plan.position + shift[indices]
    capacity = -(-(tokens * k + experts * align) // 128) * 128
    offsets = ends.to(torch.int32)
    offsets[-1] = capacity
    pairs = torch.arange(tokens * k, device=x.device) // k
    source = pairs.new_full((capacity,), tokens).index_put((position.reshape(-1),), pairs)
    rows = _PaddedPermute.apply(x.to(torch.bfloat16), source, position)
    # One BF16 copy of [gate | up], already in the column-major layout the kernels want.
    w13 = torch.cat((module.w_gate.mT, module.w_up.mT), -2).to(torch.bfloat16).mT
    h = swiglu(grouped_mm(rows, w13, offsets, fc1, module.quant_wgrad_hp), offsets)
    y = grouped_mm(h, module.w_down, offsets, fc2, module.quant_wgrad_hp)
    return combine(y, weights, position, out_dtype=torch.float32)


def _experts_fp8(module, x, indices, weights):
    from ohara.kernels.moe_fp8 import routed_experts_fp8

    if module.fp8_weights is None:
        cache.refresh(module)
    return routed_experts_fp8(x, indices, weights, module.w_gate, module.w_up, module.w_down, module.fp8_weights)


def dispatch(module, flat_x, expert_indices, expert_weights):
    """Drop-in for ``GroupedMoE._dispatch_grouped`` (one row per token, k routes each)."""
    if cache.cached(module):
        return _experts_fp8(module, flat_x, expert_indices, expert_weights).to(flat_x.dtype)
    return _experts(module, flat_x, expert_indices, expert_weights).to(flat_x.dtype)


def local_experts(module, tokens, expert_ids, weights):
    """Drop-in for ``ExpertParallelExperts._local`` (one received row per route)."""
    run = _experts_fp8 if cache.cached(module) else _experts
    return run(module, tokens, expert_ids[:, None], weights.reshape(-1, 1)).to(tokens.dtype)


def _convert_linear(module, fmt, wgrad_hp, cached=False):
    if type(module) not in (nn.Linear, QuantLinear):
        return None
    fmt = resolve(fmt, module.in_features, module.out_features)
    module.__class__ = nn.Linear if fmt == "bf16" else QuantLinear
    module.fmt, module.wgrad_hp = fmt, wgrad_hp
    cache.unregister(module)
    if cached and fmt in fp8.CACHED:
        cache.register(module, lambda m=module: (m.weight,), lambda w, f=fmt: fp8.quantize_weight(w, f))
        return fmt + "_cached"
    return fmt


def _convert_experts(module, fmt, wgrad_hp, cached=False):
    from ohara.kernels.moe_fp8 import quantize_weights

    dim, hidden = module.w_gate.shape[-2:]
    cache.unregister(module)
    if cached and fmt == "mxfp8" and dim % 32 == 0:
        # Fused path: MXFP8 gate/up forward and down input gradient, the rest BF16 (kernels.moe_fp8).
        module.quant_formats, module.quant_wgrad_hp = ("mxfp8", "bf16"), True
        cache.register(module, lambda m=module: (m.w_gate, m.w_up, m.w_down), quantize_weights)
        for name in ("_dispatch_grouped", "_local"):
            vars(module).pop(name, None)
        module._dispatch_grouped = types.MethodType(dispatch, module)
        module._local = types.MethodType(local_experts, module)
        return "mxfp8_fused"
    formats = (resolve(fmt, dim, 2 * hidden, grouped=True), resolve(fmt, hidden, dim, grouped=True))
    module.quant_formats, module.quant_wgrad_hp = formats, wgrad_hp
    for name in ("_dispatch_grouped", "_local"):
        vars(module).pop(name, None)
    if formats != ("bf16", "bf16"):
        module._dispatch_grouped = types.MethodType(dispatch, module)
        module._local = types.MethodType(local_experts, module)
    return "/".join(formats)


def apply_recipe(model: nn.Module, recipe: str | Recipe) -> dict[str, str]:
    """Convert the GEMMs of ``model`` per ``recipe`` (a name in RECIPES or a Recipe).

    Returns {module name: format}. Re-applying replaces the previous recipe. Works on any model
    whose MoE blocks expose ``w_gate/w_up/w_down`` (GroupedMoE) and whose attention projections
    are children named q/gate/q_gate/output/local_gate/kv/local_kv of a module named
    ``attention``; layer indices come from ``layers.<i>.`` in module names.
    """
    recipe = RECIPES[recipe] if isinstance(recipe, str) else recipe
    head = getattr(model, "lm_head", None)
    if isinstance(head, nn.Linear):
        # Read by the model's fused loss: linear_cross_entropy(..., precision=lm_head.ce_precision).
        head.ce_precision = recipe.head
    depth = len(getattr(model, "layers", ()))
    keep_last = round(recipe.keep_last * depth)
    plan = {}
    for name, module in model.named_modules():
        match = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
        index = int(match.group(1)) if match else depth  # outside the stack (MTP): treated as last
        keep = index < recipe.keep_first or (keep_last > 0 and index >= depth - keep_last)
        parent, _, leaf = name.rpartition(".")
        if all(hasattr(module, w) for w in ("w_gate", "w_up", "w_down")):
            fmt = _convert_experts(module, "bf16" if keep else recipe.experts, recipe.wgrad_hp, recipe.cache)
        elif leaf.startswith("shared_") and leaf != "shared_output_gate":
            fmt = _convert_linear(module, "bf16" if keep else recipe.shared, recipe.wgrad_hp, recipe.cache)
        elif parent.rpartition(".")[2] == "attention" and leaf in ATTENTION + ATTENTION_KV:
            fmt = recipe.attention_kv if leaf in ATTENTION_KV else recipe.attention
            fmt = _convert_linear(module, "bf16" if keep else fmt, recipe.wgrad_hp, recipe.cache)
        else:
            continue
        if fmt is not None:
            plan[name] = fmt
    if isinstance(head, nn.Linear) and recipe.head != "bf16":
        plan["lm_head"] = recipe.head
    cache.install(model)
    return plan


def set_head_precision(model: nn.Module, precision: str) -> None:
    """Switch the LM head's fused-loss precision mid-run, e.g. FP8 -> BF16 at the start of the LR
    decay (the FP8 head passes the loss gate only with a BF16 finish; docs/pretrain/fp8_head.md)."""
    if precision not in HEAD_PRECISIONS:
        raise ValueError(f"head precision must be one of {HEAD_PRECISIONS}, got {precision!r}")
    model.lm_head.ce_precision = precision


def summarize(plan: dict[str, str]) -> dict[str, int]:
    """Count GEMM groups per format, e.g. {'mxfp8/bf16': 24, 'bf16': 112}."""
    counts = {}
    for fmt in plan.values():
        counts[fmt] = counts.get(fmt, 0) + 1
    return counts


def sqnr(reference: torch.Tensor, approx: torch.Tensor) -> float:
    """Signal-to-quantization-noise ratio in dB."""
    reference, approx = reference.detach().float(), approx.detach().float()
    noise = (reference - approx).square().mean()
    return float(10 * math.log10(reference.square().mean() / noise)) if noise > 0 else float("inf")
