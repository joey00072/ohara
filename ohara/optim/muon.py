"""MuonAdamW: Muon (NorMuon, Polar Express, cautious decay) for matrices, AdamW for the rest."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor, optim

from . import distributed_muon as dm
from .adamw import _hypersphere_update_stacked_, adamh_group_step, adamw_group_step, adamw_init_state

# Five-step Polar Express coefficients used by nanochat. The iteration produces
# an efficient approximation to the polar factor of each Muon update.
POLAR_EXPRESS_COEFFICIENTS = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)

# Eight-step schedule. Qwen3.8 runs 8 Newton-Schulz steps with the Polar Express schedule
# (https://arxiv.org/abs/2608.30320, "minimax-optimal for a given step budget") but does not
# print the coefficients. These come from the Polar Express reference generator
# (Amsel et al., https://arxiv.org/abs/2505.16932; github.com/NoahAmsel/PolarExpress)
# with the settings that reproduce the five-step table above:
# optimal_composition(l=1e-3, num_iters=8, degree=5, safety_factor_eps=2e-2, cushion=0.02).
POLAR_EXPRESS_COEFFICIENTS_8 = (
    (8.156554524902461, -22.483292925577953, 15.878769915207457),
    (4.042929935166734, -2.8089174659087113, 0.500017845105131),
    (3.891667802292659, -2.772484153217684, 0.506064817850339),
    (3.2857536577556523, -2.3681294933425354, 0.4644902423300304),
    (2.3005307116270974, -1.6111665557258406, 0.38333744275452725),
    (1.8631210546382593, -1.2042160621002729, 0.3421879560523382),
    (1.8382572152231658, -1.177926328950729, 0.33965130386227493),
    (1.8750000355004957, -1.2500000699461837, 0.3750000344456879),
)
MAX_NS_STEPS = len(POLAR_EXPRESS_COEFFICIENTS_8)


def polar_express_coefficients(steps: int) -> tuple[tuple[float, float, float], ...]:
    """The schedule for a step budget: the five-step table for 1-5, the eight-step one for 6-8."""
    if not 1 <= steps <= MAX_NS_STEPS:
        raise ValueError(f"ns_steps must be between 1 and {MAX_NS_STEPS}")
    table = POLAR_EXPRESS_COEFFICIENTS if steps <= len(POLAR_EXPRESS_COEFFICIENTS) else POLAR_EXPRESS_COEFFICIENTS_8
    return table[:steps]


def ns_dtype(tensor: Tensor) -> torch.dtype:
    # BF16 is fast and numerically safe for this iteration on CUDA. FP16 is not:
    # its exponent range is too small. Keep CPU execution in FP32 for portability.
    return torch.bfloat16 if tensor.device.type == "cuda" and tensor.dtype != torch.float64 else torch.float32


def _polynomial(g: Tensor, g2: Tensor, scale: Tensor, a, b, c) -> Tensor:
    """``(a I + b G s² + c G² s⁴) s`` per matrix, in one fused kernel when compiled."""
    s2 = scale * scale
    p = (g2.float() * (c * s2 * s2) + g.float() * (b * s2)) * scale
    eye = torch.eye(g.size(-1), device=g.device, dtype=torch.bool)
    return torch.where(eye, p + a * scale, p).to(g.dtype)


_compiled_polynomial: Callable | None = None


def polar_express(matrix: Tensor, steps: int, block_rows: int = 0, *, compiled: bool = False) -> Tensor:
    """Orthogonalize every matrix of a ``(..., rows, columns)`` stack (each ``block_rows``-row
    block on its own when given) with the Polar Express iteration.

    Works on the side with the small Gram matrix (``X Xᵀ`` for wide, ``Xᵀ X`` for tall
    blocks), so nothing is transposed. Each step forms ``P = a I + b G + c G²`` and takes
    ``X <- P X`` with a plain ``bmm``, so ``X`` is never copied into a ``baddbmm``
    accumulator. The Frobenius norm comes from the trace of the first Gram matrix and is
    folded into the first ``P``, so the input is never normalized elementwise.
    ``compiled=True`` builds each ``P`` in one fused kernel.
    """
    global _compiled_polynomial
    shape = matrix.shape
    columns = shape[-1]
    rows = block_rows or shape[-2]
    x = matrix.reshape(-1, rows, columns).to(ns_dtype(matrix))
    if x.size(0) == 0:
        return x.reshape(shape)
    if compiled and _compiled_polynomial is None:
        _compiled_polynomial = torch.compile(_polynomial, fullgraph=True, dynamic=False)
    tall = rows > columns
    one = None
    for index, (a, b, c) in enumerate(polar_express_coefficients(steps)):
        g = x.mT @ x if tall else x @ x.mT
        if index == 0:
            # ||X||_F^2 = trace(G); same safety margin as nanochat's X / (1.01 ||X|| + 1e-6).
            trace = g.diagonal(dim1=-2, dim2=-1).float().sum(-1, keepdim=True).unsqueeze(-1)
            scale = trace.clamp_min(0).sqrt().mul(1.01).add(1e-6).reciprocal()
        if compiled:
            if index == 1:
                one = torch.ones_like(scale)
            # Coefficients as 0-dim CPU tensors: one graph per shape, not per coefficient.
            a, b, c = (torch.tensor(value, dtype=torch.float32) for value in (a, b, c))
            p = _compiled_polynomial(g, g @ g, scale if index == 0 else one, a, b, c)
        elif index == 0:
            p = _polynomial(g, g @ g, scale, a, b, c)
        else:
            p = torch.baddbmm(g, g, g, beta=b, alpha=c)
            p.diagonal(dim1=-2, dim2=-1).add_(a)
        x = x @ p if tall else p @ x
    return x.reshape(shape)


def _polar_express_reference(matrix: Tensor, steps: int) -> Tensor:
    """The textbook form (normalize, transpose tall matrices); kept for tests."""
    x = matrix.to(ns_dtype(matrix))
    tall = matrix.size(-2) > matrix.size(-1)
    if tall:
        x = x.mT
    norm = torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True, dtype=torch.float32)
    x = x / (norm * 1.01 + 1e-6).to(x.dtype)
    for a, b, c in polar_express_coefficients(steps):
        gram = x @ x.mT
        x = torch.baddbmm(x, torch.baddbmm(gram, gram, gram, beta=b, alpha=c), x, beta=a)
    return x.mT if tall else x


def muon_momentum_(buffer: Tensor, gradient: Tensor, momentum, out: Tensor) -> None:
    """Update the momentum buffer in place and write the Nesterov update into ``out``."""
    buffer.lerp_(gradient.to(buffer.dtype), 1 - momentum)
    out.copy_(gradient.lerp(buffer.to(gradient.dtype), momentum))


def normuon_scale_(second: Tensor, variance: Tensor, beta2, size: int) -> Tensor:
    """NorMuon: update the second moment in place; return the per-row (or column) scale.

    ``variance`` is the mean square of the orthogonalized update along its reduced
    dimension (of length ``size``); the scale keeps each matrix's Frobenius norm.
    """
    original = (variance.sum(dim=(-2, -1), keepdim=True) * size).sqrt()
    second.lerp_(variance.to(second.dtype), 1 - beta2)
    inverse = second.clamp_min(1e-10).rsqrt()
    scaled = ((variance * size) * inverse.float().square()).sum(dim=(-2, -1), keepdim=True).sqrt()
    return inverse * (original / scaled.clamp_min(1e-10))


def muon_apply_(parameters: Tensor, update: Tensor, scale: Tensor, rate, decay) -> None:
    """Scaled update plus cautious weight decay (decay only where update and weight agree)."""
    update = (update * scale.to(update.dtype)).to(parameters.dtype)
    decay_mask = (update * parameters) >= 0
    parameters.sub_(rate * update + decay * parameters * decay_mask)


def normuon_step_(parameters: Tensor, update: Tensor, second: Tensor, dim: int, beta2, rate, decay) -> None:
    """Whole-matrix NorMuon + cautious decay on ``(n, rows, columns)`` blocks."""
    variance = update.float().square().mean(dim=dim, keepdim=True)
    muon_apply_(parameters, update, normuon_scale_(second, variance, beta2, update.size(dim)), rate, decay)


def _blocks(tensor: Tensor, k: int) -> Tensor:
    """(k*n, rows, columns) block layout -> (n, rows, columns, k): the interleaved parameter's view."""
    return tensor.view(tensor.size(0) // k, k, *tensor.shape[-2:]).permute(0, 2, 3, 1)


def normuon_interleaved_step_(parameters: Tensor, update: Tensor, second: Tensor, dim: int, k: int, beta2, rate,
                              decay) -> None:
    """``normuon_step_`` for ``(n, rows, k*columns)`` stacks holding k matrices in alternating
    columns (MoE ``w13``); ``update`` and ``second`` are in the ``(k*n, ...)`` block layout."""
    variance = update.float().square().mean(dim=dim, keepdim=True)
    scale = normuon_scale_(second, variance, beta2, update.size(dim))
    # One transposing copy puts the update in the parameter's layout; the apply then reads
    # contiguous tensors (scale is per row or column, small).
    muon_apply_(parameters.unflatten(-1, (update.size(-1), k)), _blocks(update, k).contiguous(), _blocks(scale, k),
                rate, decay)


def _reduce_dim(rows: int, columns: int) -> int:
    return -1 if rows >= columns else -2


@dataclass
class _MuonWork:
    """A Muon group between momentum and the parameter update."""

    group: dict[str, Any]
    params: list[Tensor]  # parameters with a gradient
    active: list[int]  # their indices in the group
    pre_stacked: bool
    rows: int  # global rows of one parameter matrix
    columns: int  # of one matrix: an interleaved stack's last dimension is ``interleave * columns``
    block: int  # rows per orthogonalized block (``rows`` unless per-head)
    momentum: list[Tensor]  # local momentum views of the active parameters
    second: Tensor | None  # second moment of every group matrix, block layout
    mesh: Any = None  # set for matrix-sharded DTensor groups
    placements: tuple = ()
    path: tuple = ("local",)
    update: Tensor | None = None  # momentum output; replaced by the orthogonalized update
    statistic: Tensor | None = None  # sharded path: NorMuon variance from the owners
    extra: dict[str, Any] = field(default_factory=dict)
    interleave: int = 1  # matrices per stacked entry, in alternating columns

    @property
    def local_shape(self) -> torch.Size:
        rows, columns = self.momentum[0].shape[-2:]
        return torch.Size((rows, columns // self.interleave))

    @property
    def batch(self) -> int:
        """Matrices this work orthogonalizes (an interleaved stack counts each of its k parts)."""
        return self.momentum[0].size(0) * self.interleave if self.pre_stacked else len(self.params)


class MuonAdamW(optim.Optimizer):
    """Muon for matrices and AdamW for other parameters, with optional fixed norms.

    Muon groups contain same-shaped 2-D parameters or one 3-D stack of matrices (MoE
    experts). AdamW groups accept arbitrary dense parameters. State is per parameter and
    shaped like it (DTensor when the parameter is): AdamW keeps ``step`` (0-dim),
    ``exp_avg``, ``exp_avg_sq``; Muon keeps ``momentum_buffer`` (the parameter's shape) and
    ``second_momentum_buffer`` (NorMuon's per-row or per-column second moment: ``(rows, 1)``
    or ``(heads, columns)`` per matrix). Internally a Muon group's state lives in one stacked
    tensor and the per-parameter entries are views of it, so ``state_dict()``, DCP and
    in-place checkpoint loads all see ordinary per-parameter tensors. Group options are plain
    numbers and strings, so ``state_dict()`` holds no process groups or meshes.

    Muon group options: ``momentum``, ``beta2`` (NorMuon), ``ns_steps`` (1-5: five-step
    Polar Express, 6-8: eight-step), ``update_scale`` (``"nanochat"``: ``sqrt(max(1, A/B))``
    with decay ``lr * scale * wd``; ``"moonlight"``: ``0.2 * sqrt(max(A, B))`` with decay
    ``lr * wd``), ``block_rows`` (orthogonalize each ``block_rows``-row block, e.g. one
    attention head, on its own), ``momentum_dtype`` (``"bfloat16"`` halves momentum
    traffic; default: the parameter's dtype), ``distributed`` and ``process_group`` (see
    below), ``hypersphere`` (MuonH/AdamH, https://arxiv.org/abs/2603.28743: requires
    ``weight_decay=0``; ``lr`` is a relative step size), ``interleave`` (k > 1: a single
    ``(n, rows, k*columns)`` stack holding k matrices in alternating columns, e.g. MoE gate/up
    ``w13``; each is orthogonalized, scaled and NorMuon-normalized on its own, exactly as k
    separate stacks would be. Its second moment is ``(n, k*rows, 1)`` or ``(n, k, columns)``).

    Distribution. A group flagged ``distributed=True`` holds plain (replicated) tensors with
    identical gradients on every rank of its process group: ``process_groups[group
    ["process_group"]]`` if named, else ``process_group`` (default: the world). Newton-Schulz
    work is split across those ranks and all-gathered. DTensor parameters sharded along a
    matrix dimension (FSDP2, TP) are always handled exactly by redistributing whole matrices
    to owners; expert stacks sharded only along the expert dimension stay local. See
    :mod:`ohara.optim.distributed_muon`.

    ``compile=True`` fuses the elementwise Muon pieces with ``torch.compile`` (rates are
    passed as tensors, so schedules do not recompile); ``fused_adam`` picks
    ``torch._fused_adamw_`` for CUDA AdamW parameters (default: whenever possible).
    """

    def __init__(
        self,
        param_groups: list[dict[str, Any]],
        *,
        process_group: Any = None,
        process_groups: dict[str, Any] | None = None,
        compile: bool = False,
        fused_adam: bool | None = None,
    ):
        if not param_groups:
            raise ValueError("param_groups cannot be empty")
        for group in param_groups:
            _validate_group(group)
        super().__init__(param_groups, defaults={})
        self.process_group = process_group
        self.process_groups = dict(process_groups or {})
        self.fused_adam = fused_adam
        self.compiled = compile
        self._stacks: dict[int, dict[str, Any]] = {}
        self._momentum, self._normuon_step, self._apply = muon_momentum_, normuon_step_, muon_apply_
        self._normuon_interleaved = normuon_interleaved_step_
        if compile:
            import torch._dynamo

            config = torch._dynamo.config
            limit = "recompile_limit" if hasattr(config, "recompile_limit") else "cache_size_limit"
            setattr(config, limit, max(getattr(config, limit), 64))
            self._momentum = torch.compile(muon_momentum_, fullgraph=True, dynamic=False)
            self._normuon_step = torch.compile(normuon_step_, fullgraph=True, dynamic=False)
            self._normuon_interleaved = torch.compile(normuon_interleaved_step_, fullgraph=True, dynamic=False)
            self._apply = torch.compile(muon_apply_, fullgraph=True, dynamic=False)

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        _validate_group(param_group)
        super().add_param_group(param_group)

    def _scalar(self, value: float):
        # Compiled functions take rates as 0-dim tensors so a schedule never recompiles.
        return torch.tensor(value, dtype=torch.float32) if self.compiled else value

    # -- state ------------------------------------------------------------------

    def _group_state(self, group: dict[str, Any]) -> dict[str, Any]:
        """The group's stacked state, rebuilt from per-parameter state after a load."""
        params: list[Tensor] = group["params"]
        keys = ["momentum_buffer"] + ([] if group.get("hypersphere", False) else ["second_momentum_buffer"])
        cache = self._stacks.get(id(group))
        if cache is not None and all(
            self.state[p].get(key) is view for key in keys for p, view in zip(params, cache["views"][key])
        ):
            return cache
        live = {id(g) for g in self.param_groups}  # drop stacks of groups replaced by a load
        for stale in [key for key in self._stacks if key not in live]:
            del self._stacks[stale]

        first = params[0]
        pre_stacked = len(params) == 1 and first.ndim == 3
        interleave = int(group.get("interleave", 1))
        rows, columns = first.size(-2), first.size(-1) // interleave
        block = int(group.get("block_rows", 0)) or rows
        heads = rows // block * interleave
        dtype = getattr(torch, group["momentum_dtype"]) if group.get("momentum_dtype") else first.dtype
        dtensor = dm.is_dtensor(first)
        placements = dm.stacked_placements(first, pre_stacked) if dtensor else ()
        # Per matrix: (rows, 1) when each block reduces over columns, else (heads, columns).
        reduce_columns = _reduce_dim(block, columns) == -1
        matrix_second = (rows * interleave, 1) if reduce_columns else (heads, columns)
        local_first = dm.local(first)
        cache = {"views": {}, "stacks": {}}
        for key in keys:
            if key == "momentum_buffer":
                local_shape, global_shape = local_first.shape, first.shape
                wrap = (first.placements, global_shape) if dtensor else None
            else:
                batch = local_first.size(0) if pre_stacked else None
                local_shape = (batch, *matrix_second) if pre_stacked else matrix_second
                global_shape = (first.size(0), *matrix_second) if pre_stacked else matrix_second
                state_placements = dm.state_placements(placements) if dtensor else ()
                wrap = (state_placements, global_shape) if dtensor else None
            existing = [self.state[p].get(key) for p in params]
            if all(value is not None for value in existing):
                parts = [dm.local(value).to(device=local_first.device, dtype=dtype) for value in existing]
                stack = parts[0].contiguous() if pre_stacked else torch.stack([p.reshape(local_shape) for p in parts])
            else:
                shape = local_shape if pre_stacked else (len(params), *local_shape)
                stack = torch.zeros(shape, dtype=dtype, device=local_first.device)
            views = [stack] if pre_stacked else list(stack.unbind(0))
            if dtensor:
                views = [dm.wrap(view, first.device_mesh, wrap[0], wrap[1]) for view in views]
            for parameter, view in zip(params, views):
                self.state[parameter][key] = view
            cache["views"][key], cache["stacks"][key] = views, stack
        cache.update(
            pre_stacked=pre_stacked, rows=rows, columns=columns, block=block, placements=placements, interleave=interleave,
            mesh=first.device_mesh if dtensor else None,
        )
        self._stacks[id(group)] = cache
        return cache

    # -- Muon -------------------------------------------------------------------

    def _process_group(self, group: dict[str, Any]):
        import torch.distributed as dist

        if not (group.get("distributed") and dist.is_available() and dist.is_initialized()):
            return None, None
        name = group.get("process_group")
        process_group = self.process_groups[name] if name is not None else self.process_group
        process_group = process_group if process_group is not None else dist.group.WORLD
        if dist.get_world_size(process_group) == 1:
            return None, None
        return name, process_group

    def _muon_begin(self, group: dict[str, Any]) -> _MuonWork | None:
        params: list[Tensor] = group["params"]
        active = [index for index, parameter in enumerate(params) if parameter.grad is not None]
        if not active:
            return None
        if any(params[index].grad.is_sparse for index in active):
            raise RuntimeError("MuonAdamW does not support sparse gradients")
        cache = self._group_state(group)
        if cache["block"] != cache["rows"] and len(active) != len(params):
            raise RuntimeError("per-head Muon blocks need every 2-D matrix in the group to have a gradient")
        if group.get("distributed") and len(active) != len(params):
            raise RuntimeError("distributed Muon groups need every matrix to have a gradient on every rank")
        second = None
        if "second_momentum_buffer" in cache["stacks"]:  # block layout: (matrices * heads, block | 1, 1 | columns)
            stack, block, columns = cache["stacks"]["second_momentum_buffer"], cache["block"], cache["columns"]
            second = stack.view(-1, block, 1) if _reduce_dim(block, columns) == -1 else stack.view(-1, 1, columns)
        work = _MuonWork(
            group=group, params=[params[i] for i in active], active=active, pre_stacked=cache["pre_stacked"],
            rows=cache["rows"], columns=cache["columns"], block=cache["block"],
            momentum=[dm.local(cache["views"]["momentum_buffer"][i]) for i in active], second=second,
            interleave=cache["interleave"],
        )
        if cache["mesh"] is not None and dm.matrix_mesh_dims(cache["placements"]):
            if work.interleave > 1:
                raise RuntimeError("interleaved Muon stacks must not be sharded along a matrix dimension")
            work.mesh, work.placements = cache["mesh"], cache["placements"]
            if group.get("hypersphere", False):
                raise RuntimeError("MuonH does not support matrix-sharded parameters")
            work.path = ("sharded", id(work.mesh), work.placements)
        else:
            name, process_group = self._process_group(group)
            if process_group is not None:
                work.path = ("replicated", name)
                work.extra["process_group"] = process_group
        return work

    def _momentum_into(self, work: _MuonWork, out: Tensor) -> None:
        momentum = float(work.group["momentum"])
        gradients = [dm.local_grad(parameter) for parameter in work.params]
        if work.interleave > 1:  # one strided copy into the (k*n, rows, columns) workspace
            k, gradient, columns = work.interleave, gradients[0], work.columns  # explicit sizes: shards may be empty
            self._momentum(work.momentum[0].unflatten(-1, (columns, k)), gradient.reshape(*gradient.shape[:-1], columns, k),
                           self._scalar(momentum), _blocks(out, k))
            return
        if work.pre_stacked:
            self._momentum(work.momentum[0], gradients[0], self._scalar(momentum), out)
            return
        buffers = work.momentum
        torch._foreach_lerp_(buffers, [g.to(buffers[0].dtype) for g in gradients], 1.0 - momentum)
        updates = torch._foreach_lerp(gradients, [b.to(gradients[0].dtype) for b in buffers], momentum)
        torch._foreach_copy_(list(out.unbind(0)), updates)

    def _orthogonalize_all(self, works: list[_MuonWork]) -> None:
        """Momentum into one workspace per matrix shape, then batched Newton-Schulz."""
        buckets: defaultdict[tuple, list[_MuonWork]] = defaultdict(list)
        for work in works:
            device = work.momentum[0].device
            dtype = ns_dtype(work.momentum[0])
            key = (work.path, tuple(work.local_shape), work.rows, work.columns, work.block,
                   int(work.group["ns_steps"]), device, dtype)
            buckets[key].append(work)
        replicated: defaultdict[Any, list[tuple[tuple, Tensor, list[_MuonWork]]]] = defaultdict(list)
        for key, members in buckets.items():
            path, shape, rows, columns, block, steps, device, dtype = key
            workspace = torch.empty(sum(w.batch for w in members), *shape, dtype=dtype, device=device)
            offset = 0
            for work in members:
                work.update = workspace[offset:offset + work.batch]
                self._momentum_into(work, work.update)
                offset += work.batch
            if path[0] == "replicated":
                replicated[path].append((key, workspace, members))
                continue
            if path[0] == "sharded":
                first = members[0]
                result, statistic = dm.orthogonalize_sharded(
                    workspace, first.mesh, first.placements, rows, columns,
                    lambda whole, steps=steps, block=block: _orthogonalize_with_variance(
                        whole, steps, block, self.compiled
                    ),
                )
            else:
                block_rows = 0 if block == rows else block
                result, statistic = polar_express(workspace, steps, block_rows, compiled=self.compiled), None
            self._scatter(members, result, statistic)
        for entries in replicated.values():
            results = dm.orthogonalize_replicated(
                [workspace for _, workspace, _ in entries],
                [dm.ns_cost(key[2], key[3], key[4], key[5]) for key, _, _ in entries],
                [
                    lambda stack, steps=key[5], block=0 if key[4] == key[2] else key[4]: polar_express(
                        stack, steps, block, compiled=self.compiled
                    )
                    for key, _, _ in entries
                ],
                entries[0][2][0].extra["process_group"],
                entries[0][0][7],
            )
            for (_, _, members), result in zip(entries, results, strict=True):
                self._scatter(members, result, None)

    @staticmethod
    def _scatter(members: list[_MuonWork], result: Tensor, statistic: Tensor | None) -> None:
        offset = 0
        for work in members:
            work.update = result[offset:offset + work.batch]
            if statistic is not None:
                work.statistic = statistic[offset:offset + work.batch]
            offset += work.batch

    def _rates(self, work: _MuonWork) -> tuple[float, float]:
        group = work.group
        learning_rate, weight_decay = float(group["lr"]), float(group["weight_decay"])
        rows, columns = work.block, work.columns
        if group.get("update_scale", "nanochat") == "moonlight":
            # Moonlight / Qwen3.8: scale the orthogonal update by 0.2 * sqrt(max(A, B)) so
            # its RMS (~0.2) is shape-independent and AdamW-like; decay uses the plain rate.
            return learning_rate * 0.2 * math.sqrt(max(rows, columns)), learning_rate * weight_decay
        # Match nanochat's aspect-ratio adjustment and cautious weight decay.
        update_rate = learning_rate * math.sqrt(max(1.0, rows / columns))
        return update_rate, update_rate * weight_decay

    def _muon_end(self, work: _MuonWork) -> None:
        group = work.group
        block, columns = work.block, work.columns
        params = [dm.local(parameter) for parameter in work.params]
        if work.pre_stacked:
            stacked = params[0]
        else:
            stacked = torch.stack(params)
        if group.get("hypersphere", False):
            # MuonH: orthogonalized momentum, applied as a constant-norm step. The NorMuon
            # rescaling is skipped (it changes the direction, so it would no longer be MuonH),
            # and so is the aspect-ratio factor (a pure rescaling the projection cancels).
            blocks = stacked.view(-1, block, columns)
            _hypersphere_update_stacked_(blocks, work.update.reshape(blocks.shape).to(blocks.dtype), float(group["lr"]))
        else:
            update_rate, decay_rate = self._rates(work)
            beta2 = float(group["beta2"])
            dim = _reduce_dim(block, columns)
            second = work.second
            subset = not work.pre_stacked and len(work.active) != len(group["params"])
            if subset:  # rows of inactive matrices keep their state
                index = torch.tensor(work.active, device=second.device)
                second = second.view(len(group["params"]), -1, *second.shape[-2:]).index_select(0, index)
                second = second.reshape(-1, *second.shape[-2:])
            if work.interleave > 1:
                self._normuon_interleaved(
                    stacked, work.update, second, dim, work.interleave,
                    self._scalar(beta2), self._scalar(update_rate), self._scalar(decay_rate),
                )
            elif work.statistic is None:
                self._normuon_step(
                    stacked.view(-1, block, columns), work.update.reshape(-1, block, columns), second, dim,
                    self._scalar(beta2), self._scalar(update_rate), self._scalar(decay_rate),
                )
            else:
                variance = work.statistic.reshape(second.shape)
                scale = normuon_scale_(second, variance, beta2, block if dim == -2 else columns)
                scale = dm.local_scale(scale.reshape(work.statistic.shape), work.mesh, work.placements,
                                       work.rows, columns, block, per_row=dim == -1)
                self._apply(stacked, work.update, scale, self._scalar(update_rate), self._scalar(decay_rate))
            if subset:
                full = work.second.view(len(group["params"]), -1, *second.shape[-2:])
                full.index_copy_(0, index, second.view(len(work.active), -1, *second.shape[-2:]))
        if not work.pre_stacked:
            torch._foreach_copy_(params, list(stacked.unbind(0)))

    @torch.no_grad()
    def init_state(self) -> None:
        """Create every state tensor (zeros) without stepping, e.g. before an in-place DCP load."""
        for group in self.param_groups:
            if group["kind"] == "muon":
                self._group_state(group)
            elif group.get("hypersphere", False):
                for parameter in group["params"]:
                    entry = self.state[parameter]
                    if not entry:
                        entry.update(step=torch.zeros((), dtype=torch.float32), exp_avg=torch.zeros_like(parameter),
                                     exp_avg_sq=torch.zeros_like(parameter))
            else:
                for parameter in group["params"]:
                    adamw_init_state(self.state[parameter], parameter, self.fused_adam)

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        works: list[_MuonWork] = []
        for group in self.param_groups:
            if group["kind"] == "adamw":
                if group.get("hypersphere", False):
                    adamh_group_step(self.state, group)
                else:
                    adamw_group_step(self.state, group, self.fused_adam)
            elif group["kind"] == "muon":
                work = self._muon_begin(group)
                if work is not None:
                    works.append(work)
            else:  # Protect against malformed state_dicts.
                raise ValueError(f"unknown optimizer kind: {group['kind']!r}")
        if works:
            self._orthogonalize_all(works)
            for work in works:
                self._muon_end(work)
        return loss


def _orthogonalize_with_variance(whole: Tensor, steps: int, block: int, compiled: bool) -> tuple[Tensor, Tensor]:
    """Owner-side work for sharded groups: the polar factor and NorMuon's variance."""
    rows, columns = whole.shape[-2:]
    result = polar_express(whole, steps, 0 if block == rows else block, compiled=compiled)
    dim = _reduce_dim(block, columns)
    variance = result.reshape(-1, block, columns).float().square().mean(dim=dim, keepdim=True)
    return result, variance.reshape((whole.size(0), rows, 1) if dim == -1 else (whole.size(0), rows // block, columns))


def _validate_group(group: dict[str, Any]) -> None:
    kind = group.get("kind")
    if kind not in {"adamw", "muon"}:
        raise ValueError(f"unknown optimizer kind: {kind!r}")
    if float(group.get("lr", 0.0)) <= 0:
        raise ValueError("every optimizer group needs a positive lr")
    if float(group.get("weight_decay", 0.0)) < 0:
        raise ValueError("weight_decay cannot be negative")
    params = list(group.get("params", ()))
    if group.get("hypersphere", False):
        if float(group.get("weight_decay", 0.0)) != 0.0:
            raise ValueError(
                "hyperspherical groups must use weight_decay=0: renormalizing the "
                "parameter cancels decay to first order. Fold it into the learning "
                "rate instead (lr = sqrt(lr * weight_decay) of the additive recipe)."
            )
        if any(parameter.ndim < 2 for parameter in params):
            raise ValueError(
                "hyperspherical groups hold matrix parameters only; keep vectors "
                "such as norm gains and biases in a plain AdamW group"
            )
        for parameter in params:
            norms = torch.linalg.vector_norm(parameter.detach().float(), dim=(-2, -1))
            if bool((norms == 0).any()):
                raise ValueError(
                    f"hyperspherical group {group.get('name', kind)!r} contains a "
                    f"zero-norm matrix (shape {tuple(parameter.shape)}); constant-norm "
                    "updates cannot train it. Use nonzero initialization (e.g. "
                    "init_style='standard' for dense Llama) or an additive optimizer."
                )
    if kind != "muon":
        return
    if not params:
        raise ValueError("Muon groups must contain matrix parameters")
    # A single 3D parameter is a batch of matrices that is *already* stacked --
    # mixture-of-experts weights are stored that way, one tensor holding every expert.
    pre_stacked = len(params) == 1 and params[0].ndim == 3
    if not pre_stacked:
        if any(parameter.ndim != 2 for parameter in params):
            raise ValueError(
                "Muon groups must contain two-dimensional parameters, or a "
                "single pre-stacked three-dimensional parameter"
            )
        if any(parameter.shape != params[0].shape for parameter in params):
            raise ValueError("parameters in a Muon group must have identical shapes")
        if len({dm.layout(parameter) for parameter in params}) > 1:
            raise ValueError("parameters in a Muon group must share one DTensor mesh and placements")
    momentum = float(group.get("momentum", 0.95))
    beta2 = float(group.get("beta2", 0.9))
    if not 0 <= momentum < 1 or not 0 <= beta2 < 1:
        raise ValueError("Muon momentum and beta2 must be in [0, 1)")
    polar_express_coefficients(int(group.get("ns_steps", 5)))
    interleave = int(group.get("interleave", 1))
    if interleave < 1 or interleave > 1 and (
        not pre_stacked or params[0].size(-1) % interleave or group.get("block_rows") or group.get("hypersphere")
    ):
        raise ValueError("interleave needs one pre-stacked parameter whose last dimension it divides "
                         "(no block_rows, no hypersphere)")
    block = int(group.get("block_rows", 0))
    if block and (pre_stacked or params[0].size(0) % block):
        raise ValueError("block_rows must split the rows of 2-D Muon matrices evenly")
    if group.get("momentum_dtype") not in (None, "float32", "bfloat16", "float16"):
        raise ValueError("momentum_dtype must be float32, bfloat16 or float16")
    if group.get("distributed") and group.get("hypersphere", False):
        raise ValueError("distributed Muon does not support MuonH groups")
    if not isinstance(group.get("process_group", ""), str | None):
        raise ValueError("process_group must name an entry of MuonAdamW(process_groups=...)")
