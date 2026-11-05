"""Optimizer builders: split a model into roles and build MuonAdamW / AdamH / MuonH groups.

Roles come from ``model.optimizer_roles()`` when the model defines it (``embedding``,
``unembedding``, ``matrix``, ``stacked_matrix``, ``adam_matrix``, ``head_matrix``,
``head_rows``, ``hidden_size``, ``interleave``), else from the ohara Llama layout.
``interleave`` lists ``(stacked parameter, k)`` pairs whose last dimension holds k matrices in
alternating columns (MoE ``w13``: gate/up); Muon orthogonalizes each of them on its own.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import torch

from .distributed_muon import layout
from .muon import MuonAdamW, polar_express_coefficients


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    while True:
        child = getattr(model, "module", None)
        if not isinstance(child, torch.nn.Module):
            child = getattr(model, "_orig_mod", None)
        if not isinstance(child, torch.nn.Module):
            break
        model = child
    return model


@dataclass(frozen=True)
class _LlamaParameterGroups:
    """A Llama's trainable parameters, split by the role each plays in training."""

    embedding: list[torch.nn.Parameter]
    unembedding: list[torch.nn.Parameter]  # the lm_head; empty when weights are tied
    matrix: list[torch.nn.Parameter]  # hidden linear weights
    # Mixture-of-experts weights, one (experts, in, out) tensor per projection.
    # Already a batch of matrices, so Muon takes each without stacking.
    stacked_matrix: list[torch.nn.Parameter]
    scalar: list[torch.nn.Parameter]  # norm gains, biases, anything 1-D
    hidden_size: int
    # Qwen3.8 layout: routers, gates and low-rank projections train with AdamW, and
    # fused projections are orthogonalized one head (``head_rows`` rows) at a time.
    adam_matrix: list[torch.nn.Parameter] = field(default_factory=list)
    head_matrix: list[torch.nn.Parameter] = field(default_factory=list)
    head_rows: int = 0
    interleave: dict[int, int] = field(default_factory=dict)  # id(stacked parameter) -> k


def _partition_llama_parameters(model: torch.nn.Module, caller: str) -> _LlamaParameterGroups:
    """Split an ohara Llama into embedding / lm_head / hidden-matrix / vector groups.

    Every optimizer builder here shares this partition, so they cannot drift apart
    on which parameter belongs where.
    """
    root = _unwrap_model(model)
    trainable = [parameter for parameter in root.parameters() if parameter.requires_grad]
    roles = getattr(root, "optimizer_roles", None)
    if callable(roles):
        # Models whose matrices cannot be found by shape (Qwen38) name them.
        named = roles()
        embedding, unembedding, matrix, stacked_matrix, adam_matrix, head_matrix = (
            [parameter for parameter in named.get(key, ()) if parameter.requires_grad]
            for key in ("embedding", "unembedding", "matrix", "stacked_matrix", "adam_matrix", "head_matrix")
        )
        claimed = {
            id(parameter)
            for parameter in embedding + unembedding + matrix + stacked_matrix + adam_matrix + head_matrix
        }
        scalar = [parameter for parameter in trainable if id(parameter) not in claimed]
        partition = _checked_partition(
            trainable, embedding, unembedding, matrix, stacked_matrix, scalar,
            int(named["hidden_size"]), adam_matrix, head_matrix, int(named.get("head_rows", 0)),
        )
        stacked_ids = {id(parameter) for parameter in stacked_matrix}
        for parameter, factor in named.get("interleave", ()):
            if id(parameter) not in stacked_ids and parameter.requires_grad:
                raise ValueError("interleave lists a parameter that is not a stacked_matrix")
            partition.interleave[id(parameter)] = int(factor)
        return partition

    required = ("token_emb", "vocab_proj", "layers", "config")
    if any(not hasattr(root, attribute) for attribute in required):
        raise TypeError(f"{caller} expects an ohara Llama-compatible model")
    embedding = [
        parameter for parameter in root.token_emb.parameters() if parameter.requires_grad
    ]
    embedding_ids = {id(parameter) for parameter in embedding}
    unembedding = [
        parameter
        for parameter in root.vocab_proj.parameters()
        if parameter.requires_grad and id(parameter) not in embedding_ids
    ]
    reserved_ids = embedding_ids | {id(parameter) for parameter in unembedding}

    matrix = [
        parameter
        for parameter in root.layers.parameters()
        if parameter.requires_grad and parameter.ndim == 2 and id(parameter) not in reserved_ids
    ]
    # Mixture-of-experts layers store every expert in one (experts, in, out)
    # tensor. Those are matrices too -- a whole batch of them -- and belong on
    # Muon at the matrix learning rate. Without this they fall through to the
    # scalar catch-all and train at the norm-gain rate, which silently
    # undertrains most of the model.
    stacked_matrix = [
        parameter
        for parameter in root.layers.parameters()
        if parameter.requires_grad and parameter.ndim == 3 and id(parameter) not in reserved_ids
    ]
    matrix_ids = {id(parameter) for parameter in matrix} | {
        id(parameter) for parameter in stacked_matrix
    }
    scalar = [
        parameter
        for parameter in trainable
        if id(parameter) not in reserved_ids and id(parameter) not in matrix_ids
    ]
    return _checked_partition(
        trainable, embedding, unembedding, matrix, stacked_matrix, scalar,
        int(root.config.hidden_size),
    )


def _checked_partition(
    trainable: list[torch.nn.Parameter],
    embedding: list[torch.nn.Parameter],
    unembedding: list[torch.nn.Parameter],
    matrix: list[torch.nn.Parameter],
    stacked_matrix: list[torch.nn.Parameter],
    scalar: list[torch.nn.Parameter],
    hidden_size: int,
    adam_matrix: list[torch.nn.Parameter] = (),
    head_matrix: list[torch.nn.Parameter] = (),
    head_rows: int = 0,
) -> _LlamaParameterGroups:
    adam_matrix, head_matrix = list(adam_matrix), list(head_matrix)
    assigned = embedding + unembedding + matrix + stacked_matrix + scalar + adam_matrix + head_matrix
    if len({id(parameter) for parameter in assigned}) != len(assigned):
        raise RuntimeError("optimizer parameter groups overlap")
    if {id(parameter) for parameter in assigned} != {id(parameter) for parameter in trainable}:
        raise RuntimeError("optimizer parameter partition is incomplete")
    if not embedding or not (matrix or head_matrix):
        raise ValueError("model must have token embeddings and transformer matrices")
    if head_matrix and (head_rows < 1 or any(parameter.size(0) % head_rows for parameter in head_matrix)):
        raise ValueError("head_matrix rows must split evenly into head_rows blocks")

    return _LlamaParameterGroups(
        embedding=embedding,
        unembedding=unembedding,
        matrix=matrix,
        stacked_matrix=stacked_matrix,
        scalar=scalar,
        hidden_size=hidden_size,
        adam_matrix=adam_matrix,
        head_matrix=head_matrix,
        head_rows=head_rows,
    )


def _group_matrices_by_shape(params: list[torch.nn.Parameter]) -> list[tuple[str, list[torch.nn.Parameter]]]:
    """Bucket matrices by shape (and DTensor layout) so each bucket is one batched step.

    Returns ``(tag, params)`` with tags like ``"1792x1792"``; buckets that share a shape but
    differ in layout (e.g. FSDP- vs TP-sharded) get ``_1``, ``_2`` suffixes.
    """
    buckets: defaultdict[tuple, list[torch.nn.Parameter]] = defaultdict(list)
    for parameter in params:
        buckets[(tuple(parameter.shape), layout(parameter))].append(parameter)
    keys = sorted(buckets, key=lambda key: (key[0], str(key[1])))
    out, seen = [], defaultdict(int)
    for shape, placement in keys:
        tag = "x".join(str(size) for size in shape)
        seen[tag] += 1
        out.append((tag if seen[tag] == 1 else f"{tag}_{seen[tag] - 1}", buckets[(shape, placement)]))
    return out


def build_muon_adamw(
    model: torch.nn.Module,
    *,
    matrix_learning_rate: float = 0.02,
    embedding_learning_rate: float = 0.3,
    unembedding_learning_rate: float = 0.008,
    scalar_learning_rate: float = 0.5,
    weight_decay: float = 0.28,
    reference_hidden_size: int = 768,
    momentum: float = 0.95,
    beta2: float = 0.9,
    ns_steps: int = 5,
    muon_update_scale: str = "nanochat",
    distributed_muon: bool = False,
    process_group: Any = None,
    expert_process_group: Any = None,
    momentum_dtype: str | None = None,
    compile: bool = False,
    fused_adam: bool | None = None,
) -> MuonAdamW:
    """Partition a Llama into nanochat-style hybrid optimizer groups.

    Learning rates passed here are already batch-size scaled. AdamW rates receive
    the additional 1/sqrt(d_model) transfer used by nanochat; Muon matrix rates do
    not. Learned RMSNorm weights use the conservative scalar-lr × 0.01 group.

    ``ns_steps`` 1-5 uses the five-step Polar Express schedule, 6-8 the eight-step one
    (Qwen3.8 uses 8). ``distributed_muon=True`` splits Newton-Schulz for the replicated
    (non-expert) matrices across ``process_group`` (default: the world). Expert stacks stay
    local unless ``expert_process_group`` is given: the ranks holding the same expert shard
    (identical gradients), which then split their Newton-Schulz work the same way.
    DTensor (FSDP2/TP-sharded) parameters need no flag. See :class:`MuonAdamW` for
    ``momentum_dtype``, ``compile`` and ``fused_adam``.
    """
    values = (
        matrix_learning_rate,
        embedding_learning_rate,
        unembedding_learning_rate,
        scalar_learning_rate,
    )
    if any(value <= 0 for value in values):
        raise ValueError("all learning rates must be positive")
    if weight_decay < 0:
        raise ValueError("weight_decay cannot be negative")
    if reference_hidden_size < 1:
        raise ValueError("reference_hidden_size must be positive")
    if muon_update_scale not in {"nanochat", "moonlight"}:
        raise ValueError("muon_update_scale must be nanochat or moonlight")
    polar_express_coefficients(ns_steps)

    partition = _partition_llama_parameters(model, "build_muon_adamw")
    embedding_params = partition.embedding
    unembedding_params = partition.unembedding
    matrix_params = partition.matrix
    scalar_params = partition.scalar

    width_scale = math.sqrt(reference_hidden_size / partition.hidden_size)
    groups: list[dict[str, Any]] = []

    def add_adamw_group(
        name: str,
        params: list[torch.nn.Parameter],
        learning_rate: float,
        betas: tuple[float, float],
        decay: float,
    ) -> None:
        if not params:
            return
        groups.append(
            {
                "name": name,
                "kind": "adamw",
                "params": params,
                "lr": learning_rate,
                "initial_lr": learning_rate,
                "lr_scale": learning_rate / matrix_learning_rate,
                "betas": betas,
                "eps": 1e-10,
                "weight_decay": decay,
            }
        )

    add_adamw_group(
        "unembedding",
        unembedding_params,
        unembedding_learning_rate * width_scale,
        (0.8, 0.96),
        0.01,
    )
    add_adamw_group(
        "embedding",
        embedding_params,
        embedding_learning_rate * width_scale,
        (0.8, 0.995),
        0.001,
    )
    add_adamw_group(
        "norms_and_scalars",
        scalar_params,
        scalar_learning_rate * 0.01,
        (0.8, 0.95),
        0.0,
    )
    # Routers, gates and low-rank projections: AdamW at the output-head rate (Qwen3.8 §3.1).
    add_adamw_group(
        "adam_matrices",
        partition.adam_matrix,
        unembedding_learning_rate * width_scale,
        (0.8, 0.95),
        0.0,
    )

    # Each stacked tensor is its own Muon group: it is already the batch.
    for parameter in partition.stacked_matrix:
        groups.append(
            {
                "name": f"expert_{'x'.join(str(size) for size in parameter.shape)}",
                "kind": "muon",
                "params": [parameter],
                "lr": matrix_learning_rate,
                "initial_lr": matrix_learning_rate,
                "lr_scale": 1.0,
                "weight_decay": weight_decay,
                "momentum": momentum,
                "beta2": beta2,
                "ns_steps": ns_steps,
                "update_scale": muon_update_scale,
                "momentum_dtype": momentum_dtype,
                **({"interleave": partition.interleave[id(parameter)]} if id(parameter) in partition.interleave else {}),
                **({"distributed": True, "process_group": "experts"} if expert_process_group is not None else {}),
            }
        )

    for tag, params in _group_matrices_by_shape(partition.head_matrix):
        groups.append(
            {
                "name": f"head_matrix_{tag}",
                "kind": "muon",
                "params": params,
                "lr": matrix_learning_rate,
                "initial_lr": matrix_learning_rate,
                "lr_scale": 1.0,
                "momentum": momentum,
                "ns_steps": ns_steps,
                "beta2": beta2,
                "weight_decay": weight_decay,
                "block_rows": partition.head_rows,
                "update_scale": muon_update_scale,
                "momentum_dtype": momentum_dtype,
                "distributed": distributed_muon,
            }
        )

    for tag, params in _group_matrices_by_shape(matrix_params):
        groups.append(
            {
                "name": f"matrix_{tag}",
                "kind": "muon",
                "params": params,
                "lr": matrix_learning_rate,
                "initial_lr": matrix_learning_rate,
                "lr_scale": 1.0,
                "momentum": momentum,
                "ns_steps": ns_steps,
                "beta2": beta2,
                "weight_decay": weight_decay,
                "update_scale": muon_update_scale,
                "momentum_dtype": momentum_dtype,
                "distributed": distributed_muon,
            }
        )
    process_groups = {"experts": expert_process_group} if expert_process_group is not None else None
    return MuonAdamW(
        groups, process_group=process_group, process_groups=process_groups, compile=compile, fused_adam=fused_adam
    )


def build_adamh(
    model: torch.nn.Module,
    *,
    learning_rate: float = 0.007,
    adam_learning_rate: float = 6e-4,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
) -> MuonAdamW:
    """AdamH for matrices; AdamW for embeddings and vector parameters.

    Matrix norms stay fixed and ``learning_rate`` is the relative step size.
    The default 0.0071 follows ``sqrt(lr * weight_decay)`` from the AdamW recipe.
    Reference: https://arxiv.org/abs/2603.28743.

    Args:
        learning_rate: Relative step size for hyperspherical matrix groups.
        adam_learning_rate: Absolute LR for embeddings and vector parameters.
    """
    if learning_rate <= 0 or adam_learning_rate <= 0:
        raise ValueError("all learning rates must be positive")

    partition = _partition_llama_parameters(model, "build_adamh")
    if partition.interleave:
        raise ValueError("hyperspherical expert groups need split gate/up stacks (expert_layout='split')")
    # The paper puts every Linear weight, lm_head included, on AdamH.
    matrices = partition.matrix + partition.unembedding
    groups: list[dict[str, Any]] = []

    for tag, params in _group_matrices_by_shape(matrices):
        groups.append(
            {
                "name": f"adamh_{tag}",
                "kind": "adamw",
                "hypersphere": True,
                "params": params,
                "lr": learning_rate,
                "initial_lr": learning_rate,
                "lr_scale": 1.0,
                "betas": betas,
                "eps": eps,
                "weight_decay": 0.0,
            }
        )

    # Each expert stack is one Parameter but contains many independent matrices;
    # keep each expert matrix on its own constant-norm sphere.
    for parameter in partition.stacked_matrix:
        groups.append(
            {
                "name": f"adamh_expert_{'x'.join(str(size) for size in parameter.shape)}",
                "kind": "adamw",
                "hypersphere": True,
                "params": [parameter],
                "lr": learning_rate,
                "initial_lr": learning_rate,
                "lr_scale": 1.0,
                "betas": betas,
                "eps": eps,
                "weight_decay": 0.0,
            }
        )

    adam_params = partition.embedding + partition.scalar
    if adam_params:
        groups.append(
            {
                "name": "embedding_and_scalars",
                "kind": "adamw",
                "params": adam_params,
                "lr": adam_learning_rate,
                "initial_lr": adam_learning_rate,
                "lr_scale": adam_learning_rate / learning_rate,
                "betas": betas,
                "eps": eps,
                "weight_decay": 0.0,
            }
        )
    return MuonAdamW(groups)


def build_muonh_adamh(
    model: torch.nn.Module,
    *,
    learning_rate: float = 0.075,
    adam_learning_rate: float = 6e-4,
    momentum: float = 0.95,
    ns_steps: int = 5,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
) -> MuonAdamW:
    """MuonH for hidden matrices, AdamH for the head, and AdamW for the rest.

    Both matrix groups share a relative learning rate. The default 0.0748 follows
    ``sqrt(lr * weight_decay)`` from the Muon recipe.
    Reference: https://arxiv.org/abs/2603.28743.

    Args:
        learning_rate: Relative step size for MuonH and AdamH groups.
        adam_learning_rate: Absolute LR for embeddings and vector parameters.
        momentum: Muon momentum.
        ns_steps: Newton-Schulz iterations.
    """
    if learning_rate <= 0 or adam_learning_rate <= 0:
        raise ValueError("all learning rates must be positive")

    partition = _partition_llama_parameters(model, "build_muonh_adamh")
    if partition.interleave:
        raise ValueError("hyperspherical expert groups need split gate/up stacks (expert_layout='split')")
    groups: list[dict[str, Any]] = []

    for tag, params in _group_matrices_by_shape(partition.matrix):
        groups.append(
            {
                "name": f"muonh_{tag}",
                "kind": "muon",
                "hypersphere": True,
                "params": params,
                "lr": learning_rate,
                "initial_lr": learning_rate,
                "lr_scale": 1.0,
                "momentum": momentum,
                "ns_steps": ns_steps,
                "beta2": 0.9,  # unused on the hyperspherical path
                "weight_decay": 0.0,
            }
        )

    for parameter in partition.stacked_matrix:
        groups.append(
            {
                "name": f"muonh_expert_{'x'.join(str(size) for size in parameter.shape)}",
                "kind": "muon",
                "hypersphere": True,
                "params": [parameter],
                "lr": learning_rate,
                "initial_lr": learning_rate,
                "lr_scale": 1.0,
                "momentum": momentum,
                "ns_steps": ns_steps,
                "beta2": 0.9,  # unused on the hyperspherical path
                "weight_decay": 0.0,
            }
        )

    # The lm_head is a matrix but is not orthogonalized: the paper keeps it on
    # AdamH, at the same relative learning rate.
    for tag, params in _group_matrices_by_shape(partition.unembedding):
        groups.append(
            {
                "name": f"adamh_unembedding_{tag}",
                "kind": "adamw",
                "hypersphere": True,
                "params": params,
                "lr": learning_rate,
                "initial_lr": learning_rate,
                "lr_scale": 1.0,
                "betas": betas,
                "eps": eps,
                "weight_decay": 0.0,
            }
        )

    adam_params = partition.embedding + partition.scalar
    if adam_params:
        groups.append(
            {
                "name": "embedding_and_scalars",
                "kind": "adamw",
                "params": adam_params,
                "lr": adam_learning_rate,
                "initial_lr": adam_learning_rate,
                "lr_scale": adam_learning_rate / learning_rate,
                "betas": betas,
                "eps": eps,
                "weight_decay": 0.0,
            }
        )
    return MuonAdamW(groups)
