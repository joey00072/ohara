"""Fixed quack configs for the routed-expert grouped GEMMs at serve time (no live autotuning).

quack's autotuner keys on the shape of every tensor argument. The MoE grouped GEMMs see a new routed
row count (tokens x top_k) almost every serving step, so each new count started a full config search
(17 s per GEMM, stalling the whole batch), and the on-disk cache never hits. Training and the reference
engine run fixed shapes and never notice.

``pin()`` makes both forward GEMMs run one explicit SM100 config: the up projection (gather + SwiGLU,
``gemm_act``) through its ``config=`` argument, and the down projection (varlen ``gemm`` through
``gemm_tuned``) by calling the tuner's undecorated function with the config. Same family as
``ohara.kernels.moe._dact_config`` (tile_m 128, 2-CTA cluster, dynamic persistent scheduler, TMA gather
on the gathered GEMM). ``warm()`` compiles both kernels once at engine start.
OHARA_VLLM_QUACK_TUNE=1 restores autotuning (A/B only).
"""

import functools
import importlib
import os
import sys

import torch

_PINNED = False


def _tile_n(n):
    return next((t for t in (256, 224, 192, 128) if n % t == 0), None)


_CLUSTERS_FILE = "ohara_max_active_clusters.json"


def _persist_max_active_clusters():
    """quack's GEMM plans call ``cute_dsl_utils.get_max_active_clusters`` once per process; it JIT-compiles a
    dummy CuTe DSL kernel only to ask CUDA's occupancy API how many clusters fit. The answer is a pure function
    of (GPU, compute capability, cluster size), so it is kept in a JSON table next to the quack cache: a build
    run records it, every later process (precompiled bundle, strict mode) reads it and compiles nothing."""
    import json
    import os

    import quack.cute_dsl_utils as utils

    if getattr(utils.get_max_active_clusters, "_ohara_persisted", False):
        return
    original = utils.get_max_active_clusters
    directory = os.environ.get("QUACK_CACHE_DIR")

    def table_path():
        return os.path.join(directory, _CLUSTERS_FILE) if directory else None

    def persisted(cluster_size, device_capacity=None, device_id=0):
        capacity = tuple(device_capacity) if device_capacity is not None else utils.get_device_capacity()
        key = f"{torch.cuda.get_device_name(device_id)}|sm{capacity[0]}{capacity[1]}|cluster{cluster_size}"
        path = table_path()
        table = {}
        if path and os.path.exists(path):
            with open(path) as f:
                table = json.load(f)
        if key in table:
            return int(table[key])
        if table:  # a table recorded on other hardware: say so (strict bundles then fail on the occupancy compile)
            import logging

            logging.getLogger("ohara_vllm").warning(
                "ohara_vllm: max-active-clusters table %s has %s but not %s; computing it (CuTe DSL JIT)",
                path, sorted(table), key)
        value = int(original(cluster_size, device_capacity=device_capacity, device_id=device_id))
        if path:
            try:  # record (build runs); read-only bundle copies just skip this
                table[key] = value
                tmp = f"{path}.tmp.{os.getpid()}"
                with open(tmp, "w") as f:
                    json.dump(table, f, sort_keys=True)
                os.replace(tmp, path)
            except OSError:
                pass
        return value

    persisted = functools.lru_cache(persisted)
    persisted._ohara_persisted = True
    utils.get_max_active_clusters = persisted
    for name in ("quack.gemm", "quack.gemm_runtime.host", "quack.gemm_symmetric", "quack.blockscaled.utils"):
        module = sys.modules.get(name)
        if module is None:
            try:
                module = importlib.import_module(name)
            except Exception:  # noqa: BLE001 - optional quack modules
                continue
        if hasattr(module, "get_max_active_clusters"):
            module.get_max_active_clusters = persisted


def pin(device):
    global _PINNED
    if _PINNED or os.environ.get("OHARA_VLLM_QUACK_TUNE") == "1":
        return False
    from ohara.kernels import moe

    if not moe.quack_available(device) or torch.cuda.get_device_capability(device)[0] != 10:
        return False
    import quack.gemm_interface as gi
    from quack.gemm_config import GemmConfig

    _persist_max_active_clusters()

    def config(n, gather):
        tile = _tile_n(n)
        return None if tile is None else GemmConfig(
            tile_m=128, tile_n=tile, cluster_m=2, cluster_n=1, pingpong=False, is_dynamic_persistent=True,
            device_capacity=10, use_tma_gather=gather)

    real_act = moe._quack_gemm_act

    def gemm_act(A, B, *args, **kwargs):  # up projection: (E, d, 2h) interleaved gate/up, gathered rows
        if kwargs.get("config") is None and kwargs.get("cu_seqlens_m") is not None:
            kwargs["config"] = config(B.shape[-1], kwargs.get("A_idx") is not None)
        return real_act(A, B, *args, **kwargs)

    moe._quack_gemm_act = gemm_act

    tuner = gi.gemm_tuned

    class _Pinned:
        """``gemm_tuned`` with an explicit config for varlen-M calls (the grouped down projection)."""

        def __getattr__(self, name):
            return getattr(tuner, name)

        def __call__(self, A, B, out, *args, **kwargs):
            if kwargs.get("config") is None and kwargs.get("cu_seqlens_m") is not None:
                cfg = config(B.shape[-1], kwargs.get("A_idx") is not None)
                if cfg is not None:
                    return tuner.fn(A, B, out, *args, **{**kwargs, "config": cfg})
            return tuner(A, B, out, *args, **kwargs)

    gi.gemm_tuned = _Pinned()
    _PINNED = True
    return True


@torch.no_grad()
def warm(experts, device, token_counts=(16, 512, 8192)):
    """Compile the pinned kernels (and the router / shared-expert paths) before serving."""
    with torch.autocast("cuda", torch.bfloat16):
        for count in token_counts:
            x = torch.randn(count, 1, experts.dim, device=device, dtype=torch.bfloat16)
            experts(x)
    torch.cuda.synchronize(device)
