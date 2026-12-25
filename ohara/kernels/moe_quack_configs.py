"""Offline Quack GEMM pins for BF16 SM100 Ohara-D28-A1B training.

Selected on GB300 with Quack 0.6.5, torch 2.15/CUDA 13.2, E256, D1792,
H448, top-8 at 4096 and 32768 tokens. Buckets use routed rows per expert,
not exact token lengths or device-side expert counts; dispatch never syncs.
Unknown architectures, model dimensions, or larger rows use untuned defaults.

The table includes both forward GEMMs and all four backward GEMMs. Plain
GEMMs use gemm_tuned.fn(config=...) because Quack's gemm() has no config
parameter. Activation GEMMs accept config directly. No tuner cache is patched.
Reproduction and measurements: scratch/primerl_port/quack_pinned/REPORT.txt.
"""

# Entries: tile_m, tile_n, cluster_m, dynamic persistent, TMA gather.
# Other GemmConfig fields retain their defaults, with pingpong=False and SM100.
_CONFIGS = {
    128: {
        "up": (128, 256, 2, True, False),
        "down": (128, 256, 2, False, False),
        "dact": (128, 224, 2, True, True),
        "dx": (128, 256, 2, False, False),
        "wgrad_up": (256, 256, 2, True, True),
        "wgrad_down": (128, 224, 1, True, False),
    },
    2048: {
        "up": (256, 512, 2, True, False),
        "down": (256, 256, 2, False, False),
        "dact": (128, 224, 2, True, True),
        "dx": (256, 256, 2, True, False),
        "wgrad_up": (256, 256, 2, True, False),
        "wgrad_down": (256, 256, 2, True, False),
    },
}


def pinned_config_kwargs(op: str, rows: int, experts: int, dim: int, hidden: int,
                         capability: int) -> dict | None:
    """Return an explicit config, or None for the untuned-default fallback.

    The small bucket covers <=128 routed rows/expert (4096 top-8 tokens);
    the large bucket covers <=2048 (65536 top-8 tokens). No exact-length keys.
    """
    if (capability, experts, dim, hidden) != (10, 256, 1792, 448) or rows <= 0:
        return None
    bucket = 128 if rows <= 128 * experts else 2048 if rows <= 2048 * experts else None
    spec = _CONFIGS.get(bucket, {}).get(op)
    if spec is None:
        return None
    tile_m, tile_n, cluster_m, dynamic, gather = spec
    return dict(tile_m=tile_m, tile_n=tile_n, cluster_m=cluster_m, cluster_n=1,
                pingpong=False, is_dynamic_persistent=dynamic, device_capacity=10,
                use_tma_gather=gather)
