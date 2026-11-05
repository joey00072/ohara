"""Stage-2 (32k-256k) plan for the d28 final_v2 hybrid: FLOPs, memory per GPU, CP traffic, step time.

All throughput numbers are assumptions (constants below), not measurements; memory per token
defaults to scripts/long_context/measure.py's selective-recompute peak (measured on GB300).

    uv run python scripts/long_context/plan.py [--act-kib 160] [--gpus 40]
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
from arch_search import VARIANTS, hybrid_config  # noqa: E402

from ohara.models.hybrid import HybridCED  # noqa: E402

PEAK = 2.5e15
# Achieved fraction of BF16 peak per work type (assumed).
EFFICIENCY = {"matmul": 0.30, "attention": 0.45, "selection": 0.15, "sparse": 0.10}
LINK = 450e9  # effective NVLink bytes/s per GPU per direction for collectives (half of ~900 GB/s)
STAGES = [  # name, length, CP, sequences per step, tokens in stage
    ("4k (same batch, ref)", 4096, 1, 2560, None),
    ("32k", 32_768, 1, 320, 30e9),
    ("128k", 131_072, 2, 80, 20e9),
    ("256k", 262_144, 4, 40, 20e9),
]


def breakdown(model, length):
    """Fwd+bwd FLOPs/token by type; F/G attention counted causally (half the keys)."""
    cfg = model.config
    matmul = 6 * (model._matmul_parameters(model._backbone(), active=True) + model.lm_head.weight.numel())
    per_key = 12 * cfg.num_heads * cfg.head_dim
    layout = cfg.layout
    full = layout.count("F") + layout.count("G")
    selects = sum(layer.attention.selects for layer in model.layers)
    return {
        "matmul": matmul,
        "attention": per_key * full * length / 2,
        # Two passes (LSE, scores) over causal keys, forward only: 2 * 2*H*dh * T/2.
        "selection": selects * 2 * cfg.num_heads * cfg.head_dim * length,
        "sparse": per_key * (layout.count("S") * cfg.window + layout.count("P") * (cfg.window + cfg.topk)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--act-kib", type=float, default=160.0,
                        help="saved activations per token per layer without recompute (KiB)")
    parser.add_argument("--kept-kib", type=float, default=42.0,
                        help="peak activation per token per layer with selective recompute (KiB; measured "
                             "by measure.py at 32k, incl. the backward working set)")
    parser.add_argument("--static-gb", type=float, default=45.0, help="params+grads+optimizer per GPU")
    parser.add_argument("--gpus", type=int, default=40)
    args = parser.parse_args()
    cfg = hybrid_config(28, VARIANTS["final_v2"] | {"optimizer_layout": "qwen", "gated_norm": True},
                        vocab_size=151_936)
    with torch.device("meta"):
        model = HybridCED(cfg)
    layers, kv_bytes = cfg.num_layers, 2 * cfg.global_kv_heads * cfg.head_dim * 2
    full_layers = cfg.layout.count("F") + cfg.layout.count("G")
    selects = sum(layer.attention.selects for layer in model.layers)

    print("| Stage | T | CP | FLOPs/token (model conv.) | causal | attn share | tok/s/GPU | step (s) | steps | "
          "stage hours | MFU (conv.) | MFU (causal) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    memory = []
    for name, length, cp, sequences, tokens in STAGES:
        parts = breakdown(model, length)
        causal = sum(parts.values())
        convention = model.estimate_flops(length)
        compute = sum(parts[k] / (EFFICIENCY[k] * PEAK) for k in parts)
        compute += parts["matmul"] / 3 / (EFFICIENCY["matmul"] * PEAK)  # selective recompute: fwd again
        local = length // cp
        comm = 0.0
        if cp > 1:
            # Per sequence per F/G layer: KV all-gather fwd + reduce-scatter bwd, and the query /
            # output exchange (fwd) plus their gradients (bwd), each H*dh BF16 per local token.
            gather = 2 * full_layers * kv_bytes * length * (cp - 1) / cp
            exchange = 4 * full_layers * cfg.num_heads * cfg.head_dim * 2 * local
            comm = (gather + exchange) / LINK / local
        seconds_per_token = compute + comm
        rate = 1 / seconds_per_token
        batch = sequences * length
        step = batch / (rate * args.gpus)
        steps = tokens / batch if tokens else float("nan")
        hours = steps * step / 3600 if tokens else float("nan")
        print(f"| {name} | {length:,} | {cp} | {convention / 1e9:.1f} G | {causal / 1e9:.1f} G | "
              f"{(parts['attention'] + parts['selection']) / causal:.0%} | {rate:,.0f} | {step:.1f} | "
              f"{steps:,.0f} | {hours:.1f} | {convention * rate / PEAK:.0%} | {causal * rate / PEAK:.0%} |")
        full_gb = local * layers * args.act_kib * 1024 / 1e9
        kept_gb = local * layers * args.kept_kib * 1024 / 1e9
        # Saved without recompute: gathered KV (full T) per F/G layer, selection indices per G layer.
        long_tensors = (full_layers * kv_bytes * length + selects * 4 * cfg.topk * local) / 1e9
        working = local * args.act_kib * 1024 / 1e9  # one layer's activations during recompute
        memory.append((name, length, cp, local, full_gb, kept_gb, long_tensors, working,
                       args.static_gb + kept_gb + long_tensors + working,
                       args.static_gb + long_tensors + 2 * working))
    print()
    print("| Stage | T | CP | tokens/GPU | no recompute | selective (kept) | KV + selection | one-layer working | "
          "total, selective | total, selective + Grace offload |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name, length, cp, local, full_gb, kept_gb, long_tensors, working, total, offload in memory:
        print(f"| {name} | {length:,} | {cp} | {local:,} | {full_gb:.0f} GB | {kept_gb:.0f} GB | "
              f"{long_tensors:.2f} GB | {working:.1f} GB | {total:.0f} GB | {offload:.0f} GB |")
    t = 262_144
    print()
    print(f"At 256k per sequence: G/F KV {kv_bytes * t / 2**20:.0f} MiB per layer x {full_layers}; "
          f"selection indices {4 * cfg.topk * t / 2**20:.0f} MiB per selecting layer x {selects}; "
          f"S halo {(cfg.window - 1) * 2 * cfg.swa_kv_heads * cfg.head_dim * 2 / 1024:.0f} KiB per layer per boundary.")


if __name__ == "__main__":
    main()
