"""Shapes, parameter counts and FLOPs per token for the scaling study (meta device, no GPU).

    uv run python scripts/scaling_v2/shapes.py                       # the width ladder, kda_final_relsfg
    uv run python scripts/scaling_v2/shapes.py --variant qwen3_moe --seq-len 4096
    uv run python scripts/scaling_v2/shapes.py --experts 256 --top-k 8 --expert-dim-frac 0.25 --json

Conventions (docs/scaling/method.md):
- ``params_active_nonembed``: every matmul weight a token touches (attention, routed experts x
  top_k / E, shared expert, router, mHC mixers, n-gram projections, readouts). Excludes the token
  embedding, the LM head and the n-gram lookup tables.
- ``params_total``: every parameter, tables included (memory). ``params_total_nonembed``: all
  expert weights, no tables / embedding / head.
- ``fwd_flops_per_token_nonembed``: 2 x active matmul params + attention mixing at ``seq_len``
  (full context for F/G, as in DeepSeek LLM's M and HybridCED.estimate_flops; window/top-k keys for
  P; chunk + state for K). No LM head. Training compute is C = 3 x this x tokens.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples"))

QWEN3_VOCAB = 151_936
QWEN3_EOS = 151_643

# width -> layers (head_dim 128, heads = width / 128). See docs/scaling/plan.md for the aspect-ratio
# argument (Marin's dim / (64 + 4 log2 dim - 9), rounded to the even depth our encoder/decoder split needs).
LADDER = {512: 6, 768: 8, 1024: 10, 1280: 14, 1536: 16, 1792: 18, 2048: 20}


def marin_layers(width):
    """Marin grug MoE heuristic: round(dim / (64 + 4 log2(dim) - 9))."""
    return round(width / (64 + 4 * math.log2(width) - 9))


def build_config(width, layers, variant="kda_final_relsfg", *, num_experts=None, top_k=None,
                 expert_dim=None, shared_expert_dim=None, extra=None):
    """A hybrid Config at an explicit width and depth, every width-tied field rescaled."""
    from arch_search import VARIANTS, hybrid_config

    if width % 128:
        raise ValueError("width must be a multiple of head_dim 128")
    heads = width // 128
    overrides = dict(VARIANTS[variant])
    overrides.pop("dense", None)
    width_fields = {
        "hidden_size": width, "num_heads": heads, "swa_kv_heads": math.gcd(heads, max(1, heads // 4)),
        "residual_rank": width // 8, "expert_dim": width // 4, "ngram_dim": width,
    }
    if overrides.pop("qwen3_kv", False):
        width_fields["global_kv_heads"] = heads
    for key, value in (("num_experts", num_experts), ("top_k", top_k), ("expert_dim", expert_dim),
                       ("shared_expert_dim", shared_expert_dim)):
        if value is not None:
            width_fields[key] = value
    kwargs = {"vocab_size": QWEN3_VOCAB, "eos_token_id": QWEN3_EOS}
    merged = overrides | width_fields | dict(extra or {})
    if "overrides.pop(\"width\"" in inspect.getsource(hybrid_config):  # the trainer's width override
        native = overrides | {"width": width} | {k: v for k, v in width_fields.items()
                                                 if k in ("num_experts", "top_k", "shared_expert_dim")}
        if expert_dim is not None:
            native["expert_dim"] = expert_dim
        return hybrid_config(layers, native | dict(extra or {}), **kwargs)
    return hybrid_config(layers, merged, **kwargs)


def stats(cfg, seq_len=4096):
    import torch

    from ohara.models.hybrid import HybridCED

    with torch.device("meta"):
        model = HybridCED(cfg)
    counts = model.num_scaling_params()
    train_flops = model.estimate_flops(seq_len)  # fwd+bwd, includes lm_head (and MTP if any)
    head = counts["lm_head"]
    mtp_matmul = 0
    if model.mtp is not None:
        mtp_matmul = cfg.mtp_steps * (model._matmul_parameters([model.mtp], active=True) + head)
    active = counts["active_transformer_matrices"]
    fwd_nonembed = train_flops / 3 - 2 * head - 2 * mtp_matmul
    attention_fwd = fwd_nonembed - 2 * active
    return {
        "width": cfg.hidden_size, "layers": len(cfg.layout), "layout": cfg.layout, "heads": cfg.num_heads,
        "head_dim": cfg.head_dim, "num_experts": cfg.num_experts, "top_k": cfg.top_k,
        "expert_dim": cfg.expert_dim, "shared_expert_dim": getattr(cfg, "shared_expert_dim", 0) or cfg.expert_dim,
        "seq_len": seq_len,
        "params_active_nonembed": active, "params_total_nonembed": counts["transformer_matrices"],
        "params_total": counts["total"], "params_embedding": counts["token_embeddings"], "params_lm_head": head,
        "params_ngram_tables": counts["ngram_tables"],
        "fwd_flops_per_token_nonembed": fwd_nonembed, "fwd_attention_flops_per_token": attention_fwd,
        "attention_flop_fraction": attention_fwd / fwd_nonembed,
        "fwd_flops_per_token_with_head": fwd_nonembed + 2 * head,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", default="kda_final_relsfg")
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--widths", default=",".join(map(str, LADDER)))
    parser.add_argument("--experts", type=int)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--expert-dim-frac", type=float, help="expert width as a fraction of model width")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    rows = []
    for width in map(int, args.widths.split(",")):
        layers = LADDER.get(width) or 2 * round(marin_layers(width) / 2)
        cfg = build_config(width, layers, args.variant, num_experts=args.experts, top_k=args.top_k,
                           expert_dim=round(width * args.expert_dim_frac) if args.expert_dim_frac else None)
        row = stats(cfg, args.seq_len)
        row["marin_layers"] = marin_layers(width)
        rows.append(row)
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    print("| width | layers (Marin) | heads | layout | active non-emb | total non-emb | total (all) | "
          "fwd GFLOP/tok | attn share |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['width']} | {r['layers']} ({r['marin_layers']}) | {r['heads']} | {r['layout']} | "
              f"{r['params_active_nonembed'] / 1e6:.1f}M | {r['params_total_nonembed'] / 1e6:.0f}M | "
              f"{r['params_total'] / 1e9:.2f}B | {r['fwd_flops_per_token_nonembed'] / 1e9:.3f} | "
              f"{r['attention_flop_fraction']:.0%} |")


if __name__ == "__main__":
    main()
