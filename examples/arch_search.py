"""Iso-FLOP architecture search for the hybrid causal encoder-decoder (ohara.models.hybrid).

Same data, tokenizer, schedule, MoE (64 experts, top-8 + shared, quantile
balancing) and nanochat optimizer rules as scaling_qwen_next.py, so results
sit on the same curves. Depth is the size dial; ``--set key=value`` changes
any hybrid Config field, and a named ``--variant`` is a stored set of them.

    uv run python examples/arch_search.py plan --variant base --flops-budget 1e17 --depth 8
    uv run python examples/arch_search.py train --variant mhc --flops-budget 1e17 --depth 8 \\
        --dataset data/scaling_fineweb --results-dir results/arch
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import time
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from ohara.models.hybrid import Config, HybridCED
from ohara.modules.moe import apply_qb_update
from ohara.optimizer import build_muon_adamw
from ohara.runtime import EngineConfig, OharaEngine, PrecisionConfig, PrecisionMode
from ohara.scaling import CosineWeightDecayScheduler, MuonMomentumScheduler, WarmupStableDecayScheduler
from ohara.tokenbin import TokenBinDataset
from ohara.tokenizer import get_token_bytes, get_tokenizer
from ohara.trainer import Trainer

REFERENCE_DEPTH = 12
REFERENCE_BATCH_SIZE = 2**19
GB300_BF16_PEAK = 2.5e15

VARIANTS = {
    # HySparse2-style: SWA encoder ending in full attention, bridged G + forced-window
    # token-sparse decoder, Qwen gated 4-branch residual, one n-gram module.
    "base": {},
    "mhc": {"residual": "mhc"},
    "mhc_identity": {"residual": "mhc_identity"},
    "plain": {"residual": "plain"},
    "bridge_last": {"bridge": "last"},  # DeepSeek-V4.1 CED: all G layers read the encoder output.
    "bridge_none": {"bridge": "none"},  # No encoder-decoder split: G layers make their own KV.
    "local_gated": {"decoder_local": "gated"},  # Separate own-KV SWA branch in G/P layers.
    "window64": {"window": 64},
    "topk128": {"topk": 128},
    "topk512": {"topk": 512},
    "dense_decoder": {"topk": 4096},  # Sparse layers see every causal token: sparsity's cost.
    "ngram2": {"ngram_layers": "two"},  # DeepSeek-V4.1: a second n-gram module in the decoder.
    "no_ngram": {"ngram_layers": ()},
    "hybrid_swa": {"layout": "swa_only"},  # MiMo-V2 Hybrid SWA: S/F everywhere, no bridging or reuse.
    # DeepSeek-V4.1 CED: two SWA layers, then global attention in every layer (F/G + reuse groups),
    # decoder global KV from the final encoder state, and an own-KV SWA branch in every decoder layer.
    "ced": {"layout": "deepseek", "bridge": "last", "decoder_local": "gated"},
    # The same model without the encoder-decoder split: every G layer projects its own KV.
    "no_ced": {"layout": "deepseek", "bridge": "none", "decoder_local": "gated"},
    "full_attention": {"layout": "full", "bridge": "none"},  # Every layer full attention, own KV.
    # Round-1 winners together: gated own-KV SWA in the decoder, identity-mixing mHC,
    # CED bridging from the encoder output, and a second n-gram module.
    "combo": {"residual": "mhc_identity", "decoder_local": "gated", "bridge": "last", "ngram_layers": "two"},
    "combo_ds": {"residual": "mhc_identity", "decoder_local": "gated", "bridge": "last",
                 "ngram_layers": "two", "layout": "deepseek"},
    "full_attention_rope": {"layout": "full", "bridge": "none", "global_rope": True},
    "local_gated_rope": {"decoder_local": "gated", "global_rope": True},
    "combo_rope": {"residual": "mhc_identity", "decoder_local": "gated", "bridge": "last",
                   "ngram_layers": "two", "global_rope": True},
    # combo_rope plus the round-3 wins: 128 routed experts (same 8 active) and 4x n-gram tables.
    "final": {"residual": "mhc_identity", "decoder_local": "gated", "bridge": "last",
              "ngram_layers": "two", "global_rope": True, "num_experts": 128, "ngram_vocab": 390_001},
    "combo_sinkhorn": {"residual": "mhc", "decoder_local": "gated", "bridge": "last", "ngram_layers": "two"},
    # The 1e18-3e18 wins: 256 routed experts, 16x n-gram rows, and no MTP at these sizes. Decoder
    # local context comes from the forced window in the shared KV (HySparse2), not an own-KV SWA
    # branch: one KV cache per G block, at a measured +0.001-0.003 bpb cost at 16k-32k.
    "final_v2": {"residual": "mhc_identity", "decoder_local": "forced", "bridge": "last",
                 "ngram_layers": "two", "global_rope": True, "num_experts": 256, "ngram_vocab": 1_562_501,
                 "mtp_steps": 0},
}


def layout_for(depth, encoder_global_every=8, decoder_global_every=6):
    """Encoder ends in F with one F per ``encoder_global_every``; decoder blocks are G then P's."""
    encoder = depth // 2
    enc = "".join("F" if (encoder - 1 - i) % encoder_global_every == 0 else "S" for i in range(encoder))
    dec = "".join("G" if i % decoder_global_every == 0 else "P" for i in range(depth - encoder))
    return enc + dec, encoder


def hybrid_config(depth, overrides=None, *, vocab_size=50_304, backend="cuda"):
    if depth < 4 or depth % 2:
        raise ValueError("depth must be even and at least 4")
    overrides = dict(overrides or {})
    hidden = 64 * depth
    heads = hidden // 128
    layout, encoder = layout_for(depth, overrides.pop("encoder_global_every", 8),
                                 overrides.pop("decoder_global_every", 6))
    if overrides.get("layout") == "swa_only":
        # Hybrid SWA baseline: the same S/F pattern repeated, every layer its own KV.
        overrides["layout"] = layout[:encoder] + layout[:depth - encoder]
    if overrides.get("layout") == "deepseek":
        enc = ("SS" + "F" + "P" * (encoder - 3)) if encoder >= 3 else "S" * (encoder - 1) + "F"
        overrides["layout"] = enc + "".join("G" if i % 4 == 0 else "P" for i in range(depth - encoder))
    if overrides.get("layout") == "full":
        overrides["layout"] = "F" * depth
    named_ngram_layers = {
        "two": (2, encoder + 2),  # DeepSeek-V4.1: one module in the encoder, one in the decoder.
        "one": (2,),
        "decoder": (encoder + 2,),
        "four": tuple(range(2, depth + 1, depth // 4)),
    }
    if isinstance(overrides.get("ngram_layers"), str):
        overrides["ngram_layers"] = named_ngram_layers[overrides["ngram_layers"]]
    values = dict(
        vocab_size=vocab_size, hidden_size=hidden, layout=layout, encoder_layers=encoder,
        num_heads=heads, head_dim=128, swa_kv_heads=math.gcd(heads, max(1, heads // 4)),
        global_kv_heads=1, rotary_dim=32, window=128, topk=256,
        branches=4, residual_rank=hidden // 8,
        num_experts=64, top_k=8, expert_dim=hidden // 4, quantile_balancing=True,
        ngram_layers=(2,), ngram_vocab=97_649, ngram_heads=4, ngram_dim=hidden, eos_token_id=50_256,
        backend=backend, mtp_steps=1,
    )
    return Config(**(values | overrides))


def model_stats(cfg, sequence_length):
    with torch.device("meta"):
        model = HybridCED(cfg)
    return model.num_scaling_params(), model.estimate_flops(sequence_length)


def overrides_for(args):
    overrides = dict(VARIANTS[args.variant])
    for item in args.set:
        key, value = item.split("=", 1)
        try:
            overrides[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            overrides[key] = value
    return overrides


def plan_run(args):
    """nanochat's rules: LR ~ sqrt(batch), weight decay ~ sqrt(batch) / horizon."""
    overrides = overrides_for(args)
    cfg = hybrid_config(args.depth, overrides)
    counts, flops_per_token = model_stats(cfg, args.seq_len)
    # An explicit layout string fits one depth only; the reference keeps its default layout.
    explicit = isinstance(overrides.get("layout"), str) and set(overrides["layout"]) <= set("SFGP")
    reference_overrides = {k: v for k, v in overrides.items() if not (explicit and k in ("layout", "encoder_layers"))}
    reference, _ = model_stats(hybrid_config(REFERENCE_DEPTH, reference_overrides), args.seq_len)
    batch = args.total_batch_size
    micro = args.device_batch_size * args.seq_len
    if batch % micro:
        raise ValueError("total batch size must be a whole number of micro-batches")
    iterations = max(1, round(args.flops_budget / (flops_per_token * batch)))
    lr_scale = math.sqrt(batch / REFERENCE_BATCH_SIZE)
    horizon = counts["active_effective"] / reference["active_effective"]
    return {
        "variant": args.variant, "overrides": {k: str(v) for k, v in overrides.items()},
        "layout": cfg.layout, "encoder_layers": cfg.encoder_layers,
        "flops_budget": args.flops_budget, "depth": args.depth, "sequence_length": args.seq_len,
        **{f"params_{key}": value for key, value in counts.items() if key != "effective"},
        "params_capacity_effective": counts["effective"],
        "params_effective": counts["active_effective"],
        "flops_per_token": flops_per_token,
        "total_batch_size": batch, "device_batch_size": args.device_batch_size,
        "grad_accum_steps": batch // micro, "num_iterations": iterations,
        "tokens_trained": iterations * batch,
        "actual_training_flops": flops_per_token * iterations * batch,
        "tokens_per_effective_param": iterations * batch / counts["active_effective"],
        "matrix_learning_rate": 0.02 * lr_scale,
        "embedding_learning_rate": 0.3 * lr_scale,
        "unembedding_learning_rate": 0.008 * lr_scale,
        "scalar_learning_rate": 0.5 * lr_scale,
        "weight_decay": 0.28 * lr_scale / horizon,
        "warmup_iters": max(1, min(40, round(0.1 * iterations))),
        "muon_momentum_warmup_iters": max(1, min(400, round(0.1 * iterations))),
    }


class SummedLoss(nn.Module):
    """HybridCED behind the summed-loss call ohara.trainer.Trainer makes."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.config = model.config

    def optimizer_roles(self):
        return self.model.optimizer_roles()

    def forward(self, tokens, targets, *, loss_chunk_size, ignore_index=-1, return_loss_details=False):
        if return_loss_details:
            logits = self.model(tokens).logits.float().flatten(0, 1)
            losses = F.cross_entropy(logits, targets.reshape(-1), ignore_index=ignore_index, reduction="none")
            return losses.sum(), losses, logits.argmax(-1)
        output = self.model(tokens, targets, loss_chunk_size=loss_chunk_size, ignore_index=ignore_index)
        return output.loss * (targets != ignore_index).sum()


def train(args):
    plan = plan_run(args)
    seed = "" if args.seed == 42 else f"+seed{args.seed}"
    recipe = "".join(f"+{name}={value:g}" if isinstance(value, float) else f"+{name}={value}"
                     for name, value, default in (("clip", args.grad_clip, 0.0), ("muon", args.muon_scale, "nanochat"),
                                                  ("lrx", args.matrix_lr_mult, 1.0)) if value != default)
    tag = (f"{args.variant}{'+' + '+'.join(args.set) if args.set else ''}{recipe}{seed}"
           f"_{args.flops_budget:g}_d{args.depth}")
    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / f"{tag}.json"
    if args.max_iters:
        plan["num_iterations"] = args.max_iters
    print(json.dumps(plan, indent=2), flush=True)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_float32_matmul_precision("high")
    with ExitStack() as cleanup:
        engine = OharaEngine(EngineConfig(precision=PrecisionConfig(mode=PrecisionMode.BF16_MIXED)))
        engine.launch()
        cleanup.callback(engine.close)
        tokenizer = get_tokenizer(hf_name=args.tokenizer, prefer_hf=True)
        cfg = hybrid_config(args.depth, overrides_for(args))
        hybrid = HybridCED(cfg)
        if args.compile:
            # Everything but the experts: the MoE router recompiles as its quantile buffer grows.
            for layer in hybrid.layers:
                layer.attention.compile()
                for mixer in (layer.attention_mixer, layer.expert_mixer):
                    mixer.read, mixer.write = torch.compile(mixer.read), torch.compile(mixer.write)
            for module in [*hybrid.ngrams, hybrid.readout, hybrid.encoder_readout]:
                if module is not None:
                    module.compile()
        model = engine.prepare(SummedLoss(hybrid))
        # Moonlight scaling multiplies each update by 0.2 * sqrt(max(A, B)); dividing the rate by
        # that factor at the reference width (768) keeps d12's step size where it was tuned.
        matrix_rate = plan["matrix_learning_rate"] * args.matrix_lr_mult
        if args.muon_scale == "moonlight":
            matrix_rate /= 0.2 * math.sqrt(768)
        optimizer = engine.prepare_optimizers(build_muon_adamw(
            model,
            matrix_learning_rate=matrix_rate,
            muon_update_scale=args.muon_scale,
            embedding_learning_rate=plan["embedding_learning_rate"],
            unembedding_learning_rate=plan["unembedding_learning_rate"],
            scalar_learning_rate=plan["scalar_learning_rate"],
            weight_decay=plan["weight_decay"],
        ))[0]
        corpus = Path(args.dataset)
        datasets = [
            TokenBinDataset(corpus / f"{split}.bin", max_length=plan["sequence_length"],
                            tokenizer=tokenizer, shuffle=split == "train", seed=args.seed)
            for split in ("train", "validation")
        ]
        loaders = [
            DataLoader(dataset, batch_size=plan["device_batch_size"], pin_memory=True,
                       generator=torch.Generator().manual_seed(args.seed + offset))
            for offset, dataset in enumerate(datasets)
        ]
        train_loader, val_loader = engine.prepare_dataloaders(*loaders)
        iterations = plan["num_iterations"]
        eval_batches = max(1, args.eval_tokens // (plan["device_batch_size"] * plan["sequence_length"]))
        momentum = MuonMomentumScheduler(max_iters=iterations, warmdown_ratio=0.65,
                                         warmup_iters=plan["muon_momentum_warmup_iters"])
        decay = CosineWeightDecayScheduler(weight_decay=plan["weight_decay"], max_iters=iterations)
        token_bytes = get_token_bytes(tokenizer, device=engine.device, cache_path=args.token_bytes_cache)
        token_bytes = F.pad(token_bytes, (0, cfg.vocab_size - token_bytes.numel()))
        trainer = Trainer(
            engine=engine, model=model, optimizer=optimizer,
            train_dataloader=train_loader, val_dataloader=val_loader,
            get_lr=WarmupStableDecayScheduler(
                learning_rate=matrix_rate, max_iters=iterations,
                warmup_iters=plan["warmup_iters"], warmdown_ratio=0.65, final_lr_fraction=0.05,
            ),
            get_optimizer_hparams=lambda step: {"momentum": momentum(step), "weight_decay": decay(step)},
            micro_batch=plan["grad_accum_steps"], max_iters=iterations, eval_iters=iterations,
            save_ckpt_iters=0, ignore_index=-1, print_every=10, eval_val_batches=eval_batches,
            eval_train_batches=0, grad_clip_norm=args.grad_clip or None, timing_warmup_steps=10,
            checkpoint_path=str(result_path.with_suffix(".pt")),
            token_bytes=token_bytes, apply_router_balancing=apply_qb_update, loss_chunk_size=512,
            flops_per_token=plan["flops_per_token"], peak_flops=GB300_BF16_PEAK,
        )
        started = time.perf_counter()
        trainer.train()
        wall_time = time.perf_counter() - started
        final = trainer.evaluate(trainer.val_dataloader, eval_batches)
        loads = torch.stack([m.expert_counts.float() for m in hybrid.modules() if hasattr(m, "expert_counts")])
        imbalance = (loads.amax(1) / loads.mean(1)).tolist()
        print(f"final val_loss={final['loss']:.4f} val_bpb={final['bpb']:.4f} "
              f"expert max/mean load: worst layer {max(imbalance):.3f}", flush=True)
        result = {
            **plan, "tag": tag, "config": asdict(cfg), "val_loss": final["loss"], "val_bpb": final["bpb"],
            "val_bits_per_token": final["bits_per_token"], "expert_load_max_over_mean": max(imbalance),
            "train_time_sec": wall_time, "step_time_sec": trainer.total_training_time_s,
            "timed_steps": trainer.timed_steps,
            "peak_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
        }
        result_path.write_text(json.dumps(result, indent=2) + "\n")


def describe(args):
    plan = plan_run(args)
    print(f"{args.variant} C={args.flops_budget:.0e} d={args.depth} layout={plan['layout']} "
          f"active N={plan['params_effective'] / 1e6:.1f}M total={plan['params_total'] / 1e6:.1f}M "
          f"FLOPs/token={plan['flops_per_token']:.3g} tokens={plan['tokens_trained'] / 1e6:.1f}M "
          f"iters={plan['num_iterations']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("plan", "train"))
    parser.add_argument("--variant", default="base", choices=sorted(VARIANTS))
    parser.add_argument("--set", action="append", default=[], help="Config override key=value")
    parser.add_argument("--flops-budget", type=float, default=1e17)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=2_048)
    parser.add_argument("--total-batch-size", type=int, default=131_072)
    parser.add_argument("--device-batch-size", type=int, default=16)
    parser.add_argument("--max-iters", type=int, default=0, help="override for smoke tests")
    parser.add_argument("--dataset", default="data/scaling_fineweb")
    parser.add_argument("--tokenizer", default="EleutherAI/gpt-neo-125m")
    parser.add_argument("--token-bytes-cache")
    parser.add_argument("--eval-tokens", type=int, default=2**20, help="fixed validation tokens (the sweep's d<=8 count)")
    parser.add_argument("--results-dir", default="scaling_results/arch")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compile", action="store_true", help="compile attention, residual mixers and n-gram modules")
    parser.add_argument("--grad-clip", type=float, default=0.0, help="gradient-norm clip; Qwen3.8 uses 0.5, 0 = off")
    parser.add_argument("--muon-scale", choices=("nanochat", "moonlight"), default="nanochat",
                        help="Muon update scaling: sqrt(max(1, rows/cols)) or 0.2 * sqrt(max(rows, cols))")
    parser.add_argument("--matrix-lr-mult", type=float, default=1.0, help="multiplier on the Muon matrix rate")
    args = parser.parse_args()
    {"plan": describe, "train": train}[args.action](args)


if __name__ == "__main__":
    main()
