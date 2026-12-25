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
from huggingface_hub import hf_hub_download
from torch import nn
from torch.utils.data import DataLoader, IterableDataset

from ohara.models.hybrid import Config, HybridCED
from ohara.models.hybrid.model import ShortConv
from ohara.modules.moe import apply_qb_update
from ohara.optimizer import build_muon_adamw
from ohara.runtime import EngineConfig, OharaEngine, PrecisionConfig, PrecisionMode
from ohara.scaling import CosineWeightDecayScheduler, MuonMomentumScheduler, WarmupStableDecayScheduler
from ohara.pretrain.zephon_data import qwen3_tokenizer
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
# Short-convolution ablation (Inkling 2 / Canon layers) on final_v2, each with and without RoPE
# ("nope": rotary_dim=0, no positions in any layer; the convolutions are then the only local order signal).
for _name, _conv in {"": "none", "_kv": "kv", "_canon": "canon", "_post": "post", "_allconv": "kv+canon+post"}.items():
    VARIANTS[f"conv{_name or '_base'}"] = VARIANTS["final_v2"] | {"short_conv": _conv}
    VARIANTS[f"conv{_name or '_base'}_nope"] = VARIANTS["final_v2"] | {"short_conv": _conv, "rotary_dim": 0}
# Inkling's learned relative logits on every attention layer, with and without RoPE / convolutions.
for _name in ("base", "allconv", "base_nope", "allconv_nope"):
    VARIANTS[f"rel_{_name}"] = VARIANTS[f"conv_{_name}"] | {"rel_bias": True}
# No-RoPE knobs on the full Inkling recipe: bias over the whole 2k context on F/G/P, a wider mixing
# vector, and Inkling-like wider S windows (the window also sets the S layers' bias extent).
VARIANTS["rel_allconv_nope_ext2k"] = VARIANTS["rel_allconv_nope"] | {"rel_extent": 2048}
VARIANTS["rel_allconv_nope_r32"] = VARIANTS["rel_allconv_nope"] | {"rel_dim": 32}
VARIANTS["rel_allconv_nope_w512"] = VARIANTS["rel_allconv_nope"] | {"window": 512}
VARIANTS["rel_allconv_nope_w1024"] = VARIANTS["rel_allconv_nope"] | {"window": 1024}
# Convolutions in the encoder only (plus G layers' kv conv, which reads the encoder output): the
# decoder-skipping prefill stays exact.
VARIANTS["conv_allconv_enc"] = VARIANTS["conv_allconv"] | {"short_conv_scope": "encoder"}
VARIANTS["rel_allconv_nope_enc"] = VARIANTS["rel_allconv_nope"] | {"short_conv_scope": "encoder"}
# KDA encoder (S -> K), each against its SWA counterpart: conv_base, conv_allconv_enc, rel_base_nope,
# rel_allconv_nope_enc. KDA keeps its own q/k/v convolutions in every variant.
for _name, _swa in {"base": "conv_base", "allconv_enc": "conv_allconv_enc", "base_nope": "rel_base_nope",
                    "allconv_nope_enc": "rel_allconv_nope_enc"}.items():
    VARIANTS[f"kda_{_name}"] = VARIANTS[_swa] | {"encoder_kda": True}
# Full attention (F/G/P) is always NoPE from here on ("nope" = no positional encoding). SWA layers keep
# RoPE unless the name says nope; K layers never have positions. "conv" = encoder-only kv+canon+post;
# "rel" = Inkling relative logits on every softmax-attention layer.
_NOPE_FULL = {"global_rope": False}
_CONV_ENC = {"short_conv": "kv+canon+post", "short_conv_scope": "encoder"}
VARIANTS["swa_base"] = VARIANTS["final_v2"] | _NOPE_FULL  # S RoPE, F/G/P NoPE (HySparse2-style)
VARIANTS["swa_conv"] = VARIANTS["swa_base"] | _CONV_ENC
VARIANTS["swa_rel_nope"] = VARIANTS["rel_base_nope"]
VARIANTS["swa_rel_conv_nope"] = VARIANTS["rel_allconv_nope_enc"]
VARIANTS["kda_nope"] = VARIANTS["swa_base"] | {"encoder_kda": True}  # no RoPE left anywhere
VARIANTS["kda_conv_nope"] = VARIANTS["kda_nope"] | _CONV_ENC
VARIANTS["kda_rel_nope"] = VARIANTS["kda_base_nope"]
VARIANTS["kda_rel_conv_nope"] = VARIANTS["kda_allconv_nope_enc"]
# Selected architecture (Nov 14): KDA encoder + encoder convs, NoPE everywhere with relative logits,
# both n-gram modules in the encoder so prefill can skip the decoder. "_relsfg": P layers keep the
# Triton sparse kernel without the bias (the fast path); "_ngdec": the old decoder n-gram placement.
VARIANTS["kda_final"] = VARIANTS["kda_rel_conv_nope"] | {"ngram_layers": "encoder_two"}
VARIANTS["kda_final_relsfg"] = VARIANTS["kda_final"] | {"rel_layers": "SFG"}
# Qwen3 reference in the same framework (same trainer, data, optimizer and MoE): every layer full
# causal attention with its own GQA KV, full-head RoPE theta 1e6, QK-norm, no output gate, plain
# pre-norm residual, no n-gram / MTP / convolutions. "qwen3_kv": KV heads = query heads (MHA).
VARIANTS["qwen3"] = {"layout": "full", "bridge": "none", "residual": "plain", "global_rope": True,
                     "rotary_dim": 128, "rope_theta": 1_000_000.0, "attn_output_gate": False,
                     "ngram_layers": (), "mtp_steps": 0, "qwen3_kv": True}
# MoE for the scaling comparison (both architectures): DeepSeek-style fine-grained routed experts
# (128, top-8, hidden/4 wide) plus the always-on shared expert, quantile balancing.
_DSMOE = {"num_experts": 128, "top_k": 8, "quantile_balancing": True}
# Without the n-gram lookup tables (excluded from N; this isolates their share of any gap to Qwen3).
VARIANTS["kda_final_nong"] = VARIANTS["kda_final"] | {"ngram_layers": ()}
VARIANTS["kda_final_relsfg_nong"] = VARIANTS["kda_final_relsfg"] | {"ngram_layers": ()}
# Speed attribution (one component at a time on swa_base): fused relative logits on S/F/G, encoder
# convolutions, then the KDA encoder.
VARIANTS["speed_swa_rel"] = VARIANTS["swa_base"] | {"rel_bias": True, "rel_layers": "SFG", "rotary_dim": 0}
VARIANTS["speed_swa_conv"] = VARIANTS["swa_base"] | {"short_conv": "kv+canon+post", "short_conv_scope": "encoder"}
for _name in ("qwen3", "kda_final", "kda_final_relsfg", "kda_final_nong", "kda_final_relsfg_nong"):
    VARIANTS[f"{_name}_moe"] = VARIANTS[_name] | _DSMOE
# Stage-1 architecture with the scaling study's MoE (128 experts instead of its 256): the comparison arm.
VARIANTS["final_v2_moe"] = VARIANTS["final_v2"] | _DSMOE
for _name in [name for name in VARIANTS if name.startswith(("conv_", "rel_", "kda_", "swa_", "qwen3"))]:
    VARIANTS[f"{_name}_dense"] = VARIANTS[_name] | {"dense": True}  # fast screen: dense FFN, no MoE


def layout_for(depth, encoder_global_every=8, decoder_global_every=6):
    """Encoder ends in F with one F per ``encoder_global_every``; decoder blocks are G then P's."""
    encoder = depth // 2
    enc = "".join("F" if (encoder - 1 - i) % encoder_global_every == 0 else "S" for i in range(encoder))
    dec = "".join("G" if i % decoder_global_every == 0 else "P" for i in range(depth - encoder))
    return enc + dec, encoder


def hybrid_config(depth, overrides=None, *, vocab_size=50_304, eos_token_id=50_256, backend="cuda"):
    """``depth`` layers (even: half encoder, half decoder). The width is ``64 * depth`` unless the
    override ``width`` sets it (real shapes, e.g. the Marin ladder's 1024 wide x 10 layers); heads are
    ``width / 128`` (head_dim 128), an even number >= 4 when ``width`` is given. Everything else derives from the width
    (experts width / 4, residual rank width / 8, n-gram width) unless overridden."""
    if depth < 4 or depth % 2:
        raise ValueError("depth must be even and at least 4")
    overrides = dict(overrides or {})
    width = overrides.pop("width", None)
    if width is not None and (width % 128 or width // 128 < 4 or (width // 128) % 2):
        raise ValueError(f"width {width} must be 128 x an even head count >= 4 (head_dim 128)")
    hidden = int(width) if width is not None else 64 * depth  # the depth-tied sweep shapes (any head count)
    if overrides.pop("dense", False):
        # One always-on expert as wide as the default top-8 of hidden/4 experts: a dense FFN with the
        # same active width (plus the shared expert), no routing or balancing.
        overrides |= {"num_experts": 1, "top_k": 1, "expert_dim": 2 * hidden, "quantile_balancing": False,
                      "router_aux_coef": 0.0}
    heads = hidden // 128
    layout, encoder = layout_for(depth, overrides.pop("encoder_global_every", 8),
                                 overrides.pop("decoder_global_every", 6))
    if overrides.pop("qwen3_kv", False):
        overrides["global_kv_heads"] = heads  # full MHA at every size (GQA ratios break on odd head counts)
    if overrides.pop("encoder_kda", False):
        # Kimi Delta Attention (K) in place of every encoder sliding-window (S) layer.
        layout = layout[:encoder].replace("S", "K") + layout[encoder:]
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
        "encoder_two": (2, encoder),  # both modules in the encoder: decoder-skipping prefill stays exact
    }
    if isinstance(overrides.get("ngram_layers"), str):
        overrides["ngram_layers"] = named_ngram_layers[overrides["ngram_layers"]]
    values = dict(
        vocab_size=vocab_size, hidden_size=hidden, layout=layout, encoder_layers=encoder,
        num_heads=heads, head_dim=128, swa_kv_heads=math.gcd(heads, max(1, heads // 4)),
        global_kv_heads=1, rotary_dim=32, window=128, topk=256,
        branches=4, residual_rank=hidden // 8,
        num_experts=64, top_k=8, expert_dim=hidden // 4, quantile_balancing=True,
        ngram_layers=(2,), ngram_vocab=97_649, ngram_heads=4, ngram_dim=hidden, eos_token_id=eos_token_id,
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
    cfg = hybrid_config(args.depth, overrides, **vocabulary(args))
    counts, flops_per_token = model_stats(cfg, args.seq_len)
    # An explicit layout string fits one depth only; the reference keeps its default layout.
    explicit = isinstance(overrides.get("layout"), str) and set(overrides["layout"]) <= set("SFGP")
    reference_overrides = {k: v for k, v in overrides.items() if not (explicit and k in ("layout", "encoder_layers"))}
    reference, _ = model_stats(hybrid_config(REFERENCE_DEPTH, reference_overrides, **vocabulary(args)), args.seq_len)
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


ZEPHON_VAL_SEED = 1234  # fixed validation sample for every --loader zephon run
QWEN3_TOKENIZER = "Qwen/Qwen3-0.6B-Base"  # production tokenizer: EOS <|endoftext|> 151643, 151936-row embedding


def vocabulary(args):
    """Model vocabulary and EOS: Qwen3's under the Zephon loader, gpt-neo's for the token bins."""
    if getattr(args, "loader", "tokenbin") == "zephon":
        return {"vocab_size": 151_936, "eos_token_id": 151_643}
    return {"vocab_size": 50_304, "eos_token_id": 50_256}


class ZephonStream(IterableDataset):
    """(inputs, targets) micro-batches from a Zephon streaming pipeline over a directory of raw
    Parquet shards (``ohara.pretrain.zephon_data.ZephonBatches``, single process). Each ``iter()``
    builds a fresh pipeline from ``seed``, so iterating again replays the same sequence of batches."""

    def __init__(self, directory, seq_len, micro_batch, seed, tokenizer, workers):
        self.directory, self.seq_len, self.micro_batch = directory, seq_len, micro_batch
        self.seed, self.tokenizer, self.workers = seed, tokenizer, workers

    def __iter__(self):
        from ohara.pretrain.zephon_data import ZephonBatches

        spec = {"sources": {"climbmix": self.directory}, "formats": {"climbmix": "parquet"},
                "phases": [{"start_tokens": 0, "weights": {"climbmix": 1.0}}]}
        loader = ZephonBatches(spec, self.seq_len, self.micro_batch, 0, 1, seed=self.seed, mode="streaming",
                               tokenizer=self.tokenizer, workers=self.workers, run_id=f"arch-{self.seed}")
        try:
            while True:
                yield loader.next_batch()
        finally:
            loader.close()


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
        tokenizer = (qwen3_tokenizer(hf_hub_download(QWEN3_TOKENIZER, "tokenizer.json")) if args.loader == "zephon"
                     else get_tokenizer(hf_name=args.tokenizer, prefer_hf=True))
        cfg = hybrid_config(args.depth, overrides_for(args), **vocabulary(args))
        hybrid = HybridCED(cfg)
        if args.compile:
            # Everything but the experts: the MoE router recompiles as its quantile buffer grows.
            for layer in hybrid.layers:
                layer.attention.compile()  # K layers: fla's chunk_kda is excluded (torch.compiler.disable)
            for module in hybrid.modules():
                if isinstance(module, ShortConv):  # canon/post convolutions live outside attention
                    module.compile()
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
        if args.loader == "zephon":
            # Zephon streaming: raw Parquet, online Qwen3 tokenization (EOS after every document),
            # packed to seq_len + 1. Training follows the run seed; validation uses one fixed seed, so
            # every run (any seed, any architecture) is scored on the same sequences, every pass.
            loaders = [
                DataLoader(ZephonStream(directory, plan["sequence_length"], plan["device_batch_size"],
                                        seed, tokenizer, args.zephon_workers),
                           batch_size=None, pin_memory=True)
                for seed, directory in ((args.seed, args.zephon_train), (ZEPHON_VAL_SEED, args.zephon_val))
            ]
        else:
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
    parser.add_argument("--loader", choices=("tokenbin", "zephon"), default="tokenbin",
                        help="tokenbin: --dataset/{train,validation}.bin; zephon: raw Parquet dirs, Qwen3 tokenizer")
    parser.add_argument("--zephon-train", help="directory of raw training Parquet shards (--loader zephon)")
    parser.add_argument("--zephon-val", help="directory of raw validation Parquet shards (--loader zephon)")
    parser.add_argument("--zephon-workers", type=int, default=8, help="Zephon tokenization workers")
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
