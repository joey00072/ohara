"""Locate the GPU-only decode mismatch (INCIDENTS E7): KV-cache decode vs full recompute on CUDA.

    python scripts/sft/smoke/diag_decode_gpu.py [--length 400] [--split 360]

A random-weight HybridCED with the production layout and attention hyperparameters (layout, encoder
split, window 128, top-k 256, bridge=last, GatedNorm, mHC, fused norm/RoPE, n-gram modules at 2/16,
quantile-balanced top-8 MoE) at narrow width, FP32 masters under BF16 autocast (as serving). For each
variant it prefills ``split`` tokens, decodes the rest one token at a time, and compares every
position's logits with ``model(tokens)``:

- ``cuda``: every CUDA kernel (the failing configuration);
- ``ref-mhc`` / ``ref-ngram`` / ``ref-moe`` / ``ref-attn``: one kernel family swapped for its reference;
- ``ref-all``: every family on its reference path.

The family whose swap removes the decode error is the bug. CPU: decode equals recompute (max error
~2e-6 at these hyperparameters, see tests/test_decode.py), so only GPU kernels can differ.
One GPU, a few minutes, < 10 GB.
"""

from __future__ import annotations

import argparse
import contextlib
import sys
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from ohara.kernels import mhc  # noqa: E402
from ohara.kernels import ngram as ngram_kernels  # noqa: E402
from ohara.models.hybrid import Config, HybridCED  # noqa: E402
from ohara.models.hybrid.decode import Decoder  # noqa: E402


def config(backend="cuda", attention_backend="triton"):
    return Config(vocab_size=4096, hidden_size=256, layout="SSSSSFSSSSSSSFGPPPPPGPPPPPGP", encoder_layers=14,
                  num_heads=2, head_dim=128, swa_kv_heads=1, global_kv_heads=1, rotary_dim=32, global_rope=True,
                  window=128, topk=256, bridge="last", decoder_local="forced", residual="mhc_identity", branches=4,
                  residual_rank=32, gated_norm=True, optimizer_layout="qwen", fused_norm_rope=True,
                  ngram_layers=(2, 16), ngram_dim=256, ngram_vocab=1009, ngram_heads=4, num_experts=16, top_k=8,
                  expert_dim=128, quantile_balancing=True, mtp_steps=0, eos_token_id=5, backend=backend,
                  attention_backend=attention_backend)


def build(cfg, seed=0):
    torch.manual_seed(seed)
    model = HybridCED(cfg).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.dim() <= 2:
                parameter.add_(torch.randn_like(parameter) * 0.1)
        for module in model.modules():
            if hasattr(module, "router_bias"):
                module.router_bias.normal_(0, 0.1)
    return model.cuda()


def compare(model, tokens, split, max_keys):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(tokens[None])
        ref = (out.logits if hasattr(out, "logits") else out[0])[0].float()
        decoder = Decoder(model)
        cache = decoder.new_cache(rows=1, max_len=max_keys, dtype=torch.bfloat16)
        hidden = decoder.prefill(cache, tokens[None, :split], row=0, start=0)
        got = [decoder.logits(hidden)[0].float()]
        active = torch.ones(1, dtype=torch.bool, device="cuda")
        for t in range(split, tokens.numel()):
            hidden = decoder.decode(cache, tokens[t:t + 1], active, max_keys=max_keys)
            got.append(decoder.logits(hidden).float())
        got = torch.cat(got)
    err = (got - ref).abs().max(-1).values
    scale = ref.abs().max().item()
    agree = (got.argmax(-1) == ref.argmax(-1)).float()
    return {"prefill_err": err[:split].max().item() / scale, "decode_err": err[split:].max().item() / scale,
            "prefill_argmax": agree[:split].mean().item(), "decode_argmax": agree[split:].mean().item()}


def compare_rows(model, prompts, steps, max_len):
    """Engine-like (ohara.serve): each prompt prefilled into its own row, then batched teacher-forced
    decode of all rows together; per-row max error (relative) and argmax agreement vs full forward."""
    rows = len(prompts)
    generator = torch.Generator().manual_seed(9)
    conts = [torch.randint(6, 4096, (steps,), generator=generator).cuda() for _ in range(rows)]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        decoder = Decoder(model)
        cache = decoder.new_cache(rows=rows, max_len=max_len, dtype=torch.bfloat16)
        got = [[] for _ in range(rows)]
        for r, prompt in enumerate(prompts):
            cache.reset(r)
            hidden = decoder.prefill(cache, prompt[None], row=r, start=0)
            got[r].append(decoder.logits(hidden[:, -1]).float())
        active = torch.ones(rows, dtype=torch.bool, device="cuda")
        for step in range(steps):
            hidden = decoder.decode(cache, torch.stack([c[step] for c in conts]), active, max_keys=max_len)
            logits = decoder.logits(hidden).float()
            for r in range(rows):
                got[r].append(logits[r:r + 1])
        out = []
        for r, prompt in enumerate(prompts):
            full = torch.cat((prompt, conts[r]))
            result = model(full[None])
            ref = (result.logits if hasattr(result, "logits") else result[0])[0].float()
            ref = ref[len(prompt) - 1:len(prompt) + steps]
            mine = torch.cat(got[r])
            err = (mine - ref).abs().max().item() / ref.abs().max().item()
            agree = (mine.argmax(-1) == ref.argmax(-1)).float().mean().item()
            out.append(f"r{r}:{err:.1e}/{agree:.2f}")
    return " ".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--length", type=int, default=400)
    ap.add_argument("--split", type=int, default=360)
    ap.add_argument("--variants", default="", help="comma list (default: all)")
    args = ap.parse_args(argv)
    assert torch.cuda.is_available(), "needs a GPU"
    tokens = torch.randint(6, 4096, (args.length,), generator=torch.Generator().manual_seed(3)).cuda()
    max_keys = args.length + 8

    def ref_moe(model):
        for module in model.modules():
            if hasattr(module, "routed") and hasattr(module, "backend"):
                module.backend = "torch"

    variants = {
        "cuda": ({}, None),
        "ref-mhc": ({"mhc": True}, None),
        "ref-ngram": ({"ngram": True}, None),
        "ref-moe": ({}, ref_moe),
        "ref-attn": ({"attn": True}, None),
        "ref-all": ({"mhc": True, "ngram": True, "attn": True}, ref_moe),
    }
    print(f"length {args.length}, prefill {args.split}, decode {args.length - args.split} tokens; errors relative "
          f"to max |logit|", flush=True)
    if args.variants:
        variants = {k: v for k, v in variants.items() if k in args.variants.split(",")}
    for name, (patches, fix) in variants.items():
        cfg = config(attention_backend="torch" if patches.get("attn") else "triton")
        model = build(cfg)
        if fix:
            fix(model)
        with contextlib.ExitStack() as stack:
            if patches.get("mhc"):
                stack.enter_context(mock.patch.object(mhc, "supported", lambda residual: False))
            if patches.get("ngram"):
                stack.enter_context(mock.patch.object(ngram_kernels, "supported", lambda residual: False))
            try:
                result = compare(model, tokens, args.split, max_keys)
                lengths = (420, 380, 455, 300, 512, 401)
                prompts = [torch.randint(6, 4096, (n,), generator=torch.Generator().manual_seed(n)).cuda()
                           for n in lengths]
                rows = compare_rows(model, prompts, 12, 600)
            except Exception as e:  # noqa: BLE001
                result, rows = {"error": repr(e)[:300]}, ""
        print(f"{name:10s} single-row {result}", flush=True)
        print(f"{'':10s} multi-row (err/argmax) {rows}", flush=True)


if __name__ == "__main__":
    main()
