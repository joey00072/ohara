"""Forward+backward timings of the selected architecture's mixers at real shapes (one GPU).

    uv run python scripts/ladder/bench_kernels.py --width 1024 --batch 12 --seq 4096

Times (ms, median of CUDA-event timings after warmup) for: plain causal attention (cuDNN), the
fused relative-logit attention (F/G layers), a KDA layer, and their pieces.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
from arch_search import VARIANTS, hybrid_config  # noqa: E402

from ohara.kernels import attention as kernels  # noqa: E402
from ohara.models.hybrid.model import Attention, KimiDelta, Pass  # noqa: E402


def timed(fn, warmup=3, iters=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        out.append(a.elapsed_time(b))
    return sorted(out)[len(out) // 2]


def fwd_bwd(module, *inputs):
    def run():
        with torch.autocast("cuda", torch.bfloat16):
            y = module(*inputs)
        y.float().sum().backward()
    return run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--layers", type=int, default=10)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--seq", type=int, default=4096)
    p.add_argument("--variant", default="kda_final_relsfg_moe")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--only", default="", help="comma list of rows to run")
    p.add_argument("--profile", default="", help="comma list of rows to print a kernel table for")
    args = p.parse_args()
    torch.manual_seed(0)
    cfg = hybrid_config(args.layers, VARIANTS[args.variant] | {"width": args.width, "optimizer_layout": "qwen",
                                                              "gated_norm": True}, vocab_size=151_936)
    dev = "cuda"
    B, T, H, D = args.batch, args.seq, cfg.num_heads, cfg.head_dim
    x = torch.randn(B, T, cfg.hidden_size, device=dev, requires_grad=True)
    state = Pass(T, torch.device(dev), cfg.window, 0, backend=cfg.attention_backend)
    state.encoder_output = x
    rows = {}
    q = torch.randn(B, T, H, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(B, T, 1, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    logits = torch.randn(B, H, T, cfg.rel_extent, device=dev, requires_grad=True)
    logits16 = None

    def causal():
        kernels.causal_attention(q, k, v, backend="sdpa").float().sum().backward()

    def rel(lg):
        def run():
            kernels.relative_bias_attention(q, k, v, lg).float().sum().backward()
        return run

    def split(lg):
        def run():
            kernels.relative_attention(q, k, v, lg).float().sum().backward()
        return run

    logits_bthe = logits.detach().transpose(1, 2).contiguous().requires_grad_()
    rows["attn_causal_sdpa"] = causal
    rows["attn_rel_flex_fp32"] = lambda: kernels.relative_bias_attention(q, k, v, logits, backend="flex").float().sum().backward()
    rows["attn_rel_split_fp32"] = split(logits_bthe)
    rows["attn_rel_split_bf16"] = split(logits_bthe.detach().bfloat16().requires_grad_())
    rows["attn_rel_split_fwd"] = lambda: kernels.relative_attention(q, k, v, logits_bthe)
    del rel, logits16
    for kind in ("F", "G"):
        layer = Attention(cfg, kind).to(dev)
        if args.compile:
            layer.compile()
        rows[f"layer_{kind}_rel"] = fwd_bwd(lambda x, layer=layer: layer(x, state), x)
    kda = KimiDelta(cfg).to(dev)
    kda.reset_parameters()
    if args.compile:
        kda.compile()
    rows["layer_K_kda"] = fwd_bwd(lambda x: kda(x, state), x)
    only = set(filter(None, args.only.split(",")))
    for name, fn in rows.items():
        if only and name not in only:
            continue
        try:
            ms = timed(fn)
            print(f"{name:28s} {ms:8.2f} ms", flush=True)
            if name in args.profile.split(","):
                from torch.profiler import ProfilerActivity, profile

                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    fn()
                    torch.cuda.synchronize()
                print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=15), flush=True)
        except Exception as e:  # report and continue
            print(f"{name:28s} FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)


if __name__ == "__main__":
    main()
