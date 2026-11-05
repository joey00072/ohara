"""Peak memory and step time of the d28 final_v2 hybrid at long context, one CP group.

Full depth and width; routed experts are cut to the local shard of EP=8 (32 of 256, top-8
unchanged, so per-token expert work is the same) and the n-gram tables to a small vocab;
the static memory of the real model is accounted separately (docs/pretrain/long_context.md).
Run with torchrun; the world is the CP group (the sequence is split over it).

    torchrun --nproc-per-node 2 scripts/long_context/measure.py --length 131072 --recompute selective
"""

import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
from arch_search import VARIANTS, hybrid_config  # noqa: E402

from ohara.distributed.context_parallel import ContextParallel, Local  # noqa: E402
from ohara.kernels.rope import YaRN  # noqa: E402
from ohara.models.hybrid import HybridCED  # noqa: E402
from ohara.pretrain import long_context as lc  # noqa: E402

PEAK = 2.5e15
GiB = 2**30


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, default=32_768)
    parser.add_argument("--recompute", default="selective", choices=["none", "selective"])
    parser.add_argument("--offload", action="store_true")
    parser.add_argument("--layout", default=None, help="override the d28 layout (e.g. a slice)")
    parser.add_argument("--experts", type=int, default=32)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--attention-backend", default="auto")
    parser.add_argument("--profile", action="store_true", help="print the top CUDA kernels of one step")
    parser.add_argument("--saved", action="store_true", help="print forward saved-for-backward bytes by shape")
    args = parser.parse_args()

    distributed = "WORLD_SIZE" in os.environ
    if distributed:
        dist.init_process_group("nccl")
    rank = dist.get_rank() if distributed else 0
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    context = ContextParallel(dist.group.WORLD) if distributed and dist.get_world_size() > 1 else Local()

    overrides = VARIANTS["final_v2"] | {"optimizer_layout": "qwen", "gated_norm": True,
                                        "num_experts": args.experts, "ngram_vocab": 10_007,
                                        "quantile_balancing": False, "attention_backend": args.attention_backend}
    cfg = hybrid_config(28, overrides, vocab_size=151_936)
    if args.layout:
        cfg = type(cfg)(**(vars(cfg) | {"layout": args.layout, "encoder_layers": args.layout.index("G"),
                                        "ngram_layers": (2,)}))
    torch.manual_seed(0)
    model = HybridCED(cfg).cuda()
    local = args.length // context.size
    tokens = torch.randint(1, cfg.vocab_size, (1, args.length), device="cuda")
    tokens, targets = context.shard(tokens), context.shard(tokens.roll(-1, 1))
    scaling = YaRN(factor=64, original_length=4096)

    forward_peak = []

    def step(hooks=None):
        with torch.autocast("cuda", torch.bfloat16), hooks or contextlib.nullcontext():
            loss = lc.forward(model, tokens, targets, context, scaling, recompute=args.recompute,
                              offload=args.offload, loss_chunk_size=4096).loss
        forward_peak.append(torch.cuda.max_memory_allocated())
        loss.backward()
        return loss

    times = []
    for i in range(args.steps + 1):
        if i == 1:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
        torch.cuda.synchronize()
        start = time.perf_counter()
        loss = step()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
        if rank == 0:
            print(f"step {i} {times[-1]:.2f}s loss {loss.item():.3f} host {_rss() / GiB:.1f} GiB", flush=True)
    peak = torch.cuda.max_memory_allocated()
    if args.saved:
        tally, seen = {}, set()

        def pack(t):
            storage = t.untyped_storage()
            if t.is_cuda and storage.data_ptr() not in seen:
                seen.add(storage.data_ptr())
                key = f"{tuple(t.shape)} {str(t.dtype)[6:]}"
                count, total = tally.get(key, (0, 0))
                tally[key] = (count + 1, total + storage.nbytes())
            return t

        step(torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t))  # forward only
        if rank == 0:
            for key, (count, total) in sorted(tally.items(), key=lambda kv: -kv[1][1])[:25]:
                print(f"saved {total / GiB:7.2f} GiB  x{count:3d}  {key}")
            print(f"saved total {sum(t for _, t in tally.values()) / GiB:.2f} GiB", flush=True)
    if args.profile:
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            step()
            torch.cuda.synchronize()
        if rank == 0:
            print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=30, max_name_column_width=70))
    seconds = sorted(times[1:])[len(times[1:]) // 2]
    flops = model.estimate_flops(args.length)  # per token, F/G over all T keys
    full = sum(kind in "FG" for kind in cfg.layout)
    causal = flops - 6 * cfg.num_heads * cfg.head_dim * args.length * full
    result = dict(length=args.length, cp=context.size, tokens_per_gpu=local, layout=cfg.layout,
                  recompute=args.recompute, offload=args.offload, experts=args.experts,
                  step_s=round(seconds, 3), tok_s_gpu=round(local / seconds),
                  params_grads_gib=round(base / GiB, 2), peak_gib=round(peak / GiB, 2),
                  activation_gib=round((peak - base) / GiB, 2),
                  forward_activation_gib=round((forward_peak[1] - base) / GiB, 2),
                  mfu=round(flops * local / seconds / PEAK, 4), mfu_causal=round(causal * local / seconds / PEAK, 4),
                  host_rss_gib=round(_rss() / GiB, 1))
    if rank == 0:
        print("RESULT " + json.dumps(result), flush=True)
    if distributed:
        dist.destroy_process_group()


def _rss():
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) * 1024 for line in f if line.startswith("VmRSS"))


if __name__ == "__main__":
    main()
