"""Model-level check (INCIDENTS P27): per-layer MoE routing vs position on one long document, native forward, 1 GPU.

    python -I long_route_check.py --code RUN/code --ckpt RUN/ckpt/step_N --shard DATA/tokens/longmino_128k/part-000 \\
        [--length 131072] [--window 32768] [--theta 0]

For every MoE layer, per position window: max expert load (count / mean, the trainer's moe_max_load), the fraction
of tokens whose top-1 expert is the window's most common one, and the mean cosine similarity of the MoE inputs to
their window mean (1.0 = all tokens identical). ``--theta``: override long_rope_theta (e.g. 0 to see stage-1 RoPE).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--shard", required=True, help="a part dir; the longest shard's first --length tokens are used")
    ap.add_argument("--length", type=int, default=131072)
    ap.add_argument("--window", type=int, default=32768)
    ap.add_argument("--theta", type=float, default=-1.0)
    args = ap.parse_args()
    sys.path.insert(0, args.code)
    from ohara.serve import load_model

    model, values, _ = load_model(args.ckpt, device="cuda:0")
    if args.theta >= 0:
        from ohara.kernels.rope import frequencies
        model.config.long_rope_theta = args.theta
        model._rope_frequencies_long = (frequencies(model.config.rotary_dim, args.theta).tolist()
                                        if args.theta and args.theta != model.config.rope_theta else None)
    print("long_rope_theta", model.config.long_rope_theta, "layout", model.config.layout, flush=True)
    shards = sorted(Path(args.shard).glob("*.bin"), key=lambda p: -p.stat().st_size)
    tokens = np.fromfile(shards[0], dtype=np.uint32, count=args.length + 1).astype(np.int64)
    eos = int(values.get("eos_token_id", 151643))
    print(f"shard {shards[0].name}: EOS positions in window {np.flatnonzero(tokens[:-1] == eos)[:10].tolist()}",
          flush=True)
    x = torch.from_numpy(tokens[:-1])[None].cuda()
    y = torch.from_numpy(tokens[1:])[None].cuda()
    stats = {}
    experts = [m for m in model.modules() if hasattr(m, "router_bias")]

    def hook(i):
        def fn(module, inputs, output):
            flat = inputs[0].reshape(-1, inputs[0].size(-1))
            with torch.autocast("cuda", enabled=False):
                idx = module._route(flat.float())[0]
            rows = []
            for w0 in range(0, flat.size(0), args.window):
                f = flat[w0:w0 + args.window].float()
                ids = idx[w0:w0 + args.window]
                counts = torch.bincount(ids.reshape(-1), minlength=module.num_experts).float()
                max_load = (counts.max() / counts.mean()).item()
                top1 = torch.bincount(ids[:, 0], minlength=module.num_experts)
                share = (top1.max().float() / ids.size(0)).item()
                cos = torch.nn.functional.cosine_similarity(f, f.mean(0, keepdim=True), dim=-1).mean().item()
                rows.append((max_load, share, cos))
            stats[i] = rows
        return fn

    for i, m in enumerate(experts):
        m.register_forward_hook(hook(i))
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        out = model(x, y)
    print(f"loss over {args.length} tokens: {out.loss.item():.4f}", flush=True)
    windows = [f"{w // 1024}k" for w in range(0, args.length, args.window)]
    print("layer kind | max_load per window | top1 share | input cosine-to-mean", flush=True)
    for i, rows in stats.items():
        kind = model.config.layout[i]
        print(f"L{i:2d} {kind} | " + " ".join(f"{r[0]:5.1f}" for r in rows) + " | "
              + " ".join(f"{r[1]:.2f}" for r in rows) + " | " + " ".join(f"{r[2]:.2f}" for r in rows), flush=True)
    print("windows:", windows)
    print(json.dumps({"loss": out.loss.item()}))


if __name__ == "__main__":
    main()
