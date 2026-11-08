"""Per-module gradient norms of one forward/backward at two lengths (INCIDENTS P27), 1 GPU, CP forward (Local)
with selective recompute.

    python -I grad_breakdown.py --code RUN/code --ckpt CKPT --shard PART_DIR --lengths 32768,131072
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


def group(name):
    parts = name.split(".")
    if parts[0] == "layers":
        i = int(parts[1])
        rest = ".".join(parts[2:])
        for key in ("attention.q", "attention.gate", "attention.kv", "attention.output", "attention.q_norm",
                    "attention.k_norm", "experts.router", "experts.shared", "experts", "attention_mixer",
                    "expert_mixer"):
            if rest.startswith(key):
                return f"L{i:02d}.{key}"
        return f"L{i:02d}.other"
    return parts[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--shard", required=True)
    ap.add_argument("--lengths", default="32768,131072")
    args = ap.parse_args()
    sys.path.insert(0, args.code)
    from ohara.pretrain import long_context as lc
    from ohara.serve import load_model

    model, values, _ = load_model(args.ckpt, device="cuda:0")
    model.train()
    for p in model.parameters():
        p.requires_grad_(p.is_floating_point())
    shards = sorted(Path(args.shard).glob("*.bin"), key=lambda p: -p.stat().st_size)
    results = {}
    for length in [int(x) for x in args.lengths.split(",")]:
        tokens = np.fromfile(shards[0], dtype=np.uint32, count=length + 1).astype(np.int64)
        x = torch.from_numpy(tokens[:-1])[None].cuda()
        y = torch.from_numpy(tokens[1:])[None].cuda()
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            out = lc.forward(model, x, y, recompute="selective")
        out.loss.backward()
        norms = defaultdict(float)
        for name, p in model.named_parameters():
            if p.grad is not None:
                norms[group(name)] += p.grad.float().pow(2).sum().item()
        total = sum(norms.values()) ** 0.5
        results[length] = ({k: v ** 0.5 for k, v in norms.items()}, total, out.loss.item())
        print(f"length {length}: loss {out.loss.item():.4f} total grad norm {total:.4f}", flush=True)
        torch.cuda.empty_cache()
    (a, ta, _), (b, tb, _) = results.values()
    keys = sorted(set(a) | set(b), key=lambda k: -(b.get(k, 0)))
    print(f"{'group':28s} {'short':>10s} {'long':>10s} {'ratio':>7s}")
    for k in keys[:40]:
        print(f"{k:28s} {a.get(k, 0):10.4f} {b.get(k, 0):10.4f} {b.get(k, 0) / max(a.get(k, 0), 1e-9):7.1f}")


if __name__ == "__main__":
    main()
