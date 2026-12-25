"""Pinned vs autotuned quack MoE GEMMs: outputs and time per token count (random weights, real shapes)."""

import json
import sys
import time

import torch

from ohara.models.qwen38.model import Experts
from ohara.pretrain.export import config_from_dict


def main():
    values = json.load(open(sys.argv[1] + "/config.json"))
    cfg = config_from_dict(values | {"expert_layout": "w13", "mtp_steps": 0})
    torch.manual_seed(0)
    experts = Experts(cfg).cuda()
    for p in experts.parameters():
        torch.nn.init.normal_(p, std=0.02)
    experts = experts.to(torch.bfloat16).eval()
    experts.router_bias = experts.router_bias.float()
    counts = [64, 256, 512, 2048, 8192, 16384]
    xs = {t: torch.randn(t, 1, cfg.hidden_size, device="cuda", dtype=torch.bfloat16) for t in counts}

    def timed(t, reps=20):
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            experts(xs[t])
            torch.cuda.synchronize()
            begin = time.perf_counter()
            for _ in range(reps):
                y = experts(xs[t])[0]
            torch.cuda.synchronize()
        return y, (time.perf_counter() - begin) / reps * 1e3

    tuned = {}
    for t in counts:
        begin = time.perf_counter()
        y, ms = timed(t)
        tuned[t] = (y, ms, time.perf_counter() - begin)
    from ohara_vllm import moe_configs

    print("pinned:", moe_configs.pin(torch.device("cuda")), flush=True)
    for t in counts:
        begin = time.perf_counter()
        y, ms = timed(t)
        first = time.perf_counter() - begin
        ref, ref_ms, ref_first = tuned[t]
        diff = (y.float() - ref.float()).abs().max().item() / ref.float().abs().max().item()
        print(f"moe T={t:6d}: tuned {ref_ms:7.3f} ms (first call incl. tuning {ref_first:6.1f} s) | pinned "
              f"{ms:7.3f} ms (first {first:5.1f} s) | rel max diff {diff:.2e}", flush=True)


if __name__ == "__main__":
    main()
