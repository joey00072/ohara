# ruff: noqa: B023  (closures are benchmarked immediately inside the loop)
"""NCCL all-reduce / all-to-all / all-gather bandwidth via torch.distributed (nccl-tests style).

    torchrun --nproc-per-node 4 scripts/cluster/bench_nccl.py
Bus bandwidth follows nccl-tests: all_reduce busbw = algbw * 2(n-1)/n, all_to_all and
all_gather / reduce_scatter busbw = algbw * (n-1)/n, algbw = bytes / time.
"""

import argparse
import json
import os

import torch
import torch.distributed as dist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes-mb", default="1,8,32,128,512,2048")
    ap.add_argument("--ops", default="all_reduce,all_to_all,all_gather,reduce_scatter")
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()

    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    rank, n = dist.get_rank(), dist.get_world_size()
    if rank == 0:
        print(json.dumps({"world": n, "nccl": ".".join(map(str, torch.cuda.nccl.version())),
                          "torch": torch.__version__,
                          "env": {k: v for k, v in os.environ.items() if k.startswith("NCCL_")}}),
              flush=True)

    for op in args.ops.split(","):
        for mb in map(float, args.sizes_mb.split(",")):
            numel = int(mb * 2**20) // 2 // n * n  # bf16, divisible by world
            x = torch.randn(numel, device="cuda", dtype=torch.bfloat16)
            if op == "all_reduce":
                f, fac = (lambda: dist.all_reduce(x)), 2 * (n - 1) / n
            elif op == "all_to_all":
                y = torch.empty_like(x)
                f, fac = (lambda: dist.all_to_all_single(y, x)), (n - 1) / n
            elif op == "all_gather":  # size = output size
                part = x[: numel // n]
                f, fac = (lambda: dist.all_gather_into_tensor(x, part)), (n - 1) / n
            elif op == "reduce_scatter":  # size = input size
                out = torch.empty(numel // n, device="cuda", dtype=torch.bfloat16)
                f, fac = (lambda: dist.reduce_scatter_tensor(out, x)), (n - 1) / n
            else:
                raise ValueError(op)
            for _ in range(5):
                f()
            torch.cuda.synchronize()
            dist.barrier()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(args.iters):
                f()
            e.record()
            torch.cuda.synchronize()
            t = torch.tensor(s.elapsed_time(e) / args.iters / 1e3, device="cuda")
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            algbw = numel * 2 / t.item() / 1e9
            if rank == 0:
                print(json.dumps({"op": op, "world": n, "size_mb": mb,
                                  "time_us": round(t.item() * 1e6, 1),
                                  "algbw_GBps": round(algbw, 1),
                                  "busbw_GBps": round(algbw * fac, 1)}), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
