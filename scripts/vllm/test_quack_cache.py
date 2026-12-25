"""Does quack's on-disk .o cache hit across processes for the plugin's pinned MoE GEMMs?

    QUACK_CACHE_DIR=<dir> python scripts/vllm/test_quack_cache.py EXPORT_DIR   # run twice with the same dir

Logs every quack jit-cache key (qualname + pickled key, hashed) and whether it was a disk hit or a compile.
"""

import json
import os
import sys

import torch


def main():
    import quack.cache.jit as qjit

    original_hash = qjit._key_to_hash
    seen = []

    def logged(key):
        sha = original_hash(key)
        seen.append((sha[:12], repr(key)[:600]))
        return sha

    qjit._key_to_hash = logged
    import traceback

    from cutlass.base_dsl import compiler as cdsl

    compiles = []
    original_compile = cdsl.Compiler.compile

    def counted(self, *a, **k):
        frames = [f"{f.filename.split('site-packages/')[-1]}:{f.lineno}:{f.name}" for f in traceback.extract_stack()[:-1]
                  if ("/quack/" in f.filename or "/ohara/" in f.filename or "ohara_vllm" in f.filename) and "test_quack_cache" not in f.filename]
        compiles.append(frames[-6:])
        return original_compile(self, *a, **k)

    cdsl.Compiler.compile = counted
    from ohara.models.qwen38.model import Experts
    from ohara.pretrain.export import config_from_dict
    from ohara_vllm import moe_configs

    values = json.load(open(sys.argv[1] + "/config.json"))
    cfg = config_from_dict(values | {"expert_layout": "w13", "mtp_steps": 0})
    experts = Experts(cfg).cuda().to(torch.bfloat16).eval()
    experts.router_bias = experts.router_bias.float()
    print("pinned:", moe_configs.pin(torch.device("cuda")), flush=True)
    cache_dir = os.environ["QUACK_CACHE_DIR"]
    before = {os.path.relpath(os.path.join(b, f), cache_dir) for b, _, fs in os.walk(cache_dir) for f in fs}
    moe_configs.warm(experts, torch.device("cuda"))
    after = {os.path.relpath(os.path.join(b, f), cache_dir) for b, _, fs in os.walk(cache_dir) for f in fs}
    new = sorted(p for p in after - before if p.endswith(".o"))
    print(f"pid {os.getpid()}: {len(seen)} key lookups; new .o files written (= compiles): {len(new)}", flush=True)
    for sha, key in seen:
        print(f"  key {sha} {key}", flush=True)
    for p in new:
        print("  NEW", p, flush=True)
    print(f"  CuTeDSL Compiler.compile calls: {len(compiles)}", flush=True)
    for frames in compiles[:4]:
        print("   stack:", " <- ".join(reversed(frames)), flush=True)


if __name__ == "__main__":
    main()
