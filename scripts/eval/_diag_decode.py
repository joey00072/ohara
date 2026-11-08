"""Fixed ohara.serve decode (E7) vs full recompute, at batch 1 / 8 / 32: per-row outputs must match."""
import sys
import time

sys.path.insert(0, "scripts/eval")
sys.path.insert(0, ".")
import torch

from posttrain import kernel_patches, tasks
from posttrain.engines import FallbackEngine, load_tokenizer
from posttrain.tasks import Context, Variant

from ohara import serve

CKPT = "/data/users/shubham/ohara-ar/evals/_models/joey00072__ohara-d28-a1b-stage1@main"
CACHE = "/data/users/shubham/ohara-ar/eval_cache/posttrain"
dev = "cuda:0"
torch.cuda.set_device(0)
kernel_patches.patch_norm_rotary(dev)
model, _, _ = serve.load_model(CKPT, device=dev, dtype=torch.bfloat16)
tok = load_tokenizer(CKPT, CACHE)
jobs = [("triviaqa", tasks.REGISTRY["triviaqa"].load(CACHE)[:24], 32),
        ("gsm8k", tasks.REGISTRY["gsm8k"].load(CACHE)[:8], 160)]


def run(name, engine):
    out = {}
    for task_name, items, budget in jobs:
        ctx = Context(engine, tok, CACHE, tier="lite", mode="base")
        t = time.time()
        recs, metrics, _ = tasks.REGISTRY[task_name].run(ctx, items, Variant("base", None, budget))
        out[task_name] = [r["output"] for r in recs]
        print(f"== {name} {task_name}: {metrics} ({time.time() - t:.0f}s)", flush=True)
    return out


ref = run("recompute", FallbackEngine(model, tok, device=dev, max_batch=32, max_seq_len=4096, bucket=256,
                                      fixed_rows=True))
for batch in (1, 8, 32):
    engine = serve.Engine(model, tok, device=dev, max_batch=batch, max_seq_len=4096)
    try:
        got = run(f"serve max_batch={batch}", engine)
    finally:
        engine.close()
        del engine
        torch.cuda.empty_cache()
    for task_name in got:
        same = sum(a == b for a, b in zip(got[task_name], ref[task_name]))
        print(f"   serve max_batch={batch} {task_name}: {same}/{len(ref[task_name])} identical to recompute", flush=True)
        for a, b in zip(got[task_name], ref[task_name]):
            if a != b:
                print("     differs:", repr(a)[:90], "| recompute:", repr(b)[:90])
                break
