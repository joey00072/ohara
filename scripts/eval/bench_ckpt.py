"""The trainer's benchmark evals (ohara.pretrain.bench_eval, 7 multiple-choice tasks) on one saved checkpoint.

    python scripts/eval/bench_ckpt.py --ckpt runs/mid1/ckpt/step_00012345 [--out x.json] [--seq-len 4096]

    # a transformers baseline (folder or hf:<repo>, downloaded by fetch_model.py): its own tokenizer,
    # output $OHARA_AR/evals/baselines/<model>/bench.json
    python scripts/eval/bench_ckpt.py --ckpt hf:Qwen/Qwen3-4B-Base

Same tasks, example subsets, prompts and metrics as ``bench/*`` in training (``config.BenchSection``),
so the numbers line up with the W&B curves of every run. One GPU (or CPU), no process group: the
bench's collectives are skipped when torch.distributed is not initialized. The model comes from
``long_context_eval.load_model`` (DCP step dir, full or weights; torch file; HF export). Writes
``<run>/eval/bench/<step>.json`` by default.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE))  # appended: scripts/eval/evaluate.py must not shadow the HF `evaluate` package

from long_context_eval import load_model  # noqa: E402

from ohara.pretrain.bench_eval import BenchEval  # noqa: E402
from ohara.pretrain.config import BenchSection  # noqa: E402


OHARA_AR = Path(os.environ.get("OHARA_AR", "/data/users/shubham/ohara-ar"))


def hf_encoder(path):
    """(encode, pad_id) like ``BenchEval._tokenizer`` but with the model's own tokenizer: a
    baseline with another vocabulary must not be scored with Qwen3 token ids."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(path))
    token = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    if not isinstance(token, int) or token == tokenizer.unk_token_id:
        token = tokenizer.eos_token_id

    def encode(texts):
        return tokenizer(list(texts), add_special_tokens=False)["input_ids"]

    return encode, token


def single_mesh(device):
    """The parts of ``ohara.pretrain`` 's mesh BenchEval reads, for one process."""
    dims = SimpleNamespace(tp=1, cp=1, batch=1, data=1)
    return SimpleNamespace(device=device, dims=dims, batch_rank=0, rank=0, is_main=True, world_group=None,
                           data_group=None)


def run_bench(model, cfg, seq_len, device, tasks=None, encode=None, pad_id=None):
    bench = BenchEval(cfg, single_mesh(device), seq_len, tasks=tasks, encode=encode, pad_id=pad_id)
    if not bench.enabled:
        raise SystemExit(f"bench unavailable: {bench.error}")
    run = SimpleNamespace(model=model, module=model, step_sharded=None)
    autocast = torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    metrics = bench.run(run, autocast)
    if not metrics:
        raise SystemExit(f"bench failed: {bench.error}")
    return metrics


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ckpt", required=True)
    p.add_argument("--config", help="model config JSON (default: config.json next to the checkpoint)")
    p.add_argument("--out", help="default <run>/eval/bench/<step>.json")
    p.add_argument("--seq-len", type=int, default=4096, help="longest scored row (training used its seq_len)")
    p.add_argument("--tasks", help="comma list (default: BenchSection.tasks)")
    p.add_argument("--max-examples", type=int, help="per task (default: BenchSection's 1000)")
    p.add_argument("--cache", default="", help="eval cache (default $OHARA_EVAL_CACHE or the cluster path)")
    p.add_argument("--topk", type=int, help="override the selecting layers' top-k")
    p.add_argument("--models-root", default=str(OHARA_AR / "evals" / "_models"), help="hf: download folder")
    p.add_argument("--device", help="default cuda:0 if available, else cpu")
    args = p.parse_args(argv)

    device = torch.device(args.device) if args.device else (
        torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu"))
    if device.type == "cuda":
        torch.cuda.set_device(device)
    cfg = replace(BenchSection(), enabled=True, cache_dir=args.cache)
    if args.tasks:
        cfg = replace(cfg, tasks=tuple(args.tasks.split(",")))
    if args.max_examples is not None:
        cfg = replace(cfg, max_examples=args.max_examples)
    started = time.time()
    hf_model = None
    if args.ckpt.startswith("hf:"):
        import fetch_model

        hf_model = fetch_model.parse_spec(args.ckpt)[0]
        ckpt = fetch_model.local_dir(args.ckpt, args.models_root)
        if not (ckpt / "COMPLETE").exists():
            raise SystemExit(f"{ckpt} not downloaded: run scripts/eval/fetch_model.py {args.ckpt[3:]}")
    else:
        ckpt = Path(args.ckpt)
    from posttrain.engines import is_hf_model, load_hf_causal_lm

    encode = pad_id = None
    if is_hf_model(ckpt):
        hf_model = hf_model or ckpt.name
        model = load_hf_causal_lm(ckpt, device, torch.bfloat16 if device.type == "cuda" else torch.float32)
        encode, pad_id = hf_encoder(ckpt)
    else:
        model, _ = load_model(ckpt, config=args.config, device=device, topk=args.topk)
    print(f"loaded {ckpt} in {time.time() - started:.0f}s", flush=True)
    metrics = run_bench(model, cfg, args.seq_len, device, encode=encode, pad_id=pad_id)
    if args.out:
        out = Path(args.out)
    elif hf_model:
        out = OHARA_AR / "evals" / "baselines" / hf_model.split("/")[-1] / "bench.json"
    else:
        out = ckpt.parent.parent / "eval" / "bench" / f"{ckpt.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    record = {"ckpt": str(ckpt), "model": hf_model, "seq_len": args.seq_len, "seed": cfg.seed, "tasks": list(cfg.tasks),
              "max_examples": cfg.max_examples, "wall_s": round(time.time() - started, 1), "metrics": metrics}
    out.write_text(json.dumps(record, indent=1) + "\n")
    for key, value in sorted(metrics.items()):
        print(f"{key:40s} {value:.4f}" if isinstance(value, float) else f"{key:40s} {value}", flush=True)
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
