"""Evaluate one exported checkpoint on one suite (scripts/eval/suites.py): native bpb or lm-eval.

    python scripts/eval/evaluate.py --model export/step_0010000 --suite core --out eval_core.json
    python scripts/eval/evaluate.py --model export/step_0010000 --suite bpb --bpb web=/data/web.bin

``bpb``/``ppl*`` suites need only ohara: our val shards (``--val-dir``, W4's
``<source>/val/000000.bin``) or the Paloma / Uncheatable Eval token files that ``fetch.py``
writes to ``<cache>/ppl/``; extra sets with ``--bpb name=path`` (``.bin`` tokenbin, ``.jsonl`` /
``.parquet`` field ``text``, ``.txt``). Harness suites need lm-eval and the datasets in
``<cache>/hf`` (``fetch.py``). Metric names follow Marin/Levanter: ``eval/<set>/bpb`` and
``lm_eval/<task alias>/<metric>``. Prints and writes ``{"suite", "metrics": {...}}``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
# Siblings (suites, ohara_lm) importable, but this directory must not shadow HF's `evaluate`.
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != HERE] + [str(HERE)]

from suites import PPL_SETS, SUITES, VAL_SOURCES  # noqa: E402

OHARA_AR = Path(os.environ.get("OHARA_AR", "/data/users/shubham/ohara-ar"))
CACHE = Path(os.environ.get("OHARA_EVAL_CACHE", OHARA_AR / "eval_cache"))


def bin_dtype(path):
    """Token dtype of a ``.bin`` from its ``.json`` sidecar: ohara tokenbin (``dtype``) or W4's
    shards (raw uint32, sidecar has ``tokens``), inferred from the file size."""
    from ohara.tokenbin import DTYPES, read_token_bin_metadata

    meta = read_token_bin_metadata(path)
    if "dtype" in meta:
        return DTYPES[str(meta["dtype"])]
    if meta.get("tokens"):
        return {2: np.uint16, 4: np.uint32}[Path(path).stat().st_size // int(meta["tokens"])]
    return np.uint16


def load_tokens(path, tokenizer, max_tokens):
    """Held-out token ids as a 1-D int64 tensor, at most ``max_tokens`` long."""
    path = Path(path)
    if path.suffix == ".bin":
        tokens = np.memmap(path, dtype=bin_dtype(path), mode="r")
        return torch.from_numpy(np.asarray(tokens[:max_tokens], dtype=np.int64))
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        texts = pq.read_table(path, columns=["text"]).column("text").to_pylist()
    elif path.suffix == ".jsonl":
        texts = (json.loads(line)["text"] for line in path.open())
    else:
        texts = [path.read_text()]
    ids = []
    eos = tokenizer.convert_tokens_to_ids("<|endoftext|>")  # training's document separator
    for text in texts:
        ids += [eos] + tokenizer.encode(text, add_special_tokens=False)
        if len(ids) >= max_tokens:
            break
    return torch.tensor(ids[:max_tokens], dtype=torch.long)


@torch.no_grad()
def bits_per_byte(model, tokens, token_bytes, *, sequence_length=4096, batch_size=4):
    """Bits per UTF-8 byte over non-overlapping blocks; special tokens (0 bytes) are not scored."""
    device = next(model.parameters()).device
    token_bytes = token_bytes.to(device)
    span = sequence_length + 1
    blocks = tokens[:len(tokens) // span * span].view(-1, span)
    if not len(blocks):
        raise ValueError(f"need at least {span} tokens")
    nats = torch.zeros((), dtype=torch.float64, device=device)
    count = torch.zeros((), dtype=torch.float64, device=device)
    for start in range(0, len(blocks), batch_size):
        batch = blocks[start:start + batch_size].to(device)
        with torch.autocast("cuda", torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(batch[:, :-1]).logits
        targets = batch[:, 1:]
        for row in range(len(batch)):  # One row of FP32 logits at a time bounds memory.
            loss = F.cross_entropy(logits[row].float(), targets[row], reduction="none")
            weight = token_bytes[targets[row]]
            nats += loss[weight > 0].double().sum()
            count += weight.double().sum()
    scored = int((token_bytes[blocks[:, 1:].to(device)] > 0).sum())
    return {"bpb": (nats / (math.log(2) * count)).item(), "loss": nats.item() / max(scored, 1),
            "tokens": int(blocks[:, 1:].numel()), "bytes": int(count.item())}


def flatten_results(results, prefix="eval", rename=None):
    """lm-eval ``results`` -> ``{"<prefix>/<task>/<metric>[_<filter>]": float}``; ``rename(task)``
    maps task names (e.g. to Marin's ``<task>_<k>shot`` aliases)."""
    out = {}
    for task, values in results.get("results", {}).items():
        name = rename(task) if rename else task
        for key, value in values.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool) and "," in key:
                metric, filt = key.split(",", 1)
                metric = metric if filt == "none" else f"{metric}_{filt}"
                out[f"{prefix}/{name}/{metric}"] = float(value)
    return out


def run_harness(lm, suite, *, limit=None, metadata=None):
    """Run a harness suite: one ``simple_evaluate`` per few-shot count (lm-eval takes one count
    per call), each task logged under its Marin alias, plus the suite's macro averages."""
    import lm_eval
    from lm_eval.tasks import TaskManager

    spec = SUITES[suite]
    manager = TaskManager()
    by_shots = {}
    for t in spec["tasks"]:
        by_shots.setdefault(t["shots"], []).append(t)
    metrics, top = {}, []
    for shots, tasks in by_shots.items():
        aliases = {t["task"]: t["alias"] for t in tasks}
        suffix = "" if shots is None else f"_{shots}shot"

        def rename(name, aliases=aliases, suffix=suffix):
            return aliases.get(name) or f"{name}{suffix}"

        kwargs = dict(model=lm, tasks=list(aliases), num_fewshot=shots, task_manager=manager,
                      limit=limit or spec.get("limit"), log_samples=False, bootstrap_iters=0)
        if metadata:
            kwargs["metadata"] = metadata
        if spec.get("unsafe"):
            os.environ.setdefault("HF_ALLOW_CODE_EVAL", "1")
            kwargs["confirm_run_unsafe_code"] = True
        try:
            metrics |= flatten_results(lm_eval.simple_evaluate(**kwargs), prefix="lm_eval", rename=rename)
            top += list(aliases.values())
        except Exception as error:  # e.g. a gated dataset not in the cache: run the others alone
            if len(aliases) == 1:
                print(f"[evaluate] {list(aliases)[0]} failed: {type(error).__name__}: {error}", flush=True)
                continue
            for name, alias in aliases.items():
                try:
                    results = lm_eval.simple_evaluate(**(kwargs | {"tasks": [name]}))
                    metrics |= flatten_results(results, prefix="lm_eval", rename=rename)
                    top.append(alias)
                except Exception as error:
                    print(f"[evaluate] {name} failed: {type(error).__name__}: {error}", flush=True)
    for metric in ("acc", "acc_norm", "exact_match_strict-match", "exact_match_flexible-extract",
                   "exact_match_remove_whitespace", "exact_match_get-answer"):
        values = [metrics[f"lm_eval/{a}/{metric}"] for a in top if f"lm_eval/{a}/{metric}" in metrics]
        if values:
            metrics[f"lm_eval/averages/{suite}_macro_avg_{metric}"] = float(np.mean(values))
    return metrics


def bpb_sets(suite, *, val_dir=None, cache=CACHE, extra=()):
    """(name, path) of the token files a bpb suite reads; missing files are skipped with a note."""
    spec = SUITES[suite]
    if spec["sets"] == "val":
        wanted = [(f"val/{s}", Path(val_dir or OHARA_AR / "data" / "tokens") / s / "val" / "000000.bin")
                  for s in VAL_SOURCES]
    else:
        wanted = [(name, Path(cache) / "ppl" / f"{name.replace('/', '__')}.bin") for name in PPL_SETS]
    found = [(n, p) for n, p in wanted if p.exists()]
    for name, path in wanted:
        if not path.exists():
            print(f"[evaluate] skip {name}: no {path}", file=sys.stderr)
    return found + [tuple(s.split("=", 1)) if isinstance(s, str) else s for s in extra]


def evaluate(model, tokenizer, suite, *, bpb_sets=(), bpb_tokens=None, sequence_length=4096,
             batch_size=8, batch_tokens=65536, max_gen_toks=256, limit=None, metadata=None):
    started = time.time()
    if SUITES[suite]["kind"] == "bpb":
        from ohara.tokenizer import get_token_bytes

        token_bytes = get_token_bytes(tokenizer)
        if model.config.vocab_size > len(token_bytes):  # Padded vocabulary rows: never targets.
            token_bytes = F.pad(token_bytes, (0, model.config.vocab_size - len(token_bytes)))
        metrics, groups = {}, {}
        for name, path in bpb_sets:
            tokens = load_tokens(path, tokenizer, bpb_tokens or SUITES[suite]["max_tokens"])
            length = min(sequence_length, len(tokens) - 1)
            result = bits_per_byte(model, tokens, token_bytes, sequence_length=length,
                                   batch_size=max(1, batch_size // 2))
            metrics[f"eval/{name}/bpb"], metrics[f"eval/{name}/loss"] = result["bpb"], result["loss"]
            groups.setdefault(name.rsplit("/", 1)[0] if "/" in name else "other", []).append(result["bpb"])
            print(f"[evaluate] {name}: {result}", flush=True)
        for group, values in groups.items():
            metrics[f"eval/{group}/macro_bpb"] = float(np.mean(values))
    else:
        from ohara_lm import OharaLM

        lm = OharaLM(model, tokenizer, batch_tokens=batch_tokens, max_length=sequence_length,
                     max_gen_toks=max_gen_toks)
        metrics = run_harness(lm, suite, limit=limit, metadata=metadata)
    metrics[f"eval/seconds/{suite}"] = time.time() - started
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="export folder (ohara.pretrain.export)")
    parser.add_argument("--suite", required=True, choices=list(SUITES))
    parser.add_argument("--out")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--val-dir", help="W4 token root with <source>/val/000000.bin (default $OHARA_AR/data/tokens)")
    parser.add_argument("--cache", default=str(CACHE), help="fetch.py cache (ppl/ token files)")
    parser.add_argument("--bpb", action="append", default=[], metavar="NAME=PATH", help="extra bpb set")
    parser.add_argument("--bpb-tokens", type=int, help="tokens per bpb set (default: the suite's)")
    parser.add_argument("--sequence-length", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=8, help="4k blocks per bpb batch x2")
    parser.add_argument("--batch-tokens", type=int, default=65536, help="padded tokens per harness batch")
    parser.add_argument("--max-gen-toks", type=int, default=256)
    parser.add_argument("--limit", type=float, help="examples per task (debugging)")
    parser.add_argument("--metadata", type=json.loads, help='JSON, e.g. {"max_seq_lengths": [4096]}')
    args = parser.parse_args()

    from transformers import AutoTokenizer

    from ohara.pretrain.export import load_hf

    started = time.time()
    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    model = load_hf(args.model, device=args.device, dtype=dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    print(f"[evaluate] loaded {args.model} in {time.time() - started:.0f}s", flush=True)
    sets = bpb_sets(args.suite, val_dir=args.val_dir, cache=args.cache, extra=args.bpb) \
        if SUITES[args.suite]["kind"] == "bpb" else ()
    metrics = evaluate(model, tokenizer, args.suite, bpb_sets=sets, bpb_tokens=args.bpb_tokens,
                       sequence_length=args.sequence_length, batch_size=args.batch_size,
                       batch_tokens=args.batch_tokens, max_gen_toks=args.max_gen_toks, limit=args.limit,
                       metadata=args.metadata)
    metrics[f"eval/seconds_with_load/{args.suite}"] = time.time() - started
    result = {"model": args.model, "suite": args.suite, "metrics": metrics}
    print(json.dumps(result, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
