"""vLLM side of the check: the same prompts through the ohara_vllm plugin (run in the vLLM venv).

    python scripts/vllm/run_vllm.py --model EXPORT_DIR --out OUT_DIR [--bench] [--compare]

Reads OUT_DIR/prompts.json (from reference.py); writes OUT_DIR/vllm.pt (full-vocab first-step raw
logits and 64 greedy tokens per prompt), with --bench OUT_DIR/vllm_bench.json, and with --compare
prints the comparison against OUT_DIR/reference.pt.
"""

import argparse
import json
import time
from pathlib import Path

import torch


def compare(out):
    ref, got = torch.load(out / "reference.pt"), torch.load(out / "vllm.pt")
    lines = []
    for name in ref:
        a, b = ref[name]["logits"], got[name]["logits"]
        diff = (a - b).abs()
        top_a, top_b = a.topk(10).indices.tolist(), b.topk(10).indices.tolist()
        ta, tb = ref[name]["tokens"], got[name]["tokens"]
        same = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
        if same < min(len(ta), len(tb)) and got[name].get("tops"):
            step = got[name]["tops"][same]
            mine, theirs = step.get(tb[same]), step.get(ta[same])
            lines.append(f"  {name}: first divergence at step {same}: vllm token {tb[same]} logit {mine}, reference "
                         f"token {ta[same]} logit {theirs} (raw logits; gap = tie margin)")
        pa, pb = a.log_softmax(-1), b.log_softmax(-1)
        kl = (pa.exp() * (pa - pb)).sum().item()
        lines.append(f"{name}: prompt {ref[name]['prompt_tokens']} tok | logits max|d| {diff.max():.4f} "
                     f"mean|d| {diff.mean():.4f} | KL(ref||vllm) {kl:.2e} | top1 {top_a[0] == top_b[0]} "
                     f"top10 overlap {len(set(top_a) & set(top_b))}/10 | greedy tokens identical for "
                     f"{same}/{len(ta)}")
    text = "\n".join(lines)
    print(text)
    (out / "compare.txt").write_text(text + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-new", type=int, default=64)
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--bench-tokens", type=int, default=256)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--max-model-len", type=int, default=20480)
    parser.add_argument("--max-num-batched-tokens", type=int, default=8192)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--cudagraph-mode", default="FULL_AND_PIECEWISE")
    args = parser.parse_args()
    out = Path(args.out)
    from vllm import LLM, SamplingParams

    data = json.loads((out / "prompts.json").read_text())
    graphs = {} if args.eager else {"compilation_config": {"cudagraph_mode": args.cudagraph_mode,
                                                           "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 64]}}
    llm = LLM(model=args.model, enforce_eager=args.eager, attention_backend="TRITON_ATTN", **graphs,
              max_model_len=args.max_model_len, max_num_batched_tokens=args.max_num_batched_tokens,
              max_num_seqs=64, max_logprobs=-1, logprobs_mode="raw_logits", gpu_memory_utilization=0.80,
              generation_config="vllm", seed=0)
    first = SamplingParams(max_tokens=1, temperature=0.0, logprobs=-1)
    greedy = SamplingParams(max_tokens=args.max_new, temperature=0.0, ignore_eos=True, logprobs=5)
    results = {}
    for name, ids in data["prompts"].items():
        output = llm.generate([{"prompt_token_ids": ids}], first, use_tqdm=False)[0].outputs[0]
        entries = output.logprobs[0]
        logits = torch.full((max(entries) + 1,), -torch.inf)
        for token, entry in entries.items():
            logits[token] = entry.logprob
        gen = llm.generate([{"prompt_token_ids": ids}], greedy, use_tqdm=False)[0].outputs[0]
        tokens = gen.token_ids
        tops = [{t: e.logprob for t, e in step.items()} for step in gen.logprobs]
        results[name] = {"logits": logits, "tokens": list(tokens), "prompt_tokens": len(ids), "tops": tops}
        print(name, len(ids), "tokens; first greedy:", tokens[:12], flush=True)
    torch.save(results, out / "vllm.pt")
    if args.compare and (out / "reference.pt").exists():
        compare(out)
    if args.bench:
        bench = data["bench"]
        report = {}
        params = SamplingParams(max_tokens=args.bench_tokens, temperature=0.0, ignore_eos=True)
        llm.generate([{"prompt_token_ids": p} for p in bench[:4]], params, use_tqdm=False)  # warm up
        for batch in (1, 32):
            begin = time.perf_counter()
            outputs = llm.generate([{"prompt_token_ids": p} for p in bench[:batch]], params, use_tqdm=False)
            seconds = time.perf_counter() - begin
            tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
            report[batch] = {"seconds": seconds, "output_tokens": tokens, "tokens_per_s": tokens / seconds}
            print("bench batch", batch, report[batch], flush=True)
        (out / "vllm_bench.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
