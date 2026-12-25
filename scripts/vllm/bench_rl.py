"""RL-rollout-style throughput of the ohara_vllm plugin (one engine = one GPU).

    python scripts/vllm/bench_rl.py --model EXPORT --prompts OUT/prompts.json --concurrency 32 128 256 512 \
        --n 8 --prompt-tokens 1024 --gen-tokens 2048 --out OUT/bench_rl_gpuK.json

GRPO-like: each round submits ``concurrency // n`` distinct prompts with ``n`` samples each (prefix
caching shares the prompt), thinking-mode sampling (T 0.6, top-p 0.95, presence penalty 1.0) with
``ignore_eos`` so every sample generates exactly ``--gen-tokens``, and the sampled tokens' logprobs.
Reports generated tokens / s (wall clock of the whole round, prefill included).
"""

import argparse
import json
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[32, 128, 256, 512])
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--prompt-tokens", type=int, default=1024)
    parser.add_argument("--gen-tokens", type=int, default=2048)
    parser.add_argument("--max-num-batched-tokens", type=int, default=16384)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--cudagraph-mode", default="FULL_AND_PIECEWISE")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    from vllm import LLM, SamplingParams

    data = json.loads(Path(args.prompts).read_text())
    body = data["prompts"]["16k"]
    top = max(args.concurrency)
    sizes = sorted({c for c in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512] + args.concurrency if c <= top})
    graphs = {} if args.eager else {"compilation_config": {"cudagraph_mode": args.cudagraph_mode,
                                                           "cudagraph_capture_sizes": sizes}}
    llm = LLM(model=args.model, enforce_eager=args.eager, attention_backend="TRITON_ATTN", **graphs,
              max_model_len=args.prompt_tokens + args.gen_tokens + 64, max_num_seqs=top,
              max_num_batched_tokens=args.max_num_batched_tokens, enable_prefix_caching=True,
              gpu_memory_utilization=0.88, generation_config="vllm", seed=0)
    params = SamplingParams(n=args.n, temperature=0.6, top_p=0.95, presence_penalty=1.0, max_tokens=args.gen_tokens,
                            ignore_eos=True, logprobs=0)
    llm.generate([{"prompt_token_ids": body[:256]}], SamplingParams(max_tokens=32), use_tqdm=False)  # warm up
    report = {}

    def make(concurrency, salt=0):
        groups = max(1, concurrency // args.n)
        # Distinct prompts: different windows of the long document, each prompt_tokens long.
        stride = max(1, (len(body) - args.prompt_tokens) // max(groups, 1))
        return groups, [{"prompt_token_ids": body[(g * stride + salt) % (len(body) - args.prompt_tokens):]
                         [:args.prompt_tokens]} for g in range(groups)]

    # Warm-up at every concurrency (other prompts, short generations): JIT compiles (Triton, CuTe DSL
    # GEMMs per token-count bucket) happen here, not inside the timed rounds.
    for concurrency in args.concurrency:
        warm = SamplingParams(n=args.n, temperature=0.6, max_tokens=64, ignore_eos=True, logprobs=0)
        llm.generate(make(concurrency, salt=7)[1], warm, use_tqdm=False)
    llm.reset_prefix_cache()
    for concurrency in args.concurrency:
        groups, prompts = make(concurrency)
        begin = time.perf_counter()
        outputs = llm.generate(prompts, params, use_tqdm=False)
        seconds = time.perf_counter() - begin
        tokens = sum(len(c.token_ids) for o in outputs for c in o.outputs)
        logprobs_ok = all(c.logprobs is not None and len(c.logprobs) == len(c.token_ids)
                          for o in outputs for c in o.outputs)
        reasons = {}
        for o in outputs:
            for c in o.outputs:
                reasons[c.finish_reason] = reasons.get(c.finish_reason, 0) + 1
        cached = sum(o.num_cached_tokens or 0 for o in outputs)
        report[concurrency] = {"prompts": groups, "n": args.n, "sequences": sum(len(o.outputs) for o in outputs),
                               "mean_output_len": round(tokens / max(1, sum(len(o.outputs) for o in outputs)), 1),
                               "finish_reasons": reasons, "prompt_tokens_cached": cached,
                               "generated_tokens": tokens, "seconds": round(seconds, 2),
                               "tokens_per_s": round(tokens / seconds, 1), "logprobs_returned": logprobs_ok}
        print("rl bench", concurrency, report[concurrency], flush=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
