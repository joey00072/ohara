"""OPD-like mixed traffic: varied prompt lengths (30-8k, log-uniform, groups sharing multi-turn prefixes),
varied generation lengths, more requests than ``max_num_seqs`` so prefills keep mixing with decodes.

    python scripts/vllm/bench_mixed.py --model EXPORT --prompts OUT/prompts.json --requests 600 --max-num-seqs 256

Sampling as OPD students: T 1.0, top-p 1.0, logprobs=0, stop ids 151645/151643, detokenize off.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--requests", type=int, default=600)
    parser.add_argument("--max-num-seqs", type=int, default=256)
    parser.add_argument("--min-gen", type=int, default=1024)
    parser.add_argument("--max-gen", type=int, default=6144)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    from vllm import LLM, SamplingParams

    body = json.loads(Path(args.prompts).read_text())["prompts"]["16k"]
    rng = random.Random(0)
    llm = LLM(model=args.model, attention_backend="TRITON_ATTN",
              compilation_config={"cudagraph_mode": "FULL_AND_PIECEWISE"}, max_model_len=16384,
              max_num_seqs=args.max_num_seqs, max_num_batched_tokens=16384, enable_prefix_caching=True,
              gpu_memory_utilization=0.85, generation_config="vllm", seed=0)
    prompts, params = [], []
    for i in range(args.requests):
        length = int(math.exp(rng.uniform(math.log(30), math.log(8000))))
        group = i // 4  # 4 turns of one conversation share a prefix
        start = (group * 997) % (len(body) - 8200)
        shared = body[start:start + length]
        tail = body[(start + 5000 + i) % (len(body) - 64):][:rng.randint(8, 48)]
        prompts.append({"prompt_token_ids": shared + tail})
        params.append(SamplingParams(temperature=1.0, top_p=1.0, max_tokens=rng.randint(args.min_gen, args.max_gen),
                                     stop_token_ids=[151645, 151643], logprobs=0, detokenize=False,
                                     skip_special_tokens=False, seed=i))
    llm.generate(prompts[:8], params[:8], use_tqdm=False)  # warm up
    llm.reset_prefix_cache()
    begin = time.perf_counter()
    outputs = llm.generate(prompts, params, use_tqdm=False)
    seconds = time.perf_counter() - begin
    generated = sum(len(o.outputs[0].token_ids) for o in outputs)
    prompt = sum(len(p["prompt_token_ids"]) for p in prompts)
    report = {"requests": len(prompts), "seconds": round(seconds, 1), "generated_tokens": generated,
              "gen_tokens_per_s": round(generated / seconds, 1), "prompt_tokens": prompt,
              "cached_prompt_tokens": sum(o.num_cached_tokens or 0 for o in outputs),
              "finish": {r: sum(o.outputs[0].finish_reason == r for o in outputs) for r in ("stop", "length")}}
    print("mixed bench", report, flush=True)
    Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
