"""Cold vs prefix-cache-hit (warm) greedy outputs, per CUDA-graph mode, plus the first-step logits.

    python scripts/vllm/debug_prefix.py --model EXPORT --mode eager|PIECEWISE|FULL_AND_PIECEWISE [--no-prefix-cache]
"""

import argparse

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", default="FULL_AND_PIECEWISE")
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    from vllm import LLM, SamplingParams

    eager = args.mode == "eager"
    graphs = {} if eager else {"compilation_config": {"cudagraph_mode": args.mode,
                                                      "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32]}}
    llm = LLM(model=args.model, enforce_eager=eager, attention_backend="TRITON_ATTN", **graphs, max_model_len=4096,
              max_num_seqs=32, enable_prefix_caching=True, gpu_memory_utilization=0.6, generation_config="vllm",
              max_logprobs=-1, logprobs_mode="raw_logits")
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template([{"role": "user", "content": f"Write a detailed essay about {t}."}],
                                       add_generation_prompt=True, tokenize=True, return_dict=False)
               for t in ["rivers", "chess", "volcanoes", "bees", "trains", "music", "glass", "maps", "salt",
                         "comets", "bridges", "ink", "wolves", "clocks", "deserts", "silk"][:args.batch]]
    greedy = SamplingParams(max_tokens=160, temperature=0.0, ignore_eos=True)
    first = SamplingParams(max_tokens=1, temperature=0.0, logprobs=-1)

    def gen(params):
        return llm.generate([{"prompt_token_ids": p} for p in prompts], params, use_tqdm=False)

    def logits(outs):
        rows = []
        for o in outs:
            e = o.outputs[0].logprobs[0]
            v = torch.full((max(e) + 1,), -torch.inf)
            for t, x in e.items():
                v[t] = x.logprob
            rows.append(v)
        return rows

    llm.reset_prefix_cache()
    cold = [list(o.outputs[0].token_ids) for o in gen(greedy)]
    warm_out = gen(greedy)
    warm = [list(o.outputs[0].token_ids) for o in warm_out]
    cached = [o.num_cached_tokens for o in warm_out]
    llm.reset_prefix_cache()
    cold2 = [list(o.outputs[0].token_ids) for o in gen(greedy)]
    llm.reset_prefix_cache()
    lc = logits(gen(first))
    lw = logits(gen(first))

    def agree(a, b):
        return [next((i for i, (x, y) in enumerate(zip(p, q)) if x != y), len(p)) for p, q in zip(a, b)]

    diff = max((x - y).abs().max().item() for x, y in zip(lc, lw))
    print(f"[{args.mode}] prompt lens {[len(p) for p in prompts]} cached(warm) {cached}", flush=True)
    print(f"[{args.mode}] cold vs cold2 first-diff token idx {agree(cold, cold2)}", flush=True)
    print(f"[{args.mode}] cold vs warm  first-diff token idx {agree(cold, warm)}", flush=True)
    print(f"[{args.mode}] first-step logits cold vs warm max|d| {diff:.4f}", flush=True)


if __name__ == "__main__":
    main()
