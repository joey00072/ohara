"""Engine vs trainer log-prob mismatch on real OPD traces (the rollout/trainer mismatch_kl the OPD loop monitors).

    python mismatch_check.py engine  --model EXPORT --prompts prompts_opdmix.jsonl --out engine_X.json [--n 20]
    python mismatch_check.py trainer --model EXPORT --inputs engine_A.json engine_B.json

engine: vLLM (whatever plugin is on PYTHONPATH) samples like OPD (T 1.0, top-p 1.0, stop ids, logprobs=0 = the sampled
token's log-prob under the raw distribution) for --n real prompts (<= 4k tokens); saves prompt ids, sampled ids and
engine log-probs. trainer: the training model (ohara.serve.load_model: HybridCED with the training kernels, BF16
autocast) scores each prompt+completion in one forward; per token r = logp_trainer - logp_engine. Reports
mismatch_kl = mean(exp(r) - 1 - r) (k3, >= 0), k1 = mean(-r) and mean |r| per input file.
"""

import argparse
import json
import math


def engine(args):
    from vllm import LLM, SamplingParams

    rows = [json.loads(x)["ids"] for x in open(args.prompts)]
    prompts = [r for r in rows if len(r) <= 4096][args.offset:args.offset + args.n]
    llm = LLM(model=args.model, attention_backend="TRITON_ATTN", max_model_len=8192, max_num_seqs=64,
              max_num_batched_tokens=8192, enable_prefix_caching=True, gpu_memory_utilization=0.8,
              compilation_config={"cudagraph_mode": "FULL_AND_PIECEWISE"}, generation_config="vllm", seed=0)
    params = [SamplingParams(temperature=1.0, top_p=1.0, max_tokens=args.max_tokens, stop_token_ids=[151645, 151643],
                             logprobs=0, seed=1000 + i, detokenize=False) for i in range(len(prompts))]
    outs = llm.generate([{"prompt_token_ids": p} for p in prompts], params, use_tqdm=False)
    traces = []
    for p, o in zip(prompts, outs):
        c = o.outputs[0]
        lps = [step[t].logprob for step, t in zip(c.logprobs, c.token_ids)]
        traces.append({"prompt": p, "completion": list(c.token_ids), "engine_logprobs": lps})
    json.dump({"label": args.label, "traces": traces}, open(args.out, "w"))
    print(f"engine {args.label}: {len(traces)} traces, {sum(len(t['completion']) for t in traces)} tokens", flush=True)


def trainer(args):
    import torch

    from ohara.serve import load_model

    model, _, _ = load_model(args.model, device="cuda:0")
    for path in args.inputs:
        data = json.load(open(path))
        rs = []
        for t in data["traces"]:
            ids = t["prompt"] + t["completion"]
            if not t["completion"]:
                continue
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                logits = model(torch.tensor([ids[:-1]], device="cuda")).logits[0].float()
            start = len(t["prompt"]) - 1
            lp = logits[start:].log_softmax(-1).gather(1, torch.tensor(t["completion"], device="cuda")[:, None])[:, 0]
            rs += (lp.cpu() - torch.tensor(t["engine_logprobs"])).tolist()
        k3 = sum(math.exp(r) - 1 - r for r in rs) / len(rs)
        k1 = sum(-r for r in rs) / len(rs)
        print(f"MISMATCH {data['label']}: tokens {len(rs)} mismatch_kl(k3) {k3:.5f} k1 {k1:.5f} "
              f"mean|r| {sum(abs(r) for r in rs) / len(rs):.5f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("engine")
    e.add_argument("--model", required=True)
    e.add_argument("--prompts", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--label", required=True)
    e.add_argument("--n", type=int, default=20)
    e.add_argument("--offset", type=int, default=0)
    e.add_argument("--max-tokens", type=int, default=1024)
    t = sub.add_parser("trainer")
    t.add_argument("--model", required=True)
    t.add_argument("--inputs", nargs="+", required=True)
    args = parser.parse_args()
    engine(args) if args.cmd == "engine" else trainer(args)


if __name__ == "__main__":
    main()
