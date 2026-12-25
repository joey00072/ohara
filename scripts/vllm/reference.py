"""Reference side of the vLLM check: ohara.serve on the same export (run in the training venv).

    python scripts/vllm/reference.py --model EXPORT_DIR --docs docs/*.md --out OUT_DIR [--bench]

Writes OUT_DIR/prompts.json (token ids, shared with run_vllm.py), OUT_DIR/reference.pt (first-step
FP32 logits and 64 greedy tokens per prompt) and, with --bench, OUT_DIR/reference_bench.json.
"""

import argparse
import json
import time
from pathlib import Path

import torch

from ohara.serve import Engine


def build_prompts(tokenizer, docs, lengths=(2048, 16384)):
    """A short chat prompt plus chat prompts of about ``lengths`` tokens (summaries of repo docs)."""
    text = "\n\n".join(Path(p).read_text() for p in docs)
    # No special tokens in the bodies: the docs quote "<|endoftext|>", which encodes to eos, and with
    # document_mask the reference restarts positions after it (the vLLM path does not; see model.py).
    added = set(tokenizer.added_tokens_decoder)
    ids = [t for t in tokenizer.encode(text, add_special_tokens=False) if t not in added]

    def chat(content):
        messages = [{"role": "user", "content": content}]
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                             return_dict=False)

    prompts = {"short": chat("Explain the difference between a list and a tuple in Python, with an example.")}
    for length in lengths:
        if len(ids) < length:
            ids = ids * (length // len(ids) + 1)
        body = tokenizer.decode(ids[:length - 40])
        prompts[f"{length // 1024}k"] = chat("Summarize the following document in five bullet points.\n\n" + body)
    return {name: [int(t) for t in p] for name, p in prompts.items()}


def bench_prompts(tokenizer, count=32):
    topics = ["the ocean", "a robot", "a lighthouse", "mathematics", "a desert city", "winter", "a violin",
              "the moon", "a library", "volcanoes", "a chess game", "bees", "a train journey", "rain",
              "a forgotten key", "the first computer", "a garden", "mountains", "a market", "an old map",
              "a storm", "a cat", "the stars", "a bridge", "a festival", "ice", "a river", "a clock",
              "a ship", "a forest", "a letter", "the wind"]
    return [tokenizer.apply_chat_template([{"role": "user", "content": f"Write a long story about {topics[i % 32]}."}],
                                          add_generation_prompt=True, tokenize=True, return_dict=False)
            for i in range(count)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--docs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-new", type=int, default=64)
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--bench-tokens", type=int, default=256)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    engine = Engine.from_checkpoint(args.model, device="cuda:0", max_batch=32, max_seq_len=20480)
    tokenizer = engine.tokenizer
    prompts = build_prompts(tokenizer, args.docs)
    (out / "prompts.json").write_text(json.dumps({"prompts": prompts, "bench": bench_prompts(tokenizer)}))
    results = {}
    decoder = engine.decoder
    for name, ids in prompts.items():
        cache = decoder.new_cache(1, len(ids) + 8, dtype=torch.bfloat16)
        with torch.no_grad(), engine._autocast():
            hidden = None
            for start in range(0, len(ids), engine.prefill_chunk):
                chunk = torch.tensor([ids[start:start + engine.prefill_chunk]], device=engine.device)
                hidden = decoder.prefill(cache, chunk, row=0, start=start)
            logits = decoder.logits(hidden[:, -1]).float()[0].cpu()
        del cache
        generation = engine.generate([ids], max_new_tokens=args.max_new, temperature=0.0, stop_ids=())[0]
        results[name] = {"logits": logits, "tokens": generation.token_ids, "prompt_tokens": len(ids)}
        print(name, len(ids), "tokens; greedy:", repr(tokenizer.decode(generation.token_ids[:24])), flush=True)
    torch.save(results, out / "reference.pt")
    if args.bench:
        bench = json.loads((out / "prompts.json").read_text())["bench"]
        report = {}
        engine.generate(bench[:4], max_new_tokens=32, temperature=0.0, stop_ids=())  # warm up / capture graphs
        for batch in (1, 32):
            engine.generate(bench[:batch], max_new_tokens=16, temperature=0.0, stop_ids=())
            torch.cuda.synchronize()
            begin = time.perf_counter()
            gens = engine.generate(bench[:batch], max_new_tokens=args.bench_tokens, temperature=0.0, stop_ids=())
            torch.cuda.synchronize()
            seconds = time.perf_counter() - begin
            tokens = sum(len(g.token_ids) for g in gens)
            report[batch] = {"seconds": seconds, "output_tokens": tokens, "tokens_per_s": tokens / seconds}
            print("bench batch", batch, report[batch], flush=True)
        (out / "reference_bench.json").write_text(json.dumps(report, indent=1))
    engine.close()


if __name__ == "__main__":
    main()
