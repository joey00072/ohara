"""Live weight refresh (RL trainer -> engine) through the plugin's in-place ``load_weights``, with CUDA graphs.

    python scripts/vllm/test_reload.py --model EXPORT

1. greedy 32 tokens (A); 2. push a perturbed copy of some weights (lm_head and one expert block) with
``llm.collective_rpc`` -> outputs change (B != A); 3. push the original tensors back -> outputs equal A.
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")  # apply_model in-process (no tensor pickling)


def push(model, weights):
    """Runs inside the worker: the RL-side entry point is ``model.load_weights(iterable)``."""
    return sorted(model.load_weights(iter(weights)))[:3]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    from safetensors import safe_open
    from vllm import LLM, SamplingParams

    llm = LLM(model=args.model, attention_backend="TRITON_ATTN", max_model_len=4096, max_num_seqs=8,
              compilation_config={"cudagraph_mode": "PIECEWISE", "cudagraph_capture_sizes": [1, 2, 4, 8]},
              gpu_memory_utilization=0.6, generation_config="vllm")
    prompt = [{"prompt_token_ids": [151644, 872, 198, 9707, 0, 151645, 198, 151644, 77091, 198]}]
    greedy = SamplingParams(max_tokens=32, temperature=0.0, ignore_eos=True)

    def run():
        return list(llm.generate(prompt, greedy, use_tqdm=False)[0].outputs[0].token_ids)

    a = run()
    index = json.loads((Path(args.model) / "model.safetensors.index.json").read_text())["weight_map"]
    names = ["lm_head.weight"] + [k for k in index if k.startswith("layers.20.experts.")]
    original = {}
    for name in names:
        with safe_open(str(Path(args.model) / index[name]), "pt") as f:
            original[name] = f.get_tensor(name)
    perturbed = [(k, v.float().mul(1.5).to(v.dtype) if v.is_floating_point() else v) for k, v in original.items()]
    print("pushed", llm.apply_model(lambda m: push(m, perturbed)), flush=True)
    b = run()
    llm.apply_model(lambda m: push(m, list(original.items())))
    c = run()
    print("A", a[:16], "\nB", b[:16], "\nC", c[:16], flush=True)
    print(f"reload test: perturbed changes output: {a != b}; restored equals original: {a == c}", flush=True)

    # The weight-transfer engines' flow (NCCL / IPC): layerwise reload around chunked load_weights calls.
    def layerwise(model, weights, config):
        from vllm.model_executor.model_loader.reload import finalize_layerwise_reload, initialize_layerwise_reload

        initialize_layerwise_reload(model)
        for item in weights:  # one tensor per call, like packed NCCL chunks
            model.load_weights([item])
        finalize_layerwise_reload(model, config)

    config = llm.llm_engine.vllm_config.model_config
    llm.apply_model(lambda m: layerwise(m, perturbed, config))
    llm.reset_prefix_cache()
    d = run()
    llm.apply_model(lambda m: layerwise(m, list(original.items()), config))
    llm.reset_prefix_cache()
    e = run()
    print(f"layerwise reload test: perturbed equals B: {d == b}; restored equals original: {e == a}", flush=True)


if __name__ == "__main__":
    main()
