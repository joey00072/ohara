"""Layer-by-layer comparison of the vLLM plugin against ``Decoder.prefill`` on the same weights, in one
process (vLLM venv, VLLM_ENABLE_V1_MULTIPROCESSING=0). Hooks on every ``layer.experts`` record its
input (the MoE read of the residual), which both paths compute per token.

    python scripts/vllm/debug_layers.py --model EXPORT --prompts OUT/prompts.json --name 16k [--batched 8192]
"""

import argparse
import json
import os

import torch

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--name", default="16k")
    parser.add_argument("--batched", type=int, default=20480)
    parser.add_argument("--ref-chunk", type=int, default=8192)
    args = parser.parse_args()
    from vllm import LLM, SamplingParams

    ids = json.loads(open(args.prompts).read())["prompts"][args.name]
    llm = LLM(model=args.model, enforce_eager=True, attention_backend="TRITON_ATTN", max_model_len=20480,
              max_num_batched_tokens=args.batched, max_num_seqs=8, gpu_memory_utilization=0.6,
              enable_prefix_caching=False)
    wrapper = llm.apply_model(lambda m: m)[0]
    model = wrapper.model
    records = {"vllm": {}, "ref": {}}
    mode = ["vllm"]

    def hook(i):
        def fn(module, inputs):
            x = inputs[0].detach().reshape(-1, inputs[0].size(-1)).float().cpu()
            records[mode[0]].setdefault(i, []).append(x)
        return fn

    captured = {}
    attn0 = wrapper.vllm_attn["0"]
    original = attn0.forward

    def spy(q, k, v, *a, **kw):
        y = original(q, k, v, *a, **kw)
        captured.setdefault("qkvy", []).append((q.detach().clone(), k.detach().clone(), v.detach().clone(),
                                                y.detach().clone()))
        return y

    attn0.forward = spy
    handles = [layer.experts.register_forward_pre_hook(hook(i)) for i, layer in enumerate(model.layers)]
    probes = {"L0.q.in": model.layers[0].attention.q, "L0.kv.in": model.layers[0].attention.kv,
              "L0.out.in": model.layers[0].attention.output, "L1.q.in": model.layers[1].attention.q,
              "ng0.key.in": model.ngrams[0].key}
    handles += [m.register_forward_pre_hook(hook(name)) for name, m in probes.items()]
    llm.generate([{"prompt_token_ids": ids}], SamplingParams(max_tokens=1, temperature=0.0), use_tqdm=False)
    attn0.forward = original
    from ohara.kernels import attention as kernels
    q, k, v, y = (torch.cat(t) for t in zip(*captured["qkvy"]))
    q, k, v, y = q.view(1, -1, 14, 128), k.view(1, -1, 1, 128), v.view(1, -1, 1, 128), y.view(1, -1, 14, 128)
    ours = kernels.sliding_window_attention(q, k, v, 128, "triton")
    mask = kernels.window_mask(q.size(1), 128, q.device)
    dense = torch.cat([kernels._reference(q[:, s:s + 2048], k, v, mask[s:s + 2048][None, None])
                       for s in range(0, q.size(1), 2048)], 1)
    for name, a in (("vllm", y), ("ours-triton", ours)):
        e = ((a.float() - dense.float()).norm(dim=-1) / dense.float().norm(dim=-1).clamp_min(1e-6)).mean(-1)[0]
        print(f"S0 attention {name} vs dense: mean {e.mean():.5f} max {e.max():.4f} @{e.argmax().item()} | per-2k "
              + " ".join(f"{e[s:s + 2048].mean():.4f}" for s in range(0, e.numel(), 2048)), flush=True)
    mode[0] = "ref"
    dec = wrapper.decoder
    cache = dec.new_cache(1, len(ids) + 8, dtype=torch.bfloat16)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        c = args.ref_chunk
        for start in range(0, len(ids), c):
            dec.prefill(cache, torch.tensor([ids[start:start + c]], device="cuda"), row=0, start=start)
    for h in handles:
        h.remove()
    n = len(ids)
    for name in probes:
        a, b = torch.cat(records["vllm"][name]), torch.cat(records["ref"][name])
        a, b = a[:n], b[:n]
        err = (a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-6)
        print(f"probe {name} rel err mean {err.mean():.5f} max {err.max():.4f} @{err.argmax().item()} | per-2k "
              + " ".join(f"{err[s:s + 2048].mean():.4f}" for s in range(0, n, 2048)), flush=True)
    for i in range(len(model.layers)):
        a = torch.cat(records["vllm"][i])[:n]
        b = torch.cat(records["ref"][i])[:n]
        err = (a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-6)
        worst = err.argmax().item()
        buckets = [f"{err[s:s + 2048].mean():.4f}" for s in range(0, n, 2048)]
        print(f"layer {i:2d} {model.config.layout[i]} rel err mean {err.mean():.5f} max {err.max():.4f} "
              f"@{worst} | per-2k {' '.join(buckets)}", flush=True)


if __name__ == "__main__":
    main()
