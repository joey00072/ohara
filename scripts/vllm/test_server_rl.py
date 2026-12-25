"""RL server features against a live ``vllm serve`` of the plugin (client/trainer side, its own GPU).

    VLLM_SERVER_DEV_MODE=1 vllm serve EXPORT --enable-scale-out --weight-transfer-config '{"backend":"nccl"}' ...
    python scripts/vllm/test_server_rl.py --url http://localhost:8001 --checkpoint EXPORT

1. pause/resume: 16 in-flight greedy completions; ``/pause?mode=keep`` mid-generation, ``/is_paused``,
   ``/resume``; outputs must equal a no-pause baseline (the G/P/n-gram caches survive the pause).
2. ``/reset_prefix_cache``.
3. NCCL weight transfer (packed, the protocol of vLLM's examples/rl/rlhf_http_nccl_no_vllm.py): push a
   perturbed subset (lm_head + layer-20 experts x 1.5) -> outputs change; push the originals -> equal
   the baseline again.
"""

import argparse
import datetime
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pybase64 as base64
import requests
import torch
import torch.distributed as dist
from safetensors import safe_open

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://localhost:8001")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--store-port", type=int, default=29612)
args = parser.parse_args()
results = {}


def post(path, body=None, timeout=900):
    r = requests.post(args.url + path, json=body or {}, timeout=timeout)
    r.raise_for_status()
    return r.json() if r.content else {}


def complete(prompts, max_tokens=384, detail=False):
    def one(p):
        body = {"model": "ohara-d28-a1b-sft", "prompt": p, "max_tokens": max_tokens, "temperature": 0,
                "presence_penalty": 0, "top_p": 1, "ignore_eos": True, "logprobs": 2}
        choice = post("/v1/completions", body)["choices"][0]
        if not detail:
            return choice["text"]
        lp = choice["logprobs"]
        return list(zip(lp["tokens"], lp["top_logprobs"]))
    with ThreadPoolExecutor(len(prompts)) as pool:
        return list(pool.map(one, prompts))


PREFIX = ("You are a careful writer. Follow the style guide: use plain words, short paragraphs, concrete "
          "examples, no lists, no headings, and a calm tone. " * 12)
PROMPTS = [f"<|im_start|>user\n{PREFIX}Write a detailed essay about topic number {i}: "
           f"{t}.<|im_end|>\n<|im_start|>assistant\n"
           for i, t in enumerate(["rivers", "chess", "volcanoes", "bees", "trains", "music", "glass", "maps",
                                  "salt", "comets", "bridges", "ink", "wolves", "clocks", "deserts", "silk"])]


def same(a, b):
    """(identical count, [(first differing token index, top-2 logprob gap there in run a)])."""
    out = []
    for x, y in zip(a, b):
        i = next((i for i, (p, q) in enumerate(zip(x, y)) if p[0] != q[0]), None)
        if i is not None:
            top = sorted(x[i][1].values(), reverse=True)
            out.append((i, round(top[0] - top[1], 3) if len(top) > 1 else None))
    return sum(o is None for o in [next((i for i, (p, q) in enumerate(zip(x, y)) if p[0] != q[0]), None)
                                   for x, y in zip(a, b)]), out


def pause_test():
    post("/reset_prefix_cache")
    cold = complete(PROMPTS, detail=True)             # cold prefix cache
    warm = complete(PROMPTS, detail=True)             # same prompts, prefix-cache hits
    post("/reset_prefix_cache")
    cold2 = complete(PROMPTS, detail=True)            # cold again: run-to-run determinism
    paused_runs = {}
    for clear in ("false", "true"):  # clear_cache=true (the deprecated default) preempts and recomputes
        post("/reset_prefix_cache")
        done = {}

        def run():
            done["out"] = complete(PROMPTS, detail=True)  # cold, paused mid-generation

        worker = threading.Thread(target=run)
        worker.start()
        time.sleep(2.0)
        post(f"/pause?mode=keep&clear_cache={clear}")
        paused = requests.get(args.url + "/is_paused", timeout=60).json()
        time.sleep(4.0)
        post("/resume")
        worker.join()
        paused_runs[clear] = (paused, done["out"])
    results["pause"] = {"is_paused_reply": paused_runs["false"][0],
                        "complete": all(len(o) == 384 for _, out in paused_runs.values() for o in out),
                        "cold_vs_cold2": same(cold, cold2), "cold_vs_warm(prefix hit)": same(cold, warm),
                        "cold_vs_paused_keep_clear_cache_false": same(cold, paused_runs["false"][1]),
                        "cold_vs_paused_keep_clear_cache_true": same(cold, paused_runs["true"][1])}
    print("pause test:", results["pause"], flush=True)


def nccl_test():
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    index = json.loads((Path(args.checkpoint) / "model.safetensors.index.json").read_text())["weight_map"]
    names = sorted(["lm_head.weight"] + [k for k in index if k.startswith("layers.20.experts.")])
    original = {}
    for name in names:
        with safe_open(str(Path(args.checkpoint) / index[name]), "pt", device="cuda:0") as f:
            original[name] = f.get_tensor(name)
    world_size = 1 + requests.get(args.url + "/get_world_size", timeout=60).json()["world_size"]
    store = dist.TCPStore("127.0.0.1", args.store_port, is_master=True, wait_for_workers=False)
    pg = dist.ProcessGroupNCCL(store, 0, world_size, dist.ProcessGroupNCCL.Options())
    connect = threading.Thread(target=pg.eager_connect_single_device, args=(device,))
    connect.start()
    reader = dist.TCPStore("127.0.0.1", args.store_port, is_master=False)
    reader.wait(["0"], datetime.timedelta(seconds=60))
    unique_id = reader.get("0")
    errors = []

    def background(path, body):
        def run():
            try:
                post(path, body)
            except BaseException as e:  # noqa: BLE001
                errors.append(e)
        t = threading.Thread(target=run)
        t.start()
        return t

    buffer = 64 << 20
    init = background("/init_weight_transfer_engine", {"init_info": {
        "nccl_unique_id_b64": base64.b64encode(unique_id).decode(), "rank_offset": 1, "world_size": world_size,
        "packed": True, "packed_buffer_size_bytes": buffer}})
    connect.join()
    pg.allreduce([torch.zeros(1, device=device)]).wait()
    init.join()

    def push(weights):
        post("/start_weight_update")
        info = {"names": names, "dtype_names": [str(weights[n].dtype).removeprefix("torch.") for n in names],
                "shapes": [list(weights[n].shape) for n in names]}
        update = background("/update_weights", {"update_info": info})
        chunk, size = [], 0
        opts = dist.BroadcastOptions()
        opts.rootRank = 0
        for n in names:
            chunk.append(weights[n].contiguous().view(-1).view(torch.uint8))
            size += chunk[-1].numel()
            if size > buffer:
                pg.broadcast([torch.cat(chunk)], opts).wait()
                chunk, size = [], 0
        if chunk:
            pg.broadcast([torch.cat(chunk)], opts).wait()
        torch.cuda.synchronize()
        update.join()
        post("/finish_weight_update", {"weight_version": None})
        post("/reset_prefix_cache")

    post("/reset_prefix_cache")
    before = complete(PROMPTS[:4], 64)  # cold, like the runs after each push (push resets the cache)
    t0 = time.perf_counter()
    push({n: t.float().mul(1.5).to(t.dtype) for n, t in original.items()})
    seconds = time.perf_counter() - t0
    changed = complete(PROMPTS[:4], 64)
    push(original)
    restored = complete(PROMPTS[:4], 64)
    post("/shutdown_weight_transfer_engine")
    results["nccl"] = {"errors": [repr(e) for e in errors], "push_seconds": round(seconds, 2),
                       "tensors": len(names), "perturbed_changes_output": changed != before,
                       "restored_equals_before": [r == b for r, b in zip(restored, before)]}
    print("nccl test:", results["nccl"], flush=True)


def main():
    pause_test()
    results["reset_prefix_cache"] = requests.post(args.url + "/reset_prefix_cache", timeout=60).status_code
    print("reset_prefix_cache:", results["reset_prefix_cache"], flush=True)
    nccl_test()
    ok = (results["pause"]["complete"] and results["reset_prefix_cache"] == 200 and not results["nccl"]["errors"]
          and results["nccl"]["perturbed_changes_output"] and all(results["nccl"]["restored_equals_before"]))
    print("SERVER RL TEST", "PASS" if ok else "FAIL", json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
