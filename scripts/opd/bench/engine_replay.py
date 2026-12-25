"""OPD-like traffic replayer for student vLLM engines (token in / token out, ``/inference/v1/generate``).

  prep:  render real OPD prompts with ``qwen3_chat.generation_prompt`` into token ids
         uv run python engine_replay.py prep --tokenizer <export> --prompts <dir> --out prompts.jsonl [--n 4000]
  run:   closed loop at concurrency C against one engine, poll ``/metrics`` every second
         uv run python engine_replay.py run --url http://127.0.0.1:8100 --prompts prompts.jsonl -c 256 --seconds 240

``--seconds`` is measured after ``--ramp`` and ``--skip``. ``run`` keeps C requests in flight (a finished request is replaced at once, as the OPD producer does), samples like
``ohara.opd.rollout`` (n=1, T=1, top_p=1, logprobs=0, stop ids, detokenize=False) unless overridden, and records
per-second deltas of the engine's Prometheus counters. The summary (one JSON line, also --out) reports mean
generation tok/s, zero-throughput seconds, the longest stall, and the ITL histogram delta (seconds of the
slowest steps). ``--fixed L`` replaces prompts by random-token prompts of L tokens (the vLLM agent's bench).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import statistics
import sys
import time
import zlib

POOLS = {"math": 0.25, "code": 0.20, "chat_if": 0.20, "stem": 0.15, "tools": 0.15}
EFFORTS = {"low": 0.25, "medium": 0.6, "high": 0.15}  # ohara.opd.loop.DEFAULT_MODES
STOP_IDS = [151645, 151643]


def prep(args):
    from transformers import AutoTokenizer

    from ohara import qwen3_chat

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    rng = random.Random(args.seed)
    rows = {}
    for pool in POOLS:
        with open(f"{args.prompts}/{pool}.jsonl") as f:
            lines = [x for _, x in zip(range(args.scan), f)]
        rows[pool] = [json.loads(x) for x in lines]
    names, weights = list(POOLS), list(POOLS.values())
    with open(args.out, "w") as out:
        for _ in range(args.n):
            pool = rng.choices(names, weights)[0]
            row = rng.choice(rows[pool])
            effort = args.reasoning or rng.choices(list(EFFORTS), list(EFFORTS.values()))[0]
            text = qwen3_chat.generation_prompt(row["messages"], row.get("tools") or None, reasoning=effort)
            ids = tok.encode(text, add_special_tokens=False)
            if len(ids) > args.max_prompt:
                continue
            out.write(json.dumps({"pool": pool, "effort": effort, "ids": ids}) + "\n")


_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eEinfNa]+)$")


def parse_metrics(text):
    """{name: summed value}, plus histogram buckets as {name_bucket: {le: count}}."""
    out, buckets = {}, {}
    for line in text.splitlines():
        if not line or line[0] == "#":
            continue
        m = _LINE.match(line)
        if not m:
            continue
        name, labels, value = m.group(1), m.group(2) or "", float(m.group(3))
        if name.endswith("_bucket"):
            le = re.search(r'le="([^"]+)"', labels).group(1)
            b = buckets.setdefault(name, {})
            b[le] = b.get(le, 0.0) + value
        else:
            out[name] = out.get(name, 0.0) + value
    return out, buckets


async def scrape(session, url):
    import aiohttp

    async with session.get(f"{url}/metrics", timeout=aiohttp.ClientTimeout(total=30)) as r:
        r.raise_for_status()
        return parse_metrics(await r.text())


def histogram_quantile(buckets, q):
    """Interpolate a Prometheus cumulative histogram; None means no observations."""
    points = sorted((float(le), count) for le, count in buckets.items())
    total = points[-1][1] if points else 0
    if not total:
        return None
    rank, lo, before = q * total, 0.0, 0.0
    for hi, count in points:
        if count >= rank:
            if hi == float("inf"):
                return lo  # Prometheus convention: largest finite bound
            return lo + (hi - lo) * (rank - before) / max(count - before, 1)
        lo, before = hi, count
    return None


def throughput_windows(rows, width):
    """Time-weighted windows, splitting scrape intervals at window boundaries."""
    windows, elapsed, tokens = [], 0.0, 0.0
    for row in rows:
        remaining = row["dt"]
        while remaining > 1e-9:
            take = min(width - elapsed, remaining)
            tokens += row["gen_tps"] * take
            elapsed += take
            remaining -= take
            if elapsed >= width - 1e-9:
                windows.append(tokens / width)
                elapsed, tokens = 0.0, 0.0
    return windows


async def run(args):
    import aiohttp

    rng = random.Random(args.seed or zlib.crc32(args.label.encode()))
    if args.fixed:
        prompts = [[rng.randrange(1000, 150000) for _ in range(args.fixed)] for _ in range(64)]
    else:
        with open(args.prompts) as f:
            prompts = [json.loads(x)["ids"] for x in f]
        # walk the (already shuffled) prompt file from a seed-dependent offset: no repeated prompts within a run,
        # like the epoch-wise OPD pools (repeats would inflate prefix-cache hits)
        cursor = [rng.randrange(len(prompts))]
    sampling = {"temperature": args.temperature, "top_p": args.top_p, "max_tokens": args.max_tokens,
                "detokenize": False, "skip_special_tokens": False, "stop_token_ids": STOP_IDS}
    if args.logprobs >= 0:
        sampling["logprobs"] = args.logprobs
    if args.n > 1:
        sampling["n"] = args.n
    if args.ignore_eos:
        sampling["ignore_eos"] = True
    stats = {"done": 0, "gen": 0, "errors": 0, "prompt": 0, "latency": [], "length": 0, "gen_lens": []}
    stop_at = time.monotonic() + args.ramp + args.skip + args.seconds
    timeout = aiohttp.ClientTimeout(total=None)
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(timeout=timeout, connector=conn) as session:
        active = set()
        request_seq = 0

        async def worker(i):
            nonlocal request_seq
            await asyncio.sleep(args.ramp * i / max(args.c, 1))
            while time.monotonic() < stop_at:
                if args.fixed:
                    ids = rng.choice(prompts)
                else:
                    ids = prompts[cursor[0] % len(prompts)]
                    cursor[0] += 1
                request_seq += 1
                rid = f"engbench-{args.label}-{request_seq}"
                active.add("generate-tokens-" + rid)
                body = {"request_id": rid, "token_ids": ids, "sampling_params": sampling}
                t0 = time.monotonic()
                try:
                    async with session.post(f"{args.url}/inference/v1/generate", json=body) as r:
                        payload = await r.json(content_type=None)
                        if r.status != 200:
                            stats["errors"] += 1
                            if stats["errors"] < 4:
                                print("error", r.status, str(payload)[:300], file=sys.stderr)
                            await asyncio.sleep(1)
                            continue
                        if not isinstance(payload.get("choices"), list):
                            raise ValueError("token endpoint response has no choices list")
                except asyncio.CancelledError:
                    raise
                except Exception as e:  # noqa: BLE001
                    stats["errors"] += 1
                    print("error", repr(e)[:300], file=sys.stderr)
                    await asyncio.sleep(1)
                    continue
                finally:
                    active.discard("generate-tokens-" + rid)
                stats["done"] += 1
                stats["prompt"] += len(ids)
                glen = sum(len(c.get("token_ids") or []) for c in payload["choices"])
                stats["gen"] += glen
                stats["gen_lens"].append(glen)
                stats["length"] += sum(c.get("finish_reason") == "length" for c in payload["choices"])
                stats["latency"].append(time.monotonic() - t0)

        series = []
        base, base_b = await scrape(session, args.url)
        tasks = [asyncio.create_task(worker(i)) for i in range(args.c)]
        prev, t_prev = base, time.monotonic()
        t_start = t_prev
        steady_base = steady_base_b = None
        while time.monotonic() < stop_at:
            await asyncio.sleep(args.poll)
            cur, cur_b = await scrape(session, args.url)
            now = time.monotonic()
            dt = now - t_prev

            def d(k, cur=cur, prev=prev, dt=dt):
                return (cur.get(k, 0.0) - prev.get(k, 0.0)) / dt
            row = {"t": now - t_start, "dt": dt, "gen_tps": d("vllm:generation_tokens_total"),
                   "prompt_tps": round(d("vllm:prompt_tokens_total")),
                   "running": cur.get("vllm:num_requests_running", 0), "waiting": cur.get("vllm:num_requests_waiting", 0),
                   "kv": round(cur.get("vllm:kv_cache_usage_perc", 0), 4),
                   "preempt": cur.get("vllm:num_preemptions_total", 0) - base.get("vllm:num_preemptions_total", 0)}
            series.append(row)
            if args.verbose:
                print(json.dumps(row), flush=True)
            prev, t_prev = cur, now
            if steady_base is None and now - t_start >= args.ramp + args.skip:
                steady_base, steady_base_b = cur, cur_b
                steady_start = now - t_start
        end_b = cur_b
        # Explicitly abort requests so sequential trials cannot inherit unfinished generations.
        pending = list(active)
        if pending:
            async with session.post(f"{args.url}/abort_requests", json={"request_ids": pending}) as r:
                r.raise_for_status()
        for t in tasks:
            t.cancel()
        outcomes = await asyncio.gather(*tasks, return_exceptions=True)
        for outcome in outcomes:
            if isinstance(outcome, Exception):
                stats["errors"] += 1
                print("worker error", repr(outcome)[:300], file=sys.stderr)

    # steady-state window: skip the ramp (and warm-up) seconds
    steady = [r for r in series if r["t"] > steady_start]
    gen = [r["gen_tps"] for r in steady]
    zero = [g < args.zero_tps for g in gen]
    longest = run_len = 0.0
    for row, z in zip(steady, zero):
        run_len = run_len + row["dt"] if z else 0.0
        longest = max(longest, run_len)

    def hist_delta(name):
        a, b = steady_base_b.get(name, {}), end_b.get(name, {})
        return {le: int(b[le] - a.get(le, 0)) for le in b}
    itl = hist_delta("vllm:inter_token_latency_seconds_bucket")
    iters = hist_delta("vllm:iteration_tokens_total_bucket")
    srt = sorted(gen)
    win = throughput_windows(steady, args.window)
    secs = max(sum(r["dt"] for r in steady), 1e-9)

    def delta(name):
        return cur.get(name, 0) - steady_base.get(name, 0)
    ttft = hist_delta("vllm:time_to_first_token_seconds_bucket")
    ttft_n = delta("vllm:time_to_first_token_seconds_count")
    lens = sorted(stats["gen_lens"])
    summary = {
        "label": args.label, "c": args.c, "fixed": args.fixed, "max_tokens": args.max_tokens,
        "T": args.temperature, "top_p": args.top_p, "logprobs": args.logprobs, "n": args.n,
        "seconds": round(secs, 3),
        "gen_tps_mean": round(delta("vllm:generation_tokens_total") / secs),
        "gen_tps_p10": srt[len(srt) // 10] if srt else 0, "gen_tps_p50": srt[len(srt) // 2] if srt else 0,
        "gen_tps_max": max(gen) if gen else 0,
        "win_min": round(min(win)) if win else 0, "win_max": round(max(win)) if win else 0,
        "win_median": round(statistics.median(win)) if win else 0,
        "windows": [round(x) for x in win],
        "zero_windows": sum(x < args.zero_tps for x in win),
        "zero_samples": sum(zero), "zero_frac": round(sum(zero) / max(len(zero), 1), 3),
        "longest_stall_s": round(longest, 3),
        "running_mean": round(sum(r["running"] for r in steady) / max(len(steady), 1), 1),
        "waiting_max": max((r["waiting"] for r in steady), default=0),
        "kv_max": max((r["kv"] for r in steady), default=0),
        "preemptions": series[-1]["preempt"] if series else 0,
        "done_per_min": round(delta("vllm:request_success_total") * 60 / secs, 1),
        "ttft_mean_s": delta("vllm:time_to_first_token_seconds_sum") / ttft_n if ttft_n else None,
        "ttft_p50_s": histogram_quantile(ttft, .5), "ttft_p95_s": histogram_quantile(ttft, .95),
        "ttft_samples": ttft_n,
        "prefix_hit_frac": delta("vllm:prefix_cache_hits_total") / max(delta("vllm:prefix_cache_queries_total"), 1),
        "gen_len_mean": round(sum(lens) / max(len(lens), 1)), "gen_len_p50": lens[len(lens) // 2] if lens else 0,
        "truncated": stats["length"], "secs_used": secs,
        "client_done": stats["done"], "client_errors": stats["errors"],
        "client_gen_tokens": stats["gen"], "client_prompt_tokens": stats["prompt"],
        "itl_hist": itl, "ttft_hist": ttft, "iteration_tokens_hist": iters,
    }
    line = json.dumps(summary)
    print(line, flush=True)
    if args.out:
        with open(args.out, "a") as f:
            f.write(line + "\n")
        with open(args.out + ".series", "a") as f:
            f.write(json.dumps({"label": args.label, "series": series}) + "\n")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prep")
    a.add_argument("--tokenizer", required=True)
    a.add_argument("--prompts", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--n", type=int, default=4000)
    a.add_argument("--scan", type=int, default=3000)
    a.add_argument("--reasoning", default="", help="fixed effort; default: the OPD mix low .25/medium .6/high .15")
    a.add_argument("--max-prompt", type=int, default=8192)
    a.add_argument("--seed", type=int, default=0)
    b = sub.add_parser("run")
    b.add_argument("--url", required=True)
    b.add_argument("--prompts")
    b.add_argument("--fixed", type=int, default=0, help="random-token prompts of this length instead")
    b.add_argument("-c", type=int, default=256)
    b.add_argument("--seconds", type=float, default=240, help="measured time after ramp and warm-up")
    b.add_argument("--ramp", type=float, default=0.0, help="stagger the C workers' starts over this many s")
    b.add_argument("--skip", type=float, default=20.0, help="extra warm-up seconds excluded from the summary")
    b.add_argument("--poll", type=float, default=1.0)
    b.add_argument("--zero-tps", type=float, default=50.0)
    b.add_argument("--window", type=float, default=10.0, help="window (s) for the per-window min/max tok/s")
    b.add_argument("--max-tokens", type=int, default=16384)
    b.add_argument("--temperature", type=float, default=1.0)
    b.add_argument("--top-p", type=float, default=1.0)
    b.add_argument("--logprobs", type=int, default=0, help="-1: omit")
    b.add_argument("--n", type=int, default=1)
    b.add_argument("--ignore-eos", action="store_true")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--label", default="")
    b.add_argument("--out")
    b.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    if args.cmd == "prep":
        prep(args)
    else:
        asyncio.run(run(args))


if __name__ == "__main__":
    main()
