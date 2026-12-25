"""Real-data alignment and reproducible teacher prefill benchmark; reuses teacher_bench."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from pathlib import Path

import aiohttp
import numpy as np

from teacher_bench import (SPECIAL, generate, load_prompts, load_tok, make_corpus, post,
                           qwen3_chat, stats, synth_sequences)
from ohara.opd.teacher import TEMPLATES, _decode_matrix, build_teacher_sequence, request_body
from ohara.opd.types import Sample


def body(ids, start, path):
    if path == "candidate":
        return request_body(ids, start)
    return {"token_ids": ids, "sampling_params": {"max_tokens": 1, "temperature": 1.0,
            "top_p": 1.0, "detokenize": False, "prompt_logprobs": 1}}


def decode(payload, ids, start, path):
    if path == "candidate":
        rows = _decode_matrix(payload["prompt_token_id_logprobs"])
        assert rows.shape == (len(ids) - start, 1), rows.shape
        return rows[:, 0]
    rows = payload["prompt_logprobs"]
    assert len(rows) == len(ids), (len(rows), len(ids))
    assert rows[0] is None
    # Dict insertion order is not the API contract. Explicitly gather the actual token.
    return np.array([rows[i][str(ids[i])]["logprob"] for i in range(start, len(ids))])


async def check(args, tok, session):
    ttok = load_tok(args.teacher_tokenizer)
    template = TEMPLATES["qwen3_thinking_2507"]
    prompts = load_prompts(args.prompt_dir, ["math", "code", "chat_if", "stem", "tools"], args.n)
    diffs = {p: [] for p in ("candidate", "legacy")}
    shifted, between, special, details, repeats = [], [], {}, [], []
    opener = tok.encode("<think>\n", add_special_tokens=False)
    assert len(opener) == 2
    sem = asyncio.Semaphore(8)

    async def one(domain, row, forced=False):
        async with sem:
            messages, tools = row["messages"], row.get("tools") or None
            rendered = ttok.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True)
            ours = template.prompt(messages, tools, "medium") + "<think>\n"
            assert ours == rendered, f"template mismatch {domain}/{row['id']}"
            prefix = tok.encode(rendered, add_special_tokens=False)
            assert prefix == ttok.encode(rendered, add_special_tokens=False), "tokenizers differ"
            # A forced content prefix exercises special tokens even if random samples think for >1k tokens.
            extra = tok.encode('Use the tool now.\n</think>\n\n', add_special_tokens=False) if forced else []
            gen, sampling, finish = await generate(session, args.url, prefix + extra, args.gen_tokens)
            ids = prefix + extra + gen
            start = len(prefix) + len(extra)
            scored = {}
            for path in diffs:
                scored[path] = decode(await post(session, args.url, body(ids, start, path)), ids, start, path)
                assert np.isfinite(scored[path]).all()
                diffs[path].extend(np.abs(scored[path] - sampling).tolist())
            between.extend(np.abs(scored["candidate"] - scored["legacy"]).tolist())
            shifted.extend(np.abs(scored["candidate"][1:] - sampling[:-1]).tolist())
            if domain == prompts[0][0] and row["id"] == prompts[0][1]["id"] and not forced:
                for path in diffs:
                    repeated = decode(await post(session, args.url, body(ids, start, path)), ids, start, path)
                    short = ids[:start + max(1, len(gen) // 2)]
                    partial = decode(await post(session, args.url, body(short, start, path)), short, start, path)
                    repeats.append({"path": path, "repeat_max_diff": float(abs(repeated - scored[path]).max()),
                                    "shared_prefix_max_diff": float(abs(partial - scored[path][:len(partial)]).max())})
            student_prompt = tok.encode(qwen3_chat.generation_prompt(messages, tools, reasoning="medium"),
                                        add_special_tokens=False)
            cont = opener + extra + gen
            sample = Sample(student_prompt + cont, [0] * len(student_prompt) + [1] * len(cont),
                            [0.] * (len(student_prompt) + len(cont)), len(student_prompt), messages, tools, "medium")
            seq = build_teacher_sequence(sample, tok, template)
            assert seq.token_ids == ids, "student-to-teacher sequence differs"
            assigned = seq.assign(decode(await post(session, args.url, body(seq.token_ids, seq.start, "candidate")),
                                         seq.token_ids, seq.start, "candidate"), sample)
            assert all(math.isnan(x) for x in assigned[len(student_prompt):len(student_prompt) + 2])
            assert np.allclose(assigned[-len(gen):], scored["candidate"], atol=.05, rtol=.01)
            # Probe every special ID, including Hermes open/close and EOS, at known positions.
            probe = ids + list(SPECIAL)
            a = decode(await post(session, args.url, body(probe, len(ids), "candidate")), probe, len(ids), "candidate")
            b = decode(await post(session, args.url, body(probe, len(ids), "legacy")), probe, len(ids), "legacy")
            assert np.isfinite(a).all() and np.allclose(a, b, atol=.05, rtol=.01)
            for name, delta in zip(SPECIAL.values(), np.abs(a - b)):
                special.setdefault(name, []).append(float(delta))
            details.append({"domain": domain, "id": row["id"], "tokens": len(gen), "finish": finish,
                            "tool_call": qwen3_chat.TOOL_CALL in gen, "forced_tool_prefix": forced,
                            "sampled_specials": {name: gen.count(t) for t, name in SPECIAL.items() if t in gen},
                            "candidate_max_diff": float(abs(scored["candidate"] - sampling).max())})

    await asyncio.gather(*(one(d, r) for d, r in prompts))
    tools = [(d, r) for d, r in prompts if r.get("tools")]
    await asyncio.gather(*(one(d, r, True) for d, r in tools[:3]))
    result = {"type": "correctness", "samples": details, "sample_count": len(details),
              "diff": {k: stats(v) for k, v in diffs.items()}, "paths_diff": stats(between),
              "off_by_one": stats(shifted), "special_max_diff": {k: max(v) for k, v in special.items()},
              "unscored_prefix": opener, "prefix_repeats": repeats}
    print(json.dumps(result), flush=True)
    return result


async def point(session, url, ids_list, start, path, conc, seconds):
    # Warm separately, then count all measured work through the final drain. No window boundary bias.
    await post(session, url, body(ids_list[0], start, path))
    from ohara.opd.teacher import _dumps
    bodies = [_dumps(body(ids, start, path)) for ids in ids_list]
    count, wire, lat = 0, 0, []
    began = time.perf_counter()
    deadline = began + seconds

    async def worker(w):
        nonlocal count, wire
        index = w
        while time.perf_counter() < deadline:
            request = bodies[index % len(bodies)]
            index += conc
            t = time.perf_counter()
            async with session.post(f"{url}/inference/v1/generate", data=request,
                                    headers={"Content-Type": "application/json"}, timeout=1800) as r:
                raw = await r.read()
                if r.status != 200:
                    raise RuntimeError(f"HTTP {r.status}: {raw[:300]}")
            count += 1
            wire += len(raw)
            lat.append(time.perf_counter() - t)
    await asyncio.gather(*(worker(w) for w in range(conc)))
    elapsed = time.perf_counter() - began
    length = len(ids_list[0])
    return {"type": "throughput", "url": url, "path": path, "prompt": start,
            "continuation": length - start, "concurrency": conc, "requests": count, "seconds": elapsed,
            "total_tps": count * length / elapsed, "continuation_tps": count * (length - start) / elapsed,
            "response_MB_s": wire / elapsed / 1e6, "p50_s": float(np.median(lat)),
            "p95_s": float(np.percentile(lat, 95))}


async def main(args):
    tok = load_tok(args.tokenizer)
    results = json.loads(Path(args.out).read_text()) if args.resume and args.out and Path(args.out).exists() else []
    # Uvicorn closes idle connections after 5 s. Long batches leave idle sockets
    # in a large client pool; expire them first to avoid a stale POST connection.
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0, keepalive_timeout=2)) as session:
        if args.cmd == "check":
            results.append(await check(args, tok, session))
        else:
            import random
            corpus = make_corpus(tok, args)

            async def server(url):
                for prompt, continuation in [map(int, p.split(":")) for p in args.profiles.split(",")]:
                    ids = synth_sequences(tok, prompt + continuation, 64, random.Random(0), corpus)
                    for path in args.paths.split(","):
                        for conc in map(int, args.conc.split(",")):
                            if any(r.get("type") == "throughput" and r["url"] == url and r["path"] == path
                                   and r["prompt"] == prompt and r["continuation"] == continuation
                                   and r["concurrency"] == conc for r in results):
                                continue
                            result = await point(session, url, ids, prompt, path, conc, args.duration)
                            results.append(result)
                            print(json.dumps(result), flush=True)
                            if args.out:
                                Path(args.out).write_text(json.dumps(results, indent=2))

            async def guarded(url):
                try:
                    await server(url)
                except Exception as exc:
                    result = {"type": "error", "url": url, "error": f"{type(exc).__name__}: {exc}"}
                    results.append(result)
                    print(json.dumps(result), flush=True)

            await asyncio.gather(*(guarded(url) for url in args.url.split(",")))
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["check", "throughput"])
    p.add_argument("--url", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--teacher-tokenizer")
    p.add_argument("--prompt-dir", default="/data/users/shubham/ohara-ar/opd/prompts")
    p.add_argument("--samples")
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--gen-tokens", type=int, default=1024)
    p.add_argument("--profiles", default="128:1024,1024:8192,8192:16384")
    p.add_argument("--paths", default="candidate,legacy")
    p.add_argument("--conc", default="1,8,32,128")
    p.add_argument("--duration", type=float, default=15)
    p.add_argument("--out")
    p.add_argument("--resume", action="store_true")
    asyncio.run(main(p.parse_args()))
