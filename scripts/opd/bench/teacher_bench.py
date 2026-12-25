"""Teacher scoring checks and benchmarks (CPU client; teachers are running vLLM servers).

    rollouts   N student rollouts per pool from live student engines -> samples.jsonl (small, for the checks)
    check      exact path (same tokenizer, e.g. Qwen3-30B-A3B-Thinking-2507): template render vs the teacher's own
               chat template, row alignment (score a teacher-sampled continuation and compare with the teacher's
               sampling log-probs), special tokens, the unprefilled <think>, and KL on real student samples
    xtok       cross-tokenizer path (Qwen3.8-27B): 1:1 chunk rate / unscored share on real student samples, KL,
               and repeat-request determinism (prompt-logprob requests skip the prefix cache)
    throughput scoring tokens/s per server at fixed sequence length x concurrency
    cpu        client CPU cost: sequence build, request encoding, response decoding (no server)

Examples (from a CPU sbatch job, scripts/opd/bench/teacher_bench.sbatch):
    python scripts/opd/bench/teacher_bench.py throughput --url http://h:8100 --lengths 2048,8192 --conc 8,32
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ohara import qwen3_chat  # noqa: E402
from ohara.opd.teacher import (TEMPLATES, TeacherClient, _decode_matrix, _dumps, _loads,  # noqa: E402
                               build_teacher_sequence, request_body)
from ohara.opd.types import Sample  # noqa: E402

SPECIAL = {qwen3_chat.THINK_END: "</think>", qwen3_chat.IM_END: "<|im_end|>", qwen3_chat.TOOL_CALL: "<tool_call>",
           qwen3_chat.TOOL_CALL_END: "</tool_call>", qwen3_chat.THINK: "<think>"}


def load_tok(path):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    jinja = Path(path) / "chat_template.jinja"
    if jinja.exists() and not getattr(tok, "chat_template", None):
        tok.chat_template = jinja.read_text()
    return tok


def load_prompts(prompt_dir, pools, n, seed=0, max_chars=20000):
    rng = random.Random(seed)
    out = []
    for pool in pools:
        # Reservoir sampling keeps large tool pools off the client's heap. Ignore a
        # cut-off line from a pool still being written (incident O-D8).
        rows, seen, malformed = [], 0, 0
        with open(Path(prompt_dir) / f"{pool}.jsonl") as source:
            for line in source:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    malformed += 1
                    continue
                if len(json.dumps(row["messages"])) >= max_chars:
                    continue
                seen += 1
                if len(rows) < n:
                    rows.append(row)
                else:
                    index = rng.randrange(seen)
                    if index < n:
                        rows[index] = row
        if malformed:
            print(f"WARNING: skipped {malformed} malformed rows in {pool}", flush=True)
        for r in rows:
            out.append((pool, r))
    return out


def sample_to_json(s: Sample) -> dict:
    return {k: getattr(s, k) for k in ("tokens", "mask", "logprobs", "prompt_len", "messages", "tools", "reasoning",
                                       "domain", "task_id", "truncated")}


def sample_from_json(d: dict) -> Sample:
    return Sample(**d)


def load_samples(path, limit=None):
    out = [sample_from_json(json.loads(line)) for line in open(path)]
    return out[:limit] if limit else out


def stats(a):
    a = np.asarray(a, dtype=np.float64)
    if not len(a):
        return "n=0"
    return (f"n={len(a)} mean={a.mean():.4f} med={np.median(a):.4f} p99={np.percentile(a, 99):.4f} "
            f"max={a.max():.4f}")


async def post(session, url, body, timeout=1800):
    async with session.post(f"{url}/inference/v1/generate", data=_dumps(body),
                            headers={"Content-Type": "application/json"}, timeout=timeout) as r:
        raw = await r.read()
        if r.status != 200:
            raise RuntimeError(f"{url}: HTTP {r.status}: {raw[:400]}")
        return _loads(raw)


async def generate(session, url, ids, max_tokens, temperature=1.0):
    body = {"token_ids": list(ids), "sampling_params": {
        "max_tokens": max_tokens, "temperature": temperature, "top_p": 1.0, "logprobs": 0, "detokenize": False,
        "skip_special_tokens": False, "stop_token_ids": [qwen3_chat.IM_END, qwen3_chat.ENDOFTEXT]}}
    p = await post(session, url, body)
    c = p["choices"][0]
    lps = [float(x["logprob"]) for x in c["logprobs"]["content"]]
    return list(c["token_ids"]), lps, c.get("finish_reason")


async def score_raw(session, url, ids, start):
    p = await post(session, url, request_body(ids, start))
    return _decode_matrix(p["prompt_token_id_logprobs"])[:, 0]


# -- rollouts -------------------------------------------------------------------------------------


async def cmd_rollouts(args):
    import aiohttp

    from ohara.opd.rollout import Prompt, StudentClient, rollout_single_turn

    tok = load_tok(args.tokenizer)
    urls = [u.strip() for u in open(args.student_urls) if u.strip()]
    client = StudentClient(urls, per_engine=2)
    prompts = load_prompts(args.prompt_dir, args.pools.split(","), args.n, args.seed)
    rng = random.Random(args.seed)
    sem = asyncio.Semaphore(args.conc)
    out = open(args.out, "w")
    done = 0

    async def one(session, pool, row):
        nonlocal done
        mode = rng.choice(["low", "medium", "high"])
        p = Prompt(row["messages"], row.get("tools") or None, mode, pool, str(row["id"]), args.max_tokens)
        async with sem:
            try:
                s = await rollout_single_turn(client, session, tok, p, group=p.task_id)
            except Exception as e:  # noqa: BLE001
                print(f"rollout error {pool}: {e}", flush=True)
                return
        out.write(json.dumps(sample_to_json(s)) + "\n")
        out.flush()
        done += 1

    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as session:
        await asyncio.gather(*(one(session, pool, row) for pool, row in prompts))
    print(f"{done} rollouts -> {args.out}")


# -- exact path check -----------------------------------------------------------------------------


async def cmd_check(args):
    import aiohttp

    tok = load_tok(args.tokenizer)
    ttok = load_tok(args.teacher_tokenizer)
    template = TEMPLATES[args.template]
    url = args.url
    prompts = load_prompts(args.prompt_dir, args.pools.split(","), args.n, args.seed)
    report = defaultdict(list)

    # 1. Render: our TeacherTemplate (+ the prefilled opener) vs the teacher's own chat template.
    same, diffs = 0, []
    for pool, row in prompts:
        ours = template.prompt(row["messages"], row.get("tools") or None, "medium") + template.unscored_prefix("medium")
        theirs = ttok.apply_chat_template(row["messages"], tools=row.get("tools") or None, tokenize=False,
                                          add_generation_prompt=True)
        if ours == theirs:
            same += 1
        else:
            k = next((i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b), min(len(ours), len(theirs)))
            diffs.append((pool, row["id"], repr(ours[max(0, k - 80):k + 80]), repr(theirs[max(0, k - 80):k + 80])))
    print(f"== render: {same}/{len(prompts)} prompts identical to the teacher chat template "
          f"(incl. tools: {sum(1 for _, r in prompts if r.get('tools'))})")
    for d in diffs[:4]:
        print(f"  DIFF {d[0]} {d[1]}\n    ours:   {d[2]}\n    theirs: {d[3]}")

    # 2. Alignment: teacher samples a continuation of its own prompt; rescoring it through TeacherClient must
    # reproduce the sampling log-probs (same model, same tokens; only prefill-vs-decode numerics differ).
    client = TeacherClient([url], tok, args.template, concurrency=16)
    think_nl = tok.encode(qwen3_chat.THINK_OPEN if hasattr(qwen3_chat, "THINK_OPEN") else "<think>\n",
                          add_special_tokens=False)
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as session:
        sem = asyncio.Semaphore(16)

        async def one(pool, row):
            tools = row.get("tools") or None
            tprompt = ttok.apply_chat_template(row["messages"], tools=tools, tokenize=False, add_generation_prompt=True)
            async with sem:
                gen, lps, reason = await generate(session, url, tok.encode(tprompt, add_special_tokens=False),
                                                  args.gen_tokens)
            sprompt = tok.encode(qwen3_chat.generation_prompt(row["messages"], tools, reasoning="medium"),
                                 add_special_tokens=False)
            cont = think_nl + gen
            s = Sample(sprompt + cont, [0] * len(sprompt) + [1] * len(cont),
                       [0.0] * len(sprompt) + [0.0] * len(think_nl) + lps, len(sprompt), row["messages"], tools,
                       "medium", domain=pool)
            async with sem:
                await client.score(session, s)
            ref = np.asarray(s.teacher_logprobs[len(sprompt):], dtype=np.float64)
            assert all(math.isnan(x) for x in ref[:len(think_nl)]), "think opener must be unscored"
            ref, lp = ref[len(think_nl):], np.asarray(lps)
            d = np.abs(ref - lp)
            report["absdiff"].extend(d.tolist())
            report[f"absdiff/{pool}"].extend(d.tolist())
            # off-by-one control: rows shifted by one token
            report["shift_absdiff"].extend(np.abs(ref[1:] - lp[:-1]).tolist())
            for t, a, b in zip(gen, lp, ref):
                if t in SPECIAL:
                    report[f"special/{SPECIAL[t]}"].append((round(a, 4), round(b, 4)))
            if tools and qwen3_chat.TOOL_CALL in gen:
                report["tool_call_samples"].append(1)
            report["finish"].append(reason)

        await asyncio.gather(*(one(pool, row) for pool, row in prompts))
        print(f"== alignment (teacher-sampled continuations, {len(report['finish'])} samples, "
              f"{len(report['tool_call_samples'])} with <tool_call>)")
        print(f"  |teacher score - sampling logprob|: {stats(report['absdiff'])}")
        for pool in args.pools.split(","):
            print(f"    {pool}: {stats(report[f'absdiff/{pool}'])}")
        print(f"  off-by-one control:                 {stats(report['shift_absdiff'])}")
        for k in sorted(k for k in report if k.startswith("special/")):
            v = report[k]
            print(f"  {k}: n={len(v)} sampling/score pairs (first 6): {v[:6]}  "
                  f"max|d|={max(abs(a - b) for a, b in v):.4f}")

        # 3. What the teacher gives "<think>" "\n" when they are NOT prefilled (why they are unscored).
        pool, row = prompts[0]
        base = ttok.apply_chat_template(row["messages"], tools=row.get("tools") or None, tokenize=False,
                                        add_generation_prompt=True)
        assert base.endswith("<think>\n")
        ids = tok.encode(base, add_special_tokens=False)
        rows = await score_raw(session, url, ids, len(ids) - len(think_nl))
        print(f"== unprefilled opener: teacher log p(<think>)={rows[0]:.3f} log p(\\n|<think>)={rows[1]:.3f}")

        # 4. Real student samples: KL, unscored share, special tokens.
        if args.samples:
            samples = [s for s in load_samples(args.samples) if not args.domains or s.domain in args.domains]
            kl, by_dom, spec, uns, n_tr = [], defaultdict(list), defaultdict(list), 0, 0

            async def sc(s):
                nonlocal uns, n_tr
                async with sem:
                    await client.score(session, s)
                for t in range(s.prompt_len, len(s.tokens)):
                    if not s.mask[t]:
                        continue
                    n_tr += 1
                    r = s.teacher_logprobs[t]
                    if not math.isfinite(r):
                        uns += 1
                        continue
                    kl.append(s.logprobs[t] - r)
                    by_dom[s.domain].append(s.logprobs[t] - r)
                    if s.tokens[t] in SPECIAL:
                        spec[SPECIAL[s.tokens[t]]].append(r)

            await asyncio.gather(*(sc(s) for s in samples))
            print(f"== student samples ({len(samples)}): unscored {uns}/{n_tr} tokens; per-token (old - teacher): "
                  f"{stats(kl)}")
            for d, v in sorted(by_dom.items()):
                print(f"    {d}: mean={np.mean(v):.4f} (n={len(v)})")
            for k, v in sorted(spec.items()):
                print(f"  teacher logp at student {k}: n={len(v)} mean={np.mean(v):.3f} min={np.min(v):.3f}")
    print(f"client stats: {client.stats}")


# -- cross-tokenizer check ------------------------------------------------------------------------


async def cmd_xtok(args):
    import aiohttp

    tok = load_tok(args.tokenizer)
    xt = load_tok(args.teacher_tokenizer)
    client = TeacherClient([args.url], tok, "cross", teacher_tokenizer=xt, chunks=args.chunks, concurrency=16)
    samples = [s for s in load_samples(args.samples) if not s.tools]
    tot = defaultdict(int)
    dom = defaultdict(lambda: defaultdict(int))
    kl = defaultdict(list)
    errors = []
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as session:
        sem = asyncio.Semaphore(16)

        async def one(s):
            async with sem:
                try:
                    await client.score(session, s)
                except Exception as e:  # noqa: BLE001
                    errors.append(f"{s.domain}: {type(e).__name__}: {str(e)[:300]}")
                    return
            x = s.info["xtok"]
            for k, v in x.items():
                tot[k] += v
                dom[s.domain][k] += v
            dom[s.domain]["trained"] += s.num_trained
            tot["trained"] += s.num_trained
            for t in range(s.prompt_len, len(s.tokens)):
                r = s.teacher_logprobs[t]
                if s.mask[t] and math.isfinite(r):
                    kl[s.domain].append(s.logprobs[t] - r)
                    kl["all"].append(s.logprobs[t] - r)

        t0 = time.time()
        await asyncio.gather(*(one(s) for s in samples))
        print(f"== xtok ({len(samples)} samples, {time.time() - t0:.1f}s, errors {len(errors)})")
        for e in errors[:5]:
            print("  ERR", e)
        for name, d in [("all", tot)] + sorted(dom.items()):
            if d.get("chunks"):
                print(f"  {name}: 1:1 chunks {d['chunks_1to1'] / d['chunks']:.4f}; scored tokens "
                      f"{1 - d['unscored_tokens'] / max(d['trained'], 1):.4f} of {d['trained']}; "
                      f"mean(old - teacher) {np.mean(kl[name]):.4f}")

        # Determinism / prefix-cache skip: the same request twice, and a request sharing a long prefix with it.
        s = max(samples, key=lambda s: len(s.tokens))
        seq = client.build(s)
        a = await score_raw(session, args.url, seq.token_ids, seq.start)
        b = await score_raw(session, args.url, seq.token_ids, seq.start)
        half = seq.start + (len(seq.token_ids) - seq.start) // 2
        c = await score_raw(session, args.url, seq.token_ids[:half + 1], seq.start)
        print(f"== repeat: rows {len(a)}; max|a-b|={np.abs(a - b).max():.5f}; prefix request rows {len(c)}, "
              f"max|a-c| on shared rows={np.abs(a[:len(c)] - c).max():.5f}; nan/inf rows: "
              f"{int((~np.isfinite(a)).sum())}")
    print(f"client stats: {client.stats}")


# -- throughput -----------------------------------------------------------------------------------


def synth_sequences(tok, length, count, rng, corpus):
    """Real-text token sequences of ``length`` tokens (prompt ~400 + continuation), varied content."""
    out = []
    for _ in range(count):
        k = rng.randrange(len(corpus) - length - 1)
        ids = [qwen3_chat.IM_START] + corpus[k:k + length - 1]
        out.append(ids)
    return out


def make_corpus(tok, args):
    texts = []
    if args.samples:
        for s in load_samples(args.samples):
            texts.append(s.tokens)
    else:
        for _pool, row in load_prompts(args.prompt_dir, ["math", "code", "chat_if", "stem"], 400):
            texts.append(tok.encode(json.dumps(row["messages"]), add_special_tokens=False))
    corpus = [t for ids in texts for t in ids]
    while len(corpus) < 200_000:
        corpus = corpus + corpus
    return corpus


async def run_point(session, urls, bodies, length, conc, duration, warmup):
    """``conc`` closed-loop clients per server for ``duration`` s; tokens of requests completed in the window."""
    lat, toks = [], 0
    warm = time.time() + warmup
    t_end = time.time() + duration

    async def worker(w):
        nonlocal toks
        i = w
        while time.time() < t_end:
            body, url = bodies[i % len(bodies)], urls[i % len(urls)]
            i += conc * len(urls)
            b = time.time()
            async with session.post(f"{url}/inference/v1/generate", data=body,
                                    headers={"Content-Type": "application/json"}, timeout=1800) as r:
                raw = await r.read()
                if r.status != 200:
                    raise RuntimeError(f"HTTP {r.status}: {raw[:300]}")
            e = time.time()
            if warm <= e <= t_end:  # completions inside the window
                lat.append(e - b)
                toks += length

    await asyncio.gather(*(worker(w) for w in range(conc * len(urls))))
    tps = toks / (t_end - warm) / len(urls)
    p50 = statistics.median(lat) if lat else float("nan")
    p95 = float(np.percentile(lat, 95)) if lat else float("nan")
    return len(lat), tps, p50, p95


async def cmd_throughput(args):
    import aiohttp

    tok = load_tok(args.tokenizer)
    rng = random.Random(0)
    corpus = make_corpus(tok, args)
    urls = args.url.split(",")
    rows = []
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as session:
        for length in [int(x) for x in args.lengths.split(",")]:
            seqs = synth_sequences(tok, length, 64, rng, corpus)
            bodies = [_dumps(request_body(s, args.prompt_len)) for s in seqs]
            for conc in [int(x) for x in args.conc.split(",")]:
                n, tps, p50, p95 = await run_point(session, urls, bodies, length, conc, args.duration, args.warmup)
                rows.append((length, conc, n, tps, p50, p95))
                print(f"len {length:6d} conc {conc:3d}/server: {n:4d} req  {tps:9.0f} tok/s/server  "
                      f"p50 {p50:.2f}s p95 {p95:.2f}s", flush=True)
                await asyncio.sleep(2)
    print("| seq len | conc/server | requests | tok/s/server | p50 s | p95 s |\n|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]:.0f} | {r[4]:.2f} | {r[5]:.2f} |")


# -- client CPU -----------------------------------------------------------------------------------


def cmd_cpu(args):
    tok = load_tok(args.tokenizer)
    xt = load_tok(args.teacher_tokenizer) if args.teacher_tokenizer else None
    samples = load_samples(args.samples, args.limit) if args.samples else None
    if samples is None:  # synthetic: a long real-ish text as the continuation
        text = open(Path(__file__).resolve().parents[3] / "ohara/opd/loop.py").read() * 20
        gen = tok.encode("<think>\n" + text, add_special_tokens=False)
        msgs = [{"role": "user", "content": "Explain this code."}]
        prompt = tok.encode(qwen3_chat.generation_prompt(msgs, None, reasoning="medium"), add_special_tokens=False)
        samples = []
        for n in (2048, 8192, 16384):
            g = gen[:n] + [qwen3_chat.IM_END]
            samples.append(Sample(prompt + g, [0] * len(prompt) + [1] * len(g), [0.0] * len(prompt) + [-0.5] * len(g),
                                  len(prompt), msgs, None, "medium"))
    from ohara.opd.xtok import CrossTokenizerTemplate, build_cross_sequence, token_bytes

    if xt is not None:
        token_bytes(tok), token_bytes(xt)
        cross = CrossTokenizerTemplate(xt)
    for s in samples:
        n = len(s.tokens) - s.prompt_len
        t = time.perf_counter()
        seq = build_teacher_sequence(s, tok, TEMPLATES["qwen3_thinking_2507"])
        t_build = time.perf_counter() - t
        t = time.perf_counter()
        body = _dumps(request_body(seq.token_ids, seq.start))
        t_enc = time.perf_counter() - t
        t = time.perf_counter()
        import json as _json

        _json.dumps({"token_ids": seq.token_ids, "c": [[x] for x in seq.token_ids[seq.start:]]})
        t_json = time.perf_counter() - t
        # fake response: base64 npy float32 [rows, 1]
        import base64
        import io

        buf = io.BytesIO()
        np.save(buf, np.zeros((len(seq.token_ids) - seq.start, 1), np.float32))
        resp = _dumps({"prompt_token_id_logprobs": base64.b64encode(buf.getvalue()).decode()})
        t = time.perf_counter()
        m = _decode_matrix(_loads(resp)["prompt_token_id_logprobs"])
        seq.assign(m[:, 0], s)
        t_dec = time.perf_counter() - t
        line = (f"cont {n:6d} tok: exact build {1e3 * t_build:6.1f} ms, encode {1e3 * t_enc:5.1f} ms "
                f"(json lists {1e3 * t_json:5.1f} ms), body {len(body) / 1e3:.0f} kB, decode+assign {1e3 * t_dec:5.1f} ms")
        if xt is not None and not s.tools:
            t = time.perf_counter()
            build_cross_sequence(s, tok, cross)
            line += f", cross build {1e3 * (time.perf_counter() - t):6.1f} ms"
        print(line)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("rollouts", "check", "xtok", "throughput", "cpu"):
        q = sub.add_parser(name)
        q.add_argument("--tokenizer", required=True)
        q.add_argument("--teacher-tokenizer")
        q.add_argument("--prompt-dir", default="/data/users/shubham/ohara-ar/opd/prompts")
        q.add_argument("--pools", default="math,code,chat_if,stem,tools")
        q.add_argument("--domains", nargs="*")
        q.add_argument("--n", type=int, default=8)
        q.add_argument("--seed", type=int, default=0)
        q.add_argument("--samples")
        q.add_argument("--limit", type=int)
        q.add_argument("--url")
        q.add_argument("--template", default="qwen3_thinking_2507")
        q.add_argument("--chunks", default="mask")
        q.add_argument("--gen-tokens", type=int, default=3072)
        q.add_argument("--student-urls")
        q.add_argument("--max-tokens", type=int, default=8192)
        q.add_argument("--conc", default="16")
        q.add_argument("--out")
        q.add_argument("--lengths", default="2048,4096,8192,16384")
        q.add_argument("--prompt-len", type=int, default=400)
        q.add_argument("--duration", type=float, default=60)
        q.add_argument("--warmup", type=float, default=10)
    args = p.parse_args()
    if args.cmd == "rollouts":
        args.conc = int(args.conc)
    fn = {"rollouts": cmd_rollouts, "check": cmd_check, "xtok": cmd_xtok, "throughput": cmd_throughput,
          "cpu": cmd_cpu}[args.cmd]
    if asyncio.iscoroutinefunction(fn):
        asyncio.run(fn(args))
    else:
        fn(args)


if __name__ == "__main__":
    main()
