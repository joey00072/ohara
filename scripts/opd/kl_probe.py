"""OPD teacher / student KL probe against live servers (no training).

    python scripts/opd/kl_probe.py --student sft=http://h:8100 --student sft2=http://h:8101 \
        --teacher qwen38=http://h:8200 --teacher t30b=http://h:8201 --tokenizer <student export> \
        --xtok-tokenizer <Qwen3.8-27B dir> --prompt-dir <dir> [--prompt-dir <fallback>] --out <dir>

Every student rolls out the SAME prompts with the SAME reasoning mode (thinking only: low / medium / high),
and every rollout is scored by every teacher that can take it (the cross-tokenizer teacher skips tool samples).
Per student x teacher x domain (and x mode): per-token reverse KL ``lp_student - lp_teacher`` on student-sampled
tokens (mean, p50/p90/p99, fraction with |adv| > 5), split into thinking / answer tokens; per sample: thinking
tokens, truncation, loops (``ohara.opd.loop.loop_like``), xtok chunk stats; math accuracy and the teacher
log-ratio gap between correct and incorrect samples (informativeness).

Outputs: ``rollouts_<student>.jsonl`` (tokens + logprobs, for rescoring), ``samples.jsonl`` (per sample x teacher),
``summary.json`` and a printed table.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

DOMAINS = ("math", "code", "chat_if", "stem", "tools")
MODES = {"low": 0.25, "medium": 0.6, "high": 0.15}
CROSS = "cross"


def parse_jsonl(path: Path) -> list[dict]:
    """Rows of a JSONL file; unparseable lines (a pool still being written) are skipped."""
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return [r for r in rows if isinstance(r, dict) and r.get("messages")]


def load_prompts(domain: str, dirs: list[str], n: int, rng: random.Random) -> tuple[list[dict], str]:
    for d in dirs:
        path = Path(d) / f"{domain}.jsonl"
        # a pool file counts only once its stats file exists (the prompt builder writes it last)
        if path.exists() and path.stat().st_size and (Path(d) / f"{domain}.stats.json").exists():
            rows = parse_jsonl(path)
            break
    else:  # fall back to the mixed smoke pool, filtered by origin domain
        path = next((Path(d) / "smoke.jsonl" for d in dirs if (Path(d) / "smoke.jsonl").exists()), None)
        if path is None:
            return [], ""
        rows = [r for r in parse_jsonl(path)
                if domain in (r.get("domain"), r.get("pool"), str(r.get("id", "")).split(":")[0])]
    rng.shuffle(rows)
    return rows[: 4 * n], str(path)  # extra rows: some are dropped by the prompt-length filter


def pick_mode(row: dict, rng: random.Random) -> str:
    allowed = [m for m in (row.get("modes") or list(MODES)) if m in MODES] or list(MODES)
    modes = {m: w for m, w in MODES.items() if m in allowed}
    return rng.choices(list(modes), weights=list(modes.values()))[0]


def math_correct(text: str, gold) -> bool | None:
    if gold is None or str(gold).strip() == "":
        return None
    from math_grade import extract_answer, is_equiv  # scripts/eval/posttrain

    answer = text.split("</think>")[-1] if "</think>" in text else ""
    pred = extract_answer(answer)
    return bool(pred is not None and is_equiv(pred, str(gold)))


def pct(values, q):
    return float(np.percentile(values, q)) if len(values) else None


def kl_stats(diffs: np.ndarray) -> dict:
    """``diffs``: per-token lp_student - lp_teacher (reverse KL estimate; advantage = -diff)."""
    if not len(diffs):
        return {"tokens": 0}
    return {"tokens": int(len(diffs)), "kl_mean": float(diffs.mean()), "p50": pct(diffs, 50), "p90": pct(diffs, 90),
            "p99": pct(diffs, 99), "abs_adv_gt5": float((np.abs(diffs) > 5).mean()),
            "adv_lt_m5": float((diffs > 5).mean())}


async def main(args):
    import aiohttp
    from transformers import AutoTokenizer

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval" / "posttrain"))
    from ohara import qwen3_chat
    from ohara.opd.loop import loop_like, think_tokens
    from ohara.opd.rollout import Prompt, StudentClient, rollout_single_turn
    from ohara.opd.teacher import TeacherClient

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    students = dict(s.split("=", 1) for s in args.student)
    teachers: dict[str, TeacherClient] = {}
    for spec in args.teacher:
        name, rest = spec.split("=", 1)
        template, url = rest.split("@", 1) if "@" in rest else ("qwen3_thinking_2507", rest)
        if template == CROSS:
            xt = AutoTokenizer.from_pretrained(args.xtok_tokenizer)
            jinja = Path(args.xtok_tokenizer) / "chat_template.jinja"
            if jinja.exists():
                xt.chat_template = jinja.read_text()
            client = TeacherClient([url], tok, CROSS, teacher_tokenizer=xt, concurrency=args.teacher_concurrency,
                                   timeout=3600.0)
        else:
            client = TeacherClient([url], tok, template, concurrency=args.teacher_concurrency, timeout=3600.0)
        client.cross = template == CROSS
        teachers[name] = client
    print(f"students {students}\nteachers {[(n, 'cross' if c.cross else c.template.name) for n, c in teachers.items()]}",
          flush=True)

    # Prompts: the same rows and modes for every student.
    rng = random.Random(args.seed)
    prompts: list[Prompt] = []
    sources = {}
    for domain in args.domains:
        rows, src = load_prompts(domain, args.prompt_dir, args.n, rng)
        sources[domain] = src
        kept = 0
        for row in rows:
            if kept >= args.n:
                break
            mode = pick_mode(row, rng)
            tools = row.get("tools") or None
            ids = tok.encode(qwen3_chat.generation_prompt(row["messages"], tools, reasoning=mode),
                             add_special_tokens=False)
            if len(ids) > args.max_prompt_tokens:
                continue
            budget = {"low": args.max_tokens_low, "medium": args.max_tokens_medium, "high": args.max_tokens_high}[mode]
            prompts.append(Prompt(row["messages"], tools, mode, domain, str(row["id"]), budget, row.get("answer")))
            kept += 1
        print(f"{domain}: {kept} prompts from {src}", flush=True)
    (out / "prompts.json").write_text(json.dumps({"sources": sources, "n": len(prompts),
                                                  "modes": dict(Counter(p.reasoning for p in prompts))}))

    records: list[dict] = []
    tok_diffs: dict[tuple, list[np.ndarray]] = defaultdict(list)  # (student, teacher, domain, mode, part) -> arrays
    errors: list[str] = []
    progress = defaultdict(int)
    t0 = time.time()

    async def score(session, sname, tname, client, sample, base):
        if client.cross and sample.tools:
            return
        twin = copy.copy(sample)
        twin.info = dict(sample.info)
        try:
            await client.score(session, twin)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{sname}/{tname}/{sample.task_id}: {type(e).__name__}: {str(e)[:300]}")
            progress[f"err/{tname}"] += 1
            return
        gen_start = sample.prompt_len
        gen = sample.tokens[gen_start:]
        think_end = gen_start + (gen.index(qwen3_chat.THINK_END) if qwen3_chat.THINK_END in gen else len(gen))
        idx = [t for t in range(gen_start, len(sample.tokens))
               if sample.mask[t] and math.isfinite(twin.teacher_logprobs[t])]
        lp = np.asarray([sample.logprobs[t] for t in idx], dtype=np.float64)
        ref = np.asarray([twin.teacher_logprobs[t] for t in idx], dtype=np.float64)
        diffs = lp - ref
        think = np.asarray([t <= think_end for t in idx], dtype=bool)
        if not sample.truncated:  # truncated samples are masked in training: KL stats on the rest
            for d in (sample.domain, "all"):
                for m in (sample.reasoning, "all"):
                    key = (sname, tname, d, m)
                    tok_diffs[key + ("all",)].append(diffs)
                    tok_diffs[key + ("think",)].append(diffs[think])
                    tok_diffs[key + ("answer",)].append(diffs[~think])
        rec = dict(base, teacher=tname, scored=len(idx), unscored=sample.num_trained - len(idx),
                   kl=float(diffs.mean()) if len(diffs) else None,
                   kl_sum=float(diffs.sum()), abs_adv_gt5=int((np.abs(diffs) > 5).sum()),
                   teacher_tokens=twin.info.get("teacher_tokens"), xtok=twin.info.get("xtok"))
        records.append(rec)
        progress[f"scored/{tname}"] += 1

    async def one(session, sname, sclient, prompt, fh, scoring):
        try:
            sample = await rollout_single_turn(sclient, session, tok, prompt, group=prompt.task_id)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{sname}/rollout/{prompt.task_id}: {type(e).__name__}: {str(e)[:300]}")
            progress[f"err/rollout/{sname}"] += 1
            return
        text = tok.decode(sample.tokens[sample.prompt_len:], skip_special_tokens=False)
        correct = math_correct(text, prompt.answer) if prompt.domain == "math" else None
        base = {"student": sname, "id": prompt.task_id, "domain": prompt.domain, "mode": prompt.reasoning,
                "gen_tokens": sample.num_trained, "think_tokens": think_tokens(sample),
                "truncated": sample.truncated, "loop": loop_like(tok, sample), "correct": correct}
        fh.write(json.dumps({**base, "prompt_len": sample.prompt_len, "tokens": sample.tokens,
                             "logprobs": [round(x, 5) for x in sample.logprobs[sample.prompt_len:]]}) + "\n")
        progress[f"rollouts/{sname}"] += 1
        records.append(dict(base, teacher=None))
        scoring.extend(asyncio.ensure_future(score(session, sname, tname, c, sample, base))
                       for tname, c in teachers.items())

    async def report_progress():
        while True:
            await asyncio.sleep(60)
            print(f"[{time.time() - t0:6.0f}s] {dict(progress)}", flush=True)
            for key, arrays in list(tok_diffs.items()):  # running token-weighted KL, finished samples so far
                if key[3] == "all" and key[4] == "all" and arrays:
                    d = np.concatenate(arrays)
                    print(f"   running KL {key[0]}/{key[1]}/{key[2]}: n_tok={len(d)} mean={d.mean():.3f} "
                          f"p90={np.percentile(d, 90):.3f} |adv|>5={(np.abs(d) > 5).mean():.4f}", flush=True)

    connector = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=connector, timeout=aiohttp.ClientTimeout(total=None)) as session:
        ticker = asyncio.ensure_future(report_progress())
        scoring: list[asyncio.Future] = []
        handles = {s: open(out / f"rollouts_{s}.jsonl", "w") for s in students}
        clients = {s: StudentClient([u], sampling={"temperature": 1.0, "top_p": 1.0}, per_engine=args.per_engine)
                   for s, u in students.items()}
        await asyncio.gather(*(one(session, s, clients[s], p, handles[s], scoring) for p in prompts for s in students))
        for h in handles.values():
            h.close()
        print(f"[{time.time() - t0:6.0f}s] rollouts done; scoring {len(scoring)} requests", flush=True)
        await asyncio.gather(*scoring)
        ticker.cancel()
    print(f"[{time.time() - t0:6.0f}s] scoring done {dict(progress)}", flush=True)

    # -- summary ---------------------------------------------------------------------------------------
    roll = [r for r in records if r["teacher"] is None]
    scored = [r for r in records if r["teacher"] is not None]
    with open(out / "samples.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    summary: dict = {"rollouts": {}, "kl": {}, "xtok": {}, "math": {}, "errors": errors[:50],
                     "n_errors": len(errors), "prompt_sources": sources}
    for s in students:
        for d in list(args.domains) + ["all"]:
            for m in list(MODES) + ["all"]:
                rs = [r for r in roll if r["student"] == s and d in (r["domain"], "all") and m in (r["mode"], "all")]
                if not rs:
                    continue
                summary["rollouts"][f"{s}/{d}/{m}"] = {
                    "n": len(rs), "think_tokens_mean": float(np.mean([r["think_tokens"] for r in rs])),
                    "think_tokens_p90": pct([r["think_tokens"] for r in rs], 90),
                    "gen_tokens_mean": float(np.mean([r["gen_tokens"] for r in rs])),
                    "truncated_frac": float(np.mean([r["truncated"] for r in rs])),
                    "loop_frac": float(np.mean([r["loop"] for r in rs]))}
    for key, arrays in tok_diffs.items():
        summary["kl"]["/".join(key)] = kl_stats(np.concatenate(arrays) if arrays else np.zeros(0))
    for s in students:
        for t, c in teachers.items():
            rs = [r for r in scored if r["student"] == s and r["teacher"] == t]
            # per-sample mean KL (sample-weighted) next to the token-weighted one
            summary["kl"][f"{s}/{t}/all/all/sample_mean"] = {
                "kl_sample_mean": float(np.mean([r["kl"] for r in rs if r["kl"] is not None and not r["truncated"]]))
                if rs else None}
            if c.cross:
                for d in list(args.domains) + ["all"]:
                    xs = [r for r in rs if r.get("xtok") and d in (r["domain"], "all")]
                    if not xs:
                        continue
                    tot = defaultdict(int)
                    for r in xs:
                        for k, v in r["xtok"].items():
                            tot[k] += v
                    gen = sum(r["gen_tokens"] for r in xs)
                    summary["xtok"][f"{s}/{t}/{d}"] = {
                        "one_to_one_chunk_frac": tot["chunks_1to1"] / max(tot["chunks"], 1),
                        "masked_token_frac": tot["unscored_tokens"] / max(gen, 1),
                        "multi_chunk_token_frac": tot["multi_chunk_tokens"] / max(gen, 1), "samples": len(xs)}
            mr = [r for r in rs if r["domain"] == "math" and r["correct"] is not None and r["kl"] is not None
                  and not r["truncated"]]
            good = [-r["kl"] for r in mr if r["correct"]]
            bad = [-r["kl"] for r in mr if not r["correct"]]
            summary["math"][f"{s}/{t}"] = {
                "n_correct": len(good), "n_incorrect": len(bad),
                "teacher_logratio_correct": float(np.mean(good)) if good else None,
                "teacher_logratio_incorrect": float(np.mean(bad)) if bad else None,
                "gap": float(np.mean(good) - np.mean(bad)) if good and bad else None}
        mr = [r for r in roll if r["student"] == s and r["domain"] == "math" and r["correct"] is not None]
        summary["math"][f"{s}/accuracy"] = {
            "acc": float(np.mean([r["correct"] for r in mr])) if mr else None, "n": len(mr),
            **{f"acc_{m}": float(np.mean([r["correct"] for r in mr if r["mode"] == m]))
               for m in MODES if any(r["mode"] == m for r in mr)}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    # -- table -----------------------------------------------------------------------------------------
    print("\nstudent  teacher  domain   n    KL    p50    p90    p99  |adv|>5  KLthink KLans  think  trunc  loop")
    for s in students:
        for t in teachers:
            for d in list(args.domains) + ["all"]:
                k = summary["kl"].get(f"{s}/{t}/{d}/all/all")
                ro = summary["rollouts"].get(f"{s}/{d}/all")
                if not k or not k.get("tokens") or not ro:
                    continue
                kt = summary["kl"].get(f"{s}/{t}/{d}/all/think", {})
                ka = summary["kl"].get(f"{s}/{t}/{d}/all/answer", {})
                print(f"{s:7s} {t:7s} {d:8s} {ro['n']:4d} {k['kl_mean']:6.3f} {k['p50']:6.3f} {k['p90']:6.3f} "
                      f"{k['p99']:6.2f} {k['abs_adv_gt5']:7.4f} {kt.get('kl_mean', float('nan')):7.3f} "
                      f"{ka.get('kl_mean', float('nan')):6.3f} {ro['think_tokens_mean']:6.0f} "
                      f"{ro['truncated_frac']:6.3f} {ro['loop_frac']:5.3f}")
    print("\nper mode (all domains):")
    for s in students:
        for t in teachers:
            for m in MODES:
                k = summary["kl"].get(f"{s}/{t}/all/{m}/all")
                ro = summary["rollouts"].get(f"{s}/all/{m}")
                if k and k.get("tokens") and ro:
                    print(f"  {s} {t} {m:6s} n={ro['n']:4d} KL={k['kl_mean']:.3f} p90={k['p90']:.3f} "
                          f"|adv|>5={k['abs_adv_gt5']:.4f} think={ro['think_tokens_mean']:.0f} "
                          f"trunc={ro['truncated_frac']:.3f} loop={ro['loop_frac']:.3f}")
    print("\nxtok:", json.dumps(summary["xtok"], indent=1))
    print("math:", json.dumps(summary["math"], indent=1))
    print(f"errors: {len(errors)}", *errors[:10], sep="\n  ")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--student", action="append", required=True, help="name=url")
    p.add_argument("--teacher", action="append", required=True, help="name=[template@]url; template cross|qwen3_thinking_2507")
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--xtok-tokenizer", default="")
    p.add_argument("--prompt-dir", action="append", required=True)
    p.add_argument("--domains", nargs="+", default=list(DOMAINS))
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--max-prompt-tokens", type=int, default=4096)
    p.add_argument("--max-tokens-low", type=int, default=8192)
    p.add_argument("--max-tokens-medium", type=int, default=16384)
    p.add_argument("--max-tokens-high", type=int, default=16384)
    p.add_argument("--per-engine", type=int, default=256)
    p.add_argument("--teacher-concurrency", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    asyncio.run(main(p.parse_args()))
