"""OPD smoke checks against live servers (no training): rollouts, exact vs cross-tokenizer teacher scoring.

    python scripts/opd/smoke_check.py --student http://host:8100 --teacher http://host:8200 \
        --tokenizer <qwen3 tokenizer dir> --teacher-tokenizer <teacher model dir> --prompts smoke.jsonl --out out.json

1. N thinking-mode rollouts (low/medium) on the student engine: lengths, stop reasons, logprobs present.
2. Each sample scored by the teacher through the exact path (``qwen3`` template) and through the
   cross-tokenizer path (``cross``, the teacher's own tokenizer and chat template). With a Qwen3-vocab
   teacher both must give the same per-token reference log-probs (to bf16 / batch noise): this validates
   ``ohara.opd.xtok`` end to end before it is pointed at Qwen3.8-27B.
3. Reports the per-token reverse KL (student rollout lp - teacher lp) per mode and the unscored counts.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import statistics
from pathlib import Path


async def main(args):
    import aiohttp
    from transformers import AutoTokenizer

    from ohara.opd.rollout import Prompt, StudentClient, rollout_single_turn
    from ohara.opd.teacher import TeacherClient

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    teacher_tok = AutoTokenizer.from_pretrained(args.teacher_tokenizer)
    xtok = None
    if args.xtok_tokenizer:  # alignment stats against a real other-vocab teacher (tokenizer only, no server)
        from ohara.opd.xtok import CrossTokenizerTemplate, build_cross_sequence

        xt = AutoTokenizer.from_pretrained(args.xtok_tokenizer)
        jinja = Path(args.xtok_tokenizer) / "chat_template.jinja"
        if jinja.exists():
            xt.chat_template = jinja.read_text()
        xtok = CrossTokenizerTemplate(xt)
    rows = [json.loads(line) for line in Path(args.prompts).read_text().splitlines() if line.strip()]
    random.Random(0).shuffle(rows)
    rows = rows[: args.n]
    student = StudentClient([args.student], sampling={"temperature": 1.0, "top_p": 1.0})
    exact = TeacherClient([args.teacher], tok, "qwen3")
    cross = TeacherClient([args.teacher], tok, "cross", teacher_tokenizer=teacher_tok) if args.cross else None
    report = {"samples": []}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as session:
        async def one(i, row):
            mode = ("low", "medium")[i % 2]
            prompt = Prompt(row["messages"], row.get("tools") or None, mode, row.get("domain", "smoke"),
                            str(row.get("id", i)), args.max_tokens)
            sample = await rollout_single_turn(student, session, tok, prompt, group=str(i))
            if sample.tools and cross is not None:
                cross_ref = None
            else:
                copy = json.loads(json.dumps(sample.__dict__, default=str))
                await exact.score(session, sample)
                exact_ref = sample.teacher_logprobs
                cross_ref = None
                if cross is not None:
                    from ohara.opd.types import Sample

                    twin = Sample(**{k: v for k, v in copy.items() if k in Sample.__dataclass_fields__})
                    await cross.score(session, twin)
                    cross_ref = twin.teacher_logprobs
                sample.teacher_logprobs = exact_ref
            gen = sample.tokens[sample.prompt_len:]
            pairs = [(lp, ref) for lp, ref, m in zip(sample.logprobs, sample.teacher_logprobs, sample.mask)
                     if m and math.isfinite(ref)]
            from ohara.opd.loop import loop_like, think_tokens

            entry = {"id": prompt.task_id, "mode": mode, "domain": prompt.domain, "gen_tokens": len(gen),
                     "think_tokens": think_tokens(sample), "loop": loop_like(tok, sample),
                     "truncated": sample.truncated, "ends_im_end": bool(gen) and gen[-1] == 151645,
                     "has_think_close": 151668 in gen,
                     "reverse_kl": statistics.fmean(lp - ref for lp, ref in pairs) if pairs else None,
                     "scored": len(pairs), "unscored": sample.info.get("teacher_unscored")}
            if cross_ref is not None:
                diffs = [abs(a - b) for a, b, m in zip(sample.teacher_logprobs, cross_ref, sample.mask)
                         if m and math.isfinite(a) and math.isfinite(b)]
                entry["cross_vs_exact_max"] = max(diffs) if diffs else None
                entry["cross_vs_exact_mean"] = statistics.fmean(diffs) if diffs else None
                entry["cross_scored"] = len(diffs)
            if xtok is not None and not sample.tools:
                try:
                    entry["xtok"] = build_cross_sequence(sample, tok, xtok).stats
                except ValueError as e:
                    entry["xtok_error"] = str(e)[:200]
            if i < 3:
                entry["text"] = tok.decode(gen)[:1500]
            report["samples"].append(entry)

        await asyncio.gather(*(one(i, r) for i, r in enumerate(rows)))
    s = report["samples"]
    by_mode = {}
    for mode in ("low", "medium"):
        m = [e for e in s if e["mode"] == mode]
        kls = [e["reverse_kl"] for e in m if e["reverse_kl"] is not None]
        by_mode[mode] = {"n": len(m), "mean_gen": statistics.fmean(e["gen_tokens"] for e in m) if m else 0,
                         "mean_think": statistics.fmean(e["think_tokens"] for e in m) if m else 0,
                         "loops": sum(e["loop"] for e in m),
                         "truncated": sum(e["truncated"] for e in m), "think_closed": sum(e["has_think_close"] for e in m),
                         "reverse_kl_mean": statistics.fmean(kls) if kls else None}
    report["summary"] = by_mode
    if args.cross:
        maxes = [e["cross_vs_exact_max"] for e in s if e.get("cross_vs_exact_max") is not None]
        means = [e["cross_vs_exact_mean"] for e in s if e.get("cross_vs_exact_mean") is not None]
        report["summary"]["cross_vs_exact"] = {"max": max(maxes) if maxes else None,
                                               "mean": statistics.fmean(means) if means else None}
    if xtok is not None:
        per = {}
        for e in s:
            x = e.get("xtok")
            if x:
                d = per.setdefault(e["domain"], {"chunks": 0, "chunks_1to1": 0, "multi_chunk_tokens": 0,
                                                 "unscored_tokens": 0, "gen_tokens": 0})
                for k in x:
                    d[k] += x[k]
                d["gen_tokens"] += e["gen_tokens"]
        for d in per.values():
            d["one_to_one_frac"] = d["chunks_1to1"] / max(d["chunks"], 1)
            d["masked_token_frac"] = d["unscored_tokens"] / max(d["gen_tokens"], 1)
        report["summary"]["xtok_qwen38"] = per
        report["summary"]["xtok_errors"] = sum("xtok_error" in e for e in s)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps(report["summary"], indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--student", required=True)
    p.add_argument("--teacher", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--teacher-tokenizer", required=True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--cross", action="store_true")
    p.add_argument("--xtok-tokenizer", default="", help="other-vocab teacher dir (Qwen3.8-27B): alignment stats")
    p.add_argument("--out", required=True)
    asyncio.run(main(p.parse_args()))
