"""BFCL first-answer-token probe (INCIDENTS S24): learned prose preference or decode near-tie?

    python scripts/sft/smoke/bfcl_first_token_probe.py --ckpt C [--n 60] [--reasoning off] [--no-prefill]

For BFCL prompts (simple / multiple / live_simple, which always need a call), render the eval suite's exact chat
prompt (`qwen3_chat.generation_prompt` + `bfcl.to_tools`; reasoning off ends with the empty-think prefill) and score the
model's next-token distribution at the first answer position: log p(<tool_call>), the top-1 token and its log p,
<tool_call>'s rank. ``--no-prefill`` drops the off-mode empty-think prefill (the prompt ends at
"<|im_start|>assistant\n"): in training, call turns that are followed by a tool response get no think block, so
"empty think -> <tool_call>" never occurs (INCIDENTS S26). Summary: share of prompts where <tool_call> is top-1, share within ln 2 / ln 10 of top-1, median gap.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "eval"))

TOOL_CALL = 151657


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--reasoning", default="off")
    ap.add_argument("--no-prefill", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    import torch

    from posttrain import bfcl, data
    from posttrain.tasks import BFCLTask

    from ohara import qwen3_chat as Q
    from ohara.serve import Engine

    items = BFCLTask().load(data.default_cache(), categories=["simple", "multiple", "live_simple"])
    per = max(1, args.n // 3)
    chosen = []
    for category in ("simple", "multiple", "live_simple"):
        chosen += [i for i in items if i["category"] == category][:per]
    engine = Engine.from_checkpoint(args.ckpt, device="cuda:0", dtype=torch.bfloat16, max_batch=8, max_seq_len=16384)
    tok = engine.tokenizer
    rows = []
    for item in chosen:
        prompt = Q.generation_prompt(item["messages"], bfcl.to_tools(item["functions"]), reasoning=args.reasoning)
        if args.no_prefill:
            prompt = prompt.removesuffix(Q.EMPTY_THINK)
        ids = tok.encode(prompt, add_special_tokens=False)
        logp, top = engine.prompt_logprobs(ids + [TOOL_CALL], top=10)[-1]
        top_id, top_lp = top[0]
        rank = next((k for k, (t, _) in enumerate(top) if t == TOOL_CALL), None)
        rows.append({"id": item["id"], "category": item["category"], "logp_tool_call": logp, "top_id": top_id,
                     "top_token": tok.decode([top_id]), "top_logp": top_lp, "gap": top_lp - logp,
                     "rank_in_top10": rank, "top5": [(tok.decode([t]), round(lp, 3)) for t, lp in top[:5]]})
    engine.close()
    gaps = [r["gap"] for r in rows]
    summary = {
        "ckpt": args.ckpt, "reasoning": args.reasoning, "prefill": not args.no_prefill, "n": len(rows),
        "tool_call_top1": sum(r["rank_in_top10"] == 0 for r in rows) / len(rows),
        "within_ln2": sum(g <= math.log(2) for g in gaps) / len(rows),
        "within_ln10": sum(g <= math.log(10) for g in gaps) / len(rows),
        "median_gap_nats": statistics.median(gaps), "mean_p_tool_call": statistics.mean(math.exp(r["logp_tool_call"]) for r in rows),
        "top1_tokens": dict(sorted(((t, sum(r["top_token"] == t for r in rows)) for t in {r["top_token"] for r in rows}),
                                   key=lambda kv: -kv[1])[:10]),
    }
    print(json.dumps(summary, indent=1))
    for r in rows[:12]:
        print(r["id"], f"p(tool_call)={math.exp(r['logp_tool_call']):.4f}", f"top={r['top_token']!r} p={math.exp(r['top_logp']):.3f}",
              "top5", r["top5"])
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
