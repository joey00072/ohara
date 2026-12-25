"""A quick prompt pool for the OPD smoke only (NOT decontaminated; never use it for real training).

    python scripts/opd/quick_smoke_pool.py --norm $OHARA_AR/sft-prep/norm --out smoke_quick.jsonl --per-source 80

Takes the first records of a few normalized SFT sources and keeps the context up to the first assistant turn.
"""

import argparse
import glob
import json

import pyarrow.parquet as pq

SOURCES = {"math_v2": "math", "cp_python": "code", "ifchat_v3": "chat_if", "science_v2": "stem", "agentic_v4": "tools",
           "toucan_sft": "tools"}


def _load(value):
    return json.loads(value) if isinstance(value, str) else value


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--norm", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--per-source", type=int, default=80)
    args = p.parse_args()
    n = 0
    with open(args.out, "w") as out:
        for source, domain in SOURCES.items():
            files = sorted(glob.glob(f"{args.norm}/{source}/*.parquet"))
            if not files:
                continue
            table = pq.ParquetFile(files[0]).read_row_group(0)
            kept = 0
            for row in table.to_pylist():
                messages = _load(row.get("messages")) or []
                cut = next((i for i, m in enumerate(messages) if m.get("role") == "assistant"), len(messages))
                context = [{"role": m["role"], "content": m.get("content") or ""} for m in messages[:cut]
                           if m.get("role") in ("system", "user")]
                if not context or context[-1]["role"] != "user" or len(json.dumps(context)) > 6000:
                    continue
                tools = _load(row.get("tools")) or None
                out.write(json.dumps({"id": f"{source}:{row.get('id')}", "domain": domain, "messages": context,
                                      "tools": tools, "modes": ["low", "medium", "high"], "prompt_tokens": 0},
                                     ensure_ascii=False) + "\n")
                kept += 1
                if kept >= args.per_source:
                    break
            n += kept
            print(source, kept)
    print("total", n)


if __name__ == "__main__":
    main()
