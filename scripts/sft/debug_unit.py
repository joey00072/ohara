"""Print examples of adapter / filter outcomes for one unit (development aid).

    python debug_unit.py --root R --unit swe_v35/... [--reason control_tokens_in_text] [--n 3]
"""

import argparse
import collections
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import adapters as A  # noqa: E402
import filters as F  # noqa: E402
import prep  # noqa: E402
import sft_sources as S  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--unit", required=True)
    ap.add_argument("--reason", default="")
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--rows", type=int, default=400)
    args = ap.parse_args()
    root = Path(args.root)
    unit = {u["name"]: u for u in json.loads((root / "units.json").read_text())}[args.unit]
    src = S.BY_NAME[unit["source"]]
    tok = prep.fast_tokenizer(root)
    shown = collections.Counter()
    ctx = {"file_tag": unit["tag"], "harness": None}
    for r, row in enumerate(prep.iter_rows(root, unit)):
        if r >= args.rows:
            break
        try:
            recs = list(A.ADAPTERS[src.adapter](src, row, ctx))
            out = []
            for rec in recs:
                reason, m = prep.measure(rec, tok, S.BY_NAME[rec["source"]].domain)
                out.append((reason, rec, m))
        except A.Reject as e:
            out = [(f"reject:{e}", None, {})]
            if args.reason and args.reason in str(e) and shown[str(e)] < args.n:
                shown[str(e)] += 1
                print("=== REJECT", e, "row keys", list(row))
                print(json.dumps(row, default=str, ensure_ascii=False)[:6000])
                traceback.print_exc(limit=2)
            continue
        for reason, rec, m in out:
            shown["all:" + str(reason)] += 1
            if args.reason and reason == args.reason and shown[reason] < args.n:
                shown[reason] += 1
                print("=== ", reason, m)
                if reason == "control_tokens_in_text":
                    for i, msg in enumerate(rec["messages"]):
                        for k in ("content", "reasoning_content"):
                            v = msg.get(k) or ""
                            mm = F.SPECIAL_RE.search(v)
                            if mm:
                                print(i, msg["role"], k, repr(v[max(0, mm.start() - 200):mm.end() + 200]))
                    print("tools hit:", bool(F.SPECIAL_RE.search(str(rec["tools"]))))
                else:
                    for msg in rec["messages"][:3] + rec["messages"][-3:]:
                        print(json.dumps(msg, ensure_ascii=False)[:1500])
    print({k: v for k, v in shown.items() if k.startswith("all:")})


if __name__ == "__main__":
    main()
