"""Per-source file ranges: stage-1 (front, estimated), unused middle, mid1-000 (back), and tokens.

Stage-1 shards and their assigned.txt logs are gone. prepare.py handed files out in order from the
front of the frozen files.json (val, then part-000, part-001), so stage 1 used files [0, K). K is
estimated from the token count of the stage-1 parts (windows x 4096 in the pre_decay trainer.json)
and a tokens-per-byte ratio measured on the source's current shards, plus a safety margin for the
files that were in flight when each part closed. Read-only: prints a table and writes JSON.

    python -I data_ranges.py --root DATA/tokens --trainer STAGE1/trainer.json --out ranges.json
"""

import argparse
import json
from pathlib import Path

SEQ = 4096


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--trainer", required=True, help="stage-1 pre_decay trainer.json")
    ap.add_argument("--margin", type=float, default=0.05, help="extra fraction of K for in-flight files")
    ap.add_argument("--min-margin-files", type=int, default=64)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(args.root)
    state = json.loads(Path(args.trainer).read_text())["data"]["parts"]
    report = {}
    print(f"{'source':18s} {'files':>7s} {'GB':>8s} {'val':>4s} {'s1_tok':>8s} {'K_est':>7s} {'K_safe':>7s} "
          f"{'back':>7s} {'mid_files':>9s} {'mid_tok':>8s} {'mid1_tok':>8s} {'tok/B':>6s} {'rev':>8s}")
    for src_dir in sorted(p for p in root.iterdir() if (p / "files.json").exists()):
        s = src_dir.name
        files = json.loads((src_dir / "files.json").read_text())
        sizes = [f["size"] for f in files]
        parts = {p.name: p for p in src_dir.iterdir() if p.is_dir()}
        assigned = {n: [int(x) for x in (p / "assigned.txt").read_text().split()]
                    for n, p in parts.items() if (p / "assigned.txt").exists()}
        tok = byt = 0
        part_tok = {}
        for n, p in parts.items():
            t = 0
            for sc in p.glob("[0-9]*.json"):
                try:
                    m = json.loads(sc.read_text())
                except ValueError:
                    continue
                t += m.get("tokens", 0)
                if n.startswith("mid1-") and m.get("file_bytes"):  # uncapped shards only
                    tok += m["tokens"]
                    byt += m["file_bytes"]
            part_tok[n] = t
        ratio = tok / byt if byt else None
        val = assigned.get("val", [])
        mid1 = [i for n, a in assigned.items() if n.startswith("mid1-") for i in a]
        back = min(mid1) if mid1 else len(files)
        front_other = {n: (min(a), max(a)) for n, a in assigned.items()
                       if not n.startswith("mid1-") and n != "val" and a}
        s1_windows = sum(w[1] for w in state.get(s, []))
        s1_tok = s1_windows * SEQ
        k_est = k_safe = None
        if s in state and ratio:
            need, acc, k = s1_tok, 0.0, max(val, default=-1) + 1
            while k < len(files) and acc < need:
                acc += sizes[k] * ratio
                k += 1
            k_est = k
            k_safe = min(len(files), k + max(args.min_margin_files, int(args.margin * k)))
        start = k_safe if k_safe is not None else max(val, default=-1) + 1
        mid_files = max(0, back - start)
        mid_tok = sum(sizes[start:back]) * ratio if ratio else None
        rev = files[0].get("revision", "")[:8]
        report[s] = dict(files=len(files), gb=sum(sizes) / 1e9, val=val, s1_tokens=s1_tok, k_est=k_est,
                         k_safe=k_safe, mid1_back=back, mid1_files=len(mid1), mid_range=[start, back],
                         mid_files=mid_files, mid_tokens_est=mid_tok, tokens_per_byte=ratio,
                         part_tokens=part_tok, other_front_parts=front_other,
                         repos=sorted({(f["repo"], f.get("revision")) for f in files}))
        fmt = lambda x: "-" if x is None else f"{x / 1e9:.1f}B"  # noqa: E731
        print(f"{s:18s} {len(files):7d} {sum(sizes) / 1e9:8.1f} {len(val):4d} {fmt(s1_tok if s in state else None):>8s} "
              f"{str(k_est):>7s} {str(k_safe):>7s} {back:7d} {mid_files:9d} {fmt(mid_tok):>8s} "
              f"{fmt(part_tok.get('mid1-000')):>8s} {(ratio or 0):6.3f} {rev:>8s}  {front_other or ''}")
    Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
