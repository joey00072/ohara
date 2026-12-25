"""Summarize engine replay artifacts locally, without importing torch or the tokenizer."""

from __future__ import annotations

import argparse
import collections
import hashlib
import html
import json
from pathlib import Path


def prompt_summary(path):
    lengths, pools, efforts, unique = [], collections.Counter(), collections.Counter(), set()
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            lengths.append(len(row["ids"]))
            pools[row["pool"]] += 1
            efforts[row["effort"]] += 1
            unique.add(hashlib.sha256(json.dumps(row["ids"]).encode()).digest())
    lengths.sort()
    return {"n": len(lengths), "unique": len(unique), "pools": dict(pools), "efforts": dict(efforts),
            "min": min(lengths), "p50": lengths[len(lengths) // 2],
            "p95": lengths[int(len(lengths) * .95)], "max": max(lengths),
            "mean": round(sum(lengths) / len(lengths), 1)}


def read_results(paths):
    return [dict(json.loads(line), artifact=str(path)) for path in paths
            for line in Path(path).read_text().splitlines() if line.strip()]


def table(rows):
    print("| Configuration | tok/s/GPU | 10s min/median | completions/min | TTFT mean/p95 s | zero windows |")
    print("|---|---:|---:|---:|---:|---:|")
    for r in rows:
        def fmt(key, r=r):
            value = r.get(key)
            return f"{value:.2f}" if value is not None else "n/a"
        print(f'| {r["label"]} | {r["gen_tps_mean"]:,} | {r["win_min"]:,}/{r["win_median"]:,} '
              f'| {r["done_per_min"]:.1f} | {fmt("ttft_mean_s")}/{fmt("ttft_p95_s")} '
              f'| {r["zero_windows"]}/{len(r["windows"])} |')


def chart(rows):
    maximum = max((r["gen_tps_mean"] for r in rows), default=1) * 1.1
    bars = []
    for r in rows:
        width = 100 * r["gen_tps_mean"] / maximum
        minimum = 100 * r["win_min"] / maximum
        bars.append(f'<div class="row"><span>{html.escape(r["label"])}</span>'
                    f'<div class="track"><div class="mean" style="width:{width}%"></div>'
                    f'<div class="minimum" style="left:{minimum}%"></div></div>'
                    f'<b>{r["gen_tps_mean"]:,}</b></div>')
    return '''<!doctype html><html><head><meta charset="utf-8"><style>
:root {font-family:var(--font-sans);color:var(--foreground)}
body {margin:0} p {color:var(--muted-foreground);font-size:12px;margin:6px 0 14px}
.row {display:grid;grid-template-columns:minmax(120px,220px) minmax(80px,1fr) 55px;gap:10px;
      align-items:center;margin:10px 0;font-size:12px}
.row span {overflow-wrap:anywhere}.row b {font-variant-numeric:tabular-nums;text-align:right}
.track {height:18px;position:relative;background:var(--secondary);border-radius:3px}
.mean {height:18px;background:var(--chart-1);border-radius:3px}
.minimum {position:absolute;top:-3px;height:24px;width:3px;background:var(--chart-2)}
</style></head><body><p>Generation tokens/s per GPU · bar = measured mean · marker = minimum 10-second window</p>''' + "".join(bars) + "</body></html>"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="*")
    parser.add_argument("--prompts")
    parser.add_argument("--html")
    args = parser.parse_args()
    if args.prompts:
        print(json.dumps(prompt_summary(args.prompts), indent=2))
    rows = read_results(args.results)
    if rows:
        table(rows)
    if args.html:
        Path(args.html).write_text(chart(rows))


if __name__ == "__main__":
    main()
