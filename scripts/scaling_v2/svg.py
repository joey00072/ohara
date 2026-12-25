"""Dependency-free SVG line/scatter plots for the scaling report (no matplotlib in the env).

One axis per chart, log or linear; series keep a fixed color slot by their order in the call
(color follows the entity), points are >= 8px markers with a surface ring, lines 2px, and a legend
is always drawn for two or more series. Light and dark surfaces via prefers-color-scheme.
"""

from __future__ import annotations

import html
import math
from pathlib import Path

# Reference categorical palette (dataviz skill references/palette.md), light / dark steps.
LIGHT = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
DARK = ("#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767")
W, H = 760, 460
LEFT, RIGHT, TOP, BOTTOM = 72, 190, 44, 56


def _ticks(lo, hi, log):
    if log:
        a, b = math.floor(math.log10(lo)), math.ceil(math.log10(hi))
        ticks = [10.0 ** e for e in range(a, b + 1)]
        if len([t for t in ticks if lo <= t <= hi]) < 2:
            ticks = sorted({m * 10.0 ** e for e in range(a, b + 1) for m in (1, 2, 5)})
        return [t for t in ticks if lo <= t <= hi]
    step = 10 ** math.floor(math.log10((hi - lo) / 4 or 1))
    for m in (1, 2, 5, 10):
        if (hi - lo) / (step * m) <= 6:
            step *= m
            break
    start = math.ceil(lo / step) * step
    return [start + i * step for i in range(int((hi - start) / step) + 1)]


def _fmt(v):
    if v == 0:
        return "0"
    if abs(v) >= 1e4 or abs(v) < 1e-2:
        m, e = f"{v:.0e}".split("e")
        return f"{m}e{int(e)}"
    return f"{v:.3g}"


def plot(path, title, xlabel, ylabel, series, *, logx=False, logy=False):
    """series: [{"name", "x", "y", "mode": "points" | "line" | "both", "dash": bool}]."""
    series = [s for s in series if len(s["x"])]
    xs = [x for s in series for x in s["x"] if not logx or x > 0]
    ys = [y for s in series for y in s["y"] if not logy or y > 0]
    if not xs or not ys:
        return None

    def span(v, log):
        lo, hi = min(v), max(v)
        if log:
            lo, hi = math.log10(lo), math.log10(hi)
        pad = (hi - lo) * 0.06 or 0.5
        lo, hi = lo - pad, hi + pad
        return (10 ** lo, 10 ** hi) if log else (lo, hi)

    (x0, x1), (y0, y1) = span(xs, logx), span(ys, logy)
    pw, ph = W - LEFT - RIGHT, H - TOP - BOTTOM

    def px(x):
        f = (math.log10(x) - math.log10(x0)) / (math.log10(x1) - math.log10(x0)) if logx \
            else (x - x0) / (x1 - x0)
        return LEFT + f * pw

    def py(y):
        f = (math.log10(y) - math.log10(y0)) / (math.log10(y1) - math.log10(y0)) if logy \
            else (y - y0) / (y1 - y0)
        return TOP + (1 - f) * ph

    css = ":root{--bg:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--grid:#e6e5e0;" + "".join(
        f"--s{i}:{c};" for i, c in enumerate(LIGHT)) + "}"
    css += "@media (prefers-color-scheme: dark){:root{--bg:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;" \
        "--grid:#33332f;" + "".join(f"--s{i}:{c};" for i, c in enumerate(DARK)) + "}}"
    css += "text{font-family:system-ui,sans-serif;fill:var(--ink2);font-size:12px}" \
        ".t{fill:var(--ink);font-size:15px;font-weight:600}.g{stroke:var(--grid);stroke-width:1}"
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
           f"<style>{css}</style>", '<rect width="100%" height="100%" style="fill:var(--bg)"/>',
           f'<text class="t" x="{LEFT}" y="26">{html.escape(title)}</text>']
    for t in _ticks(x0, x1, logx):
        out.append(f'<line class="g" x1="{px(t):.1f}" y1="{TOP}" x2="{px(t):.1f}" y2="{TOP + ph}"/>')
        out.append(f'<text x="{px(t):.1f}" y="{TOP + ph + 16}" text-anchor="middle">{_fmt(t)}</text>')
    for t in _ticks(y0, y1, logy):
        out.append(f'<line class="g" x1="{LEFT}" y1="{py(t):.1f}" x2="{LEFT + pw}" y2="{py(t):.1f}"/>')
        out.append(f'<text x="{LEFT - 6}" y="{py(t) + 4:.1f}" text-anchor="end">{_fmt(t)}</text>')
    out.append(f'<text x="{LEFT + pw / 2}" y="{H - 14}" text-anchor="middle">{html.escape(xlabel)}</text>')
    out.append(f'<text x="16" y="{TOP + ph / 2}" text-anchor="middle" '
               f'transform="rotate(-90 16 {TOP + ph / 2})">{html.escape(ylabel)}</text>')
    for i, s in enumerate(series):
        color = f"var(--s{s.get('slot', i) % len(LIGHT)})"
        pts = [(px(x), py(y)) for x, y in zip(s["x"], s["y"])
               if (not logx or x > 0) and (not logy or y > 0)]
        mode = s.get("mode", "points")
        if mode in ("line", "both") and len(pts) > 1:
            dash = ' stroke-dasharray="6 4"' if s.get("dash") else ""
            d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            out.append(f'<polyline points="{d}" fill="none" style="stroke:{color}" stroke-width="2"{dash}/>')
        if mode in ("points", "both"):
            for x, y in pts:
                out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" style="fill:{color};stroke:var(--bg)" '
                           f'stroke-width="2"><title>{html.escape(s["name"])}</title></circle>')
    if len(series) >= 2:
        for i, s in enumerate(series[:16]):
            y = TOP + 8 + 18 * i
            color = f"var(--s{s.get('slot', i) % len(LIGHT)})"
            out.append(f'<rect x="{LEFT + pw + 14}" y="{y - 5}" width="14" height="4" rx="2" style="fill:{color}"/>')
            out.append(f'<text x="{LEFT + pw + 34}" y="{y}">{html.escape(s["name"][:22])}</text>')
    out.append("</svg>")
    Path(path).write_text("\n".join(out))
    return path
