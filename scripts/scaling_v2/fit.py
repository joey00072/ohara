"""Turn scaling-study results into laws, plots and a markdown report (docs/scaling/method.md).

    uv run python scripts/scaling_v2/fit.py <results_dir> [--out <dir>] [--noise 0.003]
        [--target-flops 1e21,3e21] [--target-n 1.0e9 --target-d 3e11] [--budgets 1e18,3e18,...]

Reads every ``*.json`` under ``results_dir`` (recursively). A file is one branch record, a list of
them, or one trunk ``{..., "branches": [{...}, ...]}`` whose top-level fields every branch inherits.
Field names and aliases: docs/scaling/fit_inputs.md. Writes ``<out>/summary.md``, ``<out>/fits.json``
and SVG plots (default ``<out>`` = ``<results_dir>/analysis``).

Sections: data/noise, LR vertices and the pooled LR law, the loss envelope (loss at the best LR),
Approach 3 L(N, D) with bootstrap, Approach 2 isoflop frontier with N*(C), D*(C), L*(C) power laws,
batch (McCandlish B_noise), expert-count analysis, predictions at the target compute, GPU-hours.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import laws  # noqa: E402
import svg  # noqa: E402

# canonical name -> accepted aliases (first match wins)
ALIASES = {
    "study": ("study", "sweep"),
    "run_id": ("run_id", "trunk_id", "tag", "run"),
    "arch": ("arch", "variant"),
    "width": ("width", "hidden_size", "d_model"),
    "layers": ("layers", "num_layers", "depth"),
    "heads": ("heads", "num_heads"),
    "num_experts": ("num_experts", "experts"),
    "top_k": ("top_k", "experts_per_token"),
    "expert_dim": ("expert_dim",),
    "shared_expert_dim": ("shared_expert_dim",),
    "params_active_nonembed": ("params_active_nonembed", "params_active_transformer_matrices",
                               "active_transformer_matrices", "params_active_no_head"),
    "params_total": ("params_total", "total_params"),
    "fwd_flops_per_token_nonembed": ("fwd_flops_per_token_nonembed", "fwd_flops_nonembed"),
    "seq_len": ("seq_len", "sequence_length"),
    "batch_tokens": ("batch_tokens", "total_batch_size", "global_batch_tokens"),
    "matrix_lr": ("matrix_lr", "lr", "muon_lr", "matrix_learning_rate"),
    "seed": ("seed",),
    "branch_tokens": ("branch_tokens", "tokens", "tokens_trained", "D"),
    "decay_fraction": ("decay_fraction",),
    "val_bpb": ("val_bpb", "bpb"),
    "val_bpb_by_source": ("val_bpb_by_source", "val_sources", "val_bpb_sources"),
    "wall_clock_s": ("wall_clock_s", "train_time_sec", "wall_time_s"),
    "gpu_count": ("gpu_count", "num_gpus", "world_size"),
    "gpu_hours": ("gpu_hours", "branch_gpu_hours"),
    "gpu_hours_train": ("gpu_hours_train",),
    "branch_steps": ("branch_steps",),
    "branch_start_step": ("branch_start_step",),
    "schema": ("schema",),
    "trunk_gpu_hours": ("trunk_gpu_hours",),
    "tokens_per_sec": ("tokens_per_sec", "tokens_per_s", "tok_per_s", "throughput_tokens_per_sec"),
    "mfu": ("mfu",),
    "config_tag": ("config_tag", "set"),
}
REQUIRED = ("width", "branch_tokens", "val_bpb")
STUDIES = ("lr", "ladder", "batch", "experts", "noise", "smoke")
CUMULATIVE_SCHEMA = "ohara.scaling.result"  # scripts/ladder/ladder.py: gpu_hours include the trunk so far


# ============================================================================= loading


def canonical(raw: dict) -> dict:
    row = {}
    for name, keys in ALIASES.items():
        for k in keys:
            if k in raw and raw[k] is not None:
                row[name] = raw[k]
                break
    plan = raw.get("plan") or raw.get("args") or {}
    for name, keys in ALIASES.items():
        if name not in row:
            for k in keys:
                if k in plan and plan[k] is not None:
                    row[name] = plan[k]
                    break
    if isinstance(row.get("config_tag"), list):
        row["config_tag"] = "+".join(map(str, row["config_tag"]))
    return row


def load(paths) -> tuple[list[dict], list[str]]:
    rows, problems = [], []
    for path in paths:
        files = [Path(path)] if Path(path).is_file() else sorted(Path(path).rglob("*.json"))
        for file in files:
            if "analysis" in file.parts:
                continue
            try:
                data = json.loads(file.read_text())
            except (json.JSONDecodeError, OSError) as error:  # caught mid-write
                problems.append(f"{file}: unreadable ({error.__class__.__name__})")
                continue
            items = data if isinstance(data, list) else [data]
            for item in items:
                if not isinstance(item, dict):
                    continue
                branches = item.get("branches")
                parents = [{k: v for k, v in item.items() if k != "branches"} | b for b in branches] \
                    if isinstance(branches, list) and branches else [item]
                for raw in parents:
                    row = canonical(raw)
                    row.setdefault("run_id", item.get("run_id") or item.get("tag") or file.stem)
                    missing = [k for k in REQUIRED if k not in row]
                    if missing:
                        problems.append(f"{file}: skipped a record missing {missing}")
                        continue
                    row["_file"] = str(file)
                    rows.append(row)
    for r in rows:
        if "study" not in r:  # the trainer's records carry no study field: take it from the tag prefix
            prefix = str(r["run_id"]).split("_")[0].split("-")[0].lower()
            r["study"] = prefix if prefix in STUDIES else "ladder"
        r.setdefault("seed", 0)
        r.setdefault("arch", "kda_final_relsfg")
        for k in ("width", "branch_tokens", "val_bpb", "matrix_lr", "batch_tokens"):
            if k in r:
                r[k] = float(r[k])
        r["config"] = config_key(r)
        if "fwd_flops_per_token_nonembed" in r and "params_active_nonembed" in r:
            r["flops"] = 3 * float(r["fwd_flops_per_token_nonembed"]) * r["branch_tokens"]
    no_flops = sum("flops" not in r for r in rows)
    if no_flops:
        problems.append(f"{no_flops} records lack params_active_nonembed or fwd_flops_per_token_nonembed: "
                        "they are used for LR fits only (not in L(N,D), isoflop or expert analysis)")
    return rows, problems


def config_key(r: dict) -> str:
    """Everything but width, LR, batch, seed and D: rows with equal keys are one model family."""
    width = r["width"]
    ed = r.get("expert_dim")
    sh = r.get("shared_expert_dim") or ed
    parts = [str(r.get("arch")), f"E{r.get('num_experts', '?')}", f"k{r.get('top_k', '?')}",
             f"ed{ed / width:.3g}w" if ed else "ed?", f"sh{sh / width:.3g}w" if sh else "sh?"]
    if r.get("config_tag"):
        parts.append(str(r["config_tag"]))
    return "/".join(parts)


# ============================================================================= noise


def seed_noise(rows) -> dict:
    """Pooled seed-to-seed std over cells (config, width, lr, batch, D) with >= 2 seeds."""
    cells = defaultdict(list)
    for r in rows:
        cells[(r["config"], r["width"], r.get("matrix_lr"), r.get("batch_tokens"), r["branch_tokens"])].append(
            (r["seed"], r["val_bpb"]))
    ss, dof, n_cells = 0.0, 0, 0
    for values in cells.values():
        by_seed = defaultdict(list)
        for s, v in values:
            by_seed[s].append(v)
        means = [float(np.mean(v)) for v in by_seed.values()]
        if len(means) >= 2:
            ss += float(np.sum((np.asarray(means) - np.mean(means)) ** 2))
            dof += len(means) - 1
            n_cells += 1
    return {"sigma": math.sqrt(ss / dof) if dof else None, "cells": n_cells, "dof": dof}


# ============================================================================= LR


def lr_curves(rows):
    """(config, width, batch, D) -> {lr: mean bpb over seeds}."""
    table = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if "matrix_lr" in r:
            table[(r["config"], r["width"], r.get("batch_tokens", 0.0), r["branch_tokens"])][r["matrix_lr"]].append(
                r["val_bpb"])
    return {k: {lr: float(np.mean(v)) for lr, v in d.items()} for k, d in table.items()}


def lr_law_star(law, cov):
    return laws.lr_law_predict(law, **{n: cov[n] for n in law["exponents"]})


def lr_analysis(rows, noise, rng, batch_in_law):
    curves = lr_curves(rows)
    vertices = {}
    for key, curve in curves.items():
        if len(curve) >= 3:
            vertices[key] = laws.lr_vertex(list(curve), list(curve.values()), noise, rng)
    multi = {k: c for k, c in curves.items() if len(c) >= 3}
    law = None
    if len(multi) >= 2:
        groups, lrs, losses, cov = [], [], [], defaultdict(list)
        batches = {k[2] for k in multi}
        use_batch = batch_in_law if batch_in_law is not None else len(batches) >= 2
        for key, curve in multi.items():
            for lr, loss in curve.items():
                groups.append(key)
                lrs.append(lr)
                losses.append(loss)
                cov["width"].append(key[1])
                cov["tokens"].append(key[3])
                if use_batch:
                    cov["batch"].append(key[2] or 2.0 ** 19)
        if len({k[1] for k in multi}) < 2:
            cov.pop("width")
        if len({k[3] for k in multi}) < 2:
            cov.pop("tokens")
        refs = {"width": 768.0, "tokens": 1e9, "batch": 2.0 ** 19}
        law = laws.pooled_lr_law(groups, lrs, losses, dict(cov), refs)
        # bootstrap: Gaussian noise on every point, refit
        boots = []
        for _ in range(60):
            noisy = np.asarray(losses) + rng.normal(0, noise, len(losses))
            boots.append(laws.pooled_lr_law(groups, lrs, noisy, dict(cov), refs))
        law["exponent_ci"] = {n: [float(q) for q in np.quantile([b["exponents"][n] for b in boots], [0.16, 0.84])]
                              for n in law["exponents"]}
        law["c_ci"] = [float(q) for q in np.quantile([b["c"] for b in boots], [0.16, 0.84])]
        law["_boots"] = boots
    return curves, vertices, law


def envelope(rows, curves, vertices, law=None):
    """(config, width, D) -> loss at the best LR, and the batch it came from.

    Preference: the pooled LR law's offset for the curve (shared curvature, lr* from the law) when
    the law's lr* lies inside the curve's sampled LRs; else a bracketed per-curve vertex; else the
    best LR tried. Per-curve 3-point vertices are noise-limited (adjacent sqrt(2) LRs differ by
    ~0.001 bpb near the optimum), the pooled offsets are not."""
    best = {}
    meta = {}
    for r in rows:
        meta.setdefault((r["config"], r["width"]), r)
    offsets = law["offsets"] if law else {}
    for key, curve in curves.items():
        cfg, width, batch, d = key
        v = vertices.get(key)
        star = None
        if key in offsets:
            cov = {"width": width, "tokens": d, "batch": batch or 2.0 ** 19}
            star = lr_law_star(law, cov)
        if star and min(curve) <= star <= max(curve):
            loss, source = offsets[key], "pooled-law"
        elif v and v["bracketed"]:
            loss, source = v["loss"], "vertex"
        else:
            loss, source = min(curve.values()), "best-lr" if len(curve) > 1 else "single-lr"
        k = (cfg, width, d)
        if k not in best or loss < best[k]["loss"]:
            best[k] = {"loss": loss, "source": source, "batch": key[2], "n_lr": len(curve)}
    # rows without an LR field
    for r in rows:
        k = (r["config"], r["width"], r["branch_tokens"])
        if "matrix_lr" not in r and (k not in best or r["val_bpb"] < best[k]["loss"]):
            best[k] = {"loss": r["val_bpb"], "source": "no-lr", "batch": r.get("batch_tokens"), "n_lr": 0}
    out = []
    for (cfg, width, d), v in best.items():
        m = meta[(cfg, width)]
        if "params_active_nonembed" not in m or "fwd_flops_per_token_nonembed" not in m:
            continue
        n, f = float(m["params_active_nonembed"]), float(m["fwd_flops_per_token_nonembed"])
        out.append({"config": cfg, "width": width, "N": n, "F": f, "D": d, "C": 3 * f * d, "L": v["loss"],
                    "source": v["source"], "batch": v["batch"], "n_lr": v["n_lr"],
                    "tps": m.get("tokens_per_sec"), "mfu": m.get("mfu"), "params_total": m.get("params_total"),
                    "num_experts": m.get("num_experts"), "top_k": m.get("top_k"),
                    "expert_dim": m.get("expert_dim"), "shared_expert_dim": m.get("shared_expert_dim")})
    return sorted(out, key=lambda e: (e["config"], e["N"], e["D"]))


# ============================================================================= L(N, D) and isoflop


def bootstrap_draws(env, sigma, rng, draws):
    """Per draw: one shared offset per size (data order is common to a trunk's branches,
    std ``sigma``) plus independent per-point noise (``sigma`` / 3, rerun nondeterminism)."""
    widths = sorted({e["width"] for e in env})
    for _ in range(draws):
        shift = dict(zip(widths, rng.normal(0, sigma, len(widths))))
        yield np.array([e["L"] + shift[e["width"]] + rng.normal(0, sigma / 3) for e in env])


def fit_loss_surface(env, sigma, rng, draws, targets, flops):
    n = np.array([e["N"] for e in env])
    d = np.array([e["D"] for e in env])
    y = np.array([e["L"] for e in env])
    fit = laws.fit_chinchilla(n, d, y)
    if fit is None:
        return None
    boots = []
    for yb in bootstrap_draws(env, sigma, rng, draws):
        b = laws.fit_chinchilla(n, d, yb, refine=False, alphas=np.linspace(0.05, 1.0, 39),
                                betas=np.linspace(0.05, 1.0, 39))
        if b:
            boots.append(b)
    fit["ci"] = {k: [float(q) for q in np.quantile([b[k] for b in boots], [0.16, 0.84])]
                 for k in ("E", "A", "alpha", "B", "beta")} if boots else {}
    # leave-one-size-out sensitivity of the exponents
    lowo = {}
    for w in sorted({e["width"] for e in env}):
        m = np.array([e["width"] != w for e in env])
        if m.sum() >= 5:
            f = laws.fit_chinchilla(n[m], d[m], y[m], refine=False)
            if f:
                lowo[int(w)] = {"alpha": f["alpha"], "beta": f["beta"], "E": f["E"]}
    fit["leave_one_width_out"] = lowo
    preds = {}
    for c in targets:
        best = laws.compute_optimal(fit, c, flops)
        draws_ = [laws.compute_optimal(b, c, flops) for b in boots]
        qs = {key: [float(v) for v in np.quantile([x[key] for x in draws_], [0.16, 0.84, 0.025, 0.975])]
              for key in ("N", "D", "L")}
        preds[c] = {**best, "N_ci": qs["N"], "D_ci": qs["D"], "L_ci": qs["L"]}
    fit["compute_optimal"] = preds
    fit["_boots"] = boots
    return fit


def default_budgets(env):
    cs = [e["C"] for e in env]
    lo, hi = math.log10(min(cs)), math.log10(max(cs))
    grid = [m * 10.0 ** e for e in range(int(lo) - 1, int(hi) + 2) for m in (1, 3)]
    return [c for c in grid if min(cs) * 1.5 <= c <= max(cs) / 1.5]


def isoflop(env, budgets, sigma, rng, draws):
    by_width = defaultdict(list)
    for e in env:
        by_width[(e["N"], e["F"])].append((e["D"], e["L"]))

    def points(noisy=None):
        table = {}
        for c in budgets:
            pts = []
            for (n, f), dl in by_width.items():
                ds, ls = zip(*sorted(dl))
                if noisy is not None:
                    ls = [v + noisy[(n, dd)] for dd, v in zip(ds, ls)]
                v = laws.interpolate_loss(ds, ls, c / (3 * f))
                if v is not None:
                    pts.append((n, c / (3 * f), v))
            table[c] = sorted(pts)
        return table

    base = points()
    result = {}
    for c, pts in base.items():
        opt = laws.isoflop_optimum([p[0] for p in pts], [p[2] for p in pts]) if len(pts) >= 3 else None
        result[c] = {"points": pts, "opt": opt, "draws": []}
    sizes = sorted(by_width)
    for _ in range(draws):
        shift = dict(zip(sizes, rng.normal(0, sigma, len(sizes))))
        noisy = {(n, d): shift[(n, f)] + rng.normal(0, sigma / 3) for (n, f), dl in by_width.items() for d, _ in dl}
        table = points(noisy)
        for c, pts in table.items():
            if result[c]["opt"] is None or len(pts) < 3:
                continue
            o = laws.isoflop_optimum([p[0] for p in pts], [p[2] for p in pts])
            result[c]["draws"].append(o)
    return result


def frontier_laws(iso, flops, targets):
    ok = {c: r for c, r in iso.items() if r["opt"]}
    if len(ok) < 2:
        return None
    cs = np.array(sorted(ok))
    n_star = np.array([ok[c]["opt"]["N"] for c in cs])
    d_star = cs / (3 * flops(n_star))
    l_star = np.array([ok[c]["opt"]["L"] for c in cs])
    kn, an = laws.fit_power_law(cs, n_star)
    kd, ad = laws.fit_power_law(cs, d_star)
    out = {"budgets": cs.tolist(), "N_star": n_star.tolist(), "D_star": d_star.tolist(), "L_star": l_star.tolist(),
           "N_law": {"k": kn, "a": an}, "D_law": {"k": kd, "a": ad}, "L_law": laws.fit_saturating(cs, l_star)}
    # CI: refit the power laws on per-budget bootstrap vertices (draw i of every budget together)
    n_draws = min((len(ok[c]["draws"]) for c in cs), default=0)
    exps, extrap = [], defaultdict(list)
    for i in range(n_draws):
        ds = [ok[c]["draws"][i] for c in cs]
        if any(v is None for v in ds):
            continue
        nb = np.array([v["N"] for v in ds])
        k, a = laws.fit_power_law(cs, nb)
        exps.append(a)
        for t in targets:
            extrap[t].append(k * t ** a)
    if exps:
        out["N_law"]["a_ci"] = [float(q) for q in np.quantile(exps, [0.16, 0.84])]
        out["N_law"]["a_valid_draws"] = len(exps)
        out["extrapolated_N"] = {t: [float(q) for q in np.quantile(v, [0.16, 0.5, 0.84])] for t, v in extrap.items()}
    return out


# ============================================================================= batch


def batch_analysis(env_rows_by_batch):
    """Per (config, width): envelope over LR for each batch; B_noise at a few target losses."""
    out = []
    for (cfg, width), by_batch in env_rows_by_batch.items():
        if len(by_batch) < 2:
            continue
        all_l = [v for dl in by_batch.values() for _, v in dl]
        for target in np.quantile(all_l, [0.3, 0.5, 0.7]):
            bs, ts = [], []
            for b, dl in by_batch.items():
                ds, ls = zip(*sorted(dl))
                t = laws.tokens_to_reach(ds, ls, target)
                if t:
                    bs.append(b)
                    ts.append(t)
            fit = laws.batch_token_cost(bs, ts)
            if fit:
                out.append({"config": cfg, "width": width, "target_bpb": float(target), **fit, "batches": len(bs)})
    return out


# ============================================================================= experts


def expert_analysis(env, baseline_cfg, surface, flops):
    rows = []
    base = {(e["width"], e["D"]): e for e in env if e["config"] == baseline_cfg}
    base_by_width = defaultdict(list)
    for e in env:
        if e["config"] == baseline_cfg:
            base_by_width[e["width"]].append((e["D"], e["L"]))
    configs_at = defaultdict(set)
    for e in env:
        configs_at[e["width"]].add(e["config"])
    for e in env:
        if not e.get("num_experts") or not e.get("top_k") or len(configs_at[e["width"]]) < 2:
            continue
        ref = base.get((e["width"], e["D"]))
        ref_l = ref["L"] if ref else None
        if ref_l is None and base_by_width.get(e["width"]):
            ds, ls = zip(*sorted(base_by_width[e["width"]]))
            ref_l = laws.interpolate_loss(ds, ls, e["D"])
        mult = laws.effective_param_multiplier(surface, e["N"], e["D"], e["L"]) if surface else None
        # compute multiplier at matched D: FLOPs/token the baseline family needs for this loss
        m_c = float(flops(mult * e["N"]) / e["F"]) if mult and math.isfinite(mult) else None
        ref_tps = ref.get("tps") if ref else None
        m_t = m_c * e["tps"] / ref_tps if (m_c and e.get("tps") and ref_tps) else None
        ed = e.get("expert_dim") or e["width"] / 4
        rows.append({**{k: e[k] for k in ("config", "width", "N", "D", "L", "num_experts", "top_k")},
                     "sparsity": e["num_experts"] / e["top_k"], "granularity": e["width"] / ed,
                     "shared_frac": (e.get("shared_expert_dim") or ed) / e["width"],
                     "params_total": e.get("params_total"), "delta_vs_baseline": e["L"] - ref_l if ref_l else None,
                     "eff_param_mult": mult, "compute_mult": m_c, "time_mult": m_t})
    families = defaultdict(list)
    for r in rows:
        families[("sparsity", r["width"], r["D"], round(r["granularity"], 3), round(r["shared_frac"], 3))].append(r)
        families[("granularity", r["width"], r["D"], r["sparsity"], round(r["shared_frac"], 3))].append(r)
    fits = []
    for key, members in families.items():
        if key[0] != "sparsity" or len({m["sparsity"] for m in members}) < 2:
            continue
        f = laws.sparsity_fit([m["sparsity"] for m in members], [m["L"] for m in members])
        if f:
            fits.append({"width": key[1], "D": key[2], "granularity": key[3], "shared_frac": key[4], **f})
    return rows, fits


# ============================================================================= GPU hours


def gpu_hours(rows):
    by_run = defaultdict(list)
    for r in rows:
        by_run[(r["study"], r["run_id"])].append(r)
    table = defaultdict(lambda: {"runs": 0, "branches": 0, "gpu_hours": 0.0, "tokens": 0.0, "mfu": [],
                                 "unknown": 0})
    for (study, _), members in by_run.items():
        t = table[study]
        t["runs"] += 1
        t["branches"] += len(members)
        cumulative = [m for m in members if str(m.get("schema", "")).startswith(CUMULATIVE_SCHEMA)
                      and "gpu_hours" in m]
        if cumulative:
            # each branch's gpu_hours = trunk up to its start + its own decay (+ startup, evals): count the
            # costliest branch whole and only the decay share of every other branch
            last = max(cumulative, key=lambda m: float(m["gpu_hours"]))
            hours = float(last["gpu_hours"])
            for m in cumulative:
                if m is not last and m.get("branch_steps"):
                    share = (float(m["branch_steps"]) - float(m.get("branch_start_step", 0))) / float(m["branch_steps"])
                    hours += float(m.get("gpu_hours_train", m["gpu_hours"])) * share
            t["gpu_hours"] += hours
            t["tokens"] += max(m["branch_tokens"] for m in members)
            t["mfu"] += [float(m["mfu"]) for m in members if "mfu" in m]
            continue
        trunk = max((float(m["trunk_gpu_hours"]) for m in members if "trunk_gpu_hours" in m), default=0.0)
        hours = trunk
        for m in members:
            if "gpu_hours" in m:
                hours += float(m["gpu_hours"])
            elif "wall_clock_s" in m:
                hours += float(m["wall_clock_s"]) * float(m.get("gpu_count", 1)) / 3600
            elif not trunk:
                t["unknown"] += 1
        t["gpu_hours"] += hours
        t["tokens"] += max(m["branch_tokens"] for m in members)
        t["mfu"] += [float(m["mfu"]) for m in members if "mfu" in m]
    return dict(table)


# ============================================================================= report


def fmt(v, spec=".4f"):
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else format(v, spec)


def report(args, rows, problems, noise, curves, vertices, law, env, surface, iso, frontier, batch, experts,
           hours, baseline, out):
    md = ["# Scaling study v2: fitted laws\n", f"Source: `{args.results}`; {len(rows)} branch records, "
          f"{len({r['run_id'] for r in rows})} runs. Method: docs/scaling/method.md.\n"]
    if problems:
        md.append("<details><summary>Input warnings</summary>\n\n" + "\n".join(f"- {p}" for p in problems[:50])
                  + "\n\n</details>\n")
    md.append("## Noise\n")
    md.append(f"- Seed-to-seed std (pooled over {noise['cells']} replicated cells, {noise['dof']} dof): "
              f"{fmt(noise['sigma'])} bpb. Bootstrap sigma used: {args.sigma:.4f}.\n")
    md.append("## LR vertices\n")
    if vertices:
        md.append("| config | width | batch | D | n LR | lr* | 16-84% | bpb at lr* | bracketed |\n|---|---|---|---|---|---|---|---|---|")
        for (cfg, w, b, d), v in sorted(vertices.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3])):
            md.append(f"| {cfg} | {w:.0f} | {b / 2 ** 20:.2f}M | {d / 1e9:.2f}B | {len(curves[(cfg, w, b, d)])} | "
                      f"{v['lr']:.2e} | {fmt(v['lr_lo'], '.2e')}-{fmt(v['lr_hi'], '.2e')} | {v['loss']:.4f} | "
                      f"{'yes' if v['bracketed'] else '**no: extend the grid**'} |")
    else:
        md.append("No (config, width, batch, D) curve has 3+ LRs.")
    if law:
        terms = " ".join(f"({n}/{law['refs'][n]:.3g})^{e:+.3f} [{law['exponent_ci'][n][0]:+.2f}, "
                         f"{law['exponent_ci'][n][1]:+.2f}]" for n, e in law["exponents"].items())
        md.append(f"\n**Pooled LR law** ({law['n_points']} points): lr* = {math.exp(law['c']):.3e} {terms}; "
                  f"curvature {law['k']:.4f} bpb per (ln lr)^2 (a factor-2 miss costs {law['k'] * math.log(2) ** 2:.4f}); "
                  f"rmse {law['rmse']:.4f}.\n")
    md.append("\n## Loss envelope (best LR per config, width, D)\n")
    md.append("| config | width | N active | D | D/N | C | bpb | from |\n|---|---|---|---|---|---|---|---|")
    for e in env:
        md.append(f"| {e['config']} | {e['width']:.0f} | {e['N'] / 1e6:.1f}M | {e['D'] / 1e9:.2f}B | "
                  f"{e['D'] / e['N']:.0f} | {e['C']:.2e} | {e['L']:.4f} | {e['source']} ({e['n_lr']} LR) |")
    md.append(f"\nBaseline family (used for L(N,D) and the frontier): `{baseline}`.\n")
    md.append("## Approach 3: L(N, D) = E + A (N/1e8)^-alpha + B (D/1e9)^-beta\n")
    if surface:
        ci = surface.get("ci", {})
        md.append("| E | A | alpha | B | beta | rmse | points |\n|---|---|---|---|---|---|---|")
        md.append(" | ".join([""] + [f"{surface[k]:.4g} [{ci.get(k, [math.nan] * 2)[0]:.3g}, {ci.get(k, [math.nan] * 2)[1]:.3g}]"
                                     for k in ("E", "A", "alpha", "B", "beta")]
                             + [f"{surface['rmse']:.4f}", f"{surface['n_points']} |"]).strip())
        a_n, a_d = laws.chinchilla_closed_form_exponents(surface)
        md.append(f"\nUnder C proportional to N D the fit implies N* ~ C^{a_n:.3f}, D* ~ C^{a_d:.3f}.")
        if surface["leave_one_width_out"]:
            md.append("Leave-one-width-out: " + "; ".join(
                f"w{w}: alpha {v['alpha']:.2f} beta {v['beta']:.2f} E {v['E']:.3f}"
                for w, v in surface["leave_one_width_out"].items()))
        md.append("\n| target C | N* | 16-84% | D* | D*/N* | L* | 16-84% | 2.5-97.5% |\n|---|---|---|---|---|---|---|---|")
        for c, p in surface["compute_optimal"].items():
            md.append(f"| {c:.1e} | {p['N'] / 1e6:.0f}M | {p['N_ci'][0] / 1e6:.0f}-{p['N_ci'][1] / 1e6:.0f}M | "
                      f"{p['D'] / 1e9:.1f}B | {p['tokens_per_param']:.0f} | {p['L']:.4f} | {p['L_ci'][0]:.4f}-{p['L_ci'][1]:.4f} "
                      f"| {p['L_ci'][2]:.4f}-{p['L_ci'][3]:.4f} |")
        if args.target_n and args.target_d:
            pred = float(laws.chinchilla_loss(surface, args.target_n, args.target_d))
            ps = [float(laws.chinchilla_loss(b, args.target_n, args.target_d)) for b in surface["_boots"]]
            lo, hi = np.quantile(ps, [0.16, 0.84])
            md.append(f"\nPlanned run N={args.target_n:.3g} active, D={args.target_d:.3g}: predicted {pred:.4f} bpb "
                      f"(16-84% {lo:.4f}-{hi:.4f}).")
    else:
        md.append("Not enough points (need 5+ with N and FLOPs).")
    md.append("\n## Approach 2: isoflop frontier\n")
    md.append("| C | sizes | N* | 16-84% | D* | L* | valid draws |\n|---|---|---|---|---|---|---|")
    for c, r in sorted(iso.items()):
        o = r["opt"]
        if o:
            ns = [d["N"] for d in r["draws"] if d]
            q = np.quantile(ns, [0.16, 0.84]) if ns else [math.nan] * 2
            md.append(f"| {c:.1e} | {len(r['points'])} | {o['N'] / 1e6:.0f}M | {q[0] / 1e6:.0f}-{q[1] / 1e6:.0f}M | "
                      f"{c / (3 * args._flops(o['N'])) / 1e9:.2f}B | {o['L']:.4f} | {len(ns)}/{len(r['draws'])} |")
        else:
            md.append(f"| {c:.1e} | {len(r['points'])} | not bracketed | | | | |")
    if frontier:
        n_ci = frontier["N_law"].get("a_ci")
        md.append(f"\nN*(C) = {frontier['N_law']['k']:.3g} C^{frontier['N_law']['a']:.3f}"
                  + (f" [16-84%: {n_ci[0]:.3f}, {n_ci[1]:.3f}]" if n_ci else "")
                  + f"; D*(C) = {frontier['D_law']['k']:.3g} C^{frontier['D_law']['a']:.3f}.")
        if frontier.get("L_law"):
            ll = frontier["L_law"]
            md.append(f"L*(C) = {ll['E']:.4f} + {ll['K']:.4f} (C/1e18)^-{ll['gamma']:.3f}.")
        for t, q in frontier.get("extrapolated_N", {}).items():
            md.append(f"- Extrapolated N* at C={t:.1e}: {q[1] / 1e6:.0f}M (16-84% {q[0] / 1e6:.0f}-{q[2] / 1e6:.0f}M).")
    else:
        md.append("\nFewer than two bracketed budgets: no frontier power law.")
    md.append("\n## Batch\n")
    if batch:
        md.append("| config | width | target bpb | D_min | B_noise | batches |\n|---|---|---|---|---|---|")
        for b in batch:
            md.append(f"| {b['config']} | {b['width']:.0f} | {b['target_bpb']:.4f} | {b['D_min'] / 1e9:.2f}B | "
                      f"{b['B_noise'] / 2 ** 20:.1f}M | {b['batches']} |")
    else:
        md.append("No width with 2+ batch sizes over overlapping losses.")
    md.append("\n## Experts\n")
    rows_e, fits_e = experts
    if rows_e and len({r["config"] for r in rows_e}) > 1:
        md.append("| width | D | E | k | E/k | granularity w/ed | shared/w | total params | bpb | vs baseline | "
                  "eff. param x | compute x | time x |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in sorted(rows_e, key=lambda r: (r["width"], r["D"], r["sparsity"], r["granularity"])):
            md.append(f"| {r['width']:.0f} | {r['D'] / 1e9:.2f}B | {r['num_experts']} | {r['top_k']} | {r['sparsity']:.0f} | "
                      f"{r['granularity']:.1f} | {r['shared_frac']:.2f} | {fmt(r['params_total'] and r['params_total'] / 1e9, '.2f')}B | "
                      f"{r['L']:.4f} | {fmt(r['delta_vs_baseline'], '+.4f')} | {fmt(r['eff_param_mult'], '.2f')} | "
                      f"{fmt(r['compute_mult'], '.2f')} | {fmt(r['time_mult'], '.2f')} |")
        if fits_e:
            md.append("\nLoss vs sparsity E/k (same expert width and shared size):\n")
            md.append("| width | D | granularity | bpb per doubling of E/k | loss-optimal E/k |\n|---|---|---|---|---|")
            for f in sorted(fits_e, key=lambda f: (f["width"], f["D"])):
                md.append(f"| {f['width']:.0f} | {f['D'] / 1e9:.2f}B | {f['granularity']:.1f} | "
                          f"{f['slope_per_doubling']:+.4f} | {fmt(f['optimal_sparsity'], '.0f')} |")
            md.append("\nDecision rule (docs/scaling/plan.md): take the largest E/k whose next doubling still "
                      "gains more than the noise-equivalent (|slope| > 2 sigma) AND whose time multiplier stays > 1 "
                      "at the largest measured width; check the slope's trend with width before extrapolating.")
    else:
        md.append("Only one expert configuration present.")
    md.append("\n## GPU-hours\n")
    md.append("| study | runs | branches | GPU-h | tokens (max per run, summed) | mean MFU | records without cost |\n|---|---|---|---|---|---|---|")
    total = 0.0
    for study, t in sorted(hours.items()):
        total += t["gpu_hours"]
        md.append(f"| {study} | {t['runs']} | {t['branches']} | {t['gpu_hours']:.1f} | {t['tokens'] / 1e9:.1f}B | "
                  f"{fmt(np.mean(t['mfu']) if t['mfu'] else None, '.1%')} | {t['unknown']} |")
    md.append(f"| **total** | | | **{total:.1f}** | | | |")
    text = "\n".join(md) + "\n"
    (out / "summary.md").write_text(text)
    return text


def plots(out, vertices, law, env, surface, iso, frontier, experts, baseline):
    made = []
    # LR vertices vs D per width, with the pooled law
    by_w = defaultdict(list)
    for (cfg, w, b, d), v in vertices.items():
        if cfg == baseline and v["bracketed"]:
            by_w[w].append((d, v["lr"], b))
    series = []
    for i, (w, pts) in enumerate(sorted(by_w.items())):
        pts.sort()
        series.append({"name": f"w{w:.0f}", "x": [p[0] for p in pts], "y": [p[1] for p in pts], "slot": i})
        if law:
            ds = np.exp(np.linspace(math.log(pts[0][0]), math.log(pts[-1][0]), 20))
            batch = pts[0][2] or 2.0 ** 19
            ys = [lr_law_star(law, {"width": w, "tokens": d, "batch": batch}) for d in ds]
            series.append({"name": f"w{w:.0f} law", "x": list(ds), "y": ys, "mode": "line", "dash": True, "slot": i})
    if series:
        made.append(svg.plot(out / "lr_law.svg", "Optimal matrix LR vs tokens", "tokens D", "lr* (Muon, Moonlight units)",
                             series, logx=True, logy=True))
    # loss vs D per width with the L(N, D) fit
    base = [e for e in env if e["config"] == baseline]
    series = []
    for i, n in enumerate(sorted({e["N"] for e in base})):
        pts = sorted((e["D"], e["L"]) for e in base if e["N"] == n)
        series.append({"name": f"{n / 1e6:.0f}M", "x": [p[0] for p in pts], "y": [p[1] for p in pts], "slot": i})
        if surface:
            ds = np.exp(np.linspace(math.log(pts[0][0]), math.log(pts[-1][0]), 30))
            series.append({"name": f"{n / 1e6:.0f}M fit", "x": list(ds), "y": list(laws.chinchilla_loss(surface, n, ds)),
                           "mode": "line", "dash": True, "slot": i})
    if series:
        made.append(svg.plot(out / "loss_vs_tokens.svg", "Loss vs tokens (envelope over LR) and L(N,D) fit",
                             "tokens D", "val bpb", series, logx=True))
    # isoflop curves
    series = []
    for i, (c, r) in enumerate(sorted(iso.items())):
        if len(r["points"]) >= 2:
            series.append({"name": f"C={c:.0e}", "x": [p[0] for p in r["points"]], "y": [p[2] for p in r["points"]],
                           "mode": "both", "slot": i})
    if series:
        made.append(svg.plot(out / "isoflop.svg", "Isoflop curves (interpolated along each size's branches)",
                             "active non-embedding params N", "val bpb", series, logx=True))
    if frontier:
        cs = frontier["budgets"]
        grid = np.exp(np.linspace(math.log(min(cs)), math.log(max(cs) * 30), 30))
        made.append(svg.plot(out / "frontier.svg", "Compute-optimal N* and D* vs C", "C = 3 F D (FLOPs)", "N* or D*", [
            {"name": "N* (isoflop)", "x": cs, "y": frontier["N_star"], "slot": 0},
            {"name": "N* law", "x": list(grid), "y": list(frontier["N_law"]["k"] * grid ** frontier["N_law"]["a"]),
             "mode": "line", "dash": True, "slot": 0},
            {"name": "D* (isoflop)", "x": cs, "y": frontier["D_star"], "slot": 1},
            {"name": "D* law", "x": list(grid), "y": list(frontier["D_law"]["k"] * grid ** frontier["D_law"]["a"]),
             "mode": "line", "dash": True, "slot": 1},
        ], logx=True, logy=True))
    rows_e, _ = experts
    if rows_e and len({r["sparsity"] for r in rows_e}) > 1:
        series = []
        groups = defaultdict(list)
        for r in rows_e:
            groups[(r["width"], r["D"], round(r["granularity"], 2))].append((r["sparsity"], r["L"]))
        for i, (k, pts) in enumerate(sorted(groups.items())):
            if len(pts) >= 2:
                pts.sort()
                series.append({"name": f"w{k[0]:.0f} {k[1] / 1e9:.1f}B g{k[2]:g}", "x": [p[0] for p in pts],
                               "y": [p[1] for p in pts], "mode": "both", "slot": i})
        if series:
            made.append(svg.plot(out / "experts.svg", "Loss vs sparsity E/k (fixed active compute)", "E / top_k",
                                 "val bpb", series, logx=True))
    return [m for m in made if m]


def strip(obj):
    if isinstance(obj, dict):
        return {str(k): strip(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list | tuple):
        return [strip(v) for v in obj]
    if isinstance(obj, np.floating | np.integer):
        return obj.item()
    return obj


def run(args):
    rng = np.random.default_rng(args.seed)
    rows, problems = load(args.results)
    if not rows:
        raise SystemExit(f"no usable records under {args.results}: " + "; ".join(problems[:5]))
    out = Path(args.out or Path(args.results[0]) / "analysis")
    out.mkdir(parents=True, exist_ok=True)
    noise = seed_noise(rows)
    args.sigma = args.noise if args.noise else (noise["sigma"] or 0.003)
    # LR fits: on a single family (the baseline) so the law is not averaged over architectures
    counts = Counter(r["config"] for r in rows if r["study"] in ("lr", "ladder", "noise"))
    baseline = args.baseline or (counts.most_common(1)[0][0] if counts else rows[0]["config"])
    lr_rows = [r for r in rows if r["config"] == baseline]
    curves, vertices, law = lr_analysis(lr_rows, args.sigma / 3, rng, args.batch_in_law)
    all_curves = lr_curves(rows)
    all_vertices = {k: laws.lr_vertex(list(c), list(c.values())) for k, c in all_curves.items() if len(c) >= 3}
    vertices = {**all_vertices, **vertices}
    env = envelope(rows, all_curves, vertices, law)
    base_env = [e for e in env if e["config"] == baseline]
    shapes = {(e["N"], e["F"]) for e in env}
    flops = laws.flops_model([s[0] for s in shapes], [s[1] for s in shapes]) if shapes else (lambda n: 6 * n)
    args._flops = flops
    targets = [float(t) for t in args.target_flops.split(",")] if args.target_flops else []
    surface = fit_loss_surface(base_env, args.sigma, rng, args.draws, targets, flops) if len(base_env) >= 5 else None
    budgets = [float(b) for b in args.budgets.split(",")] if args.budgets else (default_budgets(base_env) if base_env else [])
    iso = isoflop(base_env, budgets, args.sigma, rng, args.draws) if base_env else {}
    frontier = frontier_laws(iso, flops, targets)
    by_batch = defaultdict(lambda: defaultdict(list))
    for (cfg, w, b, d), curve in all_curves.items():
        v = vertices.get((cfg, w, b, d))
        by_batch[(cfg, w)][b].append((d, v["loss"] if v and v["bracketed"] else min(curve.values())))
    batch = batch_analysis(by_batch)
    experts = expert_analysis(env, baseline, surface, flops)
    hours = gpu_hours(rows)
    text = report(args, rows, problems, noise, curves, vertices, law, env, surface, iso, frontier, batch, experts,
                  hours, baseline, out)
    made = plots(out, {k: v for k, v in vertices.items() if v}, law, env, surface, iso, frontier, experts, baseline)
    fits = {"baseline": baseline, "noise": noise, "sigma": args.sigma, "lr_law": law, "loss_surface": surface,
            "isoflop": {c: {"points": r["points"], "opt": r["opt"]} for c, r in iso.items()}, "frontier": frontier,
            "batch": batch, "experts": {"rows": experts[0], "fits": experts[1]}, "gpu_hours": hours,
            "envelope": env, "plots": [str(p) for p in made]}
    (out / "fits.json").write_text(json.dumps(strip(fits), indent=1, default=str))
    return text, fits


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", nargs="+", help="results directories or JSON files")
    parser.add_argument("--out", help="output directory (default <results>/analysis)")
    parser.add_argument("--noise", type=float, default=0.0,
                        help="bootstrap sigma in bpb (default: measured seed std, else 0.003)")
    parser.add_argument("--draws", type=int, default=200, help="bootstrap draws")
    parser.add_argument("--budgets", help="comma-separated isoflop budgets (default: 1e/3e grid inside the data)")
    parser.add_argument("--target-flops", default="1e21,3e21", help="compute targets for N*, D*, L* predictions")
    parser.add_argument("--target-n", type=float, help="planned run's active non-embedding params")
    parser.add_argument("--target-d", type=float, help="planned run's tokens")
    parser.add_argument("--baseline", help="config key of the baseline family (default: most common)")
    parser.add_argument("--batch-in-law", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="include ln(batch) in the LR law (default: when 2+ batches are swept)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    text, _ = run(args)
    print(text)


if __name__ == "__main__":
    main()
