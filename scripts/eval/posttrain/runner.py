"""The suite loop: tasks x variants -> ``results.json``, ``results.md``, per-sample jsonl logs.

``<out>/tasks/<task>__<variant>.json`` holds each finished (task, variant); a rerun with the same
``--out`` skips those (``--overwrite`` reruns them), so a job that dies part-way resumes.
``<out>/samples/<task>__<variant>.jsonl``: one line per generated sample (output, reasoning,
extracted answer / code, gold, correctness, token counts) for audit.
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import time
import traceback
from pathlib import Path

from . import LCB_WINDOW_START, SUITE_VERSION
from .engines import EngineSpec, open_engine
from .tasks import REGISTRY, TIERS, Context, resolve_tasks, run_task, select_items


def checkpoint_step(ckpt):
    if not ckpt:
        return None
    match = re.search(r"step[_-]?0*(\d+)", str(ckpt))
    if match:
        return int(match.group(1))
    trainer = Path(ckpt) / "trainer.json"
    if trainer.exists():
        try:
            return json.loads(trainer.read_text()).get("step")
        except ValueError:
            return None
    return None


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10,
                              cwd=Path(__file__).resolve().parent).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _pct(value):
    return f"{100 * value:.1f}"


def _num(value):
    return "-" if value is None else f"{value:,.0f}"


def markdown(results):
    """One table: a row per (task, setting) with the headline score, counts and token efficiency."""
    head = (f"# Ohara eval suite: {results['mode']} / {results['tier']}\n\n"
            f"Checkpoint `{results['checkpoint']}` (step {results.get('step')}), engine `{results['engine']}`, "
            f"devices {', '.join(results['devices'])}, wall {results['wall_seconds'] / 60:.1f} min, "
            f"LiveCodeBench window >= {results['lcb_window_start']}.\n\n")
    rows = ["| Task | Setting | Metric | Score | Items | Samples | Mean out tok | P90 out tok | Mean think tok "
            "| P90 think tok | Trunc % | Min | Other metrics |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for key, r in results["tasks"].items():
        if "error" in r:
            rows.append(f"| {r.get('task', key)} | {r.get('variant', '')} | ERROR | - | - | - | - | - | - | - | - | - "
                        f"| {r['error'].strip().splitlines()[-1][:120]} |")
            continue
        eff = r.get("efficiency", {})
        others = ", ".join(f"{k} {_pct(v)}" for k, v in r["metrics"].items()
                           if k != r["headline"] and isinstance(v, float))
        rows.append(
            f"| {r['task']} | {r['variant']} | {r['headline']} | {_pct(r['metrics'][r['headline']])} | {r['n_items']} "
            f"| {r['n_samples']} | {_num(eff.get('mean_output_tokens'))} | {_num(eff.get('p90_output_tokens'))} "
            f"| {_num(eff.get('mean_reasoning_tokens'))} | {_num(eff.get('p90_reasoning_tokens'))} "
            f"| {_pct(eff['truncated_frac']) if 'truncated_frac' in eff else '-'} | {r['wall_seconds'] / 60:.1f} "
            f"| {others} |")
    return head + "\n".join(rows) + "\n"


def write_results(out, results):
    out = Path(out)
    (out / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    (out / "results.md").write_text(markdown(results))


def run_suite(*, ckpt, mode, tier, out, cache, tasks=None, efforts=("off", "medium"), extras=None, budgets=None,
              devices=("cpu",), engine="auto", max_batch=64, max_seq_len=40960, workers=8, seed=0, limit=None,
              max_new_tokens=None, overwrite=False, fail_fast=False, engine_options=None, log=print,
              engine_object=None, tokenizer=None):
    """Run the suite; returns the results dict. ``engine_object`` (+ ``tokenizer``) bypasses
    engine loading (tests)."""
    started = time.time()
    out = Path(out)
    (out / "tasks").mkdir(parents=True, exist_ok=True)
    (out / "samples").mkdir(parents=True, exist_ok=True)
    if mode == "base":
        efforts, extras, budgets = (), (), ()
    else:
        extras = list(extras if extras is not None else (("low", "high") if tier == "full" else ()))
        budgets = list(budgets if budgets is not None else ((1024, 4096, 16384) if tier == "full" else ()))
    names = resolve_tasks(mode, tier, tasks)
    spec = EngineSpec(kind=engine, ckpt=str(ckpt) if ckpt else None, max_batch=max_batch, max_seq_len=max_seq_len,
                      cache=str(cache), options=dict(engine_options or {}))
    if engine_object is None:
        log(f"[suite] loading engine ({engine}) on {list(devices)} from {ckpt}")
        engine_object, kind, tokenizer = open_engine(spec, list(devices), tokenizer)
    else:
        kind = type(engine_object).__name__
    load_seconds = time.time() - started
    log(f"[suite] engine {kind} ready in {load_seconds:.0f}s; tasks: {names}")
    ctx = Context(engine_object, tokenizer, str(cache), tier=tier, mode=mode, seed=seed, workers=workers, limit=limit,
                  log=log, overrides={"max_new_tokens": max_new_tokens} if max_new_tokens else {})
    results = {"suite": SUITE_VERSION, "checkpoint": str(ckpt), "step": checkpoint_step(ckpt), "mode": mode,
               "tier": tier, "engine": kind, "devices": [str(d) for d in devices], "efforts": list(efforts),
               "extra_efforts": list(extras), "budgets": list(budgets), "seed": seed, "limit": limit,
               "lcb_window_start": LCB_WINDOW_START, "tier_counts": TIERS[tier], "cache": str(cache),
               "git_commit": git_commit(), "host": platform.node(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
               "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "engine_load_seconds": load_seconds, "tasks": {}}
    try:
        for name in names:
            task = REGISTRY[name]
            try:
                items = select_items(task, ctx, task.load(cache))
            except Exception as error:  # noqa: BLE001 - e.g. a dataset missing from the cache
                if fail_fast:
                    raise
                results["tasks"][name] = {"task": name, "variant": "", "error": f"{type(error).__name__}: {error}"}
                log(f"[suite] {name}: cannot load: {type(error).__name__}: {error}")
                continue
            for variant in task.variants(ctx, efforts, extras, budgets):
                key = f"{name}__{variant.name}"
                path = out / "tasks" / f"{key.replace('@', '_')}.json"
                if path.exists() and not overwrite:
                    results["tasks"][key] = json.loads(path.read_text())
                    log(f"[suite] {key}: done earlier, skipped")
                    continue
                log(f"[suite] {key}: {len(items)} item(s) x {variant.samples} ({variant.config()})")
                try:
                    recs, result = run_task(task, ctx, items, variant)
                except Exception:  # noqa: BLE001 - keep the other tasks
                    if fail_fast:
                        raise
                    results["tasks"][key] = {"task": name, "variant": variant.name, "error": traceback.format_exc()}
                    log(f"[suite] {key} FAILED:\n{results['tasks'][key]['error']}")
                    write_results(out, results | {"wall_seconds": time.time() - started})
                    continue
                with open(out / "samples" / f"{key.replace('@', '_')}.jsonl", "w") as f:
                    for rec in recs:
                        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                path.write_text(json.dumps(result, indent=1) + "\n")
                results["tasks"][key] = result
                eff = result["efficiency"]
                log(f"[suite] {key}: {result['headline']}={result['metrics'][result['headline']]:.4f} "
                    f"n={result['n_samples']} mean_out={eff.get('mean_output_tokens', 0):.0f} "
                    f"({result['wall_seconds']:.0f}s)")
                write_results(out, results | {"wall_seconds": time.time() - started})
    finally:
        close = getattr(engine_object, "close", None)
        if callable(close):
            close()
    results["wall_seconds"] = time.time() - started
    write_results(out, results)
    log(f"[suite] wrote {out / 'results.json'} and {out / 'results.md'} ({results['wall_seconds'] / 60:.1f} min)")
    return results
