"""Interval evals of an OPD run: evaluate weights and an SFT-2 baseline on identical vLLM servers.

    # on the eval node (scripts/opd/eval/watch.sbatch), from a code snapshot:
    uv run python scripts/opd/eval/watch.py --run-dir $OHARA_AR/opd/runs/opd1 \\
        --baseline-export $OHARA_AR/opd/exports/ohara-d28-a1b-sft2 --scratch /mnt/local-scratch/opd-eval
    uv run python scripts/opd/eval/watch.py export --ckpt <run>/ckpt/step_N --out <dir> --tokenizer-from <hf export>

Per round (each not-yet-evaluated checkpoint at ``--every`` steps, oldest first; ``--newest-only`` skips backlog).
The default format is Ohara DCP weights; ``--checkpoint-format hf`` protects complete HF exports with hardlinks:

1. export DCP weights to node-local scratch, or hardlink published HF exports into ``eval/pending/``;
2. start one vLLM student server per GPU on it (``scripts/opd/serve_student.sh``, the OPD rollout engine);
3. run the chat-lite tasks at reasoning ``medium`` (``posttrain.tasks``: Qwen3 sampling + presence penalty 1.0,
   max_new_tokens 8192 for IFEval / BFCL, 16384 otherwise; AIME25 avg@8, GPQA 2 repeats), every task at once
   in threads sharing one queue across the configured GPUs;
4. write ``<run>/eval/suites/<config-hash>/step_<N>/`` (tasks/, samples/, results.json, results.md, summary.json),
   log ``eval_suite/<hash>/<task>/<metric>`` (+ token stats, truncation, stderr, Δσ) to W&B against ``train_step``,
   rewrite ``<run>/eval_table.md``;
5. prune: delete successfully evaluated checkpoints except the newest ``--keep`` (3); skipped/failed exports
   are preserved. HF naming/markers are configurable; DCP only admits trainer.json kind "weights".
   Every deletion is logged to ``<run>/eval/suites/<config-hash>/prune.log``.

Step 0 (``--baseline-export``) is evaluated first with the same settings. Resume is scoped to the suite hash;
old results stay visible as legacy, without comparisons. ``--trim-tasks`` optionally selects cheaper tasks
between full rounds (``--full-every 30``); step 0 always runs the full suite. ``--recompute-retained`` forces full
rounds for retained checkpoints. ``<run>/eval/STOP`` makes the watcher exit after the current round.
HF rounds consume pending links oldest first and remove them after success or exhausted retries. The queue
keeps three exports by skipping oldest trimmed rounds; full rounds are always protected, even above the cap.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

# Medium only; long-tail tasks first so they start decoding first.
TASKS = ["aime25", "math500", "gpqa", "mmlu_pro_chat", "humaneval", "mbpp", "ifeval", "gsm8k", "bfcl"]
SHORT = {"aime25": "AIME25", "math500": "MATH-500", "gpqa": "GPQA-D", "mmlu_pro_chat": "MMLU-Pro",
         "humaneval": "HumanEval+", "mbpp": "MBPP+", "ifeval": "IFEval", "gsm8k": "GSM8K", "bfcl": "BFCL"}
EFFORT = os.environ.get("OPD_EVAL_EFFORT", "medium")  # user, Nov 9: train/eval at high only
LONG_CAP = int(os.environ.get("OPD_EVAL_LONG_CAP", "16384"))  # math/code/GPQA/MMLU-Pro (32k decode: 32768)
SHORT_CAP = int(os.environ.get("OPD_EVAL_SHORT_CAP", "8192"))  # IFEval/BFCL
TRIM_TASKS = ["humaneval", "ifeval", "gsm8k", "bfcl"]
STEP_RE = re.compile(r"^step_(\d{8})$")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json",
                   "special_tokens_map.json", "vocab.json", "merges.txt", "added_tokens.json")


def log(*parts):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}] [watch]", *parts, flush=True)


def suite_hash(config):
    """Canonical identity; no timestamps, output paths, or checkpoint steps."""
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()[:16]


def task_variant(task, ctx, args):
    """OPD policy, shared by config hashing and execution (no global suite mutation)."""
    from posttrain.tasks import chat_variants

    variants = [v for v in task.variants(ctx, [EFFORT], (), ()) if v.name == EFFORT]
    variant = variants[0] if variants else chat_variants([EFFORT])[0]
    cap = SHORT_CAP if task.name in {"ifeval", "bfcl"} else LONG_CAP
    samples = args.aime_samples if task.name == "aime25" else args.gpqa_repeats if task.name == "gpqa" else 1
    return replace(variant, max_new_tokens=args.max_new_tokens or cap, samples=samples,
                   temperature=0.6, top_p=0.95)


def suite_config(args):
    """Record the effective variants, item selection, engine, and evaluator sources."""
    if str(ROOT / "scripts" / "eval") not in sys.path:
        sys.path.append(str(ROOT / "scripts" / "eval"))
    from posttrain.tasks import REGISTRY, TIERS, Context, resolve_tasks

    args.tasks = resolve_tasks("chat", "lite", args.tasks)
    ctx = Context(None, None, args.cache, tier="lite", mode="chat", limit=args.limit)
    tasks = {name: {"variant": task_variant(REGISTRY[name], ctx, args).config(),
                    "item_count": TIERS["lite"][REGISTRY[name].key]} for name in args.tasks}
    # Small source files only. This also invalidates caches after grader/prompt/template changes.
    sources = [*sorted((ROOT / "scripts/eval/posttrain").glob("*.py")),
               *sorted((HERE / "vllm_site").glob("*.py")), ROOT / "scripts/opd/precompiled/stage.sh",
               ROOT / "ohara/qwen3_chat.py", HERE / "vllm_engine.py", HERE / "watch.py",
               ROOT / "scripts/opd/serve_student.sh"]
    digest = hashlib.sha256()
    for path in sources:
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return {"schema": 2, "tasks": tasks, "task_order": args.tasks, "tier": "lite", "effort": EFFORT,
            "seed": args.seed, "limit": args.limit, "baseline_export": str(Path(args.baseline).resolve()),
            "engine": {"name": "vllm/serve_student.sh", "pin": args.pin_tag, "venv": args.venv_tag,
                       "presence_penalty": args.presence_penalty, "max_len": args.max_len,
                       "seqs": args.seqs, "gpus": args.gpus,
                       "environment": {key: os.environ.get(key) for key in
                                       ("PLUGIN_CODE", "VLLM_VENV", "GRAPHS", "CAPTURE_SIZES", "CAPTURE_MAX",
                                        "BATCHED", "MEM_UTIL", "PREFIX", "BUNDLE", "STUDENT_PRECOMPILED_BUNDLE",
                                        "STRICT_PRECOMPILED", "NO_TASKSET", "CPUSET")},
                       "extra_args_sha256": hashlib.sha256(os.environ.get("EXTRA_ARGS", "").encode()).hexdigest()},
            "schedule": {"every": args.every, "trim_tasks": args.trim_tasks, "full_every": args.full_every},
            "evaluator_sha256": digest.hexdigest()}


def round_tasks(args, step, full_steps=()):
    if step == 0 or not args.trim_tasks or step in full_steps or step % args.full_every == 0:
        return list(args.tasks)
    return list(args.trim_tasks)


def resume_suite_config(current, path):
    """Explicit scheduler-only migration: retain identity, reject effective policy changes."""
    saved = json.loads(Path(path).read_text())
    if {k: v for k, v in saved.items() if k != "evaluator_sha256"} != \
            {k: v for k, v in current.items() if k != "evaluator_sha256"}:
        raise ValueError("--resume-suite-config differs from effective evaluation settings")
    log(f"WARNING: explicitly reusing suite {suite_hash(saved)} across a scheduler-only source update")
    return saved


# -- checkpoints and pruning (pure, tested) ------------------------------------------------------------


def weights_checkpoints(ckpt_dir):
    """[(step, path)] of complete weights checkpoints, ascending."""
    out = []
    ckpt_dir = Path(ckpt_dir)
    if not ckpt_dir.is_dir():
        return out
    for path in ckpt_dir.iterdir():
        match = STEP_RE.match(path.name)
        meta = path / "trainer.json"
        if not match or not path.is_dir() or not meta.exists():
            continue
        try:
            kind = json.loads(meta.read_text()).get("kind", "full")
        except (OSError, ValueError):
            continue
        if kind == "weights":
            out.append((int(match.group(1)), path))
    return sorted(out)


def hf_export_complete(path, complete_marker=None):
    """Validate payload independently of directory naming (also used before publishing links)."""
    try:
        if complete_marker and not (path / complete_marker).is_file():
            return False
        json.loads((path / "config.json").read_text())
        index = path / "model.safetensors.index.json"
        files = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
        return bool(files) and all(Path(name).name == name and (path / name).is_file()
                                   and (path / name).stat().st_size > 8 for name in files)
    except (OSError, ValueError, KeyError):
        return False


def hf_checkpoints(ckpt_dir, pattern="step_*", step_pattern=r"^step_(\d+)$", complete_marker=None):
    """Complete HF exports published by atomic directory rename, optionally with a marker.

    Never discover trainer resume/DCP directories. Check every indexed shard exists
    before admitting an export; an explicit marker is recommended for non-atomic writers.
    """
    root = Path(ckpt_dir)
    if not root.exists():
        return []
    out = []
    regex = re.compile(step_pattern)
    for path in root.glob(pattern):
        match = regex.fullmatch(path.name)
        if path.name.endswith(".tmp") or not match or not path.is_dir() or path.is_symlink():
            continue
        if hf_export_complete(path, complete_marker):
            out.append((int(match.group(1)), path))
    return sorted(out)


def discover_checkpoints(args):
    if args.checkpoint_format == "hf":
        return hf_checkpoints(args.ckpt_dir, args.checkpoint_glob, args.step_pattern, args.complete_marker)
    if args.checkpoint_format == "primerl":
        return primerl_checkpoints(args.ckpt_dir, args.checkpoint_glob, args.step_pattern)
    return weights_checkpoints(args.ckpt_dir)


def pending_checkpoints(args, state):
    return hf_checkpoints(state.root / "pending", args.checkpoint_glob, args.step_pattern, args.complete_marker)


def remove_pending(state, path):
    """Unlink only this watcher's queue entry; source weights are never changed here."""
    path = Path(path)
    if path.is_symlink() or path.parent.resolve() != (state.root / "pending").resolve():
        raise ValueError(f"Unsafe pending path: {path}")
    shutil.rmtree(path)


def poll_pending(args, state):
    """Protect published eligible HF exports, reconcile resume state, then bound the queue."""
    root = state.root / "pending"
    root.mkdir(parents=True, exist_ok=True)
    finished = state.finished() | set(state.data["failed"])
    for step, source in discover_checkpoints(args):
        if step <= 0 or step < args.min_step or step % args.every or step in finished:
            continue
        dest = root / source.name
        if dest.exists():
            continue
        tmp = root / (source.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)  # recover an interrupted link operation
        try:
            shutil.copytree(source, tmp, copy_function=os.link, symlinks=True)
            if not hf_export_complete(tmp, args.complete_marker):
                raise OSError(f"Incomplete pending hardlinks from {source}")
            tmp.rename(dest)
        except (OSError, shutil.Error):
            shutil.rmtree(tmp, ignore_errors=True)
            if not source.exists():
                log(f"WARNING: trainer pruned {source} during hardlinking; will retry if republished")
                continue
            raise  # e.g. cross-filesystem links: never silently copy large weights
        log(f"step {step}: protected in {dest}")
    pending = []
    for step, path in pending_checkpoints(args, state):
        if step in finished:
            remove_pending(state, path)
        elif step > 0 and step >= args.min_step and step % args.every == 0:
            pending.append((step, path))
    excess = max(0, len(pending) - 3)
    dropped = [(step, path) for step, path in pending
               if round_tasks(args, step, state.data.get("full_steps", [])) != list(args.tasks)][:excess]
    if dropped:
        steps = {step for step, _ in dropped}
        state.data["skipped"] = sorted(set(state.data["skipped"]) | steps)
        state.save()  # durable before unlinking, so a restart cannot reschedule dropped exports
        log(f"WARNING: pending cap 3 exceeded; SKIPPING oldest trimmed rounds {sorted(steps)}")
        for _, path in dropped:
            remove_pending(state, path)
        pending = [(step, path) for step, path in pending if step not in steps]
    log(f"pending count={len(pending)} (cap=3, full rounds protected), steps={[s for s, _ in pending]}")
    if len(pending) > 3:
        log("WARNING: pending cap exceeded by protected full rounds; all will wait")
    return pending


def primerl_checkpoints(ckpt_dir, pattern="step_*", step_pattern=r"^step_(\d+)$"):
    """Prime writes DCP's final .metadata under checkpoints/step_N/trainer."""
    root = Path(ckpt_dir)
    if not root.exists():
        return []
    regex = re.compile(step_pattern)
    return sorted((int(match.group(1)), path) for path in root.glob(pattern)
                  if not path.name.endswith(".tmp") and path.is_dir() and not path.is_symlink()
                  and (match := regex.fullmatch(path.name))
                  and (path / "trainer" / ".metadata").is_file())


def primerl_model_state(path, prefix="app.model."):
    """Read ONLY model tensors, gathering global DCP shapes on CPU for inference export.

    Prime's AppState nests model under app.model; its adapter nests the backbone
    under model. but leaves lm_head outside. Optimizer tensors are never loaded.
    """
    import torch
    import torch.distributed.checkpoint as dcp

    from ohara.pretrain.export import _strip

    metadata = dcp.FileSystemReader(str(path)).read_metadata().state_dict_metadata
    template, state = {}, {}
    for key, meta in metadata.items():
        if key.startswith(prefix) and hasattr(meta, "size"):
            name = _strip(key[len(prefix):]).removeprefix("model.")
            if name in state:
                raise ValueError(f"Duplicate native model key {name}")
            template[key] = state[name] = torch.empty(meta.size, dtype=meta.properties.dtype, device="cpu")
    if not state:
        raise ValueError(f"No model tensors under {prefix!r} in {path}")
    dcp.load(template, checkpoint_id=str(path), no_dist=True)
    return state


def select_interval(checkpoints, finished, every=20, newest=False):
    eligible = [(step, path) for step, path in checkpoints if step > 0 and step % every == 0 and step not in finished]
    if not eligible:
        return None, []
    return (eligible[-1], [step for step, _ in eligible[:-1]]) if newest else (eligible[0], [])


def prune_candidates(checkpoints, finished, keep=3):
    """Paths to delete: weights checkpoints evaluated or skipped (``finished``), except the newest ``keep``."""
    newest = {step for step, _ in checkpoints[-keep:]} if keep > 0 else set()
    return [path for step, path in checkpoints if step in finished and step not in newest]


def pick_target(checkpoints, finished):
    """(target step/path or None, older pending steps to skip)."""
    pending = [(s, p) for s, p in checkpoints if s not in finished]
    if not pending:
        return None, []
    return pending[-1], [s for s, _ in pending[:-1]]


# -- per-task stats from the samples -------------------------------------------------------------------


def task_stats(result, recs):
    import numpy as np

    think = [r["reasoning_tokens"] for r in recs if r.get("reasoning_tokens") is not None]
    out_tok = [r["completion_tokens"] for r in recs if r.get("completion_tokens") is not None]
    stats = {"score": float(result["metrics"][result["headline"]]), "headline": result["headline"],
             "metrics": {k: float(v) for k, v in result["metrics"].items() if isinstance(v, (int, float))},
             "n": len(recs), "wall_s": result.get("wall_seconds")}
    by_item = {}
    for rec in recs:
        if "id" in rec and "correct" in rec:
            by_item.setdefault(rec["id"], []).append(float(rec["correct"]))
    n = result.get("n_items", len(by_item) or len(recs))
    repeated = result.get("config", {}).get("samples", 1) > 1 or result["headline"].startswith("avg@")
    repeated = repeated or any(len(values) > 1 for values in by_item.values())
    if repeated:
        means = [sum(values) / len(values) for values in by_item.values()]
        stderr = float(np.std(means, ddof=1) / math.sqrt(len(means))) if len(means) > 1 else None
    else:
        p = stats["score"]
        stderr = math.sqrt(p * (1 - p) / n) if n else None
    stats |= {"stderr": stderr, "n_items": n, "stderr_method": "item_mean" if repeated else "binomial"}
    if think:
        stats |= {"think_tokens_mean": float(np.mean(think)), "think_tokens_p50": float(np.percentile(think, 50)),
                  "think_tokens_p90": float(np.percentile(think, 90))}
    if out_tok:
        stats["output_tokens_mean"] = float(np.mean(out_tok))
    if recs:
        stats["truncated_frac"] = float(np.mean([r.get("finish_reason") == "length" for r in recs]))
    return stats


def wandb_row(step, summary, baseline=None):
    row = {"train_step": step}
    scores = []
    for task, s in summary["tasks"].items():
        for name, value in s["metrics"].items():
            row[f"eval/{task}/{name}"] = value
        for key in ("think_tokens_mean", "think_tokens_p50", "think_tokens_p90", "truncated_frac",
                    "output_tokens_mean", "stderr", "n_items"):
            if s.get(key) is not None:
                row[f"eval/{task}/{key}"] = s[key]
        if baseline and task in baseline["tasks"]:
            delta = delta_sigma(s, baseline["tasks"][task])
            if delta is not None:
                row[f"eval/{task}/delta_sigma"] = delta
        scores.append(s["score"])
    if scores and len(scores) == len(TASKS):
        row["eval/mean_score"] = sum(scores) / len(scores)
    row["eval/round_minutes"] = summary.get("wall_s", 0) / 60
    return row


def delta_sigma(current, baseline):
    """Independent-estimate combined SE; undefined at zero variance or missing SE."""
    if current.get("stderr") is None or baseline.get("stderr") is None:
        return None
    se = math.hypot(current["stderr"], baseline["stderr"])
    return (current["score"] - baseline["score"]) / se if se > 0 else None


def table_markdown(summaries, run_dir, legacy=(), config=None):
    """Current-config scores, SE and Δσ; incompatible history remains visible separately."""
    steps = sorted(summaries)
    names = list(config["task_order"]) if config else TASKS
    short = lambda t: SHORT.get(t, t)
    head = ["Step"] + [short(t) for t in names] + ["Mean", "Round min"]
    lines = [f"# OPD interval evals: `{run_dir}`", "",
             f"Reasoning `{EFFORT}`, vLLM student engine for SFT-2 step 0 and all checkpoints. "
             "T=0.6, top-p=0.95, presence penalty=1.0. "
             f"Caps: IFEval/BFCL {SHORT_CAP}; all other tasks {LONG_CAP}. "
             "AIME25 avg@8, GPQA-D 2 repeats; HumanEval+ 164 items. "
             "See the saved suite_config.json for effective overrides. "
             "Scores and standard errors are percentage points; missing cells are `-`.", ""]
    if config:
        lines += [f"Suite config `{suite_hash(config)}`; {config['engine']['gpus']} single-GPU engines. "
                  f"Schedule: `{config['schedule']}`.", ""]

    def score_rows(rows, include_config=False):
        columns = head[:1] + (["Config / status"] if include_config else []) + head[1:]
        output = ["| " + " | ".join(columns) + " |", "|" + "---:|" * len(columns)]
        for step, summary in rows:
            tasks = summary["tasks"]
            cells = [f"{100 * tasks[t]['score']:.1f}" if t in tasks else "-" for t in names]
            mean = f"{100 * sum(tasks[t]['score'] for t in names) / len(names):.1f}" if all(t in tasks for t in names) else "-"
            label = f" | legacy `{summary.get('suite_hash', 'unversioned')}`" if include_config else ""
            output.append(f"| {step}{label} | " + " | ".join(cells) +
                          f" | {mean} | {summary.get('wall_s', 0) / 60:.1f} |")
        return output

    lines += ["## Scores", "", *score_rows((step, summaries[step]) for step in steps)]
    baseline = summaries.get(0, {}).get("tasks", {})
    for title, value in (
        ("Standard error (percentage points)", lambda t, x: f"{100 * x['stderr']:.2f}" if x.get("stderr") is not None else "-"),
        ("Δ vs step 0 (combined σ)", lambda t, x: f"{delta_sigma(x, baseline[t]):+.2f}" if t in baseline and delta_sigma(x, baseline[t]) is not None else "-"),
        ("Thinking tokens (mean / p50 / p90) and truncation %", lambda t, x:
            (f"{x['think_tokens_mean']:,.0f} / {x['think_tokens_p50']:,.0f} / {x['think_tokens_p90']:,.0f} "
             if "think_tokens_mean" in x else "") +
            (f"({100 * x['truncated_frac']:.1f}%)" if "truncated_frac" in x else "-")),
    ):
        lines += ["", f"## {title}", "", "| Step | " + " | ".join(short(t) for t in names) + " |",
                  "|" + "---:|" * (len(names) + 1)]
        for step in steps:
            tasks = summaries[step]["tasks"]
            cells = [value(t, tasks[t]) if t in tasks else "-" for t in names]
            lines.append(f"| {step} | " + " | ".join(cells) + " |")
    lines += ["", "SE = sqrt(p(1-p)/n) for single draws; for repeats, sample SD of item means / sqrt(items). "
              "Δσ = (score - baseline) / sqrt(SE² + baseline SE²); undefined zero variance is `-`. "
              "This is an uncertainty summary, without a multiple-comparison adjustment."]
    if legacy:
        lines += ["", "## Legacy (incompatible config / engine; excluded from comparisons)", "",
                  *score_rows(((s["step"], s) for s in sorted(legacy, key=lambda s: s["step"])), True)]
    return "\n".join(lines) + "\n"


# -- export ----------------------------------------------------------------------------------------------


def cmd_export(argv):
    parser = argparse.ArgumentParser(prog="watch.py export")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--config", help="default: <ckpt>/../config.json (save_run_config)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--tokenizer-from", required=True, help="HF export whose tokenizer / template files to copy")
    parser.add_argument("--checkpoint-format", choices=("dcp", "primerl"), default="dcp")
    parser.add_argument("--model-prefix", default="app.model.")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT))
    import torch

    from ohara.pretrain.export import export_hf, model_state_from_checkpoint, read_config

    started = time.time()
    ckpt = Path(args.ckpt)
    if args.checkpoint_format == "primerl":
        from dataclasses import replace

        cfg = replace(read_config(args.config or Path(args.tokenizer_from) / "config.json"),
                      mtp_steps=0, router_aux_coef=0.0)
        state = primerl_model_state(ckpt / "trainer", args.model_prefix)
        meta = {"step": int(re.fullmatch(r"step_(\d+)", ckpt.name).group(1)), "kind": "primerl_model_only"}
    else:
        cfg = read_config(args.config or ckpt.parent / "config.json")
        state = model_state_from_checkpoint(ckpt, cfg, key="model")
        meta = json.loads((ckpt / "trainer.json").read_text())
    read_s = time.time() - started
    out = Path(args.out)
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    export_hf(state, cfg, tmp, tokenizer=None, dtype=torch.bfloat16,
              info={"step": meta.get("step"), "kind": meta.get("kind"), "source": str(ckpt)})
    for name in TOKENIZER_FILES:
        src = Path(args.tokenizer_from) / name
        if src.exists():
            shutil.copy2(src, tmp / name)
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    print(f"exported {ckpt} -> {out}: read {read_s:.0f}s, total {time.time() - started:.0f}s", flush=True)


# -- vLLM servers ------------------------------------------------------------------------------------------


def server_env(extra):
    """The job's environment without the pretraining venv (env_pretrain.sh), as stage1.sbatch's servers get it."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("UV_", "TORCHINDUCTOR", "PYTHON")) and k not in ("VIRTUAL_ENV", "PRETRAIN_VENV")}
    for key in ("PATH", "LD_LIBRARY_PATH"):
        if f"ORIG_{key}" in os.environ:
            env[key] = os.environ[f"ORIG_{key}"]
    env.pop("TRITON_CACHE_DIR", None)
    env.pop("CUTE_DSL_CACHE_DIR", None)
    # vllm_site/sitecustomize.py: runtime-shape _norm_rotary in the servers (no per-token-count recompiles).
    env["PYTHONPATH"] = str(HERE / "vllm_site")
    return env | {k: str(v) for k, v in extra.items()}


class Servers:
    def __init__(self, args):
        self.args = args
        self.procs = []
        self.urls = []

    def start(self, export, tag):
        import urllib.request

        self.stop()
        log_dir = Path(self.args.eval_dir) / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        script = Path(self.args.code) / "scripts" / "opd" / "serve_student.sh"
        started = time.time()
        for g in range(self.args.gpus):
            port = self.args.port + g
            env = server_env({"GPU": g, "PORT": port, "EXPORT": export, "MAX_LEN": self.args.max_len,
                              "SEQS": self.args.seqs, "PIN_TAG": self.args.pin_tag, "VENV_TAG": self.args.venv_tag})
            env.pop("URLS", None)
            out = open(log_dir / f"vllm.{tag}.gpu{g}.log", "w")
            self.procs.append(subprocess.Popen(["bash", str(script)], env=env, stdout=out, stderr=subprocess.STDOUT,
                                               start_new_session=True))
            self.urls.append(f"http://127.0.0.1:{port}")
        ready = set()
        while len(ready) < len(self.urls):
            for i, url in enumerate(self.urls):
                if i in ready:
                    continue
                if (rc := self.procs[i].poll()) is not None:
                    self.stop()  # clears self.procs: read the return code first (5084 died on an IndexError here)
                    raise RuntimeError(f"vLLM server on GPU {i} exited ({rc}); see "
                                       f"{log_dir}/vllm.{tag}.gpu{i}.log")
                try:
                    with urllib.request.urlopen(f"{url}/health", timeout=5) as r:
                        if r.status == 200:
                            ready.add(i)
                except OSError:
                    pass
            if time.time() - started > self.args.server_timeout:
                self.stop()
                raise TimeoutError(f"vLLM servers not healthy after {self.args.server_timeout}s")
            time.sleep(5)
        log(f"{len(self.urls)} vLLM servers up on {export} in {time.time() - started:.0f}s")
        return time.time() - started

    def stop(self):
        for p in self.procs:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        deadline = time.time() + 90
        for p in self.procs:
            try:
                p.wait(timeout=max(1, deadline - time.time()))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait()
        if self.procs:
            time.sleep(10)  # let the GPUs release their memory
        self.procs, self.urls = [], []


# -- one round -------------------------------------------------------------------------------------------


def evaluate(args, step, export, servers, source, names=None):
    """Evaluate the HF folder ``export`` as training step ``step``; returns the summary dict."""
    # scripts/eval goes last (run_suite.py does the same): its evaluate.py must not shadow HF's ``evaluate``.
    sys.path[:] = [str(ROOT), str(HERE)] + [p for p in sys.path if p not in ("", str(HERE), str(ROOT))] + \
        [str(ROOT / "scripts" / "eval")]
    from posttrain import data  # noqa: F401 - package init
    from posttrain.engines import load_tokenizer
    from posttrain.runner import write_results
    from posttrain.tasks import REGISTRY, Context, run_task, select_items
    from vllm_engine import VLLMEngine

    started = time.time()
    out = Path(args.eval_dir) / f"step_{step:08d}"
    (out / "tasks").mkdir(parents=True, exist_ok=True)
    (out / "samples").mkdir(parents=True, exist_ok=True)
    names = list(args.tasks if names is None else names)

    def cached(name):
        path = out / "tasks" / f"{name}__{EFFORT}.json"
        samples = out / "samples" / f"{name}__{EFFORT}.jsonl"
        if not path.exists() or not samples.exists():
            return False
        try:
            result = json.loads(path.read_text())
            recs = [json.loads(line) for line in samples.read_text().splitlines() if line.strip()]
            policy = args.suite_config["tasks"][name]["variant"]
            counts = {}
            for rec in recs:
                counts.setdefault(rec["id"], set()).add(rec["sample"])
            return (result.get("suite_hash") == args.suite_hash and result.get("config") == policy
                    and len(recs) == result["n_samples"] == result["n_items"] * policy["samples"]
                    and len(counts) == result["n_items"] and bool(counts)
                    and all(indices == set(range(policy["samples"])) for indices in counts.values()))
        except (OSError, ValueError, KeyError):
            return False

    todo = [n for n in names if not cached(n)]
    server_s = servers.start(export, f"step{step}") if todo else 0.0
    tokenizer = load_tokenizer(export, args.cache)
    engine = VLLMEngine(servers.urls, presence_penalty=args.presence_penalty, max_model_len=args.max_len,
                        per_engine=args.seqs) if todo else None
    ctx = Context(engine, tokenizer, args.cache, tier="lite", mode="chat", seed=args.seed, workers=args.workers,
                  limit=args.limit, log=log)
    results = {"suite": "posttrain-v1+opd-watch", "checkpoint": source, "export": export, "step": step, "mode": "chat",
               "tier": "lite", "engine": "vllm (serve_student.sh)", "devices": servers.urls or ["-"],
               "efforts": [EFFORT], "seed": args.seed, "limit": args.limit, "lcb_window_start": "-",
               "slurm_job": os.environ.get("SLURM_JOB_ID"), "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "server_start_seconds": server_s, "suite_hash": args.suite_hash,
               "suite_config": args.suite_config, "tasks": {}}
    lock = threading.Lock()
    summary_tasks, errors = {}, {}

    def one(name):
        task = REGISTRY[name]
        key = f"{name}__{EFFORT}"
        path, samples = out / "tasks" / f"{key}.json", out / "samples" / f"{key}.jsonl"
        if name not in todo:
            result = json.loads(path.read_text())
            recs = [json.loads(line) for line in samples.read_text().splitlines() if line.strip()]
        else:
            items = select_items(task, ctx, task.load(args.cache))
            variant = task_variant(task, ctx, args)
            log(f"step {step} {key}: {len(items)} item(s) x {variant.samples} ({variant.config()})")
            recs, result = run_task(task, ctx, items, variant)
            result["suite_hash"] = args.suite_hash
            with open(samples.with_suffix(".jsonl.tmp"), "w") as f:
                for rec in recs:
                    f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            samples.with_suffix(".jsonl.tmp").replace(samples)
            path.with_suffix(".json.tmp").write_text(json.dumps(result, indent=1) + "\n")
            path.with_suffix(".json.tmp").replace(path)
            if not cached(name):
                raise ValueError(f"Incomplete or inconsistent task output: {name}")
        stats = task_stats(result, recs)
        log(f"step {step} {key}: {result['headline']}={stats['score']:.4f} n={stats['n']} "
            f"think_mean={stats.get('think_tokens_mean', 0):.0f} trunc={stats.get('truncated_frac', 0):.3f} "
            f"({(result.get('wall_seconds') or 0) / 60:.1f} min)")
        with lock:
            results["tasks"][key] = result
            summary_tasks[name] = stats

    threads = []
    for name in names:
        def run(name=name):
            try:
                one(name)
            except Exception as error:  # noqa: BLE001 - keep the other tasks
                import traceback

                errors[name] = traceback.format_exc()
                log(f"step {step} {name} FAILED: {type(error).__name__}: {error}\n{errors[name]}")
        threads.append(threading.Thread(target=run, name=f"task-{name}"))
        threads[-1].start()
        time.sleep(0.5)  # submission order = TASKS order (long tails first)
    for t in threads:
        t.join()
    if engine is not None:
        engine.close()
    servers.stop()
    results["wall_seconds"] = time.time() - started
    write_results(out, results)
    summary = {"step": step, "source": source, "tasks": summary_tasks, "errors": errors,
               "suite_hash": args.suite_hash, "round_tasks": names,
               "profile": "full" if names == args.tasks else "trimmed",
               "wall_s": results["wall_seconds"], "server_start_s": server_s, "finished": time.time()}
    if not errors:
        tmp = out / "summary.json.tmp"
        tmp.write_text(json.dumps(summary, indent=1) + "\n")
        tmp.replace(out / "summary.json")
    return summary


# -- the watcher loop -------------------------------------------------------------------------------------


class State:
    """Suite-scoped skips, failures, logging, and successful summaries; unversioned history is read-only."""

    def __init__(self, run_dir, config=None):
        self.root = Path(run_dir) / "eval"
        self.config = config
        self.hash = suite_hash(config) if config is not None else None
        self.dir = self.root / "suites" / self.hash if self.hash else self.root
        self.dir.mkdir(parents=True, exist_ok=True)
        if config is not None:
            (self.dir / "suite_config.json").write_text(json.dumps(config, indent=1) + "\n")
        self.path = self.dir / "state.json"
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {}
        for key in ("skipped", "logged", "failed"):
            self.data.setdefault(key, [])

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1) + "\n")
        tmp.replace(self.path)

    def require_full(self, steps):
        """Retained backfill can upgrade trimmed rows and retry previously failed/skipped exports."""
        steps = set(steps)
        upgrades = {step for step, summary in self.summaries().items()
                    if step in steps and set(summary["tasks"]) != set(self.config["task_order"])}
        self.data["full_steps"] = sorted(set(self.data.get("full_steps", [])) | steps)
        self.data["logged"] = sorted(set(self.data["logged"]) - upgrades)
        for key in ("skipped", "failed"):
            self.data[key] = sorted(set(self.data[key]) - steps)
        self.save()

    def summaries(self):
        out = {}
        for path in self.dir.glob("step_*/summary.json"):
            s = json.loads(path.read_text())
            if self.hash and (s.get("suite_hash") != self.hash or s.get("errors")):
                continue
            if self.config:
                step = int(s["step"])
                schedule = self.config["schedule"]
                full = (step == 0 or not schedule["trim_tasks"] or step % schedule["full_every"] == 0
                        or step in self.data.get("full_steps", []))
                expected = self.config["task_order"] if full else schedule["trim_tasks"]
                if set(s.get("tasks", {})) != set(expected):
                    continue
            out[int(s["step"])] = s
        return out

    def legacy(self):
        paths = list(self.root.glob("step_*/summary.json")) + list(self.root.glob("suites/*/step_*/summary.json"))
        return [s for path in paths if (s := json.loads(path.read_text())).get("suite_hash") != self.hash
                or (not self.hash and path.parent.parent != self.dir)]

    def finished(self):
        """Evaluated or deliberately skipped; pruning uses evaluated() only."""
        return set(self.summaries()) | set(self.data["skipped"])

    def evaluated(self):
        return set(self.summaries())


def open_wandb(args):
    if args.wandb == "off":
        return None
    import wandb

    key_file = Path(args.wandb_key_file)
    if key_file.exists() and not os.environ.get("WANDB_API_KEY"):
        os.environ["WANDB_API_KEY"] = key_file.read_text().strip()
    os.environ.setdefault("WANDB_DIR", args.eval_dir)
    if args.wandb == "shared":
        run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, id=args.wandb_train_id, resume="allow",
                         settings=wandb.Settings(mode="shared", x_primary=False, x_label="eval", x_update_finish_state=False))
    else:
        run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, id=args.wandb_id, name=args.wandb_id,
                         group=args.wandb_group, job_type="eval", resume="allow",
                         config={"tasks": TASKS, "effort": EFFORT, "run_dir": args.run_dir, "baseline": args.baseline})
    run.define_metric("train_step")
    run.define_metric(f"eval_suite/{args.suite_hash}/*", step_metric="train_step")
    log(f"W&B {args.wandb} run: {run.url}")
    return run


def write_table(args, state):
    text = table_markdown(state.summaries(), args.run_dir, state.legacy(), state.config)
    path = Path(args.run_dir) / "eval_table.md"
    tmp = path.with_suffix(".md.tmp")
    tmp.write_text(text)
    tmp.replace(path)


def log_round(args, state, run, summary):
    step = summary["step"]
    if run is not None and step not in state.data["logged"]:
        row = wandb_row(step, summary, state.summaries().get(0))
        # Never overlay the old engine/config's W&B metric series.
        run.log({key.replace("eval/", f"eval_suite/{args.suite_hash}/", 1): value
                 for key, value in row.items()})
        state.data["logged"].append(step)
        state.save()
    write_table(args, state)


def prune(args, state):
    # Skipped / failed exports are preserved. Only successfully evaluated ones
    # are eligible for deletion, and the latest three exports always survive.
    checkpoints = discover_checkpoints(args)
    for path in prune_candidates(checkpoints, state.evaluated(), keep=args.keep):
        if path.is_symlink() or path.parent.resolve() != Path(args.ckpt_dir).resolve():
            raise ValueError(f"Unsafe checkpoint prune path: {path}")
        if args.checkpoint_format == "dcp":
            meta = json.loads((path / "trainer.json").read_text())
            assert meta.get("kind") == "weights" and STEP_RE.match(path.name), path
        else:
            # Revalidate immediately before deletion, including the configured marker.
            if path not in {p for _, p in discover_checkpoints(args)}:
                continue
        size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e9
        with open(state.dir / "prune.log", "a") as f:
            f.write(f"{time.time()} deleting {path} ({size:.1f} GB, format {args.checkpoint_format})\n")
            f.flush()
        shutil.rmtree(path)
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} deleted {path} ({size:.1f} GB, format {args.checkpoint_format})"
        with open(state.dir / "prune.log", "a") as f:
            f.write(line + "\n")
        log(line)


def cmd_watch(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--ckpt-dir", help="default <run-dir>/ckpt")
    parser.add_argument("--checkpoint-format", choices=("dcp", "hf", "primerl"), default="dcp")
    parser.add_argument("--model-prefix", default="app.model.")
    parser.add_argument("--checkpoint-glob", default="step_*")
    parser.add_argument("--step-pattern", default=r"^step_(\d+)$")
    parser.add_argument("--complete-marker", help="HF completion marker relative to each export")
    parser.add_argument("--every", type=int, default=20)
    parser.add_argument("--min-step", type=int, default=0, help="only evaluate checkpoints at or above this step")
    parser.add_argument("--trim-tasks", help="optional cheap subset between full rounds, e.g. " + ",".join(TRIM_TASKS))
    parser.add_argument("--full-every", type=int, default=30, help="full suite on these step multiples with --trim-tasks")
    parser.add_argument("--full-steps", type=int, nargs="*", default=[],
                        help="extra steps that always get a FULL round (e.g. an early read after an LR change)")
    parser.add_argument("--recompute-retained", action="store_true",
                        help="force full rounds for currently retained eligible checkpoints on restart")
    parser.add_argument("--resume-suite-config", help="explicitly reuse a saved suite_config.json after a "
                        "scheduler-only update; all effective evaluation settings must match")
    parser.add_argument("--newest-only", action="store_true",
                        help="skip DCP/primerl backlog; HF pending exports always run oldest first")
    parser.add_argument("--baseline-export", "--baseline", dest="baseline", required=True,
                        help="SFT-2 HF export; evaluated as step 0 by the checkpoint vLLM path")
    parser.add_argument("--scratch", required=True, help="node-local dir for HF exports")
    parser.add_argument("--code", default=str(ROOT), help="repo copy with scripts/opd/serve_student.sh")
    parser.add_argument("--cache", default=os.environ.get("OHARA_EVAL_POSTTRAIN_CACHE",
                                                          "/data/users/shubham/ohara-ar/eval_cache/posttrain"))
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--keep", type=int, default=3, help="newest weights checkpoints never pruned")
    parser.add_argument("--gpus", type=int, default=4)
    parser.add_argument("--port", type=int, default=8300)
    parser.add_argument("--seqs", type=int, default=256)
    parser.add_argument("--max-len", type=int, default=40960)
    parser.add_argument("--pin-tag", default="1108e")
    parser.add_argument("--venv-tag", default="1108a")
    parser.add_argument("--server-timeout", type=int, default=3600)
    parser.add_argument("--presence-penalty", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--aime-samples", type=int, default=8)
    parser.add_argument("--gpqa-repeats", type=int, default=2)
    parser.add_argument("--poll", type=int, default=60)
    parser.add_argument("--once", action="store_true", help="exit when nothing is pending")
    parser.add_argument("--wandb", choices=("separate", "shared", "off"), default="separate")
    parser.add_argument("--wandb-project", default="ohara-pretrain")
    parser.add_argument("--wandb-entity", default="joey00072")
    parser.add_argument("--wandb-id", default="opd1-d28-eval")
    parser.add_argument("--wandb-group", default="opd1-d28")
    parser.add_argument("--wandb-train-id", default="opd1-primerl")
    parser.add_argument("--wandb-key-file", default="/data/users/shubham/ohara-ar/secrets/wandb_key")
    args = parser.parse_args(argv)
    if min(args.every, args.keep, args.gpus, args.full_every, args.aime_samples, args.gpqa_repeats) < 1:
        parser.error("cadences, keep, GPUs, and repeats must be positive")
    if args.max_new_tokens is not None and args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    args.tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    args.trim_tasks = [t.strip() for t in (args.trim_tasks or "").split(",") if t.strip()]
    if args.trim_tasks and (not set(args.trim_tasks) <= set(args.tasks) or args.full_every % args.every
                            or len(args.trim_tasks) != len(set(args.trim_tasks))):
        parser.error("--trim-tasks must be a subset of --tasks; --full-every must be a multiple of --every")
    if not args.tasks or len(args.tasks) != len(set(args.tasks)):
        parser.error("--tasks must be nonempty and unique")
    args.ckpt_dir = args.ckpt_dir or str(Path(args.run_dir) / "ckpt")
    args.suite_config = suite_config(args)
    if args.resume_suite_config:
        args.suite_config = resume_suite_config(args.suite_config, args.resume_suite_config)
    args.suite_hash = suite_hash(args.suite_config)
    scratch = Path(args.scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    state = State(args.run_dir, args.suite_config)
    args.eval_dir = str(state.dir)
    if args.recompute_retained:
        available = discover_checkpoints(args)
        if args.checkpoint_format == "hf":
            available += pending_checkpoints(args, state)
        retained = [step for step, _ in available if step >= args.min_step and step % args.every == 0]
        state.require_full(retained)
    if args.full_steps:  # e.g. an early full read after an LR change; full rounds are never dropped by the pending cap
        state.require_full(args.full_steps)
    log(f"suite {args.suite_hash}: results in {args.eval_dir}")
    run = open_wandb(args)
    servers = Servers(args)
    stop_file = state.root / "STOP"

    def finish(*_):
        raise SystemExit(0)  # the finally below stops the servers and closes the W&B run

    signal.signal(signal.SIGTERM, finish)
    try:
        for _step, summary in sorted(state.summaries().items()):  # resume: re-log anything not yet in W&B
            log_round(args, state, run, summary)
        write_table(args, state)
        if stop_file.exists():
            return
        if args.checkpoint_format == "hf":
            poll_pending(args, state)  # protect exports before a possibly long baseline round
        if 0 not in state.summaries():
            log(f"baseline: step 0 = {args.baseline}")
            summary = evaluate(args, 0, args.baseline, servers, args.baseline)
            if summary["errors"]:
                summary = evaluate(args, 0, args.baseline, servers, args.baseline)
            if summary["errors"]:
                raise RuntimeError("Step 0 incomplete; refusing checkpoint comparisons until baseline succeeds")
            log_round(args, state, run, summary)
        while not stop_file.exists():
            checkpoints = (poll_pending(args, state) if args.checkpoint_format == "hf" else
                           [(step, path) for step, path in discover_checkpoints(args) if step >= args.min_step])
            target, skip = select_interval(checkpoints, state.finished() | set(state.data["failed"]),
                                           every=args.every, newest=args.newest_only and args.checkpoint_format != "hf")
            if skip:
                state.data["skipped"] = sorted(set(state.data["skipped"]) | set(skip))
                state.save()
                log(f"skipping steps {skip}: a newer checkpoint is waiting")
            if target is None:
                prune(args, state)
                if args.once:
                    break
                time.sleep(args.poll)
                continue
            step, path = target
            names = round_tasks(args, step, state.data.get("full_steps", []))
            export = path if args.checkpoint_format == "hf" else scratch / f"step_{step:08d}"
            if args.checkpoint_format != "hf" and not (export / "config.json").exists():
                started = time.time()
                for old in scratch.glob("step_*"):
                    shutil.rmtree(old, ignore_errors=True)
                subprocess.run(["uv", "run", "--no-project", "--python", sys.executable, "python",
                                str(Path(__file__).resolve()), "export", "--ckpt", str(path),
                                "--out", str(export), "--tokenizer-from", args.baseline,
                                "--checkpoint-format", args.checkpoint_format, "--model-prefix", args.model_prefix], check=True)
                log(f"step {step}: exported in {time.time() - started:.0f}s")
            for attempt in range(2):
                try:
                    summary = evaluate(args, step, str(export), servers, str(path), names)
                except (RuntimeError, TimeoutError) as error:
                    summary = {"errors": {"round": str(error)}}
                    servers.stop()
                    if attempt == 0:
                        log(f"step {step}: {error}; retrying the round once in 60 s")
                        time.sleep(60)
                if not summary["errors"]:
                    break
                log(f"step {step}: {sorted(summary['errors'])} failed (attempt {attempt + 1}/2)")
            if summary["errors"]:
                log(f"step {step}: {sorted(summary['errors'])} failed again; marked failed")
                state.data["failed"] = sorted(set(state.data["failed"]) | {step})
                state.save()
            else:
                log_round(args, state, run, summary)
                log(f"step {step}: round done in {summary['wall_s'] / 60:.1f} min")
            if args.checkpoint_format != "hf":
                shutil.rmtree(export, ignore_errors=True)
            else:
                remove_pending(state, path)
            prune(args, state)
    finally:
        servers.stop()
        if run is not None:
            run.finish()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "export":
        return cmd_export(argv[1:])
    return cmd_watch(argv)


if __name__ == "__main__":
    main()
