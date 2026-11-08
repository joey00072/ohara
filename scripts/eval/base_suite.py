"""Base-model eval suite for one checkpoint -> ``$OHARA_AR/evals/<run>/<step>/`` (JSON + markdown).

    # a training step dir (DCP), an exported folder, or an HF repo (downloaded to evals/_models once)
    uv run python scripts/eval/base_suite.py --ckpt $OHARA_AR/runs/mid1/ckpt/step_00012345
    uv run python scripts/eval/base_suite.py --ckpt hf:joey00072/ohara-d28-a1b-stage1@pre_decay
    # rebuild only the summary (e.g. after a baseline finished)
    uv run python scripts/eval/base_suite.py --ckpt <same> --summary-only

On the cluster: ``sbatch scripts/eval/base_suite.sbatch <ckpt>`` (1 node, 4 GPUs).

Tasks (few-shot, no chat template, greedy; ``scripts/eval/posttrain/`` has prompts and graders):
``bench`` (the in-training 7 tasks: ARC-E/C, HellaSwag, PIQA, WinoGrande, BoolQ, MMLU-cloze),
``mmlu_ll`` (MMLU 5-shot), ``mmlu_pro`` (5-shot), ``agieval`` (English MC, 0-shot) by log-likelihood;
``triviaqa`` (5-shot), ``nq`` (5-shot), ``drop`` (3-shot), ``bbh`` (3-shot CoT), ``gsm8k`` (8-shot CoT),
``math500`` / ``aime24-26`` (4-shot Minerva), ``humaneval`` / ``mbpp`` (EvalPlus, 0-shot),
``cruxeval`` (-O and -I, 2-shot) generated. ``lite`` subsamples the big sets (seeded, fixed);
``full`` runs everything. Long context (RULER-style NIAH) is ``long_context_eval.py``'s job: its
results are picked up from ``<out>/long_context/`` or ``<run>/eval/long_context/<step>/``.

Writes ``results.json`` / ``results.md`` (every task, metric and token count; ``tasks/`` and
``samples/`` per task; a rerun resumes) and ``summary.json`` / ``summary.md``: the headline
numbers next to the comparison checkpoints (``--compare``, default: stage-1 pre-decay and final
when they exist under the evals root) and the published Qwen3 base numbers in
``scripts/eval/baselines/qwen3_base.json`` (baselines are not reproduced; ``--engine hf`` can run a
transformers model through the same suite if ever needed).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != HERE] + [str(HERE)]  # never shadow HF `evaluate`
sys.path.insert(0, str(HERE.parents[1]))

import fetch_model  # noqa: E402

OHARA_AR = Path(os.environ.get("OHARA_AR", "/data/users/shubham/ohara-ar"))
EVALS = OHARA_AR / "evals"
BASELINES = HERE / "baselines" / "qwen3_base.json"
# Comparison runs looked up under the evals root (newest step dir of each that has results).
DEFAULT_COMPARE = ("stage1/step_00029669", "stage1/step_00042385")
REFERENCE_MODELS = ("Qwen3-4B-Base", "Qwen3-8B-Base")

# Summary rows: (label, task, metric). ``evalplus`` is derived (mean of HumanEval/MBPP base and plus).
ROWS = [
    ("ARC-Easy (10-shot, acc_norm)", "bench", "arc_easy_10shot/acc_norm"),
    ("ARC-Challenge (10-shot, acc_norm)", "bench", "arc_challenge_10shot/acc_norm"),
    ("HellaSwag (0-shot, acc_norm)", "bench", "hellaswag_0shot/acc_norm"),
    ("PIQA (10-shot, acc_norm)", "bench", "piqa_10shot/acc_norm"),
    ("WinoGrande (0-shot, acc)", "bench", "winogrande_0shot/acc"),
    ("BoolQ (10-shot, acc)", "bench", "boolq_10shot/acc"),
    ("MMLU-cloze (0-shot, acc_norm)", "bench", "mmlu_cloze_0shot/acc_norm"),
    ("7-task bench (preferred)", "bench", "macro/preferred"),
    ("MMLU (5-shot)", "mmlu_ll", "acc"),
    ("MMLU-Pro (5-shot, loglik)", "mmlu_pro", "acc"),
    ("AGIEval-en (0-shot, acc_norm macro)", "agieval", "acc_norm_macro"),
    ("TriviaQA (5-shot, EM)", "triviaqa", "exact_match"),
    ("NQ-open (5-shot, EM)", "nq", "exact_match"),
    ("DROP (3-shot, F1)", "drop", "f1"),
    ("BBH (3-shot CoT, EM macro)", "bbh", "exact_match"),
    ("GSM8K (8-shot CoT)", "gsm8k", "acc"),
    ("MATH-500 (4-shot Minerva)", "math500", "acc"),
    ("AIME 2025 (4-shot, avg)", "aime25", None),
    ("AIME 2026 (4-shot, avg)", "aime26", None),
    ("HumanEval+ (0-shot, pass@1)", "humaneval", "pass@1_plus"),
    ("HumanEval (0-shot, pass@1)", "humaneval", "pass@1_base"),
    ("MBPP+ (0-shot, pass@1)", "mbpp", "pass@1_plus"),
    ("MBPP (0-shot, pass@1)", "mbpp", "pass@1_base"),
    ("EvalPlus avg (HE, HE+, MBPP, MBPP+)", "evalplus", "avg"),
    ("CRUXEval-O (2-shot)", "cruxeval", "pass@1_output"),
    ("CRUXEval-I (2-shot)", "cruxeval", "pass@1_input"),
]


# -- checkpoint -> (local path, run, step) ------------------------------------------------------


def readme_step(path):
    """``| step | 29669 |`` from an exported folder's README (the HF repos carry it)."""
    readme = Path(path) / "README.md"
    if readme.exists():
        match = re.search(r"^\|\s*step\s*\|\s*(\d+)\s*\|", readme.read_text(errors="replace"), re.M)
        if match:
            return int(match.group(1))
    return None


def run_name_for_repo(repo):
    """``joey00072/ohara-d28-a1b-mid1`` -> ``mid1``; ``Qwen/Qwen3-4B-Base`` -> ``qwen3-4b-base``."""
    name = repo.split("/", 1)[1]
    match = re.fullmatch(r"ohara-d\d+-a\d+b-(.+)", name)
    return match.group(1) if match else name.lower()


def resolve(ckpt, *, models_root=None, download=True, log=print):
    """(local checkpoint path, run name, step name)."""
    if ckpt.startswith("hf:"):
        repo, revision = fetch_model.parse_spec(ckpt)
        root = models_root or fetch_model.DEFAULT_ROOT
        path = fetch_model.local_dir(ckpt, root)
        if not (path / "COMPLETE").exists():
            if not download:
                raise FileNotFoundError(f"{path} is not downloaded (run fetch_model.py {repo}@{revision})")
            fetch_model.fetch(ckpt, root, workers=4, token=os.environ.get("HF_TOKEN"), log=log)
        step = readme_step(path)
        return path, run_name_for_repo(repo), f"step_{step:08d}" if step is not None else revision
    path = Path(ckpt).resolve()
    match = re.search(r"step[_-]?0*(\d+)", path.name)
    if match and path.parent.name == "ckpt":
        return path, path.parent.parent.name, f"step_{int(match.group(1)):08d}"
    step = readme_step(path)
    if match:
        step = int(match.group(1))
    return path, path.name, f"step_{step:08d}" if step is not None else "export"


# -- summary ------------------------------------------------------------------------------------


def headline_metrics(results):
    """``{(task, metric): value}`` from a results.json (base variants only), plus derived rows."""
    out = {}
    for r in results.get("tasks", {}).values():
        if "error" in r or r.get("variant") not in ("base", "loglik"):
            continue
        for metric, value in r["metrics"].items():
            if isinstance(value, (int, float)):
                out[(r["task"], metric)] = float(value)
        out[(r["task"], None)] = float(r["metrics"][r["headline"]])
    parts = [out.get(k) for k in (("humaneval", "pass@1_base"), ("humaneval", "pass@1_plus"),
                                  ("mbpp", "pass@1_base"), ("mbpp", "pass@1_plus"))]
    if all(p is not None for p in parts):
        out[("evalplus", "avg")] = sum(parts) / 4
    return out


def long_context_metrics(out, run, step):
    """``{label: accuracy}`` from long_context_eval.py's results.json, if any was run for this step."""
    for path in (Path(out) / "long_context" / "results.json", OHARA_AR / "runs" / run / "eval" / "long_context" / step / "results.json"):
        if path.exists():
            summary = json.loads(path.read_text())["summary"]
            rows = {}
            for task, by_length in summary.get("accuracy", {}).items():
                for length, cell in sorted(by_length.items(), key=lambda kv: int(kv[0])):
                    rows[f"{task} @ {int(length) // 1024}k"] = cell["accuracy"]
            return rows, str(path), summary.get("gate_pass")
    return {}, None, None


def find_compare(root, spec, exclude):
    """A comparison results.json: ``<root>/<run>/<step>`` or the newest step dir of ``<root>/<run>``."""
    path = Path(spec) if Path(spec).is_absolute() else Path(root) / spec
    if (path / "results.json").exists():
        candidates = [path]
    elif path.is_dir():
        candidates = sorted((p for p in path.iterdir() if (p / "results.json").exists()), key=lambda p: p.name)[-1:]
    else:
        candidates = []
    return [p for p in candidates if p.resolve() != Path(exclude).resolve()]


def summarize(out, run, step, *, root=EVALS, compare=DEFAULT_COMPARE, baselines=BASELINES):
    out = Path(out)
    results = json.loads((out / "results.json").read_text())
    ours = headline_metrics(results)
    columns = []  # (name, metrics)
    for spec in compare:
        for path in find_compare(root, spec, out):
            columns.append((f"{path.parent.name}/{path.name}", headline_metrics(json.loads((path / "results.json").read_text()))))
    reference = json.loads(Path(baselines).read_text()) if baselines and Path(baselines).exists() else {"rows": []}
    ref = {(r["task"], r["metric"]): r for r in reference["rows"]}
    table, rows_json = [], []
    for label, task, metric in ROWS:
        value = ours.get((task, metric))
        others = [c.get((task, metric)) for _, c in columns]
        if value is None and all(o is None for o in others):
            continue
        r = ref.get((task, metric))
        refs = [r.get(m) if r else None for m in REFERENCE_MODELS]
        rows_json.append({"label": label, "task": task, "metric": metric, "value": value,
                          "compare": {n: o for (n, _), o in zip(columns, others)},
                          "reference": dict(zip(REFERENCE_MODELS, refs)) if r else None,
                          "reference_setting": r["setting"] if r else None,
                          "reference_source": r["source"] if r else None})
        cells = [_pct(value)] + [_pct(o) for o in others] + [_ref(v) for v in refs]
        table.append(f"| {label} | " + " | ".join(cells) + f" | {_note(r)} |")
    efficiency = [(r["task"], r.get("efficiency", {})) for r in results.get("tasks", {}).values()
                  if "error" not in r and r.get("efficiency", {}).get("mean_output_tokens")]
    errors = {k: r["error"].strip().splitlines()[-1][:160] for k, r in results.get("tasks", {}).items() if "error" in r}
    lc, lc_path, lc_gate = long_context_metrics(out, run, step)
    summary = {"run": run, "step": step, "checkpoint": results.get("checkpoint"), "tier": results.get("tier"),
               "engine": results.get("engine"), "rows": rows_json, "long_context": lc, "long_context_source": lc_path,
               "long_context_gate": lc_gate, "errors": errors, "compare": [n for n, _ in columns],
               "reference_doc": reference.get("_doc"), "reference_sources": reference.get("sources")}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    head = [f"# Base suite: {run} / {step}", "",
            f"Checkpoint `{results.get('checkpoint')}`, tier `{results.get('tier')}`, engine `{results.get('engine')}`, "
            f"wall {results.get('wall_seconds', 0) / 60:.0f} min. Scores in %. Full per-task metrics: `results.md`.", "",
            "Reference columns (`ref:`) are published or earlier lm-eval numbers with different settings "
            "(last column); they orient, they do not resolve close calls. Columns without `ref:` ran this exact suite.", "",
            "| Benchmark | **" + run + "/" + step + "** | " + " | ".join(n for n, _ in columns)
            + (" | " if columns else "") + " | ".join(f"ref: {m}" for m in REFERENCE_MODELS) + " | Reference setting |",
            "|---|" + "---:|" * (1 + len(columns) + len(REFERENCE_MODELS)) + "---|"]
    lines = head + table
    if efficiency:
        lines += ["", "Generated tokens per answer (token efficiency)", "", "| Task | Mean | P90 | Truncated % |",
                  "|---|---:|---:|---:|"]
        lines += [f"| {t} | {e['mean_output_tokens']:.0f} | {e.get('p90_output_tokens', 0):.0f} | "
                  f"{100 * e.get('truncated_frac', 0):.1f} |" for t, e in efficiency]
    if lc:
        lines += ["", f"Long context (`{lc_path}`; gate {'PASS' if lc_gate else 'FAIL' if lc_gate is not None else '-'})",
                  "", "| Task @ length | Accuracy |", "|---|---:|"]
        lines += [f"| {k} | {_pct(v)} |" for k, v in lc.items()]
    else:
        lines += ["", "Long context: not run for this step (`scripts/eval/long_context_eval.sbatch`)."]
    if errors:
        lines += ["", "Errors", ""] + [f"- `{k}`: {v}" for k, v in errors.items()]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    return summary


def _pct(value):
    return "-" if value is None else f"{100 * value:.1f}"


def _ref(value):
    return "-" if value is None else f"{value:.1f}"


def _note(r):
    return f"{r['setting']} [{r['source']}]" if r else ""


# -- main -----------------------------------------------------------------------------------------


def _list(value):
    return [v.strip() for v in value.split(",") if v.strip()] if value else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("--ckpt", required=True, help="step dir, exported folder, or hf:<repo>[@<revision>]")
    parser.add_argument("--run", help="run name (default: from the path or repo)")
    parser.add_argument("--step", help="step name (default: step_<N> from the path or README)")
    parser.add_argument("--tier", default="lite", choices=("lite", "full"))
    parser.add_argument("--tasks", help="comma list (default: the whole base suite)")
    parser.add_argument("--root", default=str(EVALS), help="evals root; output <root>/<run>/<step>")
    parser.add_argument("--out", help="output dir (overrides --root/<run>/<step>)")
    parser.add_argument("--devices", help="comma list (default: every visible GPU, else cpu)")
    parser.add_argument("--engine", default="auto", choices=("auto", "serve", "fallback", "hf", "echo"))
    parser.add_argument("--max-batch", type=int, default=64)
    parser.add_argument("--max-seq-len", type=int, default=12288, help="engine context (base prompts are < 8k)")
    parser.add_argument("--workers", type=int, help="code sandbox processes (default: CPUs - 1, <= 32)")
    parser.add_argument("--cache", help="eval data cache (default $OHARA_EVAL_POSTTRAIN_CACHE or $OHARA_AR/eval_cache/posttrain)")
    parser.add_argument("--models-root", default=str(fetch_model.DEFAULT_ROOT), help="hf: download folder")
    parser.add_argument("--no-download", action="store_true", help="fail if an hf: checkpoint is not local")
    parser.add_argument("--compare", help=f"comma list of <run>[/<step>] under --root (default {','.join(DEFAULT_COMPARE)})")
    parser.add_argument("--limit", type=int, help="debug: at most this many items per task")
    parser.add_argument("--max-new-tokens", type=int, help="debug: cap every generation")
    parser.add_argument("--overwrite", action="store_true", help="rerun tasks already in the output dir")
    parser.add_argument("--summary-only", action="store_true", help="only rebuild summary.{json,md}")
    parser.add_argument("--redo", help="comma list of tasks whose saved results are discarded and rerun")
    args = parser.parse_args(argv)

    path, run, step = resolve(args.ckpt, models_root=args.models_root, download=not args.no_download)
    run, step = args.run or run, args.step or step
    out = Path(args.out) if args.out else Path(args.root) / run / step
    out.mkdir(parents=True, exist_ok=True)
    compare = (_list(args.compare) or []) if args.compare is not None else list(DEFAULT_COMPARE)
    print(f"[base_suite] {args.ckpt} -> {path} (run {run}, {step}) -> {out}", flush=True)
    for task in _list(args.redo) or []:
        for stale in list((out / "tasks").glob(f"{task}__*.json")) + list((out / "samples").glob(f"{task}__*.jsonl")):
            stale.rename(stale.with_name(stale.name + ".discarded"))
            print(f"[base_suite] --redo: {stale.name} -> .discarded", flush=True)
    if not args.summary_only:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        import torch

        from posttrain import data
        from posttrain.runner import run_suite
        from posttrain.sandbox import default_workers

        devices = _list(args.devices) or ([f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"])
        run_suite(ckpt=str(path), mode="base", tier=args.tier, out=out, cache=args.cache or str(data.default_cache()),
                  tasks=_list(args.tasks), devices=devices, engine=args.engine, max_batch=args.max_batch,
                  max_seq_len=args.max_seq_len, workers=args.workers or default_workers(), limit=args.limit,
                  max_new_tokens=args.max_new_tokens, overwrite=args.overwrite)
        meta = out / "results.json"
        results = json.loads(meta.read_text())
        results |= {"run": run, "step_name": step, "source": args.ckpt}
        meta.write_text(json.dumps(results, indent=1) + "\n")
    summarize(out, run, step, root=args.root, compare=compare)
    print(f"[base_suite] wrote {out / 'summary.md'}", flush=True)
    print((out / "summary.md").read_text(), flush=True)


if __name__ == "__main__":
    main()
    # Results are written. Exit hard: a GPU engine's background threads / compile pools in the
    # worker processes can keep the interpreter alive after the work is done (job 4611 hung at exit).
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
