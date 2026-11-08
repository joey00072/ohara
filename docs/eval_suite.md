# Ohara-D28-A1B eval suite

One command per checkpoint and stage. Code: `scripts/eval/` (cluster copy `$OHARA_AR/evals/code`).
Results: `$OHARA_AR/evals/<run>/<step>/`.

## Base suite (after mid1, ctx32k, ctx256k)

```bash
# cluster, 1 node / 4 GPUs (lite tier ~ subsets of the big sets; TIER=full for everything)
sbatch scripts/eval/base_suite.sbatch $OHARA_AR/runs/mid1/ckpt/step_<N>
sbatch scripts/eval/base_suite.sbatch hf:joey00072/ohara-d28-a1b-stage1@pre_decay   # stage-1 step 29669
# anywhere
uv run python scripts/eval/base_suite.py --ckpt <step dir | export dir | hf:repo[@rev]> [--tier full]
```

Writes `results.json` / `results.md` (every metric, token counts; `tasks/`, `samples/` per task;
reruns resume) and `summary.json` / `summary.md` (headline table next to stage-1 and the published
Qwen3 base numbers in `scripts/eval/baselines/qwen3_base.json`).
`hf:` checkpoints download once (CPU job, `scripts/eval/fetch_model.py`) into `$OHARA_AR/evals/_models`.

| Task | Setting | Metric | Lite items |
|---|---|---|---|
| bench | ARC-E/C 10-shot, HellaSwag 0, PIQA 10, WinoGrande 0, BoolQ 10, MMLU-cloze 0 (the in-training bench) | acc / acc_norm | 1000 per task |
| mmlu_ll | MMLU 5-shot loglik | acc | 3000 |
| mmlu_pro | MMLU-Pro 5-shot (same category) loglik over letters | acc | 3000 |
| agieval | AGIEval-en MC (8 subsets) 0-shot | acc_norm macro | all 2546 |
| triviaqa | rc.nocontext val, 5-shot, deduped by question | EM | 2000 |
| nq | NQ-open val, 5-shot | EM | all 3610 |
| drop | 3-shot | F1 (EM too) | 2000 |
| bbh | 27 subtasks, 3-shot CoT | EM macro | 40 per subtask |
| gsm8k | 8-shot CoT | acc | 500 |
| math500, aime24/25/26 | 4-shot Minerva | acc | all (no aime24 in lite) |
| humaneval, mbpp | EvalPlus, 0-shot completion | pass@1 plus (+ base) | all / 200 |
| cruxeval | CRUXEval-O and -I, 2-shot direct | pass@1 | all 800 |

Long context (RULER-style NIAH etc.) stays with `scripts/eval/long_context_eval.*` (context thread).
The summary picks its results up from `<out>/long_context/` or `runs/<run>/eval/long_context/<step>/`;
`LC=1 sbatch base_suite.sbatch ...` runs it first on the same node.

## Post-trained suite (after SFT)

`sbatch scripts/eval/posttrain_suite.sbatch <ckpt> chat [lite|full]`: IFEval, BFCL v3, GSM8K,
MATH-500, AIME 24/25/26 (avg@k), HumanEval+, MBPP+, LiveCodeBench (>= 2025-02), MMLU, MMLU-Pro,
GPQA-Diamond, at reasoning off/medium (full adds low/high and forced thinking budgets). Every
row reports mean/P90 output and thinking tokens and the truncation rate. No SWE/agentic proxy yet.

## Data

`run_suite.py fetch --cache $OHARA_AR/eval_cache/posttrain` (CPU job, <= 4 parallel requests,
`HF_HUB_DISABLE_XET=1`). `run_suite.py dump-texts` lists every eval item for decontamination.
