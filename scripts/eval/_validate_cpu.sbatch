#!/bin/bash
# CPU-only validation of the base suite while mid1 runs (no GPU): real data, real graders.
#SBATCH -p main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=10:00:00
#SBATCH -J eval-validate-cpu
#SBATCH -o /data/users/shubham/ohara-ar/evals/_logs/%x-%j.out
set -uo pipefail
cd /data/users/shubham/ohara-ar/evals/code
. scripts/cluster/env_pretrain.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8
export OHARA_EVAL_POSTTRAIN_CACHE=$OHARA_AR/eval_cache/posttrain
PY="$PRETRAIN_VENV/bin/python"
V=$OHARA_AR/evals/_validate
echo "[$(date -Is)] 1. echo engine, full tier, every base task (loaders, prompts, graders on all items)"
$PY scripts/eval/base_suite.py --ckpt $OHARA_AR/evals/_models/Qwen__Qwen3-0.6B-Base@main --engine echo --devices cpu \
  --tier full --workers 6 --out $V/echo_full --compare "" --overwrite
echo "[$(date -Is)] 2. Qwen3-0.6B-Base on CPU (transformers engine), lite tier, 8 items per task"
$PY scripts/eval/base_suite.py --ckpt hf:Qwen/Qwen3-0.6B-Base --no-download --engine hf --devices cpu \
  --tier lite --limit 8 --max-batch 16 --workers 6 --out $V/qwen3-0.6b-base_cpu_limit8 --compare ""
echo "[$(date -Is)] 3. dump-texts (decontamination list incl. the new tasks)"
$PY scripts/eval/run_suite.py dump-texts --cache $OHARA_EVAL_POSTTRAIN_CACHE --out $V/eval_texts_base.jsonl
echo "[$(date -Is)] done"
