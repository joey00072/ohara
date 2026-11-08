#!/bin/bash
# Base-model eval suite (scripts/eval/base_suite.py) of one checkpoint on one GB300 node:
# 4 GPUs, one engine process per GPU (data parallel), code graders on the CPUs.
# Output: $OHARA_AR/evals/<run>/<step>/{results,summary}.{json,md}. Submit from the login node as shubham:
#   sbatch scripts/eval/base_suite.sbatch $OHARA_AR/runs/mid1/ckpt/step_00023842          # lite tier
#   TIER=full sbatch --time=08:00:00 scripts/eval/base_suite.sbatch hf:joey00072/ohara-d28-a1b-stage1@pre_decay
# Extra args go to base_suite.py (e.g. --tasks gsm8k,bbh --limit 20). hf: checkpoints must be
# downloaded first (scripts/eval/fetch_model.py on a CPU job; compute nodes run offline).
# Env: TIER (lite|full, default lite), OHARA_WORKDIR (repo copy, default $OHARA_AR/evals/code),
# OHARA_EVAL_POSTTRAIN_CACHE (default $OHARA_AR/eval_cache/posttrain; fill it with
# `run_suite.py fetch`), LC=1 to also run the long-context eval (long_context_eval.py, its
# defaults or LENGTHS / STAGE_LENGTH) into <out>/long_context first. Rerunning resumes.
#SBATCH -p main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=06:00:00
#SBATCH -J ohara-base-eval
#SBATCH -o /data/users/shubham/ohara-ar/evals/_logs/%x-%j.out
set -euo pipefail
OHARA_AR=/data/users/shubham/ohara-ar
CKPT=${1:?usage: sbatch base_suite.sbatch <ckpt dir | hf:repo[@rev]> [base_suite.py args]}
shift
cd "${OHARA_WORKDIR:-$OHARA_AR/evals/code}"
. scripts/cluster/env_pretrain.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OHARA_EVAL_POSTTRAIN_CACHE=${OHARA_EVAL_POSTTRAIN_CACHE:-$OHARA_AR/eval_cache/posttrain}
NGPU=$(nvidia-smi -L | wc -l)
DEVICES=$(seq -s, -f "cuda:%g" 0 $(( NGPU - 1 )))
export OMP_NUM_THREADS=8
PY="$PRETRAIN_VENV/bin/python"
OUT=$("$PY" -c "import sys; sys.path.insert(0, 'scripts/eval'); import base_suite as b; p, r, s = b.resolve(sys.argv[1], download=False); print(b.EVALS / r / s)" "$CKPT")
mkdir -p "$OUT"
echo "[$(date -Is)] job=$SLURM_JOB_ID node=$SLURMD_NODENAME gpus=$NGPU ckpt=$CKPT tier=${TIER:-lite} out=$OUT args: $*"
if [ "${LC:-0}" = 1 ]; then
  LCKPT=$("$PY" -c "import sys; sys.path.insert(0, 'scripts/eval'); import base_suite as b; print(b.resolve(sys.argv[1], download=False)[0])" "$CKPT")
  LARGS=(--ckpt "$LCKPT" --out "$OUT/long_context" --haystack "${HAYSTACK:-$OHARA_AR/data/val.json}"
         --lengths "${LENGTHS:-4096,32768,131072}")
  [ -n "${STAGE_LENGTH:-}" ] && LARGS+=(--stage-length "$STAGE_LENGTH")
  HF_HOME=$OHARA_AR/eval_cache/hf srun --ntasks=1 "$PRETRAIN_VENV/bin/torchrun" --standalone \
    --nproc-per-node "$NGPU" scripts/eval/long_context_eval.py "${LARGS[@]}" \
    || echo "[$(date -Is)] long-context eval failed (status $?); continuing with the base suite"
fi
srun --ntasks=1 "$PY" scripts/eval/base_suite.py --ckpt "$CKPT" --tier "${TIER:-lite}" --devices "$DEVICES" \
  --workers 64 --no-download "$@"
echo "[$(date -Is)] done -> $OUT/summary.md"
