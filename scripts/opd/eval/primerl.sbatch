#!/usr/bin/env bash
# Dedicated OPD HF-export watcher. Run on worker-14 only.
# sbatch scripts/opd/eval/primerl.sbatch <ohara snapshot> [extra watch.py flags]
# Protects atomic bf16 HF exports from weights/step_N in <run>/eval/pending/.
# HF queue: oldest first, cap 3 (only trimmed rounds can be dropped; full rounds wait).
# SUITE_CONFIG explicitly resumes a saved config after a scheduler-only code update.
# Set CKPT_DIR, CHECKPOINT_GLOB, STEP_PATTERN, COMPLETE_MARKER for another layout.
#SBATCH -p main
#SBATCH -w worker-14
#SBATCH -N 1
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH -J opd-primerl-eval
#SBATCH -o /data/users/shubham/ohara-ar/opd/logs/%x-%j.out
set -euo pipefail
O=/data/users/shubham/ohara-ar
C=${1:?ohara snapshot}; shift
R=${RUN_DIR:-$O/opd/primerl/runs/opd1-v5e}
extra=(--checkpoint-format "${CHECKPOINT_FORMAT:-hf}" --ckpt-dir "${CKPT_DIR:-$R/weights}" --every "${EVAL_EVERY:-10}" --keep 3 --gpus "${EVAL_GPUS:-3}"
       --checkpoint-glob "${CHECKPOINT_GLOB:-step_*}" --step-pattern "${STEP_PATTERN:-^step_([0-9]+)$}"
       --wandb shared --wandb-train-id "${WANDB_TRAIN_ID:-opd1-primerl-v5e}" --pin-tag "${PIN_TAG:-1108e}")
[[ -z ${COMPLETE_MARKER:-} ]] || extra+=(--complete-marker "$COMPLETE_MARKER")
[[ -z ${SUITE_CONFIG:-} ]] || extra+=(--resume-suite-config "$SUITE_CONFIG")
exec bash "$C/scripts/opd/eval/watch.sbatch" "$C" "$R" "${extra[@]}" "$@"
