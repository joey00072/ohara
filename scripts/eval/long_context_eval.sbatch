#!/bin/bash
# Long-context eval (NIAH + RULER-style subset, scripts/eval/long_context_eval.py) of one stage-2
# checkpoint on one GB300 node: 4 ranks, each with the whole bf16 model, data parallel over samples.
# Then (BENCH=1, the default) the trainer's 7-task bench on GPU 0 (scripts/eval/bench_ckpt.py,
# <run>/eval/bench/<step>.json). Submit from the login node as shubham, after a stage:
#   sbatch scripts/eval/long_context_eval.sbatch <ckpt step dir> [extra long_context_eval.py args]
#   STAGE_LENGTH=32768 sbatch scripts/eval/long_context_eval.sbatch \
#       /data/users/shubham/ohara-ar/runs/ctx32k/ckpt/step_00002861
# Env: STAGE_LENGTH (gate lengths <= it; default all), LENGTHS (default 32768,131072,262144),
# HAYSTACK (default $OHARA_AR/data/val.json; "none" = synthetic), OUT (default
# <run>/eval/long_context/<step>), OHARA_WORKDIR (repo copy; e.g. the run's frozen code),
# BENCH (1: also the 7-task bench; 0: off), BENCH_SEQ_LEN (default 4096), LC=0 (bench only).
# RoPE scaling follows the checkpoint's trainer.json (stage 2 keeps the stage-1 RoPE: none).
#SBATCH -p main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH -J ohara-lc-eval
#SBATCH -o /data/users/shubham/ohara-ar/logs/%x-%j.out
set -euo pipefail
OHARA_AR=/data/users/shubham/ohara-ar
CKPT=${1:?usage: sbatch long_context_eval.sbatch <ckpt step dir> [args]}
shift
cd "${OHARA_WORKDIR:-$OHARA_AR/ohara}"
. scripts/cluster/env_pretrain.sh
# Compute nodes: tokenizer (Qwen/Qwen3-0.6B) from the eval cache's HF home (scripts/eval/fetch.py puts it
# there; $OHARA_AR/hf may not have it), no Hub calls.
export HF_HOME=${EVAL_HF_HOME:-$OHARA_AR/eval_cache/hf}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
NGPU=$(nvidia-smi -L | wc -l)
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-32} / NGPU ))
ARGS=(--ckpt "$CKPT" --haystack "${HAYSTACK:-$OHARA_AR/data/val.json}"
      --lengths "${LENGTHS:-32768,131072,262144}")
[ -n "${STAGE_LENGTH:-}" ] && ARGS+=(--stage-length "$STAGE_LENGTH")
[ -n "${OUT:-}" ] && ARGS+=(--out "$OUT")
echo "[$(date -Is)] job=$SLURM_JOB_ID node=$SLURMD_NODENAME gpus=$NGPU ckpt=$CKPT args: ${ARGS[*]} $*"
status=0
if [ "${LC:-1}" = 1 ]; then
  srun --ntasks=1 "$PRETRAIN_VENV/bin/torchrun" --standalone --nproc-per-node "$NGPU" \
    scripts/eval/long_context_eval.py "${ARGS[@]}" "$@" || status=$?
  echo "[$(date -Is)] long-context eval exit $status"
fi
if [ "${BENCH:-1}" = 1 ]; then
  export OHARA_EVAL_CACHE=${OHARA_EVAL_CACHE:-$OHARA_AR/eval_cache}
  BOUT=()
  [ -n "${OUT:-}" ] && BOUT=(--out "$OUT/bench.json")
  CUDA_VISIBLE_DEVICES=0 srun --ntasks=1 "$PRETRAIN_VENV/bin/python" scripts/eval/bench_ckpt.py --ckpt "$CKPT" \
    --seq-len "${BENCH_SEQ_LEN:-4096}" "${BOUT[@]}" || status=$?
  echo "[$(date -Is)] bench done (status $status)"
fi
exit $status
