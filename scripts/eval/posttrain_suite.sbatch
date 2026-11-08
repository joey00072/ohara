#!/bin/bash
# Post-training eval suite (scripts/eval/run_suite.py) of one checkpoint on one GB300 node:
# 4 GPUs, one engine process per GPU (data parallel over samples), code graders on the CPUs.
# Submit from the login node as shubham (pool worker-[1-16]; never worker-0/17):
#   sbatch scripts/eval/posttrain_suite.sbatch <ckpt> <base|chat> [lite|full] [extra run_suite.py args]
#   sbatch scripts/eval/posttrain_suite.sbatch $OHARA_AR/runs/mid1/ckpt/step_00012000 base lite
#   sbatch --time=12:00:00 scripts/eval/posttrain_suite.sbatch $OHARA_AR/sft/runs/s1/ckpt/step_00004000 chat full
# Env: OUT (default <run>/eval/posttrain/<step>_<mode>_<tier> for <run>/ckpt/<step>), OHARA_WORKDIR (repo copy, default
# $OHARA_AR/sft/code), OHARA_EVAL_POSTTRAIN_CACHE (default $OHARA_AR/eval_cache/posttrain;
# fill it once with `run_suite.py fetch`). A rerun with the same OUT resumes (finished
# task/setting pairs are skipped).
#
# A100 box (one 80 GB GPU per replica; 23.85B bf16 ~48 GB): no Slurm, same command, e.g.
#   OHARA_EVAL_POSTTRAIN_CACHE=/data/eval_cache/posttrain HF_HUB_OFFLINE=1 \
#   uv run python scripts/eval/run_suite.py --ckpt <dir> --mode chat --tier lite \
#       --devices cuda:0,cuda:1,cuda:2,cuda:3 --out <dir>
# (copy the cache with rsync from the cluster, or run `run_suite.py fetch` there).
#SBATCH -p main
#SBATCH --exclude=worker-0,worker-17
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH -J ohara-posttrain-eval
#SBATCH -o /data/users/shubham/ohara-ar/logs/%x-%j.out
set -euo pipefail
OHARA_AR=/data/users/shubham/ohara-ar
CKPT=${1:?usage: sbatch posttrain_suite.sbatch <ckpt> <base|chat> [lite|full] [args]}
MODE=${2:?mode: base or chat}
TIER=${3:-lite}
shift $(( $# >= 3 ? 3 : $# ))
cd "${OHARA_WORKDIR:-$OHARA_AR/sft/code}"
. scripts/cluster/env_pretrain.sh
# Compute nodes: datasets and tokenizer from the eval cache, no Hub calls.
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export OHARA_EVAL_POSTTRAIN_CACHE=${OHARA_EVAL_POSTTRAIN_CACHE:-$OHARA_AR/eval_cache/posttrain}
NGPU=$(nvidia-smi -L | wc -l)
DEVICES=$(seq -s, -f "cuda:%g" 0 $(( NGPU - 1 )))
CKPT=${CKPT%/}
OUT=${OUT:-$(dirname "$(dirname "$CKPT")")/eval/posttrain/$(basename "$CKPT")_${MODE}_${TIER}}
export OMP_NUM_THREADS=8
# Chat mode: presence_penalty 1.0 on generated tokens (ohara.serve engine default, inherited by the data-parallel
# workers), with the default sampling in posttrain/tasks.py CHAT_SAMPLING (INCIDENTS S23). Override with
# OHARA_SERVE_PRESENCE_PENALTY=0 OHARA_EVAL_CHAT_DECODE=greedy for the old greedy decode.
[ "$MODE" = chat ] && export OHARA_SERVE_PRESENCE_PENALTY=${OHARA_SERVE_PRESENCE_PENALTY:-1.0}
echo "decode: chat sampling ${OHARA_EVAL_CHAT_DECODE:-sample}, presence_penalty ${OHARA_SERVE_PRESENCE_PENALTY:-0}"
echo "[$(date -Is)] job=$SLURM_JOB_ID node=$SLURMD_NODENAME gpus=$NGPU ckpt=$CKPT mode=$MODE tier=$TIER out=$OUT args: $*"
srun --ntasks=1 "$PRETRAIN_VENV/bin/python" scripts/eval/run_suite.py --ckpt "$CKPT" --mode "$MODE" \
  --tier "$TIER" --devices "$DEVICES" --out "$OUT" --workers 64 "$@"
