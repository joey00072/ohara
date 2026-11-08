#!/bin/bash
# Quick S5b gate (coordinator, Nov 8 06:50): NIAH single + multikey at 4k/32k/64k/128k and the 7-task bench, 1 node.
#   sbatch -w worker-N gate.sbatch <ckpt dir>
#SBATCH -p main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH -J gate-s5b
#SBATCH -o /data/users/shubham/ohara-ar/evals/_logs/%x-%j.out
set -euo pipefail
O=/data/users/shubham/ohara-ar
CKPT=${1:?ckpt}
cd $O/evals/code
. scripts/cluster/env_pretrain.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OHARA_EVAL_POSTTRAIN_CACHE=$O/eval_cache/posttrain OMP_NUM_THREADS=8
NGPU=$(nvidia-smi -L | wc -l); DEVICES=$(seq -s, -f "cuda:%g" 0 $(( NGPU - 1 )))
OUT=$("$PRETRAIN_VENV/bin/python" -c "import sys; sys.path.insert(0, 'scripts/eval'); import base_suite as b; p, r, s = b.resolve(sys.argv[1], download=False); print(b.EVALS / r / s)" "$CKPT")
mkdir -p "$OUT"
echo "[$(date -Is)] gate job=$SLURM_JOB_ID ckpt=$CKPT out=$OUT"
HF_HOME=$O/eval_cache/hf srun --ntasks=1 "$PRETRAIN_VENV/bin/torchrun" --standalone --nproc-per-node "$NGPU" \
  scripts/eval/long_context_eval.py --ckpt "$CKPT" --out "$OUT/long_context" --haystack $O/data/val.json \
  --lengths 4096,32768,65536,131072 --tasks niah_single,niah_multikey
srun --ntasks=1 "$PRETRAIN_VENV/bin/python" scripts/eval/base_suite.py --ckpt "$CKPT" --tier lite --devices "$DEVICES" \
  --workers 64 --no-download --tasks bench
echo "[$(date -Is)] gate done -> $OUT"
