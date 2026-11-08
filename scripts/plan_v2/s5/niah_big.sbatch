#!/bin/bash
# Larger paired NIAH-single check (coordinator, Nov 8 ~08:00): 4k n=198 (18 repeats x 11 depths) and 32k n=99
# (9 repeats), S4a final and S5b final, same seed.
#SBATCH -p main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH -J niah-big
#SBATCH -o /data/users/shubham/ohara-ar/evals/_logs/%x-%j.out
set -euo pipefail
O=/data/users/shubham/ohara-ar
cd $O/evals/code
. scripts/cluster/env_pretrain.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8
for spec in s4a:runs/s4a/ckpt/step_00001589 s5b:runs/s5b/ckpt/step_00000238; do
  name=${spec%%:*}; ckpt=$O/${spec#*:}
  for lr in 4096:18 32768:9; do
    len=${lr%%:*}; rep=${lr#*:}
    echo "[$(date -Is)] $name length $len depth-repeats $rep"
    HF_HOME=$O/eval_cache/hf srun --ntasks=1 "$PRETRAIN_VENV/bin/torchrun" --standalone --nproc-per-node 4 \
      scripts/eval/long_context_eval.py --ckpt "$ckpt" --out "$O/evals/niah_big/$name/$len" --haystack $O/data/val.json \
      --lengths $len --tasks niah_single --depth-repeats $rep
  done
done
echo "[$(date -Is)] done"
