#!/bin/bash
#SBATCH -p main
#SBATCH -w worker-17
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH -J eval-summaries
#SBATCH -o /data/users/shubham/ohara-ar/evals/_logs/%x-%j.out
cd /data/users/shubham/ohara-ar/evals/code
. scripts/cluster/env_pretrain.sh
export HF_HUB_OFFLINE=1
O=/data/users/shubham/ohara-ar
for c in $O/runs/mid1/ckpt/step_00014128 hf:joey00072/ohara-d28-a1b-stage1@main hf:joey00072/ohara-d28-a1b-stage1@pre_decay; do
  "$PRETRAIN_VENV/bin/python" scripts/eval/base_suite.py --ckpt $c --no-download --summary-only > /dev/null && echo "ok $c"
done
