#!/bin/bash
#SBATCH -p main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH -J eval-fetch-models
#SBATCH -o /data/users/shubham/ohara-ar/evals/_logs/%x-%j.out
set -euo pipefail
cd /data/users/shubham/ohara-ar/evals/code
. scripts/cluster/env_pretrain.sh
export HF_TOKEN=$(cat $OHARA_AR/secrets/hf_token)
export HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=1
"$PRETRAIN_VENV/bin/python" scripts/eval/fetch_model.py --workers 2 Qwen/Qwen3-0.6B-Base \
  joey00072/ohara-d28-a1b-stage1@pre_decay Qwen/Qwen3-4B-Base Qwen/Qwen3-8B-Base
