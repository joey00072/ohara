#!/bin/bash
#SBATCH -p main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=00:45:00
#SBATCH -J eval-diag-decode
#SBATCH -o /data/users/shubham/ohara-ar/evals/_logs/%x-%j.out
cd /data/users/shubham/ohara-ar/evals/code
. scripts/cluster/env_pretrain.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$PRETRAIN_VENV/bin/python" scripts/eval/_diag_decode.py
