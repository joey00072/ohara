#!/bin/bash
#SBATCH -p main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH -J eval-fetch-data
#SBATCH -o /data/users/shubham/ohara-ar/evals/_logs/%x-%j.out
set -euo pipefail
cd /data/users/shubham/ohara-ar/evals/code
. scripts/cluster/env_pretrain.sh
export HF_TOKEN=$(cat $OHARA_AR/secrets/hf_token) HF_HUB_DISABLE_XET=1
"$PRETRAIN_VENV/bin/python" scripts/eval/run_suite.py fetch --cache $OHARA_AR/eval_cache/posttrain --repos mandarjoshi/trivia_qa,google-research-datasets/nq_open,EleutherAI/drop,SaylorTwift/bbh,openeval/BIG-Bench-Hard-cot-prompts,TIGER-Lab/MMLU-Pro,hails/agieval-lsat-ar,hails/agieval-lsat-lr,hails/agieval-lsat-rc,hails/agieval-logiqa-en,hails/agieval-sat-math,hails/agieval-sat-en,hails/agieval-sat-en-without-passage,hails/agieval-aqua-rat,cruxeval-org/cruxeval
