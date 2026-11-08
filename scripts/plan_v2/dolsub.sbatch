#!/bin/bash
#SBATCH -p main
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH -J pv2-dolsub
#SBATCH -o /data/users/shubham/ohara-ar/plan_v2/logs/%x-%j.log
set -euo pipefail
A=/data/users/shubham/ohara-ar
. $A/ohara/scripts/cluster/env_pretrain.sh
cd $A/plan_v2
nice -n 19 $PRETRAIN_VENV/bin/python -I dolmino_subsets.py --root $A/data/tokens
