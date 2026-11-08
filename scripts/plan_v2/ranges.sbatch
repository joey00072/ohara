#!/bin/bash
#SBATCH -p main
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH -J pv2-ranges
#SBATCH -o /data/users/shubham/ohara-ar/plan_v2/logs/%x-%j.log
set -euo pipefail
A=/data/users/shubham/ohara-ar
. $A/ohara/scripts/cluster/env_pretrain.sh
cd $A/plan_v2
nice -n 19 $PRETRAIN_VENV/bin/python -I data_ranges.py --root $A/data/tokens --trainer $A/runs/stage1/ckpt/step_00029669/trainer.json --margin 0.2 --min-margin-files 4 --out ranges_m20.json
