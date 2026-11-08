#!/bin/bash
#SBATCH -p main
#SBATCH --gres=gpu:0
#SBATCH -c 2
#SBATCH --mem=2G
#SBATCH --time=0:30:00
#SBATCH -J pv2-probe-clean
#SBATCH -o /data/users/shubham/ohara-ar/plan_v2/logs/%x-%j.log
# Delete a probe's final full save (optimizer state, ~211 GB) once its weights milestone is complete.
#   sbatch cleanup_final.sbatch <run dir> <weights step dir name> <final step dir name>
set -euo pipefail
R=$1; W=$R/ckpt/$2; F=$R/ckpt/$3
test -f $W/.metadata && test -f $W/trainer.json || { echo "weights milestone $W incomplete: keeping $F"; exit 1; }
grep -q '"kind": "weights"' $W/trainer.json || { echo "$W is not a weights checkpoint"; exit 1; }
[ -d $F ] && { du -sh $F; rm -rf $F; echo "deleted $F"; } || echo "no $F"
