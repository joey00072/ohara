#!/bin/bash
# Measurement sweep on one node: each arg is "nproc|measure.py args".
#   sbatch --gres=gpu:2 -w worker-16 -J w10-sweep scripts/cluster/run1gpu_pretrain.sbatch \
#       bash scripts/long_context/sweep.sh "1|--length 32768" "2|--length 131072"
set -uo pipefail
cd /data/users/shubham/ohara-ar/ohara
. scripts/cluster/env_pretrain.sh
for spec in "$@"; do
  n=${spec%%|*}; a=${spec#*|}
  echo "=== nproc=$n $a"
  "$PRETRAIN_VENV/bin/torchrun" --standalone --nproc-per-node "$n" scripts/long_context/measure.py $a 2>&1 | grep -v -i -E "warn|exe_args"
done
