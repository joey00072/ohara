#!/bin/bash
# Mirror the OPD interval-eval table from the cluster to this machine (login-1: cat only).
#   bash scripts/opd/eval/pull_table.sh [run name, default opd1] [local path]
set -euo pipefail
RUN=${1:-opd1}
DEST=${2:-/mnt/HC_Volume_106662354/home/joey/scratch/opd/eval_table.md}
mkdir -p "$(dirname "$DEST")"
KUBECONFIG=$HOME/.kube/voltagepark-ord1-gb300.yaml kubectl exec -n slurm login-1 -c sshd -- su - shubham -c \
  "cat /data/users/shubham/ohara-ar/opd/runs/$RUN/eval_table.md" < /dev/null > "$DEST.tmp" && mv "$DEST.tmp" "$DEST"
echo "$DEST"
