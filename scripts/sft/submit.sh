#!/bin/bash
# Freeze a copy of the synced tree and submit an SFT prep job from it:
#   scripts/sft/submit.sh [sbatch options...] -- <script> [args...]
# Run on the login pod from $OHARA_AR/sft-prep/src.
set -euo pipefail
OHARA_AR=/data/users/shubham/ohara-ar
SNAP=$OHARA_AR/sft-prep/code/$(date -u +%Y%m%dT%H%M%S)-$$
mkdir -p $SNAP/scripts $OHARA_AR/sft-prep/logs
cp -r $OHARA_AR/sft-prep/src/scripts/sft $OHARA_AR/sft-prep/src/scripts/data $OHARA_AR/sft-prep/src/scripts/cluster $SNAP/scripts/
cp -r $OHARA_AR/sft-prep/src/ohara $SNAP/ohara
find $SNAP -name __pycache__ -prune -exec rm -rf {} +
OPTS=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do OPTS+=("$1"); shift; done
shift
sbatch "${OPTS[@]}" $SNAP/scripts/sft/sft.sbatch $SNAP "$@"
