#!/bin/bash
# Download an HF export (repo@revision) into a local dir for the vLLM student engine (CPU job).
#   sbatch scripts/opd/fetch_export.sbatch joey00072/ohara-d28-a1b-sft sft2-step-000834 $OHARA_AR/opd/exports/ohara-d28-a1b-sft2
#SBATCH -p main
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH -J opd-export
#SBATCH -o /data/users/shubham/ohara-ar/opd/logs/%x-%j.out
set -euo pipefail
OHARA_AR=/data/users/shubham/ohara-ar
export HF_HOME=$OHARA_AR/hf HF_HUB_DISABLE_PROGRESS_BARS=1 HF_XET_NUM_CONCURRENT_RANGE_GETS=4 HF_XET_HIGH_PERFORMANCE=0
HF_TOKEN="$(cat $OHARA_AR/secrets/hf_token)"; export HF_TOKEN
mkdir -p "$3"
$OHARA_AR/venv-pretrain/bin/hf download "$1" --revision "$2" --local-dir "$3" --max-workers 8 >/dev/null
du -sh "$3"; ls "$3" | head -20; echo "done $(date -u)"
