#!/bin/bash
# Download OPD teacher checkpoints into $OHARA_AR/hf (CPU job, <= 8 parallel requests: HF 429 rule, INCIDENTS I60).
#   sbatch scripts/opd/fetch_teachers.sbatch Qwen/Qwen3-1.7B Qwen/Qwen3.8-27B ...
#SBATCH -p main
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH -J opd-fetch
#SBATCH -o /data/users/shubham/ohara-ar/opd/logs/%x-%j.out
set -euo pipefail
OHARA_AR=/data/users/shubham/ohara-ar
export HF_HOME=$OHARA_AR/hf HF_HUB_DISABLE_PROGRESS_BARS=1 HF_XET_NUM_CONCURRENT_RANGE_GETS=4 HF_XET_HIGH_PERFORMANCE=0
HF_TOKEN="$(cat $OHARA_AR/secrets/hf_token)"; export HF_TOKEN
for repo in "$@"; do
  echo "== $repo $(date -u)"
  $OHARA_AR/venv-pretrain/bin/hf download "$repo" --max-workers 8 --exclude "*.pth" --exclude "original/*" >/dev/null
  du -sh "$HF_HOME/hub/models--${repo//\//--}"
done
echo "done $(date -u)"
