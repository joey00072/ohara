#!/bin/bash
# CPU-only download + tokenize job (W4). Usage (from $OHARA_AR):
#   sbatch --export=ALL,SOURCES=dclm+fineweb_edu,PARTS=val+part-000 ohara/scripts/data/tokenize.sbatch
# SOURCES / PARTS are '+'-separated (sbatch --export splits on commas); empty = all.
# Never run two jobs on the same source at once. Resumable: just resubmit.
# Other workspaces: OHARA_AR=<ws> CODE=<repo copy> ROOT=<out> (and sbatch -o <log>); a bigger
# stage-1 sample: SAMPLE_TOKENS=28e9 PARTS=val+part-000. MAX_DOWNLOADS caps concurrent HF
# downloads per job (all jobs share one token: keep the total <= 32).
#SBATCH -p main
#SBATCH --gres=gpu:0
#SBATCH --exclude=worker-[0-7],worker-12
#SBATCH --cpus-per-task=64
#SBATCH --mem=300G
#SBATCH --time=3-00:00:00
#SBATCH -J w4-data
#SBATCH -o /data/users/shubham/ohara-ar/logs/w4-data-%j.log
set -euo pipefail
export OHARA_AR=${OHARA_AR:-/data/users/shubham/ohara-ar}
CODE=${CODE:-$OHARA_AR/ohara}
. $CODE/scripts/cluster/env_pretrain.sh
# HF_HOME points at the workspace cache; the user's token stays in ~/.cache/huggingface.
[ -f "$HOME/.cache/huggingface/token" ] && export HF_TOKEN_PATH=${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_DATASETS_OFFLINE
SCRATCH=/tmp/ohara-data-$SLURM_JOB_ID
export HF_HUB_CACHE=$SCRATCH/hub HF_XET_CACHE=$SCRATCH/xet HF_HUB_DISABLE_PROGRESS_BARS=1
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
ROOT=${ROOT:-$OHARA_AR/data/tokens}
SOURCES=${SOURCES:-} PARTS=${PARTS:-}
# Run a private copy: other agents re-sync the shared repo while this job runs.
mkdir -p $SCRATCH/code && cp $CODE/scripts/data/*.py $SCRATCH/code/
trap 'rm -rf $SCRATCH' EXIT
echo "node $(hostname) sources=${SOURCES:-all} parts=${PARTS:-all} $(date -u)"
cd $CODE
SAMPLE="${SAMPLE_TOKENS:+--sample-tokens $SAMPLE_TOKENS} ${EXTEND_TOKENS:+--extend-tokens $EXTEND_TOKENS}"
uv run python $SCRATCH/code/prepare.py run --root $ROOT --sources "${SOURCES//+/,}" --parts "${PARTS//+/,}" \
    --workers ${WORKERS:-60} --max-downloads ${MAX_DOWNLOADS:-16} --scratch $SCRATCH/work $SAMPLE
uv run python $SCRATCH/code/prepare.py status --root $ROOT ${SAMPLE_TOKENS:+--sample-tokens $SAMPLE_TOKENS}
