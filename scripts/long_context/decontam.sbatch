#!/bin/bash
# 13-gram decontamination of the stage-2 sources (scripts/data/decontam.py), CPU only, niced. Runs the
# ctx-prep copy of the code ($OHARA_AR/ctx-prep/code). Output: $OHARA_AR/data/decontam-ctx.
#   sbatch --export=ALL,STEP=evals   scripts/long_context/decontam.sbatch     # eval n-grams (needs the Hub)
#   sbatch --export=ALL,STEP=scan    scripts/long_context/decontam.sbatch     # resumable
#   sbatch --export=ALL,STEP=exclude scripts/long_context/decontam.sbatch     # report + exclude-ctx-new.json
# Default resources fit next to a training job (8 cores, 16 GB); on an idle node pass -c/--mem and WORKERS.
#SBATCH -p main
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=6:00:00
#SBATCH -J ctx-decon
#SBATCH -o /data/users/shubham/ohara-ar/ctx-prep/logs/%x-%j.log
set -euo pipefail
OHARA_AR=/data/users/shubham/ohara-ar
. $OHARA_AR/ohara/scripts/cluster/env_pretrain.sh
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
SOURCES=${SOURCES:-agent_swe,agent_swe_x,arxiv_long,books_long,math_long,synth_32k,synth_256k,longmino_32k,longmino_128k,longmino_256k,stack_edu_dedup}
D="$PRETRAIN_VENV/bin/python -I $OHARA_AR/ctx-prep/code/decontam.py"
A=(--root $OHARA_AR/data/tokens --out $OHARA_AR/data/decontam-ctx)
W=${WORKERS:-7}
echo "node $(hostname) step=${STEP:-scan} sources=$SOURCES $(date -u)"
case ${STEP:-scan} in
  evals)
    unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE
    HF_TOKEN="$(cat $OHARA_AR/secrets/hf_token)"; export HF_TOKEN
    export HF_DATASETS_CACHE=/tmp/ohara-decon-$SLURM_JOB_ID; trap 'rm -rf $HF_DATASETS_CACHE' EXIT
    nice -n 19 $D evals "${A[@]}" ;;
  scan) nice -n 19 ionice -c 3 $D scan "${A[@]}" --sources $SOURCES --parts part-000 --workers $W ;;
  exclude)
    nice -n 19 ionice -c 3 $D report "${A[@]}" --sources $SOURCES --parts part-000
    nice -n 19 ionice -c 3 $D exclude "${A[@]}" --sources $SOURCES --parts part-000 --workers $W \
        --name exclude-ctx-new.json
    mkdir -p $OHARA_AR/data/decontam
    cp $OHARA_AR/data/decontam-ctx/exclude-ctx-new.json $OHARA_AR/data/decontam/exclude-ctx-new.json ;;
  *) echo "STEP: evals | scan | exclude"; exit 2 ;;
esac
echo "done $(date -u)"
