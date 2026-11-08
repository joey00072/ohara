#!/bin/bash
# Stage-2 data prep (CPU only). Runs a private copy of the prep code made at submit time
# ($OHARA_AR/ctx-prep/code: scripts/data/*.py + prepare_long.py), so re-syncs of the shared tree
# never change a running job. First argument picks the script:
#   sbatch [-w worker-N] scripts/long_context/prepare_long.sbatch tokens run --sources longmino_32k --parts part-000
#   sbatch ... prepare_long.sbatch long raw --source arxiv --out arxiv_long --max-tokens-total 5e9
#   sbatch ... prepare_long.sbatch long agent --repo nvidia/Open-SWE-Traces --out agent_swe ...
# --root (and --scratch for downloads) are added. Default resources are the side-job limits for a node
# that runs training (Slurm gives 880 GB, the trainer takes 860 GB): 8 cores, 16 GB, niced. On idle
# nodes override them on the sbatch line (-c 64 --mem 200G) and pass --workers to match.
#SBATCH -p main
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH -J ctx-data
#SBATCH -o /data/users/shubham/ohara-ar/ctx-prep/logs/%x-%j.log
set -euo pipefail
OHARA_AR=/data/users/shubham/ohara-ar
. $OHARA_AR/ohara/scripts/cluster/env_pretrain.sh
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_DATASETS_OFFLINE
HF_TOKEN="$(cat $OHARA_AR/secrets/hf_token)"; export HF_TOKEN
SCRATCH=/tmp/ohara-ctx-$SLURM_JOB_ID
export HF_HUB_CACHE=$SCRATCH/hub HF_XET_CACHE=$SCRATCH/xet HF_HUB_DISABLE_PROGRESS_BARS=1
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
trap 'rm -rf $SCRATCH' EXIT
mkdir -p $SCRATCH/work
KIND=$1; shift
case $KIND in
  tokens) SCRIPT=prepare.py ;;
  long) SCRIPT=prepare_long.py ;;
  *) echo "first argument: tokens | long"; exit 2 ;;
esac
EXTRA=(--root $OHARA_AR/data/tokens)
case " $* " in *" run "*|*" raw "*|*" agent "*) EXTRA+=(--scratch $SCRATCH/work) ;; esac
echo "node $(hostname) cpus ${SLURM_CPUS_PER_TASK:-?} $SCRIPT $* $(date -u)"
exec nice -n 19 ionice -c 3 $PRETRAIN_VENV/bin/python -I $OHARA_AR/ctx-prep/code/$SCRIPT "$@" "${EXTRA[@]}"
