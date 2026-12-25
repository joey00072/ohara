#!/bin/bash
# CPU-only 13-gram decontamination scan + report (W23). Usage (from $OHARA_AR):
#   sbatch --nodelist=worker-16 ohara/scripts/data/decontam.sbatch          # scan + report
#   sbatch --export=ALL,STEP=exclude ohara/scripts/data/decontam.sbatch     # removal list (exclude.json)
# Needs ../data/decontam/eval_ngrams.npz (decontam.py evals, login node). Resumable.
#SBATCH -p main
#SBATCH --gres=gpu:0
#SBATCH --exclude=worker-[0-7],worker-12
#SBATCH --cpus-per-task=48
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --nice=1000
#SBATCH -J w23-decontam
#SBATCH -o /data/users/shubham/ohara-ar/logs/w23-decontam-%j.log
set -euo pipefail
OHARA_AR=/data/users/shubham/ohara-ar
. $OHARA_AR/ohara/scripts/cluster/env_pretrain.sh
export OMP_NUM_THREADS=1
ROOT=${ROOT:-$OHARA_AR/data/tokens} OUT=${OUT:-$OHARA_AR/data/decontam}
SCRATCH=/tmp/ohara-decontam-$SLURM_JOB_ID
mkdir -p $SCRATCH && cp $OHARA_AR/ohara/scripts/data/*.py $SCRATCH/ && trap 'rm -rf $SCRATCH' EXIT
cd $OHARA_AR/ohara
echo "node $(hostname) step=${STEP:-scan} $(date -u)"
if [ "${STEP:-scan}" = scan ]; then
  uv run python $SCRATCH/decontam.py scan --root $ROOT --out $OUT --workers ${WORKERS:-46}
  uv run python $SCRATCH/decontam.py report --root $ROOT --out $OUT
else
  uv run python $SCRATCH/decontam.py exclude --root $ROOT --out $OUT --workers ${WORKERS:-32} ${EXTRA:-}
fi
echo "done $(date -u)"
