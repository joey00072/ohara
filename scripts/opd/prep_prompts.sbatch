#!/bin/bash
# OPD prompt pools (scripts/opd/prep_prompts.py), CPU only. Submit from a code snapshot (repo root; needs
# ohara/, scripts/sft, scripts/data, scripts/cluster), e.g. $OHARA_AR/opd/code_prompts:
#   G=$(sbatch --parsable --array=0-6%4 scripts/opd/prep_prompts.sbatch gen)
#   sbatch --dependency=afterok:$G scripts/opd/prep_prompts.sbatch finalize   (env FPOOLS=a:b to finalize a subset)
# Quick smoke-only build (2% caps, the six non-long pools) into $OUT=$OHARA_AR/opd/prompts_quick:
#   G=$(sbatch --parsable --array=0-5%4 --export=ALL,SCALE=0.02,OUT=/data/users/shubham/ohara-ar/opd/prompts_quick scripts/opd/prep_prompts.sbatch gen)
#SBATCH -p main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH -J opd-prompts
#SBATCH -o /data/users/shubham/ohara-ar/opd/logs/%x-%A_%a.out
set -euo pipefail
cd "${CODE:-$SLURM_SUBMIT_DIR}"
. scripts/cluster/env_pretrain.sh
export RAYON_NUM_THREADS=4 TOKENIZERS_PARALLELISM=true
ROOT=${ROOT:-$OHARA_AR/sft-prep}
OUT=${OUT:-$OHARA_AR/opd/prompts}
SCALE=${SCALE:-1}
POOLS=(chat_if math code stem tools agentic_swe long)
mkdir -p "$OUT"
cmd=${1:-gen}
if [ "$cmd" = gen ]; then
  pool=${POOL:-${POOLS[${SLURM_ARRAY_TASK_ID:-0}]}}
  exec "$PRETRAIN_VENV/bin/python" scripts/opd/prep_prompts.py gen --root "$ROOT" --out "$OUT" --pool "$pool" --scale "$SCALE"
else
  # FPOOLS=math:code:...: finalize only these pools (":" separated: sbatch --export splits on ",") (others already written keep their prompts); SMOKE=1: smoke pool
  exec "$PRETRAIN_VENV/bin/python" scripts/opd/prep_prompts.py finalize --root "$ROOT" --out "$OUT" --scale "$SCALE" \
    --pools "${FPOOLS//:/,}" ${SMOKE:+--smoke}
fi
