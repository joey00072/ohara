#!/bin/bash
# Stage-1 sample for scaling laws (docs/scaling/data_report.md): everything after tokenize.sbatch.
#   STEP=evals  decontam eval 13-grams (needs <root>/tokenizer.json; downloads the eval sets)
#   STEP=post   decontam scan/report/exclude of part-000 (EXT=1: + part-001), manifests (train,
#               train decontaminated, val overall + per source), verify, status
#   STEP=bench  tests/test_zephon_data.py + loader tests, Zephon vs MixtureBatches throughput at 4k
# Usage (login node):
#   STEP=post sbatch --export=ALL -o $WS/logs/%x-%j.log $WS/code-data/scripts/data/stage1_sample.sbatch
#SBATCH -p main
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=48
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH -J s1s-post
set -euo pipefail
export OHARA_AR=${OHARA_AR:-/data/users/shubham/ohara-conv}
CODE=${CODE:-$OHARA_AR/code-data}
. $CODE/scripts/cluster/env_pretrain.sh
[ -f "$HOME/.cache/huggingface/token" ] && export HF_TOKEN_PATH=${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_DATASETS_OFFLINE
export OMP_NUM_THREADS=1
OUT=${OUT:-$OHARA_AR/data/stage1_sample}
ROOT=$OUT/tokens DECON=$OUT/decontam MAN=$OUT/manifests
SAMPLE_TOKENS=${SAMPLE_TOKENS:-28e9}
STEP=${STEP:-post}
SCRATCH=/tmp/ohara-s1s-$SLURM_JOB_ID
mkdir -p $SCRATCH $MAN $DECON && cp $CODE/scripts/data/*.py $SCRATCH/ && trap 'rm -rf $SCRATCH' EXIT
cd $CODE
P="uv run python $SCRATCH/prepare.py"
D="uv run python $SCRATCH/decontam.py"
SOURCES=dclm,fineweb_edu,pdfs,arxiv,pes2o,wiki,stackexchange,books,stack_edu,code_web,finemath,megamath_web_pro
echo "node $(hostname) step=$STEP $(date -u)"
case $STEP in
evals)
  export HF_DATASETS_CACHE=$SCRATCH/datasets
  $D evals --root $ROOT --out $DECON
  ;;
post)
  # EXT=1: the 42B extension (part-000 + part-001); its own removal list and manifests, so the
  # 28B files a running job reads never change.
  if [ "${EXT:-0}" = 1 ]; then PARTS=part-000,part-001 MIX=sample_ext SUF=_ext; else PARTS=part-000 MIX=sample SUF=; fi
  $D scan --root $ROOT --out $DECON --sources $SOURCES --parts $PARTS --workers 46
  $D report --root $ROOT --out $DECON --sources $SOURCES --parts $PARTS
  cp $DECON/report.json $DECON/report${SUF:-_sample}.json  # report.json is overwritten by the next pass
  $D exclude --root $ROOT --out $DECON --sources $SOURCES --parts $PARTS --workers 32 --name exclude$SUF.json
  $P manifest --root $ROOT --mix $MIX --out $MAN/train_stable$SUF.json --sample-tokens $SAMPLE_TOKENS
  $P manifest --root $ROOT --mix $MIX --out $MAN/train_stable${SUF}_decon.json --exclude $DECON/exclude$SUF.json \
      --sample-tokens $SAMPLE_TOKENS
  $P manifest --root $ROOT --mix val_stage1 --out $MAN/val_stable.json
  for s in ${SOURCES//,/ }; do
    $P manifest --root $ROOT --mix val_stage1 --sources $s --out $MAN/val_$s.json
  done
  $P verify --root $ROOT --workers 46 --samples 2
  $P status --root $ROOT --sample-tokens $SAMPLE_TOKENS --window 24
  ;;
bench)
  uv run pytest -q tests/test_zephon_data.py tests/test_pretrain_data.py 2>&1 | tail -5
  B="uv run python -m ohara.pretrain.zephon_data bench $MAN/${MANIFEST:-train_stable_decon.json} --seq-len 4096 --seconds ${SECONDS_PER:-60}"
  $B --backend mixture --micro-batch 8 --prefetch 8
  $B --backend mixture --micro-batch 8 --prefetch 8 --rank 3 --world 8
  for w in 4 8; do
    for c in 8 32; do
      $B --backend zephon --micro-batch 8 --workers $w --chunk $c --lanes 8 --prefetch 8
    done
    $B --backend zephon --micro-batch 8 --workers $w --chunk 8 --lanes 8 --rank 3 --world 8 --prefetch 8
  done
  ;;
esac
echo "done $(date -u)"
