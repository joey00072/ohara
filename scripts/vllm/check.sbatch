#!/bin/bash
#SBATCH -J vllm-check -p main -N 1 -n 1 --gres=gpu:1 -c 16 --mem=256G --time=01:30:00
#SBATCH -o /data/users/shubham/ohara-ar/vllm/logs/check-%j.log
# Correctness + throughput of the ohara_vllm plugin against ohara.serve on one GPU.
#   STAGE=all|ref|vllm sbatch -w worker-N scripts/vllm/check.sbatch
set -uo pipefail
OHARA_AR=/data/users/shubham/ohara-ar
CODE=${CODE:-$OHARA_AR/vllm/code}
MODEL=${MODEL:-$OHARA_AR/opd/exports/ohara-d28-a1b-sft2}  # old local copy deleted (identical to HF joey00072/ohara-d28-a1b-sft@5456a52)
OUT=${OUT:-$OHARA_AR/vllm/check}
STAGE=${STAGE:-all}
EXTRA=${EXTRA:-}
cd $CODE
mkdir -p $OUT
DOCS="docs/OHARA.md docs/pretrain.md docs/qwen38.md docs/eval_suite.md docs/pretraining-comparison.md"

if [[ $STAGE == all || $STAGE == ref ]]; then
  (
    . scripts/cluster/env_pretrain.sh
    export PYTHONPATH=$CODE HF_HUB_OFFLINE=1
    uv run --no-project python scripts/vllm/reference.py --model $MODEL --docs $DOCS --out $OUT ${REF_BENCH---bench}
  ) || echo "REFERENCE FAILED"
fi

if [[ $STAGE == all || $STAGE == vllm ]]; then
  (
    . scripts/vllm/env_vllm.sh
    uv run --no-project --python $VLLM_VENV/bin/python python scripts/vllm/run_vllm.py --model $MODEL --out $OUT \
      --compare ${VLLM_BENCH---bench} $EXTRA
  ) || echo "VLLM FAILED"
fi
echo CHECK_DONE
