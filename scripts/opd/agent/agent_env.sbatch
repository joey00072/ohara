#!/bin/bash
# Stage-2 agent environments (CPU only, aarch64). Submit from a code snapshot (bash scripts/opd/sync.sh):
#   sbatch scripts/opd/agent/agent_env.sbatch test            # agent tests on a node (isolation included)
#   sbatch scripts/opd/agent/agent_env.sbatch swe-select      # SWE-smith-py parquet + profiles -> instances.jsonl
#   sbatch --array=0-3%4 scripts/opd/agent/agent_env.sbatch swe-build   # resumable: resubmit until complete
#   sbatch scripts/opd/agent/agent_env.sbatch swe-finalize    # tasks.jsonl + env.json
#   sbatch --array=0-7%4 scripts/opd/agent/agent_env.sbatch code        # CodeContests train shards
#   sbatch scripts/opd/agent/agent_env.sbatch code-merge
#   sbatch scripts/opd/agent/agent_env.sbatch smoke           # scripted replay through run_episode
# Every step stays < 1 h (time budget inside) and is resumable; output under $OHARA_AR/opd/agent_env.
#SBATCH -p main
#SBATCH --gres=gpu:0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:58:00
#SBATCH -J opd-agentenv
#SBATCH --exclude=worker-9,worker-10,worker-13,worker-17
#SBATCH -o /data/users/shubham/ohara-ar/opd/logs/%x-%A_%a.out
set -euo pipefail
cd "${CODE:-$SLURM_SUBMIT_DIR}"
. scripts/cluster/env_pretrain.sh
PY=$PRETRAIN_VENV/bin/python
# uv here builds per-repo venvs, not the project env: no pretrain-venv defaults; managed aarch64 CPythons
# in $UV_PYTHON_INSTALL_DIR (shared, read-only inside sandboxes); wheel cache on node-local disk.
unset UV_PYTHON UV_PROJECT_ENVIRONMENT VIRTUAL_ENV
export UV_PYTHON_PREFERENCE=only-managed UV_CACHE_DIR=/tmp/$USER-uv-cache-agentenv
export HF_TOKEN=$(cat "$OHARA_AR/secrets/hf_token")
export HF_HUB_DOWNLOAD_MAX_WORKERS=8
OUT=${OUT:-$OHARA_AR/opd/agent_env}
SWE=$OUT/swe
CODE_OUT=$OUT/code
SCRATCH=/tmp/$USER-opd-agent/${SLURM_JOB_ID:-local}
mkdir -p "$SWE" "$CODE_OUT" "$SCRATCH"
trap 'rm -rf "$SCRATCH"' EXIT
SHARD=${SLURM_ARRAY_TASK_ID:-0}
NSHARDS=${SLURM_ARRAY_TASK_COUNT:-1}
echo "$(hostname) $(uname -m) step=$1 shard=$SHARD/$NSHARDS code=$PWD"

case "$1" in
test)
  OHARA_AGENT_SCRATCH=$SCRATCH "$PY" -m pytest -q tests/test_opd_agent*.py -p no:cacheprovider ;;
swe-select)
  "$PY" - <<EOF
from huggingface_hub import snapshot_download
snapshot_download("SWE-bench/SWE-smith-py", repo_type="dataset", local_dir="$SWE/data", max_workers=8)
EOF
  curl -fsSL -o "$SWE/swesmith_profiles.py" \
    https://raw.githubusercontent.com/SWE-bench/SWE-smith/main/swesmith/profiles/python.py
  "$PY" scripts/opd/agent/prep_swe_env.py select --dataset-dir "$SWE/data" --env-root "$SWE" \
    --top-repos "${TOP_REPOS:-60}" ${EXCLUDE_REPOS:+--exclude-repos "$EXCLUDE_REPOS"} ;;
swe-build)
  uv python install 3.10 3.11
  "$PY" scripts/opd/agent/prep_swe_env.py build --env-root "$SWE" --shard "$SHARD" --num-shards "$NSHARDS" \
    --profiles "$SWE/swesmith_profiles.py" --exclude-newer "${EXCLUDE_NEWER:-2025-03-01}" \
    --max-instances "${MAX_INSTANCES:-150}" --jobs "${JOBS:-4}" --concurrency "${CONC:-3}" \
    --grade-timeout "${GRADE_TIMEOUT:-300}" --time-budget "${BUDGET:-2400}" --scratch "$SCRATCH" \
    ${REPOS:+--repos "$REPOS"} ${FORCE:+--force} ${REVALIDATE:+--revalidate} ;;
swe-finalize)
  "$PY" scripts/opd/agent/prep_swe_env.py finalize --env-root "$SWE" ;;
code)
  part=$CODE_OUT/parts/train-$SHARD-of-$NSHARDS.jsonl
  mkdir -p "$CODE_OUT/parts"
  if [ -s "$part" ]; then echo "done already: $part"; exit 0; fi
  "$PY" scripts/opd/agent/prep_code_tasks.py --split train --validate --jobs "${JOBS:-14}" \
    --shard "$SHARD" --num-shards "$NSHARDS" --scratch "$SCRATCH" --out "$part" \
    --exclude-titles $(ls "$OHARA_AR"/eval_cache/posttrain/data/lcb.jsonl 2>/dev/null) ;;
code-merge)
  "$PY" scripts/opd/agent/prep_code_tasks.py --out "$CODE_OUT/tasks.jsonl" --merge "$CODE_OUT/parts/*.jsonl" ;;
smoke)
  "$PY" scripts/opd/agent/smoke_replay.py --swe-root "$SWE" --code-tasks "$CODE_OUT/tasks.jsonl" \
    --n "${N:-5}" --scratch "$SCRATCH" --out "$OUT/smoke_${SLURM_JOB_ID:-local}.json" ;;
*)
  echo "unknown step $1"; exit 2 ;;
esac
