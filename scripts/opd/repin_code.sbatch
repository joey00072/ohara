#!/bin/bash
# Fast re-pin: copy the vLLM agent's current code to $OHARA_AR/opd/vllm_code_<new> and point an existing pinned
# venv's editable ohara_vllm at it (no venv copy). Writes vllm_code_<new>.PIN.txt.
#   sbatch scripts/opd/repin_code.sbatch <new tag> <venv tag>
#SBATCH -p main
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH -J opd-repin
#SBATCH -o /data/users/shubham/ohara-ar/opd/logs/%x-%j.out
set -euo pipefail
O=/data/users/shubham/ohara-ar
NEW=${1:?}; VTAG=${2:?}
CODE=$O/opd/vllm_code_$NEW; VENV=$O/opd/venv-vllm-$VTAG
[ -e $CODE ] && { echo "$CODE exists"; exit 1; }
cp -a $O/vllm/code $CODE
export PATH=/data/users/shubham/.local/bin:$PATH UV_CACHE_DIR=$O/uv-cache-vllm UV_PYTHON_INSTALL_DIR=$O/uv-python UV_LINK_MODE=copy
VIRTUAL_ENV=$VENV uv pip install --no-deps -e $CODE/scripts/vllm
cd /tmp
{
  echo "tag $NEW (venv $VENV) pinned $(date -u) from $O/vllm/code"
  echo "plugin import: $($VENV/bin/python -c 'import ohara_vllm, vllm; print(ohara_vllm.__file__, "vllm", vllm.__version__)')"
  echo "has SKIP_MODULES fix: $(grep -c 'SKIP_MODULES' $CODE/scripts/vllm/ohara_vllm/model.py)"
  (cd $CODE && find scripts/vllm/ohara_vllm ohara -name '*.py' | sort | xargs md5sum | md5sum | awk '{print "tree md5 (plugin + ohara):", $1}')
  (cd $CODE && md5sum scripts/vllm/ohara_vllm/*.py)
} | tee $O/opd/vllm_code_$NEW.PIN.txt
