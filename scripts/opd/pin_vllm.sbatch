#!/bin/bash
# Pin the vLLM plugin for OPD (coordinator, Nov 8): the vLLM agent's syncs rewrite $OHARA_AR/vllm/code, which
# venv-vllm imports editable. Copies that code to $OHARA_AR/opd/vllm_code_<tag> and venv-vllm to
# $OHARA_AR/opd/venv-vllm-<tag> (shebangs rewritten), re-installs ohara_vllm editable from the pinned copy, and
# writes PIN.txt (md5 of the plugin + vLLM version). CPU job; never touches the originals.
#   sbatch scripts/opd/pin_vllm.sbatch <tag>
#SBATCH -p main
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH -J opd-pin-vllm
#SBATCH -o /data/users/shubham/ohara-ar/opd/logs/%x-%j.out
set -euo pipefail
O=/data/users/shubham/ohara-ar
TAG=${1:?tag}
CODE=$O/opd/vllm_code_$TAG; VENV=$O/opd/venv-vllm-$TAG
[ -e $CODE ] || [ -e $VENV ] && { echo "$CODE or $VENV exists; pick a new tag"; exit 1; }
cp -a $O/vllm/code $CODE
cp -a $O/venv-vllm $VENV
grep -l -r --include='*' -m1 "^#!$O/venv-vllm/bin/python" $VENV/bin 2>/dev/null | while read -r f; do
  sed -i "1s|^#!$O/venv-vllm/bin/python|#!$VENV/bin/python|" "$f"
done
sed -i "s|$O/venv-vllm|$VENV|g" $VENV/bin/activate $VENV/pyvenv.cfg 2>/dev/null || true
export PATH=/data/users/shubham/.local/bin:$PATH UV_CACHE_DIR=$O/uv-cache-vllm UV_PYTHON_INSTALL_DIR=$O/uv-python UV_LINK_MODE=copy
VIRTUAL_ENV=$VENV uv pip uninstall ohara_vllm >/dev/null 2>&1 || true
VIRTUAL_ENV=$VENV uv pip install --no-deps -e $CODE/scripts/vllm
cd /tmp
{
  echo "tag $TAG pinned $(date -u) from $O/vllm/code"
  echo "plugin import: $($VENV/bin/python -c 'import ohara_vllm, vllm; print(ohara_vllm.__file__, "vllm", vllm.__version__)')"
  echo "vllm entry: $(head -1 $VENV/bin/vllm)"
  (cd $CODE && find scripts/vllm/ohara_vllm ohara -name '*.py' | sort | xargs md5sum | md5sum | awk '{print "tree md5 (plugin + ohara):", $1}')
  (cd $CODE && md5sum scripts/vllm/ohara_vllm/*.py)
} | tee $O/opd/vllm_code_$TAG.PIN.txt
