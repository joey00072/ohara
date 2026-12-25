#!/bin/bash
# Point the OPD vLLM venv's editable ohara_vllm at a read-only plugin pin (the vLLM agent's pins/vllm_code_<tag>).
# env_vllm.sh skips the install when any ohara_vllm imports, so this explicit reinstall is required (coordinator, Nov 8).
#   sbatch scripts/opd/adopt_pin.sbatch <pin dir> [venv]
#SBATCH -p main
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH -J opd-adopt-pin
#SBATCH -o /data/users/shubham/ohara-ar/opd/logs/%x-%j.out
set -euo pipefail
O=/data/users/shubham/ohara-ar
SRC=${1:?pin dir}; VENV=${2:-$O/opd/venv-vllm-1108a}
# The pin is read-only (pip can't write its egg-info): install from our own copy, verified md5-identical.
PIN=$O/opd/$(basename $SRC)
if [ ! -d $PIN ]; then cp -a $SRC $PIN; chmod -R u+w $PIN; fi
(cd $SRC && find scripts/vllm/ohara_vllm ohara -name '*.py' | sort | xargs md5sum) > /tmp/src.md5
(cd $PIN && find scripts/vllm/ohara_vllm ohara -name '*.py' | sort | xargs md5sum) > /tmp/pin.md5
cmp /tmp/src.md5 /tmp/pin.md5 || { echo "copy differs from the pin"; exit 1; }
echo "copy $PIN identical to $SRC ($(wc -l < /tmp/pin.md5) files)"
export PATH=/data/users/shubham/.local/bin:$PATH UV_CACHE_DIR=$O/uv-cache-vllm UV_PYTHON_INSTALL_DIR=$O/uv-python UV_LINK_MODE=copy
VIRTUAL_ENV=$VENV uv pip uninstall ohara_vllm >/dev/null 2>&1 || true
VIRTUAL_ENV=$VENV uv pip install --no-deps -e $PIN/scripts/vllm
cd /tmp
got=$(PYTHONPATH=$PIN $VENV/bin/python -c "import ohara_vllm; print(ohara_vllm.__file__)")
echo "ohara_vllm -> $got"
case "$got" in $PIN/*) echo "ADOPTED $PIN into $VENV $(date -u)";; *) echo "FAILED: not the pin"; exit 1;; esac
md5sum $PIN/scripts/vllm/ohara_vllm/*.py | tee $O/opd/ADOPTED_PIN.txt
echo "pin $PIN venv $VENV $(date -u)" >> $O/opd/ADOPTED_PIN.txt
