#!/bin/bash
#SBATCH -J vllm-aot2 -p main -N 1 -n 1 --gres=gpu:1 -c 16 --mem=64G --time=01:00:00
#SBATCH -o /data/users/shubham/ohara-ar/vllm/logs/aot2-%j.log
# opd/venv-vllm-1108a-aot -> opd/venv-vllm-1108a-aot2: identical frozen packages (uv only, --no-config, --no-deps)
# EXCEPT ohara-vllm, which is a metadata-only entry-point stub (no editable finder / .pth / modules): the plugin can
# only come from PYTHONPATH. Built at the final path (no rename -> no shebang fix). The source venv is only read.
set -uo pipefail
O=/data/users/shubham/ohara-ar
C=${TOOLS:-$O/vllm/code_dev}
cd /tmp
export PATH=/data/users/shubham/.local/bin:$PATH UV_CACHE_DIR=/tmp/uv-cache-aot2-$SLURM_JOB_ID UV_PYTHON_INSTALL_DIR=$O/uv-python UV_LINK_MODE=copy
SRC=$O/opd/venv-vllm-1108a-aot; DST=$O/opd/venv-vllm-1108a-aot2
[ "${REBUILD:-0}" = 1 ] && [ -f $DST/pyvenv.cfg ] && [ ! -e $DST/.in-use ] && { echo "REBUILD: removing partial $DST"; rm -rf $DST; }
[ -e $DST ] && { echo "$DST exists"; exit 1; }
FZ=$O/vllm/jobs/freeze-1108a-aot.txt
uv pip freeze --no-config --python $SRC/bin/python > $FZ
grep -v '^-e ' $FZ > $FZ.noeditable
echo "source freeze: $(wc -l < $FZ) lines; editable lines dropped: $(grep -c '^-e ' $FZ)"
uv venv --no-config --python $SRC/bin/python $DST || exit 1
uv pip install --no-config --python $DST/bin/python --no-deps -r $FZ.noeditable \
  --extra-index-url https://flashinfer.ai/whl --extra-index-url https://flashinfer.ai/whl/cu130 > $O/vllm/logs/aot2-$SLURM_JOB_ID.install 2>&1 \
  || { tail -5 $O/vllm/logs/aot2-$SLURM_JOB_ID.install; echo "INSTALL FAILED (partial $DST left; rerun with REBUILD=1)"; rm -rf $UV_CACHE_DIR; exit 1; }
tail -2 $O/vllm/logs/aot2-$SLURM_JOB_ID.install
uv pip install --no-config --python $DST/bin/python --no-deps $C/scripts/vllm/entrypoint_stub 2>&1 | tail -2; [ ${PIPESTATUS[0]} = 0 ] || exit 1
rm -rf $UV_CACHE_DIR
echo "== freeze diff (source vs aot2; expected: only the ohara-vllm line)"
diff <(uv pip freeze --no-config --python $SRC/bin/python) <(uv pip freeze --no-config --python $DST/bin/python)
SP=lib/python3.12/site-packages
echo "== RECORD diff for torch / vllm / triton / flashinfer* (file hashes; expected empty)"
for d in $(cd $SRC/$SP && ls -d torch-*.dist-info vllm-*.dist-info triton-*.dist-info flashinfer*.dist-info); do
  cmp -s <(grep -v '^\.\./\|/bin/' $SRC/$SP/$d/RECORD | sort) <(grep -v '^\.\./\|/bin/' $DST/$SP/$d/RECORD | sort) \
    && echo "same $d" || echo "DIFF $d"
done
echo "== ohara files in aot2 site-packages:"; ls $DST/$SP | grep -i 'ohara\|editable'
cat $DST/$SP/ohara_vllm-0.1.0.dist-info/entry_points.txt
echo "== (a) no PYTHONPATH:"
(cd /tmp && env -u PYTHONPATH $DST/bin/python -c "import ohara_vllm" 2>&1 | tail -1)
(cd /tmp && env -u PYTHONPATH $DST/bin/python -c "import ohara" 2>&1 | tail -1)
(cd /tmp && env -u PYTHONPATH $DST/bin/python -c "
import importlib.metadata as m
eps = [e for e in m.entry_points(group='vllm.general_plugins')]
print('entry points:', [(e.name, e.value) for e in eps])
from vllm.plugins import load_general_plugins
load_general_plugins()
from vllm import ModelRegistry
print('HybridCED registered without PYTHONPATH:', 'HybridCED' in ModelRegistry.get_supported_archs())" 2>&1 | grep -v Warning | tail -4)
echo "== (a') with the 1108e pin env:"
(cd /tmp && VLLM_VENV=$DST . $O/vllm/pins/vllm_code_1108e/scripts/vllm/env_vllm.sh && $DST/bin/python -c "
import ohara_vllm, ohara, flashinfer, importlib.metadata as m
print('ohara_vllm from', ohara_vllm.__file__); print('ohara from', ohara.__file__)
print('flashinfer', flashinfer.__version__, m.version('flashinfer-cubin'), m.version('flashinfer-jit-cache'), 'vllm', m.version('vllm'), 'torch', m.version('torch'))
from vllm.plugins import load_general_plugins
load_general_plugins()
from vllm import ModelRegistry
print('HybridCED registered with pin:', 'HybridCED' in ModelRegistry.get_supported_archs())" 2>&1 | grep -v Warning | tail -5)
echo "editable/pth for ohara after pin env: $(ls $DST/$SP | grep -ci 'editable\|ohara.*\.pth')"
$DST/bin/vllm --version 2>&1 | tail -1
echo AOT2_DONE
