#!/bin/bash
#SBATCH -J vllm-aotvenv -p main -N 1 -n 1 --gres=gpu:1 -c 16 --mem=64G --time=00:45:00
#SBATCH -o /data/users/shubham/ohara-ar/vllm/logs/aotvenv-%j.log
# opd/venv-vllm-1108a -> opd/venv-vllm-1108a-aot: identical frozen packages (uv, --no-config so the repo's
# [tool.uv] settings do not leak in) + flashinfer-cubin / flashinfer-jit-cache 0.7.2.post1 (cu130, aarch64).
set -uo pipefail
O=/data/users/shubham/ohara-ar
cd /tmp
export PATH=/data/users/shubham/.local/bin:$PATH UV_CACHE_DIR=$O/uv-cache-vllm UV_PYTHON_INSTALL_DIR=$O/uv-python UV_LINK_MODE=copy
LIVE=$O/opd/venv-vllm-1108a; AOT=$O/opd/venv-vllm-1108a-aot
[ -e $AOT ] && { echo "$AOT exists"; exit 1; }
rm -rf $AOT.building
uv pip freeze --no-config --python $LIVE/bin/python > $O/vllm/jobs/freeze-1108a.txt
uv venv --no-config --python $LIVE/bin/python $AOT.building || exit 1
uv pip install --no-config --python $AOT.building/bin/python --no-deps -r $O/vllm/jobs/freeze-1108a.txt 2>&1 | tail -3
uv pip install --no-config --python $AOT.building/bin/python --no-deps "flashinfer-cubin==0.7.2.post1" \
  "flashinfer-jit-cache==0.7.2.post1+cu130" --extra-index-url https://flashinfer.ai/whl/cu130 2>&1 | tail -3
diff <(uv pip freeze --no-config --python $LIVE/bin/python) <(uv pip freeze --no-config --python $AOT.building/bin/python)
$AOT.building/bin/python - <<'PY'
import importlib.metadata as m, flashinfer
print("aot venv:", flashinfer.__version__, m.version("flashinfer-cubin"), m.version("flashinfer-jit-cache"), m.version("vllm"), m.version("torch"))
import flashinfer.jit as j
print("flashinfer AOT dir:", getattr(j.env, "FLASHINFER_AOT_DIR", None))
PY
mv $AOT.building $AOT && echo "AOT VENV OK $AOT"
