#!/bin/bash
#SBATCH -J vllm-aotfix -p main -N 1 -n 1 --gres=gpu:1 -c 16 --mem=64G --time=00:30:00
#SBATCH -o /data/users/shubham/ohara-ar/vllm/logs/aotfix-%j.log
set -uo pipefail
O=/data/users/shubham/ohara-ar
cd /tmp
export PATH=/data/users/shubham/.local/bin:$PATH UV_CACHE_DIR=$O/uv-cache-vllm UV_PYTHON_INSTALL_DIR=$O/uv-python UV_LINK_MODE=copy
AOT=$O/opd/venv-vllm-1108a-aot
uv pip install --no-config --python $AOT/bin/python --no-deps --index-url https://flashinfer.ai/whl "flashinfer-cubin==0.7.2.post1" 2>&1 | tail -2
uv pip install --no-config --python $AOT/bin/python --no-deps --index-url https://flashinfer.ai/whl/cu130 \
  "flashinfer-jit-cache==0.7.2.post1+cu130" 2>&1 | tail -2
diff <(uv pip freeze --no-config --python $O/opd/venv-vllm-1108a/bin/python) <(uv pip freeze --no-config --python $AOT/bin/python)
$AOT/bin/python - <<'PY' && echo "AOT VENV COMPLETE"
import importlib.metadata as m
import flashinfer
print("aot venv:", flashinfer.__version__, "cubin", m.version("flashinfer-cubin"), "jit-cache", m.version("flashinfer-jit-cache"),
      "vllm", m.version("vllm"), "torch", m.version("torch"))
PY
