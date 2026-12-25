#!/bin/bash
#SBATCH -J vllm-aot2ro -p main -N 1 -n 1 --gres=gpu:1 -c 16 --mem=32G --time=00:30:00
#SBATCH -o /data/users/shubham/ohara-ar/vllm/logs/aot2ro-%j.log
# Make opd/venv-vllm-1108a-aot2 read-only: list runtime writes since the build, precompile bytecode, chmod -R a-w,
# then prove an env_vllm.sh-style fallback reinstall fails.
set -uo pipefail
O=/data/users/shubham/ohara-ar
V=$O/opd/venv-vllm-1108a-aot2; SP=$V/lib/python3.12/site-packages
export PATH=/data/users/shubham/.local/bin:$PATH UV_CACHE_DIR=/tmp/uvc-$SLURM_JOB_ID
cd /tmp
REF=$O/vllm/logs/aot2-5133.install
echo "== files written in the venv after the build (non-__pycache__):"
find $V -newer $REF -type f ! -path '*/__pycache__/*' | grep -v "ohara_vllm-0.1.0.dist-info" | head -20
echo "count: $(find $V -newer $REF -type f ! -path '*/__pycache__/*' | grep -vc ohara_vllm-0.1.0.dist-info)"
echo "__pycache__ files written at runtime so far: $(find $V -newer $REF -type f -path '*/__pycache__/*' | wc -l)"
echo "== compileall"
$V/bin/python -m compileall -q -j 16 $SP > /tmp/compileall.log 2>&1; echo "compileall rc=$? (errors are py files with invalid syntax/templates: $(grep -c Error /tmp/compileall.log))"
chmod -R a-w $V
echo "writable files left: $(find $V -perm /222 -type f | wc -l); writable dirs: $(find $V -perm /222 -type d | wc -l)"
echo "== fallback reinstall must fail:"
uv pip install --no-config --python $V/bin/python --no-deps -e $O/vllm/pins/vllm_code_1108e/scripts/vllm 2>&1 | tail -2
echo "rc=${PIPESTATUS[0]}; editable files now: $(ls $SP | grep -ci editable)"
echo "== import under the pin env, read-only:"
(VLLM_VENV=$V . $O/vllm/pins/vllm_code_1108e/scripts/vllm/env_vllm.sh && $V/bin/python -c "import ohara_vllm, vllm; print('import ok', ohara_vllm.__file__)" 2>&1 | grep -v "^W1" | tail -2)
rm -rf $UV_CACHE_DIR
echo RO_DONE
