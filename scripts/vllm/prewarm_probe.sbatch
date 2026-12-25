#!/bin/bash
#SBATCH -J vllm-prewarm -p main -N 1 -n 1 --gres=gpu:4 --exclusive --time=00:20:00
#SBATCH -o /data/users/shubham/ohara-ar/vllm/logs/prewarm-%j.log
# Cost/benefit of pre-reading a venv into the node page cache before engine launch (cold-cache startup mitigation).
set -uo pipefail
O=/data/users/shubham/ohara-ar
C=${TOOLS:-$O/vllm/code_dev}/scripts/vllm
PIN=$O/vllm/pins/vllm_code_1108e
V=$O/opd/${VENV:-venv-vllm-1108a-aot2}
cd /tmp
STMT="import torch, vllm, ohara_vllm"
export VLLM_VENV=$V; . $PIN/scripts/vllm/env_vllm.sh
$V/bin/python $C/import_probe.py evict $V $PIN
t=$(date +%s%N)
find $V/lib/python3.12/site-packages $PIN/ohara $PIN/scripts/vllm/ohara_vllm -type f \( -name '*.so*' -o -name '*.pyc' -o -name '*.py' \) -print0 \
  | xargs -0 -P 32 -n 256 cat > /dev/null
echo "pre-read (.so/.pyc/.py, 32-way): $(( ($(date +%s%N) - t) / 1000000 )) ms, $(du -sch $(find $V/lib/python3.12/site-packages -maxdepth 1 -mindepth 1) 2>/dev/null | tail -1 | cut -f1) venv"
t=$(date +%s%N)
for g in 0 1 2 3; do $V/bin/python -c "$STMT" 2>/dev/null & done; wait
echo "import after pre-read (4 concurrent procs): $(( ($(date +%s%N) - t) / 1000000 )) ms"
echo PREWARM_DONE
