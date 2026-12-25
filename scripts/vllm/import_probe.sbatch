#!/bin/bash
#SBATCH -J vllm-impprobe -p main -N 1 -n 1 --gres=gpu:4 --exclusive --time=00:40:00
#SBATCH -o /data/users/shubham/ohara-ar/vllm/logs/impprobe-%j.log
# Startup import cost of venv-vllm-1108a-aot vs -aot2 under the 1108e pin env: warm, cold (page cache evicted), and
# 4 concurrent cold imports (= 4 engines per node), plus which .pyc files `python -v` actually loads. Venvs only read.
set -uo pipefail
O=/data/users/shubham/ohara-ar
C=${TOOLS:-$O/vllm/code_dev}/scripts/vllm
PIN=$O/vllm/pins/vllm_code_1108e
cd /tmp
STMT="import torch, vllm, ohara_vllm"
for name in ${VENVS:-venv-vllm-1108a-aot venv-vllm-1108a-aot2}; do
  V=$O/opd/$name
  (
    export VLLM_VENV=$V; . $PIN/scripts/vllm/env_vllm.sh
    echo "=============== $name"
    echo "pyc state: $(find $V/lib/python3.12/site-packages -name '*.pyc' | wc -l) pyc files; sample header:"
    f=$(find $V/lib/python3.12/site-packages/torch/__pycache__ -name '__init__.cpython-312.pyc' | head -1)
    od -A d -t x1 -N 16 $f | head -1
    t=$(date +%s%N); $V/bin/python -c "$STMT" 2>/dev/null; echo "warm-up import: $(( ($(date +%s%N) - t) / 1000000 )) ms"
    t=$(date +%s%N); $V/bin/python -X importtime -c "$STMT" 2> /tmp/imp-$name.txt; echo "warm import: $(( ($(date +%s%N) - t) / 1000000 )) ms"
    grep -E "\| (torch|vllm|ohara_vllm)$" /tmp/imp-$name.txt | awk -F'|' '{printf "  cumulative %-12s %.2f s\n", $3, $2/1e6}'
    sort -t'|' -k1 -n -r /tmp/imp-$name.txt | head -5 | awk -F'|' '{printf "  top self: %-50s %.2f s\n", $3, $1/1e6}' | sed 's/import time://'
    $V/bin/python -v -c "$STMT" > /tmp/v-$name.txt 2>&1
    $V/bin/python $C/import_probe.py pyc /tmp/v-$name.txt $V
    $V/bin/python $C/import_probe.py evict $V $PIN
    t=$(date +%s%N); $V/bin/python -c "$STMT" 2>/dev/null; echo "COLD import (1 proc): $(( ($(date +%s%N) - t) / 1000000 )) ms"
    $V/bin/python $C/import_probe.py evict $V $PIN
    t=$(date +%s%N)
    for g in 0 1 2 3; do $V/bin/python -c "$STMT" 2>/dev/null & done; wait
    echo "COLD import (4 concurrent procs): $(( ($(date +%s%N) - t) / 1000000 )) ms"
    t=$(date +%s%N)
    for g in 0 1 2 3; do $V/bin/python -c "$STMT" 2>/dev/null & done; wait
    echo "WARM import (4 concurrent procs): $(( ($(date +%s%N) - t) / 1000000 )) ms"
  )
done
echo PROBE_DONE
