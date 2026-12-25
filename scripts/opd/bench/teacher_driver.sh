#!/bin/bash
set -euo pipefail
O=/data/users/shubham/ohara-ar
C=${OHARA_CODE:-$O/opd/src/teacher-1108-v2}
V=$O/opd/venv-vllm-1108a
export PYTHONPATH=$C TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
export PATH=$V/bin:/data/users/shubham/.local/bin:$PATH
export UV_CACHE_DIR=$O/uv-cache-vllm UV_PYTHON_INSTALL_DIR=$O/uv-python
urls=$O/opd/teacher/$SLURMD_NODENAME/urls
for _ in $(seq 1 720); do
  [ "$(wc -l < "$urls")" -ge 4 ] && break
  sleep 5
done
host=$(hostname -i | awk '{print $1}')
T=$O/opd/exports/ohara-d28-a1b-sft2
M=$O/hf/hub/models--Qwen--Qwen3-30B-A3B-Thinking-2507/snapshots/144afc2f379b542fdd4e85a1fcd5e1f79112d95d
if [ "$SLURMD_NODENAME" = worker-11 ]; then
  taskset -c 140-143 uv run --no-project --python "$V/bin/python" "$C/scripts/opd/bench/teacher_port.py" check \
    --url "http://$host:8200" --tokenizer "$T" --teacher-tokenizer "$M" --out "$O/opd/teacher/correctness.json" \
    > "$O/opd/teacher/correctness.log" 2>&1 || echo 'CHECK FAILED (see correctness.log)'
fi
urls_csv="http://$host:8200,http://$host:8201,http://$host:8202,http://$host:8203"
taskset -c 140-143 uv run --no-project --python "$V/bin/python" "$C/scripts/opd/bench/teacher_port.py" throughput \
  --resume --url "$urls_csv" --tokenizer "$T" --out "$O/opd/teacher/$SLURMD_NODENAME/throughput.json" \
  > "$O/opd/teacher/$SLURMD_NODENAME/throughput.log" 2>&1
# Signal to the allocation's parent that all benchmark work finished.
touch "$O/opd/teacher/$SLURMD_NODENAME/DONE"
