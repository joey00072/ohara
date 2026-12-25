#!/bin/bash
# Sustained baseline validation, including the expensive 8k-prompt / 1k-continuation corner.
set -euo pipefail
O=/data/users/shubham/ohara-ar
C=${OHARA_CODE:?}
V=$O/opd/venv-vllm-1108a
export PYTHONPATH=$C TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
export PATH=$V/bin:/data/users/shubham/.local/bin:$PATH
export UV_CACHE_DIR=$O/uv-cache-vllm UV_PYTHON_INSTALL_DIR=$O/uv-python
urls=$O/opd/teacher/validate.urls
for _ in $(seq 1 720); do
  [ "$(wc -l < "$urls")" -ge 4 ] && break
  sleep 5
done
host=$(hostname -i | awk '{print $1}')
pids=()
profiles=(128:1024 1024:8192 8192:16384 8192:1024)
for g in 0 1 2 3; do
  taskset -c 140-143 uv run --no-project --python "$V/bin/python" "$C/scripts/opd/bench/teacher_port.py" throughput \
    --url "http://$host:$((8200+g))" --tokenizer "$O/opd/exports/ohara-d28-a1b-sft2" \
    --profiles "${profiles[$g]}" --conc 8,32 --duration 45 --out "$O/opd/teacher/validate$g.json" \
    > "$O/opd/teacher/validate$g.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
