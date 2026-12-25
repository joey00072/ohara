#!/bin/bash
#SBATCH -J vllm-cleanup -p main -N 1 -n 1 -c 4 --mem=8G --time=00:40:00
#SBATCH -o /data/users/shubham/ohara-ar/vllm/logs/cleanup-%j.log
# Measure, then (DELETE=1) remove the vLLM agent's own superseded artifacts. Published bundles, pins, venvs untouched.
O=/data/users/shubham/ohara-ar
P=$O/opd/precompiled
echo "/data before: $(df -h /data | tail -1)"
TARGETS=(
  $P/.build-1108d-v-5042 $P/.build-1108d-v-5042.build.log $P/.build-1108d-v-5042.strict.log
  $P/.build-1108d1-5056 $P/.build-1108d1-5056.build.log $P/.build-1108d1-5056.strict.log
  $P/.build-1108d1-5070 $P/.build-1108d1-5070.build.log
  $P/.build-teacher-v-5045 $P/.build-teacher-v-5045.build.log $P/.build-teacher-v-5048 $P/.build-teacher-v-5048.build.log
  $P/.build-teacher-v-5071 $P/.build-teacher-v-5071.build.log $P/.build-teacher-v-5074 $P/.build-teacher-v-5074.build.log
  $P/.build-teacher-v-5078 $P/.build-teacher-v-5078.build.log $P/.build-teacher-v-5082 $P/.build-teacher-v-5082.build.log
  $P/.build-teacher-v-5086 $P/.build-teacher-v-5086.build.log
  $O/vllm/cache $O/uv-cache-vllm/.tmp* $O/vllm/gate-5111 $O/vllm/gate-5114
)
total=0
for t in "${TARGETS[@]}"; do
  for x in $t; do [ -e "$x" ] || continue
    k=$(du -sk "$x" 2>/dev/null | cut -f1); total=$((total + k)); printf "%8d MiB  %s\n" $((k / 1024)) "$x"
  done
done
echo "total: $((total / 1024)) MiB"
echo "kept (for reference): $(du -sh $P/.build-1108d1-5073.build.log $O/vllm/ohara-d28-a1b-sft 2>/dev/null | tr '\n' ' ')"
if [ "${DELETE:-0}" = 1 ]; then
  for t in "${TARGETS[@]}"; do for x in $t; do [ -e "$x" ] || continue; chmod -R u+w "$x" 2>/dev/null; rm -rf "$x"; done; done
  echo "deleted. /data after: $(df -h /data | tail -1)"
fi
