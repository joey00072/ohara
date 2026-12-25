#!/bin/bash
#SBATCH -J vllm-aotsheb -p main -N 1 -n 1 -c 4 --mem=8G --time=00:10:00
#SBATCH -o /data/users/shubham/ohara-ar/vllm/logs/aotsheb-%j.log
# The AOT venv was built at <aot>.building and renamed: repoint script shebangs / activate paths to the final dir.
AOT=/data/users/shubham/ohara-ar/opd/venv-vllm-1108a-aot
n=$(grep -l "venv-vllm-1108a-aot.building" $AOT/bin/* 2>/dev/null | wc -l)
grep -l "venv-vllm-1108a-aot.building" $AOT/bin/* 2>/dev/null | xargs -r sed -i "s#venv-vllm-1108a-aot.building#venv-vllm-1108a-aot#g"
echo "fixed $n files; remaining: $(grep -rl 'aot.building' $AOT/bin $AOT/pyvenv.cfg 2>/dev/null | wc -l)"
head -1 $AOT/bin/vllm
$AOT/bin/vllm --version 2>&1 | tail -1
