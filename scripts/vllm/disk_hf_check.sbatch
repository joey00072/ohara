#!/bin/bash
#SBATCH -J vllm-disk -p main -N 1 -n 1 -c 8 --mem=16G --time=01:00:00
#SBATCH -o /data/users/shubham/ohara-ar/vllm/logs/disk-%j.log
# 1) delete the vLLM agent's uv cache (regenerable); 2) compare $O/vllm/ohara-d28-a1b-sft with HF main by sha256 and
# delete it only if every file matches (HF LFS sha256 / regular-file content).
O=/data/users/shubham/ohara-ar
cd /tmp
echo "/data before: $(df -h /data | tail -1)"
echo "uv-cache-vllm: $(du -sh $O/uv-cache-vllm 2>/dev/null | cut -f1)"; rm -rf $O/uv-cache-vllm
echo "after uv cache: $(df -h /data | tail -1)"
D=$O/vllm/ohara-d28-a1b-sft
export HF_TOKEN=$(cat $O/secrets/hf_token) HF_HOME=$O/hf
$O/opd/venv-vllm-1108a-aot/bin/python - "$D" <<'PY' && { echo "IDENTICAL to HF main: deleting $D ($(du -sh $D | cut -f1))"; rm -rf "$D"; } || echo "KEEPING $D"
import hashlib, os, sys
from huggingface_hub import HfApi
d = sys.argv[1]
info = HfApi().model_info("joey00072/ohara-d28-a1b-sft", revision="main", files_metadata=True)
remote = {s.rfilename: (s.lfs.sha256 if s.lfs else None, s.size) for s in info.siblings}
local = sorted(f for f in os.listdir(d) if os.path.isfile(os.path.join(d, f)) and not f.startswith("."))
bad = []
for f in local:
    if f not in remote:
        bad.append(f"{f}: not on HF"); continue
    sha, size = remote[f]
    path = os.path.join(d, f)
    if os.path.getsize(path) != size:
        bad.append(f"{f}: size"); continue
    if sha:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 24), b""):
                h.update(block)
        if h.hexdigest() != sha:
            bad.append(f"{f}: sha256")
missing = sorted(set(f for f in remote if f.endswith(".safetensors")) - set(local))
print(f"checked {len(local)} local files vs HF main ({info.sha[:12]}); mismatches: {bad[:5]}; HF-only safetensors: {missing[:3]}")
sys.exit(0 if not bad and not missing else 1)
PY
echo "/data after: $(df -h /data | tail -1)"
