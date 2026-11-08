#!/bin/bash
#SBATCH -p main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH -J eval-tokcheck
#SBATCH -o /data/users/shubham/ohara-ar/evals/_logs/%x-%j.out
cd /data/users/shubham/ohara-ar/evals/code
. scripts/cluster/env_pretrain.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$PRETRAIN_VENV/bin/python" - <<'PY'
import json, sys
sys.path.insert(0, "scripts/eval")
from posttrain.engines import load_tokenizer
from transformers import AutoTokenizer
ref = load_tokenizer(None, "/data/users/shubham/ohara-ar/eval_cache/posttrain")
texts = [json.loads(l)["text"] for k, l in zip(range(20000), open("/data/users/shubham/ohara-ar/evals/_validate/eval_texts_base.jsonl"))]
texts += ["def f(x):\n    return x**2  # 1234567 é中文 \U0001F600", "  leading spaces\n\n\ttabs", "I'm here, aren't you? 3.14159 1,000,000"]
for name in ["pre_decay", "main"]:
    tok = AutoTokenizer.from_pretrained(f"/data/users/shubham/ohara-ar/evals/_models/joey00072__ohara-d28-a1b-stage1@{name}")
    diff = [t for t in texts if tok.encode(t, add_special_tokens=False) != ref.encode(t, add_special_tokens=False)]
    print(name, type(tok).__name__, "vs", type(ref).__name__, ref.name_or_path, f"differ on {len(diff)}/{len(texts)} texts", repr(diff[:2])[:300])
PY
