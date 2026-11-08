"""Tokens excluded per source (all / passage-driven) and sample docs per task, from decontam-v2."""
import json
import random
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

out = Path(sys.argv[1])
exclude = json.loads((out / sys.argv[2]).read_text())
PASSAGE = {"boolq_passage", "drop_passage", "boolq", "drop", "pt_bench"}
SAMPLE = sys.argv[3].split(",") if len(sys.argv) > 3 else []
tok = Tokenizer.from_file(str(out / "root" / "tokenizer.json"))
report = json.loads((out / "report.json").read_text())
stats, samples = {}, {t: [] for t in SAMPLE}
for plan in sorted((out / "remove").glob("*/*/*.json")):
    s, p, stem = plan.parts[-3], plan.parts[-2], plan.stem
    tasks = json.loads(plan.read_text())
    ranges = exclude[f"{s}/{p}/{stem}"]
    st = stats.setdefault(s, {"docs": 0, "tokens": 0, "passage_docs": 0, "passage_tokens": 0, "task_tokens": {}})
    for (_doc, names), (a, b) in zip(sorted(tasks.items(), key=lambda kv: int(kv[0])), ranges):
        st["docs"] += 1
        st["tokens"] += b - a
        for t in names:
            st["task_tokens"][t] = st["task_tokens"].get(t, 0) + b - a
        if set(names) <= PASSAGE and {"boolq_passage", "drop_passage"} & set(names):
            st["passage_docs"] += 1
            st["passage_tokens"] += b - a
        for t in SAMPLE:
            if names == [t]:
                samples[t].append((f"{s}/{p}/{stem}", a, b))
for s, st in sorted(stats.items()):
    total = report["per_source"][s]["tokens"]
    print(f"{s:18s} docs {st['docs']:6d} tokens {st['tokens']:11d} ({100 * st['tokens'] / total:.3f}%)  "
          f"passage-only docs {st['passage_docs']:5d} tokens {st['passage_tokens']:10d} "
          f"({100 * st['passage_tokens'] / total:.3f}%)  of {total}")
print(json.dumps({s: st["task_tokens"] for s, st in stats.items()}))
random.seed(0)
for t, rows in samples.items():
    print(f"\n######## {t}: {len(rows)} docs matched only this task")
    for key, a, b in random.sample(rows, min(3, len(rows))):
        s, p, stem = key.split("/")
        ids = np.memmap(out / "root" / s / p / f"{stem}.bin", dtype="<u4", mode="r")[a:min(b, a + 400)]
        print(f"--- {key} [{a},{b}) {b - a} tokens\n{tok.decode(ids.tolist())[:1200]}")
