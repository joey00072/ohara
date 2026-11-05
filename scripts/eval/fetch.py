"""Fetch every eval dataset once into a local cache (run on a machine with internet: the login node).

    HF_HUB_OFFLINE=0 HF_TOKEN=$(cat $OHARA_AR/secrets/hf_token) \\
        python scripts/eval/fetch.py --cache $OHARA_AR/eval_cache

Writes, under ``--cache``:
- ``hf/``: HF_HOME with the Qwen3 tokenizer and the datasets of every lm-eval task in
  ``suites.py`` (jobs set ``HF_HOME=<cache>/hf HF_HUB_OFFLINE=1``);
- ``raw/paloma/``: the ``val`` split of each Paloma subset (gated HF ``allenai/paloma``);
- ``raw/uncheatable/<subset>.jsonl``: the newest dump of each Uncheatable Eval subset
  (GitHub ``ziqing-huang/uncheatable_eval``, as Marin's ``download_latest_uncheatable_eval``);
- ``ppl/<group>__<subset>.bin`` + ``.json``: those sets tokenized (uint32, an EOS before every
  document, documents interleaved across a subset's files so any prefix covers all of them);
- ``manifest.json``: what was fetched and the task load status.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != HERE] + [str(HERE)]  # never shadow HF `evaluate`

from suites import PALOMA, UNCHEATABLE, harness_tasks  # noqa: E402

UNCHEATABLE_REPO = "ziqing-huang/uncheatable_eval"
DUMP = re.compile(r"^(?P<name>.+)_(?P<start>\d{8})to(?P<end>\d{8})\.json$")
TEXT_FIELDS = ("text", "body", "content", "article", "document", "raw_text", "code", "message",
               "description", "story")
LIST_FIELDS = ("paragraphs", "sentences", "lines", "messages")


def record_text(raw):
    """The text of one Uncheatable Eval record (Marin's ``_extract_text`` field order)."""
    if isinstance(raw, str) or raw is None:
        return raw
    for key in TEXT_FIELDS:
        if isinstance(raw.get(key), str) and raw[key].strip():
            return raw[key]
    for key in TEXT_FIELDS + LIST_FIELDS:
        if isinstance(raw.get(key), list):
            joined = "\n".join(str(x) for x in raw[key] if x)
            if joined.strip():
                return joined
    title, body = raw.get("title"), raw.get("body")
    if isinstance(title, str) and isinstance(body, str):
        return f"{title.strip()}\n\n{body.strip()}"
    return title if isinstance(title, str) and title.strip() else json.dumps(raw, ensure_ascii=False)


def fetch_uncheatable(out):
    import requests

    out.mkdir(parents=True, exist_ok=True)
    listing = requests.get(f"https://api.github.com/repos/{UNCHEATABLE_REPO}/contents/data",
                           params={"ref": "master"}, timeout=60)
    listing.raise_for_status()
    latest = {}
    for entry in listing.json():
        match = DUMP.match(entry["name"])
        if match and match["name"] in UNCHEATABLE:
            key = (match["end"], match["start"])
            if match["name"] not in latest or key > latest[match["name"]][0]:
                latest[match["name"]] = (key, entry)
    info = {}
    for name, (_, entry) in sorted(latest.items()):
        path = out / f"{name}.jsonl"
        if not path.exists():
            records = requests.get(entry["download_url"], timeout=300).json()
            with open(path.with_suffix(".tmp"), "w") as f:
                for raw in records:
                    text = record_text(raw)
                    if text and text.strip():
                        f.write(json.dumps({"text": text}) + "\n")
            path.with_suffix(".tmp").replace(path)
        info[name] = entry["name"]
        print(f"[fetch] uncheatable {name}: {entry['name']}", flush=True)
    missing = set(UNCHEATABLE) - set(info)
    if missing:
        raise SystemExit(f"uncheatable subsets missing upstream: {sorted(missing)}")
    return info


def fetch_paloma(out, token):
    from huggingface_hub import snapshot_download

    snapshot_download("allenai/paloma", repo_type="dataset", local_dir=out, token=token,
                      allow_patterns=[f"{d}/val/*" for d in PALOMA.values()])
    return {name: sorted(str(p.relative_to(out)) for p in (out / d / "val").glob("*.jsonl*"))
            for name, d in PALOMA.items()}


def read_texts(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)["text"]


def interleave(files):
    """Documents round-robin across files: a prefix of the set covers every file (domain)."""
    iterators = [read_texts(f) for f in files]
    while iterators:
        alive = []
        for it in iterators:
            text = next(it, None)
            if text is not None:
                alive.append(it)
                yield text
        iterators = alive


def tokenize_set(files, out, tokenizer, max_tokens):
    if out.exists() and out.with_suffix(".json").exists():
        return json.loads(out.with_suffix(".json").read_text())
    eos = tokenizer.convert_tokens_to_ids("<|endoftext|>")  # training's separator (151643), not <|im_end|>
    ids, documents, chars, batch = [], 0, 0, []

    def flush():
        nonlocal documents
        for row in tokenizer(batch, add_special_tokens=False)["input_ids"]:
            ids.extend([eos, *row])
        documents += len(batch)
        batch.clear()

    for text in interleave(files):
        batch.append(text)
        chars += len(text)
        if len(batch) == 256:
            flush()
            if len(ids) >= max_tokens:
                break
    if batch:
        flush()
    tokens = np.asarray(ids[:max_tokens], dtype=np.uint32)
    tokens.tofile(out.with_suffix(".tmp"))
    out.with_suffix(".tmp").replace(out)
    meta = {"dtype": "uint32", "tokens": len(tokens), "documents": documents, "chars": chars,
            "eos_id": eos, "tokenizer": tokenizer.name_or_path, "files": [str(f) for f in files]}
    out.with_suffix(".json").write_text(json.dumps(meta))
    return meta


def fetch_tasks(tasks):
    """Instantiate each lm-eval task once, which downloads its dataset into HF_HOME."""
    from lm_eval.tasks import TaskManager, get_task_dict

    manager, status = TaskManager(), {}
    for name in dict.fromkeys(t for t, _ in tasks):
        started = time.time()
        try:
            get_task_dict([name], manager)
            status[name] = "ok"
        except Exception as error:  # Keep going: report every task that cannot load.
            status[name] = f"{type(error).__name__}: {str(error)[:300]}"
        print(f"[fetch] task {name}: {status[name]} ({time.time() - started:.0f}s)", flush=True)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", default=os.environ.get("OHARA_EVAL_CACHE", "eval_cache"))
    parser.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--max-tokens", type=int, default=8_000_000, help="tokens kept per ppl set")
    parser.add_argument("--skip-tasks", action="store_true")
    args = parser.parse_args()
    cache = Path(args.cache).resolve()
    os.environ["HF_HOME"] = str(cache / "hf")
    for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[var] = "0"
    token = os.environ.get("HF_TOKEN")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    manifest = {"time": time.time(), "tokenizer": args.tokenizer}
    manifest["uncheatable"] = fetch_uncheatable(cache / "raw" / "uncheatable")
    try:
        manifest["paloma"] = fetch_paloma(cache / "raw" / "paloma", token)
    except Exception as error:  # Gated: the token's account must be granted access on the Hub.
        manifest["paloma"], manifest["paloma_error"] = {}, f"{type(error).__name__}: {str(error)[:300]}"
        print(f"[fetch] paloma skipped: {manifest['paloma_error']}", flush=True)
    (cache / "ppl").mkdir(parents=True, exist_ok=True)
    sets = {f"paloma/{n}": [cache / "raw" / "paloma" / f for f in files] for n, files in manifest["paloma"].items()}
    sets |= {f"uncheatable_eval/{n}": [cache / "raw" / "uncheatable" / f"{n}.jsonl"] for n in UNCHEATABLE}
    manifest["ppl"] = {}
    for name, files in sets.items():
        meta = tokenize_set(files, cache / "ppl" / f"{name.replace('/', '__')}.bin", tokenizer, args.max_tokens)
        manifest["ppl"][name] = {k: meta[k] for k in ("tokens", "documents")}
        print(f"[fetch] {name}: {meta['tokens']:,} tokens, {meta['documents']:,} documents", flush=True)
    if not args.skip_tasks:
        manifest["tasks"] = fetch_tasks(harness_tasks())
    (cache / "manifest.json").write_text(json.dumps(manifest, indent=1))
    failed = {k: v for k, v in manifest.get("tasks", {}).items() if v != "ok"}
    print(f"[fetch] done; {len(failed)} task(s) failed: {failed}" if failed else "[fetch] done", flush=True)


if __name__ == "__main__":
    main()
