"""Eval dataset sources, the offline cache and raw readers.

Cache layout (``--cache``, default ``$OHARA_EVAL_POSTTRAIN_CACHE`` or ``$OHARA_AR/eval_cache/posttrain``):

- ``raw/<hf repo id>/<file>``: files exactly as on the Hub (``snapshot_download`` with
  ``allow_patterns``), so every loader reads the original records;
- ``data/lcb.jsonl``: LiveCodeBench problems with decoded test cases (the Hub file stores the
  private tests as base64(zlib(pickle(json))); they are decoded once at fetch time with an
  unpickler that refuses every global, so only plain strings can come out);
- ``tokenizer/``: the Qwen3 tokenizer (``Qwen/Qwen3-0.6B``), for checkpoints without one;
- ``manifest.json``: repo revisions (commit sha) and file lists of what was fetched.

Compute nodes read the cache with ``HF_HUB_OFFLINE=1``; nothing here touches the network
unless ``fetch`` is called.
"""

from __future__ import annotations

import base64
import io
import json
import os
import pickle
import time
import zlib
from pathlib import Path

from . import LCB_FILES

TOKENIZER_REPO = "Qwen/Qwen3-0.6B"
FETCH_WORKERS = 4  # parallel Hub requests per snapshot (the account shares a request cap)
LCB_REPO = "livecodebench/code_generation_lite"
BFCL_REPO = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
BFCL_VERSION = "BFCL_v3"
BFCL_CATEGORIES = ("simple", "multiple", "parallel", "parallel_multiple", "irrelevance", "live_simple",
                   "live_multiple", "live_parallel", "live_parallel_multiple", "live_irrelevance")

# repo -> allow_patterns (dataset repos).
SOURCES = {
    "openai/gsm8k": ["main/test-*.parquet"],
    "HuggingFaceH4/MATH-500": ["test.jsonl"],
    "HuggingFaceH4/aime_2024": ["data/*.parquet"],
    "MathArena/aime_2025": ["data/*.parquet"],
    "MathArena/aime_2026": ["data/*.parquet"],
    "evalplus/humanevalplus": ["data/*.parquet"],
    "openai/openai_humaneval": ["openai_humaneval/*.parquet"],
    "evalplus/mbppplus": ["data/*.parquet"],
    LCB_REPO: list(LCB_FILES),
    BFCL_REPO: [f"{BFCL_VERSION}_{c}.json" for c in BFCL_CATEGORIES]
               + [f"possible_answer/{BFCL_VERSION}_{c}.json" for c in BFCL_CATEGORIES if "irrelevance" not in c],
    "google/IFEval": ["ifeval_input_data.jsonl"],
    "cais/mmlu": ["all/test-*.parquet", "all/dev-*.parquet"],
    # ohara/pretrain/bench_eval.py's default 7 tasks (the in-training bench).
    "Rowan/hellaswag": ["data/validation-*.parquet", "data/train-*.parquet"],
    "allenai/ai2_arc": ["ARC-Easy/test-*.parquet", "ARC-Easy/train-*.parquet",
                        "ARC-Challenge/test-*.parquet", "ARC-Challenge/train-*.parquet"],
    "baber/piqa": ["piqa_validation.parquet", "piqa_train.parquet"],
    "allenai/winogrande": ["winogrande_xl/validation-*.parquet", "winogrande_xl/train-*.parquet"],
    "aps/super_glue": ["boolq/validation-*.parquet", "boolq/train-*.parquet"],
}

# bench_eval TaskSpec (dataset, config, split) -> glob under raw/<dataset>/.
BENCH_FILES = {
    ("Rowan/hellaswag", None): "data/{split}-*.parquet",
    ("allenai/ai2_arc", "ARC-Easy"): "ARC-Easy/{split}-*.parquet",
    ("allenai/ai2_arc", "ARC-Challenge"): "ARC-Challenge/{split}-*.parquet",
    ("baber/piqa", None): "piqa_{split}.parquet",
    ("allenai/winogrande", "winogrande_xl"): "winogrande_xl/{split}-*.parquet",
    ("aps/super_glue", "boolq"): "boolq/{split}-*.parquet",
    ("cais/mmlu", "*"): "all/{split}-*.parquet",
}


def all_sources():
    """``SOURCES`` plus the ``SOURCES`` of the extra base-suite task modules (tasks.EXTRA_MODULES)."""
    from . import tasks

    out = dict(SOURCES)
    for name in tasks.EXTRA_MODULES:
        module = __import__(f"{__package__}.{name}", fromlist=["SOURCES"]) if _has_module(name) else None
        for repo, patterns in getattr(module, "SOURCES", {}).items():
            out[repo] = sorted(set(out.get(repo, [])) | set(patterns))
    return out


def _has_module(name):
    return (Path(__file__).parent / f"{name}.py").exists()


def default_cache():
    if os.environ.get("OHARA_EVAL_POSTTRAIN_CACHE"):
        return Path(os.environ["OHARA_EVAL_POSTTRAIN_CACHE"])
    return Path(os.environ.get("OHARA_AR", "/data/users/shubham/ohara-ar")) / "eval_cache" / "posttrain"


def raw_dir(cache, repo):
    return Path(cache) / "raw" / repo


def find(cache, repo, pattern):
    """Files of ``repo`` matching ``pattern`` in the cache (sorted); raises if none."""
    files = sorted(raw_dir(cache, repo).glob(pattern))
    if not files:
        raise FileNotFoundError(f"no {repo}/{pattern} under {Path(cache) / 'raw'}: run `run_suite.py fetch`")
    return files


def read_records(path):
    """Rows of a ``.parquet``, ``.jsonl`` or JSON-lines ``.json`` file as dicts."""
    path = Path(path)
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pylist()
    with open(path) as f:
        head = f.read(1)
        f.seek(0)
        if path.suffix == ".json" and head == "[":
            return json.load(f)
        return [json.loads(line) for line in f if line.strip()]


def records(cache, repo, pattern):
    return [row for path in find(cache, repo, pattern) for row in read_records(path)]


# -- LiveCodeBench ---------------------------------------------------------------------------------


class _NoGlobals(pickle.Unpickler):
    def find_class(self, module, name):  # noqa: ARG002 - refuse every global: strings only
        raise pickle.UnpicklingError(f"refusing global {module}.{name} in LiveCodeBench test data")


def decode_lcb_tests(blob):
    """LiveCodeBench ``private_test_cases``: JSON text, or base64(zlib(pickle(JSON text)))."""
    try:
        return json.loads(blob)
    except (ValueError, TypeError):
        pass
    text = _NoGlobals(io.BytesIO(zlib.decompress(base64.b64decode(blob.encode("ascii"))))).load()
    if not isinstance(text, str):
        raise ValueError("LiveCodeBench private tests did not decode to a string")
    return json.loads(text)


def lcb_problem(row):
    """One normalized problem: public + private tests in one list (public first)."""
    public = json.loads(row["public_test_cases"]) if row.get("public_test_cases") else []
    private = decode_lcb_tests(row["private_test_cases"]) if row.get("private_test_cases") else []
    metadata = json.loads(row["metadata"]) if isinstance(row.get("metadata"), str) and row["metadata"] else {}
    return {"question_id": row["question_id"], "question_title": row["question_title"],
            "question_content": row["question_content"], "platform": row["platform"],
            "contest_id": row["contest_id"], "contest_date": row["contest_date"],
            "starter_code": row.get("starter_code") or "", "difficulty": row["difficulty"],
            "func_name": metadata.get("func_name"), "n_public": len(public), "tests": public + private}


def process_lcb(cache):
    out = Path(cache) / "data" / "lcb.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(out.with_suffix(".tmp"), "w") as f:
        for name in LCB_FILES:
            for path in find(cache, LCB_REPO, name):
                with open(path) as source:
                    for line in source:
                        if line.strip():
                            f.write(json.dumps(lcb_problem(json.loads(line))) + "\n")
                            count += 1
    out.with_suffix(".tmp").replace(out)
    return count


def lcb_records(cache):
    path = Path(cache) / "data" / "lcb.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"no {path}: run `run_suite.py fetch`")
    return read_records(path)


# -- fetch -----------------------------------------------------------------------------------------


def fetch(cache, *, token=None, repos=None, tokenizer=TOKENIZER_REPO, log=print):
    """Download every source (or ``repos``) into ``cache``; writes ``manifest.json``."""
    from huggingface_hub import HfApi, snapshot_download

    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    manifest_path = cache / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"sources": {}}
    api = HfApi(token=token)
    failed = {}
    for repo, patterns in all_sources().items():
        if repos and repo not in repos:
            continue
        started = time.time()
        try:
            sha = api.dataset_info(repo).sha
            snapshot_download(repo, repo_type="dataset", revision=sha, local_dir=raw_dir(cache, repo),
                              allow_patterns=patterns, token=token, max_workers=FETCH_WORKERS)
            files = sorted(str(p.relative_to(raw_dir(cache, repo))) for pat in patterns
                           for p in raw_dir(cache, repo).glob(pat))
            missing = [pat for pat in patterns if not list(raw_dir(cache, repo).glob(pat))]
            if missing:
                raise FileNotFoundError(f"patterns matched nothing: {missing}")
            manifest["sources"][repo] = {"revision": sha, "files": files, "time": time.time()}
            log(f"[fetch] {repo}@{sha[:8]}: {len(files)} file(s) ({time.time() - started:.0f}s)")
        except Exception as error:  # noqa: BLE001 - report every failure, keep going
            failed[repo] = f"{type(error).__name__}: {str(error)[:300]}"
            log(f"[fetch] {repo} FAILED: {failed[repo]}")
    if (not repos or LCB_REPO in repos) and LCB_REPO not in failed:
        manifest["lcb_problems"] = process_lcb(cache)
        log(f"[fetch] LiveCodeBench: {manifest['lcb_problems']} problems decoded -> data/lcb.jsonl")
    if tokenizer and not repos:
        try:
            snapshot_download(tokenizer, local_dir=cache / "tokenizer", token=token,
                              allow_patterns=["tokenizer*", "vocab.json", "merges.txt", "*config.json"],
                              max_workers=FETCH_WORKERS)
            manifest["tokenizer"] = tokenizer
            log(f"[fetch] tokenizer {tokenizer} -> tokenizer/")
        except Exception as error:  # noqa: BLE001
            failed[tokenizer] = f"{type(error).__name__}: {str(error)[:300]}"
            log(f"[fetch] tokenizer FAILED: {failed[tokenizer]}")
    manifest["failed"] = failed
    manifest["time"] = time.time()
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest
