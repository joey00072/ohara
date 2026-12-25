"""13-gram decontamination of the tokenized training shards against the eval sets we report.

    python scripts/data/decontam.py evals  --root R --out D        # eval n-grams (login node)
    python scripts/data/decontam.py evals  --root R --out D --suite sft --lcb-start 2025-02-01   # SFT suite
    python scripts/data/decontam.py scan   --root R --out D --task I/N --workers 32
    python scripts/data/decontam.py report --root R --out D        # drop set, removals, counts
    python scripts/data/decontam.py exclude --root R --out D       # D/exclude.json for the loader

Words are recovered from the token ids: a word starts at a token whose first byte is not a
word byte (ASCII letter/digit or any byte >= 0x80), and its hash is a polynomial over its
lower-cased word bytes, so the hash does not depend on how BPE split the word (" Hello",
"\\nHello" and "(Hello" give the same word). N-grams are 13 consecutive words inside one
paragraph (blank-line separated; the whole document if no paragraph has 13 words).

Policy (Marin datakit, ``lib/marin/src/marin/datakit/decon.py``): a document is contaminated
if one paragraph has >= 50% of its 13-grams in the eval set and >= 2 distinct matches (or is
a single 13-gram that matches). Eval n-grams that are common in the corpus (boilerplate:
>= 0.5% of a source's documents, or >= 5e-5 of all documents in >= 3 sources) are ignored.
Contaminated documents are not rewritten out of the shards: ``exclude`` writes their token
ranges and the loader (manifest ``"exclude"``) skips every window that overlaps one.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sources as S  # noqa: E402

EOS_ID = 151643
N = 13
THRESHOLD, MIN_DISTINCT = 0.5, 2
SOURCE_DF, GLOBAL_DF, GLOBAL_DF_SOURCES = 0.005, 5e-5, 3
P = 0x9E3779B97F4A7C15  # word-byte polynomial base (odd)
Q = 0xD6E8FEB86659FD93  # n-gram polynomial base (odd)
MAXLEN = 4096           # word bytes hashed by position; longer words reuse the last power
CHUNK = 1 << 22         # tokens per processing chunk (~0.5 GB per worker)
M64 = (1 << 64) - 1


# ---------------------------------------------------------------- token -> word tables
def _byte_decoder() -> dict[str, int]:
    """Inverse of GPT-2's bytes_to_unicode (the byte-level BPE vocab alphabet)."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def _word_byte(b: int) -> bool:
    return b >= 0x80 or chr(b).isalnum()


START, NN, NL_START, NL_END, LETTER = 1, 2, 4, 8, 16


def token_tables(tokenizer_path) -> dict[str, np.ndarray]:
    """Per token id: flags (starts a word, has a blank line, starts/ends with a newline, has an
    ASCII letter) and the hash and length of its word bytes. Special tokens are word separators."""
    spec = json.loads(Path(tokenizer_path).read_text())
    decode = _byte_decoder()
    pieces = {i: bytes(decode[c] for c in s) for s, i in spec["model"]["vocab"].items()}
    special = {t["id"] for t in spec.get("added_tokens", [])}
    size = max([*pieces, *special]) + 1
    flags = np.full(size, START, np.uint8)
    hashes, lengths = np.zeros(size, np.uint64), np.zeros(size, np.int64)
    for i, raw in pieces.items():
        if i in special or not raw:
            continue
        h, k = 0, 0
        for b in raw:
            if _word_byte(b):
                h = (h + (ord(chr(b).lower()) + 1) * pow(P, k, 1 << 64)) & M64
                k += 1
        hashes[i], lengths[i] = h, k
        flags[i] = ((not _word_byte(raw[0])) * START | (b"\n\n" in raw) * NN
                    | (raw[:1] == b"\n") * NL_START | (raw[-1:] == b"\n") * NL_END
                    | any(chr(b).isalpha() for b in raw if b < 0x80) * LETTER)
    return {"flags": flags, "hash": hashes, "length": lengths}


_POW = np.array([pow(P, k, 1 << 64) for k in range(MAXLEN)], dtype=np.uint64)
_QPOW = np.array([pow(Q, N - 1 - k, 1 << 64) for k in range(N)], dtype=np.uint64)


def _mix(z: np.ndarray) -> np.ndarray:
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def ngrams(tokens: np.ndarray, tables: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """13-gram hashes of a token run of whole documents (each ends with EOS).

    Returns (hashes, unit, unit_doc): the unit (paragraph, or document) of each n-gram and the
    document (index within ``tokens``) of each unit.
    """
    flags = tables["flags"][tokens]
    eos = tokens == EOS_ID
    brk = (flags & NN) != 0
    brk[1:] |= ((flags[1:] & NL_START) != 0) & ((flags[:-1] & NL_END) != 0)
    brk[1:] |= eos[:-1]
    start = ((flags & START) != 0) | brk | eos
    start[0] = True
    lengths = tables["length"][tokens]
    first = np.flatnonzero(start)
    before = np.cumsum(lengths) - lengths
    word_start = before[first]
    offset = before - np.repeat(word_start, np.diff(np.append(first, tokens.size)))
    words = np.add.reduceat(tables["hash"][tokens] * _POW[np.minimum(offset, MAXLEN - 1)], first)
    keep = np.diff(np.append(word_start, before[-1] + lengths[-1])) > 0
    w_eos = eos[first]
    para = np.cumsum(brk[first])[keep]
    doc = (np.cumsum(w_eos) - w_eos)[keep]
    alpha = np.add.reduceat((flags & LETTER) != 0, first)[keep] > 0
    words = words[keep]
    if words.size < N:
        return np.zeros(0, np.uint64), np.zeros(0, np.int64), np.zeros(0, np.int64)
    # Paragraph units; a document whose paragraphs are all shorter than N words is one unit.
    para = np.unique(para, return_inverse=True)[1]
    para_words = np.bincount(para)
    para_doc = np.zeros(para_words.size, np.int64)
    para_doc[para] = doc
    docs, doc_first = np.unique(doc, return_index=True)
    longest = np.zeros(int(eos.sum()) + 1, np.int64)
    longest[docs] = np.maximum.reduceat(para_words[para], doc_first)
    unit = np.where(longest[doc] >= N, para, para_words.size + doc)
    unit_doc = np.concatenate([para_doc, np.arange(longest.size)])
    mixed = _mix(words)
    count = words.size - N + 1
    grams = mixed[:count] * _QPOW[0]
    for k in range(1, N):
        grams += mixed[k:k + count] * _QPOW[k]
    # Only n-grams with a letter (Marin v2: number runs such as "1 2 3 ... 13" are not evidence).
    letters = np.concatenate([[0], np.cumsum(alpha)])
    valid = (unit[:count] == unit[N - 1:]) & (letters[N:] > letters[:count])
    return _mix(grams[valid]), unit[:count][valid], unit_doc


def text_ngrams(texts, tokenizer, tables) -> np.ndarray:
    """Unique 13-gram hashes of eval texts (each text on its own; paragraphs ignored)."""
    out = []
    flat = dict(tables, flags=tables["flags"] & (START | LETTER))
    for enc in tokenizer.encode_batch([t for t in texts if t], add_special_tokens=False):
        out.append(ngrams(np.asarray(enc.ids + [EOS_ID], dtype=np.int64), flat)[0])
    return np.unique(np.concatenate(out)) if out else np.zeros(0, np.uint64)


# ---------------------------------------------------------------- eval sets
def _strip_calc(answer: str) -> str:
    return re.sub(r"<<[^>]*>>", "", answer)


# The frozen post-training eval suite (one {benchmark, id, text} per line; prompts and reference
# solutions): GSM8K, MATH-500, AIME 2024-2026, HumanEval+, MBPP+, LCB (window 2025-02-01), BFCL v3,
# IFEval, MMLU and the 7-task bench. Read in addition to the Hub sources below when present.
POSTTRAIN_EVAL_TEXTS = Path(os.environ.get(
    "OHARA_EVAL_TEXTS", "/data/users/shubham/ohara-ar/eval_cache/posttrain/eval_texts.jsonl"))


def posttrain_eval_items(path: Path = POSTTRAIN_EVAL_TEXTS):
    """(benchmark, [[text], ...]) per benchmark of the frozen eval file; nothing if it is absent."""
    if not Path(path).exists():
        return
    groups: dict[str, list] = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                groups.setdefault("pt_" + r["benchmark"], []).append([r["text"]])
    yield from groups.items()


def posttrain_lcb_ids(path: Path = POSTTRAIN_EVAL_TEXTS) -> list[str]:
    """Problem / contest ids of the frozen LiveCodeBench window (e.g. ``arc196_d``)."""
    if not Path(path).exists():
        return []
    out = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r["benchmark"] == "lcb":
                out.append(r["id"].split("/", 1)[-1])
    return sorted(set(out))


def eval_items(posttrain: bool = True):
    """(task, [texts per item]) for every eval we report (scripts/eval/evaluate.py SUITES and the
    base suite, scripts/eval/base_suite.py), plus the frozen post-training suite file when present
    (``posttrain``; last, so a shared n-gram is attributed to the base task)."""
    from datasets import load_dataset

    def rows(*args, splits):
        for split in splits:
            yield from load_dataset(*args, split=split)

    yield "gsm8k", ([r["question"], r["answer"], _strip_calc(r["answer"]),
                     r["question"] + "\n" + _strip_calc(r["answer"])]
                    for r in rows("openai/gsm8k", "main", splits=["test"]))
    for subject in ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                    "number_theory", "prealgebra", "precalculus"]:
        yield "math", ([r["problem"], r["solution"], r["problem"] + "\n" + r["solution"]]
                       for r in rows("EleutherAI/hendrycks_math", subject, splits=["test"]))
    yield "mmlu", ([r["question"], " ".join([r["question"], *r["choices"]]),
                    r["question"] + " " + r["choices"][r["answer"]]]
                   for r in rows("cais/mmlu", "all", splits=["test", "validation", "dev"]))
    yield "hellaswag", ([r["ctx"], *(r["ctx"] + " " + e for e in r["endings"])]
                        for r in rows("Rowan/hellaswag", splits=["validation", "test"]))
    for config in ["ARC-Easy", "ARC-Challenge"]:
        yield "arc", ([r["question"], *(r["question"] + " " + c for c in r["choices"]["text"])]
                      for r in rows("allenai/ai2_arc", config, splits=["test", "validation"]))
    yield "piqa", ([r["goal"], r["goal"] + " " + r["sol1"], r["goal"] + " " + r["sol2"]]
                   for r in rows("baber/piqa", splits=["validation", "test"]))
    yield "winogrande", ([r["sentence"].replace("_", r["option1"]), r["sentence"].replace("_", r["option2"])]
                         for r in rows("allenai/winogrande", "winogrande_xl", splits=["validation", "test"]))
    yield "humaneval", ([r["prompt"], r["canonical_solution"], r["prompt"] + r["canonical_solution"]]
                        for r in rows("openai/openai_humaneval", splits=["test"]))
    yield "mbpp", ([r["text"], r["code"], "\n".join(r["test_list"]), r["text"] + "\n" + r["code"]]
                   for r in rows("google-research-datasets/mbpp", "full", splits=["test", "validation", "prompt"]))
    # Base suite (scripts/eval/posttrain/{tasks,qa,mc,cruxeval}.py: same repos and splits). Passages are
    # their own tasks, before the items that contain them, so the report shows what passages alone remove.
    boolq = list(rows("aps/super_glue", "boolq", splits=["validation"]))
    yield "boolq_passage", ([r["passage"]] for r in boolq)
    yield "boolq", ([f"{r['passage']}\nQuestion: {r['question']}?\nAnswer:"] for r in boolq)
    drop = list(rows("EleutherAI/drop", splits=["validation"]))
    yield "drop_passage", ([p] for p in dict.fromkeys(r["passage"].strip() for r in drop))
    yield "drop", ([r["question"], r["passage"].strip() + "\n" + r["question"],
                    r["question"] + " " + (", ".join(r["answer"]["spans"]) or r["answer"]["number"])]
                   for r in drop)
    trivia = {r["question_id"]: r for r in rows("mandarjoshi/trivia_qa", "rc.nocontext", splits=["validation"])}
    yield "triviaqa", ([r["question"], r["question"] + "\n" + r["answer"]["value"]] for r in trivia.values())
    yield "nq", ([r["question"], r["question"] + "\n" + r["answer"][0]]
                 for r in rows("google-research-datasets/nq_open", splits=["validation"]))
    for sub in BBH_SUBTASKS:
        yield "bbh", ([r["input"], r["input"] + "\n" + r["target"]] for r in rows("SaylorTwift/bbh", sub, splits=["test"]))
    for sub in AGIEVAL_SUBSETS:
        yield "agieval", ([r["query"], r["query"] + "\n" + "\n".join(r["choices"])]
                          for r in rows(f"hails/agieval-{sub}", splits=["test"]))
    yield "cruxeval", ([r["code"], f"{r['code']}\nassert f({r['input']}) == {r['output']}"]
                       for r in rows("cruxeval-org/cruxeval", splits=["test"]))
    for name, loader in [("mmlu_pro", _mmlu_pro), ("math500", _math500), ("aime", _aime),
                         ("humanevalplus", _humanevalplus), ("mbppplus", _mbppplus)]:
        yield name, loader()
    if posttrain:
        yield from posttrain_eval_items()


BBH_SUBTASKS = (  # scripts/eval/posttrain/qa.py
    "boolean_expressions", "causal_judgement", "date_understanding", "disambiguation_qa", "dyck_languages",
    "formal_fallacies", "geometric_shapes", "hyperbaton", "logical_deduction_five_objects",
    "logical_deduction_seven_objects", "logical_deduction_three_objects", "movie_recommendation",
    "multistep_arithmetic_two", "navigate", "object_counting", "penguins_in_a_table",
    "reasoning_about_colored_objects", "ruin_names", "salient_translation_error_detection", "snarks",
    "sports_understanding", "temporal_sequences", "tracking_shuffled_objects_five_objects",
    "tracking_shuffled_objects_seven_objects", "tracking_shuffled_objects_three_objects", "web_of_lies",
    "word_sorting")
AGIEVAL_SUBSETS = ("lsat-ar", "lsat-lr", "lsat-rc", "logiqa-en", "sat-math", "sat-en", "sat-en-without-passage",
                   "aqua-rat")  # scripts/eval/posttrain/mc.py


# ---------------------------------------------------------------- SFT eval suite (opus_sft_recipe.md §5, §6.2)
# Sources with tau-bench / BFCL lineage are dropped from SFT entirely (until audited).
DROP_SOURCES = {"Salesforce/APIGen-MT-5k": "tau-bench lineage", "nvidia/ToolScale": "tau-bench lineage",
                "Salesforce/xlam-function-calling-60k": "BFCL lineage (APIGen)"}
# The 12 SWE-bench Verified repositories: SFT trajectories from these repos are dropped.
SWE_BENCH_VERIFIED_REPOS = (
    "astropy/astropy", "django/django", "matplotlib/matplotlib", "mwaskom/seaborn", "pallets/flask",
    "psf/requests", "pydata/xarray", "pylint-dev/pylint", "pytest-dev/pytest", "scikit-learn/scikit-learn",
    "sphinx-doc/sphinx", "sympy/sympy")
LCB_WINDOW_START = "2025-02-01"  # frozen by the eval agent (2026-11-06)


def normalize_problem(text: str) -> str:
    """Lower-case alphanumeric words: exact matching robust to LaTeX / spacing / punctuation."""
    return " ".join(re.findall(r"[^\W_]+", text.lower()))  # Unicode alnum; = [a-z0-9]+ on ASCII


def problem_hash(text: str) -> str:
    import hashlib

    return hashlib.blake2b(normalize_problem(text).encode("utf-8", "replace"), digest_size=8).hexdigest()


def lcb_in_window(items, start: str = LCB_WINDOW_START):
    """LiveCodeBench problems whose contest date is on or after ``start`` (YYYY-MM-DD)."""
    return [r for r in items if str(r.get("contest_date") or "")[:10] >= start]


def lcb_contest_ids(items, start: str = LCB_WINDOW_START) -> set:
    return {(str(r.get("platform", "")).lower(), str(r.get("contest_id", ""))) for r in lcb_in_window(items, start)}


def _hub_json_lines(repo: str, pattern: str):
    """Rows of every JSON/JSONL file of a dataset repo matching ``pattern`` (no dataset scripts)."""
    import fnmatch

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    for f in sorted(api.list_repo_files(repo, repo_type="dataset")):
        if not fnmatch.fnmatch(f, pattern):
            continue
        path = hf_hub_download(repo, f, repo_type="dataset")
        with open(path) as fh:
            head = fh.read(1)
            fh.seek(0)
            if head == "[":
                yield from json.load(fh)
            else:
                for line in fh:
                    if line.strip():
                        yield json.loads(line)


def _first_ok(*loaders):
    errors = []
    for fn in loaders:
        try:
            rows = list(fn())
            if rows:
                return rows
        except Exception as e:  # noqa: BLE001
            errors.append(repr(e)[:200])
    raise RuntimeError("; ".join(errors) or "no rows")


def _ds(*args, split="test", **kw):
    from datasets import load_dataset

    return lambda: load_dataset(*args, split=split, **kw)


def _math500():
    return [[r["problem"], r["solution"]] for r in _first_ok(_ds("HuggingFaceH4/MATH-500"))]


def _aime():
    out = []
    for loaders in ((_ds("HuggingFaceH4/aime_2024", split="train"), _ds("Maxwell-Jia/AIME_2024", split="train")),
                    (_ds("MathArena/aime_2025", split="train"), _ds("yentinglin/aime_2025", split="train")),
                    (_ds("MathArena/aime_2026", split="train"),)):
        try:
            rows = _first_ok(*loaders)
        except RuntimeError as e:
            print(f"aime: a year is unavailable: {e}", flush=True)
            continue
        out += [[r.get("problem") or r.get("Problem") or r.get("question")] for r in rows]
    return out


def _amc():
    rows = _first_ok(_ds("math-ai/amc23"), _ds("AI-MO/aimo-validation-amc", split="train"))
    return [[r.get("problem") or r.get("question")] for r in rows]


def _humanevalplus():
    return [[r["prompt"], r["canonical_solution"], r["prompt"] + r["canonical_solution"]]
            for r in _first_ok(_ds("evalplus/humanevalplus"))]


def _mbppplus():
    return [[r["prompt"], r["code"], r["prompt"] + "\n" + r["code"]] for r in _first_ok(_ds("evalplus/mbppplus"))]


_LCB: dict = {}


def _livecodebench(start=None):
    rows = _LCB.get("rows")
    if rows is None:
        rows = _LCB["rows"] = list(_hub_json_lines("livecodebench/code_generation_lite", "test*.jsonl"))
    return [[r["question_content"], r.get("question_title", "") + "\n" + r["question_content"]]
            for r in lcb_in_window(rows, start or _LCB.get("start", LCB_WINDOW_START))]


def _bfcl():
    out = []
    for r in _hub_json_lines("gorilla-llm/Berkeley-Function-Calling-Leaderboard", "*.json"):
        texts = []
        q = r.get("question")
        for turn in (q if isinstance(q, list) else [q]):
            for m in (turn if isinstance(turn, list) else [turn]):
                if isinstance(m, dict) and m.get("content"):
                    texts.append(str(m["content"]))
                elif isinstance(m, str):
                    texts.append(m)
        for fn in r.get("function") or []:
            if isinstance(fn, dict) and fn.get("description"):
                texts.append(fn.get("name", "") + " " + fn["description"])
        if texts:
            out.append(texts)
    return out


def _ifeval():
    return [[r["prompt"]] for r in _first_ok(_ds("google/IFEval", split="train"))]


def _gpqa():
    rows = _first_ok(_ds("Idavidrein/gpqa", "gpqa_diamond", split="train"),
                     _ds("fingertap/GPQA-Diamond"), _ds("hendrydong/gpqa_diamond"))
    out = []
    for r in rows:
        q = r.get("Question") or r.get("question") or r.get("problem")
        ans = r.get("Correct Answer") or r.get("answer") or ""
        out.append([q, f"{q} {ans}"])
    return out


def _mmlu_pro():
    rows = _first_ok(_ds("TIGER-Lab/MMLU-Pro"))
    return [[r["question"], r["question"] + "\n" + "\n".join(str(o) for o in r.get("options") or [])] for r in rows]


def _hmmt():
    out = []
    for repo in ("MathArena/hmmt_feb_2025", "MathArena/hmmt_feb_2026"):
        try:
            out += [[r.get("problem") or r.get("question")] for r in _first_ok(_ds(repo, split="train"))]
        except RuntimeError as e:
            print(f"hmmt: {repo} unavailable: {e}", flush=True)
    return out


def _arena_hard():
    out = []
    for version in ("v0.1", "v2.0"):
        for r in _hub_json_lines("lmarena-ai/arena-hard-auto", f"data/arena-hard-{version}/question.jsonl"):
            text = r.get("prompt") or " ".join(t.get("content", "") for t in r.get("turns") or [])
            if text:
                out.append([text])
    return out


def _alpaca_eval():
    return [[r["instruction"]] for r in _hub_json_lines("tatsu-lab/alpaca_eval", "alpaca_eval.json")]


def _swebench_verified():
    return [[r["problem_statement"], r["patch"]] for r in _first_ok(_ds("princeton-nlp/SWE-bench_Verified"))]


# (name, loader -> list of per-item text lists). "user": problem texts also matched on user turns
# only (short competition problems, §6.2); "exact": normalized-hash exact matching of the first text.
SFT_EVALS = [("math500", _math500), ("aime", _aime), ("amc", _amc), ("humanevalplus", _humanevalplus),
             ("mbppplus", _mbppplus), ("livecodebench", _livecodebench), ("bfcl", _bfcl), ("ifeval", _ifeval),
             ("gpqa_diamond", _gpqa), ("swebench_verified", _swebench_verified), ("mmlu_pro", _mmlu_pro),
             ("hmmt", _hmmt), ("arena_hard", _arena_hard), ("alpaca_eval", _alpaca_eval)]
USER_TURN_EVALS = ("aime", "amc", "math500", "hmmt", "pt_aime24", "pt_aime25", "pt_aime26", "pt_math500")
EXACT_EVALS = ("aime", "amc", "math500", "ifeval", "gsm8k", "humanevalplus", "mbppplus", "gpqa_diamond", "hmmt",
               "mmlu_pro", "arena_hard", "alpaca_eval",
               "pt_aime24", "pt_aime25", "pt_aime26", "pt_math500", "pt_ifeval", "pt_gsm8k", "pt_lcb")


def sft_eval_items(lcb_start: str = LCB_WINDOW_START):
    """Every eval of the post-SFT suite: (task, [texts per item]); the base suite first (GSM8K,
    MATH, MMLU, HumanEval, MBPP, ...). Unavailable evals are reported, not fatal."""
    _LCB["start"] = lcb_start
    have = set()
    for name, items in eval_items():
        have.add(name)
        yield name, items
    have |= {name for name, _ in posttrain_eval_items()}
    covered = {"math500": "pt_math500", "aime": "pt_aime25", "humanevalplus": "pt_humaneval",
               "mbppplus": "pt_mbpp", "livecodebench": "pt_lcb", "bfcl": "pt_bfcl", "ifeval": "pt_ifeval"}
    for name, loader in SFT_EVALS:
        if name in have or covered.get(name) in have:
            continue  # the base suite or the frozen suite file already has this eval
        try:
            items = loader()
        except Exception as e:  # noqa: BLE001
            print(f"WARNING: eval {name} unavailable: {e!r}"[:400], flush=True)
            continue
        yield name, [[t for t in item if t] for item in items]


def build_evals(args):
    from tokenizers import Tokenizer

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(Path(args.root) / "tokenizer.json"))
    tokenizer.encode_special_tokens = True
    tables = token_tables(Path(args.root) / "tokenizer.json")
    hashes, tasks, summary = [], [], {}
    task_names = []
    user_hashes, exact = [], set()
    suite = sft_eval_items(args.lcb_start) if args.suite == "sft" else eval_items()
    for name, items in suite:
        if name not in task_names:
            task_names.append(name)
        n_items = 0
        for texts in items:
            grams = text_ngrams(texts, tokenizer, tables)
            hashes.append(grams)
            if args.suite == "sft" and texts:
                if name in USER_TURN_EVALS:
                    user_hashes.append(text_ngrams(texts[:1], tokenizer, tables))
                if name in EXACT_EVALS:
                    exact.add(problem_hash(texts[0]))
            tasks.append(np.full(grams.size, task_names.index(name), np.int16))
            n_items += 1
        summary.setdefault(name, {"items": 0})["items"] += n_items
        print(f"{name}: {summary[name]['items']} items", flush=True)
    hashes, tasks = np.concatenate(hashes), np.concatenate(tasks)
    order = np.lexsort((tasks, hashes))
    hashes, tasks = hashes[order], tasks[order]
    first = np.concatenate([[True], hashes[1:] != hashes[:-1]])
    for i, name in enumerate(task_names):
        summary[name]["ngrams"] = int(np.unique(hashes[tasks == i]).size)
    np.savez(out / "eval_ngrams.npz", hashes=hashes[first], tasks=tasks[first], names=np.array(task_names))
    (out / "evals.json").write_text(json.dumps(summary, indent=1))
    if args.suite == "sft":
        user = np.unique(np.concatenate(user_hashes)) if user_hashes else np.zeros(0, np.uint64)
        np.savez(out / "user_ngrams.npz", hashes=user, tasks=np.zeros(user.size, np.int16),
                 names=np.array(["competition_math"]))
        (out / "exact_hashes.json").write_text(json.dumps(sorted(exact)))
        lcb_ids = posttrain_lcb_ids()
        if lcb_ids:
            (out / "lcb_window.json").write_text(json.dumps({"start": args.lcb_start, "problems": lcb_ids}))
        elif _LCB.get("rows") is not None:
            ids = sorted(lcb_contest_ids(_LCB["rows"], args.lcb_start))
            (out / "lcb_window.json").write_text(json.dumps({"start": args.lcb_start, "contests": ids}))
    print(f"{int(first.sum())} unique eval 13-grams -> {out / 'eval_ngrams.npz'}")


# ---------------------------------------------------------------- scan
class EvalSet:
    def __init__(self, path):
        data = np.load(path)
        self.hashes, self.tasks, self.names = data["hashes"], data["tasks"], list(data["names"])
        self.bits = np.zeros(1 << 24, np.uint8)  # 2^27-bit prefilter on the top hash bits
        top = (self.hashes >> np.uint64(37)).astype(np.int64)
        np.bitwise_or.at(self.bits, top >> 3, (1 << (top & 7)).astype(np.uint8))

    def member(self, grams: np.ndarray) -> np.ndarray:
        top = (grams >> np.uint64(37)).astype(np.int64)
        hit = (self.bits[top >> 3] >> (top & 7)) & 1 == 1
        idx = np.flatnonzero(hit)
        pos = np.searchsorted(self.hashes, grams[idx]).clip(max=self.hashes.size - 1)
        hit[idx] = self.hashes[pos] == grams[idx]
        return hit


def _tokens(path: Path) -> np.ndarray:
    """A shard's tokens, memory-mapped (empty upstream files give empty shards: no mmap)."""
    return np.memmap(path, dtype="<u4", mode="r") if path.stat().st_size else np.zeros(0, "<u4")


def scan_shard(path: Path, tables, evals: EvalSet) -> dict:
    """Units (paragraphs) with >= 1 eval 13-gram: their document, n-gram count and matches."""
    tokens = _tokens(path)
    ends = np.flatnonzero(tokens == EOS_ID) + 1
    out = {"doc": [], "feats": [], "nhits": [], "hits": []}
    lo = d0 = 0
    while d0 < ends.size:
        d1 = max(int(np.searchsorted(ends, ends[d0 - 1] + CHUNK if d0 else CHUNK, side="right")), d0 + 1)
        hi = int(ends[d1 - 1])
        grams, unit, unit_doc = ngrams(np.asarray(tokens[lo:hi]), tables)
        if grams.size:
            hit = evals.member(grams)
            if hit.any():
                feats = np.bincount(unit)
                hit_units = unit[hit]
                order = np.argsort(hit_units, kind="stable")
                units, counts = np.unique(hit_units[order], return_counts=True)
                out["doc"].append(unit_doc[units] + d0)
                out["feats"].append(feats[units])
                out["nhits"].append(counts)
                out["hits"].append(grams[hit][order])
        lo, d0 = hi, d1
    arrays = {k: np.concatenate(v) if v else np.zeros(0, np.uint64 if k == "hits" else np.int64)
              for k, v in out.items()}
    arrays["docs"] = np.array(ends.size)
    return arrays


_STATE = {}


def _scan_task(task):
    path, dest = task
    if "tables" not in _STATE:
        _STATE["tables"] = token_tables(_STATE["tokenizer"])
        _STATE["evals"] = EvalSet(_STATE["evals_path"])
    result = scan_shard(Path(path), _STATE["tables"], _STATE["evals"])
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.stem + ".tmp.npz")
    np.savez(tmp, **result)
    tmp.replace(dest)
    return str(dest), int(result["docs"]), int(result["doc"].size)


def _init(tokenizer, evals_path):
    _STATE.update(tokenizer=tokenizer, evals_path=evals_path)


def shards(root: Path, sources, parts):
    for s in sources:
        for p in parts:
            directory = root / s / p
            for sidecar in sorted(directory.glob("*.json")):  # every shard the loader reads
                yield s, p, sidecar.with_suffix(".bin")


def scan(args):
    root, out = Path(args.root), Path(args.out)
    index, count = (int(x) for x in args.task.split("/"))
    todo = []
    for i, (s, p, path) in enumerate(shards(root, args.sources.split(","), args.parts.split(","))):
        dest = out / "scan" / s / p / f"{path.stem}.npz"
        if i % count == index and not dest.exists():
            todo.append((str(path), str(dest)))
    print(f"task {index}/{count}: {len(todo)} shards to scan", flush=True)
    with ProcessPoolExecutor(args.workers, initializer=_init,
                             initargs=(str(root / "tokenizer.json"), str(out / "eval_ngrams.npz"))) as pool:
        for dest, docs, units in pool.map(_scan_task, todo, chunksize=1):
            print(f"{dest}: {docs} docs, {units} units with hits", flush=True)


# ---------------------------------------------------------------- report / apply
def decide(scans: dict, docs: dict, evals: EvalSet) -> tuple[np.ndarray, dict]:
    """Boilerplate drop set and the contaminated documents per shard.

    ``scans``: {(source, part, shard): scan arrays}; ``docs``: {source: documents scanned}.
    Returns (dropped n-gram hashes, {(source, part, shard): {doc: {task, ...}}}).
    """
    per_source: dict[str, list] = {}
    for (s, _, _), sc in scans.items():
        if sc["hits"].size:  # (doc, hash) pairs: document frequency counts each document once
            owner = np.repeat(sc["doc"], sc["nhits"]).astype(np.uint64)
            per_source.setdefault(s, []).append(np.unique(np.stack([owner, sc["hits"]]), axis=1)[1])
    drop, spread = [], []
    for s, chunks in per_source.items():
        h, c = np.unique(np.concatenate(chunks), return_counts=True)
        drop.append(h[c >= max(SOURCE_DF * docs[s], 5)])
        spread.append((h, c))
    total_docs = sum(docs.values())
    if spread:
        h_all = np.concatenate([h for h, _ in spread])
        c_all = np.concatenate([c for _, c in spread])
        h, inverse, n_sources = np.unique(h_all, return_inverse=True, return_counts=True)
        df = np.bincount(inverse, weights=c_all)
        drop.append(h[(n_sources >= GLOBAL_DF_SOURCES) & (df >= max(GLOBAL_DF * total_docs, 50))])
    drop_arr = np.unique(np.concatenate(drop)) if drop else np.zeros(0, np.uint64)
    removed = {}
    for key, sc in scans.items():
        units = sc["doc"].size
        if not sc["hits"].size:
            continue
        # Dropped: boilerplate, or no longer in the eval set (scanned before an eval-side filter).
        dropped = np.isin(sc["hits"], drop_arr) | ~evals.member(sc["hits"])
        unit = np.repeat(np.arange(units), sc["nhits"])
        kept_unit, kept_hash = unit[~dropped], sc["hits"][~dropped]
        hits = np.bincount(kept_unit, minlength=units)
        feats = sc["feats"] - np.bincount(unit[dropped], minlength=units)
        pairs = np.unique(np.stack([kept_unit.astype(np.uint64), kept_hash]), axis=1)
        distinct = np.bincount(pairs[0].astype(np.int64), minlength=units)
        bad = (hits > 0) & (hits >= THRESHOLD * np.maximum(feats, 1)) & ((distinct >= MIN_DISTINCT) | (feats == 1))
        if not bad.any():
            continue
        sel = bad[pairs[0].astype(np.int64)]
        pos = np.searchsorted(evals.hashes, pairs[1][sel]).clip(max=evals.hashes.size - 1)
        tasks: dict[int, set] = {}
        for u, t in set(zip(pairs[0][sel].tolist(), evals.tasks[pos].tolist())):
            tasks.setdefault(int(sc["doc"][u]), set()).add(str(evals.names[t]))
        removed[key] = tasks
    return drop_arr, removed


def report(args):
    root, out = Path(args.root), Path(args.out)
    evals = EvalSet(out / "eval_ngrams.npz")
    scans, docs, tokens, missing = {}, {}, {}, 0
    for s, p, path in shards(root, args.sources.split(","), args.parts.split(",")):
        f = out / "scan" / s / p / f"{path.stem}.npz"
        if not f.exists():
            missing += 1
            continue
        sc = dict(np.load(f))
        scans[(s, p, path.stem)] = sc
        docs[s] = docs.get(s, 0) + int(sc["docs"])
        tokens[s] = tokens.get(s, 0) + json.loads(path.with_suffix(".json").read_text())["tokens"]
    if missing and not args.partial:
        raise SystemExit(f"{missing} shards not scanned yet")
    drop, removed = decide(scans, docs, evals)
    shutil.rmtree(out / "remove", ignore_errors=True)  # plans from an earlier report
    per_source, per_task = {}, {}
    for (s, p, shard), tasks in removed.items():
        ps = per_source.setdefault(s, {"docs_removed": 0, "docs_any_hit": 0})
        ps["docs_removed"] += len(tasks)
        for names in tasks.values():
            for t in names:
                per_task.setdefault(t, {}).setdefault(s, 0)
                per_task[t][s] += 1
        path = out / "remove" / s / p / f"{shard}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({str(d): sorted(t) for d, t in sorted(tasks.items())}))
    for (s, _, _), sc in scans.items():
        per_source.setdefault(s, {"docs_removed": 0, "docs_any_hit": 0})["docs_any_hit"] += int(np.unique(sc["doc"]).size)
    for s in per_source:
        per_source[s].update(docs=docs[s], tokens=tokens[s])
    summary = {"policy": {"n": N, "threshold": THRESHOLD, "min_distinct": MIN_DISTINCT, "source_df": SOURCE_DF,
                          "global_df": GLOBAL_DF, "global_df_sources": GLOBAL_DF_SOURCES},
               "boilerplate_ngrams_dropped": int(drop.size), "missing_shards": missing,
               "per_source": per_source, "per_task": per_task}
    (out / "report.json").write_text(json.dumps(summary, indent=1))
    np.save(out / "dropped_ngrams.npy", drop)
    print(json.dumps(summary, indent=1))


def document_ranges(path: Path, docs: list[int]) -> list[list[int]]:
    """Token ranges ``[start, end)`` (EOS included) of documents ``docs`` of one shard."""
    tokens = _tokens(path)
    ends = np.flatnonzero(np.asarray(tokens) == EOS_ID) + 1
    starts = np.concatenate([[0], ends[:-1]])
    return [[int(starts[d]), int(ends[d])] for d in sorted(docs)]


def _ranges_task(task):
    key, path, plan = task
    return key, document_ranges(Path(path), [int(d) for d in json.loads(Path(plan).read_text())])


def exclude(args):
    """Removal list the loader honours (manifest ``"exclude"``): no shard is rewritten.

    Entries of sources not in ``--sources`` are kept from an existing file, so one source can be
    redone alone (e.g. a decay-only source mid-run; ``--base`` starts from another file). Never
    rewrite a file a running manifest uses for sources it has already read: write a new name
    and point a new manifest at it (the loader rejects a changed list for a source in use)."""
    root, out = Path(args.root), Path(args.out)
    dest = out / args.name
    sources = args.sources.split(",")
    base = Path(args.base) if args.base else dest
    old = json.loads(base.read_text()) if base.exists() else {}
    result = {k: v for k, v in old.items() if k.split("/", 1)[0] not in sources}
    todo = []
    for s, p, path in shards(root, sources, args.parts.split(",")):
        plan = out / "remove" / s / p / f"{path.stem}.json"
        if plan.exists():
            todo.append((f"{s}/{p}/{path.stem}", str(path), str(plan)))
    counts: dict = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for key, ranges in pool.map(_ranges_task, todo, chunksize=1):
            result[key] = ranges
            c = counts.setdefault(key.split("/", 1)[0], [0, 0])
            c[0] += len(ranges)
            c[1] += sum(b - a for a, b in ranges)
    tmp = dest.with_name(f".{dest.name}.tmp")
    tmp.write_text(json.dumps(dict(sorted(result.items()))))
    tmp.replace(dest)
    for s, (n, t) in sorted(counts.items()):
        print(f"{s}: {n} documents, {t} tokens excluded", flush=True)
    print(f"wrote {dest}: {len(result)} shards")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["evals", "scan", "report", "exclude"])
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--sources", default=",".join(dict.fromkeys([*S.STAGE1, *S.DECAY])))
    parser.add_argument("--parts", default="part-000,part-001")
    parser.add_argument("--task", default="0/1", help="scan: shards i with i %% N == I")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--partial", action="store_true", help="report: allow unscanned shards")
    parser.add_argument("--name", default="exclude.json", help="exclude: output file name under --out")
    parser.add_argument("--base", default="", help="exclude: keep other sources' entries from this file")
    parser.add_argument("--suite", default="base", choices=["base", "sft"],
                        help="evals: base = pretraining suite; sft = + MATH-500, AIME, AMC, EvalPlus, LCB, BFCL, "
                             "IFEval, GPQA-Diamond, SWE-bench Verified (also user-turn n-grams and exact hashes)")
    parser.add_argument("--lcb-start", default=LCB_WINDOW_START, help="LiveCodeBench window start (YYYY-MM-DD)")
    args = parser.parse_args()
    {"evals": build_evals, "scan": scan, "report": report, "exclude": exclude}[args.command](args)


if __name__ == "__main__":
    main()
