"""Pretraining sources and stage mixtures (see docs/pretrain/data.md for the rationale).

A source is one or more (HF dataset repo, directory, glob) entries; ``text`` is the column or
JSON key holding the document. Files are listed once, sorted, shuffled with a fixed seed and
frozen in ``<root>/<source>/files.json`` (with the repo revision), so parts are reproducible.
"""

B = 10**9

SOURCES = {
    # ---- web ----
    "dclm": dict(files=[("mlfoundations/dclm-baseline-1.0", "global-shard_01_of_10", "*.jsonl.zst")]),
    "fineweb_edu": dict(files=[("HuggingFaceFW/fineweb-edu", "sample/350BT", "*.parquet")]),
    # ---- PDFs / academic / reference ----
    "pdfs": dict(files=[("allenai/dolma3_mix-6T", "data", "olmocr_science_pdfs-*/*.jsonl.zst")]),
    "arxiv": dict(files=[("allenai/dolma3_mix-6T", "data/rpj-proofpile-arxiv", "*.jsonl.zst")]),
    "pes2o": dict(files=[("allenai/peS2o", "data/v2", "train-*.json.gz")]),
    "wiki": dict(files=[("allenai/dolma3_mix-6T", "data/dolma1_7-wiki-en", "*.jsonl.zst")]),
    "stackexchange": dict(files=[("common-pile/stackexchange_filtered", "", "*.json.gz")]),
    "books": dict(files=[("common-pile/project_gutenberg_filtered", "", "*.json.gz"),
                         ("common-pile/pre_1929_books_filtered", "", "*.json.gz")]),
    # ---- code ----
    "stack_edu": dict(files=[("allenai/dolma3_mix-6T", "data", "stack_edu-*/*.jsonl.zst")]),
    "code_web": dict(files=[("OpenCoder-LLM/opc-fineweb-code-corpus", "data", "*.parquet")]),
    # ---- math ----
    "finemath": dict(files=[("HuggingFaceTB/finemath", "finemath-3plus", "*.parquet")]),
    "megamath_web_pro": dict(files=[("IFM/MegaMath", "megamath-web-pro", "*.parquet")]),
    # ---- anneal-only (decay phase) ----
    "finemath_4plus": dict(files=[("HuggingFaceTB/finemath", "finemath-4plus", "*.parquet")]),
    "dolmino": dict(files=[("allenai/dolma3_dolmino_mix-100B-1125", "data", "ingredient1-*/*.jsonl.zst")]),
    # Mid-training: the second ~50B sample of the same Dolmino pool (OLMo 3 mixes ingredient1+2).
    "dolmino_i2": dict(files=[("allenai/dolma3_dolmino_mix-100B-1125", "data", "ingredient2-*/*.jsonl.zst")]),
    # ---- long context (natural documents bucketed by length, OLMo tokenizer) ----
    "longmino_32k": dict(files=[("allenai/dolma3_longmino_pool", "data", "*-2e1[45]/*.jsonl.zst")]),
    "longmino_128k": dict(files=[("allenai/dolma3_longmino_pool", "data", "*-2e1[67]/*.jsonl.zst")]),
    "longmino_256k": dict(files=[("allenai/dolma3_longmino_pool", "data", "*-2e1[89]/*.jsonl.zst")]),
}

# Stage 1 (4k): 300B tokens = 210B stable at STAGE1 + 90B WSD decay (last 30%) at DECAY. Weights
# are token fractions. Decay sources shared with stage 1 continue where they stopped (no replay).
STABLE_TOKENS, DECAY_TOKENS = 210 * B, 90 * B
STAGE1 = {
    "dclm": 0.35, "fineweb_edu": 0.26,                                   # web 61%
    "pdfs": 0.05, "arxiv": 0.02, "pes2o": 0.03, "wiki": 0.01,            # academic/reference 16%
    "stackexchange": 0.03, "books": 0.02,
    "stack_edu": 0.13, "code_web": 0.02,                                 # code 15%
    "finemath": 0.05, "megamath_web_pro": 0.03,                          # math 8%
}
# Broad decay (Marin: HQ-heavy cooldowns improved HQ loss, not tasks; keep ~20% DCLM and FLAN-like
# data in moderation). Bounded by what is tokenized: dolmino 14.8B, wiki 2.5B, megamath 10.0B.
DECAY = {
    "dclm": 0.20, "fineweb_edu": 0.21,                                   # web 41% (HQ web also in dolmino)
    "pdfs": 0.05, "arxiv": 0.031, "pes2o": 0.03, "wiki": 0.004,          # academic/reference 16.5%
    "stackexchange": 0.03, "books": 0.02,
    "stack_edu": 0.145, "code_web": 0.02,                                # code 16.5% (+ dolmino code)
    "finemath": 0.04, "finemath_4plus": 0.035, "megamath_web_pro": 0.035,  # math 11% (+ dolmino math)
    "dolmino": 0.15,                                                     # OLMo 3 midtraining mix
}
# Alternative decay mixes for test cooldowns (prepare.py manifest --decay-mix): v1 is the first,
# sharper mix (DCLM 10%, Dolmino 24%; too little Dolmino for a 90B decay, fine for short tests);
# stable keeps the stage-1 mix (LR decay only, the control).
DECAY_MIXES = {
    "default": DECAY,
    "v1": {"dclm": 0.10, "fineweb_edu": 0.20, "pdfs": 0.06, "arxiv": 0.02, "pes2o": 0.03, "wiki": 0.02,
           "stackexchange": 0.03, "books": 0.02, "stack_edu": 0.15, "code_web": 0.02, "finemath": 0.03,
           "finemath_4plus": 0.04, "megamath_web_pro": 0.04, "dolmino": 0.24},
    "stable": STAGE1,
}
# Long-context pools (stage 2, see data.md): tokens to take from each Longmino length bucket.
# Mid-training at 4k (50-100B): the rest of Dolmino ingredient1 beyond the decay's part-001, plus
# ingredient2. Parts are built only when the source is named (prepare.py run --sources ...).
MID = {"dolmino": 35 * B, "dolmino_i2": 52 * B}
# Stage 2 needs 3.75B / 4.0B / 5.6B of them (docs/pretrain/stage2.md); targets keep ~20-40% headroom.
LONG = {"longmino_32k": 4.5 * B, "longmino_128k": 5 * B, "longmino_256k": 7.5 * B}


def _with_replay(long, replay):
    """Long sources + ``replay`` x the DECAY mix (short high-quality data packed at the long length)."""
    mix = {s: replay * w for s, w in DECAY.items()}
    for s, w in long.items():
        mix[s] = mix.get(s, 0) + w
    return mix


# Stage 2 mixes, one manifest each, matching ohara.pretrain.long_context.STAGES (tokens 30B/20B/20B,
# long share 0.6/0.7/0.7).
LONG_MIXES = {
    "long32k": _with_replay({"longmino_32k": 0.50, "books": 0.05, "arxiv": 0.05}, 0.40),
    "long128k": _with_replay({"longmino_128k": 0.55, "longmino_32k": 0.10, "books": 0.05}, 0.30),
    "long256k": _with_replay({"longmino_256k": 0.55, "longmino_128k": 0.10, "books": 0.05}, 0.30),
}
# Mid-training 1 (4k, 100B, code/math/agentic priority). Parts "mid1-000" take files from the END of
# each source's shuffled list (prepare.py run --mid1), so on large sources they are disjoint from the
# stage-1 parts, which were assigned from the front. Small sources simply wrap. dolmino_i2 is all new.
MID1_TOKENS = 100 * B
MID1 = {
    "dolmino_i2": 0.30, "dolmino": 0.12,                                 # OLMo 3 midtraining pool 42%
    "stack_edu": 0.115, "code_web": 0.03,                                # code 14.5% (+ dolmino code)
    "finemath_4plus": 0.05, "megamath_web_pro": 0.046, "finemath": 0.03,  # math 12.6% (+ dolmino math)
    "fineweb_edu": 0.095, "dclm": 0.08,                                  # web 17.5%
    "arxiv": 0.028, "pes2o": 0.008, "pdfs": 0.04, "stackexchange": 0.04,  # academic / QA 11.6%
    "wiki": 0.008, "books": 0.01,                                        # reference 1.8%
}  # broad on purpose: every weight fits the tokenized mid1-000 part (no source repeats)


def mid1_plan():
    """[(source, part, target, cap)]: a val shard and one mid1 part (tokens to reach its weight)."""
    plan = [(s, "val", VAL_TOKENS_PER_SOURCE, VAL_TOKENS_PER_SOURCE) for s in MID1]
    return plan + [(s, "mid1-000", int(MARGIN * MID1_TOKENS * w), None) for s, w in MID1.items()]


SAMPLE_TOKENS = 8 * B  # part-000 of every stage-1 source: the first ~8B tokens at STAGE1 proportions
VAL_TOKENS_PER_SOURCE = 20 * 10**6
MARGIN = 1.03


def needed(source):
    """Tokens a source must supply for all of stage 1 (stable + decay), with a small margin."""
    return int(MARGIN * (STABLE_TOKENS * STAGE1.get(source, 0) + DECAY_TOKENS * DECAY.get(source, 0)))


def parts_plan(sources=None):
    """[(source, part, target tokens, per-shard cap)] in priority order: val, sample, rest.

    Decay-only sources (dolmino, finemath_4plus) and long-context pools get one part; every
    source still gets a val shard. Default: stage 1 + decay sources (long pools only on request).
    """
    explicit = sources
    sources = sources or list(dict.fromkeys([*STAGE1, *DECAY]))
    plan = [(s, "val", VAL_TOKENS_PER_SOURCE, VAL_TOKENS_PER_SOURCE) for s in sources]
    plan += [(s, "part-000", int(SAMPLE_TOKENS * STAGE1[s]), None) for s in sources if s in STAGE1]
    plan += [(s, "part-000", LONG[s], None) for s in sources if s in LONG]
    plan += [(s, "part-001", needed(s) - int(SAMPLE_TOKENS * STAGE1.get(s, 0)), None)
             for s in sources if s not in LONG and needed(s) > 0]
    # Mid-training parts only when a source is named explicitly (not in the default stage-1 plan).
    plan += [(s, "mid-000", MID[s], None) for s in (explicit or []) if s in MID]
    return plan
