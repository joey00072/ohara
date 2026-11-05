"""Eval suites: Marin's pretraining evals (ref/marin @ b1d64c1) plus our held-out bpb, in two tiers.

Task lists and few-shot counts are copied from Marin; the source of each list is cited below.
A suite is one ``evaluate.py`` process (one GPU); a tier is the set of suites a checkpoint gets.

- ``fast`` (periodic checkpoints): ``bpb`` (our val shards), ``ppl_fast`` (Paloma + Uncheatable
  Eval, capped tokens per set) and ``mc_fast`` (5 cheap CORE tasks, Marin's shots).
- ``full`` (milestones, pre-decay, final): Marin's ``base_model_evals`` groups + ``CORE_TASKS``
  + full Paloma / Uncheatable Eval bpb + our val bpb.
"""

from __future__ import annotations

MARIN = "ref/marin @ b1d64c1"
TASK_CONFIGS = "experiments/evals/task_configs.py"


def task(name, shots, alias=None):
    """Marin's ``EvalTaskConfig(name, num_fewshot, task_alias)``; alias defaults to ``<name>_<k>shot``."""
    return {"task": name, "shots": shots, "alias": alias or f"{name}_{shots}shot"}


# task_configs.py CORE_TASKS: the DCLM CORE subset Marin runs in training (EvalSuite(CORE_TASKS,
# every=10000), experiments/tutorials/*.py) and in core_evals()/base_model_evals() (evals.py).
CORE = [
    task("agieval_lsat_ar", 3), task("arc_easy", 10), task("arc_challenge", 10), task("boolq", 10),
    task("commonsense_qa", 10), task("copa", 0), task("hellaswag", 0), task("hellaswag", 10),
    task("lambada_openai", 0), task("openbookqa", 0), task("piqa", 10), task("wsc273", 0),
    task("winogrande", 0),
]
# CORE_TASKS_PLUS_LEADERBOARD = leaderboard_bbh 3-shot + leaderboard_gpqa 0-shot + CORE.
LEADERBOARD = [task("leaderboard_bbh", 3, "bbh_3shot"), task("leaderboard_gpqa", 0, "gpqa_0shot")]
# MMLU_0_SHOT, MMLU_5_SHOT, MMLU_PRO_5_SHOT (base_model_evals runs each as its own group).
MMLU = [task("mmlu", 0), task("mmlu", 5)]
MMLU_PRO = [task("leaderboard_mmlu_pro", 5, "mmlu_pro_5shot")]
# BASE_GENERATION_TASKS (base_model_evals, run_generation_evals=True).
GENERATION = [task("bbh_cot_fewshot", 3), task("gsm8k_cot", 8), task("nq_open", 0, "nq_open"),
              task("triviaqa", 0, "triviaqa")]
# Fast tier: cheap CORE members at Marin's shots, so they line up with the full-tier numbers.
MC_FAST = [task("hellaswag", 0), task("arc_easy", 10), task("arc_challenge", 10), task("piqa", 10),
           task("winogrande", 0)]

# experiments/datasets/paloma.py _PALOMA_SUBSETS (name -> directory in HF allenai/paloma, val split).
PALOMA = {
    "4chan": "4chan_meta_sep", "c4_100_domains": "c4_100_domains", "c4_en": "c4_en",
    "dolma-v1_5": "dolma-v1_5", "dolma_100_programing_languages": "dolma_100_programing_languages",
    "dolma_100_subreddits": "dolma_100_subreddits", "falcon-refinedweb": "falcon-refinedweb",
    "gab": "gab", "m2d2_s2orc_unsplit": "m2d2_s2orc_unsplit",
    "m2d2_wikipedia_unsplit": "m2d2_wikipedia_unsplit", "manosphere_meta_sep": "manosphere_meta_sep",
    "mc4": "mc4", "ptb": "ptb", "redpajama": "redpajama",
    "twitterAAE_HELM_fixed": "twitterAAE_HELM_fixed", "wikitext_103": "wikitext_103",
}
# experiments/datasets/uncheatable.py UNCHEATABLE_SUBSETS (GitHub ziqing-huang/uncheatable_eval,
# data/, newest dump per benchmark as in marin/datakit/download/uncheatable_eval.py).
UNCHEATABLE = ["wikipedia_english", "github_python", "github_cpp", "bbc_news", "arxiv_physics",
               "arxiv_computer_science", "ao3_english"]
# Marin evaluates both as weight-0 validation sets every steps_per_eval=1000 steps
# (experiments/grug/moe/launch.py, experiments/ferries/daily.py), logged as eval/<tag>/bpb.
PPL_SETS = [f"paloma/{s}" for s in PALOMA] + [f"uncheatable_eval/{s}" for s in UNCHEATABLE]

# Our stage-1 + decay sources (W4 val shards, $OHARA_AR/data/tokens/<source>/val/000000.bin).
VAL_SOURCES = ["dclm", "fineweb_edu", "pdfs", "arxiv", "pes2o", "wiki", "stackexchange", "books",
               "stack_edu", "code_web", "finemath", "megamath_web_pro", "finemath_4plus", "dolmino"]

SUITES = {
    # kind "bpb": native bits-per-byte on token files; "harness": lm-eval tasks.
    "bpb": {"kind": "bpb", "sets": "val", "max_tokens": 1_000_000},
    "ppl_fast": {"kind": "bpb", "sets": "ppl", "max_tokens": 250_000},
    "ppl": {"kind": "bpb", "sets": "ppl", "max_tokens": 4_000_000},
    "mc_fast": {"kind": "harness", "tasks": MC_FAST},
    "core": {"kind": "harness", "tasks": CORE},
    "leaderboard": {"kind": "harness", "tasks": LEADERBOARD},
    "mmlu": {"kind": "harness", "tasks": MMLU},
    "mmlu_pro": {"kind": "harness", "tasks": MMLU_PRO},
    "gen_bbh": {"kind": "harness", "tasks": GENERATION[:1]},
    "gen_qa": {"kind": "harness", "tasks": GENERATION[1:]},
    # Not Marin: stage-2 long context (RULER NIAH at --metadata max_seq_lengths) and a CPU smoke test.
    "long": {"kind": "harness", "tasks": [task(t, None, t) for t in
                                          ("niah_single_1", "niah_single_2", "niah_multikey_1")]},
    "smoke": {"kind": "harness", "tasks": [task("arc_easy", 0), task("piqa", 0)], "limit": 8},
}

TIERS = {
    "fast": ["bpb", "ppl_fast", "mc_fast"],
    "full": ["bpb", "ppl", "core", "leaderboard", "mmlu", "mmlu_pro", "gen_bbh", "gen_qa"],
}

# Marin tasks whose eval splits are not in data.md's decontamination list (HellaSwag, PIQA, ARC,
# WinoGrande, MMLU, GSM8K, MATH, HumanEval, MBPP): add them to the next pass of
# scripts/data/decontam.py. task -> (HF dataset, config, split lm-eval scores).
DECONTAMINATE_NEXT = {
    "agieval_lsat_ar": ("hails/agieval-lsat-ar", None, "test"),
    "boolq": ("aps/super_glue", "boolq", "validation"),
    "commonsense_qa": ("tau/commonsense_qa", None, "validation"),
    "copa": ("aps/super_glue", "copa", "validation"),
    "lambada_openai": ("EleutherAI/lambada_openai", "default", "test"),
    "openbookqa": ("allenai/openbookqa", "main", "test"),
    "wsc273": ("lighteval/winograd_wsc", "wsc273", "test"),
    "leaderboard_bbh, bbh_cot_fewshot": ("SaylorTwift/bbh", "<27 subtasks>", "test"),
    "leaderboard_gpqa": ("Idavidrein/gpqa", "gpqa_{main,diamond,extended}", "train"),
    "leaderboard_mmlu_pro": ("TIGER-Lab/MMLU-Pro", None, "test"),
    "nq_open": ("google-research-datasets/nq_open", None, "validation"),
    "triviaqa": ("mandarjoshi/trivia_qa", "rc.nocontext", "validation"),
}


def harness_tasks(suites=None):
    """Every (task, shots) the given harness suites run (default: all Marin suites)."""
    names = suites or [s for t in TIERS.values() for s in t]
    return sorted({(t["task"], t["shots"]) for s in dict.fromkeys(names)
                   if SUITES[s]["kind"] == "harness" for t in SUITES[s]["tasks"]},
                  key=lambda x: (x[0], x[1] or 0))
