"""Base-model multiple choice by log-likelihood: MMLU-Pro (5-shot) and AGIEval English (0-shot).

- ``mmlu_pro``: ``TIGER-Lab/MMLU-Pro`` test (12,032 questions, 3-10 options A-J). lm-eval
  ``leaderboard_mmlu_pro`` format: ``{question}\\n`` + ``"{L}. {option}\\n"`` per option +
  ``Answer:``; each shot ends with ``" {gold letter}"``, shots and question joined by ``"\\n\\n"``,
  no description line. The candidates are the option letters (continuation ``" A"`` ...), scored by
  sum log-prob (``acc``). Shots: the 5 validation rows of the question's category (the validation
  split is exactly 5 per category, dataset order); lm-eval's leaderboard task instead takes the
  first 5 validation rows for every question (all ``math``). Metrics: ``acc`` (micro, headline),
  ``acc_<category>``, ``acc_macro`` (mean over categories).
- ``agieval``: the 8 English multiple-choice subsets of lm-eval ``agieval_en`` (``hails/agieval-*``;
  ``agieval_math`` is generative and ``gaokao-english`` is the Chinese exam, both skipped).
  0-shot, lm-eval format: context ``{query}`` (ends with ``"A: Among A through E, the answer is"``),
  candidates ``" " + choice`` with the full choice text (``"(A)..."``); ``acc`` (sum log-prob) and
  ``acc_norm`` (log-prob / ``len(choice)`` in characters, lm-eval's ``process_results_mcqa``).
  Metrics per subset, ``acc_macro``, ``acc_norm_macro`` (headline) and ``acc_micro`` (the
  size-weighted lm-eval group number).

Every context starts with ``ctx.doc_prefix()`` (the ``<|endoftext|>`` document start).
"""

from __future__ import annotations

import string
from dataclasses import dataclass

import numpy as np

from ohara.pretrain import bench_eval as be

from .data import records
from .tasks import Variant, mean

MMLU_PRO_REPO = "TIGER-Lab/MMLU-Pro"  # checked at b189ec76 (2026-05-02)
MMLU_PRO_TEST = "data/test-*.parquet"
MMLU_PRO_VALIDATION = "data/validation-*.parquet"
MMLU_PRO_SHOTS = 5

# lm-eval agieval_en minus agieval_math (generative) and gaokao-english (Chinese exam).
AGIEVAL_SUBSETS = ("lsat-ar", "lsat-lr", "lsat-rc", "logiqa-en", "sat-math", "sat-en", "sat-en-without-passage",
                   "aqua-rat")
AGIEVAL_FILES = "data/test-*.parquet"

SOURCES = {
    MMLU_PRO_REPO: [MMLU_PRO_TEST, MMLU_PRO_VALIDATION],
    **{f"hails/agieval-{name}": [AGIEVAL_FILES] for name in AGIEVAL_SUBSETS},
}

TIER_COUNTS = {"lite": {"mmlu_pro": 3000, "agieval": None}, "full": {"mmlu_pro": None, "agieval": None}}


def score_choices(ctx, contexts, choices, *, split=False):
    """Sum log-probs of each continuation in ``choices[i]`` after ``contexts[i]``.

    ``split=False``: lm-eval's ``_encode_pair`` (trailing context whitespace moves into the
    continuation; the continuation tokens are those of ``context + continuation`` past the context).
    ``split=True``: context and continuation are encoded separately (cheap; for short letter
    continuations such as ``" A"`` after ``"Answer:"`` the tokens are the same)."""
    prefix = ctx.doc_prefix()

    def encode(texts):
        return [prefix + list(ctx.tokenizer.encode(t, add_special_tokens=False)) for t in texts]

    if split:
        heads = encode(contexts)
        tails = {c: list(ctx.tokenizer.encode(c, add_special_tokens=False)) for c in {c for cs in choices for c in cs}}
        pairs = [(head, tails[c]) for head, cs in zip(heads, choices) for c in cs]
    else:
        pairs = be.encode_pairs(encode, [(x, c) for x, cs in zip(contexts, choices) for c in cs], ctx.pad_id())
    scores = ctx.engine.loglikelihood(pairs) if pairs else []
    out, offset = [], 0
    for cs in choices:
        out.append(np.array([s for s, _ in scores[offset:offset + len(cs)]], dtype=np.float64))
        offset += len(cs)
    return out


# -- MMLU-Pro -------------------------------------------------------------------------------------------


def mmlu_pro_question(row):
    """lm-eval ``leaderboard_mmlu_pro`` doc_to_text."""
    text = f"{row['question']}\n"
    for i, option in enumerate(row["options"]):
        text += f"{string.ascii_uppercase[i]}. {option}\n"
    return text + "Answer:"


def mmlu_pro_prompt(row, shots):
    return "\n\n".join([mmlu_pro_question(s) + " " + s["answer"] for s in shots] + [mmlu_pro_question(row)])


def _slug(name):
    return name.replace(" ", "_")


@dataclass
class MMLUProTask:
    name: str = "mmlu_pro"
    key: str = "mmlu_pro"
    modes: tuple = ("base",)
    math_code: bool = False

    def load(self, cache):
        shots = {}
        for row in records(cache, MMLU_PRO_REPO, MMLU_PRO_VALIDATION):
            shots.setdefault(row["category"], []).append(row)
        items = []
        for row in records(cache, MMLU_PRO_REPO, MMLU_PRO_TEST):
            items.append({"id": f"mmlu_pro/{row['question_id']}", "category": row["category"],
                          "question": row["question"], "options": list(row["options"]), "answer": row["answer"],
                          "gold": int(row["answer_index"]), "shots": shots.get(row["category"], [])[:MMLU_PRO_SHOTS]})
        return items

    def texts(self, item):
        return item["question"] + "\n" + "\n".join(item["options"])

    def variants(self, ctx, efforts, extras, budgets):
        return [Variant("base", None, 0)]

    def run(self, ctx, items, variant):
        contexts = [mmlu_pro_prompt(i, i["shots"]) for i in items]
        choices = [[" " + string.ascii_uppercase[k] for k in range(len(i["options"]))] for i in items]
        scores = score_choices(ctx, contexts, choices, split=True)
        recs = []
        for item, ll in zip(items, scores):
            pred = int(ll.argmax())
            recs.append({"id": item["id"], "sample": 0, "category": item["category"],
                         "pred": string.ascii_uppercase[pred], "gold": item["answer"], "correct": pred == item["gold"],
                         "logprobs": [round(float(x), 4) for x in ll]})
        metrics = {"acc": mean(r["correct"] for r in recs)}
        per_category = {}
        for category in sorted({r["category"] for r in recs}):
            per_category[f"acc_{_slug(category)}"] = mean(r["correct"] for r in recs if r["category"] == category)
        metrics["acc_macro"] = mean(per_category.values())
        metrics |= per_category
        return recs, metrics, "acc"


# -- AGIEval ------------------------------------------------------------------------------------------


@dataclass
class AGIEvalTask:
    name: str = "agieval"
    key: str = "agieval"
    modes: tuple = ("base",)
    math_code: bool = False
    subsets: tuple = AGIEVAL_SUBSETS

    def load(self, cache):
        items = []
        for subset_ in self.subsets:
            for k, row in enumerate(records(cache, f"hails/agieval-{subset_}", AGIEVAL_FILES)):
                items.append({"id": f"agieval/{subset_}/{k}", "subset": subset_, "query": row["query"],
                              "choices": list(row["choices"]), "gold": [int(g) for g in row["gold"]]})
        return items

    def texts(self, item):
        return item["query"] + "\n" + "\n".join(item["choices"])

    def variants(self, ctx, efforts, extras, budgets):
        return [Variant("base", None, 0)]

    def run(self, ctx, items, variant):
        scores = score_choices(ctx, [i["query"] for i in items], [[" " + c for c in i["choices"]] for i in items])
        recs = []
        for item, ll in zip(items, scores):
            pred = int(ll.argmax())
            pred_norm = int((ll / np.array([float(len(c)) for c in item["choices"]])).argmax())
            recs.append({"id": item["id"], "sample": 0, "subset": item["subset"], "pred": pred, "pred_norm": pred_norm,
                         "gold": item["gold"], "correct": pred in item["gold"],
                         "correct_norm": pred_norm in item["gold"], "logprobs": [round(float(x), 4) for x in ll]})
        metrics, accs, norms = {}, [], []
        for subset_ in self.subsets:
            mine = [r for r in recs if r["subset"] == subset_]
            if not mine:
                continue
            metrics[f"{subset_}/acc"] = mean(r["correct"] for r in mine)
            metrics[f"{subset_}/acc_norm"] = mean(r["correct_norm"] for r in mine)
            accs.append(metrics[f"{subset_}/acc"])
            norms.append(metrics[f"{subset_}/acc_norm"])
        metrics["acc_macro"] = mean(accs)
        metrics["acc_norm_macro"] = mean(norms)
        metrics["acc_micro"] = mean(r["correct"] for r in recs)
        metrics["acc_norm_micro"] = mean(r["correct_norm"] for r in recs)
        return recs, metrics, "acc_norm_macro"


REGISTRY = {"mmlu_pro": MMLUProTask(), "agieval": AGIEvalTask()}
