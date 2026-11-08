"""Chat-mode multiple choice with reasoning: MMLU-Pro (10 options) and GPQA-Diamond (4, shuffled).

Same prompt as the chat ``mmlu`` task (simple-evals style: think step by step, last line
``Answer: $LETTER``), greedy, ``max_new_tokens`` per reasoning effort capped at 8192 (like ``mmlu``).

- ``mmlu_pro_chat``: ``TIGER-Lab/MMLU-Pro`` test (12,032), 0-shot; lite = a seeded 1000 subset.
- ``gpqa``: GPQA-Diamond (198). From ``Idavidrein/gpqa`` ``gpqa_diamond.csv`` when the account has
  access to the gated repo (options shuffled per item with a fixed seed from ``Record ID``), else
  from the ungated mirror ``fingertap/GPQA-Diamond`` (same 198 questions; options already shuffled
  once and appended as ``A. ...`` lines, which are parsed back out). ``results.json`` records which.

Metric ``acc`` (headline); ``acc_<category>`` for MMLU-Pro; token efficiency comes from the runner.
"""

from __future__ import annotations

import csv
import random
import re
from dataclasses import dataclass

from . import math_grade
from .data import find, records

LETTERS = "ABCDEFGHIJ"
PROMPT = ("Answer the following multiple choice question. The last line of your response should be of the "
          "following format: 'Answer: $LETTER' (without quotes) where LETTER is one of {letters}. Think step by "
          "step before answering.\n\n{question}\n\n{options}")
GPQA_REPO = "Idavidrein/gpqa"
GPQA_MIRROR = "fingertap/GPQA-Diamond"  # checked 2026-11-06: 198 rows, columns question / answer
MMLU_PRO_REPO = "TIGER-Lab/MMLU-Pro"


def choice_letter(text, letters):
    """The answer letter of a chat response: last ``Answer: X`` (also ``answer is (X)``, bold, boxed),
    else a boxed letter, else the last standalone letter on the last line; ``None`` if none."""
    text = text or ""
    allowed = re.escape(letters)
    found = re.findall(rf"(?i)answer\s*(?:is)?\s*[:：]?\s*\**\s*\$?\(?\\?(?:boxed\{{)?(?:\\text\{{)?([{allowed}])\b", text)
    found = [f.upper() for f in found if f.upper() in letters]
    if found:
        return found[-1]
    boxed = math_grade.last_boxed(text)
    if boxed:
        match = re.fullmatch(rf"\s*\(?([{allowed}])\)?\s*", re.sub(r"\\text\{(.*?)\}", r"\1", boxed))
        if match:
            return match.group(1)
    last = text.strip().split("\n")[-1] if text.strip() else ""
    letters_found = re.findall(rf"\b([{allowed}])\b", last)
    return letters_found[-1] if letters_found else None


def _load_mmlu_pro(cache):
    rows = records(cache, MMLU_PRO_REPO, "data/test-*.parquet")
    return [{"id": f"mmlu_pro/{r['question_id']}", "question": r["question"], "options": list(r["options"]),
             "gold": LETTERS[int(r["answer_index"])], "category": r["category"]} for r in rows]


MIRROR_OPTIONS = re.compile(r"\n\nA\. (.*?)\nB\. (.*?)\nC\. (.*?)\nD\. (.*)\Z", re.S)


def _load_gpqa_mirror(cache):
    out = []
    for k, row in enumerate(records(cache, GPQA_MIRROR, "test/*.parquet")):
        match = MIRROR_OPTIONS.search(row["question"])
        if not match:
            raise ValueError(f"{GPQA_MIRROR} row {k}: no trailing A./B./C./D. options")
        out.append({"id": f"gpqa_mirror/{k}", "question": row["question"][:match.start()].strip(),
                    "options": [o.strip() for o in match.groups()], "gold": row["answer"].strip(), "category": ""})
    return out


def _load_gpqa(cache):
    try:
        paths = find(cache, GPQA_REPO, "gpqa_diamond.csv")
    except FileNotFoundError:
        return _load_gpqa_mirror(cache)
    out = []
    for path in paths:
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                options = [row["Correct Answer"], row["Incorrect Answer 1"], row["Incorrect Answer 2"],
                           row["Incorrect Answer 3"]]
                options = [o.strip() for o in options]
                order = list(range(4))
                random.Random(f"gpqa:{row['Record ID']}").shuffle(order)
                out.append({"id": f"gpqa/{row['Record ID']}", "question": row["Question"].strip(),
                            "options": [options[k] for k in order], "gold": LETTERS[order.index(0)],
                            "category": row.get("High-level domain") or ""})
    return out


@dataclass
class ChatMCTask:
    name: str
    key: str
    loader: object
    modes: tuple = ("chat",)
    math_code: bool = False

    def load(self, cache):
        return self.loader(cache)

    def texts(self, item):
        return item["question"] + "\n" + "\n".join(item["options"])

    def variants(self, ctx, efforts, extras, budgets):
        from .tasks import chat_variants

        return chat_variants(efforts, cap=8192)

    def prompt(self, item):
        letters = LETTERS[:len(item["options"])]
        options = "\n".join(f"{letter}) {option}" for letter, option in zip(letters, item["options"]))
        return PROMPT.format(letters=letters, question=item["question"], options=options)

    def run(self, ctx, items, variant):
        from .tasks import generate_chat, mean, record

        outs = generate_chat(ctx, [[{"role": "user", "content": self.prompt(i)}] for i in items], variant)
        recs, by_category = [], {}
        for item, samples in zip(items, outs):
            for s, out in enumerate(samples):
                letter = choice_letter(out.get("content"), LETTERS[:len(item["options"])])
                correct = letter == item["gold"]
                recs.append(record(item["id"], s, out, answer=letter, gold=item["gold"], correct=correct,
                                   category=item["category"]))
                by_category.setdefault(item["category"], []).append(correct)
        metrics = {"acc": mean(r["correct"] for r in recs)}
        if len(by_category) > 1:
            metrics |= {f"acc_{c.replace(' ', '_')}": mean(v) for c, v in sorted(by_category.items())}
        return recs, metrics, "acc"


SOURCES = {GPQA_REPO: ["gpqa_diamond.csv"], GPQA_MIRROR: ["test/*.parquet"], MMLU_PRO_REPO: ["data/test-*.parquet"]}
REGISTRY = {"mmlu_pro_chat": ChatMCTask("mmlu_pro_chat", "mmlu_pro_chat", _load_mmlu_pro),
            "gpqa": ChatMCTask("gpqa", "gpqa", _load_gpqa)}
TIER_COUNTS = {"lite": {"mmlu_pro_chat": 1000, "gpqa": None}, "full": {"mmlu_pro_chat": None, "gpqa": None}}
