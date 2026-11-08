"""Base-model generative QA and reasoning: TriviaQA, NaturalQuestions-open, DROP, BIG-Bench Hard.

Few-shot text prompts (no chat template; ``generate_base`` adds the ``<|endoftext|>`` document
start), greedy decoding, stop strings. Conventions follow lm-evaluation-harness (0.4.x task yamls)
unless noted:

- ``triviaqa``: ``mandarjoshi/trivia_qa`` ``rc.nocontext`` validation: 17,944 rows, 9,960 unique
  ``question_id`` (rc repeats a question per evidence source); deduplicated here (lm-eval scores
  all rows, double-weighting 7,984 questions). 5-shot from the
  train split, ``"Question: {q}?\\nAnswer: {a}"`` joined by ``"\\n\\n"`` (lm-eval ``triviaqa``,
  including its extra ``?`` after questions that already end in one); stop ``\\n . , Question:``;
  32 new tokens. Exact match after SQuAD normalization (lower case, no punctuation, no articles,
  collapsed whitespace) against any of ``answer.aliases`` + ``answer.normalized_aliases``
  (lm-eval: case + punctuation only, aliases only). Shot answers are ``answer.value`` (lm-eval
  takes ``aliases[0]``, which is sometimes an odd variant such as "Sunset Blvd").
- ``nq``: ``google-research-datasets/nq_open`` validation (3,610). lm-eval ``nq_open``:
  ``"Answer these questions:\\n\\n"`` + 5 train shots ``"Q: {q}?\\nA: {answer[0]}"`` joined by
  ``"\\n"``; stop ``\\n . ,``; 32 new tokens; exact match (SQuAD normalization) against any answer.
- ``drop``: ``EleutherAI/drop`` validation (9,536 rows, all kept; the one repeated ``query_id``
  gets a ``#2`` id suffix; lm-eval's source). 3-shot from train,
  ``"Passage: {passage}\\nQuestion: {question}\\nAnswer: {answer}"`` joined by ``"\\n\\n"`` (the
  OLMES / Llama-3 layout; lm-eval's yaml concatenates ``"{passage} {question}"`` and the target with
  no separator, and renders the shot target from the answer dict's keys, so it is not reproduced);
  stop ``\\n`` and ``Passage:`` (lm-eval stops at ``.``, which cuts decimals); 64 new tokens.
  Metrics: the official DROP number-aware bag-of-words ``f1`` (headline) and ``em``, max over the
  gold answers (``answer`` + every ``validated_answers`` entry, deduplicated; number, else spans,
  else the date), ported from lm-eval ``tasks/drop/utils.py``; the prediction is one span as in
  lm-eval.
- ``bbh``: BIG-Bench Hard, 27 subtasks (``SaylorTwift/bbh``, lm-eval's source; 6,511 items),
  3-shot chain of thought with the original Suzgun et al. ``cot-prompts`` (Hub copy
  ``openeval/BIG-Bench-Hard-cot-prompts``; identical to lm-eval ``bbh_cot_fewshot`` exemplars once
  the one ``"step by step. "`` -> ``"step by step.\\n"`` spacing quirk in ``sports_understanding``
  is normalized, which is done here). Prompt ``{description}\\n\\n{3 shots}\\n\\nQ: {input}\\nA:
  Let's think step by step.\\n``; stop ``\\n\\n`` and ``Q:``; 512 new tokens. Answer: the text after
  the first "the answer is" (case-insensitive, trailing period dropped; an option ``(X)`` /
  label word / number is pulled from its start) = ``strict_match``; when there is none or it is
  not a well-formed option / label / integer, lm-eval's
  ``bbh_cot_zeroshot`` flexible extract (last ``(X)`` or option text for multiple choice, last label
  word, last integer) = ``exact_match`` (headline). Compared case-insensitively after stripping a
  trailing period. Headline: macro mean over subtasks (``exact_match_micro`` is lm-eval's
  size-weighted group number); per-subtask ``<subtask>/exact_match``. Lite tier: a fixed seeded
  sample of 40 per subtask.

Few-shot examples: a fixed seeded sample per item (``random.Random(f"1234:{task}:{item id}")``
over the train split), so an item gets the same shots in every tier and run (lm-eval also draws
random train shots per item, with a sampler seeded once per task).
"""

from __future__ import annotations

import itertools
import random
import re
import string
from dataclasses import dataclass

from .data import find, records

FEWSHOT_SEED = 1234

# Hub revisions checked for the file patterns below (2026-11-06); fetch takes the current sha.
TRIVIAQA_REPO = "mandarjoshi/trivia_qa"  # 0f7faf33a390; validation 7.3 MB, train 55 MB
TRIVIAQA_VALIDATION = "rc.nocontext/validation-*.parquet"
TRIVIAQA_TRAIN = "rc.nocontext/train-*.parquet"
NQ_REPO = "google-research-datasets/nq_open"  # 5dd9790a8300
NQ_VALIDATION = "nq_open/validation-*.parquet"
NQ_TRAIN = "nq_open/train-*.parquet"
DROP_REPO = "EleutherAI/drop"  # 619386fc7ffe
DROP_VALIDATION = "drop_validation.parquet"
DROP_TRAIN = "drop_train.parquet"
BBH_REPO = "SaylorTwift/bbh"  # b5306be6f827 (one <subtask>/test-*.parquet per subtask)
BBH_PROMPTS_REPO = "openeval/BIG-Bench-Hard-cot-prompts"  # 2b3ac0e6196c (<subtask>.txt)

BBH_MC = ("date_understanding", "disambiguation_qa", "geometric_shapes", "hyperbaton",
          "logical_deduction_five_objects", "logical_deduction_seven_objects",
          "logical_deduction_three_objects", "movie_recommendation", "penguins_in_a_table",
          "reasoning_about_colored_objects", "ruin_names", "salient_translation_error_detection", "snarks",
          "temporal_sequences", "tracking_shuffled_objects_five_objects",
          "tracking_shuffled_objects_seven_objects", "tracking_shuffled_objects_three_objects")
BBH_LABELS = {"boolean_expressions": ("True", "False"), "causal_judgement": ("Yes", "No"),
              "formal_fallacies": ("invalid", "valid"), "navigate": ("Yes", "No"),
              "sports_understanding": ("yes", "no"), "web_of_lies": ("Yes", "No")}
BBH_NUMBER = ("multistep_arithmetic_two", "object_counting")
BBH_FREE = ("dyck_languages", "word_sorting")
BBH_SUBTASKS = tuple(sorted(BBH_MC + tuple(BBH_LABELS) + BBH_NUMBER + BBH_FREE))

SOURCES = {
    TRIVIAQA_REPO: [TRIVIAQA_VALIDATION, TRIVIAQA_TRAIN],
    NQ_REPO: [NQ_VALIDATION, NQ_TRAIN],
    DROP_REPO: [DROP_VALIDATION, DROP_TRAIN],
    BBH_REPO: [f"{t}/test-*.parquet" for t in BBH_SUBTASKS],
    BBH_PROMPTS_REPO: [f"{t}.txt" for t in BBH_SUBTASKS],
}

TIER_COUNTS = {
    "lite": {"triviaqa": 2000, "nq": None, "drop": 2000, "bbh": 40},  # bbh: per subtask
    "full": {"triviaqa": None, "nq": None, "drop": None, "bbh": None},
}


def _tasks():
    # Imported lazily: tasks.py imports this module at the end of its own import.
    from . import tasks

    return tasks


def shot_indices(n_pool, k, key):
    """``k`` distinct indices into a pool of ``n_pool`` few-shot rows, fixed per ``key``."""
    return random.Random(f"{FEWSHOT_SEED}:{key}").sample(range(n_pool), min(k, n_pool))


def _read(cache, repo, pattern, columns):
    import pyarrow.parquet as pq

    return [row for path in find(cache, repo, pattern) for row in pq.read_table(path, columns=columns).to_pylist()]


# -- SQuAD-style normalization / exact match ------------------------------------------------------------

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans("", "", string.punctuation)


def normalize_answer(text):
    """SQuAD normalization: lower case, drop punctuation and articles, collapse whitespace."""
    text = (text or "").lower().translate(_PUNCT)
    return " ".join(_ARTICLES.sub(" ", text).split())


def exact_match(prediction, golds):
    pred = normalize_answer(prediction)
    return any(pred == normalize_answer(g) for g in golds)


# -- the short-answer QA tasks (TriviaQA, NQ-open) ------------------------------------------------------


@dataclass
class ShortQATask:
    name: str
    key: str
    shots: int
    max_new_tokens: int
    stop: tuple
    modes: tuple = ("base",)
    math_code: bool = False

    def texts(self, item):
        return item["question"] + "\n" + "\n".join(item["golds"])

    def variants(self, ctx, efforts, extras, budgets):
        return [_tasks().Variant("base", None, self.max_new_tokens)]

    def run(self, ctx, items, variant):
        t = _tasks()
        pool = self.fewshot_pool(ctx.cache)
        prompts = [self.prompt(item, [pool[k] for k in shot_indices(len(pool), self.shots, f"{self.name}:{item['id']}")])
                   for item in items]
        outs = t.generate_base(ctx, prompts, variant, self.stop)
        recs = []
        for item, samples in zip(items, outs):
            for s, out in enumerate(samples):
                answer = (out.get("content") or "").strip()
                recs.append(t.record(item["id"], s, out, answer=answer, gold=item["golds"],
                                     correct=exact_match(answer, item["golds"])))
        return recs, {"exact_match": t.mean(r["correct"] for r in recs)}, "exact_match"


@dataclass
class TriviaQATask(ShortQATask):
    name: str = "triviaqa"
    key: str = "triviaqa"
    shots: int = 5
    max_new_tokens: int = 32
    stop: tuple = ("\n", ".", ",", "Question:")

    def load(self, cache):
        rows = _read(cache, TRIVIAQA_REPO, TRIVIAQA_VALIDATION, ["question", "question_id", "answer"])
        out, seen = [], set()
        for r in rows:
            if r["question_id"] in seen:  # rc rows repeat per evidence source (web / wikipedia)
                continue
            seen.add(r["question_id"])
            answer = r["answer"]
            golds = list(dict.fromkeys(list(answer["aliases"]) + list(answer["normalized_aliases"])))
            out.append({"id": f"triviaqa/{r['question_id']}", "question": r["question"], "golds": golds,
                        "value": answer["value"]})
        return out

    def fewshot_pool(self, cache):
        rows = _read(cache, TRIVIAQA_REPO, TRIVIAQA_TRAIN, ["question", "answer"])
        return [(r["question"], r["answer"]["value"]) for r in rows]

    @staticmethod
    def prompt(item, shots):
        parts = [f"Question: {q}?\nAnswer: {a}" for q, a in shots] + [f"Question: {item['question']}?\nAnswer:"]
        return "\n\n".join(parts)


@dataclass
class NQTask(ShortQATask):
    name: str = "nq"
    key: str = "nq"
    shots: int = 5
    max_new_tokens: int = 32
    stop: tuple = ("\n", ".", ",")

    def load(self, cache):
        rows = records(cache, NQ_REPO, NQ_VALIDATION)
        return [{"id": f"nq/{i}", "question": r["question"], "golds": list(r["answer"])} for i, r in enumerate(rows)]

    def fewshot_pool(self, cache):
        return [(r["question"], r["answer"][0]) for r in records(cache, NQ_REPO, NQ_TRAIN)]

    @staticmethod
    def prompt(item, shots):
        parts = [f"Q: {q}?\nA: {a}" for q, a in shots] + [f"Q: {item['question']}?\nA:"]
        return "Answer these questions:\n\n" + "\n".join(parts)


# -- DROP ---------------------------------------------------------------------------------------------------


def drop_parse_answer(answer):
    """A DROP answer dict -> tuple of strings: the number, else the spans, else the date."""
    if answer["number"] != "":
        return (str(answer["number"]),)
    if list(answer["spans"]):
        return tuple(answer["spans"])
    date = answer["date"]
    return (" ".join([date["day"], date["month"], date["year"]]).strip(),)


def drop_golds(row):
    """``answer`` + every validated answer, parsed and deduplicated (lm-eval ``get_answers``)."""
    validated = row.get("validated_answers") or {"number": []}
    candidates = [row["answer"]] + [{"number": validated["number"][i], "date": validated["date"][i],
                                     "spans": validated["spans"][i]} for i in range(len(validated["number"]))]
    return list(dict.fromkeys(drop_parse_answer(c) for c in candidates))


def _is_number(text):
    try:
        float(text)
        return True
    except ValueError:
        return False


def _drop_normalize(answer):
    tokens = []
    for token in re.split(" |-", answer):
        token = token.lower()
        if not _is_number(token):
            token = "".join(ch for ch in token if ch not in string.punctuation)
        if _is_number(token):
            token = str(float(token))
        token = " ".join(_ARTICLES.sub(" ", token).split())
        if token.strip():
            tokens.append(token)
    return " ".join(tokens).strip()


def _bags(answer):
    spans = list(answer) if isinstance(answer, (list, tuple)) else [answer]
    normalized = [_drop_normalize(s) for s in spans]
    return normalized, [set(n.split()) for n in normalized]


def _bag_f1(predicted, gold):
    intersection = len(gold & predicted)
    precision = intersection / len(predicted) if predicted else 1.0
    recall = intersection / len(gold) if gold else 1.0
    return 0.0 if precision == 0.0 and recall == 0.0 else 2 * precision * recall / (precision + recall)


def _numbers_match(gold, predicted):
    gold_numbers = {w for w in gold if _is_number(w)}
    return not gold_numbers or bool(gold_numbers & {w for w in predicted if _is_number(w)})


def _best_assignment(scores):
    """Max-total-score one-to-one matching of rows to columns -> [(row, col)] (exhaustive; DROP has
    a handful of spans; greedy past 8 on the smaller side)."""
    n_rows, n_cols = len(scores), len(scores[0]) if scores else 0
    if not n_rows or not n_cols:
        return []
    if min(n_rows, n_cols) > 8:
        pairs, used_r, used_c = [], set(), set()
        for _, r, c in sorted(((scores[r][c], r, c) for r in range(n_rows) for c in range(n_cols)), reverse=True):
            if r not in used_r and c not in used_c:
                pairs.append((r, c))
                used_r.add(r)
                used_c.add(c)
        return pairs
    if n_rows <= n_cols:
        best = max(itertools.permutations(range(n_cols), n_rows),
                   key=lambda cols: sum(scores[r][c] for r, c in enumerate(cols)))
        return list(enumerate(best))
    best = max(itertools.permutations(range(n_rows), n_cols),
               key=lambda rows: sum(scores[r][c] for c, r in enumerate(rows)))
    return [(r, c) for c, r in enumerate(best)]


def drop_metrics(predicted, gold):
    """(exact match, F1) of one prediction against one gold answer (official DROP metric)."""
    pred_spans, pred_bags = _bags(predicted)
    gold_spans, gold_bags = _bags(gold)
    em = float(set(pred_spans) == set(gold_spans) and len(pred_spans) == len(gold_spans))
    scores = [[_bag_f1(p, g) if _numbers_match(g, p) else 0.0 for p in pred_bags] for g in gold_bags]
    best = [0.0] * max(len(gold_bags), len(pred_bags))
    for r, c in _best_assignment(scores):
        best[r] = max(best[r], scores[r][c])
    return em, round(sum(best) / len(best), 2)


def drop_score(prediction, golds):
    """Max (em, f1) over the gold answers, skipping empty ones."""
    em = f1 = 0.0
    for gold in golds:
        if not gold[0].strip():
            continue
        e, f = drop_metrics([prediction], gold)
        em, f1 = max(em, e), max(f1, f)
    return em, f1


@dataclass
class DropTask:
    name: str = "drop"
    key: str = "drop"
    shots: int = 3
    max_new_tokens: int = 64
    stop: tuple = ("\n", "Passage:")
    modes: tuple = ("base",)
    math_code: bool = False

    def load(self, cache):
        rows = _read(cache, DROP_REPO, DROP_VALIDATION, ["passage", "question", "query_id", "answer",
                                                         "validated_answers"])
        out, seen = [], {}
        for r in rows:
            n = seen[r["query_id"]] = seen.get(r["query_id"], 0) + 1
            item_id = f"drop/{r['query_id']}" + (f"#{n}" if n > 1 else "")  # one query_id repeats
            out.append({"id": item_id, "passage": r["passage"].strip(), "question": r["question"].strip(),
                        "golds": drop_golds(r)})
        return out

    def texts(self, item):
        return f"{item['passage']}\n{item['question']}\n" + "\n".join(", ".join(g) for g in item["golds"])

    def fewshot_pool(self, cache):
        rows = _read(cache, DROP_REPO, DROP_TRAIN, ["passage", "question", "answer"])
        return [(r["passage"].strip(), r["question"].strip(), ", ".join(drop_parse_answer(r["answer"])))
                for r in rows]

    @staticmethod
    def prompt(item, shots):
        parts = [f"Passage: {p}\nQuestion: {q}\nAnswer: {a}" for p, q, a in shots]
        parts.append(f"Passage: {item['passage']}\nQuestion: {item['question']}\nAnswer:")
        return "\n\n".join(parts)

    def variants(self, ctx, efforts, extras, budgets):
        return [_tasks().Variant("base", None, self.max_new_tokens)]

    def run(self, ctx, items, variant):
        t = _tasks()
        pool = self.fewshot_pool(ctx.cache)
        prompts = [self.prompt(item, [pool[k] for k in shot_indices(len(pool), self.shots, f"drop:{item['id']}")])
                   for item in items]
        outs = t.generate_base(ctx, prompts, variant, self.stop)
        recs = []
        for item, samples in zip(items, outs):
            for s, out in enumerate(samples):
                answer = (out.get("content") or "").strip()
                em, f1 = drop_score(answer, item["golds"])
                recs.append(t.record(item["id"], s, out, answer=answer, gold=[list(g) for g in item["golds"]],
                                     em=em, f1=f1, correct=em == 1.0))
        return recs, {"f1": t.mean(r["f1"] for r in recs), "em": t.mean(r["em"] for r in recs)}, "f1"


# -- BIG-Bench Hard --------------------------------------------------------------------------------------

BBH_QUESTION = "Q: {input}\nA: Let's think step by step.\n"
_ANSWER_IS = re.compile(r"(?i)the answer is[ \t]*(.*)")
_OPTION = re.compile(r"\(([A-Z])\)")


def bbh_fewshot_prompt(text):
    """A Suzgun et al. ``cot-prompts/<task>.txt`` -> the lm-eval ``bbh_cot_fewshot`` prefix
    (description + 3 exemplars, no canary line)."""
    if "-----\n" in text:
        text = text.split("-----\n", 1)[1]
    return text.strip().replace("A: Let's think step by step. ", "A: Let's think step by step.\n")


def bbh_prompt(prefix, question):
    return f"{prefix}\n\n" + BBH_QUESTION.format(input=question)


def _options(question):
    return [(m.group(1), m.group(2).strip()) for m in re.finditer(r"\(([A-Z])\)([^\n(]*)", question)
            if m.group(2).strip()]


def _from_span(span, subtask):
    """Pull the answer out of the text after "the answer is" by subtask type."""
    span = span.strip().strip("*").strip()
    if subtask in BBH_MC:
        m = re.match(r"\(?([A-Za-z])\)(?:\W|$)", span) or re.fullmatch(r"([A-Za-z])\.?", span)
        return f"({m.group(1).upper()})" if m else span.rstrip(".")
    if subtask in BBH_LABELS:
        labels = "|".join(sorted(BBH_LABELS[subtask], key=len, reverse=True))
        m = re.match(rf"(?i)\W*({labels})\b", span)
        return m.group(1) if m else span.rstrip(".")
    if subtask in BBH_NUMBER:
        m = re.match(r"\W*?(-?\d[\d,]*)", span)
        return m.group(1).replace(",", "") if m else span.rstrip(".")
    return span.rstrip(".").strip()


def _flexible(text, subtask, question):
    """lm-eval ``bbh_cot_zeroshot`` flexible-extract fallbacks (last match in the output)."""
    if subtask in BBH_MC:
        found = _OPTION.findall(text)
        if found:
            return f"({found[-1]})"
        best = None
        for letter, option in sorted(_options(question), key=lambda o: len(o[1]), reverse=True):
            at = text.lower().rfind(option.lower())
            if at >= 0 and (best is None or at > best[0]):
                best = (at, letter)
        return f"({best[1]})" if best else None
    if subtask in BBH_LABELS:
        labels = "|".join(sorted(BBH_LABELS[subtask], key=len, reverse=True))
        found = re.findall(rf"(?i)\b({labels})\b", text)
        return found[-1] if found else None
    if subtask in BBH_NUMBER:
        found = re.findall(r"-?\d+", text.replace(",", ""))
        return found[-1] if found else None
    return None


def _well_formed(answer, subtask):
    if subtask in BBH_MC:
        return bool(re.fullmatch(r"\([A-Z]\)", answer))
    if subtask in BBH_LABELS:
        return answer.lower() in {label.lower() for label in BBH_LABELS[subtask]}
    if subtask in BBH_NUMBER:
        return bool(re.fullmatch(r"-?\d+", answer))
    return True


def bbh_extract(text, subtask, question=""):
    """-> (strict, answer): the answer after the first "the answer is", and that answer when it is
    well formed for the subtask (an option / label / integer), else the flexible fallback."""
    text = text or ""
    m = _ANSWER_IS.search(text)
    strict = _from_span(m.group(1), subtask) if m else None
    if strict == "":
        strict = None
    if strict is not None and _well_formed(strict, subtask):
        return strict, strict
    return strict, _flexible(text, subtask, question)


def bbh_canon(answer):
    return " ".join(str(answer).strip().rstrip(".").lower().split()) if answer is not None else None


def bbh_correct(answer, target):
    return answer is not None and bbh_canon(answer) == bbh_canon(target)


@dataclass
class BBHTask:
    name: str = "bbh"
    key: str = "bbh"
    max_new_tokens: int = 512
    stop: tuple = ("\n\n", "Q:")
    subtasks: tuple = BBH_SUBTASKS
    modes: tuple = ("base",)
    math_code: bool = False

    def load(self, cache):
        items = []
        for sub in self.subtasks:
            for i, r in enumerate(records(cache, BBH_REPO, f"{sub}/test-*.parquet")):
                items.append({"id": f"bbh/{sub}/{i}", "subtask": sub, "input": r["input"], "target": r["target"]})
        return items

    def select(self, ctx, items):
        """A fixed seeded subset per subtask (lite keeps every subtask)."""
        count, out = ctx.count(self.key), []
        for sub in self.subtasks:
            out += _tasks().subset([i for i in items if i["subtask"] == sub], count, ctx.seed, f"bbh/{sub}")
        return out

    def texts(self, item):
        return item["input"] + "\n" + item["target"]

    def prompts(self, cache):
        out = {}
        for sub in self.subtasks:
            (path,) = find(cache, BBH_PROMPTS_REPO, f"{sub}.txt")
            out[sub] = bbh_fewshot_prompt(path.read_text())
        return out

    def variants(self, ctx, efforts, extras, budgets):
        return [_tasks().Variant("base", None, self.max_new_tokens)]

    def run(self, ctx, items, variant):
        t = _tasks()
        prefixes = self.prompts(ctx.cache)
        outs = t.generate_base(ctx, [bbh_prompt(prefixes[i["subtask"]], i["input"]) for i in items], variant,
                               self.stop)
        recs = []
        for item, samples in zip(items, outs):
            for s, out in enumerate(samples):
                strict, answer = bbh_extract(out.get("content"), item["subtask"], item["input"])
                recs.append(t.record(item["id"], s, out, subtask=item["subtask"], answer=answer, strict=strict,
                                     gold=item["target"], strict_correct=bbh_correct(strict, item["target"]),
                                     correct=bbh_correct(answer, item["target"])))
        metrics, flexible, strict = {}, [], []
        for sub in self.subtasks:
            mine = [r for r in recs if r["subtask"] == sub]
            if not mine:
                continue
            metrics[f"{sub}/exact_match"] = t.mean(r["correct"] for r in mine)
            metrics[f"{sub}/strict_match"] = t.mean(r["strict_correct"] for r in mine)
            flexible.append(metrics[f"{sub}/exact_match"])
            strict.append(metrics[f"{sub}/strict_match"])
        metrics["exact_match"] = t.mean(flexible)
        metrics["strict_match"] = t.mean(strict)
        metrics["exact_match_micro"] = t.mean(r["correct"] for r in recs)
        return recs, metrics, "exact_match"


REGISTRY = {"triviaqa": TriviaQATask(), "nq": NQTask(), "drop": DropTask(), "bbh": BBHTask()}
