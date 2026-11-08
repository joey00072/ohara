"""The benchmarks: items, prompts (base few-shot / chat), settings per tier, scoring.

Every task returns, per variant (``base`` for base mode; the reasoning effort, e.g. ``off`` /
``medium`` / ``high@think4096`` in chat mode), a result dict:
``{"task", "variant", "headline", "metrics", "n_items", "n_samples", "config", "efficiency"}`` and
per-sample records (written to ``samples/<task>__<variant>.jsonl`` by the runner).

Settings (``TIERS`` below for item counts):

- chat: the Qwen3 template with a ``reasoning: <effort>`` system line (``ohara.qwen3_chat``);
  greedy, except AIME (avg@k, T=0.6, top-p 0.95); ``max_new_tokens`` per effort
  (``MAX_NEW_TOKENS``); forced thinking budgets (``high`` + ``max_thinking_tokens``) for the
  math/code tasks in the full tier;
- base: no template, an ``<|endoftext|>`` document start then few-shot text, greedy, stop strings:
  GSM8K 8-shot CoT (Wei et al. exemplars, lm-eval ``gsm8k_cot``), MATH-500 and AIME 4-shot
  Minerva (lm-eval ``minerva_math``), HumanEval+/MBPP+ 0-shot completion (EvalPlus prompts),
  MMLU 5-shot and the 7-task in-training bench by log-likelihood (``ohara.pretrain.bench_eval``
  prompts, lm-eval formatting).
"""

from __future__ import annotations

import ast
import json
import os
import random
import re
import time
from dataclasses import dataclass, field

import numpy as np

from ohara.pretrain import bench_eval as be
from ohara.qwen3_chat import ENDOFTEXT

from . import LCB_WINDOW_START, bfcl, ifeval, math_grade, sandbox
from .data import BENCH_FILES, BFCL_REPO, BFCL_VERSION, find, lcb_records, read_records, records
from .engines import chat as chat_call

MAX_NEW_TOKENS = {"off": 4096, "low": 8192, "medium": 16384, "high": 32768, None: 16384}
AIME_SAMPLING = {"temperature": 0.6, "top_p": 0.95}

# Item counts per tier (None = all). Subsets are a fixed seeded sample (sorted back to dataset
# order); LiveCodeBench lite takes the newest problems of the window.
TIERS = {
    "lite": {"gsm8k": 500, "math500": None, "aime24": 0, "aime25": None, "aime26": None, "aime_k": 4,
             "humaneval": None, "mbpp": 200, "lcb": 100, "ifeval": None, "mmlu_chat": 1000, "mmlu_ll": 3000,
             "bench": 1000,
             "bfcl": {"simple": 100, "multiple": 100, "parallel": 100, "parallel_multiple": 100,
                      "irrelevance": 100, "live_simple": 100, "live_multiple": 100}},
    "full": {"gsm8k": None, "math500": None, "aime24": None, "aime25": None, "aime26": None, "aime_k": 16,
             "humaneval": None, "mbpp": None, "lcb": None, "ifeval": None, "mmlu_chat": None, "mmlu_ll": None,
             "bench": None,
             "bfcl": dict.fromkeys(("simple", "multiple", "parallel", "parallel_multiple", "irrelevance",
                                   "live_simple", "live_multiple", "live_parallel", "live_parallel_multiple",
                                   "live_irrelevance"))},
}


@dataclass
class Context:
    engine: object
    tokenizer: object
    cache: str
    tier: str = "lite"
    mode: str = "chat"
    seed: int = 0
    workers: int = 8
    limit: int | None = None  # debug: cap items per task
    log: object = print
    overrides: dict = field(default_factory=dict)  # e.g. {"max_new_tokens": 512}

    def count(self, key):
        value = TIERS[self.tier][key]
        if self.limit is not None:
            value = self.limit if value is None else min(value, self.limit)
        return value

    def doc_prefix(self):
        """The tokenizer's own ``<|endoftext|>`` (151643 for Qwen3; Qwen3.5 has another id), else []."""
        convert = getattr(self.tokenizer, "convert_tokens_to_ids", None)
        token = convert("<|endoftext|>") if convert else None
        if isinstance(token, int) and token != getattr(self.tokenizer, "unk_token_id", None):
            return [token]
        return []

    def pad_id(self):
        return (self.doc_prefix() or [getattr(self.tokenizer, "eos_token_id", None) or ENDOFTEXT])[0]


@dataclass
class Variant:
    name: str  # "base" | effort | "<effort>@think<B>"
    reasoning: str | None = None
    max_new_tokens: int = 1024
    temperature: float = 0.0
    top_p: float = 1.0
    samples: int = 1
    max_thinking_tokens: int | None = None

    def config(self):
        return {k: v for k, v in self.__dict__.items() if k != "name"}


def subset(items, count, seed, key):
    if count is None or count >= len(items):
        return list(items)
    if count <= 0:
        return []
    picked = sorted(random.Random(f"{seed}:{key}").sample(range(len(items)), count))
    return [items[i] for i in picked]


# Default chat decode (SFT thread, coordinator-approved Nov 8; INCIDENTS S23): Qwen3's recommended sampling instead of
# greedy, which loops on the SFT model (IFEval truncation 15.7% off / 20.1% medium greedy -> 1.7% / 3.0% with this +
# presence_penalty 1.0, which posttrain_suite.sbatch sets for chat mode via OHARA_SERVE_PRESENCE_PENALTY). Tasks that
# pass their own sampling (AIME) keep it. OHARA_EVAL_CHAT_DECODE=greedy restores the old greedy default.
CHAT_SAMPLING = {"off": {"temperature": 0.7, "top_p": 0.8}, "think": {"temperature": 0.6, "top_p": 0.95}}


def chat_sampling(effort, sampling):
    if "temperature" in sampling or os.environ.get("OHARA_EVAL_CHAT_DECODE", "sample") == "greedy":
        return sampling
    return {**CHAT_SAMPLING["off" if effort in (None, "off") else "think"], **sampling}


def chat_variants(efforts, budgets=(), budget_effort="high", cap=None, **sampling):
    out = []
    for effort in efforts:
        limit = MAX_NEW_TOKENS.get(effort, MAX_NEW_TOKENS[None])
        out.append(Variant(effort, effort, min(limit, cap or limit), **chat_sampling(effort, sampling)))
    for budget in budgets:
        out.append(Variant(f"{budget_effort}@think{budget}", budget_effort, int(budget) + 4096,
                           max_thinking_tokens=int(budget), **chat_sampling(budget_effort, sampling)))
    return out


def efficiency(records_):
    completion = [r["completion_tokens"] for r in records_ if r.get("completion_tokens") is not None]
    reasoning = [r["reasoning_tokens"] for r in records_ if r.get("reasoning_tokens") is not None]
    out = {}
    if completion:
        out |= {"mean_output_tokens": float(np.mean(completion)), "p90_output_tokens": float(np.percentile(completion, 90)),
                "max_output_tokens": int(max(completion)),
                "truncated_frac": float(np.mean([r.get("finish_reason") == "length" for r in records_]))}
    if reasoning:
        out |= {"mean_reasoning_tokens": float(np.mean(reasoning)), "p90_reasoning_tokens": float(np.percentile(reasoning, 90))}
    return out


# -- generation helpers -------------------------------------------------------------------------------


def generate_chat(ctx, conversations, variant, tools=None):
    """Per conversation, ``variant.samples`` chat outputs."""
    k = variant.samples
    convs = [c for c in conversations for _ in range(k)]
    tools_rep = [t for t in tools for _ in range(k)] if tools is not None else None
    outputs = chat_call(ctx.engine, ctx.tokenizer, convs, tools=tools_rep, reasoning=variant.reasoning,
                        max_new_tokens=ctx.overrides.get("max_new_tokens", variant.max_new_tokens),
                        temperature=variant.temperature, top_p=variant.top_p, seed=ctx.seed,
                        max_thinking_tokens=variant.max_thinking_tokens)
    return [outputs[i * k:(i + 1) * k] for i in range(len(conversations))]


def generate_base(ctx, prompts, variant, stop):
    """Per text prompt, ``variant.samples`` completions as chat-like dicts."""
    k = variant.samples
    prefix = ctx.doc_prefix()
    ids = [prefix + list(ctx.tokenizer.encode(p, add_special_tokens=False)) for p in prompts for _ in range(k)]
    gens = ctx.engine.generate(ids, max_new_tokens=ctx.overrides.get("max_new_tokens", variant.max_new_tokens),
                               temperature=variant.temperature, top_p=variant.top_p, stop_strings=list(stop),
                               seed=ctx.seed)
    outs = []
    for g in gens:
        text = g.text
        for s in stop:  # engines differ on whether the stop string is kept
            if s in text:
                text = text[:text.index(s)]
        outs.append({"content": text, "reasoning_content": None, "tool_calls": None, "text": text,
                     "finish_reason": g.finish_reason,
                     "usage": {"prompt_tokens": g.prompt_tokens, "completion_tokens": g.completion_tokens,
                               "reasoning_tokens": None}})
    return [outs[i * k:(i + 1) * k] for i in range(len(prompts))]


def record(item_id, sample, out, **extra):
    usage = out.get("usage") or {}
    return {"id": item_id, "sample": sample, "output": out.get("content"), "reasoning": out.get("reasoning_content"),
            "finish_reason": out.get("finish_reason"), "completion_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": usage.get("reasoning_tokens"), "prompt_tokens": usage.get("prompt_tokens"), **extra}


def mean(values):
    values = list(values)
    return float(np.mean(values)) if values else 0.0


# -- math ---------------------------------------------------------------------------------------------

GSM8K_SHOTS = [
    ("There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, "
     "there will be 21 trees. How many trees did the grove workers plant today?",
     "There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have "
     "been 21 - 15 = 6. The answer is 6."),
    ("If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?",
     "There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. The answer is 5."),
    ("Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?",
     "Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, "
     "they had 74 - 35 = 39. The answer is 39."),
    ("Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did "
     "Jason give to Denny?",
     "Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8. "
     "The answer is 8."),
    ("Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does he have "
     "now?",
     "Shawn started with 5 toys. If he got 2 toys each from his mom and dad, then that is 4 more toys. 5 + 4 = 9. "
     "The answer is 9."),
    ("There were nine computers in the server room. Five more computers were installed each day, from monday to "
     "thursday. How many computers are now in the server room?",
     "There were originally 9 computers. For each of 4 days, 5 more computers were added. So 5 * 4 = 20 computers "
     "were added. 9 + 20 is 29. The answer is 29."),
    ("Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. How many golf "
     "balls did he have at the end of wednesday?",
     "Michael started with 58 golf balls. After losing 23 on tuesday, he had 58 - 23 = 35. After losing 2 more, he "
     "had 35 - 2 = 33 golf balls. The answer is 33."),
    ("Olivia has $23. She bought five bagels for $3 each. How much money does she have left?",
     "Olivia had 23 dollars. 5 bagels for 3 dollars each will be 5 x 3 = 15 dollars. So she has 23 - 15 dollars "
     "left. 23 - 15 is 8. The answer is 8."),
]

MINERVA_SHOTS = [
    ("Find the domain of the expression  $\\frac{\\sqrt{x-2}}{\\sqrt{5-x}}$.}",
     "The expressions inside each square root must be non-negative. Therefore, $x-2 \\ge 0$, so $x\\ge2$, and "
     "$5 - x \\ge 0$, so $x \\le 5$. Also, the denominator cannot be equal to zero, so $5-x>0$, which gives $x<5$. "
     "Therefore, the domain of the expression is $\\boxed{[2,5)}$.\nFinal Answer: The final answer is $[2,5)$. "
     "I hope it is correct."),
    ("If $\\det \\mathbf{A} = 2$ and $\\det \\mathbf{B} = 12,$ then find $\\det (\\mathbf{A} \\mathbf{B}).$",
     "We have that $\\det (\\mathbf{A} \\mathbf{B}) = (\\det \\mathbf{A})(\\det \\mathbf{B}) = (2)(12) = "
     "\\boxed{24}.$\nFinal Answer: The final answer is $24$. I hope it is correct."),
    ("Terrell usually lifts two 20-pound weights 12 times. If he uses two 15-pound weights instead, how many times "
     "must Terrell lift them in order to lift the same total weight?",
     "If Terrell lifts two 20-pound weights 12 times, he lifts a total of $2\\cdot 12\\cdot20=480$ pounds of "
     "weight.  If he lifts two 15-pound weights instead for $n$ times, he will lift a total of $2\\cdot15\\cdot "
     "n=30n$ pounds of weight.  Equating this to 480 pounds, we can solve for $n$:\n\\begin{align*}\n30n&=480\\\\\n"
     "\\Rightarrow\\qquad n&=480/30=\\boxed{16}\n\\end{align*}\nFinal Answer: The final answer is $16$. I hope it "
     "is correct."),
    ("If the system of equations\n\n\\begin{align*}\n6x-4y&=a,\\\\\n6y-9x &=b.\n\\end{align*}has a solution $(x, y)$ "
     "where $x$ and $y$ are both nonzero, find $\\frac{a}{b},$ assuming $b$ is nonzero.",
     "If we multiply the first equation by $-\\frac{3}{2}$, we obtain\n\n$$6y-9x=-\\frac{3}{2}a.$$Since we also "
     "know that $6y-9x=b$, we have\n\n$$-\\frac{3}{2}a=b\\Rightarrow\\frac{a}{b}=\\boxed{-\\frac{2}{3}}.$$\n"
     "Final Answer: The final answer is $-\\frac{2}{3}$. I hope it is correct."),
]

BOXED_INSTRUCTION = "\nPlease reason step by step, and put your final answer within \\boxed{}."


def gsm8k_prompt(question):
    shots = "\n\n".join(f"Q: {q}\nA: {a}" for q, a in GSM8K_SHOTS)
    return f"{shots}\n\nQ: {question}\nA:"


def minerva_prompt(problem):
    shots = "\n\n".join(f"Problem:\n{p}\n\nSolution:\n{s}" for p, s in MINERVA_SHOTS)
    return f"{shots}\n\nProblem:\n{problem}\n\nSolution:\n"


@dataclass
class MathTask:
    name: str
    key: str  # tier key
    loader: object  # cache -> items [{id, problem, gold}]
    style_base: str
    style_chat: str
    equiv: object
    base_prompt: object
    base_stop: tuple
    base_max_new: int
    aime: bool = False
    modes: tuple = ("base", "chat")
    math_code: bool = True

    def load(self, cache):
        return self.loader(cache)

    def texts(self, item):
        return item["problem"] + "\n" + str(item.get("solution") or item["gold"])

    def variants(self, ctx, efforts, extras, budgets):
        if ctx.mode == "base":
            return [Variant("base", None, self.base_max_new)]
        sampling = dict(samples=ctx.count("aime_k"), **AIME_SAMPLING) if self.aime else {}
        return chat_variants(list(efforts) + list(extras if self.math_code else ()),
                             budgets if self.math_code else (), **sampling)

    def run(self, ctx, items, variant):
        if ctx.mode == "base":
            outs = generate_base(ctx, [self.base_prompt(i["problem"]) for i in items], variant, self.base_stop)
            style = self.style_base
        else:
            conversations = [[{"role": "user", "content": i["problem"] + BOXED_INSTRUCTION}] for i in items]
            outs = generate_chat(ctx, conversations, variant)
            style = self.style_chat
        recs, per_item = [], []
        for item, samples in zip(items, outs):
            hits = []
            for s, out in enumerate(samples):
                answer = math_grade.extract_answer(out.get("content") or "", style)
                if answer is None and ctx.mode == "base" and style == "minerva":
                    answer = math_grade.extract_answer(out.get("content") or "", "boxed")
                correct = bool(self.equiv(answer, item["gold"]))
                hits.append(correct)
                recs.append(record(item["id"], s, out, answer=answer, gold=item["gold"], correct=correct))
            per_item.append(hits)
        k = variant.samples
        metrics = {f"avg@{k}" if k > 1 else "acc": mean(mean(h) for h in per_item)}
        if k > 1:
            metrics[f"pass@{k}"] = mean(any(h) for h in per_item)
        headline = f"avg@{k}" if k > 1 else "acc"
        return recs, metrics, headline


def _load_gsm8k(cache):
    rows = records(cache, "openai/gsm8k", "main/test-*.parquet")
    return [{"id": f"gsm8k/{i}", "problem": r["question"], "gold": math_grade.gsm8k_gold(r["answer"]),
             "solution": r["answer"]} for i, r in enumerate(rows)]


def _load_math500(cache):
    rows = records(cache, "HuggingFaceH4/MATH-500", "test.jsonl")
    return [{"id": r.get("unique_id", f"math500/{i}"), "problem": r["problem"], "gold": r["answer"],
             "solution": r.get("solution"), "level": r.get("level"), "subject": r.get("subject")}
            for i, r in enumerate(rows)]


def _aime_loader(repo, year):
    def load(cache):
        rows = records(cache, repo, "data/*.parquet")
        out = []
        for i, r in enumerate(rows):
            number = r.get("problem_idx") or r.get("id") or i + 1
            out.append({"id": f"aime{year}/{number}", "problem": r["problem"], "gold": str(r["answer"]).strip(),
                        "solution": r.get("solution")})
        return out

    return load


def _gsm8k_equiv(answer, gold):
    if answer is None:
        return False
    if math_grade.is_equiv(answer, gold):
        return True
    number = math_grade.last_number(str(answer))
    return number is not None and math_grade.is_equiv(number, gold)


# -- code ---------------------------------------------------------------------------------------------

CODE_STOP_HUMANEVAL = ("\ndef ", "\nclass ", "\nif __name__", "\nprint(", "\n#", "\nassert", '\n"""', "\n```")
CODE_STOP_MBPP = ("\nif __name__", "\nprint(", "\nassert", '\n"""', "\n```", "\n# Test", "\n# test")
EVALPLUS_INSTRUCTION = ("Please provide a self-contained Python script that solves the following problem in a "
                        "markdown code block:\n```\n{prompt}\n```\n")


def extract_code(text, entry_point=None):
    """The fenced code block with ``def <entry_point>`` (else the last block); the raw text when
    there is no fence. ``if __name__ == "__main__":`` blocks are removed."""
    text = text or ""
    blocks = re.findall(r"```[ \t]*(?:python3?|py|Python)?[ \t]*\n(.*?)```", text, re.S)
    if not blocks:
        tail = re.search(r"```[ \t]*(?:python3?|py|Python)?[ \t]*\n(.*)$", text, re.S)
        blocks = [tail.group(1)] if tail else []
    code = text
    if blocks:
        with_entry = [b for b in blocks if entry_point and re.search(rf"def\s+{re.escape(entry_point)}\s*\(", b)]
        code = (with_entry or blocks)[-1]
    return strip_main(code)


def strip_main(code):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    keep = []
    for node in tree.body:
        if isinstance(node, ast.If) and "__name__" in ast.unparse(node.test):
            continue
        keep.append(node)
    if len(keep) == len(tree.body):
        return code
    lines = code.split("\n")
    removed = [n for n in tree.body if n not in keep]
    drop = set()
    for n in removed:
        drop.update(range(n.lineno - 1, (n.end_lineno or n.lineno)))
    return "\n".join(line for k, line in enumerate(lines) if k not in drop)


def _imports(prompt):
    return "\n".join(line for line in prompt.split("\n") if line.startswith(("import ", "from ")))


@dataclass
class CodeTask:
    name: str
    key: str
    loader: object = None  # cache -> items
    modes: tuple = ("base", "chat")
    math_code: bool = True

    def load(self, cache):
        return self.loader(cache)

    def variants(self, ctx, efforts, extras, budgets):
        if ctx.mode == "base":
            return [Variant("base", None, 768)]
        extra = extras if self.name == "humaneval" else ()
        return chat_variants(list(efforts) + list(extra), budgets if self.name == "humaneval" else ())

    def texts(self, item):
        return item["prompt"] + "\n" + (item.get("solution") or "")

    def run(self, ctx, items, variant):
        if ctx.mode == "base":
            stop = CODE_STOP_HUMANEVAL if self.name == "humaneval" else CODE_STOP_MBPP
            outs = generate_base(ctx, [i["prompt"] for i in items], variant, stop)
        else:
            conversations = [[{"role": "user", "content": EVALPLUS_INSTRUCTION.format(prompt=i["prompt"].strip())}]
                             for i in items]
            outs = generate_chat(ctx, conversations, variant)
        jobs, recs = [], []
        for item, samples in zip(items, outs):
            for s, out in enumerate(samples):
                content = out.get("content") or ""
                if ctx.mode == "base":
                    code = (item["prompt"] + content) if self.name == "humaneval" else content
                else:
                    code = extract_code(content, item.get("entry_point"))
                    if self.name == "humaneval" and not re.search(
                            rf"def\s+{re.escape(item['entry_point'])}\s*\(", code):
                        code = item["prompt"] + code
                    elif self.name == "humaneval":
                        code = _imports(item["prompt"]) + "\n" + code
                jobs.append((item, code))
                recs.append(record(item["id"], s, out, code=code))
        results = sandbox.parallel_map(lambda job: self.grade(*job), jobs, ctx.workers)
        for rec, (plus, base) in zip(recs, results):
            rec.update(correct=plus, plus=plus, base=base)
        metrics = {"pass@1_plus": mean(r["plus"] for r in recs)}
        if any(r["base"] is not None for r in recs):
            metrics["pass@1_base"] = mean(bool(r["base"]) for r in recs)
        return recs, metrics, "pass@1_plus"

    def grade(self, item, code):
        prefix = "\n".join(item.get("test_imports") or [])
        program = f"{prefix}\n{code}\n\n"
        if self.name == "humaneval":
            plus = sandbox.run_program(program + item["test"] + f"\n\ncheck({item['entry_point']})\n",
                                       timeout=120.0).passed
            base = None
            if item.get("base_test"):
                base = sandbox.run_program(program + item["base_test"] + f"\n\ncheck({item['entry_point']})\n",
                                           timeout=30.0).passed
        else:
            plus = sandbox.run_program(program + item["test"] + "\n", timeout=120.0).passed
            base = sandbox.run_program(program + "\n".join(item["test_list"]) + "\n", timeout=30.0).passed
        return plus, base


def _load_humaneval(cache):
    rows = records(cache, "evalplus/humanevalplus", "data/*.parquet")
    try:
        base = {r["task_id"]: r["test"] for r in records(cache, "openai/openai_humaneval", "openai_humaneval/*.parquet")}
    except FileNotFoundError:
        base = {}
    return [{"id": r["task_id"], "prompt": r["prompt"], "entry_point": r["entry_point"], "test": _fix_he_test(r["test"]),
             "base_test": base.get(r["task_id"]), "solution": r["canonical_solution"]} for r in rows]


def _fix_he_test(test):
    """HumanEval/32 (find_zero) in the HF evalplus/humanevalplus copy calls ``_poly`` with swapped
    arguments, so even the canonical solution fails; EvalPlus checks ``|poly(xs, out)| <= atol``."""
    return test.replace("assert _poly(*candidate(*inp), inp) <= 0.0001",
                        "assert abs(_poly(*inp, candidate(*inp))) <= 0.0001")


def _load_mbpp(cache):
    rows = records(cache, "evalplus/mbppplus", "data/*.parquet")
    out = []
    for r in rows:
        prompt = f'"""\n{r["prompt"]}\n{r["test_list"][0]}\n"""\n'
        out.append({"id": f"Mbpp/{r['task_id']}", "prompt": prompt, "test": r["test"], "test_list": r["test_list"],
                    "test_imports": r.get("test_imports") or [], "solution": r["code"], "entry_point": None})
    return out


# -- LiveCodeBench ----------------------------------------------------------------------------------

LCB_SYSTEM = ("You are an expert Python programmer. You will be given a question (problem specification) and will "
              "generate a correct Python program that matches the specification and passes all tests.")
LCB_STARTER = ("You will use the following starter code to write the solution to the problem and enclose your code "
               "within delimiters.")
LCB_STDIN = ("Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on "
             "the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python "
             "program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.")


def lcb_prompt(problem):
    text = f"### Question:\n{problem['question_content']}\n\n"
    if problem["starter_code"]:
        text += f"### Format: {LCB_STARTER}\n```python\n{problem['starter_code']}\n```\n\n"
    else:
        text += f"### Format: {LCB_STDIN}\n```python\n# YOUR CODE HERE\n```\n\n"
    return text + "### Answer: (use the provided format with backticks)\n\n"


@dataclass
class LCBTask:
    name: str = "lcb"
    key: str = "lcb"
    modes: tuple = ("chat",)
    math_code: bool = True

    def load(self, cache):
        rows = [r for r in lcb_records(cache) if r["contest_date"][:10] >= LCB_WINDOW_START]
        rows.sort(key=lambda r: (r["contest_date"], r["question_id"]), reverse=True)  # newest first
        return [{**r, "id": f"lcb/{r['question_id']}"} for r in rows]

    def select(self, ctx, items):
        count = ctx.count(self.key)
        return items if count is None else items[:count]  # the newest problems of the window

    def texts(self, item):
        return item["question_title"] + "\n" + item["question_content"]

    def variants(self, ctx, efforts, extras, budgets):
        return chat_variants(list(efforts) + list(extras), budgets)

    def run(self, ctx, items, variant):
        conversations = [[{"role": "system", "content": LCB_SYSTEM}, {"role": "user", "content": lcb_prompt(i)}]
                         for i in items]
        outs = generate_chat(ctx, conversations, variant)
        jobs, recs = [], []
        for item, samples in zip(items, outs):
            for s, out in enumerate(samples):
                code = extract_code(out.get("content") or "")
                jobs.append((item, code))
                recs.append(record(item["id"], s, out, code=code, difficulty=item["difficulty"],
                                   contest_date=item["contest_date"]))

        def grade(job):
            item, code = job
            if not code.strip():
                return False, {"status": "no_code"}
            if item["tests"] and item["tests"][0].get("testtype") == "functional":
                return sandbox.run_functional_tests(code, item["func_name"], item["tests"])
            return sandbox.run_stdin_tests(code, item["tests"])

        for rec, (passed, detail) in zip(recs, sandbox.parallel_map(grade, jobs, ctx.workers)):
            rec.update(correct=passed, detail=detail)
        metrics = {"pass@1": mean(r["correct"] for r in recs)}
        for level in ("easy", "medium", "hard"):
            subset_ = [r["correct"] for r in recs if r["difficulty"] == level]
            if subset_:
                metrics[f"pass@1_{level}"] = mean(subset_)
        return recs, metrics, "pass@1"


# -- BFCL ---------------------------------------------------------------------------------------------


@dataclass
class BFCLTask:
    name: str = "bfcl"
    key: str = "bfcl"
    modes: tuple = ("chat",)
    math_code: bool = False

    def load(self, cache, categories=None):
        from .data import BFCL_CATEGORIES

        items = []
        for category in categories or BFCL_CATEGORIES:
            try:
                rows = records(cache, BFCL_REPO, f"{BFCL_VERSION}_{category}.json")
            except FileNotFoundError:
                continue
            answers = {}
            if "irrelevance" not in category:
                answers = {a["id"]: a["ground_truth"]
                           for a in records(cache, BFCL_REPO, f"possible_answer/{BFCL_VERSION}_{category}.json")}
            for r in rows:
                items.append({"id": r["id"], "category": category, "messages": r["question"][0],
                              "functions": r["function"], "ground_truth": answers.get(r["id"])})
        return items

    def select(self, ctx, items):
        out = []
        for category, count in TIERS[ctx.tier]["bfcl"].items():
            group = [i for i in items if i["category"] == category]
            if ctx.limit is not None:
                count = ctx.limit if count is None else min(count, ctx.limit)
            out += subset(group, count, ctx.seed, f"bfcl/{category}")
        return out

    def texts(self, item):
        return "\n".join(m.get("content") or "" for m in item["messages"]) + "\n" + json.dumps(item["functions"])

    def variants(self, ctx, efforts, extras, budgets):
        return chat_variants(efforts, cap=8192)

    def run(self, ctx, items, variant):
        tools = [bfcl.to_tools(i["functions"]) for i in items]
        outs = generate_chat(ctx, [i["messages"] for i in items], variant, tools=tools)
        recs = []
        for item, samples in zip(items, outs):
            for s, out in enumerate(samples):
                passed, reason = bfcl.evaluate(item["category"], item["functions"], out.get("tool_calls"),
                                               item["ground_truth"])
                recs.append(record(item["id"], s, out, category=item["category"], tool_calls=out.get("tool_calls"),
                                   correct=passed, reason=reason))
        metrics = {}
        for category in dict.fromkeys(r["category"] for r in recs):
            metrics[f"acc_{category}"] = mean(r["correct"] for r in recs if r["category"] == category)
        metrics["acc_macro"] = mean(metrics.values())
        non_live = [v for k, v in metrics.items() if k.startswith("acc_") and "live" not in k and k != "acc_macro"]
        if non_live:
            metrics["acc_non_live_macro"] = mean(non_live)
        return recs, metrics, "acc_macro"


# -- IFEval ---------------------------------------------------------------------------------------------


@dataclass
class IFEvalTask:
    name: str = "ifeval"
    key: str = "ifeval"
    modes: tuple = ("chat",)
    math_code: bool = False

    def load(self, cache):
        rows = records(cache, "google/IFEval", "ifeval_input_data.jsonl")
        return [{**r, "id": f"ifeval/{r['key']}"} for r in rows]

    def texts(self, item):
        return item["prompt"]

    def variants(self, ctx, efforts, extras, budgets):
        return chat_variants(efforts, cap=8192)

    def run(self, ctx, items, variant):
        outs = generate_chat(ctx, [[{"role": "user", "content": i["prompt"]}] for i in items], variant)
        recs, scored = [], []
        for item, samples in zip(items, outs):
            for s, out in enumerate(samples):
                result = ifeval.score_item(item, out.get("content") or "")
                scored.append(result)
                recs.append(record(item["id"], s, out, instructions=item["instruction_id_list"], correct=result["prompt_strict"],
                                   **{k: result[k] for k in ("strict", "loose", "prompt_loose")}))
        return recs, ifeval.aggregate(scored), "prompt_level_strict_acc"


# -- MMLU and the in-training bench (log-likelihood) ---------------------------------------------------------


def bench_rows(cache, spec, split):
    if split is None:
        return []
    pattern = BENCH_FILES[(spec.dataset, spec.config)].format(split=split)
    return [row for path in find(cache, spec.dataset, pattern) for row in read_records(path)]


def loglik_examples(ctx, examples, specs):
    """bench_eval Examples -> per example (pred, gold) via ``engine.loglikelihood``."""
    def encode(texts):
        return [list(ctx.tokenizer.encode(t, add_special_tokens=False)) for t in texts]

    requests = [r for e in examples for r in e.requests]
    pairs = be.encode_pairs(encode, requests, ctx.pad_id())
    scores = ctx.engine.loglikelihood(pairs) if pairs else []
    out, offset = [], 0
    for e in examples:
        ll = np.array([s for s, _ in scores[offset:offset + len(e.requests)]], dtype=np.float64)
        offset += len(e.requests)
        norm = ll / np.array(e.norm_lengths) if e.norm_lengths else ll
        out.append({"pred": int(ll.argmax()), "pred_norm": int(norm.argmax()), "gold": e.gold,
                    "spec": specs[e.task]})
    return out


# The trainer's bench seed (config.BenchSection.seed): the same example subsets and few-shot draws as
# bench/* in W&B, whatever --seed is.
BENCH_SEED = 1234


@dataclass
class BenchTask:
    """The in-training 7-task bench (ohara.pretrain.bench_eval DEFAULT_TASKS, Marin's shots)."""

    name: str = "bench"
    key: str = "bench"
    modes: tuple = ("base",)
    math_code: bool = False
    tasks: tuple = be.DEFAULT_TASKS

    def load(self, cache):
        items = []
        for entry in self.tasks:
            name, shots, alias = be.parse_task(entry)
            spec = be.TASKS[name]
            rows = bench_rows(cache, spec, spec.split)
            items.append({"id": alias, "name": name, "shots": shots, "spec": spec, "rows": rows,
                          "fewshot": bench_rows(cache, spec, spec.fewshot_split) if shots else []})
        return items

    def select(self, ctx, items):
        return items

    def texts_all(self, items):
        for task in items:
            for k, row in enumerate(task["rows"]):
                doc = task["spec"].doc(row)
                if doc is not None:
                    yield f"{task['id']}/{k}", "\n".join(doc.texts) + "\n" + "\n".join(doc.choices)

    def variants(self, ctx, efforts, extras, budgets):
        return [Variant("base" if ctx.mode == "base" else "loglik", None, 0)]

    def run(self, ctx, items, variant):
        examples, specs, names = [], [], []
        cap = ctx.count(self.key)
        for t, task in enumerate(items):
            examples += be.build_examples(t, task["name"], task["shots"], task["rows"], task["fewshot"], task["spec"],
                                          cap, BENCH_SEED)
            specs.append(task["spec"])
            names.append(task["id"])
        scored = loglik_examples(ctx, examples, specs)
        recs, metrics, accs, preferred = [], {}, [], []
        for t, name in enumerate(names):
            mine = [(e, s) for e, s in zip(examples, scored) if e.task == t]
            if not mine:
                continue
            acc = mean(s["pred"] == s["gold"] for _, s in mine)
            metrics[f"{name}/acc"] = acc
            accs.append(acc)
            if specs[t].norm:
                metrics[f"{name}/acc_norm"] = mean(s["pred_norm"] == s["gold"] for _, s in mine)
            preferred.append(metrics.get(f"{name}/acc_norm", acc))
            recs += [{"id": f"{name}/{e.index}", "sample": 0, "pred": s["pred"], "pred_norm": s["pred_norm"],
                      "gold": s["gold"], "correct": s["pred"] == s["gold"]} for e, s in mine]
        metrics["macro/acc"] = mean(accs)
        metrics["macro/preferred"] = mean(preferred)
        return recs, metrics, "macro/preferred"


@dataclass
class MMLULoglikTask(BenchTask):
    """MMLU 5-shot by log-likelihood (lm-eval ``mmlu`` letter format, first 5 dev rows per subject)."""

    name: str = "mmlu_ll"
    key: str = "mmlu_ll"
    modes: tuple = ("base", "chat")
    tasks: tuple = ("mmlu:5",)

    def run(self, ctx, items, variant):
        recs, metrics, _ = super().run(ctx, items, variant)
        return recs, {"acc": metrics["mmlu_5shot/acc"]}, "acc"


MMLU_CHAT = ("Answer the following multiple choice question. The last line of your response should be of the "
             "following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step "
             "before answering.\n\n{question}\n\nA) {a}\nB) {b}\nC) {c}\nD) {d}")


def mmlu_letter(text):
    text = text or ""
    found = re.findall(r"(?i)answer\s*(?:is)?\s*[:：]?\s*\**\s*\$?\(?\\?(?:boxed\{)?([ABCD])\b", text)
    if found:
        return found[-1].upper()
    boxed = math_grade.last_boxed(text)
    if boxed and re.fullmatch(r"\s*\(?([ABCD])\)?\s*", re.sub(r"\\text\{(.*?)\}", r"\1", boxed)):
        return re.search(r"[ABCD]", boxed).group(0)
    letters = re.findall(r"\b([ABCD])\b", text.strip().split("\n")[-1] if text.strip() else "")
    return letters[-1] if letters else None


@dataclass
class MMLUChatTask:
    name: str = "mmlu"
    key: str = "mmlu_chat"
    modes: tuple = ("chat",)
    math_code: bool = False

    def load(self, cache):
        rows = records(cache, "cais/mmlu", "all/test-*.parquet")
        return [{"id": f"mmlu/{r['subject']}/{i}", "subject": r["subject"], "question": r["question"],
                 "choices": r["choices"], "gold": "ABCD"[r["answer"]]} for i, r in enumerate(rows)]

    def texts(self, item):
        return item["question"] + "\n" + "\n".join(item["choices"])

    def variants(self, ctx, efforts, extras, budgets):
        return chat_variants(efforts, cap=8192)

    def run(self, ctx, items, variant):
        prompts = [MMLU_CHAT.format(question=i["question"], a=i["choices"][0], b=i["choices"][1], c=i["choices"][2],
                                    d=i["choices"][3]) for i in items]
        outs = generate_chat(ctx, [[{"role": "user", "content": p}] for p in prompts], variant)
        recs = []
        for item, samples in zip(items, outs):
            for s, out in enumerate(samples):
                letter = mmlu_letter(out.get("content"))
                recs.append(record(item["id"], s, out, answer=letter, gold=item["gold"], correct=letter == item["gold"]))
        return recs, {"acc": mean(r["correct"] for r in recs)}, "acc"


# -- registry -------------------------------------------------------------------------------------------

_HUMAN_STOP = ("Problem:",)
REGISTRY = {
    "gsm8k": MathTask("gsm8k", "gsm8k", _load_gsm8k, "gsm8k", "gsm8k", _gsm8k_equiv, gsm8k_prompt, ("Q:", "\n\n"),
                      512, math_code=False),
    "math500": MathTask("math500", "math500", _load_math500, "minerva", "boxed", math_grade.is_equiv, minerva_prompt,
                        _HUMAN_STOP, 1024),
    "aime24": MathTask("aime24", "aime24", _aime_loader("HuggingFaceH4/aime_2024", 2024), "minerva", "aime",
                       math_grade.aime_equiv, minerva_prompt, _HUMAN_STOP, 1024, aime=True),
    "aime25": MathTask("aime25", "aime25", _aime_loader("MathArena/aime_2025", 2025), "minerva", "aime",
                       math_grade.aime_equiv, minerva_prompt, _HUMAN_STOP, 1024, aime=True),
    "aime26": MathTask("aime26", "aime26", _aime_loader("MathArena/aime_2026", 2026), "minerva", "aime",
                       math_grade.aime_equiv, minerva_prompt, _HUMAN_STOP, 1024, aime=True),
    "humaneval": CodeTask("humaneval", "humaneval", _load_humaneval),
    "mbpp": CodeTask("mbpp", "mbpp", _load_mbpp, math_code=False),
    "lcb": LCBTask(),
    "bfcl": BFCLTask(),
    "ifeval": IFEvalTask(),
    "mmlu": MMLUChatTask(),
    "mmlu_ll": MMLULoglikTask(),
    "bench": BenchTask(),
}

# Extra base-suite modules (each: ``REGISTRY``, ``SOURCES`` for data.fetch, ``TIER_COUNTS``).
EXTRA_MODULES = ("qa", "mc", "cruxeval", "chat_mc")


def _merge_extras():
    import importlib

    for name in EXTRA_MODULES:
        try:
            module = importlib.import_module(f"{__package__}.{name}")
        except ModuleNotFoundError as error:
            if error.name != f"{__package__}.{name}":
                raise
            continue
        if not hasattr(module, "REGISTRY"):  # imported first and still initializing: merged on next call
            continue
        REGISTRY.update(module.REGISTRY)
        for tier, counts in getattr(module, "TIER_COUNTS", {}).items():
            TIERS[tier].update(counts)


_merge_extras()

# Default task order per mode (cheap first). ``mmlu`` in base mode means ``mmlu_ll``.
# Base suite: log-likelihood first (bench = ARC-E/C, HellaSwag, PIQA, WinoGrande, BoolQ,
# MMLU-cloze), then knowledge QA, reasoning, math, code. Tasks missing from REGISTRY are skipped.
BASE_SUITE = ["bench", "mmlu_ll", "mmlu_pro", "agieval", "triviaqa", "nq", "drop", "bbh", "gsm8k", "math500",
              "aime25", "aime26", "aime24", "humaneval", "mbpp", "cruxeval"]
DEFAULT_TASKS = {
    "base": [t for t in BASE_SUITE if t in REGISTRY],
    "chat": ["ifeval", "bfcl", "gsm8k", "math500", "aime25", "aime26", "aime24", "humaneval", "mbpp", "lcb", "mmlu",
             "mmlu_pro_chat", "gpqa", "mmlu_ll"],
}
TIER_SKIP = {"lite": {"aime24"}, "full": set()}  # lite: AIME 2025 + 2026 only


def resolve_tasks(mode, tier, names=None):
    _merge_extras()
    if names:
        out = []
        for name in names:
            name = "mmlu_ll" if (mode == "base" and name == "mmlu") else name
            name = "mmlu_pro_chat" if (mode == "chat" and name == "mmlu_pro") else name
            if name not in REGISTRY:
                raise KeyError(f"unknown task {name!r}; known: {sorted(REGISTRY)}")
            if mode not in REGISTRY[name].modes:
                raise ValueError(f"task {name} has no {mode} mode")
            out.append(name)
        return out
    defaults = [t for t in (BASE_SUITE if mode == "base" else DEFAULT_TASKS[mode]) if t in REGISTRY]
    return [t for t in defaults if t not in TIER_SKIP[tier]]


def select_items(task, ctx, items):
    if hasattr(task, "select"):
        return task.select(ctx, items)
    return subset(items, ctx.count(task.key), ctx.seed, task.name)


def run_task(task, ctx, items, variant):
    started = time.time()
    recs, metrics, headline = task.run(ctx, items, variant)
    n_items = len(items) if not isinstance(task, BenchTask) else len({r["id"] for r in recs})
    return recs, {"task": task.name, "variant": variant.name, "headline": headline, "metrics": metrics,
                  "n_items": n_items, "n_samples": len(recs), "config": variant.config(),
                  "efficiency": efficiency(recs), "wall_seconds": time.time() - started}


def dump_texts(cache, names=None, log=print):
    """Yield ``{"benchmark", "id", "text"}`` for every item of every task (all items, not tiers)."""
    for name in names or REGISTRY:
        task = REGISTRY[name]
        try:
            items = task.load(cache)
        except FileNotFoundError as error:
            log(f"[dump-texts] skip {name}: {error}")
            continue
        if isinstance(task, BenchTask):
            for item_id, text in task.texts_all(items):
                yield {"benchmark": name, "id": item_id, "text": text}
            continue
        for item in items:
            yield {"benchmark": name, "id": str(item["id"]), "text": task.texts(item)}
