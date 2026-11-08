"""CRUXEval (Gu et al. 2024): output and input prediction for 800 short Python functions.

Prompts are the official direct (non-CoT) 2-shot ones (facebookresearch/cruxeval ``prompts.py``
``make_direct_output_prompt`` / ``make_direct_input_prompt``, checked at 190faf16), reproduced
verbatim. Greedy, stop at ``[/ANSWER]``, ``max_new_tokens`` 128 (the longest gold answer
assertion is 102 Qwen3 tokens). The official harness samples n=10 at T=0.2 for pass@1; here
pass@1 is the greedy sample.

Post-processing and grading as the official harness (``inference/tasks/*_prediction.py``,
``evaluation/utils_general.py``):

- CRUXEval-O: the text after the first ``==`` is the predicted output ``g``; a prediction that
  calls ``f({input})`` is wrong; correct iff ``{code}\\nassert {output} == {g}`` runs;
- CRUXEval-I: the text before ``==``, from ``assert f`` on, is ``g = f(...)``; a prediction
  without ``f(`` is wrong; correct iff ``{code}\\nassert {output} == {g}`` runs.

Programs run in ``sandbox.run_program`` (official timeout 3 s of exec; here 10 s of wall time,
which includes interpreter start-up and the sandbox prelude's numpy import, so a loaded host
does not turn correct answers into timeouts). Note the -O check never calls ``f``.
Metrics: ``pass@1_output``, ``pass@1_input``, ``pass@1`` = their mean (headline).
"""

from __future__ import annotations

from dataclasses import dataclass

from . import sandbox
from .data import records
from .tasks import Variant, generate_base, mean, record

REPO = "cruxeval-org/cruxeval"  # checked at b96af045 (2024-01-23)
FILE = "test.jsonl"
SOURCES = {REPO: [FILE]}
TIER_COUNTS = {"lite": {"cruxeval": None}, "full": {"cruxeval": None}}

STOP = ("[/ANSWER]",)
MAX_NEW_TOKENS = 128
TIMEOUT = 10.0  # wall seconds per program (start-up + prelude included)

OUTPUT_PROMPT = """You are given a Python function and an assertion containing an input to the function. Complete the assertion with a literal (no unsimplified expressions, no function calls) containing the output when executing the provided code on the given input, even if the function is incorrect or incomplete. Do NOT output any extra information. Provide the full assertion with the correct output in [ANSWER] and [/ANSWER] tags, following the examples.

[PYTHON]
def f(n):
    return n
assert f(17) == ??
[/PYTHON]
[ANSWER]
assert f(17) == 17
[/ANSWER]

[PYTHON]
def f(s):
    return s + "a"
assert f("x9j") == ??
[/PYTHON]
[ANSWER]
assert f("x9j") == "x9ja"
[/ANSWER]

[PYTHON]
{code}
assert f({input}) == ??
[/PYTHON]
[ANSWER]
"""  # noqa: E501

INPUT_PROMPT = """You will be given a function f and an output in the form f(??) == output. Find any input such that executing f on the input leads to the given output. There may be multiple answers, but you should only output one. In [ANSWER] and [/ANSWER] tags, complete the assertion with one such input that will produce the output when executing the function.

[PYTHON]
def f(my_list):
    count = 0
    for i in my_list:
        if len(i) % 2 == 0:
            count += 1
    return count
assert f(??) == 3
[/PYTHON]
[ANSWER]
assert f(["mq", "px", "zy"]) == 3
[/ANSWER]

[PYTHON]
def f(s1, s2):
    return s1 + s2
assert f(??) == "banana"
[/PYTHON]
[ANSWER]
assert f("ba", "nana") == "banana"
[/ANSWER]

[PYTHON]
{code}
assert f(??) == {output}
[/PYTHON]
[ANSWER]
"""  # noqa: E501

DIRECTIONS = ("output", "input")


def output_prompt(item):
    return OUTPUT_PROMPT.replace("{code}", item["code"]).replace("{input}", item["input"])


def input_prompt(item):
    return INPUT_PROMPT.replace("{code}", item["code"]).replace("{output}", item["output"])


def parse_output(generation):
    """Official ``OutputPrediction.postprocess_generation`` (direct)."""
    if "==" in generation:
        generation = generation.split("==")[1].strip()
    return generation.strip()


def parse_input(generation):
    """Official ``InputPrediction.postprocess_generation`` (direct): ``f(...)``."""
    if "==" in generation:
        generation = generation.split("==")[0].strip()
    if "assert f" in generation:
        generation = "f" + generation.split("assert f")[1].strip()
    return generation.strip()


def check_program(item, direction, prediction):
    """The program the official harness runs, or None when the prediction is rejected unrun."""
    if direction == "input" and "f(" not in prediction:
        return None
    if direction == "output" and f"f({item['input']})" in prediction:
        return None
    return f"{item['code']}\nassert {item['output']} == {prediction}"


def grade(item, direction, prediction, timeout=None):
    """``(correct, status)``; status is ``rejected`` (not run), ``pass``, ``fail`` or ``timeout``."""
    program = check_program(item, direction, prediction)
    if program is None:
        return False, "rejected"
    result = sandbox.run_program(program + "\n", timeout=timeout or TIMEOUT)
    return result.passed, result.status


@dataclass
class CRUXEvalTask:
    name: str = "cruxeval"
    key: str = "cruxeval"
    modes: tuple = ("base",)
    math_code: bool = False

    def load(self, cache):
        return [{"id": f"cruxeval/{r['id']}", "code": r["code"], "input": r["input"], "output": r["output"]}
                for r in records(cache, REPO, FILE)]

    def texts(self, item):
        return f"{item['code']}\nassert f({item['input']}) == {item['output']}"

    def variants(self, ctx, efforts, extras, budgets):
        return [Variant("base", None, MAX_NEW_TOKENS)]

    def run(self, ctx, items, variant):
        prompts = [output_prompt(i) for i in items] + [input_prompt(i) for i in items]
        outs = generate_base(ctx, prompts, variant, STOP)
        jobs, recs = [], []
        for k, samples in enumerate(outs):
            item, direction = items[k % len(items)], DIRECTIONS[k // len(items)]
            for s, out in enumerate(samples):
                text = out.get("content") or ""
                prediction = parse_output(text) if direction == "output" else parse_input(text)
                jobs.append((item, direction, prediction))
                recs.append(record(item["id"], s, out, direction=direction, prediction=prediction,
                                   gold_input=item["input"], gold_output=item["output"]))
        results = sandbox.parallel_map(lambda job: grade(*job), jobs, ctx.workers)
        for rec, (passed, status) in zip(recs, results):
            rec.update(correct=passed, status=status)
        metrics = {f"pass@1_{d}": mean(r["correct"] for r in recs if r["direction"] == d) for d in DIRECTIONS}
        metrics = {"pass@1": mean(metrics.values())} | metrics
        return recs, metrics, "pass@1"


REGISTRY = {"cruxeval": CRUXEvalTask()}
