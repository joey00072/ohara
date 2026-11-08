"""Base-suite MMLU-Pro, AGIEval (log-likelihood) and CRUXEval (generation + sandbox): prompts,
parsers, graders and end-to-end runs on local fixtures (no network, CPU)."""

import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts/eval") not in sys.path:
    sys.path.append(str(ROOT / "scripts/eval"))

from posttrain import tasks  # noqa: E402,I001  (tasks first: it merges the extra modules)
from posttrain import cruxeval, data, mc  # noqa: E402
from posttrain.engines import ByteTokenizer, Generation  # noqa: E402
from posttrain.runner import run_suite  # noqa: E402


def write_parquet(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


# -- registration -------------------------------------------------------------------------------------------


def test_registered_with_tiers_and_sources():
    assert {"mmlu_pro", "agieval", "cruxeval"} <= set(tasks.REGISTRY)
    assert tasks.TIERS["lite"]["mmlu_pro"] == 3000 and tasks.TIERS["full"]["mmlu_pro"] is None
    assert tasks.TIERS["lite"]["agieval"] is None and tasks.TIERS["lite"]["cruxeval"] is None
    sources = data.all_sources()
    assert sources["TIGER-Lab/MMLU-Pro"] == ["data/test-*.parquet", "data/validation-*.parquet"]
    assert sources["cruxeval-org/cruxeval"] == ["test.jsonl"]
    assert all(sources[f"hails/agieval-{s}"] == ["data/test-*.parquet"] for s in mc.AGIEVAL_SUBSETS)
    assert len(mc.AGIEVAL_SUBSETS) == 8
    for name in ("mmlu_pro", "agieval", "cruxeval"):
        assert tasks.REGISTRY[name].modes == ("base",)
        assert name in tasks.DEFAULT_TASKS["base"]


# -- prompts and parsers ------------------------------------------------------------------------------------


def test_mmlu_pro_prompt_format():
    shot = {"question": "1+1?", "options": ["1", "2", "3"], "answer": "B"}
    row = {"question": "2+2?", "options": ["4", "5"]}
    assert mc.mmlu_pro_question(row) == "2+2?\nA. 4\nB. 5\nAnswer:"
    assert mc.mmlu_pro_prompt(row, [shot, shot]) == (
        "1+1?\nA. 1\nB. 2\nC. 3\nAnswer: B\n\n1+1?\nA. 1\nB. 2\nC. 3\nAnswer: B\n\n2+2?\nA. 4\nB. 5\nAnswer:")
    assert mc.mmlu_pro_prompt(row, []) == "2+2?\nA. 4\nB. 5\nAnswer:"


def test_cruxeval_prompts_match_official():
    item = {"code": "def f(x):\n    return x * 2", "input": "3", "output": "6"}
    out = cruxeval.output_prompt(item)
    assert out.startswith("You are given a Python function and an assertion containing an input to the function.")
    assert out.endswith("[PYTHON]\ndef f(x):\n    return x * 2\nassert f(3) == ??\n[/PYTHON]\n[ANSWER]\n")
    assert '[ANSWER]\nassert f("x9j") == "x9ja"\n[/ANSWER]\n\n[PYTHON]\n' in out
    inp = cruxeval.input_prompt(item)
    assert inp.startswith("You will be given a function f and an output in the form f(??) == output.")
    assert inp.endswith("[PYTHON]\ndef f(x):\n    return x * 2\nassert f(??) == 6\n[/PYTHON]\n[ANSWER]\n")
    assert '[ANSWER]\nassert f("ba", "nana") == "banana"\n[/ANSWER]\n\n' in inp
    # braces in the code are not format fields
    assert "{'a': 1}" in cruxeval.output_prompt({"code": "def f(d):\n    return {'a': 1}", "input": "{}"})


@pytest.mark.parametrize("text,expected", [
    ("assert f(17) == 17\n", "17"),
    ("assert f('a') == 'ab'", "'ab'"),
    ("  [1, 2]  \n", "[1, 2]"),
    ("assert f(1) == 1 == 1", "1"),  # official: only the part between the first and second ==
    ("", ""),
])
def test_parse_output(text, expected):
    assert cruxeval.parse_output(text) == expected


@pytest.mark.parametrize("text,expected", [
    ('assert f("ba", "nana") == "banana"\n', 'f("ba", "nana")'),
    ("assert f([1, 2])", "f([1, 2])"),
    ("f(3) == 6", "f(3)"),
    ("3", "3"),
    ("", ""),
])
def test_parse_input(text, expected):
    assert cruxeval.parse_input(text) == expected


ITEM = {"code": "def f(x):\n    return x * 2", "input": "3", "output": "6"}


@pytest.mark.parametrize("direction,prediction,expected", [
    ("output", "6", True),
    ("output", "7", False),
    ("output", "f(3)", False),  # calls f on the given input: rejected unrun
    ("output", "", False),  # syntax error
    ("output", "6.0", True),  # == semantics, as the official harness
    ("input", "f(3)", True),
    ("input", "f(x=3)", True),
    ("input", "f(4)", False),
    ("input", "3", False),  # no f( call: rejected unrun
])
def test_cruxeval_grade(direction, prediction, expected):
    assert cruxeval.grade(ITEM, direction, prediction)[0] is expected


@pytest.fixture(autouse=True)
def generous_timeout(monkeypatch):
    monkeypatch.setattr(cruxeval, "TIMEOUT", 120.0)  # wall-clock: a loaded CI host must not flip results


def test_cruxeval_grade_timeout():
    item = {"code": "def f(x):\n    while True:\n        pass", "input": "1", "output": "1"}
    assert cruxeval.grade(item, "input", "f(1)", timeout=2.0) == (False, "timeout")
    assert cruxeval.grade(item, "output", "1") == (True, "pass")  # official -O check: f is never called


# -- end to end ---------------------------------------------------------------------------------------------

CATEGORIES = ("math", "law")


@pytest.fixture
def cache(tmp_path):
    raw = tmp_path / "raw"
    # MMLU-Pro: per category 2 test questions; the gold letter is "A" for the first, "C" for the second
    write_parquet(raw / "TIGER-Lab/MMLU-Pro/data/test-00000-of-00001.parquet", [
        {"question_id": 10 * c + k, "question": f"Q{k} {cat}?", "options": ["o1", "o2", "o3", "o4"][:3 + k],
         "answer": "AC"[k], "answer_index": [0, 2][k], "cot_content": "", "category": cat, "src": "x"}
        for c, cat in enumerate(CATEGORIES) for k in range(2)] + [
        {"question_id": 99, "question": "Q2 math?", "options": ["o1", "o2"], "answer": "A", "answer_index": 0,
         "cot_content": "", "category": "math", "src": "x"}])
    write_parquet(raw / "TIGER-Lab/MMLU-Pro/data/validation-00000-of-00001.parquet", [
        {"question_id": 1000 + 10 * c + k, "question": f"Shot{k} {cat}?", "options": ["s1", "s2"], "answer": "B",
         "answer_index": 1, "cot_content": "", "category": cat, "src": "x"}
        for c, cat in enumerate(CATEGORIES) for k in range(6)])
    # AGIEval: every subset, 2 questions (gold A, then B)
    for name in mc.AGIEVAL_SUBSETS:
        rows = [{"query": f"{name} q0\nA: Among A through C, the answer is", "choices": ["(A)xxxxxxxx", "(B)y", "(C)z"],
                 "gold": [0]},
                {"query": f"{name} q1\nA: Among A through C, the answer is", "choices": ["(A)xxxxxxxx", "(B)y", "(C)z"],
                 "gold": [1]}]
        write_parquet(raw / f"hails/agieval-{name}/data/test-00000-of-00001.parquet", rows)
    write_jsonl(raw / "cruxeval-org/cruxeval/test.jsonl", [
        {"code": "def f(x):\n    return x * 2", "input": "3", "output": "6", "id": "sample_0"},
        {"code": "def f(s):\n    return s + 'a'", "input": "'b'", "output": "'ba'", "id": "sample_1"},
        {"code": "def f(n):\n    return [n] * 2", "input": "1", "output": "[1, 1]", "id": "sample_2"}])
    return tmp_path


class OracleEngine:
    """Log-likelihood: MMLU-Pro prefers " A"; AGIEval prefers "(B)y" by sum and "(A)xxxxxxxx" per
    character. Generation: canned CRUXEval answers by prompt tail."""

    tokenizer = ByteTokenizer()

    def __init__(self):
        self.calls = []
        self.ll_requests = []

    def loglikelihood(self, requests):
        self.ll_requests += requests
        out = []
        for _, continuation in requests:
            text = self.tokenizer.decode(continuation)
            if text in (" A", " B", " C", " D"):
                out.append((-1.0 if text == " A" else -5.0, False))
            elif "(A)" in text:
                out.append((-2.0, False))  # per char 2/11 = 0.18 -> best norm
            elif "(B)" in text:
                out.append((-1.9, False))  # best sum; per char 1.9/4 = 0.48
            else:
                out.append((-9.0, False))
        return out

    REPLIES = {
        "assert f(3) == ??": "assert f(3) == 6\n",  # right
        "assert f('b') == ??": "assert f('b') == 'b'\n",  # wrong
        "assert f(1) == ??": "assert f(1) == [1, 1]\n",  # right
        "assert f(??) == 6": "assert f(3) == 6\n",  # right
        "assert f(??) == 'ba'": "assert f('b') == 'ba'\n",  # right
        "assert f(??) == [1, 1]": "assert f([1]) == [1, 1]\n",  # wrong
    }

    def generate(self, prompts, *, max_new_tokens, stop_strings=None, **kwargs):
        self.calls.append((len(prompts), max_new_tokens, list(stop_strings or ()), kwargs))
        out = []
        for p in prompts:
            prompt = self.tokenizer.decode(p)
            tail = prompt.rsplit("[PYTHON]\n", 1)[1]
            key = next(k for k in self.REPLIES if k in tail)
            text = self.REPLIES[key] + "[/ANSWER]\n\n[PYTHON]\nmore"
            ids = list(self.tokenizer.encode(text))[:max_new_tokens]
            out.append(Generation(ids, text, "stop", len(p), len(ids)))
        return out


def test_end_to_end_mmlu_pro_agieval_cruxeval(cache, tmp_path):
    engine = OracleEngine()
    results = run_suite(ckpt="/x/step_5", mode="base", tier="full", out=tmp_path / "out", cache=cache,
                        tasks=["mmlu_pro", "agieval", "cruxeval"], engine_object=engine, tokenizer=engine.tokenizer,
                        workers=2, log=lambda *a: None)
    got = results["tasks"]
    assert not [k for k, v in got.items() if "error" in v], {k: v.get("error") for k, v in got.items()}

    pro = got["mmlu_pro__base"]
    assert pro["headline"] == "acc" and pro["n_items"] == 5
    # the engine always picks A: right on Q0 (both categories) and Q2 math, wrong on Q1
    assert pro["metrics"]["acc"] == pytest.approx(3 / 5)
    assert pro["metrics"]["acc_math"] == pytest.approx(2 / 3) and pro["metrics"]["acc_law"] == 0.5
    assert pro["metrics"]["acc_macro"] == pytest.approx((2 / 3 + 0.5) / 2)
    letters = [engine.tokenizer.decode(c) for _, c in engine.ll_requests if engine.tokenizer.decode(c).startswith(" ")
               and len(engine.tokenizer.decode(c)) == 2]
    assert letters.count(" D") == 2  # 3 options for Q0 x 2 categories (A-C), 4 for Q1 (A-D), 2 for Q2
    assert len(letters) == 3 + 4 + 3 + 4 + 2
    contexts = [engine.tokenizer.decode(x) for x, c in engine.ll_requests if engine.tokenizer.decode(c) == " A"]
    law = next(x for x in contexts if "Q0 law?" in x)
    # 5 shots of the same category (the 6th validation row is not used), then the question
    assert law.count("Shot") == 5 and "Shot5" not in law and "math" not in law
    assert law.startswith("Shot0 law?\nA. s1\nB. s2\nAnswer: B\n\nShot1 law?")
    assert law.endswith("Answer: B\n\nQ0 law?\nA. o1\nB. o2\nC. o3\nAnswer:")

    ag = got["agieval__base"]
    assert ag["headline"] == "acc_norm_macro" and ag["n_items"] == 16
    m = ag["metrics"]
    # sum log-prob picks (B) (right on q1 only); per-character it picks (A) (right on q0 only)
    for name in mc.AGIEVAL_SUBSETS:
        assert m[f"{name}/acc"] == 0.5 and m[f"{name}/acc_norm"] == 0.5
    assert m["acc_macro"] == 0.5 and m["acc_norm_macro"] == 0.5 and m["acc_micro"] == 0.5
    agi_pairs = [(engine.tokenizer.decode(x), engine.tokenizer.decode(c)) for x, c in engine.ll_requests
                 if "(C)z" in engine.tokenizer.decode(c) or "(B)y" == engine.tokenizer.decode(c)[1:]]
    assert agi_pairs[0] == ("lsat-ar q0\nA: Among A through C, the answer is", " (B)y")
    assert len(agi_pairs) == 2 * 16
    lines = [json.loads(line) for line in (tmp_path / "out/samples/agieval__base.jsonl").read_text().splitlines()]
    assert {(r["pred"], r["pred_norm"]) for r in lines} == {(1, 0)} and lines[0]["gold"] == [0]

    crux = got["cruxeval__base"]
    assert crux["headline"] == "pass@1" and crux["n_items"] == 3 and crux["n_samples"] == 6
    assert crux["metrics"]["pass@1_output"] == pytest.approx(2 / 3)
    assert crux["metrics"]["pass@1_input"] == pytest.approx(2 / 3)
    assert crux["metrics"]["pass@1"] == pytest.approx(2 / 3)
    assert crux["config"]["max_new_tokens"] == 128 and crux["config"]["temperature"] == 0.0
    assert engine.calls and all(c[2] == ["[/ANSWER]"] and c[1] == 128 for c in engine.calls)
    lines = [json.loads(line) for line in (tmp_path / "out/samples/cruxeval__base.jsonl").read_text().splitlines()]
    assert [r["direction"] for r in lines] == ["output"] * 3 + ["input"] * 3
    assert lines[0]["prediction"] == "6" and lines[3]["prediction"] == "f(3)" and lines[0]["correct"] is True
    assert "[/ANSWER]" not in lines[0]["output"]


def test_lite_tier_mmlu_pro_subset(cache, tmp_path):
    from posttrain.tasks import Context, select_items

    task = tasks.REGISTRY["mmlu_pro"]
    items = task.load(cache)
    ctx = Context(None, None, str(cache), tier="lite", mode="base", limit=2)
    picked = select_items(task, ctx, items)
    assert len(picked) == 2 and picked == select_items(task, ctx, items)  # seeded, stable
    assert [i["id"] for i in picked] == sorted([i["id"] for i in picked], key=[i["id"] for i in items].index)
    ctx = Context(None, None, str(cache), tier="lite", mode="base")
    assert len(select_items(task, ctx, items)) == 5  # 3000 > 5: all
    assert len(select_items(tasks.REGISTRY["agieval"], ctx, tasks.REGISTRY["agieval"].load(cache))) == 16


def test_dump_texts_covers_new_tasks(cache):
    rows = list(tasks.dump_texts(cache, names=["mmlu_pro", "agieval", "cruxeval"], log=lambda *a: None))
    by = {}
    for r in rows:
        assert set(r) == {"benchmark", "id", "text"} and r["text"]
        by.setdefault(r["benchmark"], []).append(r)
    assert len(by["mmlu_pro"]) == 5 and len(by["agieval"]) == 16 and len(by["cruxeval"]) == 3
    assert any("Q1 law?" in r["text"] and "o4" in r["text"] for r in by["mmlu_pro"])
    assert by["cruxeval"][0]["text"] == "def f(x):\n    return x * 2\nassert f(3) == 6"
    assert by["agieval"][0]["id"] == "agieval/lsat-ar/0"
