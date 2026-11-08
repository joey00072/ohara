"""Post-training eval suite (scripts/eval/posttrain, scripts/eval/run_suite.py): graders, sandbox,
engines and an end-to-end run on local fixtures (no network, CPU)."""

import base64
import json
import pickle
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts/eval") not in sys.path:
    sys.path.append(str(ROOT / "scripts/eval"))

from posttrain import bfcl, data, ifeval, math_grade, sandbox  # noqa: E402
from posttrain.engines import (  # noqa: E402
    ByteTokenizer, DataParallelEngine, EngineSpec, FallbackEngine, Generation, chat)
from posttrain.runner import markdown, run_suite  # noqa: E402
from posttrain.tasks import extract_code, mmlu_letter, strip_main  # noqa: E402

from ohara.qwen3_chat import THINK, THINK_END  # noqa: E402

# -- math ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("prediction,gold,expected", [
    ("\\frac{1}{2}", "0.5", True), ("\\dfrac12", "\\frac{1}{2}", True), ("1/2", "\\frac{1}{2}", True),
    ("(3, \\frac{\\pi}{2})", "\\left( 3, \\frac{\\pi}{2} \\right)", True), ("10\\%", "10", True),
    ("2\\sqrt{3}", "\\sqrt{12}", True), ("x = 5", "5", True), ("1,000", "1000", True), ("[2,5)", "[2,5]", False),
    ("3, 1", "1,3", True), ("(3, 1)", "(1, 3)", False), ("\\text{(C)}", "C", True), ("6\\frac{1}{4}", "\\frac{25}{4}", True),
    ("5", "6", False), ("90^\\circ", "90", True), ("\\$18.90", "18.9", True), ("\\pi/2", "\\frac{\\pi}{2}", True),
    ("x^2+1", "x^2 + 1", True), ("\\text{Monday}", "Monday", True), (None, "1", False), ("", "0", False),
])
def test_math_equivalence(prediction, gold, expected):
    assert math_grade.is_equiv(prediction, gold) is expected


def test_math_extraction():
    assert math_grade.last_boxed("a \\boxed{\\frac{1}{2}} then \\boxed{x^{2}+1}.") == "x^{2}+1"
    assert math_grade.last_boxed("\\fbox{7}") == "7"
    assert math_grade.last_boxed("\\boxed 5$") == "5"
    assert math_grade.last_boxed("no box") is None
    assert math_grade.extract_answer("so 3 + 4 = 7. The answer is 1,234.", "gsm8k") == "1234"
    assert math_grade.extract_answer("we get 12 then 15", "gsm8k") == "15"
    assert math_grade.extract_answer("blah \\boxed{42}", "gsm8k") == "42"
    text = "x\nFinal Answer: The final answer is $[2,5)$. I hope it is correct."
    assert math_grade.is_equiv(math_grade.extract_answer(text, "minerva"), "[2,5)")
    assert math_grade.extract_answer("answer: 33", "aime") == "33"
    assert math_grade.extract_answer("answer: 33", "boxed") is None
    assert math_grade.gsm8k_gold("6 * 2 = 12\n#### 1,200") == "1200"


def test_aime_equiv():
    assert math_grade.aime_equiv("025", "25") and math_grade.aime_equiv("25", "025")
    assert not math_grade.aime_equiv("25.5", "25") and not math_grade.aime_equiv(None, "1")
    assert not math_grade.aime_equiv("x", "1")


# -- sandbox ------------------------------------------------------------------------------------------


def test_sandbox_pass_fail_timeout():
    assert sandbox.run_program("print('hi')").stdout.strip() == "hi"
    assert sandbox.run_program("assert 1 + 1 == 2").passed
    result = sandbox.run_program("assert 1 + 1 == 3")
    assert result.status == "fail" and "AssertionError" in result.stderr
    result = sandbox.run_program("while True:\n    pass", timeout=1.0)
    assert result.status == "timeout" and result.seconds < 10
    assert sandbox.run_program("import sys\nprint(sys.stdin.read().upper())", stdin="abc").stdout.strip() == "ABC"


def test_sandbox_guard_and_memory_limit():
    assert sandbox.run_program("import os\nos.system('true')").status == "fail"  # os.system is None
    assert sandbox.run_program("import subprocess\nsubprocess.run(['true'])").status == "fail"
    assert sandbox.run_program("x = bytearray(3 << 30)", memory_mb=1024).status == "fail"


def test_lcb_graders():
    tests = [{"input": "3 4\n", "output": "7\n", "testtype": "stdin"}, {"input": "1 1", "output": "2", "testtype": "stdin"}]
    good = "a, b = map(int, input().split())\nprint(a + b)"
    assert sandbox.run_stdin_tests(good, tests)[0]
    ok, detail = sandbox.run_stdin_tests("a, b = map(int, input().split())\nprint(a * b + 0)", tests)
    assert not ok and detail["status"] == "wrong_answer" and detail["failed_test"] == 0
    assert sandbox.run_stdin_tests("import sys\nprint(sum(map(int, open(0).read().split())))", tests)[0]
    assert sandbox.run_stdin_tests("while True: pass", tests[:1], timeout=1.0)[1]["status"] == "timeout"
    assert sandbox.outputs_match("1.50 2\n", "1.5 2.0")
    assert not sandbox.outputs_match("1 2", "1 2\n3")
    functional = [{"input": "[1, 2]\n3", "output": "[1, 2, 3]", "testtype": "functional"},
                  {"input": "[]\n1", "output": "[1]", "testtype": "functional"}]
    code = ("class Solution:\n    def push(self, xs: List[int], x: int) -> List[int]:\n        return xs + [x]\n")
    assert sandbox.run_functional_tests(code, "push", functional)[0]
    bad = code.replace("xs + [x]", "[x] + xs")
    ok, detail = sandbox.run_functional_tests(bad, "push", functional)
    assert not ok and detail["status"] == "wrong_answer"
    slow = code.replace("return xs + [x]", "while True: pass")
    assert sandbox.run_functional_tests(slow, "push", functional, timeout=1.0)[1]["status"] == "timeout"


def test_lcb_private_tests_decode_and_refuse_globals():
    tests = [{"input": "1", "output": "2", "testtype": "stdin"}]
    blob = base64.b64encode(zlib.compress(pickle.dumps(json.dumps(tests)))).decode()
    assert data.decode_lcb_tests(blob) == tests
    assert data.decode_lcb_tests(json.dumps(tests)) == tests
    evil = base64.b64encode(zlib.compress(pickle.dumps(SimpleNamespace(a=1)))).decode()
    with pytest.raises(pickle.UnpicklingError):
        data.decode_lcb_tests(evil)


def test_code_extraction():
    text = "Here:\n```python\ndef helper():\n    return 1\n```\nand\n```python\ndef f(x):\n    return x\n\nif __name__ == '__main__':\n    print(f(input()))\n```\n"
    code = extract_code(text, "f")
    assert "def f(x)" in code and "__main__" not in code and "helper" not in code
    assert "def helper" in extract_code(text, "helper")
    assert extract_code("```\nx = 1\n```") == "x = 1\n"
    assert extract_code("no fences at all") == "no fences at all"
    assert extract_code("```python\nprint(1)") == "print(1)"
    assert strip_main("x = 1\nif __name__ == '__main__':\n    x = 2\n") .strip() == "x = 1"


def test_mmlu_letter():
    assert mmlu_letter("thinking...\nAnswer: C") == "C"
    assert mmlu_letter("The answer is (B).") == "B"
    assert mmlu_letter("\\boxed{D}") == "D"
    assert mmlu_letter("A") == "A"
    assert mmlu_letter("no idea") is None


# -- BFCL ---------------------------------------------------------------------------------------------

FUNCTION = {"name": "geo.area", "description": "Area.", "parameters": {"type": "dict", "required": ["base", "height"],
            "properties": {"base": {"type": "integer"}, "height": {"type": "float"}, "unit": {"type": "string"},
                           "tags": {"type": "array", "items": {"type": "string"}},
                           "opts": {"type": "dict", "properties": {"fast": {"type": "boolean"}}}}}}
GT = [{"geo.area": {"base": [10], "height": [5.0], "unit": ["square meters", ""], "tags": [["a", "b"], ""],
                    "opts": [{"fast": [True]}, ""]}}]


def call(name="geo_area", **arguments):
    return {"type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def test_bfcl_tools_schema():
    tool = bfcl.to_tools([FUNCTION])[0]["function"]
    assert tool["name"] == "geo_area" and tool["description"].endswith(bfcl.PYTHON_NOTE)
    assert tool["parameters"]["type"] == "object"
    assert tool["parameters"]["properties"]["height"]["type"] == "number"
    assert tool["parameters"]["properties"]["opts"]["type"] == "object"


def test_bfcl_ast_checker():
    ev = lambda calls, cat="simple": bfcl.evaluate(cat, [FUNCTION], calls, GT)[0]  # noqa: E731
    assert ev([call(base=10, height=5)])  # int accepted for float, optional omitted
    assert ev([call(name="geo.area", base=10, height=5.0, unit="Square Meters")])  # standardized strings
    assert ev([call(base=10, height=5, tags=["A", "b"], opts={"fast": True})])
    assert not ev([call(base=10)])  # missing required
    assert not ev([call(base=11, height=5)])  # wrong value
    assert not ev([call(base=10.0, height=5)])  # float for integer
    assert not ev([call(base=10, height=5, color="red")])  # unknown parameter
    assert not ev([call(base=10, height=5, opts={"fast": False})])
    assert not ev([call(name="other", base=10, height=5)])
    assert not ev([])
    assert not ev([call(base=10, height=5), call(base=10, height=5)])  # extra call
    assert not ev([{"function": {"name": "geo_area", "arguments": "{not json"}}])
    assert bfcl.evaluate("irrelevance", [FUNCTION], None)[0]
    assert not bfcl.evaluate("live_irrelevance", [FUNCTION], [call(base=1, height=1)])[0]


def test_bfcl_parallel_any_order():
    gt = [{"geo.area": {"base": [1], "height": [2.0]}}, {"geo.area": {"base": [3], "height": [4.0]}}]
    assert bfcl.evaluate("parallel", [FUNCTION], [call(base=3, height=4), call(base=1, height=2)], gt)[0]
    assert not bfcl.evaluate("parallel", [FUNCTION], [call(base=3, height=4), call(base=3, height=4)], gt)[0]
    assert not bfcl.evaluate("parallel", [FUNCTION], [call(base=3, height=4)], gt)[0]


# -- IFEval -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("instruction,kwargs,response,expected", [
    ("punctuation:no_comma", {}, "No commas here.", True),
    ("punctuation:no_comma", {}, "One, two.", False),
    ("length_constraints:number_words", {"relation": "at least", "num_words": 5}, "one two three four five", True),
    ("length_constraints:number_words", {"relation": "less than", "num_words": 3}, "one two three", False),
    ("length_constraints:number_sentences", {"relation": "less than", "num_sentences": 3}, "Hi there. Dr. Smith came! Ok?", False),
    ("length_constraints:number_sentences", {"relation": "at least", "num_sentences": 2}, "Mr. Smith left. Bye.", True),
    ("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "a\n***\nb", True),
    ("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "a\n***\n***\nb", False),
    ("length_constraints:nth_paragraph_first_word", {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "then"},
     "First.\n\n\"Then, second.", True),
    ("detectable_content:number_placeholders", {"num_placeholders": 2}, "Dear [name] at [address]", True),
    ("detectable_content:postscript", {"postscript_marker": "P.S."}, "Body\nP.S. hello", True),
    ("detectable_content:postscript", {"postscript_marker": "P.P.S"}, "Body\nP.S. hello", False),
    ("detectable_format:number_bullet_lists", {"num_bullets": 2}, "* one\n- two\ntext", True),
    ("detectable_format:number_bullet_lists", {"num_bullets": 3}, "* one\n- two", False),
    ("detectable_format:constrained_response", {}, "My answer is yes.", True),
    ("detectable_format:number_highlighted_sections", {"num_highlights": 2}, "*a* and **b**", True),
    ("detectable_format:multiple_sections", {"section_spliter": "Section", "num_sections": 2}, "Section 1\na\nSection 2\nb", True),
    ("detectable_format:json_format", {}, "```json\n{\"a\": 1}\n```", True),
    ("detectable_format:json_format", {}, "{a: 1}", False),
    ("detectable_format:title", {}, "<<My Title>>\ntext", True),
    ("combination:two_responses", {}, "first answer\n******\nsecond answer", True),
    ("combination:two_responses", {}, "same\n******\nsame", False),
    ("combination:repeat_prompt", {"prompt_to_repeat": "Say hi."}, "say hi. Hi!", True),
    ("startend:end_checker", {"end_phrase": "Any other questions?"}, "Done. Any other questions?\"", True),
    ("startend:quotation", {}, "\"quoted\"", True),
    ("change_case:capital_word_frequency", {"capital_relation": "at least", "capital_frequency": 2}, "THIS is VERY good", True),
    ("change_case:english_capital", {}, "THIS IS ALL IN CAPITALS AND IT IS ENGLISH TEXT FOR THE TEST", True),
    ("change_case:english_lowercase", {}, "this is all lower case and it is english text for the test", True),
    ("change_case:english_lowercase", {}, "This is Not lower", False),
    ("keywords:existence", {"keywords": ["apple", "pie"]}, "Apple and PIE", True),
    ("keywords:frequency", {"keyword": "cat", "relation": "at least", "frequency": 2}, "cat cat", True),
    ("keywords:forbidden_words", {"forbidden_words": ["bad"]}, "this is badly fine", True),
    ("keywords:forbidden_words", {"forbidden_words": ["bad"]}, "this is bad", False),
    ("keywords:letter_frequency", {"letter": "z", "let_relation": "less than", "let_frequency": 2}, "zoo", True),
    ("language:response_language", {"language": "de"}, "Das ist nicht ein Test, und die Katze ist auf dem Tisch.", True),
    ("language:response_language", {"language": "hi"}, "यह एक परीक्षण है और यह भी ठीक है", True),
    ("language:response_language", {"language": "ru"}, "Это не тест, и это тоже хорошо, что мы здесь.", True),
    ("language:response_language", {"language": "ko"}, "이것은 테스트입니다", True),
    ("language:response_language", {"language": "fa"}, "این یک آزمایش است و ما اینجا هستیم", True),
])
def test_ifeval_checkers(instruction, kwargs, response, expected):
    strict, _ = ifeval.check(instruction, response, kwargs)
    assert strict is expected


def test_ifeval_loose_and_aggregate():
    # Loose drops the first line (a preamble) and strips markdown asterisks.
    strict, loose = ifeval.check("startend:quotation", "Sure:\n\"quoted\"", {})
    assert not strict and loose
    item = {"prompt": "p", "instruction_id_list": ["punctuation:no_comma", "startend:quotation"],
            "kwargs": [{}, {"num_words": None}]}
    result = ifeval.score_item(item, "Sure:\n\"no comma\"")
    assert result["strict"] == [True, False] and result["loose"] == [True, True]
    agg = ifeval.aggregate([result, ifeval.score_item(item, "\"ok\"")])
    assert agg["prompt_level_strict_acc"] == 0.5 and agg["inst_level_loose_acc"] == 1.0
    assert set(ifeval.CHECKERS) == {
        "keywords:existence", "keywords:frequency", "keywords:forbidden_words", "keywords:letter_frequency",
        "language:response_language", "length_constraints:number_sentences", "length_constraints:number_paragraphs",
        "length_constraints:number_words", "length_constraints:nth_paragraph_first_word",
        "detectable_content:number_placeholders", "detectable_content:postscript",
        "detectable_format:number_bullet_lists", "detectable_format:constrained_response",
        "detectable_format:number_highlighted_sections", "detectable_format:multiple_sections",
        "detectable_format:json_format", "detectable_format:title", "combination:two_responses",
        "combination:repeat_prompt", "startend:end_checker", "startend:quotation",
        "change_case:capital_word_frequency", "change_case:english_capital", "change_case:english_lowercase",
        "punctuation:no_comma"}


# -- engines ------------------------------------------------------------------------------------------


class HeadLM(nn.Module):
    """Hidden = one-hot(next byte); the head is an identity-like Linear, so the fallback engine's
    lm_head swap is exercised."""

    def __init__(self, vocab=151_700, bias=None):
        super().__init__()
        self.vocab = vocab
        self.lm_head = nn.Linear(251, vocab, bias=True)
        with torch.no_grad():
            self.lm_head.weight.zero_()
            self.lm_head.weight[:251, :251] = 10 * torch.eye(251)
            self.lm_head.bias.zero_()
            if bias is not None:
                self.lm_head.bias[bias] = 100.0

    def forward(self, tokens):
        hidden = nn.functional.one_hot((tokens % 251 + 1) % 251, 251).float()
        return SimpleNamespace(logits=self.lm_head(hidden))


def test_fallback_engine_generate_and_stop():
    engine = FallbackEngine(HeadLM(), ByteTokenizer(), device="cpu", max_batch=2)
    out = engine.generate([[65], [70, 71], [80]], max_new_tokens=4)
    assert [g.token_ids for g in out] == [[66, 67, 68, 69], [72, 73, 74, 75], [81, 82, 83, 84]]
    assert all(g.finish_reason == "length" and g.completion_tokens == 4 for g in out)
    out = engine.generate([[65]], max_new_tokens=10, stop_ids=(68,))
    assert out[0].token_ids == [66, 67] and out[0].finish_reason == "stop" and out[0].completion_tokens == 3
    out = engine.generate([[65]], max_new_tokens=10, stop_strings=["DE"])
    assert out[0].text == "BC" and out[0].finish_reason == "stop"
    sampled = engine.generate([[65]] * 3, max_new_tokens=3, temperature=0.1, top_p=0.9, seed=1)
    assert all(g.token_ids == [66, 67, 68] for g in sampled)  # top-p keeps only the dominant token


def test_fallback_engine_budget_forcing():
    engine = FallbackEngine(HeadLM(bias=65), ByteTokenizer(), device="cpu")  # always emits "A" (65)
    out = engine.generate([[1, THINK]], max_new_tokens=60, max_thinking_tokens=3)[0]
    phrase = list(ByteTokenizer().encode("\n\nI have to answer now within my budget.\n</think>\n\n"))
    assert out.token_ids[:3] == [65, 65, 65] and out.token_ids[3:3 + len(phrase)] == phrase
    closed = engine.generate([[1, THINK, 5, THINK_END]], max_new_tokens=5, max_thinking_tokens=2)[0]
    assert closed.token_ids == [65] * 5  # thinking already closed: no forcing


def test_fallback_engine_loglikelihood_matches_forward():
    model = HeadLM()
    engine = FallbackEngine(model, ByteTokenizer(), device="cpu", batch_tokens=8)
    requests = [([65, 66], [67, 68]), ([65], [70]), ([90, 91, 92], [93])]
    out = engine.loglikelihood(requests)
    for (context, continuation), (score, greedy) in zip(requests, out):
        tokens = torch.tensor([context + continuation])
        logprobs = model(tokens).logits.log_softmax(-1)[0]
        expected = sum(logprobs[len(context) - 1 + j, t].item() for j, t in enumerate(continuation))
        assert score == pytest.approx(expected, abs=1e-5)
        assert greedy == all(t == (p % 251 + 1) % 251 for p, t in zip((context + continuation)[len(context) - 1:-1], continuation))
    assert out[0][1] and out[2][1] and not out[1][1]


def test_tiny_hybrid_fallback_engine():
    from ohara.models.hybrid import Config, HybridCED

    torch.manual_seed(0)
    cfg = Config(vocab_size=300, hidden_size=64, layout="SSFSGPPGPP", encoder_layers=4, num_heads=4, head_dim=16,
                 rotary_dim=8, window=4, topk=5, ngram_dim=64, ngram_vocab=101, ngram_layers=(2, 6), num_experts=8,
                 top_k=2, expert_dim=32, backend="torch", selection_chunk=8, mtp_steps=0, global_rope=True,
                 bridge="last", residual="mhc_identity", optimizer_layout="qwen", gated_norm=True, eos_token_id=0,
                 quantile_balancing=False)
    model = HybridCED(cfg).eval()
    engine = FallbackEngine(model, ByteTokenizer(), device="cpu", max_batch=4)
    prompts = [list(b"hello world"), list(b"abc"), list(b"the quick brown fox")]
    first = engine.generate(prompts, max_new_tokens=5)
    again = engine.generate(prompts[::-1], max_new_tokens=5)[::-1]  # batch order and padding do not matter
    assert [g.token_ids for g in first] == [g.token_ids for g in again]
    assert all(len(g.token_ids) == 5 for g in first)
    with torch.no_grad():  # greedy next token == argmax of an unpadded forward
        logits = model(torch.tensor([prompts[1]])).logits[0, -1]
    assert first[1].token_ids[0] == int(logits.argmax())
    scores = engine.loglikelihood([(prompts[0], first[0].token_ids), (prompts[2], [1, 2])])
    assert scores[0][1] and all(s <= 0 for s, _ in scores)


def test_data_parallel_engine_echo():
    engine = DataParallelEngine(EngineSpec(kind="echo", options={"reply": "ok"}), ["cpu", "cpu"])
    try:
        out = engine.generate([[i] for i in range(9)], max_new_tokens=8)
        assert [g.prompt_tokens for g in out] == [1] * 9 and all(g.text == "ok" for g in out)
        assert engine.loglikelihood([([1], [2, 3])] * 5) == [(-2.0, False)] * 5
        assert engine.kind == "echo"
    finally:
        engine.close()


def test_chat_helper_splits_reasoning_and_tools():
    class Scripted:
        def generate(self, prompts, **kwargs):
            text = ('<think>\nplan\n</think>\n\n<tool_call>\n{"name": "f", "arguments": {"x": 1}}\n</tool_call>')
            ids = list(ByteTokenizer().encode(text))
            return [Generation(ids, text, "stop", len(p), len(ids) + 1) for p in prompts]

    out = chat(Scripted(), ByteTokenizer(), [[{"role": "user", "content": "hi"}]], tools=[[{"type": "function",
               "function": {"name": "f", "parameters": {}}}]], reasoning="medium", max_new_tokens=50)[0]
    assert out["reasoning_content"] == "plan" and out["tool_calls"][0]["function"]["name"] == "f"
    assert json.loads(out["tool_calls"][0]["function"]["arguments"]) == {"x": 1}


# -- end to end on fixtures -------------------------------------------------------------------------------


def write_parquet(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


HE_TEST = ("def check(candidate):\n    inputs = [[1, 2], [5, 5]]\n    results = [3, 10]\n"
           "    for inp, exp in zip(inputs, results):\n        assert candidate(*inp) == exp\n")


@pytest.fixture
def cache(tmp_path):
    raw = tmp_path / "raw"
    write_parquet(raw / "openai/gsm8k/main/test-00000-of-00001.parquet", [
        {"question": "What is 2 plus 3?", "answer": "2+3=5\n#### 5"},
        {"question": "What is 10 minus 4?", "answer": "#### 6"},
        {"question": "What is 7 times 6?", "answer": "#### 42"}])
    write_jsonl(raw / "HuggingFaceH4/MATH-500/test.jsonl", [
        {"problem": "Compute 1/2 + 1/4.", "answer": "\\frac{3}{4}", "unique_id": "test/a/1.json", "level": 1},
        {"problem": "Solve x+1=3.", "answer": "2", "unique_id": "test/a/2.json", "level": 1}])
    write_parquet(raw / "MathArena/aime_2025/data/train-00000-of-00001.parquet", [
        {"problem_idx": 1, "problem": "AIME question one.", "answer": 70}])
    write_parquet(raw / "evalplus/humanevalplus/data/test.parquet", [
        {"task_id": "HumanEval/0", "prompt": "def add(a, b):\n    \"\"\"Add two numbers.\"\"\"\n",
         "canonical_solution": "    return a + b\n", "entry_point": "add", "test": HE_TEST},
        {"task_id": "HumanEval/1", "prompt": "def mul(a, b):\n    \"\"\"Multiply.\"\"\"\n",
         "canonical_solution": "    return a * b\n", "entry_point": "mul",
         "test": HE_TEST.replace("[3, 10]", "[2, 25]")}])
    write_jsonl(raw / "google/IFEval/ifeval_input_data.jsonl", [
        {"key": 1, "prompt": "Write without commas.", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
        {"key": 2, "prompt": "Wrap in quotes.", "instruction_id_list": ["startend:quotation"], "kwargs": [{}]}])
    bfcl_dir = raw / data.BFCL_REPO
    write_jsonl(bfcl_dir / "BFCL_v3_simple.json", [
        {"id": "simple_0", "question": [[{"role": "user", "content": "Area for base 10 height 5"}]], "function": [FUNCTION]},
        {"id": "simple_1", "question": [[{"role": "user", "content": "Area for base 3 height 4"}]], "function": [FUNCTION]}])
    write_jsonl(bfcl_dir / "possible_answer/BFCL_v3_simple.json", [
        {"id": "simple_0", "ground_truth": [{"geo.area": {"base": [10], "height": [5.0]}}]},
        {"id": "simple_1", "ground_truth": [{"geo.area": {"base": [3], "height": [4.0]}}]}])
    write_jsonl(bfcl_dir / "BFCL_v3_irrelevance.json", [
        {"id": "irrelevance_0", "question": [[{"role": "user", "content": "Tell me a joke"}]], "function": [FUNCTION]}])
    subjects = ["anatomy", "astronomy"]
    write_parquet(raw / "cais/mmlu/all/test-00000-of-00001.parquet", [
        {"question": f"Q{k} about {s}?", "subject": s, "choices": ["w", "x", "y", "z"], "answer": k % 2}
        for s in subjects for k in range(2)])
    write_parquet(raw / "cais/mmlu/all/dev-00000-of-00001.parquet", [
        {"question": f"Dev{k} {s}?", "subject": s, "choices": ["w", "x", "y", "z"], "answer": 0}
        for s in subjects for k in range(5)])
    tests = [{"input": "2 3", "output": "5", "testtype": "stdin"}]
    write_jsonl(raw / data.LCB_REPO / "test6.jsonl", [
        {"question_title": "Sum", "question_content": "Print a+b.", "platform": "atcoder", "question_id": "abc1_a",
         "contest_id": "abc1", "contest_date": "2025-03-01T00:00:00", "starter_code": "", "difficulty": "easy",
         "public_test_cases": json.dumps(tests),
         "private_test_cases": base64.b64encode(zlib.compress(pickle.dumps(json.dumps(tests)))).decode(),
         "metadata": "{}"},
        {"question_title": "Old", "question_content": "Too old.", "platform": "atcoder", "question_id": "abc0_a",
         "contest_id": "abc0", "contest_date": "2025-01-05T00:00:00", "starter_code": "", "difficulty": "easy",
         "public_test_cases": json.dumps(tests), "private_test_cases": json.dumps([]), "metadata": "{}"}])
    data.process_lcb(tmp_path)
    return tmp_path


class OracleEngine:
    """Answers chat prompts from a lookup on the prompt text (right for some items, wrong for
    others); log-likelihood prefers the continuation " A"."""

    tokenizer = ByteTokenizer()

    def __init__(self):
        self.calls = []

    def reply(self, prompt):
        if "Area for base 10" in prompt:
            return ('<think>\nuse the tool\n</think>\n\n<tool_call>\n{"name": "geo_area", "arguments": '
                    '{"base": 10, "height": 5}}\n</tool_call>')
        if "Area for base 3" in prompt:
            return '<tool_call>\n{"name": "geo_area", "arguments": {"base": 4, "height": 3}}\n</tool_call>'
        if "Tell me a joke" in prompt:
            return "Why did the chicken cross the road?"
        if "Write without commas" in prompt:
            return "<think>\nok, no commas\n</think>\n\nHere it is without any"
        if "Wrap in quotes" in prompt:
            return "Sure, here: quoted"
        if "Print a+b" in prompt:
            return "```python\na, b = map(int, input().split())\nprint(a + b)\n```"
        if "def add(a, b)" in prompt:
            return "```python\ndef add(a, b):\n    return a + b\n```"
        if "def mul(a, b)" in prompt:
            return "```python\ndef mul(a, b):\n    return a + b\n```"
        if "2 plus 3" in prompt:
            return "<think>\n2+3\n</think>\n\nSo \\boxed{5}."
        if "10 minus 4" in prompt:
            return "It is \\boxed{7}."
        if "Compute 1/2 + 1/4" in prompt:
            return "\\boxed{0.75}"
        if "AIME question one" in prompt:
            return "\\boxed{070}"
        if "Q0 about" in prompt or "Q1 about" in prompt:
            return "Answer: A"
        return "I do not know."

    def generate(self, prompts, *, max_new_tokens, stop_strings=None, **kwargs):
        self.calls.append((len(prompts), max_new_tokens, kwargs))
        out = []
        for p in prompts:
            text = self.reply(self.tokenizer.decode(p))
            ids = list(self.tokenizer.encode(text))[:max_new_tokens]
            out.append(Generation(ids, text, "stop", len(p), len(ids) + 1))
        return out

    def loglikelihood(self, requests):
        return [(0.0 if self.tokenizer.decode(c).strip() == "A" else -1.0 - len(c), False) for _, c in requests]


def test_end_to_end_chat(cache, tmp_path):
    engine = OracleEngine()
    out = tmp_path / "out"
    results = run_suite(ckpt="/ckpt/run/step_00001234", mode="chat", tier="lite", out=out, cache=cache,
                        tasks=["gsm8k", "math500", "aime25", "humaneval", "ifeval", "bfcl", "lcb", "mmlu", "mmlu_ll"],
                        efforts=["off", "medium"], engine_object=engine, tokenizer=engine.tokenizer, workers=2,
                        log=lambda *a: None)
    tasks = results["tasks"]
    assert results["step"] == 1234 and results["lcb_window_start"] == "2025-02-01"
    assert not [k for k, v in tasks.items() if "error" in v], {k: v.get("error") for k, v in tasks.items()}
    assert tasks["gsm8k__off"]["metrics"]["acc"] == pytest.approx(1 / 3)
    assert tasks["math500__medium"]["metrics"]["acc"] == 0.5
    aime = tasks["aime25__off"]
    assert aime["metrics"]["avg@4"] == 1.0 and aime["n_samples"] == 4 and aime["config"]["temperature"] == 0.6
    assert tasks["humaneval__off"]["metrics"]["pass@1_plus"] == 0.5
    assert tasks["ifeval__off"]["metrics"]["prompt_level_strict_acc"] == 0.5
    assert tasks["ifeval__off"]["metrics"]["prompt_level_loose_acc"] == 0.5
    bf = tasks["bfcl__off"]["metrics"]
    assert bf["acc_simple"] == 0.5 and bf["acc_irrelevance"] == 1.0 and bf["acc_macro"] == 0.75
    assert tasks["lcb__off"]["metrics"]["pass@1"] == 1.0 and tasks["lcb__off"]["n_items"] == 1  # old one excluded
    assert tasks["mmlu__off"]["metrics"]["acc"] == 0.5
    assert tasks["mmlu_ll__loglik"]["metrics"]["acc"] == 0.5
    eff = tasks["gsm8k__medium"]["efficiency"]
    assert eff["mean_output_tokens"] > 0 and "p90_output_tokens" in eff and eff["truncated_frac"] == 0.0
    # reasoning effort is in the system prompt; "off" prefills an empty think block
    assert all(c[2]["max_thinking_tokens"] is None for c in engine.calls)
    saved = json.loads((out / "results.json").read_text())
    assert set(saved["tasks"]) == set(tasks)
    table = (out / "results.md").read_text()
    assert "| bfcl | off | acc_macro | 75.0 |" in table
    lines = (out / "samples" / "gsm8k__off.jsonl").read_text().splitlines()
    assert len(lines) == 3 and {"id", "output", "answer", "gold", "correct", "completion_tokens"} <= set(json.loads(lines[0]))
    # resume: a second run with the same --out skips finished pairs
    engine2 = OracleEngine()
    run_suite(ckpt="x", mode="chat", tier="lite", out=out, cache=cache, tasks=["gsm8k"], efforts=["off"],
              engine_object=engine2, tokenizer=engine2.tokenizer, log=lambda *a: None)
    assert engine2.calls == []


def test_end_to_end_base(cache, tmp_path):
    engine = OracleEngine()
    results = run_suite(ckpt="/x/step_7", mode="base", tier="full", out=tmp_path / "base", cache=cache,
                        tasks=["mmlu", "gsm8k", "math500", "humaneval", "bench"], engine_object=engine,
                        tokenizer=engine.tokenizer, workers=2, log=lambda *a: None)
    tasks = results["tasks"]
    assert tasks["mmlu_ll__base"]["metrics"]["acc"] == 0.5
    assert "error" in tasks["bench"]  # no bench datasets in the fixture cache: reported, run goes on
    assert tasks["gsm8k__base"]["config"]["max_new_tokens"] == 512
    assert tasks["humaneval__base"]["n_samples"] == 2
    # base prompts are few-shot text without the chat template
    assert all(c[2].get("max_thinking_tokens") is None for c in engine.calls)
    assert "| bench |  | ERROR |" in markdown(results)


def test_full_tier_variants_and_dump_texts(cache, tmp_path):
    from posttrain.tasks import REGISTRY, Context, dump_texts

    ctx = Context(None, None, str(cache), tier="full", mode="chat")
    names = [v.name for v in REGISTRY["math500"].variants(ctx, ["off", "medium"], ["low", "high"], [1024, 4096])]
    assert names == ["off", "medium", "low", "high", "high@think1024", "high@think4096"]
    aime = REGISTRY["aime25"].variants(ctx, ["medium"], [], [])
    assert aime[0].samples == 16 and aime[0].top_p == 0.95
    assert [v.name for v in REGISTRY["gsm8k"].variants(ctx, ["off"], ["low"], [1024])] == ["off"]
    rows = list(dump_texts(cache, log=lambda *a: None))
    benchmarks = {r["benchmark"] for r in rows}
    assert {"gsm8k", "math500", "aime25", "humaneval", "ifeval", "bfcl", "lcb", "mmlu"} <= benchmarks
    assert all(set(r) == {"benchmark", "id", "text"} and r["text"] for r in rows)
    assert any("What is 2 plus 3?" in r["text"] for r in rows)


def test_run_suite_cli_echo(cache, tmp_path):
    import run_suite as cli

    cli.main(["--ckpt", "/x/step_1", "--mode", "chat", "--tasks", "gsm8k,ifeval", "--reasoning", "off",
              "--engine", "echo", "--devices", "cpu", "--cache", str(cache), "--out", str(tmp_path / "cli")])
    saved = json.loads((tmp_path / "cli" / "results.json").read_text())
    assert saved["engine"] == "echo" and set(saved["tasks"]) == {"gsm8k__off", "ifeval__off"}


def test_fallback_bucketed_fixed_rows_matches_plain():
    """Padding widths to a bucket and rows to max_batch (GPU shape control) changes no output."""
    from ohara.models.hybrid import Config, HybridCED

    torch.manual_seed(0)
    cfg = Config(vocab_size=300, hidden_size=64, layout="SSFSGPPGPP", encoder_layers=4, num_heads=4, head_dim=16,
                 rotary_dim=8, window=4, topk=5, ngram_dim=64, ngram_vocab=101, ngram_layers=(2, 6), num_experts=8,
                 top_k=2, expert_dim=32, backend="torch", selection_chunk=8, mtp_steps=0, global_rope=True,
                 bridge="last", residual="mhc_identity", optimizer_layout="qwen", gated_norm=True, eos_token_id=0,
                 quantile_balancing=False)
    model = HybridCED(cfg).eval()
    prompts = [list(b"hello world"), list(b"abc"), list(b"the quick brown fox")]
    plain = FallbackEngine(model, ByteTokenizer(), device="cpu", max_batch=4).generate(prompts, max_new_tokens=6)
    padded = FallbackEngine(model, ByteTokenizer(), device="cpu", max_batch=4, bucket=16, fixed_rows=True)
    got = padded.generate(prompts, max_new_tokens=6)
    assert [g.token_ids for g in got] == [g.token_ids for g in plain]
    assert padded.loglikelihood([(prompts[0], [1, 2])]) == pytest.approx(
        FallbackEngine(model, ByteTokenizer(), device="cpu").loglikelihood([(prompts[0], [1, 2])]))


def test_default_chat_decode_is_sampled(monkeypatch):
    """Chat tasks default to Qwen3 sampling (greedy loops on the SFT model, INCIDENTS S23); explicit sampling wins."""
    import importlib
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "eval"))
    tasks = importlib.import_module("posttrain.tasks")
    off, med = tasks.chat_variants(["off", "medium"])
    assert (off.temperature, off.top_p) == (0.7, 0.8) and (med.temperature, med.top_p) == (0.6, 0.95)
    (aime,) = tasks.chat_variants(["medium"], **tasks.AIME_SAMPLING)
    assert (aime.temperature, aime.top_p) == (tasks.AIME_SAMPLING["temperature"], tasks.AIME_SAMPLING["top_p"])
    monkeypatch.setenv("OHARA_EVAL_CHAT_DECODE", "greedy")
    (g,) = tasks.chat_variants(["off"])
    assert g.temperature == 0.0


def test_bfcl_missing_ground_truth_does_not_crash():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "eval"))
    from posttrain import bfcl

    fn = [{"name": "f", "description": "", "parameters": {"type": "dict", "properties": {"x": {"type": "integer"}}}}]
    calls = [{"type": "function", "function": {"name": "f", "arguments": '{"x": 1}'}}]
    assert bfcl.evaluate("simple", fn, calls, None) == (False, "no ground truth")
