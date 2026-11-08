"""Chat-mode MMLU-Pro and GPQA-Diamond (scripts/eval/posttrain/chat_mc.py), CPU, no network."""

import csv
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts/eval") not in sys.path:
    sys.path.append(str(ROOT / "scripts/eval"))

from posttrain import tasks  # noqa: E402,F401  (registers the extra modules)
from posttrain.chat_mc import REGISTRY, _load_gpqa, choice_letter  # noqa: E402
from posttrain.engines import ByteTokenizer, Generation  # noqa: E402
from posttrain.runner import run_suite  # noqa: E402
from posttrain.tasks import resolve_tasks  # noqa: E402


@pytest.mark.parametrize("text,letters,expected", [
    ("so...\nAnswer: J", "ABCDEFGHIJ", "J"), ("The answer is (C).", "ABCD", "C"), ("**Answer: B**", "ABCD", "B"),
    ("Answer: E", "ABCD", None), ("\\boxed{\\text{(G)}}", "ABCDEFGHIJ", "G"), ("I think it is D", "ABCD", "D"),
    ("Answer: A\nwait\nAnswer: H", "ABCDEFGHIJ", "H"), ("", "ABCD", None), (None, "ABCD", None),
])
def test_choice_letter(text, letters, expected):
    assert choice_letter(text, letters) == expected


def _gpqa_csv(path, n):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, ["Record ID", "Question", "Correct Answer", "Incorrect Answer 1",
                                    "Incorrect Answer 2", "Incorrect Answer 3", "High-level domain"])
        writer.writeheader()
        for k in range(n):
            writer.writerow({"Record ID": f"rec{k}", "Question": f"GPQA question {k}?", "Correct Answer": f"right{k}",
                             "Incorrect Answer 1": "w1", "Incorrect Answer 2": "w2", "Incorrect Answer 3": "w3",
                             "High-level domain": "Physics"})


def test_gpqa_shuffle_is_fixed_and_gold_tracks_the_answer(tmp_path):
    _gpqa_csv(tmp_path / "raw/Idavidrein/gpqa/gpqa_diamond.csv", 40)
    first, again = _load_gpqa(tmp_path), _load_gpqa(tmp_path)
    assert first == again
    for item in first:
        assert item["options"]["ABCD".index(item["gold"])] == item["id"].replace("gpqa/rec", "right")
    assert len({i["gold"] for i in first}) > 1  # not always A


class Oracle:
    tokenizer = ByteTokenizer()

    def generate(self, prompts, *, max_new_tokens, **_):
        out = []
        for p in prompts:
            text = self.tokenizer.decode(p)
            reply = "Answer: B" if ("GPQA question 0" in text or "Pro q0" in text) else "Answer: A"
            ids = list(self.tokenizer.encode(reply))
            out.append(Generation(ids, reply, "stop", len(p), len(ids) + 1))
        return out


def test_end_to_end_chat_mc(tmp_path):
    cache = tmp_path / "cache"
    _gpqa_csv(cache / "raw/Idavidrein/gpqa/gpqa_diamond.csv", 3)
    path = cache / "raw/TIGER-Lab/MMLU-Pro/data/test-00000-of-00001.parquet"
    path.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([
        {"question_id": k, "question": f"Pro q{k}", "options": [f"o{j}" for j in range(10)], "answer": "B",
         "answer_index": 1 if k == 0 else 3, "category": "math" if k < 2 else "law"} for k in range(4)]), path)
    assert resolve_tasks("chat", "lite", ["mmlu_pro", "gpqa"]) == ["mmlu_pro_chat", "gpqa"]
    assert {"mmlu_pro_chat", "gpqa"} <= set(resolve_tasks("chat", "lite"))
    engine = Oracle()
    results = run_suite(ckpt="x", mode="chat", tier="lite", out=tmp_path / "out", cache=cache,
                        tasks=["mmlu_pro_chat", "gpqa"], efforts=["off"], engine_object=engine,
                        tokenizer=engine.tokenizer, log=lambda *a: None)
    t = results["tasks"]
    assert t["mmlu_pro_chat__off"]["metrics"] == {"acc": 0.25, "acc_law": 0.0, "acc_math": 0.5}
    gold = {i["id"]: i["gold"] for i in _load_gpqa(cache)}
    expected = (int(gold["gpqa/rec0"] == "B") + int(gold["gpqa/rec1"] == "A") + int(gold["gpqa/rec2"] == "A")) / 3
    assert t["gpqa__off"]["metrics"]["acc"] == pytest.approx(expected)
    assert "J) o9" in json.dumps(REGISTRY["mmlu_pro_chat"].prompt(
        {"question": "q", "options": [f"o{j}" for j in range(10)]}))


def test_gpqa_mirror_fallback(tmp_path):
    path = tmp_path / "raw/fingertap/GPQA-Diamond/test/gpqa_diamond.parquet"
    path.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([
        {"question": "Which?\n\na) x\nb) y\n\nA. d\nB. a two-line\nanswer\nC. b\nD. c", "answer": "B"},
        {"question": "Q2\n\nA. 1\nB. 2\nC. 3\nD. 4", "answer": "D"}]), path)
    items = _load_gpqa(tmp_path)  # no Idavidrein/gpqa in the cache: the mirror is used
    assert items[0]["question"] == "Which?\n\na) x\nb) y"
    assert items[0]["options"] == ["d", "a two-line\nanswer", "b", "c"] and items[0]["gold"] == "B"
    assert items[1]["options"] == ["1", "2", "3", "4"] and items[1]["id"] == "gpqa_mirror/1"
