import importlib.util
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ohara.models.hybrid import Config, HybridCED

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("long_context_eval", ROOT / "scripts/eval/long_context_eval.py")
lce = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = lce  # dataclasses look their module up
spec.loader.exec_module(lce)

TOK = lce.ByteTokenizer()
HAY = lce.SyntheticHaystack(TOK)


def tiny(**overrides):
    values = dict(vocab_size=300, hidden_size=64, layout="SSFSGPPGPP", encoder_layers=4, num_heads=4,
                  head_dim=16, rotary_dim=8, window=4, topk=5, ngram_dim=64, ngram_vocab=101,
                  ngram_layers=(2, 6), num_experts=8, top_k=2, expert_dim=32, backend="torch",
                  selection_chunk=8, mtp_steps=0, global_rope=True, bridge="last", residual="mhc_identity",
                  optimizer_layout="qwen", gated_norm=True, eos_token_id=TOK.eos_id, quantile_balancing=False)
    return Config(**(values | overrides))


def sample(task, length=1024, index=0, seed=0, haystack=HAY):
    return lce.make_sample(task, length, index, TOK, haystack, seed=seed, depth_repeats=2)


@pytest.mark.parametrize("task", lce.TASKS)
def test_samples_are_deterministic_and_exact_length(task):
    a, b = sample(task, index=3), sample(task, index=3)
    assert a.tokens == b.tokens and a.answer == b.answer
    assert sample(task, index=4).tokens != a.tokens
    assert sample(task, index=3, seed=1).tokens != a.tokens
    for length in (700, 1024, 2048):
        s = sample(task, length=length, index=1)
        assert len(s.tokens) == length + 1 and s.tokens[0] == TOK.eos_id
        assert s.positions == list(range(s.answer_start - 1, length))
        assert len(s.positions) == len(s.answer_tokens) > 0


def test_answers_match_the_hidden_facts():
    s = sample("niah_single", index=5)
    text = TOK.decode(s.tokens)
    value = s.answer.strip()
    assert len(value) == 7 and value.isdigit()
    assert f"One of the special magic numbers for {s.meta['key']} is: {value}." in text
    assert text.endswith(f"mentioned in the provided text is {value}")

    s = sample("niah_multikey", index=2)
    text = TOK.decode(s.tokens)
    assert text.count("One of the special magic numbers for") == 4
    assert f"for {s.meta['key']} is: {s.answer.strip()}." in text

    s = sample("niah_multivalue", index=1)
    text = TOK.decode(s.tokens[:s.answer_start])
    values = s.answer.strip().split(", ")
    assert len(values) == 4
    found = [text.index(f"for {s.meta['key']} is: {v}.") for v in values]
    assert found == sorted(found)  # answer lists the values in text order

    s = sample("kv_retrieval", index=7)
    text = TOK.decode(s.tokens[:s.answer_start])
    assert f'"{s.meta["key"]}": "{s.answer.strip()}",' in text
    assert s.meta["pairs"] > 5 and "special magic" not in text

    s = sample("variable_tracking", index=0)
    text = TOK.decode(s.tokens[:s.answer_start])
    chain = s.answer.strip().split(", ")
    assert chain == s.meta["chain"] and len(chain) == 5
    assert f"VAR {chain[0]} = {s.meta['value']}." in text
    places = [text.index(f"VAR {b} = VAR {a}.") for a, b in zip(chain, chain[1:])]
    assert text.index(f"VAR {chain[0]} =") < places[0] and places == sorted(places)


@pytest.mark.parametrize("depth_index", range(len(lce.DEPTHS)))
def test_niah_needle_lands_at_its_depth(depth_index):
    length = 4096
    s = sample("niah_single", length=length, index=depth_index)
    assert s.depth == lce.DEPTHS[depth_index]
    start = s.meta["needle_starts"][0]
    needle = TOK.encode(" One of the special magic numbers for")
    assert s.tokens[start:start + len(needle)] == needle
    assert start == 0 or TOK.boundaries()[s.tokens[start - 1]]  # after a sentence end
    intro = len(TOK.encode(lce.NIAH_INTRO)) + 1
    tail = length + 1 - s.answer_start + 200  # question + answer, roughly
    haystack = length - intro - tail
    assert abs(start - intro - s.depth / 100 * haystack) <= lce.SNAP + 200


def test_token_haystack_reads_shards_without_eos(tmp_path):
    text = " ".join(f"Sentence number {i} is here." for i in range(400))
    tokens = TOK.encode(text)
    tokens[100] = tokens[900] = TOK.eos_id
    part = tmp_path / "web" / "val"
    part.mkdir(parents=True)
    np.asarray(tokens, dtype="<u4").tofile(part / "000000.bin")
    (part / "000000.json").write_text(json.dumps({"tokens": len(tokens)}))
    manifest = tmp_path / "val.json"
    manifest.write_text(json.dumps({"root": str(tmp_path), "sources": {"web": ["web/val"]},
                                    "phases": [{"start_tokens": 0, "weights": {"web": 1.0}}]}))
    haystack = lce.make_haystack(str(manifest), TOK)
    a = haystack.tokens(20_000, random.Random(1))  # longer than the shard: wraps around
    assert len(a) == 20_000 and TOK.eos_id not in a
    assert a == haystack.tokens(20_000, random.Random(1))
    s = sample("niah_single", length=2048, haystack=haystack)
    assert len(s.tokens) == 2049 and "Sentence number" in TOK.decode(s.tokens)


def _reference(model, s, scaling=None):
    """Full-vocabulary logits of every position, then the answer positions."""
    from ohara.pretrain.long_context import forward

    tokens = torch.tensor(s.tokens)[None]
    with torch.no_grad():
        logits = model(tokens[:, :-1]).logits if scaling is None else forward(model, tokens[:, :-1],
                                                                              scaling=scaling).logits
    return torch.log_softmax(logits[0, s.positions].float(), -1)


@pytest.mark.parametrize("yarn", ["none", "8:64"])
def test_scorer_matches_full_logits_and_greedy_decoding(yarn):
    torch.manual_seed(0)
    model = HybridCED(tiny()).eval()
    scaling = lce.resolve_scaling(yarn, {})
    head = model.lm_head
    s = sample("niah_multivalue", length=768, index=2)
    result = lce.score(model, s, scaling)
    assert model.lm_head is head
    reference = _reference(model, s, scaling)
    targets = torch.tensor(s.answer_tokens)
    assert result["predicted"] == reference.argmax(-1).tolist()
    expected = reference.gather(-1, targets[:, None]).mean().item()
    assert result["logprob"] == pytest.approx(expected, abs=1e-4)
    assert result["correct"] == (reference.argmax(-1) == targets).all().item()

    # Make the gold answer the model's own greedy continuation: it must score as correct,
    # and any single wrong answer token must make it incorrect.
    prompt = s.tokens[:s.answer_start]
    generated = []
    for _ in range(len(s.answer_tokens)):
        with torch.no_grad():
            tokens = torch.tensor(prompt + generated)[None]
            logits = model(tokens).logits if scaling is None else _forward(model, tokens, scaling)
        generated.append(int(logits[0, -1].argmax()))
    greedy = lce.Sample(s.task, s.length, s.index, prompt + generated, s.answer_start, "")
    assert len(greedy.tokens) == s.length + 1
    result = lce.score(model, greedy, scaling)
    assert result["correct"] and result["token_accuracy"] == 1.0
    wrong = list(greedy.tokens)
    wrong[-1] = (wrong[-1] + 1) % TOK.vocab_size
    result = lce.score(model, lce.Sample(s.task, s.length, s.index, wrong, s.answer_start, ""), scaling)
    assert not result["correct"] and result["token_accuracy"] == pytest.approx(1 - 1 / len(s.answer_tokens))


def _forward(model, tokens, scaling):
    from ohara.pretrain.long_context import forward

    return forward(model, tokens, scaling=scaling).logits


def test_run_and_report_on_tiny_model(tmp_path):
    torch.manual_seed(0)
    model = HybridCED(tiny()).eval()
    items = lce.work_items(["niah_single", "kv_retrieval"], [512, 768], samples=2, depth_repeats=1)
    assert len(items) == 2 * (11 + 2) and items[0][0] == 512
    records = lce.run(model, items[:4] + items[-2:], TOK, HAY, seed=0, depth_repeats=1, scaling=None)
    assert all("error" not in r and isinstance(r["correct"], bool) for r in records)
    summary = lce.summarize(records, stage_length=512)
    assert set(summary["gate"]) == {512}
    text = lce.markdown(summary)
    assert "niah_single" in text and "Gate" in text


def _record(task, length, correct, depth=None):
    return {"task": task, "length": length, "index": 0, "depth": depth, "correct": correct,
            "token_accuracy": float(correct), "logprob": -0.1, "seconds": 1.0}


def test_gate_and_depth_table():
    records = [_record("niah_single", 32768, i < 10, depth=d) for i, d in enumerate(lce.DEPTHS)]
    records += [_record("niah_multikey", 32768, True)] * 9
    records += [_record("niah_single", 131072, i % 2 == 0, depth=d) for i, d in enumerate(lce.DEPTHS)]
    records += [_record("kv_retrieval", 131072, False)]
    summary = lce.summarize(records, stage_length=32768)
    assert summary["gate"][32768]["niah"] == pytest.approx(19 / 20) and summary["gate"][32768]["pass"]
    assert 131072 not in summary["gate"] and summary["gate_pass"]
    assert summary["niah_depth"][100][32768] == 0.0 and summary["niah_depth"][0][131072] == 1.0
    failing = lce.summarize(records, stage_length=131072)
    assert not failing["gate"][131072]["pass"] and not failing["gate_pass"]
    errored = lce.summarize(records + [{"task": "niah_multikey", "length": 32768, "error": "OOM"}], 32768)
    assert not errored["gate"][32768]["pass"]


def test_load_model_from_dcp_step_dir(tmp_path):
    import torch.distributed.checkpoint as dcp

    from ohara.pretrain.export import save_run_config

    torch.manual_seed(0)
    model = HybridCED(tiny()).eval()
    root = tmp_path / "ckpt"
    save_run_config(root, tiny(eos_token_id=0), parallel="test")  # the n-gram resets at EOS: overridden
    step = root / "step_00000010"
    dcp.save({f"model.{k}": v for k, v in model.state_dict().items()}, checkpoint_id=step, no_dist=True)
    loaded, values = lce.load_model(step, eos_token_id=TOK.eos_id, dtype=torch.float32)
    assert loaded.config.eos_token_id == TOK.eos_id and values["parallel"] == "test"
    tokens = torch.randint(0, 257, (1, 32))
    with torch.no_grad():
        torch.testing.assert_close(loaded(tokens).logits, model(tokens).logits)


def test_qwen_tokenizer_seams_are_canonical():
    try:
        tok = lce.HFTokenizer.load("Qwen/Qwen3-0.6B")
    except Exception as error:  # noqa: BLE001 - offline / not cached
        pytest.skip(f"Qwen tokenizer unavailable: {error}")
    assert tok.eos_id == lce.EOS_ID and lce._separator(tok)
    for task in lce.TASKS:
        s = lce.make_sample(task, 4096, 0, tok, lce.SyntheticHaystack(tok), depth_repeats=1)
        assert len(s.tokens) == 4097
        tail = tok.decode(s.tokens[:s.answer_start])
        assert tok.encode(tail[-200:] + s.answer)[-len(s.answer_tokens):] == s.answer_tokens
        assert s.answer.startswith(" ") and s.answer.strip() == s.answer[1:]
