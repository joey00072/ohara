import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ohara.models.hybrid import Config, HybridCED

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "scripts" / "eval"))


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "eval" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tiny_model():
    cfg = Config(vocab_size=300, hidden_size=64, layout="SSSFGPPP", encoder_layers=4, num_heads=2, head_dim=32,
                 window=8, topk=6, ngram_dim=64, ngram_vocab=101, num_experts=8, top_k=2, expert_dim=32,
                 backend="torch", selection_chunk=16, residual="mhc_identity", ngram_layers=(2, 6), mtp_steps=0,
                 eos_token_id=0)
    torch.manual_seed(0)
    return HybridCED(cfg).eval()


def test_suites_match_marin_and_tiers_resolve():
    suites = script("suites")
    assert [(t["task"], t["shots"]) for t in suites.CORE] == [
        ("agieval_lsat_ar", 3), ("arc_easy", 10), ("arc_challenge", 10), ("boolq", 10), ("commonsense_qa", 10),
        ("copa", 0), ("hellaswag", 0), ("hellaswag", 10), ("lambada_openai", 0), ("openbookqa", 0),
        ("piqa", 10), ("wsc273", 0), ("winogrande", 0)]
    assert {t["alias"] for t in suites.MMLU} == {"mmlu_0shot", "mmlu_5shot"}
    for tier in suites.TIERS.values():
        assert all(name in suites.SUITES for name in tier)
    fast = {(t["task"], t["shots"]) for t in suites.MC_FAST}
    assert fast <= {(t["task"], t["shots"]) for t in suites.CORE} and len(fast) == 5
    assert len(suites.PPL_SETS) == 16 + 7
    assert ("hellaswag", 10) in suites.harness_tasks() and ("mmlu", 5) in suites.harness_tasks()


def test_flatten_renames_to_marin_aliases():
    evaluate = script("evaluate")
    results = {"results": {"hellaswag": {"acc,none": 0.3, "acc_stderr,none": "N/A"}}}
    assert evaluate.flatten_results(results, prefix="lm_eval", rename=lambda t: f"{t}_10shot") == {
        "lm_eval/hellaswag_10shot/acc": 0.3}


@pytest.fixture
def lm():
    pytest.importorskip("lm_eval")
    from ohara_lm import OharaLM

    tokenizer = SimpleNamespace(eos_token_id=0, encode=lambda s, add_special_tokens=False: [ord(c) % 300 for c in s],
                                decode=lambda ids: "".join(chr(i) for i in ids))
    return OharaLM(tiny_model(), tokenizer, batch_size=3, batch_tokens=24, max_length=64, device="cpu", head_chunk=5)


def test_wrapper_shares_rows_and_packs_by_tokens(lm):
    # Two requests share an input row (one-token answers after one prompt), one is longer than the budget.
    requests = [(None, [5, 6, 7], [8]), (None, [5, 6, 7], [9]), (None, [5, 6], [7, 8]),
                (None, list(range(1, 30)), [3, 4]), (None, [1], [2, 3, 4])]
    scores = lm._loglikelihood_tokens(requests)
    for (_, context, continuation), (score, greedy) in zip(requests, scores):
        full = torch.tensor([context + continuation])
        with torch.no_grad():
            logprobs = lm.model(full[:, :-1]).logits.float().log_softmax(-1)[0, len(context) - 1:]
        assert score == pytest.approx(logprobs.gather(-1, torch.tensor(continuation)[:, None]).sum().item(), abs=1e-4)
        assert greedy == bool((logprobs.argmax(-1) == torch.tensor(continuation)).all())


def test_batched_generation_matches_one_by_one(lm):
    def greedy(context, budget):
        tokens = lm.tok_encode(context)
        out = []
        for _ in range(budget):
            with torch.no_grad():
                token = int(lm.model(torch.tensor([tokens + out])).logits[0, -1].argmax())
            if token == 0:
                break
            out.append(token)
        return lm.tok_decode(out)

    requests = [SimpleNamespace(args=(c, {"until": ["\x00never"], "max_gen_toks": b}))
                for c, b in (("abc", 4), ("hello world", 3), ("x", 5))]
    assert lm.generate_until(requests) == [greedy(r.args[0], r.args[1]["max_gen_toks"]) for r in requests]
    stop = greedy("abc", 4)[1:2]
    if stop:  # A stop string ends the row and is cut from the output.
        request = SimpleNamespace(args=("abc", {"until": [stop], "max_gen_toks": 4}))
        assert lm.generate_until([request]) == [greedy("abc", 4).split(stop)[0]]


def test_watcher_tiers_temporaries_and_token_thinning(tmp_path):
    watch = script("watch")
    for sub, step, milestone in (("", 100, None), ("", 300, "pre_decay"), ("temporary/", 200, None),
                                 ("temporary/", 400, None)):
        path = tmp_path / f"{sub}step_{step:08d}"
        path.mkdir(parents=True)
        (path / "trainer.json").write_text(json.dumps({"step": step, "tokens": step * 10, "milestone": milestone}))
    assert [e["step"] for e in watch.discover(tmp_path)] == [100, 300]
    entries = watch.discover(tmp_path, temporary=True)
    assert [(e["step"], e["kind"]) for e in entries] == [(100, "periodic"), (200, "periodic"), (300, "pre_decay"),
                                                         (400, "periodic")]
    # Periodic checkpoints closer than every_tokens to the last evaluated one are skipped.
    chosen = watch.select(entries, done=set(), eval_every=1, backlog=5, every_tokens=1500, last_tokens=1000)
    assert [e["step"] for e in chosen] == [300, 400]
    chosen = watch.select(entries, done=set(), eval_every=1, backlog=5, every_tokens=3500, last_tokens=1000)
    assert [e["step"] for e in chosen] == [300]
    args = watch.parse_args(["--ckpt-root", str(tmp_path), "--work-dir", str(tmp_path / "eval"),
                             "--fast", "bpb", "--full", "bpb,core"])
    watcher = watch.Watcher(args)
    watcher.kinds = {300: "pre_decay", 400: "periodic"}
    assert watcher.suites(300) == ["bpb", "core"] and watcher.suites(400) == ["bpb"]


def test_document_separator_is_training_endoftext():
    pytest.importorskip("lm_eval")
    from ohara_lm import document_separator

    qwen = SimpleNamespace(eos_token_id=151645, unk_token_id=None,
                           convert_tokens_to_ids=lambda t: {"<|endoftext|>": 151643}.get(t))
    assert document_separator(qwen) == 151643
    assert document_separator(SimpleNamespace(eos_token_id=7)) == 7
