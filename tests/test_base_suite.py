"""Base suite wrapper (scripts/eval/base_suite.py), fetch_model specs and the transformers engine (CPU)."""

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts/eval") not in sys.path:
    sys.path.append(str(ROOT / "scripts/eval"))

import base_suite  # noqa: E402
import fetch_model  # noqa: E402
from posttrain.engines import FallbackEngine, HFEngine, is_hf_model  # noqa: E402
from posttrain.tasks import BASE_SUITE, REGISTRY, resolve_tasks  # noqa: E402


def test_fetch_model_specs(tmp_path):
    assert fetch_model.parse_spec("hf:joey00072/ohara-d28-a1b-stage1@pre_decay") == ("joey00072/ohara-d28-a1b-stage1", "pre_decay")
    assert fetch_model.parse_spec("Qwen/Qwen3-4B-Base") == ("Qwen/Qwen3-4B-Base", "main")
    assert fetch_model.local_dir("Qwen/Qwen3-4B-Base", tmp_path) == tmp_path / "Qwen__Qwen3-4B-Base@main"
    with pytest.raises(ValueError):
        fetch_model.parse_spec("not-a-repo")


def test_resolve_names(tmp_path):
    assert base_suite.run_name_for_repo("joey00072/ohara-d28-a1b-mid1") == "mid1"
    assert base_suite.run_name_for_repo("Qwen/Qwen3-8B-Base") == "qwen3-8b-base"
    step = tmp_path / "runs" / "mid1" / "ckpt" / "step_00012345"
    step.mkdir(parents=True)
    assert base_suite.resolve(str(step))[1:] == ("mid1", "step_00012345")
    model = fetch_model.local_dir("hf:joey00072/ohara-d28-a1b-stage1@pre_decay", tmp_path)
    model.mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        base_suite.resolve("hf:joey00072/ohara-d28-a1b-stage1@pre_decay", models_root=tmp_path, download=False)
    (model / "COMPLETE").write_text("{}")
    (model / "README.md").write_text("| field | value |\n|---|---|\n| step | 29669 |\n| tokens | 1 |\n")
    path, run, name = base_suite.resolve("hf:joey00072/ohara-d28-a1b-stage1@pre_decay", models_root=tmp_path,
                                         download=False)
    assert (path, run, name) == (model, "stage1", "step_00029669")
    qwen = fetch_model.local_dir("Qwen/Qwen3-4B-Base", tmp_path)
    qwen.mkdir()
    (qwen / "COMPLETE").write_text("{}")
    assert base_suite.resolve("hf:Qwen/Qwen3-4B-Base", models_root=tmp_path, download=False)[1:] == ("qwen3-4b-base", "main")


def test_base_suite_covers_the_benchmarks():
    names = resolve_tasks("base", "full")
    assert names == [t for t in BASE_SUITE if t in REGISTRY]
    for task in ("bench", "mmlu_ll", "mmlu_pro", "agieval", "triviaqa", "nq", "drop", "bbh", "gsm8k", "math500",
                 "humaneval", "mbpp", "cruxeval"):
        assert task in names, task
    assert "aime24" not in resolve_tasks("base", "lite")


def _result(task, metrics, headline, variant="base", **extra):
    return {"task": task, "variant": variant, "headline": headline, "metrics": metrics, **extra}


def _write(out, tasks, **extra):
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"checkpoint": "/c", "tier": "lite", "engine": "x", "wall_seconds": 60,
                                                  "tasks": {f"{t['task']}__{t['variant']}": t for t in tasks}, **extra}))


def test_summary_with_compare_reference_and_long_context(tmp_path):
    root = tmp_path / "evals"
    ours = [_result("bench", {"arc_easy_10shot/acc_norm": 0.8, "macro/preferred": 0.7}, "macro/preferred"),
            _result("gsm8k", {"acc": 0.5}, "acc", efficiency={"mean_output_tokens": 120.0, "p90_output_tokens": 200.0,
                                                               "truncated_frac": 0.01}),
            _result("humaneval", {"pass@1_plus": 0.4, "pass@1_base": 0.5}, "pass@1_plus"),
            _result("mbpp", {"pass@1_plus": 0.3, "pass@1_base": 0.6}, "pass@1_plus"),
            _result("aime25", {"acc": 0.1}, "acc"),
            {"task": "drop", "variant": "", "error": "Traceback\nFileNotFoundError: no drop"}]
    _write(root / "mid1" / "step_00000100", ours)
    _write(root / "stage1" / "step_00029669", [_result("gsm8k", {"acc": 0.25}, "acc")])
    _write(root / "qwen3-4b-base" / "main", [_result("gsm8k", {"acc": 0.85}, "acc")])
    lc = root / "mid1" / "step_00000100" / "long_context"
    lc.mkdir()
    (lc / "results.json").write_text(json.dumps({"summary": {"accuracy": {"niah_single": {
        "32768": {"accuracy": 0.5, "n": 10}, "4096": {"accuracy": 1.0, "n": 10}}}, "gate_pass": False}}))
    summary = base_suite.summarize(root / "mid1" / "step_00000100", "mid1", "step_00000100", root=root,
                                   compare=["stage1/step_00029669", "qwen3-4b-base", "nonexistent"])
    rows = {r["label"]: r for r in summary["rows"]}
    assert summary["compare"] == ["stage1/step_00029669", "qwen3-4b-base/main"]
    gsm = rows["GSM8K (8-shot CoT)"]
    assert gsm["value"] == 0.5 and gsm["compare"] == {"stage1/step_00029669": 0.25, "qwen3-4b-base/main": 0.85}
    assert gsm["reference"]["Qwen3-4B-Base"] == 87.79 and "4-shot" in gsm["reference_setting"]
    assert rows["EvalPlus avg (HE, HE+, MBPP, MBPP+)"]["value"] == pytest.approx(0.45)
    assert rows["AIME 2025 (4-shot, avg)"]["value"] == 0.1
    assert "DROP (3-shot, F1)" not in rows and "drop__" in summary["errors"]
    assert list(summary["long_context"]) == ["niah_single @ 4k", "niah_single @ 32k"]
    md = (root / "mid1" / "step_00000100" / "summary.md").read_text()
    assert "| GSM8K (8-shot CoT) | 50.0 | 25.0 | 85.0 | 87.8 | 89.8 |" in md
    assert "| gsm8k | 120 | 200 | 1.0 |" in md and "gate FAIL" in md


def test_cli_echo_end_to_end(tmp_path):
    """No model, an empty data cache: every task is reported as an error, the summary still builds."""
    out = tmp_path / "out"
    step = tmp_path / "runs" / "r" / "ckpt" / "step_00000007"
    step.mkdir(parents=True)
    base_suite.main(["--ckpt", str(step), "--out", str(out), "--engine", "echo", "--devices", "cpu",
                     "--cache", str(tmp_path / "cache"), "--tasks", "gsm8k,bbh", "--compare", "",
                     "--root", str(tmp_path / "evals")])
    results = json.loads((out / "results.json").read_text())
    assert results["run"] == "r" and results["step_name"] == "step_00000007" and results["mode"] == "base"
    summary = json.loads((out / "summary.json").read_text())
    assert set(summary["errors"]) == {"gsm8k", "bbh"}


# -- transformers engine --------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tiny_qwen(tmp_path_factory):
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    path = tmp_path_factory.mktemp("qwen")
    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=512,
                         tie_word_embeddings=True)
    model = Qwen3ForCausalLM(config).eval()
    model.save_pretrained(path)
    try:
        AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B").save_pretrained(path)
    except OSError:
        pytest.skip("no cached Qwen3 tokenizer")
    return path


def test_hf_engine_matches_full_recompute(tiny_qwen):
    assert is_hf_model(tiny_qwen)
    engine = HFEngine.from_pretrained(str(tiny_qwen), device="cpu", dtype=torch.float32, max_batch=3, max_seq_len=256)
    reference = FallbackEngine(engine.model, engine.tokenizer, device="cpu", max_batch=4, max_seq_len=256)
    prompts = [[100, 200, 300, 400, 500], [7, 8], [42] * 9, [1000, 2000, 3000]]
    got = engine.generate(prompts, max_new_tokens=6, stop_ids=[151643])
    want = reference.generate(prompts, max_new_tokens=6, stop_ids=[151643])
    for g, w, p in zip(got, want, prompts):
        assert g.token_ids == w.token_ids and g.finish_reason == w.finish_reason == "length"
        assert g.prompt_tokens == len(p) and g.completion_tokens == 6
    first = want[0]
    stop = engine.tokenizer.decode(first.token_ids[2:4])
    cut = engine.generate(prompts[:1], max_new_tokens=6, stop_ids=[151643], stop_strings=[stop])[0]
    assert cut.finish_reason == "stop" and stop not in cut.text and len(cut.token_ids) <= 6
    scores = engine.loglikelihood([(prompts[0], first.token_ids[:3])])
    assert scores[0][1] is True and scores[0][0] < 0  # greedy continuation is the argmax


# -- the real ohara engine on an exported tiny HybridCED (CPU) -----------------------------------------


def test_base_suite_with_ohara_serve_engine_on_export(tmp_path):
    """export folder -> base_suite (engine auto = ohara.serve) -> generation + loglik tasks + summary.
    Greedy outputs must equal a full-recompute reference (the fallback engine on the same model)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from ohara.models.hybrid import Config, HybridCED
    from ohara.pretrain.export import export_hf
    from posttrain.engines import load_tokenizer

    try:
        tokenizer = load_tokenizer()
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"Qwen3 tokenizer not cached: {error}")
    cfg = Config(vocab_size=151_936, hidden_size=64, layout="SSFSFGPPGP", encoder_layers=5, num_heads=2, head_dim=32,
                 rotary_dim=16, global_rope=True, window=8, topk=4, bridge="last", residual="mhc_identity",
                 residual_rank=8, gated_norm=True, optimizer_layout="qwen", ngram_layers=(2, 7), ngram_dim=64,
                 ngram_vocab=101, ngram_heads=2, num_experts=4, top_k=2, expert_dim=32, mtp_steps=0,
                 eos_token_id=151643, backend="torch")
    torch.manual_seed(0)
    model = HybridCED(cfg).eval()
    export = tmp_path / "runs" / "tiny" / "ckpt" / "step_00000042"
    export_hf(model.state_dict(), cfg, export, tokenizer=tokenizer, dtype=torch.float32)
    assert not is_hf_model(export)
    cache = tmp_path / "cache"
    gsm = cache / "raw/openai/gsm8k/main"
    gsm.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([{"question": f"What is {k} plus {k}?", "answer": f"{k}+{k}\n#### {2 * k}"}
                                         for k in range(3)]), gsm / "test-00000-of-00001.parquet")
    mmlu = cache / "raw/cais/mmlu/all"
    mmlu.mkdir(parents=True)
    rows = [{"question": f"Q{k}?", "subject": "anatomy", "choices": ["w", "x", "y", "z"], "answer": k % 4} for k in range(4)]
    pq.write_table(pa.Table.from_pylist(rows), mmlu / "test-00000-of-00001.parquet")
    pq.write_table(pa.Table.from_pylist(rows + rows[:1]), mmlu / "dev-00000-of-00001.parquet")
    out = tmp_path / "out"
    base_suite.main(["--ckpt", str(export), "--out", str(out), "--devices", "cpu", "--cache", str(cache),
                     "--tasks", "gsm8k,mmlu", "--max-batch", "2", "--max-seq-len", "2048", "--max-new-tokens", "6",
                     "--compare", "", "--workers", "1"])
    results = json.loads((out / "results.json").read_text())
    assert results["engine"] == "ohara.serve" and results["run"] == "tiny" and results["step_name"] == "step_00000042"
    assert set(results["tasks"]) == {"gsm8k__base", "mmlu_ll__base"}, results["tasks"]
    assert results["tasks"]["mmlu_ll__base"]["n_samples"] == 4
    samples = [json.loads(line) for line in (out / "samples" / "gsm8k__base.jsonl").read_text().splitlines()]
    assert len(samples) == 3 and all(s["completion_tokens"] for s in samples)
    reference = FallbackEngine(model, tokenizer, device="cpu", max_batch=4, max_seq_len=2048)
    from posttrain.tasks import gsm8k_prompt

    prompt = [151643] + tokenizer.encode(gsm8k_prompt("What is 0 plus 0?"), add_special_tokens=False)
    want = reference.generate([prompt], max_new_tokens=6, stop_strings=["Q:", "\n\n"])[0]
    assert samples[0]["output"] == want.text
    summary = json.loads((out / "summary.json").read_text())
    assert {r["task"] for r in summary["rows"]} == {"gsm8k", "mmlu_ll"} and not summary["errors"]


def test_bucketed_loglikelihood_matches_the_engine():
    """kernel_patches.bucketed_loglikelihood (padded widths, fixed row counts) == Engine.loglikelihood."""
    from ohara import qwen3_chat
    from ohara.models.hybrid import Config, HybridCED
    from ohara.serve import Engine
    from posttrain.kernel_patches import bucketed_loglikelihood

    cfg = Config(vocab_size=512, hidden_size=64, layout="SSFSFGPPGP", encoder_layers=5, num_heads=2, head_dim=32,
                 rotary_dim=16, global_rope=True, window=8, topk=4, bridge="last", residual="mhc_identity",
                 residual_rank=8, gated_norm=True, optimizer_layout="qwen", ngram_layers=(2, 7), ngram_dim=64,
                 ngram_vocab=101, ngram_heads=2, num_experts=4, top_k=2, expert_dim=32, mtp_steps=0,
                 eos_token_id=qwen3_chat.ENDOFTEXT % 512, backend="torch")
    torch.manual_seed(0)
    model = HybridCED(cfg).eval()
    from posttrain.engines import ByteTokenizer

    engine = Engine(model, ByteTokenizer(), device="cpu", max_batch=4, max_seq_len=96, prefill_chunk=32, cuda_graphs=False,
                    loglikelihood_tokens=200)
    try:
        g = torch.Generator().manual_seed(1)
        requests = [(torch.randint(1, 500, (int(n),), generator=g).tolist(),
                     torch.randint(1, 500, (int(k),), generator=g).tolist())
                    for n, k in zip(torch.randint(1, 80, (11,), generator=g), torch.randint(1, 5, (11,), generator=g))]
        want = engine.loglikelihood(requests)
        got = bucketed_loglikelihood(engine, requests, bucket=16)
        for (a, ga), (b, gb) in zip(got, want):
            assert a == pytest.approx(b, abs=1e-4) and ga == gb
    finally:
        engine.close()
