"""scripts/eval/bench_ckpt.py: the trainer's bench on one model, no process group."""

import importlib.util
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_bench_eval as T  # noqa: E402

from ohara.pretrain import bench_eval as be  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "bench_ckpt", Path(__file__).resolve().parents[1] / "scripts/eval/bench_ckpt.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)


def test_run_bench_matches_the_trainer_path():
    m = T.model()
    metrics = B.run_bench(m, T.cfg(), 96, torch.device("cpu"), tasks=T.tasks(), encode=T.encode, pad_id=0)
    trainer = be.BenchEval(T.cfg(), T.solo_mesh(), 96, tasks=T.tasks(), encode=T.encode, pad_id=0)
    expected = trainer.run(T.solo_run(T.model()), torch.autocast("cpu", enabled=False))
    for key, value in expected.items():
        if key.endswith(("/acc", "/acc_norm")):
            assert metrics[key] == value, key


def test_run_bench_on_a_transformers_model_matches_direct_loglik():
    """HF baselines (Qwen3/Qwen3.5) go through the same BenchEval path: the lm_head swap must
    work on a transformers causal LM, and every choice must equal a direct log-likelihood argmax."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    hf = Qwen3ForCausalLM(Qwen3Config(vocab_size=T.VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                      max_position_embeddings=256)).eval()
    metrics = B.run_bench(hf, T.cfg(), 96, torch.device("cpu"), tasks=T.tasks(), encode=T.encode, pad_id=0)
    assert set(metrics) >= {"bench/arc_easy_2shot/acc", "bench/arc_easy_2shot/acc_norm", "bench/winogrande_0shot/acc",
                            "bench/macro/preferred"}
    for name, _, examples in T.tasks():
        correct = 0
        for e in examples:
            pairs = be.encode_pairs(T.encode, e.requests, 0)
            scores = []
            for context, continuation in pairs:
                ids = torch.tensor([(context + continuation)[-97:]])
                with torch.no_grad():
                    logprobs = hf(ids[:, :-1]).logits[0].float().log_softmax(-1)
                n = len(continuation)
                scores.append(sum(logprobs[-n + k, t].item() for k, t in enumerate(continuation)))
            correct += int(max(range(len(scores)), key=scores.__getitem__) == e.gold)
        assert abs(metrics[f"bench/{name}/acc"] - correct / len(examples)) < 1e-9, name
