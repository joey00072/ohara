"""In-trainer benchmark evals (ohara.pretrain.bench_eval): batched scoring equals a per-request
scorer, sharding over gloo ranks equals one rank, missing tasks are disabled, and a run with
evals trains exactly like one without."""

import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from ohara.distributed.mesh import Mesh, ParallelConfig
from ohara.distributed.parallelize import parallelize
from ohara.models.hybrid import Config, HybridCED
from ohara.pretrain import bench_eval as be
from ohara.pretrain.config import BenchSection, load_config

VOCAB = 97


def tiny(**overrides):
    values = dict(
        vocab_size=VOCAB, hidden_size=32, layout="SFGP", encoder_layers=2, num_heads=2, head_dim=16,
        rotary_dim=8, window=4, topk=16, num_experts=4, top_k=2, expert_dim=16, quantile_balancing=True,
        ngram_layers=(1, 3), ngram_vocab=31, ngram_heads=2, ngram_dim=32, residual="mhc_identity",
        residual_rank=4, backend="torch", mtp_steps=1, optimizer_layout="qwen", gated_norm=True,
        bridge="last", global_rope=True, selection_chunk=8,
    )
    return Config(**(values | overrides))


def encode(texts):
    return [[ord(c) % (VOCAB - 1) + 1 for c in t] for t in texts]


def arc_rows(n, seed):
    g = torch.Generator().manual_seed(seed)
    words = ["red", "blue", "stone", "water", "light", "sun", "a cat", "the moon", "ice", "rain"]

    def pick():
        return " ".join(words[int(i)] for i in torch.randint(0, len(words), (int(torch.randint(1, 4, (1,), generator=g)),),
                                                             generator=g))

    rows = []
    for i in range(n):
        k = 3 + i % 3
        rows.append({"question": f"What is {pick()} made of {i}?", "answerKey": "ABCDE"[i % k],
                     "choices": {"label": list("ABCDE"[:k]), "text": [pick() for _ in range(k)]}})
    return rows


def wino_rows(n):
    return [{"sentence": f"The cup fell on the table because _ was {'wobbly' if i % 2 else 'heavy'}.",
             "option1": "the cup", "option2": "the table", "answer": "12"[i % 2]} for i in range(n)]


def tasks(cap=0):
    """Two tasks: ARC-like with 2-shot prompts (shared contexts) and WinoGrande-like (partial)."""
    arc = be.TASKS["arc_easy"]
    wino = be.TASKS["winogrande"]
    return [("arc_easy_2shot", arc, be.build_examples(0, "arc_easy", 2, arc_rows(13, 0), arc_rows(6, 1), arc, cap, 7)),
            ("winogrande_0shot", wino, be.build_examples(1, "winogrande", 0, wino_rows(7), [], wino, cap, 7))]


def cfg(**overrides):
    return BenchSection(**({"enabled": True, "batch_tokens": 192, "bucket": 8} | overrides))


def solo_mesh():
    dims = SimpleNamespace(tp=1, cp=1, batch=1, data=1)
    return SimpleNamespace(dims=dims, batch_rank=0, rank=0, is_main=True, device=torch.device("cpu"))


def solo_run(model):
    return SimpleNamespace(model=model, module=model, step_sharded=None)


def model(seed=3):
    torch.manual_seed(seed)
    m = HybridCED(tiny())
    for name, buffer in m.named_buffers():
        if name.endswith("router_bias"):
            buffer.normal_()
    return m


def reference_metrics(m, bench, seq_len):
    """Each request on its own, unpadded: summed log-prob of the continuation, then acc/acc_norm."""
    m.eval()
    out = {}
    with torch.no_grad():
        for alias, spec, examples in bench_tasks:
            hits = norms = 0
            for e in examples:
                lls = []
                for (context, continuation) in be.encode_pairs(encode, e.requests, 0):
                    full = (context + continuation)[-(seq_len + 1):]
                    logits = m(torch.tensor([full[:-1]])).logits.float().log_softmax(-1)[0]
                    start = len(full) - 1 - len(continuation)
                    lls.append(sum(logits[start + j, t].item() for j, t in enumerate(continuation)))
                lls = torch.tensor(lls, dtype=torch.float64)
                hits += int(lls.argmax()) == e.gold
                norms += int((lls / torch.tensor(e.norm_lengths, dtype=torch.float64)).argmax()) == e.gold \
                    if spec.norm else 0
            out[f"bench/{alias}/acc"] = hits / len(examples)
            if spec.norm:
                out[f"bench/{alias}/acc_norm"] = norms / len(examples)
    m.train()
    return out


bench_tasks = tasks()


def test_batched_scores_match_per_request_scorer():
    m = model()
    seq_len = 96  # few-shot ARC contexts are longer: left truncation is exercised
    bench = be.BenchEval(cfg(), solo_mesh(), seq_len, tasks=tasks(), encode=encode, pad_id=0)
    assert bench.enabled and len({tuple(b.tokens.shape) for b in bench.batches}) > 1
    logprob, _ = bench.score(solo_run(m), torch.autocast("cpu", enabled=False))
    m.eval()
    with torch.no_grad():
        for example, slots in zip(bench.examples, bench.slots):
            pairs = be.encode_pairs(encode, example.requests, 0)
            for slot, (context, continuation) in zip(slots, pairs):
                full = (context + continuation)[-(seq_len + 1):]
                logits = m(torch.tensor([full[:-1]])).logits.float().log_softmax(-1)[0]
                start = len(full) - 1 - len(continuation)
                expected = sum(logits[start + j, t].item() for j, t in enumerate(continuation))
                assert logprob[slot].item() == pytest.approx(expected, abs=1e-4)
    m.train()
    metrics = bench.run(solo_run(m), torch.autocast("cpu", enabled=False))
    expected = reference_metrics(m, bench, seq_len)
    for key, value in expected.items():
        assert metrics[key] == pytest.approx(value), key
    assert metrics["bench/winogrande_0shot/examples"] == 7 and "bench/macro/acc" in metrics


def test_partial_and_shared_inputs_are_formatted_like_lm_eval():
    wino = be.TASKS["winogrande"].doc(wino_rows(1)[0])
    assert wino.request(1) == ("The cup fell on the table because the table", "was heavy.")
    pairs = be.encode_pairs(encode, [("Answer: ", "yes")], 0)  # trailing space moves to the continuation
    assert pairs == [(encode(["Answer:"])[0], encode([" yes"])[0])]
    # Letter choices after one prompt share an input row.
    rows = be.plan_batches([([5, 6, 7], [8]), ([5, 6, 7], [9])], 16, 4, 64, 0)
    assert len(rows) == 1 and rows[0].tokens.shape == (1, 4) and rows[0].owners.tolist() == [0, 1]


def _sharded_worker(rank, world, rendezvous, out):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world, init_method=rendezvous,
                            timeout=timedelta(seconds=300))
    try:
        mesh = Mesh(ParallelConfig(dense="fsdp", experts="fsdp", fsdp_impl="step"), torch.device("cpu"))
        run = parallelize(HybridCED, tiny(), mesh, seed=3)
        bench = be.BenchEval(cfg(), mesh, 96, tasks=tasks(), encode=encode, pad_id=0)
        metrics = bench.run(run, torch.autocast("cpu", enabled=False))
        if rank == 0:
            Path(out).write_text(json.dumps(metrics))
    finally:
        dist.destroy_process_group()


def test_sharded_all_reduce_matches_one_rank(tmp_path):
    out = tmp_path / "metrics.json"
    mp.spawn(_sharded_worker, args=(3, f"file://{tmp_path / 'pg'}", str(out)), nprocs=3)
    sharded = json.loads(out.read_text())
    torch.manual_seed(3)
    single = HybridCED(tiny())  # parallelize builds from the same seed
    solo = be.BenchEval(cfg(), solo_mesh(), 96, tasks=tasks(), encode=encode, pad_id=0)
    expected = solo.run(solo_run(single), torch.autocast("cpu", enabled=False))
    for key, value in expected.items():
        if key.startswith("bench/"):
            assert sharded[key] == pytest.approx(value), key


def write_arrow(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows)
    with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)


def fake_cache(root):
    base = root / "hf" / "datasets" / "allenai___ai2_arc" / "ARC-Easy" / "0.0.0" / "abc"
    write_arrow(base / "ai2_arc-test.arrow", arc_rows(9, 0))
    write_arrow(base / "ai2_arc-train.arrow", arc_rows(12, 1))
    return root


def test_missing_tasks_are_disabled_and_cached_ones_run(tmp_path, monkeypatch):
    monkeypatch.setattr(be.BenchEval, "_tokenizer", lambda self: (encode, 0))
    section = cfg(cache_dir=str(fake_cache(tmp_path)), tasks=("arc_easy:2", "hellaswag", "nonsense"), max_examples=5)
    bench = be.BenchEval(section, solo_mesh(), 64)
    assert bench.enabled and bench.names == ["arc_easy_2shot", "hellaswag_0shot"] and bench.active == [True, False]
    metrics = bench.run(solo_run(model()), torch.autocast("cpu", enabled=False))
    assert metrics["bench/arc_easy_2shot/examples"] == 5 and not any("hellaswag" in k for k in metrics)
    nothing = be.BenchEval(cfg(cache_dir=str(tmp_path / "empty"), tasks=("piqa",)), solo_mesh(), 64)
    assert not nothing.enabled and nothing.run(None, None) == {}


def test_forward_error_disables_without_raising(tmp_path):
    bench = be.BenchEval(cfg(), solo_mesh(), 48, tasks=tasks(), encode=encode, pad_id=0)
    m = model()

    def broken(*args, **kwargs):
        raise RuntimeError("boom")

    run = SimpleNamespace(model=m, module=broken, step_sharded=None)
    assert bench.run(run, torch.autocast("cpu", enabled=False)) == {}
    assert not bench.enabled and m.training and "forward" not in m.lm_head.__dict__


def _trainer_worker(rank, world, rendezvous, out, cache, enabled):
    import os

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(29700 + enabled), RANK="0", WORLD_SIZE="1")
    torch.set_num_threads(1)
    from ohara.pretrain.train import Trainer

    be.BenchEval._tokenizer = lambda self: (encode, 0)
    overrides = [f"logging.out_dir={out}", "logging.wandb_mode=disabled", "logging.log_every=1",
                 "runtime.compile=none", "batch.seq_len=32", "batch.micro_batch=2", "batch.batch_tokens=128",
                 "batch.total_tokens=1280", "batch.max_steps=6", "schedule.warmup_steps=2",
                 "optim.compile=False", "parallel.fsdp_param_dtype=fp32", f"bench.enabled={enabled}", "bench.every=2", f"bench.cache_dir={cache}",
                 "bench.tasks=('arc_easy:2',)", "bench.bucket=8", "bench.batch_tokens=128"]
    trainer = Trainer(tiny(), load_config(overrides=overrides))
    try:
        trainer.train()
    finally:
        dist.destroy_process_group()


def test_training_after_eval_is_identical(tmp_path):
    cache = fake_cache(tmp_path / "cache")
    losses = {}
    for enabled in (False, True):
        out = tmp_path / f"run{int(enabled)}"
        mp.spawn(_trainer_worker, args=(1, None, str(out), str(cache), enabled), nprocs=1)
        rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
        losses[enabled] = [(r["step"], r["loss"], r["grad_norm"]) for r in rows if "loss" in r]
        if enabled:
            bench_steps = [r["step"] for r in rows if "bench/arc_easy_2shot/acc" in r]
            assert bench_steps == [2, 4, 5, 6]  # every 2 steps, plus the 50% milestone (step 5 of 10)
    assert len(losses[False]) == 6 and losses[True] == losses[False]
