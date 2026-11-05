import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ohara.models.hybrid import Config, HybridCED
from ohara.pretrain.export import (
    PushConfig,
    config_from_dict,
    export_hf,
    load_hf,
    milestone_steps,
    model_state_from_checkpoint,
    push_checkpoint,
    read_manifest,
    record_checkpoint,
    save_run_config,
)

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "eval" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tiny(**overrides):
    values = dict(vocab_size=300, hidden_size=64, layout="SSSFGPPP", encoder_layers=4, num_heads=2,
                  head_dim=32, window=8, topk=6, ngram_dim=64, ngram_vocab=101, num_experts=8, top_k=2,
                  expert_dim=32, backend="torch", selection_chunk=16, residual="mhc_identity",
                  quantile_balancing=True, ngram_layers=(2, 6), mtp_steps=0, eos_token_id=0)
    return Config(**(values | overrides))


def model(cfg, seed=0):
    torch.manual_seed(seed)
    m = HybridCED(cfg).eval()
    for name, buffer in m.named_buffers():
        if name.endswith("router_bias"):
            buffer.normal_()  # A solved quantile-balancing bias, so it must survive export.
    return m


@pytest.mark.parametrize("dtype", [None, torch.bfloat16])
def test_round_trip_reproduces_logits_exactly(tmp_path, dtype):
    cfg = tiny()
    reference = model(cfg)
    out = export_hf(reference.state_dict(), cfg, tmp_path, dtype=dtype, max_shard_size="100KB",
                    info={"step": 7, "tokens": 7000})
    assert (out / "model.safetensors.index.json").exists() and (out / "README.md").exists()
    payload = json.loads((out / "config.json").read_text())
    assert payload["ohara_info"]["step"] == 7 and config_from_dict(payload) == cfg
    loaded = load_hf(out)
    if dtype is not None:
        reference = reference.to(dtype)
    assert loaded.layers[0].experts.router_bias.dtype == torch.float32
    assert loaded.embedding.weight.dtype == (dtype or torch.float32)
    tokens = torch.randint(0, cfg.vocab_size, (2, 40))
    with torch.no_grad():
        assert torch.equal(reference(tokens).logits, loaded(tokens).logits)
    assert not loaded.layers[0].experts.expert_counts.any()


def test_export_rejects_incomplete_state(tmp_path):
    cfg = tiny()
    state = model(cfg).state_dict()
    state.pop("lm_head.weight")
    with pytest.raises(KeyError):
        export_hf(state, cfg, tmp_path)


def test_reads_only_model_weights_from_dcp_and_torch_files(tmp_path):
    import torch.distributed.checkpoint as dcp

    cfg = tiny()
    state = model(cfg, seed=3).state_dict()
    dcp.save({"model": state, "optim": {"momentum": torch.ones(5)}}, checkpoint_id=str(tmp_path / "dcp"),
             no_dist=True)
    loaded = model_state_from_checkpoint(tmp_path / "dcp", cfg)
    assert loaded.keys() == state.keys() and all(torch.equal(loaded[k], v) for k, v in state.items())
    compiled = {f"_orig_mod.{k}": v for k, v in state.items()}
    torch.save({"model": compiled, "step": 1}, tmp_path / "ckpt.pt")
    loaded = model_state_from_checkpoint(tmp_path / "ckpt.pt", cfg)
    assert all(torch.equal(loaded[k], v) for k, v in state.items())


def test_milestones_and_push_config():
    assert milestone_steps(1000, (0.25, 0.5, 0.75, 1.0), (790,)) == [250, 500, 750, 790, 1000]
    assert PushConfig().repo_id is None and PushConfig().private and PushConfig().artifacts == "weights"
    with pytest.raises(ValueError):
        PushConfig(artifacts="everything")
    with pytest.raises(ValueError):
        PushConfig(fractions=(0.0,))


class FakeApi:
    def __init__(self, failures=0):
        self.calls, self.failures, self.branches = [], failures, ["step-0000100", "step-0000200"]

    def create_repo(self, repo, private, exist_ok):
        self.calls.append(("create_repo", repo, private))

    def upload_folder(self, **kwargs):
        if self.failures:
            self.failures -= 1
            raise ConnectionError("flaky")
        self.calls.append(("upload_folder", kwargs.get("path_in_repo")))
        return SimpleNamespace(oid=f"commit{len(self.calls)}")

    def create_branch(self, repo, branch, revision, exist_ok):
        self.branches.append(branch)
        self.calls.append(("create_branch", branch, revision))

    def list_repo_refs(self, repo):
        return SimpleNamespace(branches=[SimpleNamespace(name=b) for b in self.branches + ["main"]])

    def delete_branch(self, repo, branch):
        self.branches.remove(branch)
        self.calls.append(("delete_branch", branch))


def test_push_is_private_retries_and_keeps_last_branches(tmp_path):
    api = FakeApi(failures=2)
    push = PushConfig(repo_id="joey00072/ohara-push-test", keep_last=2)
    branch = push_checkpoint(tmp_path, push, step=300, state_dir=tmp_path, api=api, delay=0)
    assert branch == "step-0000300"
    assert api.calls[0] == ("create_repo", "joey00072/ohara-push-test", True)
    assert [c for c in api.calls if c[0] == "upload_folder"] == [("upload_folder", None)]  # Weights only.
    assert ("delete_branch", "step-0000100") in api.calls and api.branches == ["step-0000200", "step-0000300"]
    api = FakeApi()
    push_checkpoint(tmp_path, PushConfig(repo_id="r", artifacts="full", keep_last=0), step=1,
                    state_dir=tmp_path, api=api, delay=0)
    assert ("upload_folder", "training_state") in api.calls
    assert ("create_branch", "step-0000001", "commit3") in api.calls
    with pytest.raises(ConnectionError):
        push_checkpoint(tmp_path, PushConfig(repo_id="r", attempts=2), step=1, api=FakeApi(failures=5), delay=0)


def test_manifest_and_watcher_selection(tmp_path):
    save_run_config(tmp_path, tiny())
    assert config_from_dict(json.loads((tmp_path / "config.json").read_text())) == tiny()
    for step in range(100, 900, 100):
        record_checkpoint(tmp_path, step, tmp_path / f"step_{step}", tokens=step * 10,
                          kind="milestone" if step == 400 else "periodic")
    with open(tmp_path / "manifest.jsonl", "a") as f:
        f.write('{"step": 9')  # A line still being written is ignored.
    entries = read_manifest(tmp_path)
    assert [e["step"] for e in entries] == list(range(100, 900, 100))
    watch = script("watch")
    chosen = watch.select(entries, done={800}, eval_every=2, backlog=2)
    # Milestones first, then the newest periodic ones, skipping finished checkpoints.
    assert [e["step"] for e in chosen] == [400, 700, 500]


def test_native_bpb_matches_model_loss():
    evaluate = script("evaluate")
    cfg = tiny()
    m = model(cfg)
    tokens = torch.randint(1, cfg.vocab_size, (3 * 33,))
    result = evaluate.bits_per_byte(m, tokens, torch.ones(cfg.vocab_size, dtype=torch.long),
                                    sequence_length=32, batch_size=2)
    blocks = tokens.view(3, 33)
    with torch.no_grad():
        loss = m(blocks[:, :-1], blocks[:, 1:]).loss.item()
    assert result["tokens"] == 96 and result["bpb"] == pytest.approx(loss / math.log(2), rel=1e-5)
    bytes_ = torch.full((cfg.vocab_size,), 2)
    bytes_[0] = 0  # Special tokens carry no bytes and are not scored.
    halved = evaluate.bits_per_byte(m, tokens, bytes_, sequence_length=32)
    assert halved["bpb"] == pytest.approx(result["bpb"] / 2, rel=1e-5)


def test_flatten_harness_results():
    evaluate = script("evaluate")
    results = {"results": {"piqa": {"alias": "piqa", "acc,none": 0.5, "acc_stderr,none": 0.1},
                           "gsm8k": {"exact_match,strict-match": 0.25}}}
    assert evaluate.flatten_results(results) == {
        "eval/piqa/acc": 0.5, "eval/piqa/acc_stderr": 0.1, "eval/gsm8k/exact_match_strict-match": 0.25}


def test_lm_eval_wrapper_scores_continuations():
    pytest.importorskip("lm_eval")
    import sys

    sys.path.insert(0, str(ROOT / "scripts" / "eval"))
    from ohara_lm import OharaLM

    cfg = tiny()
    m = model(cfg)
    tokenizer = SimpleNamespace(eos_token_id=0, encode=lambda s, add_special_tokens=False: [ord(c) for c in s],
                                decode=lambda ids: "".join(map(chr, ids)))
    lm = OharaLM(m, tokenizer, batch_size=2, max_length=64, device="cpu")
    requests = [(None, [5, 6, 7], [8, 9]), (None, [5, 6, 7, 10, 11], [12]), (None, [1], [2, 3, 4])]
    scores = lm._loglikelihood_tokens(requests)
    for (_, context, continuation), (score, greedy) in zip(requests, scores):
        full = torch.tensor([context + continuation])
        with torch.no_grad():
            logprobs = m(full[:, :-1]).logits.float().log_softmax(-1)[0, len(context) - 1:]
        expected = logprobs.gather(-1, torch.tensor(continuation)[:, None]).sum().item()
        assert score == pytest.approx(expected, abs=1e-4)
        assert greedy == bool((logprobs.argmax(-1) == torch.tensor(continuation)).all())
    request = SimpleNamespace(args=("abc", {"until": ["\n"], "max_gen_toks": 3}))
    assert len(lm.generate_until([request])) == 1


def test_watcher_reads_w3_checkpoint_dirs_and_metrics_config(tmp_path):
    from dataclasses import asdict

    from ohara.pretrain.export import read_config

    for step, milestone in ((100, None), (200, "25%"), (300, "pre_decay")):
        (tmp_path / f"step_{step:08d}").mkdir()
        meta = {"step": step, "tokens": step * 10, "milestone": milestone}
        (tmp_path / f"step_{step:08d}" / "trainer.json").write_text(json.dumps(meta))
    (tmp_path / "step_00000400").mkdir()  # Still being written: no trainer.json.
    entries = script("watch").discover(tmp_path)
    assert [(e["step"], e["kind"]) for e in entries] == [(100, "periodic"), (200, "milestone"), (300, "pre_decay")]
    log = tmp_path / "metrics.jsonl"
    log.write_text(json.dumps({"event": "config", "model": asdict(tiny())}) + "\n" + '{"event": "train"}\n')
    assert read_config(log) == tiny()


# -- export from checkpoints saved under real meshes (gloo, CPU) -------------------------------

MESH_SEED = 11


def mesh_cfg():
    return tiny(layout="SFGP", encoder_layers=2, num_experts=4, ngram_layers=(1, 3), ngram_vocab=31,
                optimizer_layout="qwen", gated_norm=True, mtp_steps=1)


def reference_model(cfg):
    torch.manual_seed(MESH_SEED)
    m = HybridCED(cfg)
    solved_bias(m)
    return m.eval()


def solved_bias(m):
    generator = torch.Generator().manual_seed(1)
    for name, buffer in m.named_buffers():
        if name.endswith("router_bias"):
            buffer.copy_(torch.randn(buffer.shape, generator=generator))


def _mesh_worker(rank, world, layout, rendezvous, directory):
    from datetime import timedelta

    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp

    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world, init_method=rendezvous,
                            timeout=timedelta(seconds=300))
    cfg = mesh_cfg()
    if layout.startswith("w3"):  # W3's trainer: EP-sharded experts, row-sharded n-gram tables.
        from ohara.distributed.mesh import Mesh, ParallelConfig
        from ohara.distributed.parallelize import parallelize
        from ohara.pretrain import checkpoint as ckpt
        from ohara.pretrain.config import PretrainConfig
        from ohara.pretrain.train import build_optimizer

        mesh = Mesh(ParallelConfig(ep=int(layout[5:])), torch.device("cpu"))
        m = parallelize(HybridCED, cfg, mesh, seed=MESH_SEED).model
        solved_bias(m)
        optimizer = build_optimizer(m, PretrainConfig(), mesh)
        ckpt.Checkpointer(directory, m, optimizer, mesh, async_save=False).save(1, {"tokens": 1, "data": {}})
    else:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import Shard, distribute_tensor

        m = reference_model(cfg)
        if layout == "fsdp":
            from torch.distributed.checkpoint.state_dict import get_model_state_dict
            from torch.distributed.fsdp import fully_shard

            mesh = init_device_mesh("cpu", (world,))
            for layer in m.layers:
                fully_shard(layer, mesh=mesh)
            fully_shard(m, mesh=mesh)
            state = {f"model.{k}": v for k, v in get_model_state_dict(m).items()}
        else:  # 2-D FSDP x TP placements (row shard on dim 0, column shard on dim 1), stored in bf16.
            mesh = init_device_mesh("cpu", (2, world // 2), mesh_dim_names=("dp_shard", "tp"))
            state = {}
            for k, v in m.state_dict().items():
                v = v.to(torch.bfloat16) if v.is_floating_point() and not k.endswith("router_bias") else v
                placements = [Shard(0), Shard(1)] if v.ndim >= 2 else [Shard(0), Shard(0)] if v.ndim else None
                state[f"model._orig_mod.{k}"] = distribute_tensor(v, mesh, placements) if placements else v
        dcp.save(state, checkpoint_id=directory)
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.parametrize("layout,world", [("w3_ep2", 4), ("w3_ep4", 4), ("fsdp", 2), ("fsdp_tp", 4)])
def test_export_from_sharded_checkpoint_matches_single_process(tmp_path, layout, world):
    import torch.multiprocessing as mp

    directory = tmp_path / "ckpt"
    mp.spawn(_mesh_worker, args=(world, layout, f"file://{tmp_path / 'pg'}", str(directory)), nprocs=world)
    path = directory / "step_00000001" if layout.startswith("w3") else directory
    cfg = mesh_cfg()
    state = model_state_from_checkpoint(path, cfg)
    reference = reference_model(cfg)
    stored = torch.bfloat16 if layout == "fsdp_tp" else None
    out = export_hf(state, cfg, tmp_path / "export", dtype=stored)
    loaded = load_hf(out)
    if stored is not None:
        reference = reference.to(stored)
    tokens = torch.randint(0, cfg.vocab_size, (2, 24))
    with torch.no_grad():
        assert torch.equal(reference(tokens).logits, loaded(tokens).logits)
    assert torch.equal(loaded.layers[0].experts.router_bias, reference.layers[0].experts.router_bias.float())


def test_bpb_reads_w4_uint32_shards(tmp_path):
    import numpy as np

    evaluate = script("evaluate")
    ids = np.arange(151_000, 151_010, dtype=np.uint32)
    ids.tofile(tmp_path / "000000.bin")
    (tmp_path / "000000.json").write_text(json.dumps({"tokens": len(ids), "eos_id": 151643}))
    assert evaluate.load_tokens(tmp_path / "000000.bin", None, 6).tolist() == ids[:6].tolist()
