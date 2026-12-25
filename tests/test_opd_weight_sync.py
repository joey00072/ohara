import pytest
import torch
from safetensors.torch import load_file

from ohara.models.hybrid import Config, HybridCED
from ohara.opd.weight_sync import export_entries, iter_export_tensors
from ohara.pretrain.export import export_hf


def tiny(**overrides):
    # Same small model as tests/test_pretrain_export.py (mHC, n-gram tables, MoE with router bias).
    values = dict(vocab_size=300, hidden_size=64, layout="SSSFGPPP", encoder_layers=4, num_heads=2,
                  head_dim=32, window=8, topk=6, ngram_dim=64, ngram_vocab=101, num_experts=8, top_k=2,
                  expert_dim=32, backend="torch", selection_chunk=16, residual="mhc_identity",
                  quantile_balancing=True, ngram_layers=(2, 6), mtp_steps=0, eos_token_id=0)
    return Config(**(values | overrides))


@pytest.mark.parametrize("layout", ["split", "w13"])
def test_sync_stream_matches_hf_export(tmp_path, layout):
    """What the engines receive (names, shapes, values) is exactly the HF export the plugin loads."""
    cfg = tiny(expert_layout=layout)
    model = HybridCED(cfg)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_()
    out = export_hf(model.state_dict(), cfg, tmp_path / "export")
    exported = {}
    for f in sorted(out.glob("*.safetensors")):
        exported |= load_file(f)
    entries = export_entries(model)
    streamed = dict(iter_export_tensors(model, entries))
    assert [e[1] for e in entries] == list(streamed)
    assert set(streamed) == set(exported)
    assert any(n.endswith("router_bias") for n in streamed) and any(n.endswith(".w_gate") for n in streamed)
    for name, tensor in streamed.items():
        e = next(x for x in entries if x[1] == name)
        assert tuple(tensor.shape) == tuple(e[2]) and tensor.dtype == e[3]
        torch.testing.assert_close(tensor, exported[name].to(tensor.dtype), rtol=0, atol=0)


def test_model_policy_forward_matches_logits_reference():
    torch.manual_seed(0)
    cfg = tiny()
    model = HybridCED(cfg)
    tokens = torch.randint(1, 300, (2, 24))
    targets = torch.randint(1, 300, (2, 24))
    targets[:, :5] = -1
    with torch.no_grad():
        logits = model(tokens).logits.float()
        lp = logits.log_softmax(-1).gather(-1, targets.clamp_min(0)[..., None]).squeeze(-1)
    ref = lp + torch.randn_like(lp)
    out = model(tokens, targets, policy={"ref": ref, "old": lp.clone(), "correction": "icepop"})
    valid = targets != -1
    torch.testing.assert_close(out.token_logprobs[valid], lp[valid], rtol=1e-4, atol=1e-4)
    out.loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad()
    # Reference: -mean(adv * ratio * lp) with ratio = 1 (old == current) through the plain logits path.
    lp2 = model(tokens).logits.float().log_softmax(-1).gather(-1, targets.clamp_min(0)[..., None]).squeeze(-1)
    adv = (ref - lp).clamp(-5, 5)
    loss = -(adv * lp2)[valid].mean()
    aux = model(tokens, targets).auxiliary_loss
    (loss + aux).backward()
    for n, p in model.named_parameters():
        if n in grads and "router" not in n:
            torch.testing.assert_close(grads[n], p.grad, rtol=2e-3, atol=2e-5, msg=n)


def test_row_sharded_tables_report_global_shape_and_gather():
    """O-D9: the trainer row-shards the n-gram tables (plain local tensors); sync must send the full table."""
    import torch.nn as nn

    from ohara.distributed.utils import RowShardedEmbedding
    from ohara.opd import weight_sync

    class FakeRows(RowShardedEmbedding):
        def __init__(self, full):
            nn.Module.__init__(self)
            self.group = None
            self.num_embeddings, self.embedding_dim = full.shape
            self.rows_per_rank = full.shape[0]
            self.start = 0
            self.weight = nn.Parameter(full.clone())

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.table = FakeRows(torch.randn(10, 4))
            self.lin = nn.Linear(4, 3)

    m = M()
    entries = weight_sync.export_entries(m)
    assert {e[1]: tuple(e[2]) for e in entries}["table.weight"] == (10, 4)
    streamed = dict(weight_sync.iter_export_tensors(m, entries))
    torch.testing.assert_close(streamed["table.weight"].float(), m.table.weight.detach().bfloat16().float())
