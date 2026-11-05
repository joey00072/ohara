import pytest
import torch

from ohara.models.hybrid import Config, HybridCED
from ohara.models.hybrid.model import Pass, attend, select_tokens


def small(**overrides):
    values = dict(vocab_size=300, hidden_size=64, layout="SSSFGPPP", encoder_layers=4, num_heads=2,
                  head_dim=32, window=8, topk=6, ngram_dim=64, ngram_vocab=101, num_experts=8,
                  top_k=2, expert_dim=32, backend="torch", selection_chunk=16)
    return Config(**(values | overrides))


@pytest.mark.parametrize("residual", ["gated", "mhc", "mhc_identity", "plain"])
@pytest.mark.parametrize("bridge,local", [("fa", "forced"), ("last", "gated"), ("none", "forced")])
def test_every_parameter_trains(residual, bridge, local):
    torch.manual_seed(0)
    model = HybridCED(small(residual=residual, bridge=bridge, decoder_local=local, ngram_layers=(2, 5)))
    tokens = torch.randint(0, 300, (2, 40))
    model(tokens, tokens.roll(-1, 1)).loss.backward()
    assert [n for n, p in model.named_parameters() if p.grad is None] == []


@pytest.mark.parametrize("residual", ["gated", "mhc"])
def test_future_tokens_do_not_change_earlier_logits(residual):
    torch.manual_seed(0)
    model = HybridCED(small(residual=residual, mtp_steps=0)).eval()
    a = torch.randint(1, 300, (1, 40))
    b = a.clone()
    b[0, 30] = (b[0, 30] + 7) % 300
    # Sinkhorn reductions may round differently; a leak would be O(1).
    torch.testing.assert_close(model(a).logits[0, :30], model(b).logits[0, :30], atol=1e-5, rtol=0)


def test_bridged_decoder_kv_depends_only_on_encoder_states():
    torch.manual_seed(0)
    model = HybridCED(small(mtp_steps=0)).eval()
    captured = []
    g = model.layers[4].attention
    g.kv.register_forward_hook(lambda module, inputs, output: captured.append(inputs[0]))
    tokens = torch.randint(1, 300, (1, 24))
    model(tokens)
    # The G layer's KV projection reads the encoder F layer's input, not its own.
    encoder_input = []
    model.layers[3].attention.q_gate.register_forward_hook(lambda m, i, o: encoder_input.append(i[0]))
    model(tokens)
    assert torch.equal(captured[-1], encoder_input[-1])


def test_selection_keeps_window_plus_topk_causal_tokens():
    torch.manual_seed(0)
    q, k = torch.randn(2, 50, 4, 16), torch.randn(2, 50, 1, 16)
    state = Pass(50, q.device, window=5)
    mask = select_tokens(q, k, state.positions, window=5, topk=7, chunk=16)
    assert not mask.triu(1).any()
    counts = mask.sum(-1)
    expected = torch.clamp(torch.arange(50) + 1, max=12)
    assert torch.equal(counts, expected.expand(2, -1))
    assert mask[:, torch.arange(50), torch.arange(50)].all()


def test_flops_count_sparse_layers_below_dense():
    sparse = HybridCED(small(topk=4))
    dense = HybridCED(small(topk=4096))
    assert sparse.estimate_flops(512) < dense.estimate_flops(512)


def test_layout_validation():
    with pytest.raises(ValueError):
        small(layout="PSSFGPPP")
    with pytest.raises(ValueError):
        small(layout="SSGFGPPP")


def test_global_rope_stays_causal_and_trains():
    torch.manual_seed(0)
    model = HybridCED(small(global_rope=True, decoder_local="gated", bridge="last"))
    tokens = torch.randint(1, 300, (2, 40))
    model(tokens, tokens.roll(-1, 1)).loss.backward()
    assert [n for n, p in model.named_parameters() if p.grad is None] == []
    model.eval()
    b = tokens[:1].clone()
    b[0, 30] = (b[0, 30] + 7) % 300
    torch.testing.assert_close(model(tokens[:1]).logits[0, :30], model(b).logits[0, :30], atol=1e-5, rtol=0)


def test_exclusive_attention_output_is_orthogonal_to_own_value():
    q, k, v = torch.randn(2, 20, 4, 16), torch.randn(2, 20, 1, 16), torch.randn(2, 20, 1, 16)
    y = attend(q, k, v, causal=True, exclusive=True)
    assert (y * v).sum(-1).abs().max() < 1e-4


@pytest.mark.parametrize("xsa", ["all", "swa", "global", "decoder", "last2"])
def test_exclusive_layers_stay_causal_and_train(xsa):
    torch.manual_seed(0)
    cfg = small(xsa=xsa, decoder_local="gated", bridge="last", global_rope=True)
    model = HybridCED(cfg)
    assert any(layer.attention.exclusive for layer in model.layers)
    tokens = torch.randint(1, 300, (2, 40))
    model(tokens, tokens.roll(-1, 1)).loss.backward()
    assert [n for n, p in model.named_parameters() if p.grad is None] == []
    model.eval()
    b = tokens[:1].clone()
    b[0, 30] = (b[0, 30] + 7) % 300
    torch.testing.assert_close(model(tokens[:1]).logits[0, :30], model(b).logits[0, :30], atol=1e-5, rtol=0)


def test_exclusive_layer_selection():
    cfg = small(xsa="last3")
    assert [cfg.exclusive(i) for i in range(8)] == [False] * 5 + [True] * 3
    assert [small(xsa="swa").exclusive(i) for i in range(8)] == [True] * 3 + [False] * 5
    with pytest.raises(ValueError):
        small(xsa="first2")


@pytest.mark.parametrize("scale", ["nanochat", "moonlight"])
def test_qwen_optimizer_layout_trains_every_parameter(scale):
    from ohara.optimizer import build_muon_adamw

    torch.manual_seed(0)
    model = HybridCED(small(optimizer_layout="qwen", gated_norm=True, residual="mhc_identity",
                            decoder_local="gated", bridge="last"))
    optimizer = build_muon_adamw(model, matrix_learning_rate=0.01, embedding_learning_rate=0.1,
                                 unembedding_learning_rate=0.004, scalar_learning_rate=0.1,
                                 weight_decay=0.1, muon_update_scale=scale)
    names = {group["name"] for group in optimizer.param_groups}
    assert "adam_matrices" in names and any(name.startswith("head_matrix") for name in names)
    adam = {id(p) for g in optimizer.param_groups if g["name"] == "adam_matrices" for p in g["params"]}
    router = model.layers[0].experts.router.weight
    assert id(router) in adam and id(model.layers[0].attention.gate.weight) in adam
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    tokens = torch.randint(0, 300, (2, 40))
    model(tokens, tokens.roll(-1, 1)).loss.backward()
    optimizer.step()
    unchanged = [name for name, p in model.named_parameters() if torch.equal(p, before[name])]
    assert unchanged == []


def test_per_head_muon_orthogonalizes_each_head():
    from ohara.optimizer import MuonAdamW

    torch.manual_seed(0)
    weight = torch.nn.Parameter(torch.zeros(8, 16))
    weight.grad = torch.randn(8, 16)
    MuonAdamW([{"name": "w", "kind": "muon", "params": [weight], "lr": 1.0, "initial_lr": 1.0,
                "lr_scale": 1.0, "momentum": 0.0, "ns_steps": 5, "beta2": 0.95, "weight_decay": 0.0,
                "block_rows": 4}]).step()
    blocks = weight.detach().view(2, 4, 16)
    # Each 4-row head block is (close to) semi-orthogonal on its own: equal singular values.
    for block in blocks:
        s = torch.linalg.svdvals(block)
        assert s.max() / s.min() < 1.6
