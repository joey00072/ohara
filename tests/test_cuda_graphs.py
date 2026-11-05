import pytest
import torch

from ohara.distributed import cuda_graphs
from ohara.distributed.expert_parallel import ExpertParallelExperts, _keys, moe_modules, shard_experts
from ohara.kernels import attention
from ohara.models.hybrid import Config, HybridCED
from ohara.models.qwen38.model import Experts

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def small(**overrides):
    values = dict(vocab_size=300, hidden_size=128, layout="SSSFGPPP", encoder_layers=4, num_heads=2,
                  head_dim=32, window=8, topk=6, ngram_dim=128, ngram_vocab=101, num_experts=8, top_k=2,
                  expert_dim=64, selection_chunk=16, residual="mhc_identity", gated_norm=True,
                  optimizer_layout="qwen", quantile_balancing=True, ngram_layers=(2,), global_rope=True,
                  bridge="last", mtp_steps=0)
    return Config(**(values | overrides))


def build(cfg, device):
    torch.manual_seed(0)
    model = HybridCED(cfg).to(device)
    for module in list(model.modules()):
        if isinstance(module, Experts):
            shard_experts(module, 0, 1, None)  # the trainer's expert module, as in fsdp_full
    return model


def test_compile_model_wiring_and_qb_store():
    model = build(small(backend="torch"), "cpu")
    original = attention.sparse_index_attention
    try:
        cuda_graphs.compile_model(model)
        assert attention.sparse_index_attention._eager
        cuda_graphs._eager_sparse_attention()  # idempotent
        assert attention.sparse_index_attention._original is original
    finally:
        attention.sparse_index_attention = original
    modules = moe_modules(model)
    assert modules and all(isinstance(m, ExpertParallelExperts) for m in modules)
    assert all(m._accumulate_qb.__func__ is cuda_graphs._accumulate_qb for m in modules)
    assert len(model._forward_pre_hooks) == 1
    module = modules[0]
    module.reset_qb_stats()
    logits, alpha = torch.randn(5, 8), torch.randn(5, 8)
    module._accumulate_qb(logits, alpha)
    valid = torch.tensor([True, False, True, True, False])
    module._accumulate_qb(logits, alpha, valid)
    assert torch.equal(module.qb_parts[0], _keys(logits - alpha))
    assert torch.equal(module.qb_parts[1], _keys((logits - alpha)[valid]))


@cuda
def test_graphed_blocks_match_compiled_blocks_over_micro_batches():
    """Same losses, gradients and quantile samples as plain per-block compile over micro-batches
    with different tokens: earlier samples stay intact and no replay reuses a stale sparse plan."""
    cfg = small(backend="cuda")
    reference, model = build(cfg, "cuda"), build(cfg, "cuda")
    for module in [*reference.blocks(), *reference.ngrams, reference.readout, reference.encoder_readout]:
        if module is not None:
            module.forward = torch.compile(module.forward)
    original = attention.sparse_index_attention
    try:
        cuda_graphs.compile_model(model)
        batches = [torch.randint(0, 300, (2, 64), device="cuda", generator=torch.Generator("cuda").manual_seed(i))
                   for i in range(5)]
        results = []
        for net in (reference, model):
            for m in moe_modules(net):
                m.reset_qb_stats()
            losses, grads = [], []
            for tokens in batches:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = net(tokens, tokens.roll(-1, 1), loss_chunk_size=16).loss
                loss.backward()
                losses.append(loss.detach().clone())
                grads.append({n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None})
                net.zero_grad(set_to_none=True)
            results.append((losses, grads, [[p.clone() for p in m.qb_parts] for m in moe_modules(net)]))
    finally:
        attention.sparse_index_attention = original
    (losses_a, grads_a, qb_a), (losses_b, grads_b, qb_b) = results
    # Warmup, recording and replays all reproduce plain per-block compile bitwise.
    assert torch.equal(torch.stack(losses_b), torch.stack(losses_a))
    for a, b in zip(grads_a, grads_b):
        assert a.keys() == b.keys()
        for name in a:
            assert torch.equal(a[name], b[name]), name
    for parts_a, parts_b in zip(qb_a, qb_b):
        assert len(parts_a) == len(parts_b) == len(batches)
        for x, y in zip(parts_a, parts_b):
            assert torch.equal(x, y)
