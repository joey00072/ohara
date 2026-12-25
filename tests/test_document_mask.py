"""Per-document attention masking of packed rows (``Config.document_mask``): a packed row's logits,
loss and gradients equal running each document alone, in every component (RoPE, S/F/G/P attention,
top-k selection, n-gram convolution, MTP), through ``HybridCED.forward`` and ``long_context.forward``."""

import pytest
import torch

import ohara.pretrain.long_context as lc
from ohara.distributed.context_parallel import Local
from ohara.kernels import attention as kernels
from ohara.kernels.attention import (
    causal_attention,
    causal_lse,
    document_ends,
    document_mask,
    document_starts,
    indices_mask,
    select_topk,
    sliding_window_attention,
    sparse_index_attention,
    window_mask,
)
from ohara.models.hybrid import Config, HybridCED
from ohara.models.hybrid.model import NGramBlock, attend
from ohara.pretrain.data import document_positions

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
EOS = 1


def tiny(**overrides):
    """Production-like layout at toy size: S/F encoder, G/P decoder, bridge=last, global RoPE,
    mHC identity, two n-gram modules, MoE everywhere, MTP on."""
    values = dict(vocab_size=64, hidden_size=64, layout="SFSFGPPGP", encoder_layers=4, num_heads=4, head_dim=16,
                  swa_kv_heads=2, global_kv_heads=1, rotary_dim=8, global_rope=True, window=8, topk=6,
                  bridge="last", decoder_local="forced", residual="mhc_identity", num_experts=4, top_k=2,
                  expert_dim=32, ngram_layers=(2, 6), ngram_vocab=31, ngram_heads=2, ngram_dim=32,
                  eos_token_id=EOS, mtp_steps=1, router_aux_coef=0.0, optimizer_layout="qwen", gated_norm=True,
                  document_mask=True)
    return Config(**(values | overrides))


def documents(lengths, vocab=64, seed=1, device="cpu"):
    """Random documents, each ending in EOS (no EOS inside)."""
    g = torch.Generator().manual_seed(seed)
    return [torch.cat([torch.randint(2, vocab, (n - 1,), generator=g), torch.tensor([EOS])]).to(device)
            for n in lengths]


def doc_targets(doc, seed):
    """Next-token targets inside the document; the last position and a few random ones ignored."""
    g = torch.Generator().manual_seed(seed)
    targets = torch.cat([doc[1:], doc.new_tensor([-1])])
    return targets.masked_fill(torch.rand(len(doc), generator=g) < 0.2, -1)


LENGTHS = [5, 30, 3, 20, 1, 1]  # Shorter than the window, longer than window + topk, padding EOS.


def test_document_starts_and_ends():
    tokens = torch.tensor([[5, 1, 7, 7, 1, 1, 9, 9], [1, 3, 3, 3, 3, 1, 1, 1]])
    starts = document_starts(tokens, EOS)
    assert starts.dtype == torch.int32
    assert torch.equal(starts, torch.tensor([[0, 0, 2, 2, 2, 5, 6, 6], [0, 1, 1, 1, 1, 1, 6, 7]], dtype=torch.int32))
    assert torch.equal(torch.arange(8) - starts, document_positions(tokens, EOS))
    assert torch.equal(document_ends(starts),
                       torch.tensor([[1, 1, 4, 4, 4, 5, 7, 7], [0, 5, 5, 5, 5, 5, 6, 7]], dtype=torch.int32))


def _per_document(fn, q, k, v, starts):
    """Run ``fn`` on each document of each row alone and scatter the outputs back."""
    out = torch.empty_like(q)
    for b in range(q.size(0)):
        for s in starts[b].unique().tolist():
            e = int(document_ends(starts)[b, s]) + 1
            out[b:b + 1, s:e] = fn(q[b:b + 1, s:e], k[b:b + 1, s:e], v[b:b + 1, s:e])
    return out


def _qkv(batch, length, heads, kv_heads, dim=32, device="cpu", dtype=torch.float32, seed=0):
    g = torch.Generator(device).manual_seed(seed)
    q = torch.randn(batch, length, heads, dim, generator=g, device=device) * 2
    k = torch.randn(batch, length, kv_heads, dim, generator=g, device=device) * 2
    v = torch.randn(batch, length, kv_heads, dim, generator=g, device=device)
    return q.to(dtype), k.to(dtype), v.to(dtype)


def _starts(batch, lengths_per_row, device="cpu"):
    rows = [torch.cat([torch.cat([torch.full((n - 1,), 2), torch.tensor([EOS])]) for n in lengths])
            for lengths in lengths_per_row]
    assert len(rows) == batch
    return document_starts(torch.stack(rows), EOS).to(device)


def test_reference_kernels_match_documents_alone():
    """The dense references with ``starts`` equal attention over each document alone."""
    lengths = [[7, 40, 2, 31], [80]]
    q, k, v = _qkv(2, 80, 4, 2)
    starts = _starts(2, lengths)
    window = 8
    torch.testing.assert_close(sliding_window_attention(q, k, v, window, starts=starts),
                               _per_document(lambda *a: sliding_window_attention(*a, window), q, k, v, starts))
    torch.testing.assert_close(causal_attention(q, k, v, backend="torch", starts=starts),
                               _per_document(lambda *a: causal_attention(*a, backend="torch"), q, k, v, starts))
    lse = causal_lse(q, k, starts)
    expected = _per_document(lambda q, k, v: causal_lse(q, k)[..., None].expand_as(q), q, k, v, starts)[..., 0]
    torch.testing.assert_close(lse, expected)
    for topk in (5, 64):
        indices = select_topk(q, k, window, topk, starts=starts, chunk=16)
        valid = indices >= 0
        p = torch.arange(80)[None, :, None]
        assert ((indices >= starts[..., None].long()) | ~valid).all() and ((p - indices >= window) | ~valid).all()
        # Fewer candidates than topk: every in-document candidate is selected.
        assert torch.equal(valid.sum(-1), (p[..., 0] - window + 1 - starts).clamp(0, topk).int())
        for b in range(2):
            for s in starts[b].unique().tolist():
                e = int(document_ends(starts)[b, s]) + 1
                alone = select_topk(q[b:b + 1, s:e], k[b:b + 1, s:e], window, topk)
                shifted = torch.where(alone >= 0, alone + s, -1)
                assert torch.equal(indices[b:b + 1, s:e].sort(-1).values, shifted.sort(-1).values)
        out = sparse_index_attention(q, k, v, indices, window, starts=starts)
        mask = indices_mask(indices, window) & document_mask(starts)
        torch.testing.assert_close(out, attend(q, k, v, mask=mask[:, None]))
        # Documents shorter than the window: no candidates, the forced window stays in the document.
        torch.testing.assert_close(out[:, :window], sliding_window_attention(q, k, v, window, starts=starts)[:, :window])


@pytest.mark.parametrize("variant", [{}, {"decoder_local": "gated"}, {"residual": "gated", "xsa": "all"},
                                     {"fused_norm_rope": True, "global_rope": False},
                                     {"short_conv": "kv+canon+post"}, {"short_conv": "kv", "rotary_dim": 0}])
def test_packed_logits_match_documents_alone(variant):
    torch.manual_seed(0)
    cfg = tiny(**variant)
    model = HybridCED(cfg).eval()
    docs = documents(LENGTHS)
    with torch.no_grad():
        packed = model(torch.cat(docs)[None]).logits[0]
        cfg.document_mask = False
        alone = torch.cat([model(d[None]).logits[0] for d in docs])
        unmasked = model(torch.cat(docs)[None]).logits[0]
    torch.testing.assert_close(packed, alone, atol=2e-6, rtol=2e-6)
    assert (unmasked - alone).abs().max() > 1e-2  # The mask matters here.


def test_mask_without_boundaries_is_plain_causal():
    """A row with no EOS before its end is one document: same output as document_mask=False."""
    torch.manual_seed(0)
    cfg = tiny()
    model = HybridCED(cfg).eval()
    tokens = documents([40])[0][None]
    with torch.no_grad():
        masked = model(tokens).logits
        cfg.document_mask = False
        torch.testing.assert_close(masked, model(tokens).logits, atol=2e-6, rtol=2e-6)


def _grads(model):
    return {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


def _combined_documents(model, docs, targets, mtp_coef):
    """Backward of the token-weighted combination of per-document losses; returns that loss."""
    cfg = model.config
    cfg.document_mask = False
    main_total = sum(int((t != -1).sum()) for t in targets)
    mtp_total = sum(int((t[1:] != -1).sum()) for t in targets)
    total = 0.0
    for doc, target in zip(docs, targets):
        main_count, mtp_count = int((target != -1).sum()), int((target[1:] != -1).sum())
        if main_count == 0:
            continue
        out = model(doc[None], target[None])
        main, mtp = out.loss - out.auxiliary_loss, out.auxiliary_loss / mtp_coef if mtp_coef else 0.0
        loss = main * main_count / main_total
        if mtp_count:
            loss = loss + mtp_coef * mtp * mtp_count / mtp_total
        loss.backward()
        total += loss.detach()
    cfg.document_mask = True
    return total


@pytest.mark.parametrize("mtp_steps", [1, 0])
def test_packed_loss_and_gradients_match_documents_alone(mtp_steps):
    torch.manual_seed(0)
    model = HybridCED(tiny(mtp_steps=mtp_steps)).train()
    docs = documents(LENGTHS)
    targets = [doc_targets(d, i) for i, d in enumerate(docs)]
    loss = model(torch.cat(docs)[None], torch.cat(targets)[None]).loss
    loss.backward()
    packed = _grads(model)
    model.zero_grad(set_to_none=True)
    expected = _combined_documents(model, docs, targets, model.config.mtp_loss_coef if mtp_steps else 0.0)
    alone = _grads(model)
    torch.testing.assert_close(loss.detach(), expected, atol=1e-6, rtol=1e-6)
    assert packed.keys() == alone.keys()
    for name in packed:
        torch.testing.assert_close(packed[name], alone[name], atol=1e-6, rtol=1e-4, msg=name)


@pytest.mark.parametrize("recompute", ["none", "selective"])
def test_long_context_local_matches_documents_alone(recompute):
    torch.manual_seed(0)
    model = HybridCED(tiny(mtp_steps=0))
    docs = documents(LENGTHS)
    tokens = torch.cat(docs)[None]
    targets = [doc_targets(d, i) for i, d in enumerate(docs)]
    model.eval()
    with torch.no_grad():
        packed = lc.forward(model, tokens, context=Local()).logits[0]
        model.config.document_mask = False
        alone = torch.cat([model(d[None]).logits[0] for d in docs])
        model.config.document_mask = True
        torch.testing.assert_close(packed, alone, atol=1e-5, rtol=1e-5)
        # Same as the model's own masked forward.
        torch.testing.assert_close(packed, model(tokens).logits[0], atol=1e-5, rtol=1e-5)
    model.train()
    loss = lc.forward(model, tokens, torch.cat(targets)[None], recompute=recompute).loss
    loss.backward()
    packed = _grads(model)
    model.zero_grad(set_to_none=True)
    expected = _combined_documents(model, docs, targets, 0.0)
    alone = _grads(model)
    torch.testing.assert_close(loss.detach(), expected, atol=1e-5, rtol=1e-5)
    for name in alone:
        torch.testing.assert_close(packed[name], alone[name], atol=1e-5, rtol=1e-4, msg=name)


def test_context_parallel_document_mask_not_implemented():
    class TwoRanks(Local):
        size = property(lambda self: 2)

    model = HybridCED(tiny(mtp_steps=0)).eval()
    with pytest.raises(NotImplementedError):
        lc.forward(model, torch.cat(documents(LENGTHS))[None], context=TwoRanks())


def test_ngram_rearranged_document_conv():
    """The kernels' oracle (``rearranged``) and the reference keep the convolution in each document."""
    torch.manual_seed(0)
    block = NGramBlock(tiny())
    for name, parameter in block.named_parameters():
        torch.nn.init.normal_(parameter, std=0.3 if "norm" in name or "conv" in name else 0.05)
    lengths = [3, 12, 1, 9]
    residual = torch.randn(1, 25, 4, 64)
    embeddings = torch.randn(1, 25, 32)
    positions = torch.cat([torch.arange(n) for n in lengths])[None]
    bounds = torch.tensor([0, *lengths]).cumsum(0).tolist()
    with torch.no_grad():
        for method in (block.rearranged, block.reference):
            packed = method(residual, embeddings, positions)
            alone = torch.cat([(block.rearranged(residual[:, s:e], embeddings[:, s:e]) if method == block.rearranged
                                else block(residual[:, s:e], embeddings[:, s:e]))
                               for s, e in zip(bounds, bounds[1:])], 1)
            torch.testing.assert_close(packed, alone, atol=1e-6, rtol=1e-6)


# CUDA: the Triton kernels against the dense references, forward and backward.

def _grads_of(fn, q, k, v, grad):
    q, k, v = (a.detach().requires_grad_() for a in (q, k, v))
    out = fn(q, k, v)
    out.backward(grad)
    return out, q.grad, k.grad, v.grad


def _assert_close_bf16(actual, expected):
    for a, e in zip(actual, expected, strict=True):
        scale = e.float().abs().max().clamp_min(1e-3)
        assert ((a.float() - e.float()).abs().max() / scale).item() < 2e-2


ROWS = [[100, 3, 400, 64, 129, 4], [700]]


@cuda
@pytest.mark.parametrize("heads,kv_heads,window", [(14, 1, 128), (4, 2, 32)])
def test_window_triton_documents(heads, kv_heads, window):
    q, k, v = _qkv(2, 700, heads, kv_heads, 128, "cuda", torch.bfloat16)
    starts = _starts(2, ROWS, "cuda")
    grad = torch.randn_like(q)
    ref = lambda *a: sliding_window_attention(*(x.float() for x in a), window, backend="torch", starts=starts)  # noqa: E731
    for backend in ("triton", "fa4", "flex", "auto"):
        fn = lambda *a, backend=backend: sliding_window_attention(*a, window, backend=backend, starts=starts)  # noqa: E731
        _assert_close_bf16(_grads_of(fn, q, k, v, grad), _grads_of(ref, q, k, v, grad))


@cuda
@pytest.mark.parametrize("heads,kv_heads", [(14, 1), (4, 2)])
def test_causal_triton_documents(heads, kv_heads):
    q, k, v = _qkv(2, 700, heads, kv_heads, 128, "cuda", torch.bfloat16)
    starts = _starts(2, ROWS, "cuda")
    grad = torch.randn_like(q)
    ref = lambda *a: causal_attention(*(x.float() for x in a), backend="torch", starts=starts)  # noqa: E731
    for backend in ("auto", "sdpa", "fa4"):
        fn = lambda *a, backend=backend: causal_attention(*a, backend=backend, starts=starts)  # noqa: E731
        _assert_close_bf16(_grads_of(fn, q, k, v, grad), _grads_of(ref, q, k, v, grad))
    out, lse = causal_attention(q, k, v, return_lse=True, starts=starts)
    torch.testing.assert_close(lse, causal_lse(q.float().cpu(), k.float().cpu(), starts.cpu()).cuda(),
                               atol=2e-2, rtol=0)
    torch.testing.assert_close(causal_lse(q, k, starts), lse, atol=0, rtol=0)


def _doc_selected_mass(q, k, indices, window, starts):
    group = q.size(2) // k.size(2)
    scores = torch.einsum("bthd,bshd->bhts", q.float(), k.float().repeat_interleave(group, 2))
    causal = window_mask(q.size(1), q.size(1), q.device) & document_mask(starts)
    probs = (scores * q.size(-1) ** -0.5).masked_fill(~causal[:, None], -torch.inf).softmax(-1).mean(1)
    hit = indices_mask(indices, window) & ~window_mask(q.size(1), window, q.device)
    return (probs * hit).sum(-1)


@cuda
@pytest.mark.parametrize("heads,kv_heads,head_mean", [(14, 1, False), (4, 2, False), (14, 1, True)])
def test_select_triton_documents(heads, kv_heads, head_mean):
    q, k, _ = _qkv(2, 700, heads, kv_heads, 128, "cuda", torch.bfloat16)
    starts = _starts(2, ROWS, "cuda")
    lse = causal_lse(q, k, starts)
    extra = dict(head_mean=lambda p: p) if head_mean else {}
    indices = select_topk(q, k, 128, 64, chunk=256, lse=lse, starts=starts, **extra)
    expected = select_topk(q.cpu().float(), k.cpu().float(), 128, 64, starts=starts.cpu()).cuda()
    valid = indices >= 0
    p = torch.arange(700, device="cuda")[None, :, None]
    assert ((indices >= starts[..., None]) | ~valid).all() and ((p - indices >= 128) | ~valid).all()
    assert torch.equal(valid.sum(-1), (expected >= 0).sum(-1))
    assert ((indices[..., :, None] == indices[..., None, :]) & valid[..., None]).sum() == valid.sum()
    mass, best = (_doc_selected_mass(q, k, i, 128, starts) for i in (indices, expected))
    assert (best - mass).max() < 1e-3


@cuda
@pytest.mark.parametrize("fold", [False, True])
@pytest.mark.parametrize("heads,kv_heads", [(14, 1), (4, 2)])
def test_sparse_triton_documents(monkeypatch, fold, heads, kv_heads):
    monkeypatch.setattr(kernels, "_FOLD_WINDOW", fold)
    kernels.clear_plans()
    q, k, v = _qkv(2, 700, heads, kv_heads, 128, "cuda", torch.bfloat16)
    starts = _starts(2, ROWS, "cuda")
    indices = select_topk(q, k, 32, 40, starts=starts)
    grad = torch.randn_like(q)
    fn = lambda *a: sparse_index_attention(*a, indices, 32, starts=starts)  # noqa: E731
    ref = lambda *a: sparse_index_attention(*(x.float() for x in a), indices, 32, backend="torch", starts=starts)  # noqa: E731
    first = _grads_of(fn, q, k, v, grad)
    _assert_close_bf16(first, _grads_of(ref, q, k, v, grad))
    assert all(torch.equal(x, y) for x, y in zip(first, _grads_of(fn, q, k, v, grad), strict=True))
    # Out-of-document indices are ignored too (another slot count: another plan, so not bitwise).
    shifted = torch.cat((indices, (starts - 1).clamp_min(0)[..., None]), -1)
    out = sparse_index_attention(q, k, v, shifted, 32, starts=starts)
    _assert_close_bf16([out], [ref(q, k, v)])
    kernels.clear_plans()


@cuda
def test_deep_select_documents():
    """DeepSelect's threshold + our compaction with document starts: keys before a row's start hold
    -1 (as ``_selection_probs`` fills them) and are never chosen; rows with <= topk in-document
    candidates take them all."""
    pytest.importorskip("deep_select")
    if not kernels._has_deep_select():
        pytest.skip("DeepSelect needs SM90/SM100")
    length, start, rows, topk, cols, window = 33000, 32000, 73, 256, 32768, 128
    g = torch.Generator("cuda").manual_seed(0)
    starts = torch.randint(0, 31000, (2, length), device="cuda", dtype=torch.int32, generator=g)
    starts[:, start:start + 8] = 31800  # Few candidates: < topk.
    local = starts[:, start:start + 128].long()
    probs = torch.rand(2, 128, cols, device="cuda", generator=g)
    probs = probs.masked_fill(torch.arange(cols, device="cuda") < local[..., None], -1.)
    actual = kernels._deep_select(probs, length, length, window, start, rows, topk, starts)[:, :rows]
    end = torch.arange(rows, device="cuda") + start - window + 1
    masked = probs[:, :rows].masked_fill(torch.arange(cols, device="cuda") >= end[:, None], -1.)
    valid = actual >= 0
    assert (actual[valid] >= local[:, :rows, None].expand_as(actual)[valid]).all()
    assert torch.equal(valid.sum(-1), (end - local[:, :rows]).clamp(0, topk).int())
    many = (end - local[:, :rows]) > topk
    expected = masked.topk(topk, dim=-1).values.sort(-1).values
    values = probs[:, :rows].gather(-1, actual.long().clamp_min(0)).sort(-1).values
    torch.testing.assert_close(values[many], expected[many], atol=0, rtol=0)


@cuda
def test_select_vendor_matches_fused_documents(monkeypatch):
    """At >= 64k keys the DeepSelect path (when installed) must pick the same keys as the fused one."""
    pytest.importorskip("deep_select")
    if not kernels._has_deep_select():
        pytest.skip("DeepSelect needs SM90/SM100")
    length = 65536 + 512
    q, k, _ = _qkv(1, length, 14, 1, 128, "cuda", torch.bfloat16)
    starts = _starts(1, [[30000, 5, 35000, 1043]], "cuda")
    lse = causal_lse(q, k, starts)
    vendor = select_topk(q, k, 128, 256, lse=lse, starts=starts)
    monkeypatch.setattr(kernels, "_has_deep_select", lambda: False)
    fused = select_topk(q, k, 128, 256, lse=lse, starts=starts)
    assert torch.equal(vendor, fused)


@cuda
def test_ngram_kernels_documents():
    torch.manual_seed(0)
    block = NGramBlock(tiny(hidden_size=128, ngram_dim=128)).cuda()
    for name, parameter in block.named_parameters():
        torch.nn.init.normal_(parameter, std=0.3 if "norm" in name or "conv" in name else 0.05)
    lengths = [5, 3, 20, 1, 12]
    positions = torch.cat([torch.arange(n) for n in lengths]).cuda().expand(3, -1)
    residual = torch.randn(3, 41, 4, 128, device="cuda").bfloat16().requires_grad_()
    embeddings = torch.randn(3, 41, 128, device="cuda", requires_grad=True)
    upstream = torch.randn(3, 41, 4, 128, device="cuda")
    weights = [p for n, p in block.named_parameters() if n != "embedding.weight"]

    def run(kernel):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = (block(residual, embeddings, positions=positions) if kernel
                   else block.rearranged(residual, embeddings, positions).bfloat16())
        return [out, *torch.autograd.grad((out.float() * upstream).sum(), [residual, embeddings, *weights])]

    for got, want in zip(run(True), run(False)):
        assert got.dtype == want.dtype and (got.float() - want.float()).norm() / want.float().norm() < 1e-2


def _cuda_model(**overrides):
    values = dict(vocab_size=300, hidden_size=256, num_heads=2, head_dim=128, rotary_dim=32, window=16, topk=24,
                  expert_dim=64, ngram_dim=128, num_experts=8, top_k=2, backend="cuda")
    return tiny(**(values | overrides))


@cuda
def test_model_kernel_path_documents_match_reference_path():
    """BF16 kernels with document masking vs the FP32 reference path: within BF16 noise of the
    reference path run in BF16, as for the unmasked model (tests/test_hybrid_kernels.py)."""
    torch.manual_seed(0)
    model = HybridCED(_cuda_model()).cuda().train()
    reference = HybridCED(_cuda_model(backend="torch")).cuda().train()
    reference.load_state_dict(model.state_dict())
    docs = documents([17, 90, 3, 60, 1, 29], vocab=300, device="cuda")
    tokens = torch.stack([torch.cat(docs), torch.cat(docs[::-1])])
    targets = tokens.roll(-1, 1).masked_fill(tokens == EOS, -1)

    def run(net, autocast):
        net.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            loss = net(tokens, targets, loss_chunk_size=16).loss
        loss.backward()
        flat = torch.cat([p.grad.float().flatten() for n, p in sorted(net.named_parameters())
                          if p.grad is not None and not n.startswith("ngrams.")])
        return loss.detach(), flat

    loss, grads = run(model, True)
    oracle_loss, oracle = run(reference, False)
    reference_loss, reference_grads = run(reference, True)
    assert abs(loss - oracle_loss) <= 2 * abs(reference_loss - oracle_loss) + 2e-3
    error = ((grads - oracle).norm() / oracle.norm()).item()
    reference_error = ((reference_grads - oracle).norm() / oracle.norm()).item()
    assert error < 1.5 * reference_error + 5e-3, (error, reference_error)


@cuda
def test_model_kernel_path_documents_match_documents_alone():
    """BF16 kernel path: a packed row's logits vs each document alone (no mask, FA4/cuDNN path)."""
    torch.manual_seed(0)
    cfg = _cuda_model(mtp_steps=0)
    model = HybridCED(cfg).cuda().eval()
    docs = documents([17, 90, 3, 60, 1, 29], vocab=300, device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        packed = model(torch.cat(docs)[None]).logits[0].float()
        cfg.document_mask = False
        alone = torch.cat([model(d[None]).logits[0] for d in docs]).float()
        unmasked = model(torch.cat(docs)[None]).logits[0].float()
    error = ((packed - alone).norm() / alone.norm()).item()
    assert error < 2e-2, error
    assert ((unmasked - alone).norm() / alone.norm()).item() > 10 * error


@cuda
def test_graphed_blocks_documents_match_compiled_blocks():
    """CUDA graphs (per-block compile + cudagraph trees) with per-batch document starts reproduce
    plain per-block compile bitwise, over micro-batches with different document layouts."""
    from ohara.distributed import cuda_graphs
    from ohara.distributed.expert_parallel import shard_experts
    from ohara.models.qwen38.model import Experts

    cfg = _cuda_model(hidden_size=128, ngram_dim=128, mtp_steps=0, quantile_balancing=True, layout="SSSFGPPP",
                      ngram_layers=(2,))

    def build():
        torch.manual_seed(0)
        model = HybridCED(cfg).cuda()
        for module in list(model.modules()):
            if isinstance(module, Experts):
                shard_experts(module, 0, 1, None)
        return model

    reference, model = build(), build()
    for module in [*reference.blocks(), *reference.ngrams, reference.readout, reference.encoder_readout]:
        if module is not None:
            module.forward = torch.compile(module.forward)
    original = kernels.sparse_index_attention
    batches = []
    for i in range(4):
        g = torch.Generator("cuda").manual_seed(i)
        tokens = torch.randint(2, 300, (2, 128), device="cuda", generator=g)
        tokens[torch.rand(2, 128, device="cuda", generator=g) < 0.04] = EOS
        batches.append(tokens)
    try:
        cuda_graphs.compile_model(model)
        results = []
        for net in (reference, model):
            losses, grads = [], []
            for tokens in batches:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = net(tokens, tokens.roll(-1, 1), loss_chunk_size=16).loss
                loss.backward()
                losses.append(loss.detach().clone())
                grads.append({n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None})
                net.zero_grad(set_to_none=True)
            results.append((losses, grads))
    finally:
        kernels.sparse_index_attention = original
    (losses_a, grads_a), (losses_b, grads_b) = results
    assert torch.equal(torch.stack(losses_b), torch.stack(losses_a))
    for a, b in zip(grads_a, grads_b):
        for name in a:
            assert torch.equal(a[name], b[name]), name
