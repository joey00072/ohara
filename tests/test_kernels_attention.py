import pytest
import torch

from ohara.kernels.attention import (
    causal_attention,
    causal_lse,
    indices_mask,
    select_topk,
    sliding_window_attention,
    sparse_index_attention,
    window_mask,
)
from ohara.models.hybrid.model import attend, select_tokens

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def qkv(batch, length, heads, kv_heads, dim=32, device="cpu", dtype=torch.float32, seed=0):
    g = torch.Generator(device).manual_seed(seed)
    q = torch.randn(batch, length, heads, dim, generator=g, device=device) * 2
    k = torch.randn(batch, length, kv_heads, dim, generator=g, device=device) * 2
    v = torch.randn(batch, length, kv_heads, dim, generator=g, device=device)
    return q.to(dtype), k.to(dtype), v.to(dtype)


def selected_mass(q, k, indices, window):
    """Head-mean causal probability summed over each query's selected keys."""
    group = q.size(2) // k.size(2)
    scores = torch.einsum("bthd,bshd->bhts", q.float(), k.float().repeat_interleave(group, 2))
    causal = window_mask(q.size(1), q.size(1), q.device)
    probs = (scores * q.size(-1) ** -0.5).masked_fill(~causal, -torch.inf).softmax(-1).mean(1)
    hit = indices_mask(indices, window) & ~window_mask(q.size(1), window, q.device)
    return (probs * hit).sum(-1)


@pytest.mark.parametrize("heads,kv_heads", [(4, 1), (4, 2)])
def test_window_reference_matches_model(heads, kv_heads):
    q, k, v = qkv(2, 50, heads, kv_heads)
    expected = attend(q, k, v, mask=window_mask(50, 8, q.device))
    torch.testing.assert_close(sliding_window_attention(q, k, v, 8), expected)


def test_selection_reference_matches_model():
    q, k, _ = qkv(2, 70, 4, 1)
    positions = torch.arange(70)
    for window, topk in [(8, 5), (16, 64), (4, 0)]:
        indices = select_topk(q, k, window, topk)
        assert indices.dtype == torch.int32 and indices.shape == (2, 70, topk)
        expected = select_tokens(q, k, positions, window, topk, chunk=16)
        assert torch.equal(indices_mask(indices, window), expected)
        valid = indices >= 0
        distance = torch.arange(70)[None, :, None] - indices
        assert (distance[valid] >= window).all()


def test_selection_chunks_agree():
    q, k, _ = qkv(1, 90, 4, 2)
    a, b = (select_topk(q, k, 8, 10, chunk=c).sort(-1).values for c in (7, None))
    assert torch.equal(a, b)


def test_sparse_reference_matches_model():
    q, k, v = qkv(2, 60, 4, 1)
    mask = select_tokens(q, k, torch.arange(60), 8, 6, chunk=60)
    indices = select_topk(q, k, 8, 6)
    torch.testing.assert_close(sparse_index_attention(q, k, v, indices, 8), attend(q, k, v, mask=mask[:, None]))


def test_causal_lse_reference():
    q, k, _ = qkv(1, 20, 4, 2)
    scores = torch.einsum("bthd,bshd->bhts", q, k.repeat_interleave(2, 2)) * q.size(-1) ** -0.5
    expected = scores.masked_fill(~window_mask(20, 20, q.device), -torch.inf).logsumexp(-1).transpose(1, 2)
    torch.testing.assert_close(causal_lse(q, k), expected)


def _grads(fn, q, k, v, grad):
    q, k, v = (a.detach().requires_grad_() for a in (q, k, v))
    out = fn(q, k, v)
    out.backward(grad)
    return out, q.grad, k.grad, v.grad


def _assert_close_bf16(actual, expected):
    for a, e in zip(actual, expected, strict=True):
        scale = e.float().abs().max().clamp_min(1e-3)
        assert ((a.float() - e.float()).abs().max() / scale).item() < 2e-2


@cuda
@pytest.mark.parametrize("length,heads,kv_heads,window", [(300, 14, 1, 128), (257, 4, 2, 32), (64, 14, 1, 128)])
def test_window_triton(length, heads, kv_heads, window):
    q, k, v = qkv(2, length, heads, kv_heads, 128, "cuda", torch.bfloat16)
    grad = torch.randn_like(q)
    expected = _grads(lambda *a: sliding_window_attention(*(x.float() for x in a), window, backend="torch"),
                      q, k, v, grad)
    _assert_close_bf16(_grads(lambda *a: sliding_window_attention(*a, window), q, k, v, grad), expected)


@cuda
@pytest.mark.parametrize("length,heads,kv_heads,window,topk", [(400, 14, 1, 128, 64), (300, 4, 2, 16, 40)])
def test_sparse_triton(length, heads, kv_heads, window, topk):
    q, k, v = qkv(2, length, heads, kv_heads, 128, "cuda", torch.bfloat16)
    indices = select_topk(q, k, window, topk)
    grad = torch.randn_like(q)
    expected = _grads(lambda *a: sparse_index_attention(*(x.float() for x in a), indices, window, backend="torch"),
                      q, k, v, grad)
    _assert_close_bf16(_grads(lambda *a: sparse_index_attention(*a, indices, window), q, k, v, grad), expected)


@cuda
@pytest.mark.parametrize("heads,kv_heads", [(14, 1), (4, 2)])
def test_select_triton(heads, kv_heads):
    q, k, _ = qkv(2, 700, heads, kv_heads, 128, "cuda", torch.bfloat16)
    lse = causal_lse(q, k)
    torch.testing.assert_close(lse, causal_lse(q.cpu().float(), k.cpu().float()).cuda(), atol=2e-2, rtol=0)
    indices = select_topk(q, k, 128, 64, chunk=256)
    expected = select_topk(q.cpu().float(), k.cpu().float(), 128, 64).cuda()
    assert torch.equal((indices >= 0).sum(-1), (expected >= 0).sum(-1))
    assert ((indices[..., :, None] == indices[..., None, :]) & (indices[..., None] >= 0)).sum() == (indices >= 0).sum()
    mass, best = (selected_mass(q, k, i, 128) for i in (indices, expected))
    assert (best - mass).max() < 1e-3


@cuda
def test_causal_backends():
    q, k, v = qkv(2, 300, 14, 1, 128, "cuda", torch.bfloat16)
    grad = torch.randn_like(q)
    expected = _grads(lambda *a: attend(*(x.float() for x in a), causal=True), q, k, v, grad)
    _assert_close_bf16(_grads(lambda *a: causal_attention(*a, backend="sdpa"), q, k, v, grad), expected)
    _assert_close_bf16(_grads(causal_attention, q, k, v, grad), expected)


@cuda
def test_causal_lse_backends():
    q, k, v = qkv(2, 300, 14, 1, 128, "cuda", torch.bfloat16)
    expected = causal_lse(q, k)
    for backend in ("sdpa", "fa4"):
        out, lse = causal_attention(q, k, v, return_lse=True, backend=backend)
        assert lse.shape == expected.shape
        torch.testing.assert_close(lse, expected, atol=1e-2, rtol=0)


def _middle_chunk(fn, q, k, v, start, stop, *args):
    """A CP-style shard: queries start..stop-1 over keys 0..stop-1 (bottom-right aligned)."""
    return fn(q[:, start:stop], k[:, :stop], v[:, :stop], *args)


def test_reference_bottom_right_chunks():
    q, k, v = qkv(2, 80, 4, 1)
    full = sliding_window_attention(q, k, v, 8)
    halo = sliding_window_attention(q[:, 40:60], k[:, 33:60], v[:, 33:60], 8)  # window - 1 history
    torch.testing.assert_close(halo, full[:, 40:60])
    indices = select_topk(q, k, 8, 6)
    torch.testing.assert_close(select_topk(q[:, 40:60], k[:, :60], 8, 6).sort(-1).values,
                               indices[:, 40:60].sort(-1).values)
    torch.testing.assert_close(causal_lse(q[:, 40:60], k[:, :60]), causal_lse(q, k)[:, 40:60])
    torch.testing.assert_close(causal_attention(q[:, 40:60], k[:, :60], v[:, :60]),
                               causal_attention(q, k, v)[:, 40:60])
    torch.testing.assert_close(_middle_chunk(sparse_index_attention, q, k, v, 40, 60, indices[:, 40:60], 8),
                               sparse_index_attention(q, k, v, indices, 8)[:, 40:60])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_sparse_ignores_invalid_indices(device):
    q, k, v = qkv(1, 300, 4, 1, 64, device, torch.float32 if device == "cpu" else torch.bfloat16)
    indices = select_topk(q, k, 8, 4)
    # Padding, a key in the future or window of every query, and one past the sequence.
    extra = torch.tensor([-1, 299, 1000], device=device, dtype=torch.int32)
    noisy = torch.cat((indices, extra.expand(1, 300, 3)), -1)
    assert torch.equal(indices_mask(noisy, 8), indices_mask(indices, 8))
    expected = attend(*(a.float() for a in (q, k, v)), mask=indices_mask(indices, 8)[:, None])
    _assert_close_bf16([sparse_index_attention(q, k, v, noisy, 8)], [expected])


@cuda
@pytest.mark.parametrize("backend", ["triton", "fa4", "flex"])
def test_window_bottom_right_cuda(backend):
    q, k, v = qkv(2, 600, 14, 1, 128, "cuda", torch.bfloat16)
    grad = torch.randn_like(q[:, 300:556])
    fn = lambda *a: sliding_window_attention(*a, 128, backend=backend)  # noqa: E731
    ref = lambda *a: sliding_window_attention(*(x.float() for x in a), 128, backend="torch")  # noqa: E731
    halo = lambda f: lambda q_, k_, v_: f(q_[:, 300:556], k_[:, 173:556], v_[:, 173:556])  # noqa: E731
    _assert_close_bf16(_grads(halo(fn), q, k, v, grad), _grads(halo(ref), q, k, v, grad))


@cuda
def test_sparse_and_select_bottom_right_cuda():
    q, k, v = qkv(1, 900, 14, 1, 128, "cuda", torch.bfloat16)
    indices = select_topk(q, k, 128, 64)
    part = select_topk(q[:, 500:800], k[:, :800], 128, 64)
    assert torch.equal(part.sort(-1).values, indices[:, 500:800].sort(-1).values)
    grad = torch.randn_like(q[:, 500:800])
    fn = lambda *a: _middle_chunk(sparse_index_attention, *a, 500, 800, part, 128)  # noqa: E731
    ref = lambda *a: _middle_chunk(lambda *b: sparse_index_attention(*(x.float() for x in b), part, 128,
                                                                      backend="torch"), *a, 500, 800)  # noqa: E731
    _assert_close_bf16(_grads(fn, q, k, v, grad), _grads(ref, q, k, v, grad))
    for backend in ("fa4", "sdpa"):
        out, lse = causal_attention(q[:, 500:800], k[:, :800], v[:, :800], return_lse=True, backend=backend)
        torch.testing.assert_close(lse, causal_lse(q, k)[:, 500:800], atol=1e-2, rtol=0)
        full = causal_attention(q, k, v, backend=backend)[:, 500:800]
        torch.testing.assert_close(out.float(), full.float(), atol=2e-2, rtol=0)


def test_selection_head_sharded():
    """Two "TP ranks" with 2 heads each, averaged by ``head_mean``, select as 4 heads."""
    q, k, _ = qkv(1, 70, 4, 1)
    lse = causal_lse(q, k)
    shards = [(q[:, :, h:h + 2], lse[:, :, h:h + 2]) for h in (0, 2)]
    probs = []
    for shard_q, shard_lse in shards:  # Capture each rank's local-head mean.
        select_topk(shard_q, k, 8, 5, lse=shard_lse, head_mean=lambda p: probs.append(p) or p)
    chunks = iter(range(len(probs) // 2))
    average = lambda p: (probs[next(chunks)] + p) / 2  # noqa: E731
    indices = select_topk(*shards[1][:1], k, 8, 5, lse=shards[1][1], head_mean=average)
    assert torch.equal(indices_mask(indices, 8), indices_mask(select_topk(q, k, 8, 5), 8))


@cuda
@pytest.mark.parametrize("name", ["swa_fa4", "swa_triton", "sparse", "causal_fa4"])
def test_compile_fullgraph(name):
    q, k, v = qkv(2, 512, 14, 1, 128, "cuda", torch.bfloat16)
    indices = select_topk(q, k, 128, 64)
    fn = {"swa_fa4": lambda *a: sliding_window_attention(*a, 128, backend="fa4"),
          "swa_triton": lambda *a: sliding_window_attention(*a, 128, backend="triton"),
          "sparse": lambda *a: sparse_index_attention(*a, indices, 128),
          "causal_fa4": lambda *a: causal_attention(*a, return_lse=True, backend="fa4")[0]}[name]
    grad = torch.randn_like(q)
    torch._dynamo.reset()
    compiled = torch.compile(fn, fullgraph=True)
    _assert_close_bf16(_grads(compiled, q, k, v, grad), _grads(fn, q, k, v, grad))


def shared_indices(batch, length, window, topk, pool, device, seed=0):
    """Rows drawn from a small key pool, so neighboring queries share most keys (union mode)."""
    g = torch.Generator(device).manual_seed(seed)
    scores = torch.rand(batch, length, pool, generator=g, device=device)
    positions = torch.arange(length, device=device)[:, None]
    scores = scores.masked_fill(torch.arange(pool, device=device) > positions - window, -1)
    values, indices = scores.topk(min(topk, pool), -1)
    return torch.where(values >= 0, indices, -1).int()


@cuda
@pytest.mark.parametrize("ratio4", [0, 7, 10**6])  # All union blocks, the default rule, all pair blocks.
@pytest.mark.parametrize("heads,kv_heads,shared", [(14, 1, True), (14, 1, False), (4, 2, True)])
def test_sparse_modes(monkeypatch, ratio4, heads, kv_heads, shared):
    import ohara.kernels.attention as kernels

    monkeypatch.setattr(kernels, "_UNION_RATIO4", ratio4)
    kernels._plans.clear()
    q, k, v = qkv(2, 333, heads, kv_heads, 128, "cuda", torch.bfloat16)
    indices = shared_indices(2, 333, 32, 48, 96, "cuda") if shared else select_topk(q, k, 32, 48)
    grad = torch.randn_like(q)
    expected = _grads(lambda *a: sparse_index_attention(*(x.float() for x in a), indices, 32, backend="torch"),
                      q, k, v, grad)
    _assert_close_bf16(_grads(lambda *a: sparse_index_attention(*a, indices, 32), q, k, v, grad), expected)
    kernels._plans.clear()


@cuda
def test_sparse_deterministic_and_chunked(monkeypatch):
    import ohara.kernels.attention as kernels

    q, k, v = qkv(2, 700, 14, 1, 128, "cuda", torch.bfloat16)
    indices = torch.cat((select_topk(q, k, 128, 64), shared_indices(2, 700, 128, 64, 200, "cuda")), -1)
    grad = torch.randn_like(q)
    fn = lambda *a: sparse_index_attention(*a, indices, 128)  # noqa: E731
    first, second = _grads(fn, q, k, v, grad), _grads(fn, q, k, v, grad)
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))
    kernels._plans.clear()
    monkeypatch.setattr(kernels, "_RECORD_CAP", 3000)  # A few blocks per backward chunk.
    _assert_close_bf16(_grads(fn, q, k, v, grad), first)
    assert len(kernels._sparse_plan_for(indices, 128, 700, 14).csr(2, 700, 1)[2]) > 10
    kernels._plans.clear()


@cuda
def test_sparse_plan_cache():
    import ohara.kernels.attention as kernels

    q, k, _ = qkv(1, 300, 14, 1, 128, "cuda", torch.bfloat16)
    indices = select_topk(q, k, 32, 16)
    plan = kernels._sparse_plan_for(indices, 32, 300, 14)
    assert kernels._sparse_plan_for(indices, 32, 300, 14) is plan
    indices[:, :, 0] = -1  # In place: a new version, a new plan.
    assert kernels._sparse_plan_for(indices, 32, 300, 14) is not plan


@cuda
def test_select_fused_topk():
    q, k, _ = qkv(2, 1100, 14, 1, 128, "cuda", torch.bfloat16)
    fused = select_topk(q, k, 128, 200, chunk=512)
    unfused = select_topk(q, k, 128, 200, chunk=512, head_mean=lambda p: p)  # torch.topk path
    assert torch.equal(fused.sort(-1).values, unfused.sort(-1).values)
    valid = fused >= 0
    assert (fused[..., 1:] > fused[..., :-1])[valid[..., 1:]].all()  # Ascending, padding at the end.
    # All-zero keys: every candidate ties; the lowest keys win.
    ties = select_topk(q, torch.zeros_like(k), 128, 200)
    rows = (torch.arange(1100, device="cuda") - 127).clamp(0, 200)
    expected = torch.arange(200, device="cuda").expand(1100, 200)
    assert torch.equal(ties[0], torch.where(expected < rows[:, None], expected, -1).int())


@cuda
@pytest.mark.parametrize("window", [128, 0])
def test_fa4_deterministic_mode(window):
    q, k, v = qkv(2, 600, 14, 1, 128, "cuda", torch.bfloat16)
    grad = torch.randn_like(q)
    if window:
        fn = lambda *a: sliding_window_attention(*a, window, backend="fa4")  # noqa: E731
        ref = lambda *a: sliding_window_attention(*(x.float() for x in a), window, backend="torch")  # noqa: E731
    else:
        fn = lambda *a: causal_attention(*a, backend="fa4")  # noqa: E731
        ref = lambda *a: attend(*(x.float() for x in a), causal=True)  # noqa: E731
    torch.use_deterministic_algorithms(True)
    try:
        first, second = _grads(fn, q, k, v, grad), _grads(fn, q, k, v, grad)
    finally:
        torch.use_deterministic_algorithms(False)
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))
    _assert_close_bf16(first, _grads(ref, q, k, v, grad))


@cuda
@pytest.mark.parametrize("fold", [False, True])
@pytest.mark.parametrize("queries,keys,heads,kv_heads", [
    (137, 137, 14, 1), (73, 211, 14, 1), (73, 211, 4, 2), (73, 32768, 14, 1),
])
def test_sparse_window_records(monkeypatch, fold, queries, keys, heads, kv_heads):
    """Folded window records include CP history, reject future indices, and reduce deterministically."""
    import ohara.kernels.attention as kernels

    monkeypatch.setattr(kernels, "_FOLD_WINDOW", fold)
    kernels._plans.clear()
    q, k, v = qkv(2, keys, heads, kv_heads, 128, "cuda", torch.bfloat16)
    q = q[:, -queries:].contiguous()
    indices = select_topk(q, k, 32, 17)
    invalid = torch.tensor([-1, keys - 1, keys + 10], device="cuda", dtype=torch.int32)
    indices = torch.cat((indices, invalid.expand(2, queries, -1)), -1)
    grad = torch.randn_like(q)
    fn = lambda *a: sparse_index_attention(*a, indices, 32)  # noqa: E731
    ref = lambda *a: sparse_index_attention(*(x.float() for x in a), indices, 32, backend="torch")  # noqa: E731
    first = _grads(fn, q, k, v, grad)
    _assert_close_bf16(first, _grads(ref, q, k, v, grad))
    second = _grads(fn, q, k, v, grad)
    assert all(torch.equal(x, y) for x, y in zip(first, second, strict=True))
    kernels._plans.clear()


@cuda
@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("cols", [32768, 32640])
def test_deep_select_exact_compaction(ties, cols):
    pytest.importorskip("deep_select")
    from ohara.kernels.attention import _deep_select

    probs = torch.rand(2, 128, cols, device="cuda")
    if ties:
        probs.fill_(1.)
    actual = _deep_select(probs, 4096, 32768, 128, 1024, 73, 256)[:, :73]
    end = torch.arange(73, device="cuda") + 1024 + 32768 - 4096 - 128 + 1
    masked = probs[:, :73].masked_fill(torch.arange(cols, device="cuda") >= end[:, None], -1.)
    if ties:
        expected = torch.arange(256, device="cuda").expand_as(actual)
        assert torch.equal(actual, expected)
    else:
        expected = masked.topk(256, dim=-1).values.sort(-1).values
        values = probs[:, :73].gather(-1, actual.long()).sort(-1).values
        torch.testing.assert_close(values, expected, atol=0, rtol=0)
    assert (actual[..., 1:] > actual[..., :-1]).all()
    compiled = torch.compile(_deep_select, fullgraph=True)
    assert torch.equal(compiled(probs, 4096, 32768, 128, 1024, 73, 256)[:, :73], actual)


@cuda
def test_select_compile_fullgraph():
    q, k, _ = qkv(1, 700, 14, 1, 128, "cuda", torch.bfloat16)
    lse = causal_lse(q, k)
    fn = lambda q, k, lse: select_topk(q, k, 128, 64, chunk=256, lse=lse)  # noqa: E731
    expected = fn(q, k, lse)
    compiled = torch.compile(fn, fullgraph=True)
    assert torch.equal(compiled(q, k, lse), expected)


def test_sparse_cute_requires_blackwell():
    q, k, v = qkv(1, 16, 14, 1, 128)
    indices = torch.full((1, 16, 3), -1, dtype=torch.int32)
    with pytest.raises(ValueError, match="CuTe sparse attention needs"):
        sparse_index_attention(q, k, v, indices, 8, backend="cute")


@cuda
@pytest.mark.parametrize("queries,keys,window,slots,padded", [
    (1, 1, 128, 256, True), (17, 17, 8, 17, False), (137, 137, 32, 64, False),
    (73, 211, 32, 17, False), (73, 32768, 128, 256, False), (33, 211, 32, 17, True),
])
def test_sparse_cute_reference_and_determinism(queries, keys, window, slots, padded):
    import ohara.kernels.attention as kernels

    if not kernels._has_sparse_cute(torch.device("cuda")):
        pytest.skip("needs FA4 on Blackwell")
    q, k, v = qkv(2, keys, 14, 1, 128, "cuda", torch.bfloat16, seed=queries)
    q = q[:, -queries:]
    indices = select_topk(q, k, window, slots)
    if padded:
        indices.fill_(-1)
    # Entries outside the selection domain must have no effect, including CP history.
    pos = torch.arange(keys - queries, keys, device="cuda", dtype=torch.int32)
    invalid = torch.stack((torch.full_like(pos, -1), pos, pos - window + 1,
                           torch.full_like(pos, keys + 100)), -1)
    indices = torch.cat((indices, invalid[None].expand(2, -1, -1)), -1).sort(-1).values
    grad = torch.randn_like(q)
    fn = lambda *a: sparse_index_attention(*a, indices, window, backend="cute")
    ref = lambda *a: sparse_index_attention(*(x.float() for x in a), indices, window, backend="torch")
    first = _grads(fn, q, k, v, grad)
    _assert_close_bf16(first, _grads(ref, q, k, v, grad))
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        from ohara.kernels import _sparse_cute

        _sparse_cute._plans.clear()  # Also build the inverted index in strict mode.
        second = _grads(fn, q, k, v, grad)
        assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))
    finally:
        torch.use_deterministic_algorithms(previous)


@cuda
def test_sparse_cute_compile_and_plan_cache():
    import ohara.kernels.attention as kernels

    if not kernels._has_sparse_cute(torch.device("cuda")):
        pytest.skip("needs FA4 on Blackwell")
    from ohara.kernels._sparse_cute import plan_for

    q, k, v = qkv(2, 300, 14, 1, 128, "cuda", torch.bfloat16)
    indices = shared_indices(2, 300, 32, 48, 96, "cuda").sort(-1).values
    plan = plan_for(indices, 32, 300, 14)
    assert plan_for(indices, 32, 300, 14) is plan
    fn = lambda *a: sparse_index_attention(*a, indices, 32, backend="cute")
    grad = torch.randn_like(q)
    torch._dynamo.reset()
    compiled = torch.compile(fn, fullgraph=True)
    expected = _grads(fn, q, k, v, grad)
    actual = _grads(compiled, q, k, v, grad)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
    indices[:, :, 0] = -1
    assert plan_for(indices, 32, 300, 14) is not plan
    _assert_close_bf16(_grads(compiled, q, k, v, grad), _grads(
        lambda *a: sparse_index_attention(*(x.float() for x in a), indices, 32, backend="torch"), q, k, v, grad))
