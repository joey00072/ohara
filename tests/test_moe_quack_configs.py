"""Pin coverage and dispatch regressions; no GPU/Quack installation needed."""
from types import SimpleNamespace

import pytest
import torch

from ohara.kernels import moe
from ohara.kernels.moe_quack_configs import pinned_config_kwargs

OPS = ('up', 'down', 'dact', 'dx', 'wgrad_up', 'wgrad_down')


@pytest.mark.parametrize('op', OPS)
@pytest.mark.parametrize('left,right', [(8, 32768), (32769, 524288), (261976, 262008)])
def test_config_buckets_reuse_across_lengths(op, left, right):
    a = pinned_config_kwargs(op, left, 256, 1792, 448, 10)
    assert a is not None
    assert a == pinned_config_kwargs(op, right, 256, 1792, 448, 10)
    assert a['device_capacity'] == 10
    assert a['cluster_n'] == 1


@pytest.mark.parametrize('shape', [
    (0, 256, 1792, 448, 10), (524289, 256, 1792, 448, 10),
    (262144, 16, 1792, 448, 10), (262144, 256, 256, 64, 10),
    (262144, 256, 1792, 448, 9), (262144, 256, 1792, 448, 12),
])
def test_unknown_shapes_fall_back(shape):
    assert all(pinned_config_kwargs(op, *shape) is None for op in OPS)


@pytest.mark.parametrize('mode,tuned', [('0', False), ('pinned', False), ('1', True)])
@pytest.mark.parametrize('tokens', [4096, 32747, 32751])
def test_every_gemm_dispatches_without_live_tuning_in_pinned(monkeypatch, mode, tuned, tokens):
    monkeypatch.setenv('OHARA_QUACK_AUTOTUNE', mode)
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda _: (10, 0))
    monkeypatch.setattr(moe, '_QuackConfig', SimpleNamespace, raising=False)
    monkeypatch.setattr(moe, '_dact_config', lambda *_: None)
    calls = []

    def gemm(*args, **kwargs):
        calls.append(kwargs)
        return kwargs.get('dx_out'), kwargs.get('postact_out'), torch.empty(tokens * 8, device='meta')

    monkeypatch.setattr(moe, '_quack_gemm', gemm)
    monkeypatch.setattr(moe, '_quack_gemm_act', gemm, raising=False)
    monkeypatch.setattr(moe, '_quack_gemm_dact', gemm, raising=False)
    monkeypatch.setattr(moe, '_quack_gemm_tuner', SimpleNamespace(fn=gemm), raising=False)
    x = torch.empty(tokens, 1792, device='meta', dtype=torch.bfloat16)
    w13 = torch.empty(256, 1792, 896, device='meta', dtype=x.dtype)
    wd = torch.empty(256, 448, 1792, device='meta', dtype=x.dtype)
    src = torch.empty(tokens * 8, device='meta', dtype=torch.int32)
    cu = torch.empty(257, device='meta', dtype=torch.int32)
    scale = torch.empty(tokens * 8, device='meta')
    h13, act = moe._quack_up._init_fn(x, w13, src, cu)
    moe._quack_down._init_fn(act, wd, cu)
    dh13, aw, _ = moe._quack_dact._init_fn(x, wd, h13, scale, src, cu)
    moe._quack_down._init_fn(dh13, w13.transpose(1, 2), cu)
    moe._quack_wgrad._init_fn(x, dh13, src, cu, False)
    moe._quack_wgrad._init_fn(x, aw, src, cu, True)
    assert len(calls) == 6
    for op, call in zip(OPS, calls):
        if mode == 'pinned':
            assert vars(call['config']) == pinned_config_kwargs(op, tokens * 8, 256, 1792, 448, 10)
            assert call.get('tuned', False) is False
        else:
            assert call.get('config') is None
            assert call['tuned'] is tuned


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs SM100 and Quack')
@pytest.mark.parametrize('tokens', [257, 4097])
@pytest.mark.parametrize('skew', [0., 8.])
def test_pinned_gpu_parity_without_tuner(monkeypatch, tokens, skew):
    if not moe.quack_available(torch.device('cuda')) or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip('needs Quack on SM100')
    from quack.autotuner import Autotuner

    monkeypatch.setenv('OHARA_QUACK_AUTOTUNE', 'pinned')

    def forbidden(*args, **kwargs):
        raise AssertionError('pinned mode must never call the autotuner')

    monkeypatch.setattr(Autotuner, '__call__', forbidden)
    torch.manual_seed(20261108)
    x = torch.randn(tokens, 1792, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    logits = torch.randn(tokens, 256, device='cuda')
    logits[:, :64] += skew
    weights, indices = logits.softmax(-1).topk(8, dim=-1)
    weights.requires_grad_()
    wg, wu = [(torch.randn(256, 1792, 448, device='cuda', dtype=x.dtype) / 1792**.5)
              .requires_grad_() for _ in range(2)]
    wd = (torch.randn(256, 448, 1792, device='cuda', dtype=x.dtype) / 448**.5).requires_grad_()
    out = moe.routed_experts(x, indices, weights, wg, wu, wd, backend='quack')
    ref = moe.moe_experts_reference(x, indices, weights, wg, wu, wd)
    torch.testing.assert_close(out.float(), ref.float(), rtol=.02, atol=.02)
    target = torch.randn_like(out)
    params = (x, weights, wg, wu, wd)
    got = torch.autograd.grad((out.float() * target.float()).sum(), params)
    want = torch.autograd.grad((ref.float() * target.float()).sum(), params)
    errors = [float((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-6))
              for a, b in zip(got, want)]
    output_error = float((out.detach() - ref.detach()).abs().max())
    print(f'PARITY tokens={tokens} skew={skew} output_max={output_error} grads={errors}')
    assert max(errors) < .03


def test_pinned_unknown_shape_never_tunes(monkeypatch):
    monkeypatch.setenv('OHARA_QUACK_AUTOTUNE', 'pinned')
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda _: (9, 0))
    assert moe._quack_config('up', torch.empty(1, dtype=torch.bfloat16), 262144,
                             256, 1792, 448) is None
    calls = []
    monkeypatch.setattr(moe, '_quack_gemm', lambda *a, **kw: calls.append(kw))
    moe._quack_mm(torch.empty(2, 4), torch.empty(4, 2), torch.empty(2, 2), None)
    assert calls[0]['tuned'] is False


def test_live_tuning_remains_default(monkeypatch):
    monkeypatch.delenv('OHARA_QUACK_AUTOTUNE', raising=False)
    assert moe._quack_tuned() is True
