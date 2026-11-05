import pytest
import torch
import torch.nn.functional as F

from ohara.kernels.cross_entropy import linear_cross_entropy
from ohara.quantization.fp8 import E4M3, quantize_tensorwise
from ohara.quantization.recipes import sqnr

fp8_cuda = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
                              reason="needs an FP8 GPU")


def problem(rows, dim, vocab, device="cpu", ignore=True):
    torch.manual_seed(0)
    hidden = torch.randn(rows, dim, device=device, requires_grad=True)
    # Unequal row norms and a peaked softmax, as in a trained head.
    weight = (torch.randn(vocab, dim, device=device) * torch.rand(vocab, 1, device=device) * 4 / dim**0.5)
    weight.requires_grad_()
    targets = torch.randint(0, vocab, (rows,), device=device)
    if ignore:
        targets[::5] = -1
    return hidden, weight, targets


def run(hidden, weight, targets, precision, min_rows=64, fn=linear_cross_entropy):
    with torch.autocast(hidden.device.type, dtype=torch.bfloat16):
        loss = fn(hidden, weight, targets, min_rows=min_rows, precision=precision)
    return (loss.detach(), *torch.autograd.grad(loss * 3, (hidden, weight)))


def reference(hidden, weight, targets):
    loss = F.cross_entropy(F.linear(hidden.double(), weight.double()), targets, ignore_index=-1)
    return (loss.detach().float(), *(g.float() for g in torch.autograd.grad(loss * 3, (hidden, weight))))


def check(got, want, loss_tol, min_db):
    assert abs(got[0].item() - want[0].item()) / want[0].item() < loss_tol
    for g, w in zip(got[1:], want[1:]):
        assert sqnr(w, g) > min_db, sqnr(w, g)


def test_quantize_tensorwise_roundtrip():
    x = torch.randn(64, 48) * 3
    data, scale = quantize_tensorwise(x)
    assert data.dtype == E4M3 and scale.ndim == 0
    assert data.float().abs().max() == torch.finfo(E4M3).max
    assert sqnr(x, data.float() * scale) > 25


@pytest.mark.parametrize("precision", ["fp8", "fp8_hp_wgrad", "fp8_fwd", "fp8_dgrad"])
def test_fp8_head_close_to_reference_on_cpu(precision):
    hidden, weight, targets = problem(150, 64, 3000)  # 150 rows: padded to a multiple of 16
    want = reference(hidden, weight, targets)
    got = run(hidden, weight, targets, precision)
    bf16 = run(hidden, weight, targets, "bf16")
    check(bf16, want, 2e-3, 35)
    check(got, want, 1e-2, 20)
    assert got[1].dtype == hidden.dtype and got[2].dtype == weight.dtype


def test_fp8_head_eval_is_exact_and_bad_precision_raises():
    hidden, weight, targets = problem(40, 32, 500)
    with torch.no_grad():
        exact = linear_cross_entropy(hidden, weight, targets)
        torch.testing.assert_close(linear_cross_entropy(hidden, weight, targets, precision="fp8"), exact)
    with pytest.raises(ValueError):
        linear_cross_entropy(hidden, weight, targets, precision="nvfp4")


@fp8_cuda
def test_quantize_tensorwise_gpu_matches_cpu():
    x = torch.randn(1000, 96) * 5
    data, scale = quantize_tensorwise(x.cuda())
    expected, expected_scale = quantize_tensorwise(x)
    torch.testing.assert_close(scale.cpu(), expected_scale)
    assert (data.cpu().float() != expected.float()).float().mean() < 1e-3  # FP32 rounding of x * scale


@fp8_cuda
@pytest.mark.parametrize("precision", ["fp8", "fp8_hp_wgrad", "fp8_fwd", "fp8_dgrad"])
@pytest.mark.parametrize("compiled", [False, True])
def test_fp8_head_kernel(precision, compiled):
    hidden, weight, targets = problem(600, 128, 20_000, "cuda")
    fn = torch.compile(linear_cross_entropy, fullgraph=True) if compiled else linear_cross_entropy
    want = reference(hidden, weight, targets)
    got = run(hidden, weight, targets, precision, min_rows=128, fn=fn)
    check(got, want, 1e-2, 20)
    # The kernel and the CPU emulation round the same way.
    emulated = run(*(t.detach().cpu().requires_grad_(t.requires_grad) for t in (hidden, weight, targets)),
                   precision, min_rows=128)
    for g, e in zip(got, emulated):
        assert sqnr(e, g.cpu()) > 30


def test_recipe_sets_head_precision():
    from torch import nn

    from ohara.quantization.recipes import Recipe, apply_recipe

    model = nn.Module()
    model.lm_head = nn.Linear(8, 32, bias=False)
    assert apply_recipe(model, "fp8_head") == {"lm_head": "fp8"} and model.lm_head.ce_precision == "fp8"
    assert apply_recipe(model, "bf16") == {} and model.lm_head.ce_precision == "bf16"
    with pytest.raises(ValueError):
        Recipe(head="mxfp8")


def test_recipe_head_precisions_match_kernel():
    from ohara.kernels.cross_entropy import PRECISIONS
    from ohara.quantization.recipes import HEAD_PRECISIONS

    assert set(HEAD_PRECISIONS) == set(PRECISIONS)


def z_reference(hidden, weight, targets, z):
    logits = F.linear(hidden.double(), weight.double())
    valid = targets != -1
    lse = logits.logsumexp(-1)
    loss = F.cross_entropy(logits, targets, ignore_index=-1) + z * (lse.square() * valid).sum() / valid.sum()
    return (loss.detach().float(), *(g.float() for g in torch.autograd.grad(loss * 3, (hidden, weight))))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=fp8_cuda)])
@pytest.mark.parametrize("precision", ["bf16", "fp8"])
def test_z_loss_matches_reference(device, precision):
    hidden, weight, targets = problem(160, 64, 3008, device)
    with torch.no_grad():
        weight += 0.05  # shift the logits so log-sum-exp (and the z term) is far from zero
    z = 1e-2
    want = z_reference(hidden, weight, targets, z)
    fn = lambda *a, **k: linear_cross_entropy(*a, **k, z_loss=z)  # noqa: E731
    got = run(hidden, weight, targets, precision, fn=fn)
    check(got, want, 2e-3 if precision == "bf16" else 1e-2, 35 if precision == "bf16" else 20)
    plain = run(hidden, weight, targets, precision)
    assert got[0] > plain[0]
    with torch.no_grad():  # evaluation stays plain cross-entropy
        torch.testing.assert_close(linear_cross_entropy(hidden, weight, targets, z_loss=z),
                                   linear_cross_entropy(hidden, weight, targets))


def test_set_head_precision():
    from torch import nn

    from ohara.quantization.recipes import set_head_precision

    model = nn.Module()
    model.lm_head = nn.Linear(8, 32, bias=False)
    set_head_precision(model, "bf16")
    assert model.lm_head.ce_precision == "bf16"
    with pytest.raises(ValueError):
        set_head_precision(model, "fp4")
