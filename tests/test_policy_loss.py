import pytest
import torch

from ohara.kernels.policy_loss import linear_policy_loss


def _reference(hidden, weight, targets, ref, old, mode, coef, clip, correction, lo, hi, ignore_index=-1):
    logits = (hidden @ weight.t()).float()
    valid = targets != ignore_index
    lp_all = logits.log_softmax(-1)
    lp = lp_all.gather(1, targets.where(valid, 0)[:, None]).squeeze(1)
    with torch.no_grad():
        adv = (ref - lp).clamp(-clip, clip) if mode == "opd" else ref
        w = coef * adv
        if old is not None and correction != "none":
            r = (lp - old).exp()
            w = w * r.clamp(max=hi) if correction == "tis" else torch.where((r >= lo) & (r <= hi), w * r, 0 * w)
        w = torch.where(valid, w, torch.zeros_like(w))
    loss = (-w * lp).sum() / valid.sum().clamp_min(1)
    return loss, torch.where(valid, lp, torch.zeros_like(lp)).detach()


def _inputs(device="cpu", rows=37, dim=16, vocab=50, seed=0):
    g = torch.Generator().manual_seed(seed)
    hidden = torch.randn(rows, dim, generator=g).to(device)
    weight = (torch.randn(vocab, dim, generator=g) * 0.3).to(device)
    targets = torch.randint(0, vocab, (rows,), generator=g).to(device)
    targets[::5] = -1
    ref = (-torch.rand(rows, generator=g) * 6).to(device)
    old = (-torch.rand(rows, generator=g) * 6).to(device)
    return hidden, weight, targets, ref, old


@pytest.mark.parametrize("mode", ["opd", "adv"])
@pytest.mark.parametrize("correction", ["none", "tis", "icepop"])
def test_matches_autograd_reference(mode, correction):
    hidden, weight, targets, ref, old = _inputs()
    # Old log-probs near the student's so some ratios fall inside and some outside [lo, hi].
    with torch.no_grad():
        lp = (hidden @ weight.t()).log_softmax(-1).gather(1, targets.clamp_min(0)[:, None]).squeeze(1)
    old = lp + torch.linspace(-1.5, 1.5, len(lp))
    kw = dict(mode=mode, coef=0.7, clip=3.0, correction=correction, lo=0.5, hi=2.0)
    h1, w1 = hidden.clone().requires_grad_(), weight.clone().requires_grad_()
    loss, logp = linear_policy_loss(h1, w1, targets, ref, old, min_rows=8, **kw)
    loss.backward()
    h2, w2 = hidden.clone().requires_grad_(), weight.clone().requires_grad_()
    loss_ref, logp_ref = _reference(h2, w2, targets, ref, old, **kw)
    loss_ref.backward()
    torch.testing.assert_close(loss, loss_ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(logp, logp_ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(h1.grad, h2.grad, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(w1.grad, w2.grad, rtol=1e-4, atol=1e-6)


def test_no_grad_path_and_teacher_equal_student_gives_zero_gradient():
    hidden, weight, targets, _, _ = _inputs()
    with torch.no_grad():
        _, logp = linear_policy_loss(hidden, weight, targets, torch.zeros(len(targets)))
    # Teacher == student: the advantage is zero everywhere, so is the gradient.
    h, w = hidden.clone().requires_grad_(), weight.clone().requires_grad_()
    loss, logp2 = linear_policy_loss(h, w, targets, logp.clone())
    loss.backward()
    torch.testing.assert_close(logp, logp2)
    assert h.grad.abs().max() < 1e-6 and w.grad.abs().max() < 1e-6


def test_gradient_step_reduces_reverse_kl_to_teacher():
    """Toy check of the estimator: a context-free student distilled from a fixed teacher by sampling
    its own tokens, sampled-token advantages only. Reverse KL must fall."""
    torch.manual_seed(0)
    vocab, dim = 12, 8
    teacher = torch.randn(vocab).log_softmax(-1) * 2
    teacher = teacher.log_softmax(-1)
    hidden = torch.randn(1, dim)
    weight = torch.zeros(vocab, dim, requires_grad=True)
    opt = torch.optim.SGD([weight], lr=0.5)

    def kl():
        p = (hidden @ weight.t()).log_softmax(-1)[0]
        return (p.exp() * (p - teacher)).sum().item()

    start = kl()
    for _ in range(200):
        with torch.no_grad():
            probs = (hidden @ weight.t()).softmax(-1)[0]
        samples = torch.multinomial(probs, 256, replacement=True)
        loss, _ = linear_policy_loss(hidden.expand(256, dim), weight, samples, teacher[samples])
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert kl() < 0.2 * start


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (Triton kernel)")
@pytest.mark.parametrize("correction", ["none", "tis", "icepop"])
def test_triton_matches_torch(correction):
    hidden, weight, targets, ref, old = _inputs("cuda", rows=300, dim=64, vocab=5000)
    with torch.no_grad():
        lp = (hidden @ weight.t()).float().log_softmax(-1).gather(1, targets.clamp_min(0)[:, None]).squeeze(1)
    old = lp + torch.linspace(-1.5, 1.5, len(lp), device="cuda")
    out = []
    for device in ("cuda", "cpu"):
        h = hidden.to(device).clone().requires_grad_()
        w = weight.to(device).clone().requires_grad_()
        loss, logp = linear_policy_loss(h, w, targets.to(device), ref.to(device), old.to(device),
                                        correction=correction, min_rows=64)
        loss.backward()
        out.append([t.detach().float().cpu() for t in (loss, logp, h.grad, w.grad)])
    for a, b in zip(*out):
        torch.testing.assert_close(a, b, rtol=2e-3, atol=2e-4)


def test_icepop_masks_tokens_outside_the_band():
    hidden, weight, targets, ref, _ = _inputs()
    with torch.no_grad():
        _, lp = linear_policy_loss(hidden, weight, targets, ref)
    far = lp + 5.0  # engine thought these tokens were e^5 more likely: ratio e^-5 < lo
    h = hidden.clone().requires_grad_()
    loss, _ = linear_policy_loss(h, weight, targets, ref, far, correction="icepop")
    loss.backward()
    assert h.grad.abs().max() == 0
