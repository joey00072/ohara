"""Gradient cosines of the selected architecture's fast path vs the torch reference, with the fused
relative logits on the Triton split path or on FlexAttention (diagnoses the test tolerance)."""

import sys

import torch

sys.path.insert(0, "tests")
from test_hybrid_short_conv import final_like  # noqa: E402

from ohara.kernels import attention  # noqa: E402
from ohara.models.hybrid import HybridCED  # noqa: E402

split = attention.relative_attention


def flex(q, k, v, bias, window=0):
    return attention.relative_bias_attention(q, k, v, bias.transpose(1, 2).contiguous(), window, backend="flex")


for name, fn in (("split", split), ("flex", flex)):
    attention.relative_attention = fn
    for seed in range(3):
        torch.manual_seed(seed)
        model = HybridCED(final_like(backend="cuda", rel_layers="SFG")).cuda()
        reference = HybridCED(final_like(backend="torch", rel_layers="SFG")).cuda()
        reference.load_state_dict(model.state_dict())
        tokens = torch.randint(1, 300, (2, 256), device="cuda")
        with torch.autocast("cuda", torch.bfloat16):
            fast = model(tokens, tokens.roll(-1, 1))
            slow = reference(tokens, tokens.roll(-1, 1))
        fast.loss.backward()
        slow.loss.backward()
        worst = []
        for (n, a), b in zip(model.named_parameters(), reference.parameters()):
            if a.grad is not None and b.grad.norm() > 1e-6 and not n.startswith("ngrams."):
                c = torch.nn.functional.cosine_similarity(a.grad.flatten().float(), b.grad.flatten().float(), dim=0)
                worst.append((float(c), n))
        worst.sort()
        print(name, seed, f"loss {fast.loss.item():.5f} vs {slow.loss.item():.5f}", worst[:4], flush=True)
