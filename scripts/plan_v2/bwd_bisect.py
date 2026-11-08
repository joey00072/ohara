"""Backward check at long keys (INCIDENTS P27): sparse_index_attention and causal_attention gradients vs fp32 refs.

    python -I bwd_bisect.py --code RUN/code [--keys 60000,65536,65537,131072] [--queries 1024]
"""

import argparse
import sys

import torch


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True)
    ap.add_argument("--keys", default="60000,65536,65537,98304,131072")
    ap.add_argument("--queries", type=int, default=1024)
    args = ap.parse_args()
    sys.path.insert(0, args.code)
    import ohara.kernels.attention as A

    torch.manual_seed(0)
    dev, H, D, window, topk = "cuda", 14, 128, 128, 256
    for keys in [int(x) for x in args.keys.split(",")]:
        lq = min(args.queries, keys)
        shift = keys - lq
        q0 = torch.randn(1, lq, H, D, device=dev, dtype=torch.bfloat16)
        k0 = torch.randn(1, keys, 1, D, device=dev, dtype=torch.bfloat16)
        v0 = torch.randn_like(k0)
        sel = A.select_topk(q0, k0, window, topk)
        go = torch.randn(1, lq, H, D, device=dev, dtype=torch.bfloat16)
        # kernel
        q, k, v = (t.clone().requires_grad_() for t in (q0, k0, v0))
        y = A.sparse_index_attention(q, k, v, sel, window)
        (y.float() * go.float()).sum().backward()
        # reference: per row softmax over (selected U forced window), fp32
        qr, kr, vr = (t.float().clone().requires_grad_() for t in (q0, k0, v0))
        pos = shift + torch.arange(lq, device=dev)
        win = pos[:, None] - torch.arange(window, device=dev)[None]  # (lq, window)
        cand = torch.cat((sel[0].long(), win), 1)  # (lq, topk + window)
        valid = cand >= 0
        idx = cand.clamp_min(0)
        # duplicates (a selected key inside the window) count once
        dup = torch.zeros_like(valid)
        srt, order = idx.sort(1)
        same = torch.cat((torch.zeros_like(srt[:, :1], dtype=torch.bool), srt[:, 1:] == srt[:, :-1]), 1)
        dup.scatter_(1, order, same)
        valid = valid & ~dup
        kk, vv = kr[0, idx, 0], vr[0, idx, 0]  # (lq, C, D)
        s = torch.einsum("thd,tcd->thc", qr[0], kk) * D ** -0.5
        s = s.masked_fill(~valid[:, None], float("-inf"))
        yr = torch.einsum("thc,tcd->thd", s.softmax(-1), vv)[None]
        (yr * go.float()).sum().backward()
        print(f"keys {keys:7d}: fwd rel {rel(y, yr):.4f}  dq {rel(q.grad, qr.grad):.4f}  dk {rel(k.grad, kr.grad):.4f}  "
              f"dv {rel(v.grad, vr.grad):.4f}  | dk mass beyond 65535: kernel "
              f"{k.grad[0, 65536:].float().abs().sum().item() if keys > 65536 else 0:.3e} "
              f"ref {kr.grad[0, 65536:].abs().sum().item() if keys > 65536 else 0:.3e}", flush=True)
        # causal attention (FA4) backward, bottom-right
        q, k, v = (t.clone().requires_grad_() for t in (q0, k0, v0))
        out, lse = A.causal_attention(q, k, v, True, "auto")
        (out.float() * go.float()).sum().backward()
        qr, kr, vr = (t.float().clone().requires_grad_() for t in (q0, k0, v0))
        rows = []
        for c0 in range(0, lq, 256):  # chunked dense reference
            qq = qr[0, c0:c0 + 256]
            p = shift + c0 + torch.arange(qq.size(0), device=dev)
            n = int(p[-1]) + 1
            sc = torch.einsum("thd,sd->ths", qq, kr[0, :n, 0]) * D ** -0.5
            mask = torch.arange(n, device=dev)[None] > p[:, None]
            sc = sc.masked_fill(mask[:, None], float("-inf"))
            rows.append(torch.einsum("ths,sd->thd", sc.softmax(-1), vr[0, :n, 0]))
        ref = torch.cat(rows)[None]
        (ref * go.float()).sum().backward()
        print(f"    causal(fa4) fwd rel {rel(out, ref):.4f}  dq {rel(q.grad, qr.grad):.4f}  dk {rel(k.grad, kr.grad):.4f}  "
              f"dv {rel(v.grad, vr.grad):.4f}", flush=True)
        del q0, k0, v0, sel, go, q, k, v, qr, kr, vr
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
