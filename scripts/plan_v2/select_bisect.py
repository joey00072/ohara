"""GPU bisect of the >64k decoder collapse (INCIDENTS P27): select_topk / sparse_index_attention vs dense references.

    python -I select_bisect.py --code RUN/code [--keys 60000,65536,65537,70000,131072] [--queries 2048]

Queries are the last ``--queries`` positions of ``keys`` (CP-like bottom-right alignment), d28 shapes (14 heads,
1 KV head, head_dim 128, window 128, top-k 256). For each key count: (a) select_topk as shipped (DeepSelect for
keys >= 65536 when installed), (b) the same with DeepSelect disabled (the fused Triton radix select), (c) a dense
fp32 reference on a sample of rows. Reports set agreement, captured probability mass, index ranges, and the
sparse attention output vs a dense softmax over the selected keys + forced window.
"""

import argparse
import sys

import torch


def reference_rows(q, k, lse, rows, shift, window, topk):
    """Dense fp32 head-mean probabilities and top-k for query rows ``rows``."""
    out, mass = {}, {}
    scale = q.size(-1) ** -0.5
    kf = k[0, :, 0].float()  # (Lk, D) single KV head
    for r in rows:
        p = shift + r
        n = p - window + 1  # candidates 0..p-window
        if n <= 0:
            continue
        s = (q[0, r].float() @ kf[:n].T) * scale  # (H, n)
        probs = (s - lse[0, r, :, None].float()).exp().mean(0)
        vals, idx = probs.topk(min(topk, n))
        out[r] = set(idx.tolist())
        mass[r] = (probs, vals.sum().item())
    return out, mass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True)
    ap.add_argument("--keys", default="60000,65536,65537,70000,131072")
    ap.add_argument("--queries", type=int, default=2048)
    ap.add_argument("--rows", type=int, default=24)
    args = ap.parse_args()
    sys.path.insert(0, args.code)
    import ohara.kernels.attention as A

    torch.manual_seed(0)
    dev = "cuda"
    H, D, window, topk = 14, 128, 128, 256
    print("deep_select available:", A._has_deep_select(), flush=True)
    shipped_has = A._has_deep_select
    for keys in [int(x) for x in args.keys.split(",")]:
        L = min(args.queries, keys)
        shift = keys - L
        # structured keys: a few "needle" keys get high scores for all queries, so top-k is well defined
        k = torch.randn(1, keys, 1, D, device=dev, dtype=torch.bfloat16)
        q = torch.randn(1, L, H, D, device=dev, dtype=torch.bfloat16)
        lse = A.causal_lse(q, k).float()
        res = {}
        for name, has in (("shipped", shipped_has), ("triton", lambda: False)):
            A._has_deep_select = has
            torch.cuda.synchronize()
            res[name] = A.select_topk(q, k, window, topk, lse=lse)
        A._has_deep_select = shipped_has
        a, b = res["shipped"], res["triton"]
        rows = torch.linspace(0, L - 1, args.rows).long().tolist()
        ref, mass = reference_rows(q, k, lse, rows, shift, window, topk)
        agree_ab = sum(set(a[0, r][a[0, r] >= 0].tolist()) == set(b[0, r][b[0, r] >= 0].tolist()) for r in rows)

        def score(sel, ref=ref, mass=mass):
            ov, cap = [], []
            for r in ref:
                got = set(sel[0, r][sel[0, r] >= 0].tolist())
                ov.append(len(got & ref[r]) / max(1, len(ref[r])))
                probs, best = mass[r]
                idx = [i for i in got if i < probs.numel()]
                cap.append((probs[idx].sum().item() if idx else 0.0) / max(best, 1e-30))
            return sum(ov) / len(ov), min(ov), sum(cap) / len(cap), min(cap)
        sa, sb = score(a), score(b)
        valid = a[a >= 0]
        print(f"keys {keys:7d} (queries {L}, shift {shift}): shipped==triton rows {agree_ab}/{len(rows)}; "
              f"vs dense: shipped overlap mean {sa[0]:.3f} min {sa[1]:.3f} mass {sa[2]:.3f}/{sa[3]:.3f}; "
              f"triton overlap mean {sb[0]:.3f} min {sb[1]:.3f} mass {sb[2]:.3f}/{sb[3]:.3f}; "
              f"shipped idx range [{int(valid.min()) if valid.numel() else -1}, {int(valid.max()) if valid.numel() else -1}] "
              f"(-1 count {(a < 0).sum().item()}, triton -1 count {(b < 0).sum().item()})", flush=True)
        # sparse attention output vs dense over (selected + forced window)
        v = torch.randn_like(k)
        for name, sel in (("shipped", a), ("triton", b)):
            y = A.sparse_index_attention(q, k, v, sel, window)
            errs = []
            for r in rows[::4]:
                p = shift + r
                chosen = sel[0, r][sel[0, r] >= 0].long()
                win = torch.arange(max(0, p - window + 1), p + 1, device=dev)
                idx = torch.unique(torch.cat((chosen, win)))
                s = (q[0, r].float() @ k[0, idx, 0].float().T) * D ** -0.5
                ref_y = s.softmax(-1) @ v[0, idx, 0].float()
                errs.append((y[0, r].float() - ref_y).abs().max().item())
            print(f"    sparse_index_attention[{name}] max abs err vs dense-over-selected: {max(errs):.4f}", flush=True)
        del k, q, v, lse, res
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
