"""GPU check of the attention kernels the CP path uses at long context (INCIDENTS P27).

    python -I fa4_bisect.py --code RUN/code

For (queries, keys) like CP=2 balanced pieces at 128k (32768 queries over 65536..131072 keys, bottom-right),
compare kernels.causal_attention(return_lse=True) (FA4 on SM100) output and LSE to a dense fp32 reference on
sampled rows, and select_topk(lse=FA4 lse) vs select_topk(lse=causal_lse) vs dense.
"""

import argparse
import sys

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True)
    ap.add_argument("--cases", default="32768:32768,32768:65536,32768:65537,32768:98304,32768:131072,2048:131072")
    args = ap.parse_args()
    sys.path.insert(0, args.code)
    import ohara.kernels.attention as A

    torch.manual_seed(0)
    dev, H, D, window, topk = "cuda", 14, 128, 128, 256
    print("fa4 available:", A._has_fa4(), flush=True)
    for case in args.cases.split(","):
        lq, lk = (int(x) for x in case.split(":"))
        shift = lk - lq
        q = torch.randn(1, lq, H, D, device=dev, dtype=torch.bfloat16)
        k = torch.randn(1, lk, 1, D, device=dev, dtype=torch.bfloat16)
        v = torch.randn_like(k)
        out, lse = A.causal_attention(q, k, v, True, "auto")
        lse_ref_kernel = A.causal_lse(q, k).float()
        rows = torch.linspace(0, lq - 1, 16).long().tolist()
        o_err, l_err = [], []
        for r in rows:
            p = shift + r
            s = (q[0, r].float() @ k[0, :p + 1, 0].float().T) * D ** -0.5  # (H, p+1)
            lse_ref = torch.logsumexp(s, -1)
            o_ref = s.softmax(-1) @ v[0, :p + 1, 0].float()
            o_err.append((out[0, r].float() - o_ref).abs().max().item())
            l_err.append((lse[0, r].float() - lse_ref).abs().max().item())
        lk_err = (lse.float() - lse_ref_kernel).abs().max().item()
        sel_fa4 = A.select_topk(q, k, window, topk, lse=lse)
        sel_ref = A.select_topk(q, k, window, topk, lse=lse_ref_kernel)
        same = (sel_fa4.sort(-1).values == sel_ref.sort(-1).values).all(-1).float().mean().item()
        print(f"q {lq:6d} k {lk:6d}: out max err {max(o_err):.4f}; lse max err vs dense {max(l_err):.4f}, "
              f"vs causal_lse {lk_err:.4f}; selection(lse=fa4) == selection(lse=causal_lse) rows {same:.4f}",
              flush=True)
        del q, k, v, out, lse, lse_ref_kernel, sel_fa4, sel_ref
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
