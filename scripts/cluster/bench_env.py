# ruff: noqa: B023  (closures are benchmarked immediately inside the loop)
"""Single-GPU smoke test + microbenchmarks for the GB300 pretraining env.

    uv run python scripts/cluster/bench_env.py                 # everything
    uv run python scripts/cluster/bench_env.py --only gemm,moe # subset

Sections: info, gemm (bf16), fp8 (tensorwise/rowwise/MXFP8/NVFP4 _scaled_mm), moe
(torchao MXFP8 grouped GEMM vs bf16 torch._grouped_mm at our expert shapes), attn
(SDPA backends + FA4 at seq 4096, d 128), ce (Liger fused linear CE vs naive), te
(Transformer Engine, if installed). Each result is printed as one JSON line.
"""

import argparse
import json
import math
import traceback

import torch
import torch.nn.functional as F

DEV = "cuda"


def emit(**kw):
    print(json.dumps(kw), flush=True)


def bench(fn, warmup=10, iters=50):
    """Median-free mean time in ms over `iters` back-to-back calls (CUDA events)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def sqnr(ref, x):
    ref, x = ref.float(), x.float()
    return (20 * torch.log10(ref.norm() / (ref - x).norm().clamp_min(1e-30))).item()


# ---------------------------------------------------------------------------- info
def sec_info():
    p = torch.cuda.get_device_properties(0)
    emit(section="info", torch=torch.__version__, cuda=torch.version.cuda,
         cudnn=torch.backends.cudnn.version(), nccl=".".join(map(str, torch.cuda.nccl.version())),
         device=p.name, capability=list(torch.cuda.get_device_capability()),
         sms=p.multi_processor_count, mem_gb=round(p.total_memory / 2**30, 1),
         arch_list=torch.cuda.get_arch_list())
    import importlib.metadata as md
    vers = {}
    for name in ["triton", "torchao", "liger-kernel", "flash-attn-4", "quack-kernels",
                 "nvidia-cutlass-dsl", "nvidia-cublas", "transformer-engine-torch"]:
        try:
            vers[name] = md.version(name)
        except md.PackageNotFoundError:
            vers[name] = None
    emit(section="info", **vers)
    try:
        from torchao.prototype.moe_training import mxfp8_grouped_mm as g
        from torchao.prototype.moe_training.kernels.mxfp8 import quant as q
        emit(section="info", torchao_sm100_kernels=g._SM100_KERNELS_AVAILABLE,
             torchao_mxfp8_cuda=q._mxfp8_cuda_kernels_available,
             torchao_mxfp8_cutedsl=q._mxfp8_cutedsl_kernels_available)
    except Exception as e:  # noqa: BLE001
        emit(section="info", torchao_error=repr(e)[:400])


# ---------------------------------------------------------------------------- dense GEMM
def sec_gemm():
    for n in (4096, 8192, 16384):
        a = torch.randn(n, n, device=DEV, dtype=torch.bfloat16)
        b = torch.randn(n, n, device=DEV, dtype=torch.bfloat16)
        ms = bench(lambda: a @ b, iters=20 if n == 16384 else 50)
        emit(section="gemm", dtype="bf16", m=n, n=n, k=n, ms=round(ms, 4),
             tflops=round(2 * n**3 / ms / 1e9, 1))
    # our dense-ish shapes: tokens x 1792 -> 1792*k
    for m, k, n in ((65536, 1792, 1792), (65536, 1792, 5376), (65536, 1792, 131072 // 4)):
        a = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
        b = torch.randn(k, n, device=DEV, dtype=torch.bfloat16)
        ms = bench(lambda: a @ b)
        emit(section="gemm", dtype="bf16", m=m, n=n, k=k, ms=round(ms, 4),
             tflops=round(2 * m * n * k / ms / 1e9, 1))


# ---------------------------------------------------------------------------- FP8 GEMM
def sec_fp8():
    e4m3 = torch.float8_e4m3fn
    for n in (8192, 16384):
        m = k = n
        a = torch.randn(m, k, device=DEV).to(e4m3)
        b = torch.randn(n, k, device=DEV).to(e4m3).t()  # column-major (k, n)
        one = torch.ones((), device=DEV)
        ms = bench(lambda: torch._scaled_mm(a, b, scale_a=one, scale_b=one,
                                            out_dtype=torch.bfloat16), iters=20)
        emit(section="fp8", kind="tensorwise_e4m3", m=m, n=n, k=k, ms=round(ms, 4),
             tflops=round(2 * m * n * k / ms / 1e9, 1))
        sa = torch.ones(m, 1, device=DEV)
        sb = torch.ones(1, n, device=DEV)
        try:
            ms = bench(lambda: torch._scaled_mm(a, b, scale_a=sa, scale_b=sb,
                                                out_dtype=torch.bfloat16), iters=20)
            emit(section="fp8", kind="rowwise_e4m3", m=m, n=n, k=k, ms=round(ms, 4),
                 tflops=round(2 * m * n * k / ms / 1e9, 1))
        except Exception as e:  # noqa: BLE001
            emit(section="fp8", kind="rowwise_e4m3", error=repr(e)[:300])
        # MXFP8: 1x32 E8M0 scales in the blocked (swizzled) layout cuBLAS wants.
        try:
            from torchao.prototype.mx_formats.mx_tensor import to_mx
            from torchao.prototype.mx_formats.utils import to_blocked

            ah = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
            bh = torch.randn(n, k, device=DEV, dtype=torch.bfloat16)
            sa_, qa = to_mx(ah, e4m3, 32)
            sb_, qb = to_mx(bh, e4m3, 32)
            sa_b, sb_b = to_blocked(sa_.view(m, k // 32)), to_blocked(sb_.view(n, k // 32))
            out = torch._scaled_mm(qa, qb.t(), scale_a=sa_b, scale_b=sb_b,
                                   out_dtype=torch.bfloat16)
            ms = bench(lambda: torch._scaled_mm(qa, qb.t(), scale_a=sa_b, scale_b=sb_b,
                                                out_dtype=torch.bfloat16), iters=20)
            emit(section="fp8", kind="mxfp8_e4m3_1x32", m=m, n=n, k=k, ms=round(ms, 4),
                 tflops=round(2 * m * n * k / ms / 1e9, 1),
                 sqnr_db=round(sqnr(ah @ bh.t(), out), 1))
        except Exception as e:  # noqa: BLE001
            emit(section="fp8", kind="mxfp8_e4m3_1x32", error=repr(e)[:400])
        # NVFP4: 1x16 E4M3 scales + per-tensor global scale.
        try:
            from torchao.prototype.mx_formats.nvfp4_tensor import nvfp4_quantize
            from torchao.prototype.mx_formats.utils import to_blocked

            ah = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
            bh = torch.randn(n, k, device=DEV, dtype=torch.bfloat16)
            sa4, qa4 = nvfp4_quantize(ah, block_size=16)
            sb4, qb4 = nvfp4_quantize(bh, block_size=16)
            qa4 = qa4.view(torch.float4_e2m1fn_x2)
            qb4 = qb4.view(torch.float4_e2m1fn_x2)
            sa4b = to_blocked(sa4.view(m, k // 16))
            sb4b = to_blocked(sb4.view(n, k // 16))
            out = torch._scaled_mm(qa4, qb4.t(), scale_a=sa4b, scale_b=sb4b,
                                   out_dtype=torch.bfloat16)
            ms = bench(lambda: torch._scaled_mm(qa4, qb4.t(), scale_a=sa4b, scale_b=sb4b,
                                                out_dtype=torch.bfloat16), iters=20)
            emit(section="fp8", kind="nvfp4_1x16", m=m, n=n, k=k, ms=round(ms, 4),
                 tflops=round(2 * m * n * k / ms / 1e9, 1),
                 sqnr_db=round(sqnr(ah @ bh.t(), out), 1))
        except Exception as e:  # noqa: BLE001
            emit(section="fp8", kind="nvfp4_1x16", error=repr(e)[:400])


# ---------------------------------------------------------------------------- MoE grouped GEMM
def _offsets(m, g, align, gen):
    """Random (Dirichlet-ish, mildly imbalanced) group sizes summing to m, each a multiple of
    `align`. Returns cumulative int32 end offsets."""
    w = torch.distributions.Gamma(torch.full((g,), 4.0), torch.ones(g)).sample()
    sizes = (w / w.sum() * (m // align)).floor().long() * align
    sizes[torch.argmax(sizes)] += m - sizes.sum()
    return torch.cumsum(sizes, 0).to(torch.int32).to(DEV)


MOE_ALIGN = 128  # --moe-align; torchao nightly 20261103 CuTe quantizer asserts group % 128 == 0
MOE_INTER = 448  # --moe-inter


def gpu_ms(fn, iters=10):
    """Sum of CUDA kernel time per call (profiler), i.e. excluding CPU launch overhead."""
    from torch.profiler import ProfilerActivity, profile

    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    tot = sum(e.device_time_total for e in prof.key_averages() if e.device_time_total > 0
              and e.device_type == torch.autograd.DeviceType.CUDA)
    return tot / iters / 1e3


def sec_moe(rows=(8192, 16384, 32768, 65536), hidden=1792, experts=32):
    from torchao.prototype.moe_training import _to_mxfp8_then_scaled_grouped_mm as mx_gmm

    inter = MOE_INTER
    gen = torch.manual_seed(0)
    # fc1 (gate+up fused): x[M,1792] @ W13[E,1792,2I];  fc2: h[M,I] @ W2[E,I,1792]
    for name, k, n in (("fc1_w13", hidden, 2 * inter), ("fc2_w2", inter, hidden)):
        for m in rows:
            for groups in ("random", "equal"):
                if groups == "equal":
                    offs = torch.arange(1, experts + 1, device=DEV, dtype=torch.int32) * (m // experts)
                else:
                    offs = _offsets(m, experts, MOE_ALIGN, gen)
                sizes = torch.diff(offs, prepend=offs.new_zeros(1))
                x = torch.randn(m, k, device=DEV, dtype=torch.bfloat16, requires_grad=True)
                # weights stored (E, N, K) like nn.Linear; B_t = (E, K, N) column-major per group
                w = (torch.randn(experts, n, k, device=DEV) / math.sqrt(k)).to(torch.bfloat16)
                w.requires_grad_(True)
                gy = torch.randn(m, n, device=DEV, dtype=torch.bfloat16)

                def bf16_f():
                    return torch._grouped_mm(x, w.transpose(-2, -1), offs=offs,
                                             out_dtype=torch.bfloat16)

                def mx_f(hp=False):
                    return mx_gmm(x, w.transpose(-2, -1), offs=offs, wgrad_with_hp=hp)

                flops = 2 * m * k * n
                res = {}
                impls = (("bf16", bf16_f), ("mxfp8", mx_f), ("mxfp8_wgrad_hp", lambda: mx_f(True)))
                for tag, f in impls if groups == "random" else ():
                    try:
                        def fb():
                            f().backward(gy)
                        t_f, t_fb = bench(f, iters=30), bench(fb, iters=30)
                        g_f, g_fb = gpu_ms(f), gpu_ms(fb)
                        res[tag] = (t_f, t_fb, g_f, g_fb)
                        b = res.get("bf16")
                        emit(section="moe", gemm=name, impl=tag, rows=m, k=k, n=n,
                             experts=experts, fwd_ms=round(t_f, 4), fwdbwd_ms=round(t_fb, 4),
                             gpu_fwd_ms=round(g_f, 4), gpu_fwdbwd_ms=round(g_fb, 4),
                             fwdbwd_tflops=round(3 * flops / t_fb / 1e9, 1),
                             gpu_fwdbwd_tflops=round(3 * flops / g_fb / 1e9, 1),
                             speedup_fwdbwd=round(b[1] / t_fb, 3) if b else None,
                             gpu_speedup_fwd=round(b[2] / g_f, 3) if b else None,
                             gpu_speedup_fwdbwd=round(b[3] / g_fb, 3) if b else None)
                    except Exception as e:  # noqa: BLE001
                        emit(section="moe", gemm=name, impl=tag, rows=m, error=repr(e)[:300])
                # correctness at this shape
                try:
                    x.grad = w.grad = None
                    y0 = bf16_f()
                    y0.backward(gy)
                    g0x, g0w = x.grad.clone(), w.grad.clone()
                    out = {}
                    for hp in (False, True):
                        x.grad = w.grad = None
                        y1 = mx_f(hp)
                        y1.backward(gy)
                        sfx = "_hp" if hp else ""
                        out["sqnr_out" + sfx] = round(sqnr(y0, y1), 1)
                        out["sqnr_dx" + sfx] = round(sqnr(g0x, x.grad), 1)
                        out["sqnr_dw" + sfx] = round(sqnr(g0w, w.grad), 1)
                        out["dw_nonfinite" + sfx] = int((~torch.isfinite(w.grad)).sum())
                        # per-expert dW SQNR minimum (catches a few broken experts)
                        out["min_expert_sqnr_dw" + sfx] = round(min(
                            sqnr(g0w[e], w.grad[e]) for e in range(experts) if sizes[e] > 0), 1)
                    emit(section="moe_check", gemm=name, rows=m, groups=groups,
                         empty_groups=int((sizes == 0).sum()), min_group=int(sizes.min()), **out)
                except Exception as e:  # noqa: BLE001
                    emit(section="moe_check", gemm=name, rows=m, groups=groups,
                         error=repr(e)[:300])


def sec_moe_pad(hidden=1792, experts=32):
    """Unaligned group sizes (real routing) with pad_token_groups_for_grouped_mm=True."""
    from torchao.prototype.moe_training import _to_mxfp8_then_scaled_grouped_mm as mx_gmm

    gen = torch.manual_seed(0)
    try:
        m, k, n = 16384, hidden, 2 * MOE_INTER
        sizes = torch.multinomial(torch.ones(experts), m, replacement=True,
                                  generator=gen).bincount(minlength=experts)
        offs = torch.cumsum(sizes, 0).to(torch.int32).to(DEV)
        x = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
        w = (torch.randn(experts, n, k, device=DEV) / math.sqrt(k)).to(torch.bfloat16)
        y0 = torch._grouped_mm(x, w.transpose(-2, -1), offs=offs, out_dtype=torch.bfloat16)
        y1 = mx_gmm(x, w.transpose(-2, -1), offs=offs, pad_token_groups_for_grouped_mm=True)
        t = bench(lambda: mx_gmm(x, w.transpose(-2, -1), offs=offs,
                                 pad_token_groups_for_grouped_mm=True))
        emit(section="moe_check", gemm="fc1_unaligned_padded", rows=m,
             sqnr_out=round(sqnr(y0, y1), 1), fwd_ms=round(t, 4))
    except Exception as e:  # noqa: BLE001
        emit(section="moe_check", gemm="fc1_unaligned_padded", error=repr(e)[:400])


# ---------------------------------------------------------------------------- attention
def sec_attn(b=4, h=16, s=4096, d=128):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    q, k, v = (torch.randn(b, h, s, d, device=DEV, dtype=torch.bfloat16, requires_grad=True)
               for _ in range(3))
    go = torch.randn(b, h, s, d, device=DEV, dtype=torch.bfloat16)
    flops_f = 4 * b * h * s * s * d / 2  # causal

    def run(tag, f, layout="bhsd"):
        try:
            t_f = bench(f, iters=20)

            def fb():
                f().backward(go if layout == "bhsd" else go.transpose(1, 2))
            t_fb = bench(fb, iters=20)
            emit(section="attn", impl=tag, b=b, h=h, s=s, d=d, causal=True,
                 fwd_ms=round(t_f, 3), fwd_tflops=round(flops_f / t_f / 1e9, 1),
                 fwdbwd_ms=round(t_fb, 3), fwdbwd_tflops=round(3.5 * flops_f / t_fb / 1e9, 1))
        except Exception as e:  # noqa: BLE001
            emit(section="attn", impl=tag, error=repr(e)[:400])

    for be in (SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION,
               SDPBackend.EFFICIENT_ATTENTION):
        def f(be=be):
            with sdpa_kernel(be):
                return F.scaled_dot_product_attention(q, k, v, is_causal=True)
        run(f"sdpa_{be.name.lower()}", f)
    # torch's FA4 hook for the SDPA flash backend (needs flash-attn-4 installed)
    try:
        from torch.nn.attention import activate_flash_attention_impl, restore_flash_attention_impl
        activate_flash_attention_impl("FA4")

        def f4():
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                return F.scaled_dot_product_attention(q, k, v, is_causal=True)
        run("sdpa_flash_fa4_impl", f4)
        restore_flash_attention_impl()
    except Exception as e:  # noqa: BLE001
        emit(section="attn", impl="sdpa_flash_fa4_impl", error=repr(e)[:400])
    # FlexAttention (compiled), default Triton backend and the FA4-based FLASH backend
    try:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention

        def causal(b_, h_, qi, ki):
            return qi >= ki
        bm = create_block_mask(causal, None, None, s, s)
        # the FA4 (FLASH) flex backend on SM100 wants q-blocks of 256 (2-CTA tiles)
        bm256 = create_block_mask(causal, None, None, s, s, BLOCK_SIZE=(256, 128))
        cflex = torch.compile(flex_attention)
        for tag, opts, m in (("flex_triton", None, bm), ("flex_flash", {"BACKEND": "FLASH"}, bm256)):
            try:
                run(tag, lambda opts=opts, m=m: cflex(q, k, v, block_mask=m, kernel_options=opts))
            except Exception as e:  # noqa: BLE001
                emit(section="attn", impl=tag, error=repr(e)[:400])
    except Exception as e:  # noqa: BLE001
        emit(section="attn", impl="flex", error=repr(e)[:400])
    # flash-attn-4 direct (layout b, s, h, d)
    try:
        from flash_attn.cute import flash_attn_func

        q2, k2, v2 = (t.detach().transpose(1, 2).contiguous().requires_grad_(True)
                      for t in (q, k, v))

        def fa4():
            out = flash_attn_func(q2, k2, v2, causal=True)
            return out[0] if isinstance(out, tuple) else out
        ref = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2)
        emit(section="attn_check", impl="fa4_direct", sqnr=round(sqnr(ref, fa4()), 1))
        run("fa4_direct", fa4, layout="bshd")
    except Exception as e:  # noqa: BLE001
        emit(section="attn", impl="fa4_direct", error=repr(e)[:400])


# ---------------------------------------------------------------------------- fused linear CE
def sec_ce(n=16384, hdim=1792, vocab=131072):
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

    x = torch.randn(n, hdim, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(vocab, hdim, device=DEV) / math.sqrt(hdim)).to(torch.bfloat16)
    w.requires_grad_(True)
    y = torch.randint(0, vocab, (n,), device=DEV)
    liger = LigerFusedLinearCrossEntropyLoss()

    def naive():
        return F.cross_entropy(F.linear(x, w).float(), y)

    def fused():
        return liger(w, x, y)

    def compiled_naive_fn(x, w, y):
        return F.cross_entropy(F.linear(x, w).float(), y)
    cnaive = torch.compile(compiled_naive_fn)

    l0, l1 = naive(), fused()
    l0.backward()
    gx0 = x.grad.clone()
    x.grad = w.grad = None
    l1.backward()
    emit(section="ce_check", loss_naive=round(l0.item(), 5), loss_liger=round(l1.item(), 5),
         sqnr_dx=round(sqnr(gx0, x.grad), 1))
    for tag, f in (("naive_fp32_logits", naive), ("liger_flce", fused),
                   ("compiled_naive", lambda: cnaive(x, w, y))):
        x.grad = w.grad = None
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()

        def fb(f=f):
            f().backward()
        t = bench(fb, warmup=3, iters=10)
        emit(section="ce", impl=tag, tokens=n, hidden=hdim, vocab=vocab, fwdbwd_ms=round(t, 3),
             peak_extra_gb=round((torch.cuda.max_memory_allocated() - base) / 2**30, 2))


# ---------------------------------------------------------------------------- Transformer Engine
def sec_te(m=16384, hidden=1792, inter=448, experts=32):
    import transformer_engine.pytorch as te
    from transformer_engine.common import recipe

    import importlib.metadata as md

    emit(section="te", version=md.version("transformer-engine-torch"))
    splits = [m // experts] * experts
    x = torch.randn(m, hidden, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    gl = te.GroupedLinear(experts, hidden, 2 * inter, bias=False, params_dtype=torch.bfloat16)
    gy = torch.randn(m, 2 * inter, device=DEV, dtype=torch.bfloat16)
    for tag, rec in (("bf16", None), ("mxfp8", recipe.MXFP8BlockScaling()),
                     ("nvfp4", getattr(recipe, "NVFP4BlockScaling", lambda: None)())):
        try:
            def fb(rec=rec):
                if rec is None:
                    y = gl(x, splits)
                else:
                    with te.fp8_autocast(enabled=True, fp8_recipe=rec):
                        y = gl(x, splits)
                y.backward(gy)
            t = bench(fb, iters=20)
            emit(section="te", impl=f"GroupedLinear_{tag}", rows=m, k=hidden, n=2 * inter,
                 fwdbwd_ms=round(t, 4), fwdbwd_tflops=round(6 * m * hidden * 2 * inter / t / 1e9, 1))
        except Exception as e:  # noqa: BLE001
            emit(section="te", impl=f"GroupedLinear_{tag}", error=repr(e)[:400])


SECTIONS = {"info": sec_info, "gemm": sec_gemm, "fp8": sec_fp8, "moe": sec_moe,
            "moe_pad": sec_moe_pad,
            "attn": sec_attn, "ce": sec_ce, "te": sec_te}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(SECTIONS))
    ap.add_argument("--moe-align", type=int, default=128)
    ap.add_argument("--moe-inter", type=int, default=448)
    ap.add_argument("--moe-rows", default="8192,16384,32768,65536")
    args = ap.parse_args()
    MOE_ALIGN = args.moe_align
    MOE_INTER = args.moe_inter
    sec_moe.__defaults__ = (tuple(map(int, args.moe_rows.split(","))),) + sec_moe.__defaults__[1:]
    torch.backends.cuda.matmul.allow_tf32 = True
    for name in args.only.split(","):
        try:
            SECTIONS[name]()
        except Exception as e:  # noqa: BLE001
            emit(section=name, error=repr(e)[:400], tb=traceback.format_exc()[-1500:])
