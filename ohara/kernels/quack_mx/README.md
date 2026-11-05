# MXFP8 varlen extensions to quack

`frontend.py`, `host.py`, and `gemm_sm100.py` are derived from the installed
`quack-kernels==0.6.5` (Dao-AILab/quack), under Apache-2.0. Original copyright
headers are retained; see LICENSE and NOTICE. Support utilities still come
from that version of quack. These modules are loaded lazily by the FP8 path.
The installed quack and ohara's BF16 kernels are unchanged.

Local extensions:

- permit block-scaled varlen-M epilogues and validate expert-padded scales;
- gather pre-quantized E4M3 token rows with TMA, while gathering four-byte
  E8M0 scale chunks with cp.async directly from the token-indexed 128x4
  layout; the pipeline accounts for A, B, SFA and SFB, including two CTAs;
- fuse BF16 preactivations, optional BF16 activations, E4M3 SwiGLU output
  and swizzled E8M0 output scales. The routed path omits the unused BF16
  activation store and recomputes it in backward;
- fuse dSwiGLU, router-score scaling, recomputed weighted activations and
  deterministic per-tile router-score gradient partials;
- support varlen-K epilogues in the host layer, so a BF16 weight-gradient
  GEMM writes contiguous gate and up gradients directly into two outputs;
- include the vendored sources in epilogue compilation cache keys;
- quantize both orientations of gate/up and down weights in two Triton
  kernels, reading the source weights once and avoiding a BF16 concatenation.

E4M3 values use blocks of 32 along K, RCEIL E8M0 scales, and the cuBLAS 128x4
swizzle. K=448 requires no data padding: the existing quack mainloop handles
its tail. Scale columns are padded to four blocks. Gate/up columns are
interleaved (the BF16 quack convention). Token and output-gradient quantization
each run once per token, independent of top-k; the GEMM prologue gathers both
values and scales. The gate/up gradient is quantized separately for its
input-gradient GEMM; weight gradients stay BF16.

`moe_fp8.quantize_weights` and `routed_experts_fp8` must receive the same
backend. `auto`/`quack` use this path on SM100/SM103; `quack_unfused` is the
W20 comparison, and `torch` retains the scaled-grouped-mm fallback. Other
architectures retain the previous path. No installed package is patched.
