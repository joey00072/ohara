# OPD precompiled bundle contract (schema 1)

Publish immutable bundles at `$OHARA_AR/opd/precompiled/<bundle-id>/`:
`1108e/` for the student; `teacher-qwen3-30b-a3b-thinking-2507/` for stock
teacher; `1108d/` is the harvested student fallback. Never modify a published
bundle. Assemble in a new temporary directory, finalize, then rename it.

```
<bundle-id>/
  MANIFEST                 # UTF-8 JSON, schema below
  student/                 # or teacher/; a bundle may contain both
    flashinfer/            # WORKSPACE BASE, includes .cache/flashinfer/...
    vllm/                  # VLLM_CACHE_ROOT, includes torch_compile_cache
    triton/                # TRITON_CACHE_DIR
    inductor/              # TORCHINDUCTOR_CACHE_DIR
    cute_dsl/              # CUTE_DSL_CACHE_DIR
    quack/                 # QUACK_CACHE_DIR; QUACK_HOME is ../ (see below)
    xdg/                   # XDG_CACHE_HOME
      tvm-ffi/             # TVM_FFI_CACHE_DIR (populate in future warmups)
      torch_extensions/    # TORCH_EXTENSIONS_DIR (populate in future warmups)
    cuda/                  # CUDA_CACHE_PATH (driver PTX cache)
```

`QUACK_CACHE_DIR=<role>/quack` is the installed quack compiled-object cache.
`QUACK_HOME=<role>/xdg/quack-home` holds older autotuning databases when present. Preserve
relative contents verbatim. Flashinfer especially needs `.cache/flashinfer/`
inside its workspace base, including version/architecture `cached_ops/`,
`generated/`, `cubins/`, and autotune artifacts. Copy no `*.lock`, sockets,
symlinks pointing outside the bundle, or incomplete compiler temporary files.
All eight component directories must exist, even when empty.

MANIFEST is JSON with these required fields:

```json
{
  "schema": 1,
  "pin": "1108e",
  "roles": ["student"],
  "versions": {"vllm": "0.33.0", "flashinfer": "0.7.2.post1", "torch": "EXACT+CUDA"},
  "gpu_arch": "sm_103",
  "build_job": "SLURM JOB ID; node; source job if harvested",
  "created_utc": "ISO8601 UTC",
  "validation": "harvested-unvalidated",
  "files": [{"path": "student/flashinfer/.cache/flashinfer/.../sampling.so", "md5": "32 hex digits", "size": 123}]
}
```

`files` enumerates EVERY regular file relative to the bundle root except
MANIFEST itself, sorted by path, with MD5 and byte size. No absolute paths or
`..` components. Symlinks must be dereferenced at harvest. Extra/missing files,
changed sizes/checksums, architecture/version/pin mismatch, or writable published
files fail preflight. Use `uv run python scripts/opd/precompiled/bundle.py
finalize ROOT --pin 1108e --role student --build-job "$SLURM_JOB_ID worker-10"`
on the GPU worker with the vLLM venv selected (`--no-project --python ...`),
then `chmod -R a-w ROOT`. The helper records versions without importing CUDA.
`verify ROOT --role student --pin 1108e` checks integrity. Record `md5sum
ROOT/MANIFEST` in the handoff. Do not install/change packages in the serving venv.

## Warmup and acceptance (vLLM agent owns student pin)

On an allocated GPU only, start the EXACT production serve script, plugin pin,
venv, GPU architecture, model export, compilation flags and cache environment
with `BUNDLE=none` and isolated writable component directories (the build helper
provides the environment). Stock teacher: VLLM_PLUGINS='' and V2 runner. Student:
32768 context, 384/512 sequences as production specifies, 16384 batched tokens,
TRITON_ATTN, FULL_AND_PIECEWISE graphs; teacher: 32768/128/65536, TP=1, no prefix
cache. Use production CAPTURE_SIZES/CAPTURE_MAX unchanged; record the expanded
capture-size list and complete command with the build. For 5032's defaults,
student sizes are `[1,2,4] + range(8,256,8) + range(256,513,16)` (51 sizes);
teacher sizes are `[1,2,4] + range(8,257,8)` (35 sizes, directly logged).
Teacher capture sizes above its 128-request serving limit are still warmed by
vLLM startup; HTTP replay uses at most 128 concurrent teacher requests. An arbitrary smaller
capture list is not equivalent. Cudagraph capture still runs on a cache hit;
its duration alone does not imply compilation.

Exercise `/inference/v1/generate` for token prompts at lengths
1, 2, 15, 16, 17, 127, 128, 129, 511, 512, 513, 2047, 2048, 2049,
4095, 4096, 4097, 8191, 8192, 8193, 16383, 16384, 16385 and near 32768
(leave room for output). Decode at concurrent batch sizes 1, 2, 4, 8, 16,
32, 64, 128, 256, 384, 512 as allowed by role max sequences; cross every
actual capture size, and max-batched-token boundary with mixed prompts/decodes.
Include prefix-cache hits (student if enabled), nonzero chunk starts, real
math/code/chat/stem/tools/long prompts, low/medium/high reasoning, sampling
(top-k/top-p and production temperature), and long generations up to 16k tokens.
Teacher MUST exercise POST `/inference/v1/generate` with the exact production
candidate-scoring body (start is the first completion index):

```json
{"model":"teacher", "token_ids":[100,101,102], "sampling_params": {
 "max_tokens":1, "temperature":0.0, "detokenize":false,
 "prompt_logprob_start":0, "prompt_logprob_token_ids":[[101],[102]]}}
```

Use one candidate row per token after start, `prompt_logprob_start=start-1`, on short and long token sequences and mixed scoring batches.
Use the real adapter's request schema (inspect its client); this list describes
coverage, not a substitute JSON API definition. Include teacher prefill chunk
boundaries at its 65536 batched-token limit across multiple requests.

No finite shape list proves arbitrary-shape JIT absence: record the tested
request envelope and run a representative real-OPD replay at 256–512 in flight
(student), 128 (teacher). Stop cleanly, harvest/finalize, restart from a NEW
node-local copy with STRICT_PRECOMPILED=1, repeat the same startup and request
replay. Only then set validation to `restart-and-replay-zero-compile`.
Require no compiler/JIT ERROR events, no new compiled artifact checksums and
healthy endpoint; report launch-to-health duration separately from replay time.
A harvested live cache is an unvalidated fallback, never a zero-miss guarantee.

## Serving

`STUDENT_PRECOMPILED_BUNDLE` / `TEACHER_PRECOMPILED_BUNDLE` select the role root;
`BUNDLE` overrides either (literal `none` requests O-D14 fallback). Stage into
`/tmp/opd-precompiled/<bundle-id>/<role>/gpu<g>` with rsync excluding locks.
Validate the published manifest and local copy before launch. A verified immutable
node seed avoids repeating the NFS scan/copy for all four servers; each GPU copy
is still checked locally. Payload stays
read-only; runtime bookkeeping/locks may require writable sidecars. Strict mode
blocks compiler subprocesses and logs JIT/cache-miss errors; a missing kernel
must fail rather than silently rebuilding. Any limitation is an acceptance gap.

## FlashInfer package survey (0.7.2.post1, CUDA 13, AArch64)

Official release v0.7.2.post1 provides a 4.5 KB `flashinfer-jit-cache` shim,
architecture providers `flashinfer-jit-cache-sm103a` (278,615,146 bytes, cu130)
and `-sm100a` (273,695,410 bytes), plus `flashinfer-cubin` (1,671,118,491 bytes,
py3-none-any). There is no `sm100f` provider asset in this release; use the exact
sm103a provider for GB300 rather than guessing family compatibility.
Sources: https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.2.post1
and https://flashinfer.ai/whl/cu130/flashinfer-jit-cache/.
No serving venv was modified: package/provider installation needs a separately
validated clone, so these bundles harvest existing modules instead.

The opt-in `sitecustomize.py` guard presents the exact version/arch cached_ops
tree as a private AOT source (FlashInfer otherwise re-runs Ninja even on hits).
`FLASHINFER_DISABLE_JIT=1` and `FLASHINFER_NO_DOWNLOAD=1` reject missing modules.
`CUDA_DISABLE_PTX_JIT=1 CUDA_DISABLE_JIT=1` also forbid driver PTX/NVVM fallback
(SASS is required); see [CUDA environment variables](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html).
Triton lowering, CuTeDSL lowering, inductor C++ builds and compiler subprocesses
are guarded; quack lock files and FlashInfer log files are redirected outside the immutable payload.
A continuous log monitor flags compilation/autotuning and kills the serving
process group in strict mode. This is version-specific enforcement, not an OS
sandbox: an uninstrumented in-process compiler remains a validation risk.

Example dedicated worker build (set the actual capture list from production):

```bash
export BUNDLE=none SEQS=384 MAX_LEN=32768 GPU=0 PORT=18100
export WARMUP_CAPTURE_SIZES=$(uv run --no-project python -c \
  'print(",".join(map(str,[1,2,4]+list(range(8,256,8))+list(range(256,513,16))))')
# This is the 1108d default. Replace if 1108e changes the capture config.
export PRECOMPILED_REPLAY_SCRIPT=/path/to/real-opd-replay.sh
bash /snapshot/scripts/opd/precompiled/build.sh /new/private/build student 1108e \
  /snapshot/scripts/opd/serve_student.sh
# Publish only after verification. Restart with the immutable bundle, another
# PRECOMPILED_LOCAL directory, STRICT_PRECOMPILED=1, then repeat the real replay.
```

Build/harvest tools live beside this README under `tools/` in the cluster.
Keep per-pin serving flags/capture sizes with the handoff; finite synthetic
coverage alone must never be called zero-miss acceptance.

5032 baseline, captured from all 36 student and 8 teacher logs: first Python
warning to last timestamp before the first /health 200 is 196–212 seconds
(student) and 567–619 seconds (teacher). These are readiness estimates, not
exact launch-to-health measurements: the original health lines are untimestamped
and Python starts after launch. The updated serving scripts emit explicit UTC
launch/health timestamps and elapsed seconds. Bundle startup duration is
unmeasured until a dedicated GPU is available; graph capture remains necessary.

The first 5032 harvests do not contain separate TVM-FFI/torch_extensions trees;
serving points these variables into immutable xdg subdirectories so they cannot
silently read shared home caches. Dedicated restart validation must establish
whether these extra paths need warming; the build helper stages them from start.
