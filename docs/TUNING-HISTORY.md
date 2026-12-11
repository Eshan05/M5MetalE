# Early MetalEngine experiments

These notes record intermediate builds. The measurements used different prompts, cache lengths, precision and timer boundaries. Statements about the current build in the notes refer to each original experiment. In particular, runtime TensorOps compilation and mixed requests now work, and the early bandwidth probes do not establish a hardware limit. See [current evidence and limitations](../README.md#results-on-the-m5-air).

## Baseline to beat

Ollama's MLX runner on `lfm3-omni` (NVFP4, 2.39 GB): ~87 tok/s decode,
~1187 tok/s prefill, 2.5 GB resident. Details in [bench-baseline.md](../bench-baseline.md).

## Status

- [x] Runtime MSL compilation, pipeline cache, timed dispatch
- [x] `vector_add` and naive `gemv_f32` match CPU references
- [x] NVFP4 weight loading from local Ollama blobs (W4A16, group 16,
      E4M3 block scales, F32 global scale; 153 quantized tensors)
- [x] NVFP4 GEMV reaching the machine's streaming bandwidth
- [x] Full LFM3 text forward on CPU (`lfm3-check`), matching Ollama's
      MLX runner token-for-token (same top-6, logprobs within bf16 noise)
- [x] Full forward on GPU (`--gpu`): Metal kernels for norm/RoPE/GQA
      attention/gate/conv/SwiGLU, NVFP4 GEMV for linears; every layer-level
      stage matches the MLX reference within 1e-3
- [x] Performance: single command buffer per forward, GPU LM head,
      parallel norms, fused post-norm/residual and conv/gate; 15.4 ms/token
      steady state (~65 tok/s) vs Ollama's 87 tok/s
- [x] KV cache and incremental decode (`--session`): per-layer K/V caches,
      rolling conv history, fused norm+RoPE writing cache rows; cached
      decode matches a full recompute to 1.9e-5 on logits of scale 13.3;
      14.8 ms/token (~67 tok/s)
- [x] Decode tuning: GPU argmax, scratch pooling, scalar-constant cache,
      multi-row GEMV, dual w1|w3 GEMV, NVFP4 LM head option; 104.3 tok/s
      with the quantized head (79-81 tok/s with the exact BF16 head)
- [x] Multi-token projections for prefill and shared NVFP4 projections for up to four independent decode rows

### Historical image timings before the vision normalization correction

The earlier "~16x slower" comparison is retired: it mixed different
prompt templates, head precision, session sizes and stage boundaries.

Same 100x61 image bytes, warm:
- Ollama: ~40 ms wall (150 ms cold), 94 logical prompt tokens with 90
  cached, 8.66 ms prompt eval for the uncached suffix, answer "The".
- Ours: 83 tokens (77 image features + 2 markers + 4 raw text ids, no
  chat template yet), 1.9-4.6 ms preprocess, 328-347 ms
  vision+projector, 284-307 ms text prefill + head (NVFP4 head).
  Steady-state sum ~630-660 ms.
- Not yet matched: chat template/ids, context capacity (512 vs 4096),
  original BF16 head. Top-1 differs because the prompts differ.

### Vision tower fully on TensorOps

Every eligible vision projection (rows divisible by 32) now runs through
the TensorOps `matmul2d` kernel with BF16 weights and FP32 output:
- vision + projector at 308 patches: 214.2 -> 45.9 ms (4.7x)
- parity vs the FP32 CPU oracle: max 4.0%, mean 0.12% relative
  (all-BF16 activation casts across 14 layers; the 8x8 MLX check was
  0.14%)

Fresh-request TTFT, single timer around preprocess + vision + text +
first token, interleaved samples, warm weights:

| Image | Patches | Image tokens | TTFT p50 | Spread |
|---|---|---|---|---|
| 100x61 | 308 | 77 | 150.8 ms | 144.9-159.1 |
| 320x200 | 308 | 77 | 150.9 ms | 143.9-180.8 |
| 512x384 | 768 | 192 | ~466 ms | 460.4-469.1 |

Peak memory: 2.29 GB at 77 image tokens, 2.54 GB at 192 (session KV
capacity 512). First token 440 on all three.

The 246 ms internal milestone holds at 77 image tokens, not at 192:
the larger image costs ~220 ms of vision and ~240 ms of text prefill.
Stage budget at 77 tokens: preprocess ~2 + vision ~45 + text ~103.

### BF16 FFN projection: TensorOps vs scalar vs MLX

[308x1024] x [1024x2560], real layer-0 vision w1 weights:
- MPP TensorOps (Metal 4, runtime-compiled): 0.453-0.484 ms,
  ~3400 GFLOP/s. Full parity over all 308x2560 outputs: max 5.72e-6 at
  scale 6.27; zero-padded tail exactly 0. Independently reproduced with
  Accelerate SGEMM: 5.722e-6 at max 15.905.
- Scalar kernel: 4.58 ms (~350 GFLOP/s), 39 dispatches.
- MLX 0.32.5: 1.22 ms (1329 GFLOP/s).
At 1024 tokens: MPP 0.901 ms (5956 GFLOP/s, parity 6.68e-6), scalar
15.47 ms, MLX 2.38 ms.

The TensorOps kernel is ~10x the scalar kernel and ~2.6-2.7x MLX. The
shader needs MTLCompileOptions.languageVersion = .version4_0 and runtime
compilation; no offline `metal` tool is required. Tensor axes are
{X/columns, Y/rows} with stride 1 on X, and the checkpoint's [N,K] B
layout uses the descriptor's RHS transpose.

### NVFP4 prefill projection: staged TensorOps experiment

Real LM w1 (K=2048, N=7680), controlled rerun with MLX packed baselines:
- our scalar NVFP4: M=1 0.072 ms, M=4 0.217, M=83 2.662, M=247 7.591
- MLX packed: M=1 0.264, M=4 0.283, M=83 0.634, M=247 1.084
  (the earlier 0.605 ms M=83 is within run spread)
- Staged NVFP4 -> BF16 expansion -> TensorOps (parity 0.18%, BF16
  weight rounding): M=83 expand 0.576 + 0.316 = 0.891 ms, M=247
  0.529 + 0.641 = 1.170 ms. Competitive at long M, 1.4x off at M=83.
- Fused threadgroup-tile expansion inside the TensorOps kernel: wrong
  (K-chunk accumulation into C did not happen) and slower due to
  barriers. Needs the MPP accumulation semantics confirmed.

### Image -> first text after the TensorOps integration

Vision tower up-projections (w1/w3) now use TensorOps with an RNE
FP32->BF16 activation cast:
- vision+projector: 347 -> 214.5 ms (1.6x)
- preprocess 1.8 ms, text prefill + head 281.4 ms
- warm stage sum ~498 ms; Ollama ~40 ms; the 246 ms target is not met.
- Tower parity vs the FP32 oracle with the BF16 cast: max 1.36%,
  mean 0.033% (the MLX reference tower itself differs from the FP32
  oracle by 1.29% max / 0.03% mean).
- First decoder token still 440, matching the reference decoder.

The text prefill is now the largest stage. Its weights are NVFP4, so
TensorOps cannot consume them directly; staged dequantization into
BF16/FP16 tiles is the candidate, as a separate experiment.

### Blockers

- The scratch cleanup mid-session removed the pinned references and MLX
  venvs. The pinned trees were restored from the Trash; MLX 0.32.5 was
  reinstalled offline from the uv cache into `.venv-ref`.
- No offline Metal compiler (Command Line Tools only). MPP/TensorOps
  headers exist (MPPTensorOpsMatMul2d.h, MTLTensor), but compiling them
  at runtime is untested.
- The original 512px benchmark input is unavailable; the historical
  369 ms figure is kept only as a labeled historical number.
- The mixed-workload memory row (<=2.41 GB) stays pending until a
  matched mixed workload exists.

## Results on this M5 (24 GB)

| Kernel | Time | Effective bandwidth |
|---|---|---|
| streaming r+r+w (ceiling test) | — | 93.9 GB/s |
| `gemv_f32` 4096x4096 | 1.2 ms | 55 GB/s |
| NVFP4 GEMV 7680x2048 (w1, v0) | 0.096 ms | 92.6 GB/s |
| NVFP4 GEMV 7680x2048 (w1, v1 threadgroup) | 0.091 ms | 96.8 GB/s |

Full forward: steady state ~15.4 ms per token before the decode-path work;
now, with the KV cache and incremental decode:

| Decode path | Speed |
|---|---|
| exact BF16 LM head | 79-81 tok/s (12.3-12.6 ms/token) |
| NVFP4 LM head (`--fast-head`) | **104.3 tok/s** (9.59 ms/token), stable across runs |
| Ollama MLX runner (reference) | 87 tok/s |

The 100+ tok/s figure depends on a quantized LM head. The head is a
524 MB BF16 read per token, which alone floors decode at ~70 tok/s;
quantizing it to NVFP4 (our own quantizer, 147 MB) removes that floor.
It is a real accuracy trade: on the test prompt the top-1 token is
unchanged but lower ranks and logprobs shift (e.g. rank 5 swaps).
Without it the engine is exact but slower than Ollama's runner.

Profiling notes (`METAL_PER_LAYER=1`, `METAL_PER_OP=1`):

- Standalone NVFP4 GEMV on w1: 0.074 ms, 119 GB/s (L2-warm).
- RMSNorm was the first bottleneck: one serial thread per row took
  layers from ~1.5-2.2 ms down to ~0.35 ms when parallelized.
- The forward now streams ~820 MB in ~8.2 ms (~100 GB/s effective),
  essentially at this machine's measured streaming ceiling.
- Host overhead per token came from allocating Metal buffers for each
  float constant and scratch buffer; caching them cut ~0.7 ms/token.

Remaining ideas: multi-token GEMV for prefill, concurrent dispatch of
independent projections, and a vectorized GEMV inner loop.

The NVFP4 kernel is at the measured bandwidth ceiling, so further tuning
must raise the ceiling itself (wider loads, less per-element overhead), not
just reshuffle threads.
