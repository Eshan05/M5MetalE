# Optimization log: what actually mattered

Measured on the M5 Air (10-core GPU, 24 GB), `lfm3-omni` at NVFP4,
decode loop through `lfm3-check ... --gpu --session`. Ordered by
measured impact, not by when it was done.

| # | Change | Measured effect | Evidence |
|---|---|---|---|
| 1 | Batch the whole forward into one command buffer | 810 ms -> 44.6 ms per token | `gpu ms` before/after |
| 2 | Parallel RMSNorm (threadgroup per row instead of one serial thread) | layers 1.5-2.2 ms -> 0.35 ms | `METAL_PER_LAYER=1` |
| 3 | KV cache + incremental decode | decode cost flat in context; validated to 1.9e-5 vs full recompute | `--session` diff |
| 4 | NVFP4 LM head (`--fast-head`) | 12.3 -> 9.59 ms/token (81 -> 104 tok/s) | 5 consecutive runs |
| 5 | Host allocation fixes (cache float-constant buffers, pool scratch) | ~0.7 ms/token | wall - gpu split |
| 6 | GPU argmax + LM head inside the forward batch | ~1.5 ms/token | wall - gpu split |
| 7 | Multi-row GEMV (4 rows per threadgroup) | no measurable change | 15.6 -> 15.3 ms, within noise |
| 8 | Merged w1\|w3 dual GEMV | no measurable change | within noise |

## Cross-check across prompts

Same engine, six prompts, 16 decode steps each (`--session`):

| Prompt | Tokens | Exact head | `--fast-head` | Prefill (fast) |
|---|---|---|---|---|
| "The" | 1 | 79.6 tok/s | 101.0 tok/s | 18.9 ms |
| France sentence | 5 | 79.7 | 100.6 | 45.9 ms |
| Math proof | 17 | 79.5 | 101.3 | 126 ms |
| Hindi sentence | 28 | 79.6 | 102.1 | 200 ms |
| Code (quicksort) | 62 | 79.0 | 102.0 | 433 ms |
| Long prose | 247 | 76.1 | 93.9 | 1693 ms |

What holds: the exact head is flat at ~79-80 tok/s across all prompts,
and the NVFP4 head buys ~1.27x everywhere. What does not: 100+ tok/s is
short-context; at 265 tokens decode drops to 94 because the attention
kernel is still O(context) per token. Prefill is also slow
(~146 tok/s) because the GEMV runs once per prompt token instead of
once per layer.

Not covered: the engine implements the text decoder only, so image,
audio and video inputs cannot be run through it at all, even though the
model accepts them in Ollama.

## Memory (text path)

Measured with `ru_maxrss` (peak) and `resident_size` (current) probes in
`lfm3-check`:

| Mode | Steady RSS | Peak | Decode |
|---|---|---|---|
| Old path (host + GPU copies) | 4440 MB | 4440 MB | - |
| Host weights released after upload | 3880 MB | 4440 MB | - |
| Lean load, exact head | **1377 MB** | **1897 MB** | 80 tok/s |
| Lean load, NVFP4 head | **1738 MB** | **2258 MB** | 98-102 tok/s |
| Ollama baseline (given) | - | 3450 MB | 84.8 tok/s |

The lean path (`--lean`) streams each tensor from its memory-mapped blob
straight into its Metal buffer and keeps no host copy of any weight; the
CPU oracle is unavailable in that mode. The 2.41 GB target is met at
peak (2.26 GB) with 1.74 GB steady.

Caveat: freed host memory does not all return to the OS (releasing the
layers returned 552 MB, releasing the 524 MB embedding returned 8 MB),
which is why the old path stayed at 3.88 GB even after the release.
Avoiding the allocation, not freeing it, is what worked.

## Open questions (unresolved)

- Multi-token GEMV (`gemv_nvfp4_mt`) is implemented and numerically
  correct, but its speedup is unproven: 5-token prefill went 46 -> 39 ms
  while 247-token prefill went 1693 -> 1879 ms, and decode measured
  9.6 -> 22-25 ms in the same stretch. The machine itself looked ~20%
  slower (w1 GEMV 76 -> 92 us, streaming 94 -> 91 GB/s), `pmset -g therm`
  reports no thermal warning, and decode partly recovered after idling.
  Re-benchmark on a fresh machine state before deciding to keep it.
- There is no git history for this scratch project, so an A/B against
  the previous kernel set means re-editing code by hand. Worth
  `git init` before the next optimization round.

## Caveats

- Rows 7-8 were reasonable ideas that did not move the needle: the
  forward was already near the machine's streaming bandwidth
  (~100 GB/s effective vs ~94 GB/s measured ceiling).
- Row 4 is a real accuracy trade: the head is 524 MB of BF16 read per
  token, which alone floors decode at ~70 tok/s. NVFP4 makes it 147 MB.
  Top-1 is unchanged on the test prompts, but lower ranks and logprobs
  shift.
- Exact BF16 head: 79-81 tok/s. With `--fast-head`: 100-104 tok/s at
  short context (94 at 265 tokens). Ollama's MLX runner: 87 tok/s.
- Web lookup for prior art was unavailable (search returned HTTP 402);
  the MLX/Ollama conventions were checked against locally installed
  MLX 0.32.5 sources instead.
