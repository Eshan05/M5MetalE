# Continuous HTTP batching on the M5 Air

The [loopback API](../../../docs/USAGE.md#continuous-http-batching) serves four simultaneous requests with a single language model. Each row owns its attention and convolution state. A free slot can start a queued request while the remaining replies continue. A separate encoder context prepares images, movies and audio. Document verification, digit OCR and speech synthesis have one additional on-demand process slot.

## Four simultaneous clients

[Release bundle test](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/second-pass/http/packaged.jsonl) on the 24 GB M5 Air with the NVFP4 head and INT8 full-attention cache. A barrier releases four different prompts together. Each requests 96 tokens. The client timestamps visible content, includes prompt processing and drains every SSE response. Both modes produced the same four content hashes and token counts.

| One warm burst | Serial | Continuous |
|---|---:|---:|
| Total generated tokens / elapsed second | 111.35 | 325.99 |
| Time until all clients saw content | 2,614 ms | 148 ms |
| Worst client p95 gap | 9.68 ms | 11.10 ms |
| Longest gap between visible chunks | 9.89 ms | 39.33 ms |

The burst rate includes admission and partially filled batches. Client timings include socket handling. This single comparison measures two MetalEngine modes with the same output limits. The serial worker supports cached prefixes. The continuous worker starts every request independently.

## Late arrival

The [isolated comparison](admission.jsonl) changes only the scheduler's admission policy. A second client sends 4,608 repeated words and a short question after the first client receives content. The first stream has a 128-token limit. Each arm gets two blocks, each with an excluded warmup and two measured pairs. Order is whole, adaptive, adaptive, whole. The reported statistics are medians over four pairs per arm. All 12 pairs including warmups had matching content hashes and generated counts.

| Client measurement | Entire prompt in one step | Adaptive |
|---|---:|---:|
| Longest active-stream gap | 1,368.78 ms | 90.82 ms |
| Active-stream p95 gap | 9.02 ms | 87.45 ms |
| Time to incoming client's first content | 1,377.65 ms | 1,602.38 ms |
| Active request completion | 2,524.76 ms | 2,594.42 ms |

The active stream trades a single long pause for a series of shorter pauses. The worst gap fell by 93.4%, while the incoming reply started about 225 ms later. The p95 column captures the increased frequency of stalls. Whole admission can hide its single large stall below the top five percent cutoff.

[Orca](https://www.usenix.org/conference/osdi22/presentation/yu) describes scheduling at iteration boundaries. [Sarathi-Serve](https://arxiv.org/abs/2403.02310) and [vLLM's chunked prefill guide](https://docs.vllm.ai/en/latest/configuration/optimization/#chunked-prefill) motivate budgeting prompt work around ongoing decode. The [earlier M5 experiment](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/m5-air/experiments/admission.csv) tested 256 and 512 tokens. The [scheduler](../../../Sources/MetalEngine/Scheduling/ContinuousBatch.swift) decodes first and rotates partial prompts in slices of up to 512 tokens. While replies are active, slices larger than 256 tokens yield after each group of eight layers. Only the active slice’s hidden rows survive the yield alongside that request’s cache. The prompt position advances after all 24 layers finish. Intermediate slices skip the final projection. Encoder preparation, tokenization and GPU contention can still add delay. The slice limit is a work budget, never a latency guarantee.

## Checks and replay

From the checkout root with the local model installed, run the following commands.

```sh
swift build -c release --product lfm3-check
python3 -B evals/m5-air/http/verify.py
python3 -B evals/m5-air/http/admission.py
```

[verify.py](verify.py) tests bearer and browser-origin checks, invalid media, a concurrent image and text request, both video modes, a spoken image question, transcription and digital silence, WAV generation, documents, digit OCR, cancellation during prefill and decode, queue refill and drain. The speech check verifies WAV framing and duration. It makes no perceptual quality claim. The two-still variant answered Red instead of Blue on a rephrased end-color question, also reproduced through the standalone media worker. The native video path returned Blue on that clip. Both answers are tracked separately from timing.

A [second run with queue pressure](pressure.jsonl) filled four seats and all 16 waiting positions, checked HTTP 429 for the next client, cancelled a queued request, and verified that a short prompt finished during two long prefills. It also checked speech alongside text and media streaming. The final status reported zero remaining jobs.

The M5 check runs against the unpacked release bundle. Smoke and full snapshots track the two HTTP modes. Full runs additionally rebuild a temporary whole-prompt control with [admission.py](admission.py). Offline checks exercise overload, backpressure, cancellation and worker failure without model weights.
