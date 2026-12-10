# Baseline: Ollama (MLX runner) on the M5 Air

Measured 2026-12-10. Machine: Apple M5 (Mac17,3), 10-core GPU, Metal 4,
24 GB unified memory, macOS 26.6. Ollama 0.40.19, runner `mlx`.

Model: `lfm3-omni:latest` (2f08f434a41f), NVFP4, 2.39 GB.
Runner details from the Ollama log: architecture
`Lfm3OmniForConditionalGeneration`, MLX 0.32.5, 1174 weight tensors,
model max context 128000 but Ollama's default `num_ctx` is 4096 on this
machine (VRAM-based default from 17.8 GiB available GPU memory).

## Results (temperature 0, seed 42)

| Workload | Decode | Prefill |
|---|---|---|
| short prompt (26 tok), 128 out | 86.7–87.0 tok/s | 558–625 tok/s (cached, noisy) |
| sustained, 512 out | 84.5 tok/s | 552 tok/s |
| long prompt (4212 tok), 16 out | 80.6 tok/s | 1187 tok/s |

Memory: 2.5 GB per `ollama ps`; runner RSS 2261 MB. 100% GPU.
Load time: 0.81 s cold.

## What a custom engine has to beat

- Decode: **~87 tok/s** short prompt, ~85 tok/s sustained.
- Prefill: **~1187 tok/s** at 4k prompt.
- Footprint: ~2.3 GB resident for this model.

Notes: prompt-eval figures for tiny prompts are cache hits, not real
throughput; the 4212-token number is the honest prefill measure.
