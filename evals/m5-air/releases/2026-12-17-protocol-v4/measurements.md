### Apple M5 · 32K code prompt

Median time for 128 output tokens after 32,585 input tokens. This fixed-length task measures speed. Review quality is ungraded.

| Configuration | Trials | First text | 128 tokens | Peak worker footprint¹ |
|---|---:|---:|---:|---:|
| MetalEngine | 10 | 14.16 s | 15.45 s | 1.63 GB |
| Ollama | 10 | 33.77 s | 35.58 s | 4.05 GB |
| MLX-VLM | 10 | 15.74 s | 17.58 s | 5.04 GB |
| MLX-Q8 | 10 | 20.44 s | 22.27 s | 6.84 GB |
| llama.cpp | 10 | 18.46 s | 20.33 s | 0.65 GB |
| MetalEngine-BF16 | 10 | 14.35 s | 15.98 s | 1.28 GB |
| MLX-head | 10 | 15.79 s | 17.28 s | 5.19 GB |
| MLX-cache | 10 | 20.44 s | 22.63 s | 6.69 GB |

¹ Maximum lifetime footprint across fresh workers, including warmup. See the attached benchmark report for conditions, answer checks and intervals.
