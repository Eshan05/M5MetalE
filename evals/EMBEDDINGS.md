# EmbeddingGemma 2 on the M5 MacBook Air

While indexing eight pages, MetalEngine answered a short search query in **12.18 ms**. The same query took **126.20 ms** through the MLX-VLM adapter, **261.57 ms** through Ollama and **180.07 ms** through llama.cpp.

[Use EmbeddingGemma 2](../docs/USAGE.md#embeddings) · [Benchmark guide](README.md#embeddinggemma-2-on-m5) · [Block measurements](embedding-m5.csv)

## Four-engine comparison

Each cell shows the median of ten blocks. Lower is better for latency, memory and energy. The four simultaneous queries are timed as a group.

| Workload | MetalEngine | MLX-VLM | Ollama | llama.cpp |
|---|---:|---:|---:|---:|
| Single query · 14 tokens · ms | 5.69 | 5.85 | 5.84 | 7.88 |
| Code · 163 tokens · ms | 13.31 | 13.17 | 22.83 | 18.88 |
| Document · 502 tokens · ms | 27.35 | 32.29 | 61.31 | 39.27 |
| Eight queries in one request · ms | 11.26 | 12.27 | 38.17 | 25.89 |
| Four simultaneous queries · ms | 9.57 | 22.67 | 18.97 | 18.97 |
| Invoice · ms | 212.34 | 207.29 | 389.95 | 316.35 |
| Screenshot + text · ms | 214.62 | 210.41 | 381.47 | 320.48 |
| Long text · 1,661 tokens · ms | 100.46 | 128.96 | 262.48 | 157.33 |
| Context limit · 8,192 tokens · ms | 1,159.72 | 1,395.26 | 3,349.23 | 1,501.75 |
| Index eight pages · ms | 217.70 | 258.36 | 489.18 | 332.83 |
| Index eight pages with a search · ms | 221.07 | 252.66 | 489.03 | 341.31 |
| Search during indexing · ms | 12.18 | 126.20 | 261.57 | 180.07 |
| Worker peak before 8K · MB | 726.39 | 3,061.24 | 1,670.59 | 686.79 |
| Worker peak through indexing · MB | 1,010.75 | 5,277.52 | 3,758.66 | 1,294.95 |
| Warm workload · J | 17.28 | 20.28 | 39.30 | 32.48 |

### Retrieval accuracy

Each engine ranked its own index by dot product using normalized vectors and raw inputs. These 28 hand-labelled questions measure top-one matches within each category.

| Correct first result | MetalEngine | MLX-VLM | Ollama | llama.cpp |
|---|---:|---:|---:|---:|
| Text | 10/12 | 10/12 | 10/12 | 11/12 |
| Code | 9/12 | 9/12 | 9/12 | 10/12 |
| Image | 3/4 | 3/4 | 3/4 | 3/4 |

### Measurement conditions

- Each block started fresh loopback servers one at a time in rotating and reversed order. Client timings include HTTP and response parsing. Repeated workloads use the median within each block.
- MetalEngine, Ollama 0.40.19 and MLX-VLM 0.8.4 used the same 440M NVFP4 checkpoint. The local MLX-VLM adapter served requests serially and loaded the checkpoint’s per-layer scales. Its concurrency figures depend on that adapter. llama.cpp 1.1.1 used Q8_0 text and F16 vision with four slots and a 280-token image budget.
- The search arrived after 15%, 32%, 47%, 61% or 76% of each engine’s solo indexing time, twice per offset. Each page contained 505 tokens.
- Peak memory is the inference process’s physical footprint high-water mark in decimal MB. Separate HTTP parents are excluded. The warm workload measures whole-machine CPU, GPU and DRAM energy without idle subtraction across three passes of the first five rows, two of each image and one long text.
- These are development measurements. The [current comparison runner](embedding_bench.py) covers MetalEngine and Ollama. The archived four-engine setup used separate adapters.

## Later optimizations

These paired experiments tested newer builds independently. Each table uses ten blocks from its own run.

| Image latency · ms | Original | Fused | MLX-VLM adapter |
|---|---:|---:|---:|
| Invoice | 214.05 | 180.79 | 211.08 |
| Screenshot + text | 214.03 | 181.22 | 216.65 |
| Shapes | 182.86 | 155.05 | 201.43 |
| Shipments | 215.22 | 181.76 | 215.66 |

| HTTP latency · ms | Previous build | Tuned build |
|---|---:|---:|
| Single query | 3.86 | 3.60 |
| Task-prefixed query | 4.30 | 4.02 |
| Varied queries | 4.06 | 3.77 |
| Concurrent queries | 9.22 | 9.22 |
| Batch | 11.13 | 11.11 |
| Code | 12.77 | 12.90 |

The projection test opened a fresh HTTP connection for each request and checked vector and token-count equality against the previous build.

To check the tables, take the median of the ten numeric entries in each timing, memory or energy row of the CSV. Retrieval rows contain one rank per question. Count ranks equal to one.
