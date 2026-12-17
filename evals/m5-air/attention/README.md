# Share INT8 keys and values across query heads on the M5 Air

This December 13, 2026 experiment changes a dispatch decision in [LFM3GPU.swift](../../../Sources/MetalEngine/Models/LFM3/Text/LFM3GPU.swift). For 257 through 8,191 visible positions on Apple GPU family 10 with 16 query heads and four INT8 KV heads, each group now evaluates four queries. This uses the existing [grouped shader](../../../Sources/MetalEngine/Shaders/lfm3_gqa.metal). The 8,192+ path already shared all four. The 256-and-under path keeps the original dispatch because too few groups are available to keep the GPU busy in several short cases. The change preserves the tile sizes, accumulation order, cache representation and allocation. Only split attention changes. The long multi-token TensorOps prefill path is separate.

## GPU checks

[CheckGrouped.swift](CheckGrouped.swift) checks grouped decode at dispatch boundaries before the final reduction. [CheckPrefill.swift](CheckPrefill.swift) exercises causal and sliding masks, partial tiles, vision attention, convolution history and packed projections. [Run the M5 suite](../../benchmarks/) to check the current sources.

## Final two layers during prefill

LFM3 Omni ends in full attention and a seven-tap convolution. For INT8 prefill chunks of at least 96 rows on the M5, the attention layer writes keys and values for the entire prompt. Only its last 32 rows need to run the complete layer and convolution. Earlier chunks can skip the convolution when seven or more tokens remain. The scheduler still advances the session only after a complete chunk.

[CheckTail.swift](CheckTail.swift) compares the optimized path with the full computation under per-operation profiling. It checks prompt logits, live cache bytes, convolution history and follow-up logits. It also resumes paused HTTP admission across layer boundaries and tests media features that straddle two chunks. The full M5 suite runs this check against the local checkpoint.

## Earlier grouped prefill answer checks

The [recorded comparisons](https://github.com/Eshan05/M5MetalE/blob/eb0c53edf0f61e1a2d8d8483ee9f6098ce8ba600/evals/m5-air/attention/README.md#earlier-grouped-prefill-answer-checks) explain how the development controls were selected. The [long-context suite](../../long-context/) scores generated answers independently of kernel parity.
