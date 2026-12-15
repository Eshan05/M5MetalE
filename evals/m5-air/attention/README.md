# Share INT8 keys and values across query heads on the M5 Air

This December 13, 2026 experiment changes a dispatch decision in [LFM3GPU.swift](../../../Sources/MetalEngine/Models/LFM3/Text/LFM3GPU.swift). For 257 through 8,191 visible positions on Apple GPU family 10 with 16 query heads and four INT8 KV heads, each group now evaluates four queries. This uses the existing [grouped shader](../../../Sources/MetalEngine/Shaders/lfm3_gqa.metal). The 8,192+ path already shared all four. The 256-and-under path keeps the original dispatch because too few groups are available to keep the GPU busy in several short cases. The change preserves the tile sizes, accumulation order, cache representation and allocation. Only split attention changes. The long multi-token TensorOps prefill path is separate.

## GPU checks

[CheckGrouped.swift](CheckGrouped.swift) checks grouped decode at dispatch boundaries before the final reduction. [CheckPrefill.swift](CheckPrefill.swift) exercises causal and sliding masks, partial tiles, vision attention, convolution history and packed projections. [Run the M5 suite](../../benchmarks/) to check the current sources.

## Earlier grouped prefill answer checks

The [recorded comparisons](https://github.com/Eshan05/M5MetalE/blob/eb0c53edf0f61e1a2d8d8483ee9f6098ce8ba600/evals/m5-air/attention/README.md#earlier-grouped-prefill-answer-checks) explain how the development controls were selected. The [long-context suite](../../long-context/) scores generated answers independently of kernel parity.
