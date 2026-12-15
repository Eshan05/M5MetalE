# Vision projection scheduling on M5

Each SIMD group computes the same 32 × 64 output tile as before. The original order visits every row tile in a column before advancing to the next column. For 8,160 patches and 1,024 BF16 features, that sweeps about 16 MiB of activations per column. The new order revisits at most 32 row tiles (2 MiB of activations at that width) across the output columns before advancing. These sizes describe the input region, not measured DRAM traffic.

The last band has as many groups as its actual height times the number of columns. Dividing its local group index by that height gives the column and the remainder gives the row. An image with at most 1,024 patches keeps the original order. No extra padding or buffers are required.

[CheckBands.swift](CheckBands.swift) checks the production projection against a reference calculation. The [M5 suite](../../benchmarks/) runs it alongside [CheckFFN.swift](CheckFFN.swift).

## Fused vision feed-forward layer

The M5 path packs the residual and RMS-normalized activation in one pass. Each of 128 lanes holds eight FP32 values across the reduction. Two TensorOps projections then share a 32 × 32 output tile per SIMD group. The kernel traverses bands of 32 row tiles. A grid with fewer than 16 row tiles and an odd tile count uses eight SIMD groups per threadgroup. Other grids use sixteen. This changes only the dispatch shape. The checkpoint's BF16 weights stay file-backed when alignment permits. The generic path remains available on unsupported hardware.

The fused SwiGLU step replaces two full FP32 output writes and two reads with local accumulator access. At 8,192 rows and 2,560 intermediate channels those four operations describe 320 MiB of logical buffer traffic per layer. Physical DRAM traffic depends on caching and compiler spills.

## Vision encoder memory reuse

On the M5, a single pass normalizes the operator input and packs BF16 values for the convolution or attention projections. It keeps the FP32 reduction order and zeros the padded rows. The 64-channel attention path normalizes queries and keys and applies the two-dimensional rotary embedding in place. Each lane owns both members of one rotated pair. Two independent 32-lane sums preserve the original reduction order.

The serial encoder reserves the persistent residual first. It reuses the patch projection buffers for layer scratch. Once an operator has consumed its inputs, its output projection reuses the first two scratch slots. The merged convolution or attention result stays live in a later slot. Changing encoder concurrency would require revisiting those lifetimes.

The [multimodal checks](../../multimodal/verify.swift) compare against an independent MLX fixture and revisit the same pixels after growing and shrinking the grid.
