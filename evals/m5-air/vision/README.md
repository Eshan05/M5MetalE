# Vision projection scheduling on M5

Each SIMD group computes the same 32 × 64 output tile as before. The original order visits every row tile in a column before advancing to the next column. For 8,160 patches and 1,024 BF16 features, that sweeps about 16 MiB of activations per column. The new order revisits at most 32 row tiles (2 MiB of activations at that width) across the output columns before advancing. These sizes describe the input region, not measured DRAM traffic.

The last band has as many groups as its actual height times the number of columns. Dividing its local group index by that height gives the column and the remainder gives the row. An image with at most 1,024 patches keeps the original order. No extra padding or buffers are required.

## Check a change

Run from the repository root on a Mac with Metal 4 TensorOps. The reference is the verified historical vision projection. Only the test executable and reconstructed sources go into the temporary directory.

```sh
out=$(mktemp -d "$HOME/Dump/Scratch/vision-bands.XXXXXXXX")
python3 -B evals/m5-air/historical/restore.py media "$out/reference"
swiftc -O evals/m5-air/vision/CheckBands.swift -o "$out/check"
"$out/check" "$out/reference/Sources/MetalEngine/VisionGPU.swift" \
  Sources/MetalEngine/Models/LFM3/Vision/VisionGPU.swift > "$out/timings.csv"
```

[CheckBands.swift](CheckBands.swift) compiles the embedded projection source from each file. No checkpoint is required. It fills the output buffers with distinct sentinels and requires identical FP32 bytes for every element, including around the first two band boundaries. It then alternates dispatch order for six measured pairs per shape. The CSV reports command buffer GPU time in milliseconds. This isolates projection cost. Use the [media comparison](../historical/README.md) for complete responses and answer checks.

## Fused vision feed-forward layer

The M5 path packs the residual and RMS-normalized activation in one pass. Each of 128 lanes holds eight FP32 values across the reduction. Two TensorOps projections then share a 32 × 32 output tile per SIMD group. The kernel traverses bands of 32 row tiles. A grid with fewer than 16 row tiles and an odd tile count uses eight SIMD groups per threadgroup. Other grids use sixteen. This changes only the dispatch shape. The checkpoint's BF16 weights stay file-backed when alignment permits. The generic path remains available on unsupported hardware.

The fused SwiGLU step replaces two full FP32 output writes and two reads with local accumulator access. At 8,192 rows and 2,560 intermediate channels those four operations describe 320 MiB of logical buffer traffic per layer. Physical DRAM traffic depends on caching and compiler spills.

Run the [projection experiment](CheckFFN.swift) from the repository root. It requires Metal 4 on an M5 and no model download.

~~~sh
out=$(mktemp -d "$HOME/Dump/Scratch/vision-ffn.XXXXXXXX")
swiftc -O evals/m5-air/vision/CheckFFN.swift -o "$out/check"
"$out/check" > "$out/paired.csv"
"$out/check" --sweep > "$out/sweep.csv"
~~~

The default run compares both the eight-group and sixteen-group schedules at the same row counts, including the 480, 512 and 544 row dispatch boundary. It checks every BF16 output byte against two unmodified projections and the standalone activation. Round zero warms the pipelines. Use the median GPU time per invocation for rounds 1–10. The sweep varies tile height and width, SIMD groups per threadgroup and row-band height. The CSV tags encode projection pair (`p`) or fused (`f`), tile size, SIMD group count (`g`) and band height (`b`). The pipeline limit is a maximum thread count. It does not measure register occupancy. This experiment excludes normalization, weight loading, preprocessing and text decoding.

## Vision encoder memory reuse

On the M5, a single pass normalizes the operator input and packs BF16 values for the convolution or attention projections. It keeps the FP32 reduction order and zeros the padded rows. The 64-channel attention path normalizes queries and keys and applies the two-dimensional rotary embedding in place. Each lane owns both members of one rotated pair. Two independent 32-lane sums preserve the original reduction order.

The serial encoder reserves the persistent residual first. It reuses the patch projection buffers for layer scratch. Once an operator has consumed its inputs, its output projection reuses the first two scratch slots. The merged convolution or attention result stays live in a later slot. Changing encoder concurrency would require revisiting those lifetimes.

The [multimodal checks](../../multimodal/verify.swift) compare against an independent MLX fixture and revisit the same pixels after growing and shrinking the grid. Run them from the repository root with a new output path.

~~~sh
zsh evals/multimodal/run.zsh "$HOME/Dump/Scratch/vision-check-$$"
~~~
