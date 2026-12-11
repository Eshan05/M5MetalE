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
