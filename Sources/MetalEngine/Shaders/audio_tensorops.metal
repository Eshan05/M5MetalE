#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

template<int M, int N>
inline void compute_projection(device bfloat *input, device bfloat *weights, device float *output,
                             constant uint &inputWidth, constant uint &outputWidth,
                             constant uint &rowTiles, uint tile) {
    int k = int(inputWidth), n = int(outputWidth);
    uint row = tile % rowTiles, column = tile / rowTiles;
    auto a = tensor(input + row * M * k, dextents<int,2>{k,M}, array<int,2>{1,k});
    auto b = tensor(weights + column * N * k, dextents<int,2>{k,N}, array<int,2>{1,k});
    auto c = tensor(output + row * M * n + column * N,
                    dextents<int,2>{N,M}, array<int,2>{1,n});
    constexpr auto descriptor = matmul2d_descriptor(M, N, dynamic_length_v<int>, false, true);
    matmul2d<descriptor, execution_simdgroup> op;
    op.run(a,b,c);
}

template<int M, int N, int Band = 0>
inline void compute_fused_swiglu(device bfloat *input, device bfloat *up, device bfloat *gate,
                               device bfloat *output, constant uint &inputWidth, constant uint &outputWidth,
                               constant uint &rowTiles, uint tile) {
    int k = int(inputWidth), n = int(outputWidth);
    uint row, column;
    if constexpr (Band > 0) {
        // Keep a band of activation rows hot across columns. The last
        // band contains only real tiles, including the padded tail tile.
        uint size = Band * (outputWidth / N);
        uint first = tile / size * Band;
        uint height = min(uint(Band), rowTiles - first);
        row = first + tile % size % height;
        column = tile % size / height;
    } else {
        row = tile % rowTiles;
        column = tile / rowTiles;
    }
    auto a = tensor(input + row * M * k, dextents<int,2>{k,M}, array<int,2>{1,k});
    auto b1 = tensor(up + column * N * k, dextents<int,2>{k,N}, array<int,2>{1,k});
    auto b3 = tensor(gate + column * N * k, dextents<int,2>{k,N}, array<int,2>{1,k});
    constexpr auto descriptor = matmul2d_descriptor(M, N, dynamic_length_v<int>, false, true,
        false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> op;
    auto upTile = op.template get_destination_cooperative_tensor<decltype(a), decltype(b1), float>();
    auto gateTile = op.template get_destination_cooperative_tensor<decltype(a), decltype(b3), float>();
    for (auto it = upTile.begin(); it != upTile.end(); ++it) *it = 0.0f;
    for (auto it = gateTile.begin(); it != gateTile.end(); ++it) *it = 0.0f;
    op.run(a, b1, upTile);
    op.run(a, b3, gateTile);
    auto g = gateTile.begin();
    for (auto it = upTile.begin(); it != upTile.end(); ++it, ++g) {
        const auto index = upTile.get_multidimensional_index(it);
        float x = *it;
        output[(row * M + index[1]) * n + column * N + index[0]] =
            bfloat((x / (1.0f + exp(-x))) * *g);
    }
}

kernel void audio_projection(device bfloat *input, device bfloat *weights, device float *output,
                             constant uint &inputWidth, constant uint &outputWidth,
                             constant uint &rowTiles, uint tile [[threadgroup_position_in_grid]]) {
    compute_projection<32, 32>(input, weights, output, inputWidth, outputWidth, rowTiles, tile);
}

kernel void depth_projection(device bfloat *input, device bfloat *weights, device float *output,
                             constant uint &inputWidth, constant uint &outputWidth,
                             constant uint &rowTiles, uint tile [[threadgroup_position_in_grid]]) {
    compute_projection<16, 16>(input, weights, output, inputWidth, outputWidth, rowTiles, tile);
}

kernel void audio_fused_swiglu(device bfloat *input, device bfloat *up, device bfloat *gate,
                               device bfloat *output, constant uint &inputWidth, constant uint &outputWidth,
                               constant uint &rowTiles, uint tile [[threadgroup_position_in_grid]]) {
    compute_fused_swiglu<32, 32>(input, up, gate, output, inputWidth, outputWidth, rowTiles, tile);
}

kernel void depth_fused_swiglu(device bfloat *input, device bfloat *up, device bfloat *gate,
                               device bfloat *output, constant uint &inputWidth, constant uint &outputWidth,
                               constant uint &rowTiles, uint tile [[threadgroup_position_in_grid]]) {
    compute_fused_swiglu<16, 16>(input, up, gate, output, inputWidth, outputWidth, rowTiles, tile);
}

// M5 vision FFN. Each SIMD group owns a 32x32 tile of both projections.
// Nothing between the two matmuls and the BF16 store goes through device buffers.
kernel void vision_fused_swiglu(device bfloat *input, device bfloat *up, device bfloat *gate,
                                device bfloat *output, constant uint &inputWidth, constant uint &outputWidth,
                                constant uint &rowTiles, uint group [[threadgroup_position_in_grid]],
                                uint laneGroup [[simdgroup_index_in_threadgroup]],
                                uint groups [[simdgroups_per_threadgroup]]) {
    uint tile = group * groups + laneGroup;
    if (tile >= rowTiles * (outputWidth / 32)) return;
    compute_fused_swiglu<32, 32, 32>(input, up, gate, output, inputWidth, outputWidth, rowTiles, tile);
}
