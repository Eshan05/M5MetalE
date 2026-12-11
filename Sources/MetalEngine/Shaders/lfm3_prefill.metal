#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// One SIMD group handles consecutive queries for one head. A sliding window
// limits visible keys, and each row rescales its value sum as its maximum grows.
kernel void attention_prefill(device half *q [[buffer(0)]],
                              device half *keys [[buffer(1)]],
                              device half *values [[buffer(2)]],
                              device const float *gate [[buffer(3)]],
                              device float *output [[buffer(4)]],
                              constant uint &tokens [[buffer(5)]],
                              constant uint &start [[buffer(6)]],
                              constant uint &heads [[buffer(7)]],
                              constant uint &kvHeads [[buffer(8)]],
                              constant uint &window [[buffer(9)]],
                              uint gid [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    constexpr int M = 16, B = 64, D = 128;
    const uint qBegin = (gid / heads) * M;
    const uint head = gid % heads;
    const uint kv = head / (heads / kvHeads);
    const uint qStride = heads * D;
    const uint kvStride = kvHeads * D;
    const uint limit = start + min(qBegin + M, tokens);
    const uint front = start + qBegin + 1;
    const uint firstTile = window != 0 && front > window ? (front - window) / B * B : 0;
    constexpr float scale = 0.08838834764831844f;
    constexpr auto descriptorQK = matmul2d_descriptor(M, B, D, false, true, false,
                                                      matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto descriptorPV = matmul2d_descriptor(M, D, B, false, false, false,
                                                      matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptorQK, execution_simdgroup> qk;
    matmul2d<descriptorPV, execution_simdgroup> pv;
    threadgroup half probabilities[M][B];
    threadgroup float scoreRows[B][M];
    threadgroup float maxima[M], sums[M], rescales[M];
    auto p = tensor(&probabilities[0][0], dextents<int, 2>{B, M}, array<int, 2>{1, B});
    auto qTile = tensor(q + qBegin * qStride + head * D,
                        dextents<int, 2>{D, M}, array<int, 2>{1, int(qStride)});
    auto vTile = tensor(values + kv * D, dextents<int, 2>{D, B}, array<int, 2>{1, int(kvStride)});
    auto acc = pv.get_destination_cooperative_tensor<decltype(p), decltype(vTile), float>();
    for (auto it = acc.begin(); it != acc.end(); ++it) *it = 0.0f;
    if (lane < M) {
        maxima[lane] = -INFINITY;
        sums[lane] = 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint base = firstTile; base < limit; base += B) {
        auto kTile = tensor(keys + base * kvStride + kv * D,
                            dextents<int, 2>{D, B}, array<int, 2>{1, int(kvStride)});
        auto scores = qk.get_destination_cooperative_tensor<decltype(qTile), decltype(kTile), float>();
        for (auto it = scores.begin(); it != scores.end(); ++it) *it = 0.0f;
        qk.run(qTile, kTile, scores);
        for (auto it = scores.begin(); it != scores.end(); ++it) {
            const auto coordinate = scores.get_multidimensional_index(it);
            const uint queryPosition = start + min(qBegin + uint(coordinate[1]), tokens - 1);
            const uint keyPosition = base + uint(coordinate[0]);
            const bool visible = keyPosition <= queryPosition
                && (window == 0 || queryPosition - keyPosition < window);
            scoreRows[coordinate[0]][coordinate[1]] = visible ? *it * scale : -INFINITY;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint row = lane % M;
        const uint part = lane / M;
        float next = maxima[row];
        for (uint key = part; key < B; key += 2) next = max(next, scoreRows[key][row]);
        next = max(next, simd_shuffle_xor(next, M));
        const bool hasValue = next != -INFINITY;
        const float previous = hasValue ? exp(maxima[row] - next) : 1.0f;
        float sum = 0.0f;
        for (uint key = part; key < B; key += 2) {
            const float weight = hasValue ? exp(scoreRows[key][row] - next) : 0.0f;
            probabilities[row][key] = half(weight);
            sum += weight;
        }
        const float total = sum + simd_shuffle_xor(sum, M);
        if (lane < M) {
            rescales[row] = previous;
            maxima[row] = next;
            sums[row] = sums[row] * previous + total;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (auto it = acc.begin(); it != acc.end(); ++it) {
            const auto coordinate = acc.get_multidimensional_index(it);
            *it *= rescales[coordinate[1]];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto v = tensor(values + base * kvStride + kv * D,
                        dextents<int, 2>{D, B}, array<int, 2>{1, int(kvStride)});
        pv.run(p, v, acc);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (auto it = acc.begin(); it != acc.end(); ++it) {
        const auto coordinate = acc.get_multidimensional_index(it);
        const uint row = qBegin + coordinate[1];
        if (row < tokens) {
            const float sigmoid = 1.0f / (1.0f + exp(-gate[row * heads + head]));
            output[row * qStride + head * D + coordinate[0]] = *it * sigmoid / sums[coordinate[1]];
        }
    }
}
