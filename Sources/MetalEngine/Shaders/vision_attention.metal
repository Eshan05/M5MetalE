#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void vision_pad_half(device const float *input [[buffer(0)]],
                            device half *output [[buffer(1)]],
                            constant uint &count [[buffer(2)]],
                            uint i [[thread_position_in_grid]]) {
    output[i] = i < count ? half(input[i]) : half(0);
}

#ifndef VISION_QK_SCALE
#define VISION_QK_SCALE 0.125f
#endif

// Full bidirectional attention. The score and probability tiles live in
// threadgroup memory. Each query retains only its running softmax and value sum.
kernel void vision_online_attention(device half *queries [[buffer(0)]],
                                    device half *keys [[buffer(1)]],
                                    device half *values [[buffer(2)]],
                                    device float *output [[buffer(3)]],
                                    constant uint &tokens [[buffer(4)]],
                                    constant uint &heads [[buffer(5)]],
                                    constant uint &kvHeads [[buffer(6)]],
                                    uint group [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    constexpr int M = 16, B = 64, D = 64;
    // Adjacent groups for a head walk the same K/V tiles.
    const uint blocks = (tokens + M - 1) / M;
    const uint firstQuery = (group % blocks) * M;
    const uint head = group / blocks;
    const uint kvHead = head / (heads / kvHeads);
    const uint queryStride = heads * D, kvStride = kvHeads * D;
    constexpr auto qkDescriptor = matmul2d_descriptor(M, B, D, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto pvDescriptor = matmul2d_descriptor(M, D, B, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qkDescriptor, execution_simdgroup> qk;
    matmul2d<pvDescriptor, execution_simdgroup> pv;

    threadgroup half probabilities[M][B];
    threadgroup float scoreRows[B][M];
    threadgroup float maxima[M], denominators[M], rescales[M];
    auto p = tensor(&probabilities[0][0], dextents<int, 2>{B, M}, array<int, 2>{1, B});
    auto q = tensor(queries + firstQuery * queryStride + head * D,
                    dextents<int, 2>{D, M}, array<int, 2>{1, int(queryStride)});
    auto valuesTile = tensor(values + kvHead * D, dextents<int, 2>{D, B}, array<int, 2>{1, int(kvStride)});
    auto numerator = pv.get_destination_cooperative_tensor<decltype(p), decltype(valuesTile), float>();
    for (auto it = numerator.begin(); it != numerator.end(); ++it) *it = 0.0f;
    // Apple10 currently distributes each row over lanes that differ by
    // bits 0 and 3. Verify both result layouts before using lane shuffles.
    // The threadgroup path below works for any cooperative tensor layout.
    const uint rowClass = ((lane >> 1) & 3) | ((lane >> 2) & 4);
    bool matches = true;
    auto probe = qk.get_destination_cooperative_tensor<decltype(q), decltype(valuesTile), float>();
    for (auto it = probe.begin(); it != probe.end(); ++it)
        matches &= (uint(probe.get_multidimensional_index(it)[1]) & 7) == rowClass;
    for (auto it = numerator.begin(); it != numerator.end(); ++it)
        matches &= (uint(numerator.get_multidimensional_index(it)[1]) & 7) == rowClass;
    if (simd_all(matches)) {
        float2 maxima(-INFINITY), totals(0.0f);
        for (uint base = 0; base < tokens; base += B) {
            auto k = tensor(keys + base * kvStride + kvHead * D,
                            dextents<int, 2>{D, B}, array<int, 2>{1, int(kvStride)});
            auto scores = qk.get_destination_cooperative_tensor<decltype(q), decltype(k), float>();
            for (auto it = scores.begin(); it != scores.end(); ++it) *it = 0.0f;
            qk.run(q, k, scores);

            float2 next = maxima;
            // Only the final, partial tile needs a mask. Keep the same
            // FP32 reduction order and exclude padded keys from the softmax.
            if (base + B <= tokens) {
                for (auto it = scores.begin(); it != scores.end(); ++it) {
                    const uint r = uint(scores.get_multidimensional_index(it)[1]) >> 3;
                    *it *= VISION_QK_SCALE;
                    next[r] = max(next[r], *it);
                }
            } else {
                for (auto it = scores.begin(); it != scores.end(); ++it) {
                    const auto i = scores.get_multidimensional_index(it);
                    const uint r = uint(i[1]) >> 3;
                    *it = base + uint(i[0]) < tokens ? *it * VISION_QK_SCALE : -INFINITY;
                    next[r] = max(next[r], *it);
                }
            }
            next = max(next, simd_shuffle_xor(next, 1));
            next = max(next, simd_shuffle_xor(next, 8));
            const float2 previous = exp(maxima - next);
            float2 denominator(0);
            for (auto it = scores.begin(); it != scores.end(); ++it) {
                const auto i = scores.get_multidimensional_index(it);
                const uint r = uint(i[1]) >> 3;
                const float weight = exp(*it - next[r]);
                probabilities[i[1]][i[0]] = half(weight);
                denominator[r] += weight;
            }
            denominator += simd_shuffle_xor(denominator, 1);
            denominator += simd_shuffle_xor(denominator, 8);
            totals = totals * previous + denominator;
            maxima = next;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (auto it = numerator.begin(); it != numerator.end(); ++it) {
                const auto i = numerator.get_multidimensional_index(it);
                *it *= previous[uint(i[1]) >> 3];
            }
            valuesTile = tensor(values + base * kvStride + kvHead * D,
                                dextents<int, 2>{D, B}, array<int, 2>{1, int(kvStride)});
            pv.run(p, valuesTile, numerator);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (auto it = numerator.begin(); it != numerator.end(); ++it) {
            const auto i = numerator.get_multidimensional_index(it);
            const uint row = firstQuery + uint(i[1]);
            if (row < tokens) {
                output[row * queryStride + head * D + uint(i[0])] = *it / totals[uint(i[1]) >> 3];
            }
        }
        return;
    }
    if (lane < M) {
        maxima[lane] = -INFINITY;
        denominators[lane] = 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint base = 0; base < tokens; base += B) {
        auto k = tensor(keys + base * kvStride + kvHead * D,
                        dextents<int, 2>{D, B}, array<int, 2>{1, int(kvStride)});
        auto scores = qk.get_destination_cooperative_tensor<decltype(q), decltype(k), float>();
        for (auto it = scores.begin(); it != scores.end(); ++it) *it = 0.0f;
        qk.run(q, k, scores);
        for (auto it = scores.begin(); it != scores.end(); ++it) {
            const auto i = scores.get_multidimensional_index(it);
            scoreRows[i[0]][i[1]] = base + uint(i[0]) < tokens ? *it * VISION_QK_SCALE : -INFINITY;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint row = lane % M;
        const uint parity = lane / M;
        float maximum = maxima[row];
        for (uint col = parity; col < B; col += 2) maximum = max(maximum, scoreRows[col][row]);
        maximum = max(maximum, simd_shuffle_xor(maximum, M));
        const float previous = exp(maxima[row] - maximum);
        float denominator = 0.0f;
        for (uint col = parity; col < B; col += 2) {
            const float weight = exp(scoreRows[col][row] - maximum);
            probabilities[row][col] = half(weight);
            denominator += weight;
        }
        const float rowTotal = denominator + simd_shuffle_xor(denominator, M);
        if (lane < M) {
            rescales[row] = previous;
            denominators[row] = denominators[row] * previous + rowTotal;
            maxima[row] = maximum;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (auto it = numerator.begin(); it != numerator.end(); ++it) {
            const auto i = numerator.get_multidimensional_index(it);
            *it *= rescales[i[1]];
        }
        valuesTile = tensor(values + base * kvStride + kvHead * D,
                            dextents<int, 2>{D, B}, array<int, 2>{1, int(kvStride)});
        pv.run(p, valuesTile, numerator);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (auto it = numerator.begin(); it != numerator.end(); ++it) {
        const auto i = numerator.get_multidimensional_index(it);
        const uint row = firstQuery + uint(i[1]);
        if (row < tokens) {
            output[row * queryStride + head * D + uint(i[0])] = *it / denominators[i[1]];
        }
    }
}
