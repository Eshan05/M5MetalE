#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// One SIMD group handles consecutive queries for one head. A sliding window
// limits visible keys, and each row rescales its value sum as its maximum grows.
template <bool Banded>
inline void prefill_tiles(
    device half *q, device half *keys, device half *values,
    device const float *gate, device float *output, uint tokens, uint start,
    uint heads, uint kvHeads, uint window, uint group, uint simd, uint lane,
    threadgroup float *scoreStorage, threadgroup half *probabilityStorage,
    device float2 *state, uint origin, uint band
) {
    constexpr int M = 16, B = 64, D = 128;
    const uint blocks = (tokens + M - 1) / M;
    // Four SIMD groups share a KV head on LFM3 Omni. Consecutive groups
    // walk its query blocks before advancing to the next set of heads.
    const uint qBegin = (group % blocks) * M;
    const uint head = (group / blocks) * 4 + simd;
    if (head >= heads) return;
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
    auto probabilities = (threadgroup half (*)[B])(probabilityStorage + simd * M * B);
    auto scoreRows = (threadgroup float (*)[M])(scoreStorage + simd * M * B);
    // Two lanes own each row. Both keep the same running state and
    // broadcast it to the tensor lanes without a shared-memory round trip.
    float maximum = -INFINITY, denominator = 0.0f;
    auto p = tensor(&probabilities[0][0], dextents<int, 2>{B, M}, array<int, 2>{1, B});
    auto qTile = tensor(q + qBegin * qStride + head * D,
                        dextents<int, 2>{D, M}, array<int, 2>{1, int(qStride)});
    auto vTile = tensor(values + kv * D, dextents<int, 2>{D, B}, array<int, 2>{1, int(kvStride)});
    auto acc = pv.get_destination_cooperative_tensor<decltype(p), decltype(vTile), float>();
    for (auto it = acc.begin(); it != acc.end(); ++it) *it = 0.0f;
    // Between bands, output holds the unnormalized FP32 numerator. The two
    // lanes of a row reload the same running maximum and denominator.
    const uint stateIndex = (qBegin + lane % M) * heads + head;
    if (Banded && origin != 0) {
        float2 carry = state[stateIndex];
        maximum = carry.x;
        denominator = carry.y;
        for (auto it = acc.begin(); it != acc.end(); ++it) {
            const auto i = acc.get_multidimensional_index(it);
            if (qBegin + i[1] < tokens)
                *it = output[(qBegin + i[1]) * qStride + head * D + i[0]];
        }
    }
    const uint end = Banded ? min(limit, origin + band) : limit;
    for (uint base = Banded ? origin : firstTile; base < end; base += B) {
        auto kTile = tensor(keys + (base - origin) * kvStride + kv * D,
                            dextents<int, 2>{D, B}, array<int, 2>{1, int(kvStride)});
        auto scores = qk.get_destination_cooperative_tensor<decltype(qTile), decltype(kTile), float>();
        for (auto it = scores.begin(); it != scores.end(); ++it) *it = 0.0f;
        qk.run(qTile, kTile, scores);
        // The last key must precede even the first query, and the first
        // key must still be visible to the last query.
        if (base + B <= front && (Banded || window == 0 || limit - base <= window)) {
            for (auto it = scores.begin(); it != scores.end(); ++it) {
                const auto i = scores.get_multidimensional_index(it);
                scoreRows[i[0]][i[1]] = *it * scale;
            }
        } else {
            for (auto it = scores.begin(); it != scores.end(); ++it) {
                const auto coordinate = scores.get_multidimensional_index(it);
                const uint queryPosition = start + min(qBegin + uint(coordinate[1]), tokens - 1);
                const uint keyPosition = base + uint(coordinate[0]);
                const bool visible = keyPosition <= queryPosition
                    && (Banded || window == 0 || queryPosition - keyPosition < window);
                scoreRows[coordinate[0]][coordinate[1]] = visible ? *it * scale : -INFINITY;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint row = lane % M;
        const uint part = lane / M;
        float next = maximum;
        // Independent maxima shorten the dependency chain. Keep the weighted
        // sum in its original order so the probabilities remain bit-identical.
        constexpr uint width = B / 4;
        float maxima[width];
        for (uint i = 0; i < width; ++i) maxima[i] = maximum;
        for (uint key = part; key < B; key += 2 * width)
            for (uint i = 0; i < width; ++i)
                maxima[i] = max(maxima[i], scoreRows[key + 2 * i][row]);
        for (uint i = 0; i < width; ++i) next = max(next, maxima[i]);
        next = max(next, simd_shuffle_xor(next, M));
        // Full causal attention always includes position zero in its running state.
        const bool hasValue = Banded || next != -INFINITY;
        const float previous = hasValue ? exp(maximum - next) : 1.0f;
        float sum = 0.0f;
        for (uint key = part; key < B; key += 2) {
            const float weight = hasValue ? exp(scoreRows[key][row] - next) : 0.0f;
            probabilities[row][key] = half(weight);
            sum += weight;
        }
        const float total = sum + simd_shuffle_xor(sum, M);
        maximum = next;
        denominator = denominator * previous + total;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (auto it = acc.begin(); it != acc.end(); ++it) {
            const auto coordinate = acc.get_multidimensional_index(it);
            *it *= simd_shuffle(previous, ushort(coordinate[1]));
        }
        auto v = tensor(values + (base - origin) * kvStride + kv * D,
                        dextents<int, 2>{D, B}, array<int, 2>{1, int(kvStride)});
        pv.run(p, v, acc);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (Banded && origin + band < start + tokens) {
        if (lane < M) state[stateIndex] = float2(maximum, denominator);
        for (auto it = acc.begin(); it != acc.end(); ++it) {
            const auto i = acc.get_multidimensional_index(it);
            if (qBegin + i[1] < tokens)
                output[(qBegin + i[1]) * qStride + head * D + i[0]] = *it;
        }
        return;
    }

    for (auto it = acc.begin(); it != acc.end(); ++it) {
        const auto coordinate = acc.get_multidimensional_index(it);
        const uint row = qBegin + coordinate[1];
        const float total = simd_shuffle(denominator, ushort(coordinate[1]));
        if (row < tokens) {
            const float sigmoid = 1.0f / (1.0f + exp(-gate[row * heads + head]));
            output[row * qStride + head * D + coordinate[0]] = *it * sigmoid / total;
        }
    }
}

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
                              uint group [[threadgroup_position_in_grid]],
                              uint simd [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[4 * 16 * 64];
    threadgroup half probabilities[4 * 16 * 64];
    prefill_tiles<false>(q, keys, values, gate, output, tokens, start, heads, kvHeads,
                         window, group, simd, lane, scores, probabilities, nullptr, 0, 0);
}

kernel void attention_prefill_banded(device half *q [[buffer(0)]],
                              device half *keys [[buffer(1)]],
                              device half *values [[buffer(2)]],
                              device const float *gate [[buffer(3)]],
                              device float *output [[buffer(4)]],
                              constant uint &tokens [[buffer(5)]],
                              constant uint &start [[buffer(6)]],
                              constant uint &heads [[buffer(7)]],
                              constant uint &kvHeads [[buffer(8)]],
                              constant uint &window [[buffer(9)]],
                              device float2 *state [[buffer(10)]],
                              constant uint &origin [[buffer(11)]],
                              constant uint &band [[buffer(12)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint simd [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[4 * 16 * 64];
    threadgroup half probabilities[4 * 16 * 64];
    prefill_tiles<true>(q, keys, values, gate, output, tokens, start, heads, kvHeads,
                         window, group, simd, lane, scores, probabilities, state, origin, band);
}
