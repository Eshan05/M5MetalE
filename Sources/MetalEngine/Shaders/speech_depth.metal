#include <metal_stdlib>
using namespace metal;

// Twelve bidirectional codebook slots. One SIMD group per query head.
// RoPE and head normalization have already been applied to Q and K.
kernel void depth_attention(device const float *q [[buffer(0)]],
                            device const float *k [[buffer(1)]],
                            device const float *v [[buffer(2)]],
                            device const float *gate [[buffer(3)]],
                            device float *out [[buffer(4)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint head = group % 32;
    float query = q[group * 32 + lane];
    float scores[12];
    float peak = -INFINITY;
    for (uint s = 0; s < 12; ++s) {
        uint col = (s * 8 + head / 4) * 32 + lane;
        scores[s] = simd_sum(query * k[col]) * rsqrt(32.0f);
        peak = max(peak, scores[s]);
    }
    float sum = 0, value = 0;
    for (uint s = 0; s < 12; ++s) {
        float weight = exp(scores[s] - peak);
        sum += weight;
        value += weight * v[(s * 8 + head / 4) * 32 + lane];
    }
    out[group * 32 + lane] = value / (sum * (1.0f + exp(-gate[group])));
}
