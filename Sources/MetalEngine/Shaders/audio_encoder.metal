#include <metal_stdlib>
using namespace metal;

// One lane per channel. The first convolution reads a single mel plane.
// Later convolutions are depthwise, with channel-last input and output.
kernel void audio_stride2(device const float *x [[buffer(0)]],
                          device const float *weight [[buffer(1)]],
                          device const float *bias [[buffer(2)]],
                          device float *dst [[buffer(3)]],
                          constant uint &height [[buffer(4)]],
                          constant uint &frames [[buffer(5)]],
                          constant uint &first [[buffer(6)]],
                          uint i [[thread_position_in_grid]]) {
    uint channels = 256, c = i % channels;
    uint width = (frames + 1) / 2, pos = i / channels;
    uint row = pos / width, col = pos % width;
    float v = 0;
    for (uint y = 0; y < 3; ++y) {
        for (uint t = 0; t < 3; ++t) {
            uint r = 2 * row + y - 1, s = 2 * col + t - 1;
            if (r < height && s < frames) {
                uint p = r * frames + s;
                v = fma(weight[c * 9 + y * 3 + t], x[first ? p : p * channels + c], v);
            }
        }
    }
    v += bias[c];
    dst[i] = first ? v / (1.f + exp(-v)) : v;
}

// Stages 0 and 1 apply SiLU. The second also reorders [mel, time, channel]
// into [time, channel, mel] for the flat projection. Stage 2 only adds bias.
kernel void audio_mix_bias(device const float *x [[buffer(0)]],
                           device const float *bias [[buffer(1)]],
                           device float *dst [[buffer(2)]],
                           constant uint &frames [[buffer(3)]],
                           constant uint &stage [[buffer(4)]],
                           uint i [[thread_position_in_grid]]) {
    float v = x[i] + bias[i % (stage == 2 ? 768 : 256)];
    if (stage != 2) v /= 1.f + exp(-v);
    uint pos = i / 256;
    uint index = stage == 1 ? (pos % frames * 256 + i % 256) * 16 + pos / frames : i;
    dst[index] = v;
}

// Load BF16 checkpoint bits transposed. Widen directly to FP32 without a
// floating-point half conversion or materializing an expanded weight buffer.
inline simdgroup_float8x8 audio_weight(device const half *p, uint stride) {
    simdgroup_half8x8 codes;
    simdgroup_load(codes, p, stride, ulong2(0), true);
    simdgroup_float8x8 result;
    for (int j = 0; j < 2; ++j)
        result.thread_elements()[j] = as_type<float>(uint(as_type<ushort>(codes.thread_elements()[j])) << 16);
    return result;
}

// One SIMD group covers 16 positions x 16 output channels. The caller
// allocates whole tiles and never consumes inactive positions.
kernel void audio_dense(device const float *x [[buffer(0)]],
                        device const half *w [[buffer(1)]],
                        device float *y [[buffer(2)]],
                        constant uint &k [[buffer(3)]],
                        constant uint &n [[buffer(4)]],
                        constant uint &tiles [[buffer(5)]],
                        uint group [[threadgroup_position_in_grid]]) {
    uint r = (group % tiles) * 16, c = (group / tiles) * 16;
    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    for (uint a = 0; a < k; a += 8) {
        simdgroup_float8x8 left[2], right[2];
        for (int i = 0; i < 2; ++i) {
            simdgroup_load(left[i], x + (r + 8 * i) * k + a, k);
            right[i] = audio_weight(w + (c + 8 * i) * k + a, k);
        }
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                simdgroup_multiply_accumulate(acc[i][j], left[i], right[j], acc[i][j]);
    }
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            simdgroup_store(acc[i][j], y + (r + 8 * i) * n + c + 8 * j, n);
}

kernel void audio_gate(device float *x [[buffer(0)]], device const float *gate [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    x[i] = x[i] / (1.f + exp(-x[i])) * gate[i];
}

// One SIMD group per time step and query head. Four KV heads serve eight
// query heads. Each lane holds three elements of a 96-wide head.
kernel void audio_local_attention(device const float *q [[buffer(0)]],
                                  device const float *k [[buffer(1)]],
                                  device const float *v [[buffer(2)]],
                                  device float *out [[buffer(3)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint i [[thread_index_in_simdgroup]]) {
    uint t = group / 8, h = (group % 8) / 2, r = group * 96 + i;
    float3 query(q[r], q[r + 32], q[r + 64]);
    float3 a = 0;
    float m = -INFINITY, sum = 0;
    for (uint j = t > 31 ? t - 31 : 0; j <= t; ++j) {
        uint b = (j * 4 + h) * 96 + i;
        float score = simd_sum(dot(query, float3(k[b], k[b + 32], k[b + 64]))) * rsqrt(96.f);
        float next = max(m, score), decay = exp(m - next), weight = exp(score - next);
        sum = sum * decay + weight;
        a = a * decay + weight * float3(v[b], v[b + 32], v[b + 64]);
        m = next;
    }
    a /= sum;
    out[r] = a.x;
    out[r + 32] = a.y;
    out[r + 64] = a.z;
}

kernel void audio_residual_norm(device float *h [[buffer(0)]],
                                device const float *y [[buffer(1)]],
                                device const float *weight [[buffer(2)]],
                                device float *out [[buffer(3)]],
                                uint tid [[thread_position_in_threadgroup]],
                                uint t [[threadgroup_position_in_grid]]) {
    threadgroup float partial[4];
    float local = 0, values[6];
    for (uint i = 0; i < 6; ++i) {
        uint j = t * 768 + i * 128 + tid;
        float v = h[j] + y[j];
        h[j] = values[i] = v;
        local += v * v;
    }
    uint lane = tid % 32;
    float sum = simd_sum(local);
    if (lane == 0) partial[tid / 32] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(simd_sum(lane < 4 ? partial[lane] : 0.f) / 768.f + 1e-5f);
    for (uint i = 0; i < 6; ++i) {
        uint j = i * 128 + tid;
        out[t * 768 + j] = values[i] * inv * weight[j];
    }
}
