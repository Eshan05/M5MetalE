#include <metal_stdlib>
using namespace metal;

// Row-wise RMSNorm over `n` elements: out[row] = x[row] * rsqrt(mean(x^2)+eps) * w.
// One threadgroup per row (a single serial thread per row is latency-bound).
kernel void rms_norm_rows(device const float *x [[buffer(0)]],
                          device const float *w [[buffer(1)]],
                          device float *out [[buffer(2)]],
                          constant uint &n [[buffer(3)]],
                          constant float &eps [[buffer(4)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint tid [[thread_position_in_threadgroup]],
                          uint tgsize [[threads_per_threadgroup]]) {
    uint base = row * n;
    float local = 0.0f;
    for (uint i = tid; i < n; i += tgsize) {
        float v = x[base + i];
        local += v * v;
    }
    threadgroup float partial[32];
    local = simd_sum(local);
    uint lane = tid % 32;
    uint warp = tid / 32;
    if (lane == 0) partial[warp] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Each SIMD group reduces the same partials. No second shared write or barrier.
    float total = simd_sum(lane < (tgsize + 31) / 32 ? partial[lane] : 0.0f);
    float inv = rsqrt(total / float(n) + eps);
    for (uint i = tid; i < n; i += tgsize) {
        out[base + i] = x[base + i] * inv * w[i];
    }
}

// Same, but accumulates into `out` (hidden += normalized), saving a dispatch.
kernel void rms_norm_rows_add(device const float *x [[buffer(0)]],
                              device const float *w [[buffer(1)]],
                              device float *out [[buffer(2)]],
                              constant uint &n [[buffer(3)]],
                              constant float &eps [[buffer(4)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint tid [[thread_position_in_threadgroup]],
                              uint tgsize [[threads_per_threadgroup]]) {
    uint base = row * n;
    float local = 0.0f;
    for (uint i = tid; i < n; i += tgsize) {
        float v = x[base + i];
        local += v * v;
    }
    threadgroup float partial[32];
    local = simd_sum(local);
    uint lane = tid % 32;
    uint warp = tid / 32;
    if (lane == 0) partial[warp] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Each SIMD group reduces the same partials. No second shared write or barrier.
    float total = simd_sum(lane < (tgsize + 31) / 32 ? partial[lane] : 0.0f);
    float inv = rsqrt(total / float(n) + eps);
    for (uint i = tid; i < n; i += tgsize) {
        out[base + i] += x[base + i] * inv * w[i];
    }
}

// Single-token M5 path, 2048 values and 128 threads. Preserve the reduction
// order of rms_norm_rows_add followed by rms_norm_rows. Use separate partials
// so the second reduction cannot overwrite a value still read by another warp.
inline float residual_norm_inverse(float sum, uint lane, uint warp, threadgroup float *parts, float eps) {
    float subtotal = simd_sum(sum);
    if (lane == 0) parts[warp] = subtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = simd_sum(lane < 4 ? parts[lane] : 0.0f);
    return rsqrt(total / 2048.0f + eps);
}

kernel void rms_residual_norm(device const float *x [[buffer(0)]],
                              device const float *post [[buffer(1)]],
                              device float *hidden [[buffer(2)]],
                              device const float *norm [[buffer(3)]],
                              device float *out [[buffer(4)]],
                              constant float &eps [[buffer(5)]],
                              uint t [[thread_position_in_threadgroup]]) {
    threadgroup float parts[8];
    float local = 0.0f;
    for (uint i = 0; i < 2048; i += 128) {
        float v = x[t + i];
        local += v * v;
    }
    float inv = residual_norm_inverse(local, t % 32, t / 32, parts, eps);
    float values[16];
    local = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 16; ++j) {
        uint i = j * 128;
        float v = hidden[t + i] + x[t + i] * inv * post[t + i];
        hidden[t + i] = v;
        values[j] = v;
        local += v * v;
    }
    inv = residual_norm_inverse(local, t % 32, t / 32, parts + 4, eps);
    #pragma unroll
    for (uint j = 0; j < 16; ++j)
        out[t + j * 128] = values[j] * inv * norm[t + j * 128];
}

// RMSNorm over each head vector of length d. One threadgroup per head.
kernel void rms_norm_heads(device const float *x [[buffer(0)]],
                          device const float *w [[buffer(1)]],
                          device float *out [[buffer(2)]],
                          constant uint &heads [[buffer(3)]],
                          constant uint &d [[buffer(4)]],
                          constant float &eps [[buffer(5)]],
                          uint gid [[threadgroup_position_in_grid]],
                          uint tid [[thread_position_in_threadgroup]],
                          uint tgsize [[threads_per_threadgroup]]) {
    uint t = gid / heads;
    uint hd = gid % heads;
    uint base = (t * heads + hd) * d;
    float local = 0.0f;
    for (uint i = tid; i < d; i += tgsize) {
        float v = x[base + i];
        local += v * v;
    }
    threadgroup float partial[32];
    local = simd_sum(local);
    uint lane = tid % 32;
    uint warp = tid / 32;
    if (lane == 0) partial[warp] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0) {
        float v = lane < (tgsize + 31) / 32 ? partial[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0) partial[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(partial[0] / float(d) + eps);
    for (uint i = tid; i < d; i += tgsize) {
        out[base + i] = x[base + i] * inv * w[i];
    }
}

// RoPE in MLX rotate-half convention, one thread per (token, head).
// Pairs (i, i + d/2); the first `rotated` pairs rotate, the rest pass through.
kernel void rope_heads(device const float *x [[buffer(0)]],
                       device float *out [[buffer(1)]],
                       constant uint &heads [[buffer(2)]],
                       constant uint &d [[buffer(3)]],
                       constant float &theta [[buffer(4)]],
                       constant uint &rotated [[buffer(5)]],
                       uint gid [[thread_position_in_grid]]) {
    uint t = gid / heads;
    uint hd = gid % heads;
    uint base = (t * heads + hd) * d;
    uint halfD = d / 2;
    for (uint i = 0; i < halfD; ++i) {
        float invFreq = i < rotated ? pow(theta, -2.0f * float(i) / float(d)) : 0.0f;
        float angle = float(t) * invFreq;
        float c = cos(angle);
        float s = sin(angle);
        float x0 = x[base + i];
        float x1 = x[base + i + halfD];
        out[base + i] = x0 * c - x1 * s;
        out[base + i + halfD] = x0 * s + x1 * c;
    }
}

// Causal (optionally sliding-window) grouped-query attention with a
// per-head sigmoid gate. One thread per (token, query head).
kernel void attention_gated(device const float *q [[buffer(0)]],
                            device const float *k [[buffer(1)]],
                            device const float *v [[buffer(2)]],
                            device const float *gate [[buffer(3)]],
                            device float *out [[buffer(4)]],
                            constant uint &length [[buffer(5)]],
                            constant uint &heads [[buffer(6)]],
                            constant uint &kvHeads [[buffer(7)]],
                            constant uint &d [[buffer(8)]],
                            constant float &scale [[buffer(9)]],
                            constant uint &sliding [[buffer(10)]],
                            constant uint &window [[buffer(11)]],
                            uint gid [[thread_position_in_grid]]) {
    uint t = gid / heads;
    uint hd = gid % heads;
    if (t >= length) return;
    uint group = heads / kvHeads;
    uint kv = hd / group;
    uint lo = sliding && (t + 1 > window) ? t + 1 - window : 0;

    float maxScore = -INFINITY;
    for (uint s = lo; s <= t; ++s) {
        float acc = 0.0f;
        for (uint dd = 0; dd < d; ++dd) {
            acc += q[(t * heads + hd) * d + dd] * k[(s * kvHeads + kv) * d + dd];
        }
        maxScore = max(maxScore, acc * scale);
    }
    float sum = 0.0f;
    for (uint s = lo; s <= t; ++s) {
        float acc = 0.0f;
        for (uint dd = 0; dd < d; ++dd) {
            acc += q[(t * heads + hd) * d + dd] * k[(s * kvHeads + kv) * d + dd];
        }
        sum += exp(acc * scale - maxScore);
    }
    float g = gate[t * heads + hd];
    for (uint dd = 0; dd < d; ++dd) {
        float acc = 0.0f;
        for (uint s = lo; s <= t; ++s) {
            float dot = 0.0f;
            for (uint e = 0; e < d; ++e) {
                dot += q[(t * heads + hd) * d + e] * k[(s * kvHeads + kv) * d + e];
            }
            acc += exp(dot * scale - maxScore) / sum * v[(s * kvHeads + kv) * d + dd];
        }
        out[(t * heads + hd) * d + dd] = acc * g;
    }
}

// Splits the 3H-wide short-conv projection into conv input (b * x) and gate.
kernel void split_conv_input(device const float *proj [[buffer(0)]],
                             device float *convIn [[buffer(1)]],
                             device float *gate [[buffer(2)]],
                             constant uint &h [[buffer(3)]],
                             uint gid [[thread_position_in_grid]]) {
    uint t = gid / h;
    uint d = gid % h;
    uint base = t * 3 * h;
    convIn[t * h + d] = proj[base + d] * proj[base + 2 * h + d];
    gate[t * h + d] = proj[base + h + d];
}

// Fused short conv: computes b*x on the fly from the 3H projection,
// applies the causal depthwise conv, and multiplies by the gate.
kernel void conv_gated(device const float *proj [[buffer(0)]],
                       device const float *kernelW [[buffer(1)]],
                       device float *out [[buffer(2)]],
                       constant uint &length [[buffer(3)]],
                       constant uint &channels [[buffer(4)]],
                       constant uint &kernelLen [[buffer(5)]],
                       uint ch [[thread_position_in_grid]]) {
    for (uint t = 0; t < length; ++t) {
        float acc = 0.0f;
        for (uint k = 0; k < kernelLen; ++k) {
            if (t >= k) {
                uint tt = t - k;
                float b = proj[tt * 3 * channels + ch];
                float xin = proj[tt * 3 * channels + 2 * channels + ch];
                acc += kernelW[ch * kernelLen + (kernelLen - 1 - k)] * b * xin;
            }
        }
        out[t * channels + ch] = acc * proj[t * 3 * channels + channels + ch];
    }
}

// Depthwise causal conv over [tokens, channels]. One thread per channel.
kernel void conv_causal(device const float *x [[buffer(0)]],
                        device const float *kernelW [[buffer(1)]],
                        device float *out [[buffer(2)]],
                        constant uint &length [[buffer(3)]],
                        constant uint &channels [[buffer(4)]],
                        constant uint &kernelLen [[buffer(5)]],
                        uint ch [[thread_position_in_grid]]) {
    for (uint t = 0; t < length; ++t) {
        float acc = 0.0f;
        for (uint k = 0; k < kernelLen; ++k) {
            // MLX conv1d cross-correlates with left padding: newest input
            // pairs with the last tap.
            if (t >= k) {
                acc += kernelW[ch * kernelLen + (kernelLen - 1 - k)] * x[(t - k) * channels + ch];
            }
        }
        out[t * channels + ch] = acc;
    }
}

// BF16 embedding row dotted with a float vector (tied LM head).
// Vectorized: 16-byte loads, 8 BF16 values per uint4.
kernel void lm_head_bf16(device const uint4 *E [[buffer(0)]],
                         device const float *h [[buffer(1)]],
                         device float *logits [[buffer(2)]],
                         constant uint &hidden [[buffer(3)]],
                         uint row [[thread_position_in_grid]]) {
    const uint per = hidden / 8;   // uint4s per row
    const device uint4 *r = E + row * per;
    float acc = 0.0f;
    for (uint i = 0; i < per; ++i) {
        uint4 v = r[i];
        uint bits[4] = {v.x, v.y, v.z, v.w};
        for (uint j = 0; j < 4; ++j) {
            acc += as_type<float>(bits[j] << 16) * h[i * 8 + j * 2]
                 + as_type<float>(bits[j] & 0xffff0000u) * h[i * 8 + j * 2 + 1];
        }
    }
    logits[row] = acc;
}

// LM head, threadgroup-per-row variant: coalesced 16-byte loads.
kernel void lm_head_bf16_tg(device const uint4 *E [[buffer(0)]],
                            device const float *h [[buffer(1)]],
                            device float *logits [[buffer(2)]],
                            constant uint &hidden [[buffer(3)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint tgsize [[threads_per_threadgroup]]) {
    const uint per = hidden / 8;
    const device uint4 *r = E + row * per;
    float acc = 0.0f;
    for (uint i = tid; i < per; i += tgsize) {
        uint4 v = r[i];
        uint bits[4] = {v.x, v.y, v.z, v.w};
        for (uint j = 0; j < 4; ++j) {
            acc += as_type<float>(bits[j] << 16) * h[i * 8 + j * 2]
                 + as_type<float>(bits[j] & 0xffff0000u) * h[i * 8 + j * 2 + 1];
        }
    }
    threadgroup float partial[32];
    acc = simd_sum(acc);
    const uint lane = tid % 32;
    const uint warp = tid / 32;
    if (lane == 0) partial[warp] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0) {
        float v = lane < (tgsize + 31) / 32 ? partial[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0) logits[row] = v;
    }
}

// File-backed BF16 tensors may begin eight bytes off a 16-byte boundary.
// Preserve the reduction order of the aligned kernel.
kernel void lm_head_bf16_tg_align8(device const uint2 *E [[buffer(0)]],
                            device const float *h [[buffer(1)]],
                            device float *logits [[buffer(2)]],
                            constant uint &hidden [[buffer(3)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint tgsize [[threads_per_threadgroup]]) {
    const uint per = hidden / 8;
    const device uint2 *r = E + row * per * 2;
    float acc = 0.0f;
    for (uint i = tid; i < per; i += tgsize) {
        uint4 v = uint4(r[2 * i], r[2 * i + 1]);
        uint bits[4] = {v.x, v.y, v.z, v.w};
        for (uint j = 0; j < 4; ++j) {
            acc += as_type<float>(bits[j] << 16) * h[i * 8 + j * 2]
                 + as_type<float>(bits[j] & 0xffff0000u) * h[i * 8 + j * 2 + 1];
        }
    }
    threadgroup float partial[32];
    acc = simd_sum(acc);
    const uint lane = tid % 32;
    const uint warp = tid / 32;
    if (lane == 0) partial[warp] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0) {
        float v = lane < (tgsize + 31) / 32 ? partial[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0) logits[row] = v;
    }
}

// Four SIMD groups per vocabulary row. Share each BF16 load across
// requests while retaining the isolated 128-thread reduction order.
kernel void lm_head_bf16_batch(device const uint2 *E [[buffer(0)]],
                            device const float *h [[buffer(1)]],
                            device float *logits [[buffer(2)]],
                            constant uint &hidden [[buffer(3)]],
                            constant uint &count [[buffer(4)]],
                            constant uint &vocab [[buffer(5)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint tgsize [[threads_per_threadgroup]]) {
    const uint per = hidden / 8;
    const device uint2 *r = E + row * per * 2;
    float acc[4] = {};
    for (uint i = tid; i < per; i += tgsize) {
        uint4 v = uint4(r[2 * i], r[2 * i + 1]);
        const float4 a = as_type<float4>(v << 16);
        const float4 b = as_type<float4>(v & 0xffff0000u);
        #pragma unroll
        for (uint k = 0; k < 4; ++k) {
            const device float4 *p = (const device float4 *)(h + min(k, count - 1) * hidden + i * 8);
            const float4 x = p[0], y = p[1];
            acc[k] += a.x * x.x + b.x * x.y;
            acc[k] += a.y * x.z + b.y * x.w;
            acc[k] += a.z * y.x + b.z * y.y;
            acc[k] += a.w * y.z + b.w * y.w;
        }
    }
    threadgroup float partial[4][4];
    const uint lane = tid % 32, warp = tid / 32;
    #pragma unroll
    for (uint k = 0; k < 4; ++k) {
        const float sum = simd_sum(acc[k]);
        if (lane == 0) partial[k][warp] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0) {
        for (uint k = 0; k < count; ++k) {
            float v = lane < 4 ? partial[k][lane] : 0.0f;
            v = simd_sum(v);
            if (lane == 0) logits[k * vocab + row] = v;
        }
    }
}

// Fused per-head RMSNorm + RoPE with an output position offset, so the
// result can be written straight into a KV cache row.
inline void rotate_head(device const float *x, device const float *w, device float *out,
                        uint inBase, uint outBase, uint d, float eps, float theta,
                        uint rotated, uint pos, threadgroup float *partial, uint tid, uint tgsize) {
    float local = 0.0f;
    for (uint i = tid; i < d; i += tgsize) {
        float v = x[inBase + i];
        local += v * v;
    }
    local = simd_sum(local);
    uint lane = tid % 32;
    uint warp = tid / 32;
    if (lane == 0) partial[warp] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0) {
        float v = lane < (tgsize + 31) / 32 ? partial[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0) partial[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(partial[0] / float(d) + eps);
    uint halfD = d / 2;
    for (uint i = tid; i < halfD; i += tgsize) {
        float x0 = x[inBase + i] * inv * w[i];
        float x1 = x[inBase + i + halfD] * inv * w[i + halfD];
        float invFreq = i < rotated ? pow(theta, -2.0f * float(i) / float(d)) : 0.0f;
        float angle = float(pos) * invFreq;
        float c = cos(angle);
        float s = sin(angle);
        out[outBase + i] = x0 * c - x1 * s;
        out[outBase + i + halfD] = x0 * s + x1 * c;
    }
}

kernel void norm_rope_heads(device const float *x [[buffer(0)]],
                            device const float *w [[buffer(1)]],
                            device float *out [[buffer(2)]],
                            constant uint &heads [[buffer(3)]],
                            constant uint &d [[buffer(4)]],
                            constant float &eps [[buffer(5)]],
                            constant float &theta [[buffer(6)]],
                            constant uint &rotated [[buffer(7)]],
                            constant uint &posStart [[buffer(8)]],
                            constant uint &outHeads [[buffer(9)]],
                            constant uint &outPosStart [[buffer(10)]],
                            constant uint &cacheMask [[buffer(11)]],
                            uint gid [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint tgsize [[threads_per_threadgroup]]) {
    uint t = gid / heads;
    uint hd = gid % heads;
    uint inBase = (t * heads + hd) * d;
    threadgroup float partial[32];
    uint outBase = (((outPosStart + t) & cacheMask) * outHeads + hd) * d;
    rotate_head(x, w, out, inBase, outBase, d, eps, theta, rotated, posStart+t, partial, tid, tgsize);
}

// Attention over a KV cache: query rows [L, heads, d], keys/values
// [maxContext, kvHeads, d], causal up to startPos + t, sliding window optional.
// One threadgroup per (token, query head); scores live in threadgroup memory.
template<uint Capacity>
inline void attend_head(device const float *q, device const float *kCache, device const float *vCache,
                        device const float *gate, device float *out, uint t, uint hd, uint pos,
                        uint heads, uint kvHeads, uint d, float scale, uint sliding, uint window,
                        uint cooperative, uint cacheMask, threadgroup float *scores,
                        threadgroup float *partial, uint tid, uint tgsize) {
    uint kv = hd / (heads / kvHeads);
    uint lo = sliding && (pos + 1 > window) ? pos + 1 - window : 0;
    uint n = pos - lo + 1;
    if (n > Capacity) return;

    if (cooperative != 0) {
        const uint keyLane = tid & 7u;
        const device float4 *query = (const device float4 *)(q + (t * heads + hd) * 128);
        const float4 q0 = query[keyLane];
        const float4 q1 = query[keyLane + 8];
        const float4 q2 = query[keyLane + 16];
        const float4 q3 = query[keyLane + 24];
        for (uint base = 0; base < n; base += 16) {
            const uint i = base + (tid >> 3);
            float product = 0.0f;
            if (i < n) {
                const device float4 *key = (const device float4 *)(kCache + (((lo + i) & cacheMask) * kvHeads + kv) * 128);
                product = dot(q0, key[keyLane]) + dot(q1, key[keyLane + 8])
                        + dot(q2, key[keyLane + 16]) + dot(q3, key[keyLane + 24]);
            }
            product += simd_shuffle_xor(product, 4);
            product += simd_shuffle_xor(product, 2);
            product += simd_shuffle_xor(product, 1);
            if (keyLane == 0 && i < n) scores[i] = product * scale;
        }
    } else {
        for (uint i = tid; i < n; i += tgsize) {
            const uint key = (lo + i) & cacheMask;
            float product = 0.0f;
            for (uint j = 0; j < d; ++j) {
                product += q[(t * heads + hd) * d + j] * kCache[(key * kvHeads + kv) * d + j];
            }
            scores[i] = product * scale;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float localMax = -INFINITY;
    for (uint i = tid; i < n; i += tgsize) localMax = max(localMax, scores[i]);
    localMax = simd_max(localMax);
    uint lane = tid % 32;
    uint warp = tid / 32;
    if (lane == 0) partial[warp] = localMax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0) {
        float v = lane < (tgsize + 31) / 32 ? partial[lane] : -INFINITY;
        v = simd_max(v);
        if (lane == 0) partial[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float maxScore = partial[0];

    float localSum = 0.0f;
    for (uint i = tid; i < n; i += tgsize) {
        float e = exp(scores[i] - maxScore);
        scores[i] = e;
        localSum += e;
    }
    localSum = simd_sum(localSum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) partial[warp] = localSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0) {
        float v = lane < (tgsize + 31) / 32 ? partial[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0) partial[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invSum = 1.0f / partial[0];

    float g = 1.0f / (1.0f + exp(-gate[t * heads + hd]));
    for (uint dd = tid; dd < d; dd += tgsize) {
        float acc = 0.0f;
        for (uint i = 0; i < n; ++i) {
            acc += scores[i] * vCache[(((lo + i) & cacheMask) * kvHeads + kv) * d + dd];
        }
        out[(t * heads + hd) * d + dd] = acc * invSum * g;
    }
}

kernel void attention_cache(device const float *q [[buffer(0)]],
                            device const float *kCache [[buffer(1)]],
                            device const float *vCache [[buffer(2)]],
                            device const float *gate [[buffer(3)]],
                            device float *out [[buffer(4)]],
                            constant uint &length [[buffer(5)]],
                            constant uint &startPos [[buffer(6)]],
                            constant uint &heads [[buffer(7)]],
                            constant uint &kvHeads [[buffer(8)]],
                            constant uint &d [[buffer(9)]],
                            constant float &scale [[buffer(10)]],
                            constant uint &sliding [[buffer(11)]],
                            constant uint &window [[buffer(12)]],
                            constant uint &cooperative [[buffer(13)]],
                            constant uint &cacheMask [[buffer(14)]],
                            uint gid [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint tgsize [[threads_per_threadgroup]]) {
    uint t = gid / heads;
    uint hd = gid % heads;
    if (t >= length) return;
    uint pos = startPos + t;
    threadgroup float scores[4096];
    threadgroup float partial[32];
    attend_head<4096>(q, kCache, vCache, gate, out, t, hd, pos, heads, kvHeads, d,
                      scale, sliding, window, cooperative, cacheMask, scores, partial, tid, tgsize);
}

// Each group owns one query head or one KV head of a single request.
// Keep caches separate, with absolute positions even when prompt lengths differ.
kernel void prepare_four(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
                         device const float *v [[buffer(2)]], device const float *qw [[buffer(3)]],
                         device const float *kw [[buffer(4)]], device float *qr [[buffer(5)]],
                         device float *k0 [[buffer(6)]], device float *k1 [[buffer(7)]],
                         device float *k2 [[buffer(8)]], device float *k3 [[buffer(9)]],
                         device float *v0 [[buffer(10)]], device float *v1 [[buffer(11)]],
                         device float *v2 [[buffer(12)]], device float *v3 [[buffer(13)]],
                         constant uint &heads [[buffer(14)]], constant uint &kvHeads [[buffer(15)]],
                         constant uint &rotated [[buffer(16)]], constant float &eps [[buffer(17)]],
                         constant float &theta [[buffer(18)]], constant uint &p0 [[buffer(19)]],
                         constant uint &p1 [[buffer(20)]], constant uint &p2 [[buffer(21)]],
                         constant uint &p3 [[buffer(22)]], uint gid [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]]) {
    uint row = gid / (heads + kvHeads), hd = gid % (heads + kvHeads);
    uint pos = uint4(p0, p1, p2, p3)[row];
    threadgroup float partial[32];
    if (hd < heads) {
        uint off = (row * heads + hd) * 128;
        rotate_head(q, qw, qr, off, off, 128, eps, theta, rotated, pos, partial, tid, 128);
    } else {
        device float *keys = row == 0 ? k0 : row == 1 ? k1 : row == 2 ? k2 : k3;
        device float *values = row == 0 ? v0 : row == 1 ? v1 : row == 2 ? v2 : v3;
        uint src = (row * kvHeads + hd - heads) * 128;
        uint dst = (pos * kvHeads + hd - heads) * 128;
        values[dst + tid] = v[src + tid];
        rotate_head(k, kw, keys, src, dst, 128, eps, theta, rotated, pos, partial, tid, 128);
    }
}

kernel void attend_four(device const float *q [[buffer(0)]], device const float *gate [[buffer(1)]],
                        device float *out [[buffer(2)]],
                        device const float *k0 [[buffer(6)]], device const float *k1 [[buffer(7)]],
                        device const float *k2 [[buffer(8)]], device const float *k3 [[buffer(9)]],
                        device const float *v0 [[buffer(10)]], device const float *v1 [[buffer(11)]],
                        device const float *v2 [[buffer(12)]], device const float *v3 [[buffer(13)]],
                        constant uint &heads [[buffer(14)]], constant uint &kvHeads [[buffer(15)]],
                        constant float &scale [[buffer(16)]], constant uint &p0 [[buffer(19)]],
                        constant uint &p1 [[buffer(20)]], constant uint &p2 [[buffer(21)]],
                        constant uint &p3 [[buffer(22)]], uint gid [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]]) {
    uint row = gid / heads;
    uint pos = uint4(p0, p1, p2, p3)[row];
    device const float *keys = row == 0 ? k0 : row == 1 ? k1 : row == 2 ? k2 : k3;
    device const float *values = row == 0 ? v0 : row == 1 ? v1 : row == 2 ? v2 : v3;
    threadgroup float scores[256];
    threadgroup float partial[32];
    attend_head<256>(q, keys, values, gate, out, row, gid % heads, pos, heads, kvHeads,
                     128, scale, 0, 0, 1, 0xffffffffu, scores, partial, tid, 128);
}

// One workgroup covers a single head and slice of cached keys. Each SIMD
// accumulates a subset of that slice using an online softmax.
template <typename KV>
inline void split_attention(device const float4 *q, device const KV *keys, device const KV *values,
                            device float4 *partial, device float2 *stats, uint heads, uint kvHeads,
                            uint first, uint count, uint tile, uint gid, uint lane, uint simd, uint cacheMask,
                            threadgroup float4 *numerators, threadgroup float2 *positions) {
    const uint head = gid % heads;
    const uint kv = head / (heads / kvHeads);
    const uint base = first + (gid / heads) * tile;
    const uint end = min(base + tile, first + count);
    const float4 query = q[head * 32 + lane] * 0.08838834764831844f;
    float4 value = float4(0.0f);
    float maximum = -INFINITY;
    float sum = 0.0f;
    for (uint key = base + simd; key < end; key += 4) {
        const uint offset = ((key & cacheMask) * kvHeads + kv) * 32 + lane;
        const float score = simd_sum(dot(query, float4(keys[offset])));
        const float nextMaximum = max(maximum, score);
        const float oldWeight = exp(maximum - nextMaximum);
        const float weight = exp(score - nextMaximum);
        value = value * oldWeight + float4(values[offset]) * weight;
        sum = sum * oldWeight + weight;
        maximum = nextMaximum;
    }

    numerators[simd * 32 + lane] = value;
    if (lane == 0) positions[simd] = float2(maximum, sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd != 0) return;

    maximum = max(max(positions[0].x, positions[1].x), max(positions[2].x, positions[3].x));
    float4 total = float4(0.0f);
    float denominator = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        const float weight = exp(positions[i].x - maximum);
        denominator += positions[i].y * weight;
        total += numerators[i * 32 + lane] * weight;
    }
    if (lane == 0) stats[gid] = float2(maximum, denominator);
    partial[gid * 32 + lane] = total;
}

kernel void attention_split_online(device const float4 *q [[buffer(0)]],
                                   device const float4 *keys [[buffer(1)]],
                                   device const float4 *values [[buffer(2)]],
                                   device float4 *partial [[buffer(3)]],
                                   device float2 *stats [[buffer(4)]],
                                   constant uint &heads [[buffer(5)]],
                                   constant uint &kvHeads [[buffer(6)]],
                                   constant uint &first [[buffer(7)]],
                                   constant uint &count [[buffer(8)]],
                                   constant uint &tile [[buffer(9)]],
                                   uint gid [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 numerators[4 * 32];
    threadgroup float2 positions[4];
    split_attention(q, keys, values, partial, stats, heads, kvHeads, first, count, tile, gid, lane, simd,
                    0xffffffffu, numerators, positions);
}

kernel void attention_split_f16(device const float4 *q [[buffer(0)]],
                                   device const half4 *keys [[buffer(1)]],
                                   device const half4 *values [[buffer(2)]],
                                   device float4 *partial [[buffer(3)]],
                                   device float2 *stats [[buffer(4)]],
                                   constant uint &heads [[buffer(5)]],
                                   constant uint &kvHeads [[buffer(6)]],
                                   constant uint &first [[buffer(7)]],
                                   constant uint &count [[buffer(8)]],
                                   constant uint &tile [[buffer(9)]],
                                   uint gid [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 numerators[4 * 32];
    threadgroup float2 positions[4];
    split_attention(q, keys, values, partial, stats, heads, kvHeads, first, count, tile, gid, lane, simd,
                    0xffffffffu, numerators, positions);
}

kernel void attention_split_sliding(device const float4 *q [[buffer(0)]],
                                   device const float4 *keys [[buffer(1)]],
                                   device const float4 *values [[buffer(2)]],
                                   device float4 *partial [[buffer(3)]],
                                   device float2 *stats [[buffer(4)]],
                                   constant uint &heads [[buffer(5)]],
                                   constant uint &kvHeads [[buffer(6)]],
                                   constant uint &first [[buffer(7)]],
                                   constant uint &count [[buffer(8)]],
                                   constant uint &tile [[buffer(9)]],
                                   constant uint &cacheMask [[buffer(10)]],
                                   uint gid [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 numerators[4 * 32];
    threadgroup float2 positions[4];
    split_attention(q, keys, values, partial, stats, heads, kvHeads, first, count, tile, gid, lane, simd,
                    cacheMask, numerators, positions);
}

// Rescale the unnormalized partial numerators and denominators to the same
// maximum. This gives the same softmax over the union of all cache slices.
inline void reduce_tiles(device const float4 *partial, device const float2 *stats,
                         device const float *gate, device float4 *out, uint heads,
                         uint tiles, uint head, uint lane, threadgroup float *weights) {
    float maximum = -INFINITY;
    for (uint i = lane; i < tiles; i += 32) maximum = max(maximum, stats[i * heads + head].x);
    maximum = simd_max(maximum);

    // Distribute the exponential evaluations across the lanes. Each lane owns
    // four output dimensions and needs the weight of every tile.
    float denominator = 0.0f;
    for (uint i = lane; i < tiles; i += 32) {
        const float2 stat = stats[i * heads + head];
        const float weight = exp(stat.x - maximum);
        weights[i] = weight;
        denominator += stat.y * weight;
    }
    denominator = simd_sum(denominator);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 value = float4(0.0f);
    for (uint i = 0; i < tiles; ++i) {
        value += weights[i] * partial[(i * heads + head) * 32 + lane];
    }
    const float sigmoid = 1.0f / (1.0f + exp(-gate[head]));
    out[head * 32 + lane] = value * (sigmoid / denominator);
}

kernel void attention_split_reduce(device const float4 *partial [[buffer(0)]],
                                   device const float2 *stats [[buffer(1)]],
                                   device const float *gate [[buffer(2)]],
                                   device float4 *out [[buffer(3)]],
                                   constant uint &heads [[buffer(4)]],
                                   constant uint &tiles [[buffer(5)]],
                                   uint head [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float weights[256];
    reduce_tiles(partial, stats, gate, out, heads, tiles, head, lane, weights);
}

// Fused short conv with a rolling history: reads the (kernelLen-1) previous
// conv inputs, applies the causal depthwise conv, gates, and updates history.
kernel void conv_chunk(device const float *proj [[buffer(0)]],
                       device float *history [[buffer(1)]],
                       device const float *kernelW [[buffer(2)]],
                       device float *out [[buffer(3)]],
                       constant uint &length [[buffer(4)]],
                       constant uint &channels [[buffer(5)]],
                       constant uint &kernelLen [[buffer(6)]],
                       uint index [[thread_position_in_grid]],
                       uint threads [[threads_per_grid]]) {
    const uint histLen = kernelLen - 1;
    const uint ch = index % channels;
    const uint strips = threads / channels;
    // Only the first strip reads history. It can update that channel's
    // state after its own reads. All other strips depend on proj alone.
    const uint span = max(histLen, (length + strips - 1) / strips);
    const uint first = (index / channels) * span;
    const uint end = min(length, first + span);
    for (uint t = first; t < end; ++t) {
        float acc = 0.0f;
        for (uint k = 0; k < kernelLen; ++k) {
            float val;
            if (t >= k) {
                uint tt = t - k;
                val = proj[tt * 3 * channels + ch] * proj[tt * 3 * channels + 2 * channels + ch];
            } else {
                uint idx = histLen + t - k;   // 0..histLen-1
                val = history[idx * channels + ch];
            }
            acc += kernelW[ch * kernelLen + (kernelLen - 1 - k)] * val;
        }
        out[t * channels + ch] = acc * proj[t * 3 * channels + channels + ch];
    }
    if (first != 0) return;
    // history[j] = convInput[length - histLen + j], falling back to the old history.
    for (uint j = 0; j < histLen; ++j) {
        int idx = int(length) - int(histLen) + int(j);
        float val;
        if (idx >= 0) {
            uint tt = uint(idx);
            val = proj[tt * 3 * channels + ch] * proj[tt * 3 * channels + 2 * channels + ch];
        } else {
            val = history[uint(int(length) + int(j)) * channels + ch];
        }
        history[j * channels + ch] = val;
    }
}

// Round FP32 to BF16 and initialize padded elements in GPU execution order.
kernel void f32_to_bf16(device const float *src [[buffer(0)]],
                       device ushort *dst [[buffer(1)]],
                       constant uint &count [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
    uint bits = i < count ? as_type<uint>(src[i]) : 0u;
    bits += 0x7fffu + ((bits >> 16) & 1u);
    dst[i] = ushort(bits >> 16);
}

// Copies float rows into a destination at a row offset (media features into
// the decoder's token embeddings).
kernel void copy_rows(device const float *src [[buffer(0)]],
                      device float *dst [[buffer(1)]],
                      constant uint &dstRow [[buffer(2)]],
                      constant uint &rowWidth [[buffer(3)]],
                      constant uint &count [[buffer(4)]],
                      uint i [[thread_position_in_grid]]) {
    dst[dstRow * rowWidth + i] = src[i];
}

// Gathers BF16 embedding rows for the given token ids: out[t, :] = E[ids[t], :].
kernel void embed_lookup(device const ushort *E [[buffer(0)]],
                         device const uint *ids [[buffer(1)]],
                         device float *out [[buffer(2)]],
                         constant uint &hidden [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
    uint t = gid / hidden;
    uint d = gid % hidden;
    uint bits = uint(E[ids[t] * hidden + d]) << 16;
    out[t * hidden + d] = as_type<float>(bits);
}

// Scan 1024 contiguous logits per group. The smallest index wins a tie.
kernel void argmax_logit_tiles(device const float *logits [[buffer(0)]],
                               device float2 *tiles [[buffer(1)]],
                               constant uint &count [[buffer(2)]],
                               constant uint *suppressed [[buffer(3)]],
                               constant uint &suppressedCount [[buffer(4)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint tid [[thread_position_in_threadgroup]]) {
    const uint begin = group * 1024;
    const uint end = min(begin + 1024, count);
    float best = -INFINITY;
    uint index = UINT_MAX;
    for (uint i = begin + tid; i < end; i += 128) {
        float value = logits[i];
        for (uint j = 0; j < suppressedCount; ++j) {
            if (i == suppressed[j]) value = -INFINITY;
        }
        if (value > best) {
            best = value;
            index = i;
        }
    }
    const float simdBest = simd_max(best);
    const uint simdIndex = simd_min(best == simdBest ? index : UINT_MAX);
    threadgroup float2 partial[4];
    if (tid % 32 == 0) {
        partial[tid / 32] = float2(simdBest, simdIndex == UINT_MAX ? -1.0f : float(simdIndex));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float2 winner = partial[0];
        for (uint i = 1; i < 4; ++i) {
            const float2 next = partial[i];
            if (next.x > winner.x || (next.x == winner.x && next.y < winner.y)) winner = next;
        }
        tiles[group] = winner;
    }
}

kernel void argmax_reduce_tiles(device const float2 *tiles [[buffer(0)]],
                                device float2 *out [[buffer(1)]],
                                constant uint &count [[buffer(2)]]) {
    float2 winner = float2(-INFINITY, -1.0f);
    for (uint i = 0; i < count; ++i) {
        const float2 next = tiles[i];
        if (next.x > winner.x || (next.x == winner.x && next.y < winner.y)) winner = next;
    }
    out[0] = winner;
}

// Elementwise silu(a) * b.
kernel void swiglu(device const float *a [[buffer(0)]],
                   device const float *b [[buffer(1)]],
                   device float *out [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    float v = a[i];
    out[i] = v / (1.0f + exp(-v)) * b[i];
}

// The down projection consumes BF16. Fuse the conversion with SwiGLU.
kernel void swiglu_bf16(device const float *a [[buffer(0)]],
                        device const float *b [[buffer(1)]],
                        device ushort *out [[buffer(2)]],
                        constant uint &count [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    uint bits = 0;
    if (i < count) {
        float v = a[i];
        bits = as_type<uint>(v / (1.0f + exp(-v)) * b[i]);
        bits += 0x7fffu + ((bits >> 16) & 1u);
    }
    out[i] = ushort(bits >> 16);
}

// silu * gate for an up-projection laid out as [token, 2F]: first F rows
// are the silu branch, the next F the gate branch.
kernel void swiglu_split(device const float *up [[buffer(0)]],
                         device float *out [[buffer(1)]],
                         constant uint &f [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    uint t = i / f;
    uint j = i % f;
    float a = up[t * 2 * f + j];
    float b = up[t * 2 * f + f + j];
    out[i] = a / (1.0f + exp(-a)) * b;
}

// Elementwise out = a * b.
kernel void mul(device const float *a [[buffer(0)]],
                device const float *b [[buffer(1)]],
                device float *out [[buffer(2)]],
                uint i [[thread_position_in_grid]]) {
    out[i] = a[i] * b[i];
}

// Elementwise a += b.
kernel void add_inplace(device float *a [[buffer(0)]],
                        device const float *b [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    a[i] += b[i];
}

// Elementwise sigmoid in place.
kernel void sigmoid_inplace(device float *x [[buffer(0)]],
                            uint i [[thread_position_in_grid]]) {
    x[i] = 1.0f / (1.0f + exp(-x[i]));
}

// Store valid rows and clear any unused tail of the final attention tile.
// Read only the visible window and newly appended rows from the sliding cache.
kernel void pack_prefill_kv_f16(device const float *keys [[buffer(0)]],
                                 device const float *values [[buffer(1)]],
                                 device half *keys16 [[buffer(2)]],
                                 device half *values16 [[buffer(3)]],
                                 constant uint &first [[buffer(4)]],
                                 constant uint &rows [[buffer(5)]],
                                 constant uint &width [[buffer(6)]],
                                 constant uint &mask [[buffer(7)]],
                                 uint i [[thread_position_in_grid]]) {
    uint row = i / width;
    if (row >= rows) {
        keys16[i] = half(0);
        values16[i] = half(0);
    } else {
        uint source = ((first + row) & mask) * width + i % width;
        keys16[i] = half(keys[source]);
        values16[i] = half(values[source]);
    }
}

kernel void cache_rows_f16(device const float *source [[buffer(0)]],
                           device half *cache [[buffer(1)]],
                           constant uint &count [[buffer(2)]],
                           uint i [[thread_position_in_grid]]) {
    cache[i] = i < count ? half(source[i]) : half(0);
}

kernel void copy_sliding_cache_rows(device const float *source [[buffer(0)]],
                                    device float *cache [[buffer(1)]],
                                    constant uint &start [[buffer(2)]],
                                    constant uint &width [[buffer(3)]],
                                    constant uint &cacheMask [[buffer(4)]],
                                    uint i [[thread_position_in_grid]]) {
    const uint row = (start + i / width) & cacheMask;
    cache[row * width + i % width] = source[i];
}

// Concatenate the original history and each proposed gated input. The
// accepted suffix can be committed after checking all proposed tokens.
kernel void conv_verify(device const float *p [[buffer(0)]],
                        device const float *history [[buffer(1)]],
                        device const float *w [[buffer(2)]],
                        device float *out [[buffer(3)]],
                        device float *trail [[buffer(4)]],
                        constant uint &n [[buffer(5)]],
                        constant uint &h [[buffer(6)]],
                        constant uint &k [[buffer(7)]],
                        uint c [[thread_position_in_grid]]) {
    for (uint i=0; i<k-1; ++i) trail[i*h+c] = history[i*h+c];
    for (uint t=0; t<n; ++t) {
        uint base = t*3*h+c;
        trail[(k-1+t)*h+c] = p[base]*p[base+2*h];
        float acc = 0;
        for (uint j=0; j<k; ++j)
            acc += w[c*k+k-1-j] * trail[(k-1+t-j)*h+c];
        out[t*h+c] = acc*p[base+h];
    }
}
