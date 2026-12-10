#include <metal_stdlib>
using namespace metal;

// BF16 GEMV, threadgroup per row, 16-byte weight loads.
kernel void gemv_bf16(device const uint4 *w [[buffer(0)]],
                      device const float *x [[buffer(1)]],
                      device float *y [[buffer(2)]],
                      constant uint &rows [[buffer(3)]],
                      constant uint &cols [[buffer(4)]],
                      uint row [[threadgroup_position_in_grid]],
                      uint tid [[thread_position_in_threadgroup]],
                      uint tgsize [[threads_per_threadgroup]]) {
    if (row >= rows) return;
    const uint per = cols / 8;
    const device uint4 *r = w + row * per;
    float acc = 0.0f;
    for (uint i = tid; i < per; i += tgsize) {
        uint4 v = r[i];
        uint bits[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            acc += as_type<float>(bits[j] << 16) * x[i * 8 + j * 2]
                 + as_type<float>(bits[j] & 0xffff0000u) * x[i * 8 + j * 2 + 1];
        }
    }
    acc = simd_sum(acc);
    threadgroup float partial[32];
    const uint lane = tid % 32;
    const uint warp = tid / 32;
    if (lane == 0) partial[warp] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0) {
        const uint warps = (tgsize + 31) / 32;
        acc = lane < warps ? partial[lane] : 0.0f;
        acc = simd_sum(acc);
        if (lane == 0) y[row] = acc;
    }
}

// Multi-token BF16 GEMV: a tile of up to 4 tokens per dispatch, so each
// weight row is read once per tile instead of once per token.
constant uint kVTile = 8;

kernel void gemv_bf16_mt(device const uint4 *w [[buffer(0)]],
                        device const float *x [[buffer(1)]],
                        device float *y [[buffer(2)]],
                        constant uint &rows [[buffer(3)]],
                        constant uint &cols [[buffer(4)]],
                        constant uint &tokenStart [[buffer(5)]],
                        constant uint &tokenCount [[buffer(6)]],
                        uint row [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]],
                        uint tgsize [[threads_per_threadgroup]]) {
    if (row >= rows) return;
    const uint per = cols / 8;
    const device uint4 *r = w + row * per;
    float acc[kVTile] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint i = tid; i < per; i += tgsize) {
        uint4 v = r[i];
        uint bits[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            float w0 = as_type<float>(bits[j] << 16);
            float w1 = as_type<float>(bits[j] & 0xffff0000u);
#pragma unroll
            for (uint t = 0; t < kVTile; ++t) {
                if (t >= tokenCount) continue;
                uint xi = (tokenStart + t) * cols + i * 8 + j * 2;
                acc[t] += w0 * x[xi] + w1 * x[xi + 1];
            }
        }
    }
    threadgroup float partial[kVTile][32];
    const uint lane = tid % 32;
    const uint warp = tid / 32;
#pragma unroll
    for (uint t = 0; t < kVTile; ++t) {
        float a = simd_sum(acc[t]);
        if (lane == 0) partial[t][warp] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0) {
        const uint warps = (tgsize + 31) / 32;
#pragma unroll
        for (uint t = 0; t < kVTile; ++t) {
            float a = lane < warps ? partial[t][lane] : 0.0f;
            a = simd_sum(a);
            if (lane == 0 && t < tokenCount) y[(tokenStart + t) * rows + row] = a;
        }
    }
}

// out[dst, c] = gateOut[dst, c] * sum_{kh,kw} W[c, kh, kw] * b(src) * x(src)
// where dst and src map between the raster and 2x2-merged layouts exactly as
// Ollama's reshape/transpose sequence does.
kernel void vision_conv(device const float *proj [[buffer(0)]],
                        device const float *kernelW [[buffer(1)]],
                        device float *out [[buffer(2)]],
                        constant uint &height [[buffer(3)]],
                        constant uint &width [[buffer(4)]],
                        constant uint &d [[buffer(5)]],
                        uint gid [[thread_position_in_grid]]) {
    uint dst = gid / d;
    uint c = gid % d;
    if (dst >= height * width) return;
    uint wHalf = width / 2;
    uint block = dst / 4;
    uint rem = dst % 4;
    uint a = block / wHalf;
    uint cc = block % wHalf;
    uint ii = 2 * a + (rem / 2) % 2;
    uint jj = 2 * cc + rem % 2;
    float acc = 0.0f;
    for (uint kh = 0; kh < 3; ++kh) {
        for (uint kw = 0; kw < 3; ++kw) {
            int hi = int(ii) + int(kh) - 1;
            int wi = int(jj) + int(kw) - 1;
            if (hi < 0 || hi >= int(height) || wi < 0 || wi >= int(width)) continue;
            uint p = uint(hi) / 2, r = uint(hi) % 2;
            uint q = uint(wi) / 2, s = uint(wi) % 2;
            uint src = (p * wHalf + q) * 4 + 2 * r + s;
            float b = proj[src * 3 * d + c];
            float xv = proj[src * 3 * d + 2 * d + c];
            acc += kernelW[c * 9 + kh * 3 + kw] * b * xv;
        }
    }
    out[dst * d + c] = proj[dst * 3 * d + d + c] * acc;
}

// Axial 2D RoPE, rotate-half over the head dimension.
kernel void rope2d(device const float *x [[buffer(0)]],
                   device float *out [[buffer(1)]],
                   constant uint &heads [[buffer(2)]],
                   constant uint &width [[buffer(3)]],
                   constant uint &d [[buffer(4)]],
                   constant float &theta [[buffer(5)]],
                   uint gid [[thread_position_in_grid]]) {
    uint t = gid / heads;
    uint hd = gid % heads;
    uint block = t / 4;
    uint within = t % 4;
    uint wHalf = width / 2;
    uint ii = (block / wHalf) * 2 + within / 2;
    uint jj = (block % wHalf) * 2 + within % 2;
    uint halfD = d / 2;
    uint quarter = d / 4;
    uint base = (t * heads + hd) * d;
    for (uint i = 0; i < halfD; ++i) {
        float pos = i < quarter ? float(ii) : float(jj);
        float inv = pow(theta, -2.0f * float(i % quarter) / float(halfD));
        float angle = pos * inv;
        float c = cos(angle);
        float s = sin(angle);
        float x0 = x[base + i];
        float x1 = x[base + i + halfD];
        out[base + i] = x0 * c - x1 * s;
        out[base + i + halfD] = x0 * s + x1 * c;
    }
}

// Bidirectional grouped-query attention. One threadgroup per (token, head).
kernel void attention_bidir(device const float *q [[buffer(0)]],
                            device const float *k [[buffer(1)]],
                            device const float *v [[buffer(2)]],
                            device float *out [[buffer(3)]],
                            constant uint &n [[buffer(4)]],
                            constant uint &heads [[buffer(5)]],
                            constant uint &kvHeads [[buffer(6)]],
                            constant uint &d [[buffer(7)]],
                            constant float &scale [[buffer(8)]],
                            uint gid [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint tgsize [[threads_per_threadgroup]]) {
    uint t = gid / heads;
    uint hd = gid % heads;
    if (t >= n) return;
    uint kv = hd / (heads / kvHeads);
    threadgroup float scores[4096];
    threadgroup float partial[32];
    if (n > 4096) return;

    for (uint s = tid; s < n; s += tgsize) {
        float acc = 0.0f;
        for (uint dd = 0; dd < d; ++dd) {
            acc += q[(t * heads + hd) * d + dd] * k[(s * kvHeads + kv) * d + dd];
        }
        scores[s] = acc * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float localMax = -INFINITY;
    for (uint s = tid; s < n; s += tgsize) localMax = max(localMax, scores[s]);
    localMax = simd_max(localMax);
    uint lane = tid % 32;
    uint warp = tid / 32;
    if (lane == 0) partial[warp] = localMax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0) {
        float v2 = lane < (tgsize + 31) / 32 ? partial[lane] : -INFINITY;
        v2 = simd_max(v2);
        if (lane == 0) partial[0] = v2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float maxScore = partial[0];

    float localSum = 0.0f;
    for (uint s = tid; s < n; s += tgsize) {
        float e = exp(scores[s] - maxScore);
        scores[s] = e;
        localSum += e;
    }
    localSum = simd_sum(localSum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) partial[warp] = localSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0) {
        float v2 = lane < (tgsize + 31) / 32 ? partial[lane] : 0.0f;
        v2 = simd_sum(v2);
        if (lane == 0) partial[0] = v2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invSum = 1.0f / partial[0];

    for (uint dd = tid; dd < d; dd += tgsize) {
        float acc = 0.0f;
        for (uint s = 0; s < n; ++s) {
            acc += scores[s] * v[(s * kvHeads + kv) * d + dd];
        }
        out[(t * heads + hd) * d + dd] = acc * invSum;
    }
}

// Convert FP32 activations to BF16 with round-to-nearest-even.
kernel void f32_to_bf16(device const float *src [[buffer(0)]],
                       device ushort *dst [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    uint bits = as_type<uint>(src[i]);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    dst[i] = ushort(bits >> 16);
}

// LayerNorm over rows of `n` elements (biases included).
kernel void layer_norm(device const float *x [[buffer(0)]],
                       device const float *w [[buffer(1)]],
                       device const float *bias [[buffer(2)]],
                       device float *out [[buffer(3)]],
                       constant uint &n [[buffer(4)]],
                       constant float &eps [[buffer(5)]],
                       uint row [[threadgroup_position_in_grid]],
                       uint tid [[thread_position_in_threadgroup]],
                       uint tgsize [[threads_per_threadgroup]]) {
    float sum = 0.0f;
    float sumsq = 0.0f;
    for (uint i = tid; i < n; i += tgsize) {
        float v = x[row * n + i];
        sum += v;
        sumsq += v * v;
    }
    threadgroup float partial[32];
    sum = simd_sum(sum);
    sumsq = simd_sum(sumsq);
    uint lane = tid % 32;
    uint warp = tid / 32;
    if (lane == 0) {
        partial[warp] = sum;
        partial[32 - 1 - warp] = sumsq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0) {
        float s1 = lane < (tgsize + 31) / 32 ? partial[lane] : 0.0f;
        float s2 = lane < (tgsize + 31) / 32 ? partial[32 - 1 - lane] : 0.0f;
        s1 = simd_sum(s1);
        s2 = simd_sum(s2);
        if (lane == 0) {
            float mean = s1 / float(n);
            float var = s2 / float(n) - mean * mean;
            partial[0] = mean;
            partial[1] = rsqrt(var + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = partial[0];
    float inv = partial[1];
    for (uint i = tid; i < n; i += tgsize) {
        out[row * n + i] = (x[row * n + i] - mean) * inv * w[i] + bias[i];
    }
}

// Exact-ish GELU (MSL lacks erf): Abramowitz & Stegun 7.1.26, |error| < 1.5e-7.
inline float erf_approx(float x) {
    float sign = x < 0.0f ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-ax * ax);
    return sign * y;
}

kernel void gelu(device const float *x [[buffer(0)]],
                 device float *out [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
    out[i] = 0.5f * x[i] * (1.0f + erf_approx(x[i] * 0.70710678f));
}
