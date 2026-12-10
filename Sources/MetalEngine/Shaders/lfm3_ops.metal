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
    if (warp == 0) {
        float v = lane < (tgsize + 31) / 32 ? partial[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0) partial[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(partial[0] / float(n) + eps);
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
    if (warp == 0) {
        float v = lane < (tgsize + 31) / 32 ? partial[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0) partial[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(partial[0] / float(n) + eps);
    for (uint i = tid; i < n; i += tgsize) {
        out[base + i] += x[base + i] * inv * w[i];
    }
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

// Fused per-head RMSNorm + RoPE with an output position offset, so the
// result can be written straight into a KV cache row.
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
                            uint gid [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint tgsize [[threads_per_threadgroup]]) {
    uint t = gid / heads;
    uint hd = gid % heads;
    uint inBase = (t * heads + hd) * d;
    float local = 0.0f;
    for (uint i = tid; i < d; i += tgsize) {
        float v = x[inBase + i];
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
    uint pos = posStart + t;
    uint outBase = ((outPosStart + t) * outHeads + hd) * d;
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

// Attention over a KV cache: query rows [L, heads, d], keys/values
// [maxContext, kvHeads, d], causal up to startPos + t, sliding window optional.
// One threadgroup per (token, query head); scores live in threadgroup memory.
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
                            uint gid [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint tgsize [[threads_per_threadgroup]]) {
    uint t = gid / heads;
    uint hd = gid % heads;
    if (t >= length) return;
    uint pos = startPos + t;
    uint kv = hd / (heads / kvHeads);
    uint lo = sliding && (pos + 1 > window) ? pos + 1 - window : 0;
    uint n = pos - lo + 1;
    threadgroup float scores[4096];
    threadgroup float partial[32];
    if (n > 4096) return;

    for (uint i = tid; i < n; i += tgsize) {
        uint s = lo + i;
        float acc = 0.0f;
        for (uint dd = 0; dd < d; ++dd) {
            acc += q[(t * heads + hd) * d + dd] * kCache[(s * kvHeads + kv) * d + dd];
        }
        scores[i] = acc * scale;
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
            acc += scores[i] * vCache[((lo + i) * kvHeads + kv) * d + dd];
        }
        out[(t * heads + hd) * d + dd] = acc * invSum * g;
    }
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
                       uint ch [[thread_position_in_grid]]) {
    uint histLen = kernelLen - 1;
    for (uint t = 0; t < length; ++t) {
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

// Convert FP32 activations to BF16 with round-to-nearest-even.
kernel void f32_to_bf16(device const float *src [[buffer(0)]],
                       device ushort *dst [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    uint bits = as_type<uint>(src[i]);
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

// Argmax over the vocab logits. One threadgroup; thread 0 folds the
// per-thread (value, index) pairs. Writes [maxValue, indexAsFloat].
kernel void argmax_f32(device const float *x [[buffer(0)]],
                       device float *out [[buffer(1)]],
                       constant uint &n [[buffer(2)]],
                       uint tid [[thread_position_in_threadgroup]],
                       uint tgsize [[threads_per_threadgroup]]) {
    threadgroup float vals[1024];
    threadgroup uint idxs[1024];
    float best = -INFINITY;
    uint bestI = 0;
    for (uint i = tid; i < n; i += tgsize) {
        float v = x[i];
        if (v > best) { best = v; bestI = i; }
    }
    vals[tid] = best;
    idxs[tid] = bestI;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float bv = -INFINITY;
        uint bi = 0;
        for (uint i = 0; i < tgsize; ++i) {
            if (vals[i] > bv || (vals[i] == bv && idxs[i] < bi)) { bv = vals[i]; bi = idxs[i]; }
        }
        out[0] = bv;
        out[1] = float(bi);
    }
}

// Elementwise silu(a) * b.
kernel void swiglu(device const float *a [[buffer(0)]],
                   device const float *b [[buffer(1)]],
                   device float *out [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    float v = a[i];
    out[i] = v / (1.0f + exp(-v)) * b[i];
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
