#include <metal_stdlib>
using namespace metal;

// A page has 16 aligned vectors, then 16 sets of four half scales.
// Both regions and the page stride are multiples of 128 bytes.
constant uint pageRows = 16;
constant uint vectorBytes = 128;
constant uint scaleBytes = 4 * sizeof(half);
constant uint pageBytes = pageRows * (vectorBytes + scaleBytes);

inline uint dataOffset(uint row) {
    return (row / pageRows) * pageBytes + (row % pageRows) * vectorBytes;
}
inline uint scaleOffset(uint row) {
    return (row / pageRows) * pageBytes + pageRows * vectorBytes + (row % pageRows) * scaleBytes;
}

template <uint Share, bool Quantized>
inline void grouped_kv(
    device const float4 *queries, device const uchar *keys, device const uchar *values,
    device float4 *partial, device float2 *stats, uint heads, uint kvHeads, uint first,
    uint count, uint tile, uint group, uint lane, uint warp,
    threadgroup float4 *numerators, threadgroup float2 *positions
) {
    uint groups = heads / Share;
    uint q0 = group % groups * Share;
    uint kv = q0 / (heads / kvHeads);
    uint chunk = group / groups;
    uint base = first + chunk * tile;
    uint end = min(base + tile, first + count);
    float4 q[Share], cumulative[Share];
    float maximum[Share], sum[Share];
    for (uint i = 0; i < Share; ++i) {
        q[i] = queries[(q0 + i) * 32 + lane] * 0.08838834764831844f;
        cumulative[i] = float4(0);
        maximum[i] = -INFINITY;
        sum[i] = 0;
    }
    for (uint token = base + warp; token < end; token += 4) {
        uint row = token * kvHeads + kv;
        float4 k, v;
        if (Quantized) {
            uint address = dataOffset(row);
            const device char4 *packedK = (const device char4 *)(keys + address);
            const device char4 *packedV = (const device char4 *)(values + address);
            const device half *scaleK = (const device half *)(keys + scaleOffset(row));
            const device half *scaleV = (const device half *)(values + scaleOffset(row));
            k = float4(packedK[lane]) * float(scaleK[lane / 8]);
            v = float4(packedV[lane]) * float(scaleV[lane / 8]);
        } else {
            k = float4(((const device half4 *)keys)[row * 32 + lane]);
            v = float4(((const device half4 *)values)[row * 32 + lane]);
        }
        for (uint i = 0; i < Share; ++i) {
            float score = simd_sum(dot(q[i], k));
            const float decay = exp(-abs(score - maximum[i]));
            const bool increases = score > maximum[i];
            const float prev = increases ? decay : 1.0f;
            const float next = increases ? 1.0f : decay;
            cumulative[i] = cumulative[i] * prev + v * next;
            sum[i] = sum[i] * prev + next;
            maximum[i] = max(maximum[i], score);
        }
    }
    for (uint i = 0; i < Share; ++i) {
        numerators[(i * 4 + warp) * 32 + lane] = cumulative[i];
        if (lane == 0) positions[i * 4 + warp] = float2(maximum[i], sum[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp >= Share) return;
    threadgroup float2 *p = positions + warp * 4;
    const float peak = max(max(p[0].x,p[1].x), max(p[2].x,p[3].x));
    float4 total(0);
    float denominator = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        float weight = exp(p[i].x - peak);
        denominator += p[i].y * weight;
        total += numerators[(warp * 4 + i) * 32 + lane] * weight;
    }
    const uint index = chunk * heads + q0 + warp;
    if (lane == 0) stats[index] = float2(peak,denominator);
    partial[index * 32 + lane] = total;
}

#define ENTRY(F, S, Quant) \
kernel void F(device const float4 *q [[buffer(0)]], device const uchar *k [[buffer(1)]], \
              device const uchar *v [[buffer(2)]], device float4 *partial [[buffer(3)]], \
              device float2 *stats [[buffer(4)]], constant uint &heads [[buffer(5)]], \
              constant uint &kv [[buffer(6)]], constant uint &first [[buffer(7)]], \
              constant uint &n [[buffer(8)]], constant uint &tile [[buffer(9)]], \
              uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], \
              uint warp [[simdgroup_index_in_threadgroup]]) { \
    threadgroup float4 numerators[S * 4 * 32]; \
    threadgroup float2 positions[S * 4]; \
    grouped_kv<S, Quant>(q,k,v,partial,stats,heads,kv,first,n,tile,group,lane,warp,numerators,positions); \
}

// Each KV head serves four queries in LFM3 Omni. The paired and quad paths
// share vector loads while maintaining independent softmax state per query.
ENTRY(attention_gqa_f16, 2, false)
ENTRY(attention_gqa_q8, 2, true)
ENTRY(attention_gqa4_q8, 4, true)
ENTRY(attention_q8, 1, true)

inline void store_vector(float4 x, device uchar *out, uint row, uint lane) {
    float mx = max(max(abs(x.x), abs(x.y)), max(abs(x.z), abs(x.w)));
    mx = max(mx, simd_shuffle_xor(mx, 4));
    mx = max(mx, simd_shuffle_xor(mx, 2));
    mx = max(mx, simd_shuffle_xor(mx, 1));
    const half scale = half(max(mx / 127.0f, 0.00000006f));
    device char4 *packed = (device char4 *)(out + dataOffset(row));
    packed[lane] = char4(clamp(rint(x / float(scale)), -127.0f, 127.0f));
    if (lane % 8 == 0) {
        device half *scales = (device half *)(out + scaleOffset(row));
        scales[lane / 8] = scale;
    }
}

kernel void cache_pack_q8(device const float4 *src [[buffer(0)]], device uchar *out [[buffer(1)]],
                 constant uint &first [[buffer(2)]], uint localRow [[threadgroup_position_in_grid]],
                 uint lane [[thread_index_in_simdgroup]]) {
    const uint row = first + localRow;
    const float4 x = src[localRow * 32 + lane];
    store_vector(x, out, row, lane);
}

// TensorOps prefill consumes half values. The last tile may include padding.
kernel void cache_unpack_q8(device const uchar *packed [[buffer(0)]],
                            device half4 *out [[buffer(1)]],
                            constant uint &vectors [[buffer(2)]],
                            uint i [[thread_position_in_grid]]) {
    if (i >= vectors) {
        out[i] = half4(0.0h);
        return;
    }
    const uint row = i / 32;
    const uint lane = i % 32;
    const device uchar *block = packed + dataOffset(row);
    const device char4 *values = (const device char4 *)block;
    const device half *scales = (const device half *)(packed + scaleOffset(row));
    out[i] = half4(values[lane]) * scales[lane / 8];
}
