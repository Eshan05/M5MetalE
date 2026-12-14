// Appended to nvfp4_gemv.metal in the isolated benchmark only.
// One SIMD handles R consecutive rows. R=1 groups four SIMDs per winner.
template<uint R>
kernel void selectRows(device const uint2 *w [[buffer(0)]],
                       device const uchar *scales [[buffer(1)]],
                       device const float *global [[buffer(2)]],
                       device const float4 *x [[buffer(3)]],
                       device float2 *out [[buffer(4)]],
                       constant uint &rows [[buffer(5)]],
                       constant uint &cols [[buffer(6)]],
                       constant uint *skip [[buffer(7)]],
                       constant uint &count [[buffer(8)]],
                       uint group [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint blocks = cols / 16, base = R == 1 ? group * 4 + simd : group * R;
    float sums[R] = {};
    for (uint b = lane; b < blocks; b += 32) {
        float4 x0 = x[4*b], x1 = x[4*b+1], x2 = x[4*b+2], x3 = x[4*b+3];
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            uint offset = (base + r) * blocks + b;
            uint2 packed = w[offset];
            float product = projectionWordDot<R == 4>(packed.x, x0, x1)
                          + projectionWordDot<R == 4>(packed.y, x2, x3);
            sums[r] += product * scaledBlock(scales[offset], global[0]);
        }
    }
    // The host checks that R divides rows. Match strict > and the first ID on ties.
    float2 best = float2(-INFINITY, -1);
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        float score = simd_sum(sums[r]);
        for (uint i = 0; i < count; ++i)
            if (skip[i] == base + r) score = -INFINITY;
        if (score > best.x) best = float2(score, float(base + r));
    }
    if (R == 1) {
        threadgroup float2 winners[4];
        if (lane == 0) winners[simd] = best;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0 && lane == 0) {
            for (uint j = 1; j < 4; ++j)
                if (winners[j].x > best.x) best = winners[j];
            out[group] = best;
        }
    } else if (lane == 0) out[group] = best;
}

#define SELECT(R) template [[host_name("select" #R)]] kernel void selectRows<R>( \
    device const uint2 *, device const uchar *, device const float *, device const float4 *, \
    device float2 *, constant uint &, constant uint &, constant uint *, constant uint &, uint, uint, uint);
SELECT(1)
SELECT(2)
SELECT(4)

inline float2 better(float2 a, float2 b) {
    return b.x > a.x || (a.x == b.x && b.y < a.y) ? b : a;
}

// A single group scans the 32k or 64k local winners in parallel.
kernel void finishWinner(device const float2 *in [[buffer(0)]],
                         device float2 *out [[buffer(1)]],
                         constant uint &n [[buffer(2)]],
                         uint tid [[thread_position_in_threadgroup]]) {
    float2 best = float2(-INFINITY, -1);
    for (uint i = tid; i < n; i += 256) best = better(best, in[i]);
    float score = simd_max(best.x);
    float id = simd_min(score == best.x ? best.y : INFINITY);
    threadgroup float2 partial[8];
    if (tid % 32 == 0) partial[tid / 32] = float2(score, id);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float2 result = partial[0];
        for (uint i = 1; i < 8; ++i) result = better(result, partial[i]);
        out[0] = result;
    }
}
