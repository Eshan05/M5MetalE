#include <metal_stdlib>
using namespace metal;

// E2M1 values indexed by the 4-bit code (sign, 2-bit exponent, 1-bit mantissa).
constant float kE2M1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                           -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

// FP8 E4M3 (FN): sign, 4-bit exponent (bias 7), 3-bit mantissa; no infinity.
inline float e4m3_to_float(uchar b) {
    uint bits = uint(b);
    float sign = ((bits >> 7) & 1u) == 1u ? -1.0f : 1.0f;
    uint exp = (bits >> 3) & 0xFu;
    float man = float(bits & 0x7u) / 8.0f;
    if (exp == 0u) {
        return sign * man * exp2(-6.0f);
    }
    return sign * (1.0f + man) * exp2(float(exp) - 7.0f);
}

// NVFP4 GEMV: y[row] = dot(dequant(w[row, :]), x).
// v0: one thread per row, dequantizing on the fly.
kernel void gemv_nvfp4(device const uint *w [[buffer(0)]],
                       device const uchar *scales [[buffer(1)]],
                       device const float *global_scale [[buffer(2)]],
                       device const float *x [[buffer(3)]],
                       device float *y [[buffer(4)]],
                       constant uint &rows [[buffer(5)]],
                       constant uint &cols [[buffer(6)]],
                       uint row [[thread_position_in_grid]]) {
    if (row >= rows) return;
    const uint words_per_row = cols / 8;
    const uint blocks_per_row = cols / 16;
    const float gscale = global_scale[0];
    float acc = 0.0f;
    for (uint b = 0; b < blocks_per_row; ++b) {
        const float s = e4m3_to_float(scales[row * blocks_per_row + b]) * gscale;
        for (uint k = 0; k < 2; ++k) {
            const uint word = w[row * words_per_row + b * 2 + k];
            for (uint j = 0; j < 8; ++j) {
                const uint nibble = (word >> (4 * j)) & 0xFu;
                acc += kE2M1[nibble] * s * x[b * 16 + k * 8 + j];
            }
        }
    }
    y[row] = acc;
}

// Multi-row threadgroup GEMV: each threadgroup computes 4 output rows, so
// every x element is loaded once and reused for all 4 rows (the input
// vector would otherwise be re-read from L2 once per row).
constant uint kRowsPerTG = 4;
constant uint kTokensPerTile = 8;

kernel void gemv_nvfp4_mr(device const uint *w [[buffer(0)]],
                         device const uchar *scales [[buffer(1)]],
                         device const float *gscale [[buffer(2)]],
                         device const float *x [[buffer(3)]],
                         device float *y [[buffer(4)]],
                         constant uint &rows [[buffer(5)]],
                         constant uint &cols [[buffer(6)]],
                         uint tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]],
                         uint tgsize [[threads_per_threadgroup]]) {
    const uint words_per_row = cols / 8;
    const uint blocks_per_row = cols / 16;
    const float g = gscale[0];
    const uint base = tg * kRowsPerTG;
    float acc[kRowsPerTG] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint wi = tid; wi < words_per_row; wi += tgsize) {
        uint word[kRowsPerTG];
        float s[kRowsPerTG];
#pragma unroll
        for (uint r = 0; r < kRowsPerTG; ++r) {
            uint row = base + r;
            bool valid = row < rows;
            word[r] = valid ? w[row * words_per_row + wi] : 0u;
            s[r] = valid ? e4m3_to_float(scales[row * blocks_per_row + (wi >> 1)]) * g : 0.0f;
        }
#pragma unroll
        for (uint j = 0; j < 8; ++j) {
            float xv = x[wi * 8 + j];
#pragma unroll
            for (uint r = 0; r < kRowsPerTG; ++r) {
                acc[r] += kE2M1[(word[r] >> (4 * j)) & 0xFu] * s[r] * xv;
            }
        }
    }
    threadgroup float partial[kRowsPerTG][32];
    const uint lane = tid % 32;
    const uint warp = tid / 32;
#pragma unroll
    for (uint r = 0; r < kRowsPerTG; ++r) {
        float a = simd_sum(acc[r]);
        if (lane == 0) partial[r][warp] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0) {
        const uint warps = (tgsize + 31) / 32;
#pragma unroll
        for (uint r = 0; r < kRowsPerTG; ++r) {
            float a = lane < warps ? partial[r][lane] : 0.0f;
            a = simd_sum(a);
            if (lane == 0 && base + r < rows) y[base + r] = a;
        }
    }
}

// Multi-token threadgroup GEMV: a tile of up to 4 tokens per dispatch, so
// each weight row is read once per tile (prefill and multi-sequence share
// this). One threadgroup computes 4 output rows for the whole tile.

kernel void gemv_nvfp4_mt(device const uint *w [[buffer(0)]],
                         device const uchar *scales [[buffer(1)]],
                         device const float *gscale [[buffer(2)]],
                         device const float *x [[buffer(3)]],
                         device float *y [[buffer(4)]],
                         constant uint &rows [[buffer(5)]],
                         constant uint &cols [[buffer(6)]],
                         constant uint &tokens [[buffer(7)]],
                         uint tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]],
                         uint tgsize [[threads_per_threadgroup]]) {
    const uint words_per_row = cols / 8;
    const uint blocks_per_row = cols / 16;
    const float g = gscale[0];
    const uint rowGroups = (rows + kRowsPerTG - 1) / kRowsPerTG;
    const uint base = (tg % rowGroups) * kRowsPerTG;
    const uint tokenStart = (tg / rowGroups) * kTokensPerTile;
    const uint tokenCount = min(tokens - tokenStart, kTokensPerTile);
    float acc[kRowsPerTG][kTokensPerTile];
#pragma unroll
    for (uint r = 0; r < kRowsPerTG; ++r)
#pragma unroll
        for (uint t = 0; t < kTokensPerTile; ++t) acc[r][t] = 0.0f;

    for (uint wi = tid; wi < words_per_row; wi += tgsize) {
        uint word[kRowsPerTG];
        float s[kRowsPerTG];
#pragma unroll
        for (uint r = 0; r < kRowsPerTG; ++r) {
            uint row = base + r;
            bool valid = row < rows;
            word[r] = valid ? w[row * words_per_row + wi] : 0u;
            s[r] = valid ? e4m3_to_float(scales[row * blocks_per_row + (wi >> 1)]) * g : 0.0f;
        }
        float xv[kTokensPerTile];
#pragma unroll
        for (uint j = 0; j < 8; ++j) {
#pragma unroll
            for (uint t = 0; t < kTokensPerTile; ++t) {
                xv[t] = t < tokenCount ? x[(tokenStart + t) * cols + wi * 8 + j] : 0.0f;
            }
#pragma unroll
            for (uint r = 0; r < kRowsPerTG; ++r) {
                float wv = kE2M1[(word[r] >> (4 * j)) & 0xFu] * s[r];
#pragma unroll
                for (uint t = 0; t < kTokensPerTile; ++t) acc[r][t] += wv * xv[t];
            }
        }
    }
    threadgroup float partial[kRowsPerTG][kTokensPerTile][32];
    const uint lane = tid % 32;
    const uint warp = tid / 32;
#pragma unroll
    for (uint r = 0; r < kRowsPerTG; ++r) {
#pragma unroll
        for (uint t = 0; t < kTokensPerTile; ++t) {
            float a = simd_sum(acc[r][t]);
            if (lane == 0) partial[r][t][warp] = a;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0) {
        const uint warps = (tgsize + 31) / 32;
#pragma unroll
        for (uint t = 0; t < kTokensPerTile; ++t) {
            if (t >= tokenCount) continue;
#pragma unroll
            for (uint r = 0; r < kRowsPerTG; ++r) {
                float a = lane < warps ? partial[r][t][lane] : 0.0f;
                a = simd_sum(a);
                if (lane == 0 && base + r < rows) y[(tokenStart + t) * rows + base + r] = a;
            }
        }
    }
}

// Expands NVFP4 (packed E2M1 + E4M3 block scales + global scale) into BF16.
// One thread per element; used to stage weights for TensorOps.
kernel void expand_nvfp4(device const uint *w [[buffer(0)]],
                         device const uchar *scales [[buffer(1)]],
                         device const float *gscale [[buffer(2)]],
                         device bfloat *out [[buffer(3)]],
                         constant uint &cols [[buffer(4)]],
                         uint i [[thread_position_in_grid]]) {
    uint row = i / cols;
    uint col = i % cols;
    uint word = w[row * (cols / 8) + col / 8];
    uint nibble = (word >> (4 * (col % 8))) & 0xFu;
    float s = e4m3_to_float(scales[row * (cols / 16) + col / 16]) * gscale[0];
    out[i] = bfloat(kE2M1[nibble] * s);
}

// Two NVFP4 matrices sharing one input vector: rows [0, rowsA) come from A,
// the rest from B. The packed/scales buffers are the concatenation of both.
kernel void gemv_nvfp4_dual(device const uint *w [[buffer(0)]],
                           device const uchar *scales [[buffer(1)]],
                           device const float *gscale [[buffer(2)]],
                           device const float *x [[buffer(3)]],
                           device float *y [[buffer(4)]],
                           constant uint &rowsA [[buffer(5)]],
                           constant uint &cols [[buffer(6)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]],
                           uint tgsize [[threads_per_threadgroup]]) {
    bool second = row >= rowsA;
    const uint words_per_row = cols / 8;
    const uint blocks_per_row = cols / 16;
    const float g = gscale[second ? 1 : 0];
    float acc = 0.0f;
    for (uint wi = tid; wi < words_per_row; wi += tgsize) {
        const float s = e4m3_to_float(scales[row * blocks_per_row + (wi >> 1)]) * g;
        const uint word = w[row * words_per_row + wi];
        for (uint j = 0; j < 8; ++j) {
            const uint nibble = (word >> (4 * j)) & 0xFu;
            acc += kE2M1[nibble] * s * x[wi * 8 + j];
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

kernel void gemv_nvfp4_tg(device const uint *w [[buffer(0)]],
                         device const uchar *scales [[buffer(1)]],
                         device const float *global_scale [[buffer(2)]],
                         device const float *x [[buffer(3)]],
                         device float *y [[buffer(4)]],
                         constant uint &rows [[buffer(5)]],
                         constant uint &cols [[buffer(6)]],
                         uint row [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]],
                         uint tgsize [[threads_per_threadgroup]]) {
    if (row >= rows) return;
    const uint words_per_row = cols / 8;
    const uint blocks_per_row = cols / 16;
    const float gscale = global_scale[0];
    float acc = 0.0f;
    for (uint wi = tid; wi < words_per_row; wi += tgsize) {
        const float s = e4m3_to_float(scales[row * blocks_per_row + (wi >> 1)]) * gscale;
        const uint word = w[row * words_per_row + wi];
        for (uint j = 0; j < 8; ++j) {
            const uint nibble = (word >> (4 * j)) & 0xFu;
            acc += kE2M1[nibble] * s * x[wi * 8 + j];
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

// Align E2M1 and E4M3 sign / exponent / mantissa fields in binary16.
// These are exact bit expansions, including the subnormals under .safe.
// Restore the two exponent biases (14 + 8) in the block multiplier.
// Products and accumulation stay in float, with single-user reduction order.
inline float4 unpackE2M1Scaled(uint packed) {
    // Multiply each byte by 1 + (1 << 12) to copy its high nibble into
    // bits 16...19. Both nibbles now occupy the low bits of half lanes.
    uint2 pair = uint2(packed & 255, (packed >> 8) & 255) * 4097u;
    return float4(as_type<half4>(((pair & 0x00070007u) << 9) | ((pair & 0x00080008u) << 12)));
}

inline float scaledBlock(uchar value, float global) {
    ushort bits = ushort(((value & 127u) << 7) | ((value & 128u) << 8));
    return float(as_type<half>(bits)) * (global * 0x1p22f);
}

inline float wordDot(uint word, float4 lo, float4 hi) {
    return dot(unpackE2M1Scaled(word), lo) + dot(unpackE2M1Scaled(word >> 16), hi);
}

// Align two E2M1 nibbles per lane, one from each half of the word.
// Keep both signs in place and shift the magnitudes to binary16 bits 9...11.
// Regroup the halves before the dots to preserve the original FP32 sum order.
template <bool UsePairs>
inline float projectionWordDot(uint word, float4 lo, float4 hi) {
#if defined(LFM_FOUR_ROWS)
    if (UsePairs) {
        const uint4 v = uint4(word) << uint4(12, 8, 4, 0);
        const uint4 bits = ((v >> 3) & 0x0e000e00u) | (v & 0x80008000u);
        const half2 a = as_type<half2>(bits.x), b = as_type<half2>(bits.y);
        const half2 c = as_type<half2>(bits.z), d = as_type<half2>(bits.w);
        return dot(float4(a.x, b.x, c.x, d.x), lo) + dot(float4(a.y, b.y, c.y, d.y), hi);
    }
#endif
    return wordDot(word, lo, hi);
}

template <uint RowsPerSIMD>
inline void simdDequantGEMV(
    device const uint2 *w, device const uchar *scales, float global,
    device const float4 *x, device float *out, uint rows, uint cols,
    uint group, uint lane, uint simd, uint size
) {
    const uint blocks = cols / 16;
    const uint base = (group * (size / 32) + simd) * RowsPerSIMD;
    float sums[RowsPerSIMD] = {};
    for (uint b = lane; b < blocks; b += 32) {
        const float4 x0 = x[b * 4];
        const float4 x1 = x[b * 4 + 1];
        const float4 x2 = x[b * 4 + 2];
        const float4 x3 = x[b * 4 + 3];
        #pragma unroll
        for (uint r = 0; r < RowsPerSIMD; ++r) {
            if (base + r < rows) {
                const uint offset = (base + r) * blocks + b;
                const uint2 word = w[offset];
                const float product = projectionWordDot<RowsPerSIMD == 4>(word.x, x0, x1)
                                    + projectionWordDot<RowsPerSIMD == 4>(word.y, x2, x3);
                sums[r] += product * (scaledBlock(scales[offset], global));
            }
        }
    }
    #pragma unroll
    for (uint r = 0; r < RowsPerSIMD; ++r) {
        float sum = simd_sum(sums[r]);
        if (lane == 0 && base + r < rows) out[base + r] = sum;
    }
}

#define SIMD_GEMV(R) \
kernel void gemv_nvfp4_s##R(device const uint2 *w [[buffer(0)]], \
                            device const uchar *scales [[buffer(1)]], \
                            device const float *global [[buffer(2)]], \
                            device const float4 *x [[buffer(3)]], \
                            device float *out [[buffer(4)]], \
                            constant uint &rows [[buffer(5)]], \
                            constant uint &cols [[buffer(6)]], \
                            uint group [[threadgroup_position_in_grid]], \
                            uint lane [[thread_index_in_simdgroup]], \
                            uint simd [[simdgroup_index_in_threadgroup]], \
                            uint size [[threads_per_threadgroup]]) { \
    simdDequantGEMV<R>(w, scales, global[0], x, out, rows, cols, group, lane, simd, size); \
}

SIMD_GEMV(1)
SIMD_GEMV(2)
SIMD_GEMV(4)
// Fuse the two feed-forward input projections and SwiGLU for one token.
// Each SIMD group computes matching rows of both matrices.
kernel void gemv_nvfp4_swiglu(device const uint2 *wA [[buffer(0)]],
                              device const uchar *sA [[buffer(1)]],
                              device const float *gA [[buffer(2)]],
                              device const float4 *x [[buffer(3)]],
                              device float *out [[buffer(4)]],
                              constant uint &rows [[buffer(5)]],
                              constant uint &cols [[buffer(6)]],
                              device const uint2 *wB [[buffer(7)]],
                              device const uchar *sB [[buffer(8)]],
                              device const float *gB [[buffer(9)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint row = group * 4 + simd;
    if (row >= rows) return;
    const uint blocks = cols / 16;
    float a = 0;
    float b = 0;
    for (uint block = lane; block < blocks; block += 32) {
        const uint offset = row * blocks + block;
        const uint2 wa = wA[offset];
        const uint2 wb = wB[offset];
        const float4 x0 = x[block * 4];
        const float4 x1 = x[block * 4 + 1];
        const float4 x2 = x[block * 4 + 2];
        const float4 x3 = x[block * 4 + 3];
        const float da = wordDot(wa.x, x0, x1) + wordDot(wa.y, x2, x3);
        const float db = wordDot(wb.x, x0, x1) + wordDot(wb.y, x2, x3);
        a += da * (scaledBlock(sA[offset], gA[0]));
        b += db * (scaledBlock(sB[offset], gB[0]));
    }
    a = simd_sum(a);
    b = simd_sum(b);
    if (lane == 0) out[row] = a / (1.0f + exp(-a)) * b;
}

// Each SIMD group computes two adjacent SwiGLU outputs. Both rows and
// both projections reuse the same 16 activations per lane. The M5 path
// dispatches four SIMD groups for each eight rows of the 7,680-wide FFN.
kernel void gemv_nvfp4_swiglu_pair(device const uint2 *wA [[buffer(0)]],
                              device const uchar *sA [[buffer(1)]],
                              device const float *gA [[buffer(2)]],
                              device const float4 *x [[buffer(3)]],
                              device float *out [[buffer(4)]],
                              constant uint &rows [[buffer(5)]],
                              constant uint &cols [[buffer(6)]],
                              device const uint2 *wB [[buffer(7)]],
                              device const uchar *sB [[buffer(8)]],
                              device const float *gB [[buffer(9)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint base = (group * 4 + simd) * 2;
    const uint blocks = cols / 16;
    float a[2] = {}, b[2] = {};
    for (uint block = lane; block < blocks; block += 32) {
        const float4 x0 = x[block * 4];
        const float4 x1 = x[block * 4 + 1];
        const float4 x2 = x[block * 4 + 2];
        const float4 x3 = x[block * 4 + 3];
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            const uint offset = (base + j) * blocks + block;
            const uint2 wa = wA[offset];
            const uint2 wb = wB[offset];
            a[j] += (projectionWordDot<true>(wa.x, x0, x1) + projectionWordDot<true>(wa.y, x2, x3))
                    * scaledBlock(sA[offset], gA[0]);
            b[j] += (projectionWordDot<true>(wb.x, x0, x1) + projectionWordDot<true>(wb.y, x2, x3))
                    * scaledBlock(sB[offset], gB[0]);
        }
    }
    #pragma unroll
    for (uint j = 0; j < 2; ++j) {
        float u = simd_sum(a[j]);
        float v = simd_sum(b[j]);
        if (lane == 0) out[base + j] = u / (1.0f + exp(-u)) * v;
    }
}

// Up to four independent next-token rows. Dequantize each weight block once,
// keeping the lane partition and accumulation order of single-user decode.
// Specialize for the live width so partial batches never project duplicate
// rows. Gated pairs w1 and w3 at the same
// output index and applies SwiGLU after both SIMD reductions.
template<uint Width, bool Gated, bool Even = false>
inline void projected(
    device const uint2 *weights, device const uchar *scales, device const float *global,
    device const float4 *x, device float *out, uint rows, uint cols,
    device const uint2 *other, device const uchar *otherScales, device const float *otherGlobal,
    uint group, uint simd, uint lane, uint size
) {
    const uint blocks = cols / 16;
    constexpr uint NR = 2;
    const uint first = (group * (size/32) + simd) * (Gated ? 1 : NR);
    if (first >= rows) return;
    float acc[NR][Width] = {};
    for (uint b = lane; b < blocks; b += 32) {
        float4 v[Width][4];
        #pragma unroll
        for (uint i = 0; i < Width; ++i) {
            device const float4 *src = x + (i * blocks + b) * 4;
            #pragma unroll
            for (uint j = 0; j < 4; ++j) v[i][j] = src[j];
        }
        #pragma unroll
        for (uint r = 0; r < NR; ++r) {
            const uint offset = (Gated ? first : Even ? first + r : min(first + r, rows - 1)) * blocks + b;
            const uint2 word = Gated && r == 1 ? other[offset] : weights[offset];
            const float scale = Gated && r == 1 ? scaledBlock(otherScales[offset], otherGlobal[0]) : scaledBlock(scales[offset], global[0]);
            const float4 a = unpackE2M1Scaled(word.x), c = unpackE2M1Scaled(word.x >> 16);
            const float4 d = unpackE2M1Scaled(word.y), e = unpackE2M1Scaled(word.y >> 16);
            #pragma unroll
            for (uint i = 0; i < Width; ++i) {
                acc[r][i] += ((dot(a,v[i][0]) + dot(c,v[i][1])) + (dot(d,v[i][2]) + dot(e,v[i][3]))) * scale;
            }
        }
    }
    if (Gated) {
        #pragma unroll
        for (uint i = 0; i < Width; ++i) {
            float a = simd_sum(acc[0][i]), b = simd_sum(acc[1][i]);
            if (lane == 0) out[i * rows + first] = a / (1.0f + exp(-a)) * b;
        }
        return;
    }
    #pragma unroll
    for (uint r = 0; r < NR; ++r) {
        #pragma unroll
        for (uint i = 0; i < Width; ++i) {
            float value = simd_sum(acc[r][i]);
            if (lane == 0 && (Even || first + r < rows)) out[i * rows + first + r] = value;
        }
    }
}

kernel void gemv_nvfp4_batch(device const uint2 *weights [[buffer(0)]],
                             device const uchar *scales [[buffer(1)]],
                             device const float *global [[buffer(2)]],
                             device const float4 *x [[buffer(3)]],
                             device float *out [[buffer(4)]],
                             constant uint &rows [[buffer(5)]],
                             constant uint &cols [[buffer(6)]],
                             constant uint &count [[buffer(7)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]], uint size [[threads_per_threadgroup]]) {
    if (count == 2) projected<2, false>(weights, scales, global, x, out, rows, cols,
                            weights, scales, global, group, simd, lane, size);
    else if (count == 3) projected<3, false>(weights, scales, global, x, out, rows, cols,
                            weights, scales, global, group, simd, lane, size);
    else if (count == 4) projected<4, false>(weights, scales, global, x, out, rows, cols,
                            weights, scales, global, group, simd, lane, size);
}

kernel void gemv_nvfp4_four(device const uint2 *weights [[buffer(0)]],
                             device const uchar *scales [[buffer(1)]],
                             device const float *global [[buffer(2)]],
                             device const float4 *x [[buffer(3)]],
                             device float *out [[buffer(4)]],
                             constant uint &rows [[buffer(5)]],
                             constant uint &cols [[buffer(6)]],
                             constant uint &count [[buffer(7)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]], uint size [[threads_per_threadgroup]]) {
    if (count != 4 || rows % 2 != 0) return;
    projected<4, false, true>(weights, scales, global, x, out, rows, cols,
                            weights, scales, global, group, simd, lane, size);
}

kernel void gemv_nvfp4_batch_gate(device const uint2 *weights [[buffer(0)]],
                             device const uchar *scales [[buffer(1)]],
                             device const float *global [[buffer(2)]],
                             device const float4 *x [[buffer(3)]],
                             device float *out [[buffer(4)]],
                             constant uint &rows [[buffer(5)]],
                             constant uint &cols [[buffer(6)]],
                             constant uint &count [[buffer(7)]],
                             device const uint2 *other [[buffer(8)]],
                             device const uchar *otherScales [[buffer(9)]],
                             device const float *otherGlobal [[buffer(10)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]], uint size [[threads_per_threadgroup]]) {
    if (count == 2) projected<2, true>(weights, scales, global, x, out, rows, cols,
                            other, otherScales, otherGlobal, group, simd, lane, size);
    else if (count == 3) projected<3, true>(weights, scales, global, x, out, rows, cols,
                            other, otherScales, otherGlobal, group, simd, lane, size);
}

kernel void gemv_nvfp4_four_gate(device const uint2 *weights [[buffer(0)]],
                             device const uchar *scales [[buffer(1)]],
                             device const float *global [[buffer(2)]],
                             device const float4 *x [[buffer(3)]],
                             device float *out [[buffer(4)]],
                             constant uint &rows [[buffer(5)]],
                             constant uint &cols [[buffer(6)]],
                             constant uint &count [[buffer(7)]],
                             device const uint2 *other [[buffer(8)]],
                             device const uchar *otherScales [[buffer(9)]],
                             device const float *otherGlobal [[buffer(10)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]], uint size [[threads_per_threadgroup]]) {
    if (count != 4) return;
    projected<4, true>(weights, scales, global, x, out, rows, cols,
                            other, otherScales, otherGlobal, group, simd, lane, size);
}


// Adjacent groups consume the same activation. Disjoint destinations, same lane order.
kernel void project_qkvg(device const float4 *x [[buffer(0)]],
    device const uint2 *qw [[buffer(1)]], device const uchar *qs [[buffer(2)]],
    device const float *qg [[buffer(3)]], device float *qy [[buffer(4)]],
    device const uint2 *kw [[buffer(5)]], device const uchar *ks [[buffer(6)]],
    device const float *kg [[buffer(7)]], device float *ky [[buffer(8)]],
    device const uint2 *vw [[buffer(9)]], device const uchar *vs [[buffer(10)]],
    device const float *vg [[buffer(11)]], device float *vy [[buffer(12)]],
    device const uint2 *gw [[buffer(13)]], device const uchar *gs [[buffer(14)]],
    device const float *gg [[buffer(15)]], device float *gy [[buffer(16)]],
    uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint warp [[simdgroup_index_in_threadgroup]]) {
    if (group < 512) {
        simdDequantGEMV<1>(qw,qs,qg[0],x,qy,2048,2048,group,lane,warp,128);
        return;
    }
    if (group < 640) {
        simdDequantGEMV<1>(kw,ks,kg[0],x,ky,512,2048,group-512,lane,warp,128);
        return;
    }
    if (group < 768) {
        simdDequantGEMV<1>(vw,vs,vg[0],x,vy,512,2048,group-640,lane,warp,128);
        return;
    }
    if (group < 772) {
        simdDequantGEMV<1>(gw,gs,gg[0],x,gy,16,2048,group-768,lane,warp,128);
        return;
    }
}
