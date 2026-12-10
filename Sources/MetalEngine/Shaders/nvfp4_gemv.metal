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
                         constant uint &tokenStart [[buffer(7)]],
                         constant uint &tokenCount [[buffer(8)]],
                         uint tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]],
                         uint tgsize [[threads_per_threadgroup]]) {
    const uint words_per_row = cols / 8;
    const uint blocks_per_row = cols / 16;
    const float g = gscale[0];
    const uint base = tg * kRowsPerTG;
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
