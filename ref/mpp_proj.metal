#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// NVFP4 element decode (same tables as the GEMV kernels).
constant float kE2M1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                           -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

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

// Fused NVFP4 projection with cooperative FP32 accumulation.
// BK=64: one E4M3 scale and two packed words per 16-element block.
kernel void proj_nvfp4(device const uint *w [[buffer(0)]],
                       device const uchar *scales [[buffer(1)]],
                       device const float *gscale [[buffer(2)]],
                       device bfloat *A [[buffer(3)]],
                       device float *C [[buffer(4)]],
                       constant uint &Kc [[buffer(5)]],
                       constant uint &Nc [[buffer(6)]],
                       constant uint &tilesM [[buffer(7)]],
                       constant uint &yOffset [[buffer(8)]],
                       uint tgid [[threadgroup_position_in_grid]],
                       uint tid [[thread_position_in_threadgroup]],
                       uint tgsize [[threads_per_threadgroup]]) {
    constexpr int s = 32;
    constexpr int bk = 64;
    const int K = int(Kc), N = int(Nc);
    const uint tm = tgid % tilesM, tn = tgid / tilesM;
    threadgroup bfloat wTile[s][bk];
    auto a0 = tensor(A + tm * s * K, dextents<int, 2>{bk, s}, array<int, 2>{1, K});
    auto b = tensor(&wTile[0][0], dextents<int, 2>{bk, s}, array<int, 2>{1, bk});
    auto c = tensor(C + yOffset + tm * s * N + tn * s, dextents<int, 2>{s, s}, array<int, 2>{1, N});
    constexpr auto desc = matmul2d_descriptor(s, s, bk, false, true, false,
                                               matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(a0), decltype(b), float>();
    for (int i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    const float g = gscale[0];
    for (int k0 = 0; k0 < K; k0 += bk) {
        constexpr uint blocksPerRow = bk / 16;
        for (uint block = tid; block < s * blocksPerRow; block += tgsize) {
            uint r = block / blocksPerRow;
            uint offset = (block % blocksPerRow) * 16;
            uint row = tn * s + r;
            uint kk = uint(k0) + offset;
            float sc = e4m3_to_float(scales[row * (K / 16) + kk / 16]) * g;
            uint first = w[row * (K / 8) + kk / 8];
            uint second = w[row * (K / 8) + kk / 8 + 1];
#pragma unroll
            for (uint j = 0; j < 8; ++j) {
                wTile[r][offset + j] = bfloat(kE2M1[(first >> (4 * j)) & 0xFu] * sc);
                wTile[r][offset + 8 + j] = bfloat(kE2M1[(second >> (4 * j)) & 0xFu] * sc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto a = tensor(A + tm * s * K + k0, dextents<int, 2>{bk, s}, array<int, 2>{1, K});
        op.run(a, b, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    acc.store(c);
}

// C[M,N] = A[M,K] * B[K,N] with B given as the [N,K] checkpoint layout.
kernel void proj(device bfloat *A [[buffer(0)]],
                 device bfloat *B [[buffer(1)]],
                 device float *C [[buffer(2)]],
                 constant uint &Kc [[buffer(3)]],
                 constant uint &Nc [[buffer(4)]],
                 constant uint &tilesM [[buffer(5)]],
                 uint tgid [[threadgroup_position_in_grid]]) {
    constexpr int s = 32;
    const int K = int(Kc), N = int(Nc);
    const uint tm = tgid % tilesM, tn = tgid / tilesM;
    auto a = tensor(A + tm * s * K, dextents<int, 2>{K, s}, array<int, 2>{1, K});
    auto b = tensor(B + tn * s * K, dextents<int, 2>{K, s}, array<int, 2>{1, K});
    auto c = tensor(C + tm * s * N + tn * s, dextents<int, 2>{s, s}, array<int, 2>{1, N});
    constexpr auto desc = matmul2d_descriptor(s, s, dynamic_length_v<int>, false, true);
    matmul2d<desc, execution_simdgroup> op;
    op.run(a, b, c);
}
