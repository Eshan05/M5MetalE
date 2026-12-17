// Compiled after the shared NVFP4 helpers. The compact path has one SIMD
// group per tile and no inactive rows outside the padded workspace.
#ifdef EG_DIRECT
using QueryProduct = matmul2d<matmul2d_descriptor(QUERY_ROWS, TILE_COLUMNS, BLOCK_K, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup>;

// The vectorized load below needs aligned runs of four adjacent FP4 codes.
// Check that property for both tile shapes as they are compiled. No fixed
// mapping between SIMD lane and matrix row is assumed.
kernel void eg_check_layout(device uint *ok, uint lane [[thread_index_in_simdgroup]]) {
    QueryProduct op;
    auto rhs = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    bool valid = rhs.get_capacity() * 32 == TILE_COLUMNS * BLOCK_K && rhs.get_capacity() % 4 == 0;
    for (int j = 0; j + 3 < rhs.get_capacity(); j += 4) {
        auto start = rhs.get_multidimensional_index(rhs.begin() + j);
        valid = valid && start[0] % 4 == 0;
        for (int i = 1; i < 4; ++i) {
            auto pos = rhs.get_multidimensional_index(rhs.begin() + j + i);
            valid = valid && pos[0] == start[0] + i && pos[1] == start[1];
        }
    }
    ok[lane] = valid;
}

inline auto eg_tile(device const ushort *weights, device const uchar *scales, float global,
                    device bfloat *input, int K, uint m, uint n) {
    constexpr int M = QUERY_ROWS, N = TILE_COLUMNS, bk = BLOCK_K;
    QueryProduct op;
    auto a0 = tensor(input + m*M*K, dextents<int,2>{bk,M}, array<int,2>{1,K});
    auto rhs = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = op.get_destination_cooperative_tensor<decltype(a0), decltype(rhs), float>();
    for (int i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    for (int k = 0; k < K; k += bk) {
        for (int j = 0; j < rhs.get_capacity(); j += 4) {
            auto xy = rhs.get_multidimensional_index(rhs.begin() + j);
            uint row = n*N + xy[1], col = k + xy[0];
            ushort word = weights[row*(K/4) + col/4];
            float scale = e4m3_to_float(scales[row*(K/16) + col/16]) * (global * 0x1p14f);
            // Same E2M1 to binary16 bit placement as expand8. Round to BF16
            // once, directly into the right operand, with FP32 accumulation.
            ushort4 bits = ushort4(word) << ushort4(12,8,4,0);
            ushort4 halfBits = ((bits >> 3) & ushort(0xe00)) | (bits & ushort(0x8000));
            bfloat4 v = bfloat4(float4(as_type<half4>(halfBits)) * scale);
            for (int i = 0; i < 4; ++i) rhs[j+i] = v[i];
        }
        auto a = tensor(input + m*M*K + k, dextents<int,2>{bk,M}, array<int,2>{1,K});
        op.run(a, rhs, acc);
    }
    return acc;
}

kernel void eg_project(device const ushort *w, device const uchar *s, device const float *g,
                       device bfloat *input, device float *out, constant uint &K,
                       constant uint &N, constant uint &tiles, uint group [[threadgroup_position_in_grid]]) {
    uint m = group % tiles, n = group / tiles;
    auto acc = eg_tile(w, s, *g, input, K, m, n);
    auto c = tensor(out + m*QUERY_ROWS*N + n*TILE_COLUMNS, dextents<int,2>{TILE_COLUMNS,QUERY_ROWS},
                    array<int,2>{1,int(N)});
    acc.store(c);
}
#endif

// Q/K/V and gate/up share an input, but each matrix has its own scale.
kernel void eg_parallel(device bfloat *input,
      device const uint *w0, device const uchar *s0, device const float *g0, device float *y0,
      device const uint *w1, device const uchar *s1, device const float *g1, device float *y1,
      device const uint *w2, device const uchar *s2, device const float *g2, device float *y2,
      constant uint &n, constant uint &tiles, constant uint &qkv,
      uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint cols = TILE_COLUMNS;
    // Consecutive column tiles span Q | K | V or gate | up. Only Q can
    // have a different width from the other matrices in its dispatch.
    uint which = group / tiles;
    uint m = group % tiles;
    uint split = n/cols;
    uint size = which < split || !qkv ? n : 512;
    uint idx = which < split ? 0 : (which < split + size/cols ? 1 : 2);
    uint column = idx == 0 ? which : which - split - (idx-1)*(size/cols);
    device const uint *w = idx == 0 ? w0 : (idx == 1 ? w1 : w2);
    device const uchar *s = idx == 0 ? s0 : (idx == 1 ? s1 : s2);
    float g = idx == 0 ? *g0 : (idx == 1 ? *g1 : *g2);
    device float *y = idx == 0 ? y0 : (idx == 1 ? y1 : y2);
#ifdef EG_DIRECT
    auto acc = eg_tile((device const ushort *)w, s, g, input, 512, m, column);
#else
    threadgroup bfloat buf[cols][BLOCK_K];
    auto acc = project_tile(w,s,g,input,buf,512,m,column,lane,32,true);
#endif
    auto c = tensor(y + m*QUERY_ROWS*size + column*cols, dextents<int,2>{TILE_COLUMNS,QUERY_ROWS}, array<int,2>{1,int(size)});
    acc.store(c);
}
