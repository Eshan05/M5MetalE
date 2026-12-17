#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// Text heads are 256-wide (two KV heads, local) or 512-wide (one KV head,
// global). Form a bounded slab of scores across the four heads. Only the
// keys overlapping the slab's receptive field participate in either GEMM.
kernel void eg_scores(device bfloat *queries, device bfloat *keys, device float *scores,
                      constant uint &d, constant uint &first, constant uint &rows,
                      constant uint &base, constant uint &cols,
                      uint g [[threadgroup_position_in_grid]]) {
    uint col = g % (cols/32) * 32, tile = g / (cols/32);
    uint row = tile % (rows/32) * 32, head = tile / (rows/32);
    uint kv = head/(d/128);
    auto q = tensor(queries + ((first+row)*4+head)*d, dextents<int,2>{int(d),32},
                    array<int,2>{1,int(4*d)});
    auto k = tensor(keys + (base+col)*512 + kv*d, dextents<int,2>{int(d),32},
                    array<int,2>{1,512});
    auto s = tensor(scores + (head*rows+row)*cols+col, dextents<int,2>{32,32},
                    array<int,2>{1,int(cols)});
    constexpr auto desc = matmul2d_descriptor(32,32,dynamic_length_v<int>,false,true);
    matmul2d<desc, execution_simdgroup> op;
    op.run(q,k,s);
}

kernel void eg_probabilities(device const float *scores, device half *weights,
                             constant uint &d, constant uint &first, constant uint &rows,
                             constant uint &base, constant uint &cols, constant uint &tokens,
                             uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint query = first + g%rows;
    uint lo = d==256 && query>513 ? query-513 : 0;
    uint hi = d==256 ? min(tokens,query+514) : tokens;
    uint start = g*cols;
    float top = -INFINITY;
    for (uint i=lane; i<cols; i+=32) {
        if (base+i>=lo && base+i<hi) top=max(top,scores[start+i]);
    }
    top=simd_max(top);
    float sum = 0;
    for (uint i=lane; i<cols; i+=32) {
        if (base+i>=lo && base+i<hi) sum+=exp(scores[start+i]-top);
    }
    float inv = 1.0f/simd_sum(sum);
    for (uint i=lane; i<cols; i+=32) {
        weights[start+i] = base+i>=lo && base+i<hi ? half(exp(scores[start+i]-top)*inv) : half(0);
    }
}

kernel void eg_values(device half *weights, device half *values, device float *context,
                      constant uint &d, constant uint &first, constant uint &rows,
                      constant uint &base, constant uint &cols,
                      uint g [[threadgroup_position_in_grid]]) {
    uint col = g % (d/32) * 32, tile = g / (d/32);
    uint row = tile % (rows/32) * 32, head = tile / (rows/32);
    uint kv = head/(d/128);
    auto p = tensor(weights + (head*rows+row)*cols, dextents<int,2>{int(cols),32},
                    array<int,2>{1,int(cols)});
    auto v = tensor(values + base*512 + kv*d + col, dextents<int,2>{32,int(cols)},
                    array<int,2>{1,512});
    auto y = tensor(context + ((first+row)*4+head)*d+col, dextents<int,2>{32,32},
                    array<int,2>{1,int(4*d)});
    constexpr auto desc = matmul2d_descriptor(32,32,dynamic_length_v<int>);
    matmul2d<desc, execution_simdgroup> op;
    op.run(p,v,y);
}
