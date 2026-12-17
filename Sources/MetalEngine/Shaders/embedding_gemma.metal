#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// MPP projections output float. Round back to the checkpoint activation
// dtype at layer boundaries, keeping reductions and softmax in float.
inline float bf(float x) { return float(bfloat(x)); }

kernel void eg_pack(device const float *x, device bfloat *out,
                    uint i [[thread_position_in_grid]]) { out[i] = bfloat(x[i]); }

kernel void eg_norm(device const float *x, device float *out, device const bfloat *weights,
                    constant uint &width, constant uint &weighted,
                    uint r [[threadgroup_position_in_grid]], uint i [[thread_index_in_simdgroup]]) {
    uint start = r * width;
    float ss = 0;
    for (uint j=i; j<width; j+=32) {
        float a = bf(x[start+j]);
        ss += a*a;
    }
    float inv = rsqrt(simd_sum(ss) / float(width) + 1e-6f);
    for (uint j=i; j<width; j+=32)
        out[start+j] = bf(bf(x[start+j])*inv*(weighted ? float(weights[j]) : 1.0f));
}

// A 64-channel vision head fits in one SIMD group. Keep the original RMS
// reduction order and BF16 rounding points before writing FP16 attention tiles.
kernel void eg_vision_head(device const float *x, device half *out, device const bfloat *weights,
                           constant uint &rows, constant uint &grid,
                           uint r [[threadgroup_position_in_grid]], uint i [[thread_index_in_simdgroup]]) {
    uint base = r * 64;
    if (r >= rows) {
        out[base+i] = out[base+i+32] = half(0);
        return;
    }
    float a = bf(x[base+i]), b = bf(x[base+i+32]);
    float inv = rsqrt(simd_sum(a*a + b*b) / 64.0f + 1e-6f);
    if (!grid) {
        // V uses unweighted RMSNorm without rotation.
        out[base+i] = half(bf(a*inv));
        out[base+i+32] = half(bf(b*inv));
        return;
    }
    // Q and K each rotate two 32-channel axes. Pair lanes 16 apart
    // within the same axis, after normalizing over the complete head.
    float u = bf(a * inv * float(weights[i]));
    float v = bf(b * inv * float(weights[i+32]));
    uint token = r / 12;
    float freq = pow(100.0f, -float(i % 16) / 16.0f);
    float2 angle = float2(token % grid, token / grid) * freq;
    float2 pair = float2(u,v);
    float2 other = simd_shuffle_xor(pair, 16);
    float2 rotated = pair * cos(angle) + (i < 16 ? -other : other) * sin(angle);
    out[base+i] = half(bf(rotated.x));
    out[base+i+32] = half(bf(rotated.y));
}

// Compact sequences fit inside the local window. Both head types use
// their own sequence boundaries even when multiple requests share a tile.
template<uint D, typename Output>
inline void attend(device const float *q, device const float *k, device const float *v,
                   device Output *out, uint2 span, uint r, uint lane) {
    constexpr uint W=D/32;
    uint head=(r%4)/(D/128);
    uint lo=span.x;
    uint hi=span.y;
    float query[W], acc[W]={};
    for(uint j=0;j<W;++j) query[j]=q[r*D+lane+j*32];
    float sum=0, top=-INFINITY;
    for(uint t=lo;t<hi;++t) {
        uint start=t*512+head*D+lane;
        float s=0;
        for(uint j=0;j<W;++j) s+=query[j]*k[start+j*32];
        s=simd_sum(s);
        float decay=exp(-abs(top-s)), prev=s>top?decay:1, next=s>top?1:decay;
        for(uint j=0;j<W;++j) acc[j]=prev*acc[j]+next*v[start+j*32];
        sum=sum*prev+next;
        top=max(top,s);
    }
    for(uint j=0;j<W;++j) out[r*D+lane+j*32]=Output(bf(acc[j]/sum));
}
kernel void eg_attention(device const float *q, device const float *k, device const float *v,
                         device float *out, device const uint2 *bounds, constant uint &n, constant uint &dim,
                         constant uint &grouped,
                         uint r [[threadgroup_position_in_grid]], uint i [[thread_index_in_simdgroup]]) {
    uint2 span = grouped ? bounds[r/4] : uint2(0,n);
    if(dim==256) attend<256>(q,k,v,out,span,r,i);
    else attend<512>(q,k,v,out,span,r,i);
}
kernel void eg_residual(device float *x, device const float *branch, device const bfloat *scalar,
                        constant uint &scaled, uint i [[thread_position_in_grid]]) {
    float h=bf(x[i]+branch[i]);
    x[i]=scaled?bf(h*float(scalar[0])):h;
}
kernel void eg_position(device float *x, device const bfloat *table, constant uint &grid,
                        uint i [[thread_position_in_grid]]) {
    uint patch=i/768, c=i%768;
    x[i]=bf(bf(bf(x[i])+float(table[(patch%grid)*768+c]))+
            float(table[(10240+patch/grid)*768+c]));
}
kernel void eg_pool(device const float *x, device float *out, constant uint &grid,
                    uint i [[thread_position_in_grid]]) {
    uint p=i/768, w=grid/3;
    uint start=((p/w)*3*grid+(p%w)*3)*768+i%768;
    float v=0;
    for(uint y=0;y<3;++y) for(uint j=0;j<3;++j) v+=x[start+(y*grid+j)*768];
    out[i]=bf(bf(v/9)*sqrt(768.0f));
}

// Write BF16 directly into the next GEMM operand. Both rounding points
// match the separate GeGLU and packing steps.
inline bfloat gated(float x, float up) {
    float t=bf(x);
    // Clamp before Metal tanh overflows on large PLE gates.
    float gelu=0.5f*t*(1.0f+tanh(clamp(0.79788456f*t*(1.0f+0.044715f*t*t),-10.0f,10.0f)));
    return bfloat(bf(gelu)*bf(up));
}
kernel void eg_gate_pack(device const float *x, device const float *up, device bfloat *out,
                         constant uint &stride, constant uint &offset, uint i [[thread_position_in_grid]]) {
    out[i]=gated(x[i],up[stride ? (i/512)*stride+offset+i%512 : i]);
}
kernel void eg_lookup_gate(device const float *x, device const float *up, device bfloat *out,
                           device const uint *indices, uint i [[thread_position_in_grid]]) {
    out[i]=gated(x[i],up[indices[i/512]*512+i%512]);
}
kernel void eg_gather(device const float *x, device bfloat *out, device const uint *indices,
                      uint i [[thread_position_in_grid]]) {
    out[i]=bfloat(x[indices[i/512]*512+i%512]);
}

kernel void eg_ple_norm(device float *x, device const bfloat *weights,
                        uint r [[threadgroup_position_in_grid]], uint i [[thread_index_in_simdgroup]]) {
    float a[16], ss=0;
    for(uint j=0;j<16;++j) {
        a[j]=bf(bf(x[r*512+i+j*32])*rsqrt(512.0f));
        ss+=a[j]*a[j];
    }
    float inv=rsqrt(simd_sum(ss)/512.0f+1e-6f);
    for(uint j=0;j<16;++j) x[r*512+i+j*32]=bf(a[j]*inv*float(weights[i+j*32]));
}
kernel void eg_sum(device const float *x, device float *out, constant uint &n,
                   uint i [[thread_position_in_grid]]) {
    float s=0;
    for(uint j=0;j<n;++j) s+=x[j*768+i];
    out[i]=s;
}

kernel void eg_norm_pack(device const float *x, device bfloat *out, device const bfloat *weights,
                         constant uint &d, uint r [[threadgroup_position_in_grid]], uint i [[thread_index_in_simdgroup]]) {
    uint start = r*d;
    float ss = 0;
    for (uint j=i; j<d; j+=32) {
        float a = bf(x[start+j]);
        ss += a*a;
    }
    float inv = rsqrt(simd_sum(ss)/float(d)+1e-6f);
    for (uint j=i; j<d; j+=32) out[start+j] = bfloat(bf(x[start+j])*inv*float(weights[j]));
}
inline float2 eg_phase(uint pos, uint f, uint d) {
    float angle = float(pos)*pow(d==512 ? 1e6f : 1e4f,-float(f)/float(d/2));
    return float2(cos(angle),sin(angle));
}
inline void rotate_head(device float *x, device const bfloat *weights, uint start, uint pos,
                        uint d, uint i) {
    float ss=0;
    for (uint j=i; j<d; j+=32) {
        float a = bf(x[start+j]);
        ss += a*a;
    }
    float inv = rsqrt(simd_sum(ss)/float(d)+1e-6f);
    for (uint j=i; j<d/2; j+=32) {
        uint b=j+d/2;
        float u=bf(bf(x[start+j])*inv*float(weights[j]));
        float v=bf(bf(x[start+b])*inv*float(weights[b]));
        float2 angle=eg_phase(pos,j,d);
        x[start+j]=bf(u*angle.x-v*angle.y);
        x[start+b]=bf(v*angle.x+u*angle.y);
    }
}

kernel void eg_norm_rotate(device float *x, device const uint2 *bounds, device const bfloat *weights,
                           constant uint &d, constant uint &heads,
                           constant uint &grouped,
                           uint r [[threadgroup_position_in_grid]], uint i [[thread_index_in_simdgroup]]) {
    uint start = r*d, pos=r/heads;
    if (grouped) pos -= bounds[pos].x;
    rotate_head(x,weights,start,pos,d,i);
}

// One SIMD group per head, with Q, K and V assigned disjoint ranges.
// Local layers have two KV heads, global layers have one.
kernel void eg_heads(device float *q, device float *k, device float *v,
                     device const bfloat *qw, device const bfloat *kw,
                     constant uint &d, constant uint &tokens,
                     uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint heads = 512/d;
    if (row < 4*tokens) {
        rotate_head(q,qw,row*d,row/4,d,lane);
    } else if (row < (4+heads)*tokens) {
        uint r = row - 4*tokens;
        rotate_head(k,kw,r*d,r/heads,d,lane);
    } else {
        uint start = (row-(4+heads)*tokens)*d;
        float ss=0;
        for (uint j=lane; j<d; j+=32) {
            float a=bf(v[start+j]);
            ss+=a*a;
        }
        float inv=rsqrt(simd_sum(ss)/float(d)+1e-6f);
        for (uint j=lane; j<d; j+=32) v[start+j]=bf(bf(v[start+j])*inv);
    }
}

kernel void eg_query_attention(device const float *q, device const float *k, device const float *v,
                               device bfloat *out, constant uint &n, constant uint &d,
                               uint r [[threadgroup_position_in_grid]], uint i [[thread_index_in_simdgroup]]) {
    if (d==256) attend<256>(q,k,v,out,uint2(0,n),r,i);
    else attend<512>(q,k,v,out,uint2(0,n),r,i);
}

// Preserve both RMS reductions and all BF16 boundaries while the 512
// residual channels are still in registers. Only the PLE branch scales x.
kernel void eg_norm_add(device float *x, device const float *branch, device const bfloat *w,
                        device const bfloat *scalar, device bfloat *packed, device const bfloat *nextW,
                        constant uint &scaled, constant uint &normalize,
                        uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float ss = 0, a[16];
    for (uint j=0; j<16; ++j) {
        a[j] = bf(branch[row*512+j*32+lane]);
        ss += a[j]*a[j];
    }
    float inv = rsqrt(simd_sum(ss)/512.0f+1e-6f);
    for (uint j=0; j<16; ++j) {
        uint i = row*512+j*32+lane;
        float h = bf(x[i]+bf(a[j]*inv*float(w[j*32+lane])));
        a[j] = scaled ? bf(h*float(scalar[0])) : h;
        x[i] = a[j];
    }
    if (normalize) {
        float sum = 0;
        for (uint j=0; j<16; ++j) sum += a[j]*a[j];
        inv = rsqrt(simd_sum(sum)/512.0f+1e-6f);
    }
    for (uint j=0; j<16; ++j) {
        uint h = j*32+lane;
        packed[row*512+h] = bfloat(normalize ? a[j]*inv*float(nextW[h]) : a[j]);
    }
}

// EmbeddingGemma 2 vision MLP, 768 -> 3072. Retain both FP32 projections
// in cooperative tensors until the same BF16 GeGLU as the text path.
kernel void eg_vision_geglu(device bfloat *input, device bfloat *gate, device bfloat *up,
                            device bfloat *out, constant uint &tiles,
                            uint tile [[threadgroup_position_in_grid]]) {
    using namespace mpp::tensor_ops;
    constexpr int M = 32, N = 32, K = 768, W = K*4;
    // A band shares 1024 input rows across all output columns. The last
    // band can have fewer rows, including a partially filled final tile.
    constexpr uint band = 32, bandTiles = band * (W/N);
    uint first = (tile / bandTiles) * band;
    uint height = min(band, tiles - first);
    uint row = first + (tile % bandTiles) % height;
    uint col = (tile % bandTiles) / height;
    auto a = tensor(input + row*M*K, dextents<int,2>{K,M}, array<int,2>{1,K});
    auto g = tensor(gate + col*N*K, dextents<int,2>{K,N}, array<int,2>{1,K});
    auto u = tensor(up + col*N*K, dextents<int,2>{K,N}, array<int,2>{1,K});
    constexpr auto desc = matmul2d_descriptor(M, N, dynamic_length_v<int>, false, true,
        false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto x = op.get_destination_cooperative_tensor<decltype(a), decltype(g), float>();
    auto y = op.get_destination_cooperative_tensor<decltype(a), decltype(u), float>();
    for (auto it = x.begin(); it != x.end(); ++it) *it = 0.0f;
    for (auto it = y.begin(); it != y.end(); ++it) *it = 0.0f;
    op.run(a, g, x);
    op.run(a, u, y);
    auto other = y.begin();
    for (auto it = x.begin(); it != x.end(); ++it, ++other) {
        const auto ij = x.get_multidimensional_index(it);
        out[(row*M + ij[1])*W + col*N + ij[0]] = gated(*it, *other);
    }
}
