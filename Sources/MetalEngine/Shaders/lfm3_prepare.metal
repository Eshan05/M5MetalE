// Compiled with lfm3_ops and lfm3_gqa so RoPE and INT8 packing share the
// reference implementations. One group per query, key, or value head.
// Full attention stages the rotated key before packing. Sliding attention
// writes both FP32 rows directly into the ring.
inline void prepare_head(device const float *q, device const float *k, device const float *v,
                         device const float *qn, device const float *kn, device float *qr,
                         device float *kr, device uchar *vc, device uchar *kc, uint rot,
                         uint pos, uint mask, float eps, float theta, uint group, uint tid,
                         threadgroup float *partial, bool compact) {
    const uint row = (pos & mask)*4 + group%4;
    if (group < 16) {
        rotate_head(q,qn,qr,group*128,group*128,128,eps,theta,rot,pos,partial,tid,128);
    } else if (group < 20) {
        uint i = (group-16)*128;
        rotate_head(k,kn,kr,i,compact ? i : row*128,128,eps,theta,rot,pos,partial,tid,128);
        if (compact) {
            threadgroup_barrier(mem_flags::mem_device);
            if (tid < 32) store_vector(((device float4 *)(kr+i))[tid],kc,row,tid);
        }
    } else {
        uint i = (group-20)*128;
        if (compact) {
            if (tid < 32) store_vector(((device const float4 *)(v+i))[tid],vc,row,tid);
        } else {
            ((device float *)vc)[row*128+tid] = v[i+tid];
        }
    }
}

kernel void prepare_qkv(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
            device const float *v [[buffer(2)]], device const float *qn [[buffer(3)]],
            device const float *kn [[buffer(4)]], device float *qr [[buffer(5)]],
            device float *kr [[buffer(6)]], device uchar *vc [[buffer(7)]],
            device uchar *kc [[buffer(8)]], constant uint &rot [[buffer(9)]],
            constant uint &pos [[buffer(10)]], constant uint &mask [[buffer(11)]],
            constant float &eps [[buffer(12)]], constant float &theta [[buffer(13)]],
            uint group [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float partial[32];
    prepare_head(q,k,v,qn,kn,qr,kr,vc,kc,rot,pos,mask,eps,theta,group,tid,partial,mask == 0xffffffffu);
}

// Independent caches, even when requests have different positions and tile sizes.
kernel void prepare_batch_split(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
        device const float *v [[buffer(2)]], device const float *qn [[buffer(3)]],
        device const float *kn [[buffer(4)]], device float *qr [[buffer(5)]],
        constant uint4 *layout [[buffer(6)]],
        device uchar *k0 [[buffer(7)]], device uchar *k1 [[buffer(8)]],
        device uchar *k2 [[buffer(9)]], device uchar *k3 [[buffer(10)]],
        device uchar *v0 [[buffer(11)]], device uchar *v1 [[buffer(12)]],
        device uchar *v2 [[buffer(13)]], device uchar *v3 [[buffer(14)]],
        device float *kr [[buffer(15)]], constant uint &rot [[buffer(16)]],
        constant float &eps [[buffer(17)]], constant float &theta [[buffer(18)]],
        constant uint &sliding [[buffer(19)]],
        uint gid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float partial[32];
    uint r = gid / 24;
    device uchar *kc = r == 0 ? k0 : r == 1 ? k1 : r == 2 ? k2 : k3;
    device uchar *vc = r == 0 ? v0 : r == 1 ? v1 : r == 2 ? v2 : v3;
    // Sliding keys go directly to the session ring, including unwrapped short
    // allocations whose mask is all ones. Only compact keys use staging.
    device float *rotated = sliding ? (device float *)kc : kr+r*512;
    prepare_head(q+r*2048,k+r*512,v+r*512,qn,kn,qr+r*2048,rotated,vc,kc,
                 rot,layout[r].x,sliding ? layout[5][r] : 0xffffffffu,eps,theta,gid%24,tid,partial,!sliding);
}

kernel void attention_batch_q8(device const float4 *q [[buffer(0)]],
        device float4 *partial [[buffer(1)]], device float2 *stats [[buffer(2)]],
        constant uint4 *layout [[buffer(6)]],
        device const uchar *k0 [[buffer(7)]], device const uchar *k1 [[buffer(8)]],
        device const uchar *k2 [[buffer(9)]], device const uchar *k3 [[buffer(10)]],
        device const uchar *v0 [[buffer(11)]], device const uchar *v1 [[buffer(12)]],
        device const uchar *v2 [[buffer(13)]], device const uchar *v3 [[buffer(14)]],
        uint gid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
        uint warp [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 numerators[4 * 4 * 32];
    threadgroup float2 positions[16];
    // Inactive rows start at the end of the grid and cannot be selected.
    uint r = uint(gid >= layout[1].z) + uint(gid >= layout[2].z) + uint(gid >= layout[3].z);
    device const uchar *kc = r == 0 ? k0 : r == 1 ? k1 : r == 2 ? k2 : k3;
    device const uchar *vc = r == 0 ? v0 : r == 1 ? v1 : r == 2 ? v2 : v3;
    uint4 d = layout[r];
    uint n = d.x + 1, group = gid - d.z;
    q += r * 16 * 32;
    partial += d.w * 16 * 32;
    stats += d.w * 16;
    if (n <= 256)
        grouped_kv<1,true>(q,kc,vc,partial,stats,16,4,0,n,d.y,group,lane,warp,numerators,positions);
    else
        grouped_kv<4,true>(q,kc,vc,partial,stats,16,4,0,n,d.y,group,lane,warp,numerators,positions);
}

kernel void attention_batch_window(device const float4 *q [[buffer(0)]],
        device float4 *partial [[buffer(1)]], device float2 *stats [[buffer(2)]],
        constant uint4 *layout [[buffer(6)]],
        device const float4 *k0 [[buffer(7)]], device const float4 *k1 [[buffer(8)]],
        device const float4 *k2 [[buffer(9)]], device const float4 *k3 [[buffer(10)]],
        device const float4 *v0 [[buffer(11)]], device const float4 *v1 [[buffer(12)]],
        device const float4 *v2 [[buffer(13)]], device const float4 *v3 [[buffer(14)]],
        uint gid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
        uint warp [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 numerators[4 * 32];
    threadgroup float2 positions[4];
    uint r = gid / 32;
    device const float4 *kc = r == 0 ? k0 : r == 1 ? k1 : r == 2 ? k2 : k3;
    device const float4 *vc = r == 0 ? v0 : r == 1 ? v1 : r == 2 ? v2 : v3;
    split_attention(q+r*16*32,kc,vc,partial+r*32*32,stats+r*32,16,4,layout[r].x-255,
                    256,128,gid%32,lane,warp,layout[5][r],numerators,positions);
}

kernel void reduce_batch_split(device const float4 *partial [[buffer(0)]],
        device const float2 *stats [[buffer(1)]], device const float *gate [[buffer(2)]],
        device float4 *out [[buffer(3)]], constant uint4 *layout [[buffer(6)]],
        constant uint &sliding [[buffer(19)]],
        uint gid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float weights[256];
    uint r = gid / 16, start = sliding ? 2*r : layout[r].w;
    uint tiles = sliding ? 2 : layout[r+1].w - start;
    reduce_tiles(partial+start*16*32,stats+start*16,gate+r*16,out+r*16*32,16,tiles,gid%16,lane,weights);
}
