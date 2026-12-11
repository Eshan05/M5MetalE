// Compiled with lfm3_ops and lfm3_gqa so RoPE and INT8 packing share the
// reference implementations. One group per query, key, or value head.
// Full attention stages the rotated key before packing. Sliding attention
// writes both FP32 rows directly into the ring.
kernel void prepare_qkv(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
            device const float *v [[buffer(2)]], device const float *qn [[buffer(3)]],
            device const float *kn [[buffer(4)]], device float *qr [[buffer(5)]],
            device float *kr [[buffer(6)]], device uchar *vc [[buffer(7)]],
            device uchar *kc [[buffer(8)]], constant uint &rot [[buffer(9)]],
            constant uint &pos [[buffer(10)]], constant uint &mask [[buffer(11)]],
            constant float &eps [[buffer(12)]], constant float &theta [[buffer(13)]],
            uint group [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float partial[32];
    const bool compact = mask == 0xffffffffu;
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
