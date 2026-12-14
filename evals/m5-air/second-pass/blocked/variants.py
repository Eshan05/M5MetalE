from pathlib import Path
src=(Path(__file__).resolve().parents[4] / 'Sources/MetalEngine/Shaders/lfm3_gqa.metal').read_text()
Path('base.metal').write_text(src)
a=src.index('            const float decay')
b=src.index('            maximum[i] = max',a)
Path('branch.metal').write_text(src[:a]+'''            const float decay = exp(-abs(score - maximum[i]));
            if (score > maximum[i]) {
                cumulative[i] = cumulative[i] * decay + v;
                sum[i] = sum[i] * decay + 1.0f;
            } else {
                cumulative[i] += v * decay;
                sum[i] += decay;
            }
'''+src[b:])
beg=src.index('    for (uint token = base')
for B in [2,4,8,16]:
 block="""
    constexpr uint B = BLOCK;
    uint start = base + warp;
    for (; start + 4 * (B-1) < end; start += 4 * B) {
        float scores[B][Share], peak[Share];
        for (uint i=0;i<Share;i++) peak[i]=maximum[i];
        #pragma unroll
        for (uint j=0;j<B;j++) {
            uint row=(start+4*j)*kvHeads+kv;
            const device char4 *packedK = (const device char4 *)(keys + dataOffset(row));
            const device half *scaleK = (const device half *)(keys + scaleOffset(row));
            float4 k = float4(packedK[lane]) * float(scaleK[lane / 8]);
            for (uint i=0;i<Share;i++) {
                float score=simd_sum(dot(q[i], k));
                scores[j][i]=score;
                peak[i]=max(peak[i],score);
            }
        }
        for (uint i=0;i<Share;i++) {
            float decay=exp(maximum[i]-peak[i]);
            cumulative[i]*=decay;
            sum[i]*=decay;
            maximum[i]=peak[i];
        }
        #pragma unroll
        for (uint j=0;j<B;j++) {
            uint row=(start+4*j)*kvHeads+kv;
            const device char4 *packedV = (const device char4 *)(values + dataOffset(row));
            const device half *scaleV = (const device half *)(values + scaleOffset(row));
            float4 v = float4(packedV[lane]) * float(scaleV[lane / 8]);
            for (uint i=0;i<Share;i++) {
                float weight=exp(scores[j][i]-peak[i]);
                cumulative[i]+=v * weight;
                sum[i]+=weight;
            }
        }
    }
""".replace('BLOCK',str(B))
 Path(f'block{B}.metal').write_text(src[:beg]+block+src[beg:].replace('token = base + warp','token = start',1).replace("ENTRY(attention_gqa_f16, 2, false)",""))
