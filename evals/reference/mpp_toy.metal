#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void mul(device bfloat *srcA [[buffer(0)]],
                device bfloat *srcB [[buffer(1)]],
                device float *dst [[buffer(2)]]) {
    constexpr int s = 32;
    auto a = tensor(srcA, dextents<int, 2>{s, s}, array<int, 2>{1, s});
    auto b = tensor(srcB, dextents<int, 2>{s, s}, array<int, 2>{1, s});
    auto c = tensor(dst, dextents<int, 2>{s, s}, array<int, 2>{1, s});
    constexpr auto desc = matmul2d_descriptor(s, s);
    matmul2d<desc, execution_simdgroup> op;
    op.run(a, b, c);
}
