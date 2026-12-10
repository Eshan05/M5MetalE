#include <metal_stdlib>
using namespace metal;

// Naive row-major GEMV: y[row] = dot(w[row, :], x).
// Correctness reference; the tuned version comes later.
kernel void gemv_f32(device const float *x [[buffer(0)]],
                     device const float *w [[buffer(1)]],
                     device float *y [[buffer(2)]],
                     constant uint &rows [[buffer(3)]],
                     constant uint &cols [[buffer(4)]],
                     uint row [[thread_position_in_grid]]) {
    if (row >= rows) return;
    float acc = 0.0f;
    for (uint c = 0; c < cols; ++c) {
        acc += w[row * cols + c] * x[c];
    }
    y[row] = acc;
}
