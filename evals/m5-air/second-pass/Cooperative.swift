import Foundation
import Metal

// Compile each form independently so a missing API cannot hide the control.
let device = MTLCreateSystemDefaultDevice()!
let options = MTLCompileOptions()
options.languageVersion = .version4_0
options.mathMode = .safe
print(device.name, ProcessInfo.processInfo.operatingSystemVersionString, "Metal 4.0")
for side in ["destination", "left_input", "right_input"] {
  let source = """
    #include <metal_stdlib>
    #include <metal_tensor>
    #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    using namespace metal;
    using namespace mpp::tensor_ops;
    kernel void probe(device bfloat *x [[buffer(0)]], device bfloat *w [[buffer(1)]],
                      device float *out [[buffer(2)]], uint tid [[thread_position_in_threadgroup]]) {
        auto a = tensor(x, dextents<int,2>{64,32}, array<int,2>{1,64});
        auto b = tensor(w, dextents<int,2>{64,32}, array<int,2>{1,64});
        constexpr auto desc = matmul2d_descriptor(32,32,64,false,true,false,
                                                   matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;
        auto tile = op.get_\(side)_cooperative_tensor<\(side == "destination" ? "decltype(a),decltype(b)" : "bfloat,bfloat"),float>();
        out[tid] = float(tile.get_capacity());
    }
    """
  do {
    let lib = try device.makeLibrary(source: source, options: options)
    _ = try device.makeComputePipelineState(function: lib.makeFunction(name: "probe")!)
    print(side, "compiled")
  } catch {
    let line = error.localizedDescription.split(separator: "\n").first { $0.contains("error:") }
    print(side, line.map(String.init) ?? error.localizedDescription)
    if side == "destination" { throw error }
  }
}
