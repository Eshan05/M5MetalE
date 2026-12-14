// Sweep the gate/up and down projections of all 24 real FFNs. Same lane reductions.
import Foundation
import Metal
@testable import MetalEngine

let ctx = try MetalContext()
let model = try LFM3GPUModel(leanFrom: OllamaModel(name: "lfm3-omni:latest"), ctx: ctx, quantizedHead: true)
let d = ctx.device, queue = d.makeCommandQueue()!
let src = try String(contentsOfFile: "Sources/MetalEngine/Shaders/nvfp4_gemv.metal", encoding: .utf8)
let options = MTLCompileOptions()
options.mathMode = .safe
let marker = "const uint blocks = cols / 16;\n    constexpr uint NR = 2;"
precondition(src.contains(marker))
let libs = try [2, 4, 1].map { nr in
    try d.makeLibrary(source: src.replacingOccurrences(of: marker, with:
        "const uint blocks = cols / 16;\n    constexpr uint NR = Gated ? 2 : \(nr);"), options: options)
}
func buffer(_ floats: Int) -> MTLBuffer {
    d.makeBuffer(length: floats * 4, options: .storageModeShared)!
}
var seed: UInt32 = 249
let inputs = model.layers.map { _ in
    let b = buffer(4 * 2048)
    for i in 0..<(4 * 2048) {
        seed = seed &* 1664525 &+ 1013904223
        b.contents().assumingMemoryBound(to: Float.self)[i] = Float(Int32(bitPattern: seed)) * 0x1p-31
    }
    return b
}
let variants = [(128,2), (64,2), (256,2), (128,4), (128,1), (256,4)]
print("width,round,threads,down_rows,gpu_ms")
for width in [2,3,4] {
    let name = width == 4 ? "gemv_nvfp4_four" : "gemv_nvfp4_batch"
    let gatePSO = try d.makeComputePipelineState(function: libs[0].makeFunction(name: name+"_gate")!)
    let downPSO = try libs.map { try d.makeComputePipelineState(function: $0.makeFunction(name: name)!) }
    let reference = buffer(24 * width * 9728), trial = buffer(24 * width * 9728)
    for r in 0...12 {
        for j in variants.indices {
            let index = r == 0 ? j : ((r-1)/2 + (r%2 == 0 ? 5-j : j))%6
            let (threads,nr) = variants[index]
            let output = r == 0 && index == 0 ? reference : trial
            memset(output.contents(),output === reference ? 1 : 2,output.length)
            let cb = queue.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
            func weights(_ w: NVFP4Linear, _ index: Int) {
                let b = w.mppBuffers
                for (i,t) in [b.packed,b.scales,b.global].enumerated() { e.setBuffer(t,offset:0,index:index+i) }
            }
            func dispatch(_ rows: Int, _ cols: Int, _ outputs: Int) {
                for (i,v) in [rows,cols,width].enumerated() {
                    var u = UInt32(v)
                    e.setBytes(&u,length:4,index:5+i)
                }
                e.dispatchThreadgroups(.init(width:rows*32/threads/outputs,height:1,depth:1),
                                       threadsPerThreadgroup:.init(width:threads,height:1,depth:1))
            }
            for (i,layer) in model.layers.enumerated() {
                let offset = i*9728*width*4
                e.setComputePipelineState(gatePSO)
                weights(layer.w1,0)
                weights(layer.w3,8)
                e.setBuffer(inputs[i],offset:0,index:3)
                e.setBuffer(output,offset:offset,index:4)
                dispatch(7680,2048,1)
                e.setComputePipelineState(downPSO[nr == 2 ? 0 : nr == 4 ? 1 : 2])
                weights(layer.w2,0)
                e.setBuffer(output,offset:offset,index:3)
                e.setBuffer(output,offset:offset+7680*width*4,index:4)
                dispatch(2048,7680,nr)
            }
            e.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            if let error = cb.error { throw error }
            precondition(memcmp(output.contents(),reference.contents(),output.length)==0)
            if r > 0 { print(width,r,threads,nr,(cb.gpuEndTime-cb.gpuStartTime)*1000,separator:",") }
        }
    }
}
