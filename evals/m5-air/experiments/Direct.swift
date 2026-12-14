// Run from checkout root on M5. Reuse the production online softmax and KV format.
import Foundation
import Metal

let device = MTLCreateSystemDefaultDevice()!, queue = device.makeCommandQueue()!
func shader(_ name: String) throws -> String {
    try String(contentsOfFile: "Sources/MetalEngine/Shaders/lfm3_\(name).metal", encoding: .utf8)
}
func pipeline(_ source: String, _ name: String) throws -> MTLComputePipelineState {
    let options = MTLCompileOptions()
    options.mathMode = .safe
    options.languageVersion = .version4_0
    let lib = try device.makeLibrary(source: source, options: options)
    return try device.makeComputePipelineState(function: lib.makeFunction(name: name)!)
}
let gqa = try shader("gqa"), original = try shader("prefill")
let unpack = try pipeline(gqa, "cache_unpack_q8")
let banded = try pipeline(original, "attention_prefill_banded")
func direct(_ groups: Int) throws -> MTLComputePipelineState {
    var s = original
    func replace(_ old: String, _ new: String) {
        precondition(s.contains(old), old)
        s = s.replacingOccurrences(of: old, with: new)
    }
    // One shared tile, first K then V. Every SIMD group has the same KV head and limits.
    replace("device half *keys", "device uchar *keys")
    replace("device half *values", "device uchar *values")
    replace("* 4 + simd", "* \(groups) + simd")
    replace("threadgroup float *scoreStorage", "threadgroup half *tile, threadgroup float *scoreStorage")
    replace("threadgroup float scores[4", "threadgroup half tile[8192]; threadgroup float scores[\(groups)")
    replace("half probabilities[4", "half probabilities[\(groups)")
    replace("lane, scores, probabilities", "lane, tile, scores, probabilities")
    replace("values + kv * D,", "tile,")
    replace("1, int(kvStride)", "1, D")
    for (key, name) in [("keys", "kTile"), ("values", "v")] {
        replace("auto \(name) = tensor(\(key) + (base - origin) * kvStride + kv * D,", """
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = simd * 32 + lane; i < B * 32; i += \(groups * 32)) {
            uint t = base + i / 32;
            uint r = t * kvHeads + kv;
            half4 data = 0;
            if (t < start + tokens) {
                auto bytes = (device const char4 *)(\(key) + dataOffset(r));
                auto scales = (device const half *)(\(key) + scaleOffset(r));
                data = half4(bytes[lane]) * scales[lane / 8];
            }
            ((threadgroup half4 *)tile)[i] = data;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto \(name) = tensor(tile,
        """)
    }
    return try pipeline(gqa + "\n" + s, "attention_prefill_banded")
}
let variants = try [banded, direct(2), direct(1)]
func buf(_ bytes: Int) -> MTLBuffer { device.makeBuffer(length: bytes, options: .storageModeShared)! }
var seed: UInt32 = 829
func bits() -> UInt32 { seed = seed &* 1664525 &+ 1013904223; return seed }
func packed() -> MTLBuffer {
    let b = buf(32768 * 4 * 136)
    let p = b.contents().assumingMemoryBound(to: UInt8.self)
    for i in 0..<b.length { p[i] = UInt8(bits() >> 24) }
    for page in stride(from: 0, to: b.length, by: 2176) {
        for i in stride(from: page+2049, to: page+2176, by: 2) { p[i] = 0x20 + (p[i] & 3) }
    }
    return b
}
let k = packed(), v = packed(), tempK = buf(4096*1024), tempV = buf(4096*1024)
let q = buf(512*2048*2), gate = buf(512*2048*4), state = buf(512*16*8)
for i in 0..<(512*2048) {
    let x = Float(Int32(bitPattern: bits())) * 0x1p-31
    q.contents().assumingMemoryBound(to: Float16.self)[i] = Float16(x)
    gate.contents().assumingMemoryBound(to: Float.self)[i] = x
}
print("queries,context,round,arm,gpu_ms")
for (m, length) in [(17,4109),(64,8192),(512,8192),(512,16384),(384,32640),(512,32768)] {
    let out = variants.map { _ in buf(m * 2048 * 4) }
    for r in 0...9 {
        for j in 0...2 {
            let arm = (r+j)%3
            memset(out[arm].contents(), Int32(arm+1), out[arm].length)
            let cb = queue.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
            func args(_ start: Int, _ values: [Int]) {
                for (i, value) in values.enumerated() {
                    var u = UInt32(value)
                    e.setBytes(&u, length: 4, index: start+i)
                }
            }
            func dispatch(_ count: Int, _ size: Int) {
                e.dispatchThreadgroups(.init(width: count, height: 1, depth: 1),
                                       threadsPerThreadgroup: .init(width: size, height: 1, depth: 1))
            }
            let band = arm == 0 ? 4096 : length
            for origin in stride(from: 0, to: length, by: band) {
                if arm == 0 {
                    for (src, dest) in [(k, tempK), (v, tempV)] {
                        let rows = min(band, length-origin)
                        e.setComputePipelineState(unpack)
                        e.setBuffer(src, offset: origin*544, index: 0)
                        e.setBuffer(dest, offset: 0, index: 1)
                        args(2, [rows*128])
                        dispatch((rows+63)/64 * 32, 256)
                    }
                }
                e.setComputePipelineState(variants[arm])
                let inputs = [q, arm == 0 ? tempK : k, arm == 0 ? tempV : v, gate, out[arm]]
                for (i, b) in inputs.enumerated() { e.setBuffer(b, offset: 0, index: i) }
                args(5,[m,length-m,16,4,0])
                e.setBuffer(state, offset: 0, index: 10)
                args(11,[origin,band])
                let width = [4,2,1][arm]
                dispatch((m+15)/16 * (16/width), width*32)
            }
            e.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            if let error = cb.error { throw error }
            if r > 0 { print(m,length,r,arm,(cb.gpuEndTime-cb.gpuStartTime)*1000,separator:",") }
        }
        for o in out.dropFirst() { precondition(memcmp(out[0].contents(),o.contents(),o.length)==0) }
    }
}
