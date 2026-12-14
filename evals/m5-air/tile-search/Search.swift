// Run with replay.sh. Production MSL is the control. The two experimental
// schedules share the same arithmetic, with opposite issue orders per K step.
import Foundation
import Metal
@testable import MetalEngine

struct Tile: Hashable, CustomStringConvertible {
    let rows, cols, depth, groups, order: Int
    var description: String { "\(rows)x\(cols)x\(depth)g\(groups)b\(order)" }
}

func source(_ path: String) throws -> String {
    let file = try String(contentsOfFile: path, encoding: .utf8)
    let a = file.range(of: "let mppPrefillSource = \"\"\"")!.upperBound
    return String(file[a..<file[a...].range(of: "\"\"\"")!.lowerBound])
}

let extended = CommandLine.arguments.contains("--extended")
let tails = CommandLine.arguments.contains("--tails")
let ctx = try MetalContext()
let model = try LFM3GPUModel(leanFrom: OllamaModel(name: "lfm3-omni:latest"), ctx: ctx, quantizedHead: true)
let device = ctx.device, queue = device.makeCommandQueue()!
let sources = try [source(CommandLine.arguments[1]), source(CommandLine.arguments[2])]
let log = FileHandle.standardError
func note(_ text: String) { log.write(Data((text + "\n").utf8)) }
func buffer(_ bytes: Int) -> MTLBuffer {
    device.makeBuffer(length: bytes, options: .storageModeShared)!
}
func median(_ values: [Double]) -> Double {
    let sorted = values.sorted()
    return (sorted[(values.count-1)/2] + sorted[values.count/2]) / 2
}

note("\(device.name) threadgroup limit \(device.maxThreadgroupMemoryLength) bytes")
print("projection,tokens,phase,round,layer,position,tile,tg_bytes,gpu_ms,match")
for fused in [true, false] {
    let role = fused ? "gate" : "down"
    let k = fused ? 2048 : 7680, n = fused ? 7680 : 2048
    var pipelines = [String: MTLComputePipelineState]()
    func pipeline(_ tile: Tile) throws -> MTLComputePipelineState {
        let defs = """
        #define QUERY_ROWS \(tile.rows)
        #define TILE_COLUMNS \(tile.cols)
        #define BLOCK_K \(tile.depth)
        #define ORDER \(tile.order)
        """ + "\n" + (fused ? "#define FUSE_SWIGLU\n" : "")
        if let p = pipelines[defs] { return p }
        let options = MTLCompileOptions()
        options.languageVersion = .version4_0
        if fused { options.mathMode = .safe }
        let lib = try device.makeLibrary(source: defs + sources[tile.order == 0 ? 0 : 1], options: options)
        let p = try device.makeComputePipelineState(function: lib.makeFunction(name: "proj_nvfp4")!)
        pipelines[defs] = p
        return p
    }
    let probes = tails ? [160, 192, 224, 288, 320, 352, 384, 416, 448, 480] : [512, 247, 127]
    for tokens in probes {
        let m = (tokens + 31) / 32 * 32
        let rows = m % 64 == 0 ? 64 : 32
        let groups = [2:2, 3:3, 5:5, 6:3, 7:7, 9:3, 13:7][m / rows] ?? 4
        let base = Tile(rows: rows, cols: 32, depth: m == 128 ? 64 : 256, groups: groups, order: 0)
        var tiles = [Tile]()
        for r in [32, 64] {
            for c in [16, 32, 64] {
                for bk in [64, 128, 256, 512] {
                    let extra = c == 64 || bk == 512
                    if extra != extended && !(r == base.rows && c == base.cols && bk == base.depth) { continue }
                    if tails && (bk == 64 || c != 32) { continue }
                    for g in (tails ? Array(1...8) : [1, 2, 4, 8]) where g * r <= m {
                        // Only deep32 bounds-checks a partially occupied last group.
                        if m % (g * r) != 0 && !(r == 32 && bk == 256) { continue }
                        for o in 0...2 {
                            let tile = Tile(rows: r, cols: c, depth: bk, groups: g, order: o)
                            guard c * bk * (o == 0 ? 2 : 4) <= device.maxThreadgroupMemoryLength else { continue }
                            let p = try pipeline(tile)
                            if g * 32 <= p.maxTotalThreadsPerThreadgroup && p.staticThreadgroupMemoryLength <= device.maxThreadgroupMemoryLength {
                                tiles.append(tile)
                            }
                        }
                    }
                }
            }
        }
        precondition(tiles.contains(base))
        let x = buffer(m*k*2)
        let ref = buffer(m*n*(fused ? 2 : 4)), trial = buffer(ref.length)
        func fill(_ layer: Int) {
            var seed = UInt32(12803 + layer)
            let a = x.contents().assumingMemoryBound(to: UInt16.self)
            for i in 0..<(m*k) {
                seed = seed &* 1664525 &+ 1013904223
                a[i] = i < tokens*k ? UInt16((Float(Int32(bitPattern: seed)) * 0x1p-31).bitPattern >> 16) : 0
            }
        }
        func run(_ tile: Tile, _ layer: Int, _ output: MTLBuffer) throws -> Double {
            let pso = try pipeline(tile)
            let cb = queue.makeCommandBuffer()!, enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(pso)
            func bind(_ w: NVFP4Linear, _ start: Int) {
                let b = w.mppBuffers
                for (i, buf) in [b.packed, b.scales, b.global].enumerated() {
                    enc.setBuffer(buf, offset: 0, index: start+i)
                }
            }
            let l = model.layers[layer]
            bind(fused ? l.w1 : l.w2, 0)
            if fused { bind(l.w3, 10) }
            enc.setBuffer(x, offset: 0, index: 3)
            enc.setBuffer(output, offset: 0, index: 4)
            let groups = (m / tile.rows + tile.groups - 1) / tile.groups
            for (i, v) in [k,n,groups,0,m/tile.rows].enumerated() {
                var u = UInt32(v)
                enc.setBytes(&u, length: 4, index: i+5)
            }
            enc.dispatchThreadgroups(.init(width: groups*(n/tile.cols), height: 1, depth: 1),
                                     threadsPerThreadgroup: .init(width: tile.groups*32, height: 1, depth: 1))
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            if let err = cb.error { throw err }
            return (cb.gpuEndTime - cb.gpuStartTime) * 1000
        }
        // Each block starts with a separate reference. Every timed variant,
        // including the control, uses the same freshly poisoned output buffer.
        func measure(_ phase: String, _ variants: [Tile], _ rounds: Int, _ layers: [Int]) throws -> [Tile: Double] {
            var times = [Tile: [Double]]()
            var oldLayer = -1
            for round in 0...rounds {
                let layer = layers[max(0, round-1) % layers.count]
                if oldLayer != layer {
                    fill(layer)
                    memset(ref.contents(), 0x55, ref.length)
                    _ = try run(base, layer, ref)
                    oldLayer = layer
                }
                for j in variants.indices {
                    let i = round > 0 && round % 2 == 0 ? variants.count-1-j : j
                    let t = variants[(i + max(0,round-1)/2 * 37) % variants.count]
                    let (ms, match) = try autoreleasepool {
                        memset(trial.contents(), 0xff, trial.length)
                        let ms = try run(t, layer, trial)
                        return (ms, memcmp(ref.contents(),trial.contents(),ref.length) == 0)
                    }
                    precondition(ms > 0 && (match || t != base))
                    if round > 0 || !match {
                        print(role,tokens,phase,round,layer,j,t,try pipeline(t).staticThreadgroupMemoryLength,ms,match ? 1 : 0,separator:",")
                    }
                    if !match { times[t] = [.infinity] }
                    if round > 0 { times[t, default: []].append(ms) }
                }
                fflush(stdout)
            }
            return times.mapValues { $0.allSatisfy(\.isFinite) ? median($0) : .infinity }
        }
        let screen = try measure("screen", tiles, 4, [0])
        var finalists = [base]
        for order in 0...2 {
            let ranked = tiles.filter { $0.order == order && screen[$0]!.isFinite }
                .sorted { screen[$0]! < screen[$1]! }
            for t in ranked.prefix(2) where !finalists.contains(t) { finalists.append(t) }
            let same = Tile(rows: base.rows, cols: base.cols, depth: base.depth, groups: base.groups, order: order)
            if ranked.contains(same) && !finalists.contains(same) { finalists.append(same) }
        }
        let result = try measure("confirm", finalists, 18, [5, 12, 23])
        note("\(role) \(tokens), \(tiles.count) candidates, \(screen.values.filter { !$0.isFinite }.count) rejected")
        for t in finalists { note("\(t) \(result[t]!) ms") }
    }
}
