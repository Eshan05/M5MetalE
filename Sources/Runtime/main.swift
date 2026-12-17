import Foundation
import Metal
import MetalEngine

// Runs the LFM3 forward for a list of token ids and prints top-k logits.
// Usage: lfm3-check <token-ids-file> [topK] [--gpu] [--dump <path>]

let args = CommandLine.arguments
if args.dropFirst().first == "--embed-worker" {
    do { try runEmbeddingWorker() }
    catch { FileHandle.standardError.write(Data("Embedding worker failed: \(error)\n".utf8)); exit(1) }
    exit(0)
}
if args.dropFirst().first == "--listen" {
    do { try await listen(Array(args.dropFirst(2))) }
    catch {
        FileHandle.standardError.write(Data("metal listen: \(error)\n".utf8))
        exit(1)
    }
    exit(0)
}
if args.dropFirst().first == "--http-worker" {
    do { try await runHTTPWorker() }
    catch { FileHandle.standardError.write(Data("HTTP worker failed\n".utf8)); exit(1) }
    exit(0)
}
if args.dropFirst().first == "--agent-worker" {
    do { try await runAgentWorker() }
    catch { FileHandle.standardError.write(Data("Agent worker failed: \(error)\n".utf8)); exit(1) }
    exit(0)
}
if args.dropFirst().first == "--media-batch" {
    do { try await runMediaBatch(serial: args.contains("--serial")) }
    catch {
        FileHandle.standardError.write(Data("Media batch failed: \(error)\n".utf8))
        exit(1)
    }
    exit(0)
}
if args.dropFirst().first == "--documents" {
    do { try answerDocuments() }
    catch {
        FileHandle.standardError.write(Data("Document request failed: \(error)\n".utf8))
        exit(1)
    }
    exit(0)
}
// Explicit local OCR of a single digit string, independent of the model.
if args.dropFirst().first == "--read-digits" {
    guard args.count == 3 else {
        FileHandle.standardError.write(Data("Usage: lfm3-check --read-digits image\n".utf8))
        exit(2)
    }
    do {
        print(try DigitReader.read(URL(fileURLWithPath: args[2])) ?? "UNKNOWN")
    } catch {
        FileHandle.standardError.write(Data("OCR failed: \(error)\n".utf8))
        exit(1)
    }
    exit(0)
}

if args.dropFirst().first == "--http-speech" {
    guard args.count >= 5, let text = String(data: FileHandle.standardInput.readDataToEndOfFile(), encoding: .utf8)
        else { exit(2) }
    do { try speak([args[0], "--speak-gpu", text] + Array(args.dropFirst(3)), female: args[2] == "female") }
    catch { exit(1) }
    exit(0)
}
if let command = args.dropFirst().first, ["--speak", "--speak-gpu"].contains(command) {
    do { try speak(args) }
    catch {
        FileHandle.standardError.write(Data("Speech failed (\(error)). Usage: lfm3-check \(command) \"text\" output.wav [seed] [--sentence-groups]\n".utf8))
        exit(1)
    }
    exit(0)
}
guard args.count >= 2 else {
    FileHandle.standardError.write(Data("usage: lfm3-check <token-ids-file> [topK] [--gpu] [--dump <path>]\n".utf8))
    exit(2)
}
// Standalone transcription constructs its own prompt from the WAV.
let ids: [Int] = args[1] == "--audio-gen" ? [] : try String(contentsOfFile: args[1], encoding: .utf8)
    .split(whereSeparator: { $0 == " " || $0 == "\n" || $0 == "," })
    .map { Int($0)! }
let topK = args.count > 2 ? (Int(args[2]) ?? 10) : 10
let useGPU = args.contains("--gpu")
let dumpPath = args.firstIndex(of: "--dump").map { args[$0 + 1] }
if args[1] != "--audio-gen" { print("tokens: \(ids.count)") }

func peakMB() -> String {
    var usage = rusage()
    getrusage(RUSAGE_SELF, &usage)
    return String(format: "%.0f MB", Double(usage.ru_maxrss) / 1e6)
}

func rssMB() -> String {
    var info = mach_task_basic_info()
    var count = mach_msg_type_number_t(MemoryLayout<mach_task_basic_info>.size / MemoryLayout<integer_t>.size)
    let result = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &count)
        }
    }
    return result == KERN_SUCCESS ? String(format: "%.0f MB", Double(info.resident_size) / 1e6) : "?"
}

func measuredPeakMB() -> Double? {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let result = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    guard result == KERN_SUCCESS, info.ledger_phys_footprint_peak > 0 else { return nil }
    return Double(info.ledger_phys_footprint_peak) / 1e6
}

func peakFootprintMB() -> String {
    guard let value = measuredPeakMB() else { return "unavailable" }
    return String(format: "%.0f MB", value)
}

func requestedContext(default capacity: Int) -> Int {
    guard let index = args.firstIndex(of: "--context") else { return capacity }
    guard args.indices.contains(index + 1), let requested = Int(args[index + 1]),
          (1...LFM3Session.supportedContext).contains(requested) else {
        FileHandle.standardError.write(Data("--context requires an integer from 1 through \(LFM3Session.supportedContext)\n".utf8))
        exit(2)
    }
    return requested
}

func makeSession(_ engine: LFM3GPUModel, context: Int) throws -> LFM3Session {
    let half = args.contains("--kv-f16")
    let int8 = args.contains("--kv-q8")
    guard !(half && int8) else {
        FileHandle.standardError.write(Data("Choose either --kv-f16 or --kv-q8\n".utf8))
        exit(2)
    }
    let cache: LFM3Session.FullAttentionCache = int8 ? .int8 : (half ? .float16 : .float32)
    return try LFM3Session(engine: engine, maxContext: context, fullAttentionCache: cache)
}

func argmax(_ v: [Float]) -> Int {
    v.indices.max { v[$0] < v[$1] } ?? 0
}
func topK(_ logits: [Float], _ k: Int) -> [(Int, Float)] {
    let m = logits.max() ?? 0
    return logits.enumerated().sorted { $0.element > $1.element }.prefix(k).map { ($0.offset, $0.element - m) }
}

// Audio encoder: WAV -> frontend -> encoder -> projector embeddings.
if args.contains("--audio-encoder") {
    let data = try Data(contentsOf: URL(fileURLWithPath: "evals/reference/speech.wav"))
    let (samples, rate) = try LFM3AudioFrontend.decodeWAV(data)
    let mono = LFM3AudioFrontend.resample(samples, from: rate, to: LFM3AudioFrontend.sampleRate)
    let features = LFM3AudioFrontend().extract(samples: mono)
    let store = try OllamaModel(name: "lfm3-omni:latest")
    let encoder = LFM3AudioEncoder(store: store)
    let t0 = Date()
    let (out, tokens) = try encoder.forward(features: features.data,
                                           melBins: LFM3AudioFrontend.melBins,
                                           frames: features.frames)
    print(String(format: "audio encoder: %d tokens x %d in %.2f s",
                 tokens, out.count / tokens, Date().timeIntervalSince(t0)))
    try out.map { String($0) }.joined(separator: "\n")
        .write(toFile: "evals/reference/audio_encoder_swift.txt", atomically: true, encoding: .utf8)
    exit(0)
}

// Audio front-end check: WAV -> log-mel features.
if args.contains("--audio") {
    let wi = args.firstIndex(of: "--audio")!
    let path = args.count > wi + 1 ? args[wi + 1] : "evals/reference/speech.wav"
    let data = try Data(contentsOf: URL(fileURLWithPath: path))
    let (samples, rate) = try LFM3AudioFrontend.decodeWAV(data)
    let mono = LFM3AudioFrontend.resample(samples, from: rate, to: LFM3AudioFrontend.sampleRate)
    let frontend = LFM3AudioFrontend()
    let t0 = Date()
    let features = frontend.extract(samples: mono)
    let dt = Date().timeIntervalSince(t0)
    print(String(format: "audio: %d samples @ %d Hz -> %d frames, %d tokens in %.1f ms",
                 mono.count, rate, features.frames, features.tokens, dt * 1e3))
    try features.data.map { String($0) }.joined(separator: "\n")
        .write(toFile: "evals/reference/audio_features_swift.txt", atomically: true, encoding: .utf8)
    exit(0)
}

// NVFP4 prefill projection through the real w1 tensor.
if args.contains("--nvfp4-proj") {
    let store = try OllamaModel(name: "lfm3-omni:latest")
    let ctx = try MetalContext()
    let name = "model.language_model.layers.0.feed_forward.w1.weight"
    for tokens in [1, 4, 83, 247] {
        let seconds = try NVFP4Bench.projection(store: store, ctx: ctx, tensor: name, tokens: tokens)
        print(String(format: "nvfp4 prefill proj M=%d: %.3f ms", tokens, seconds * 1e3))
    }
    exit(0)
}

// Staged NVFP4 -> BF16 -> TensorOps projection vs the scalar NVFP4 kernel.
if args.contains("--staged-proj") {
    let tokens = Int(args[args.firstIndex(of: "--staged-proj")! + 1]) ?? 83
    let ctx = try MetalContext()
    let store = try OllamaModel(name: "lfm3-omni:latest")
    let wName = "model.language_model.layers.0.feed_forward.w1.weight"
    let matrix = try NVFP4Matrix.load(from: store, tensor: wName)
    let K = matrix.cols
    let N = matrix.rows

    let source = try String(contentsOf: URL(fileURLWithPath: "evals/reference/mpp_proj.metal"), encoding: .utf8)
    let options = MTLCompileOptions()
    if #available(macOS 26.0, *) { options.languageVersion = .version4_0 } else { exit(1) }
    let library = try ctx.device.makeLibrary(source: source, options: options)
    guard let fn = library.makeFunction(name: "proj") else { throw MetalEngineError.functionNotFound("proj") }
    let mppPso = try ctx.device.makeComputePipelineState(function: fn)

    var state: UInt64 = 11
    func next() -> Float {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        return Float(Int32(truncatingIfNeeded: state >> 33)) / Float(Int32.max)
    }
    func bf16Round(_ v: Float) -> Float {
        Float(bitPattern: UInt32(UInt16(truncatingIfNeeded: v.bitPattern >> 16)) << 16)
    }
    let xf = (0..<(tokens * K)).map { _ in bf16Round(next()) }
    let scalarY = try NVFP4Bench.projectionOutput(store: store, ctx: ctx, tensor: wName, tokens: tokens, x: xf)

    let mp = (tokens + 31) / 32 * 32
    var aBits = [UInt16](repeating: 0, count: mp * K)
    for i in 0..<(tokens * K) { aBits[i] = UInt16(truncatingIfNeeded: xf[i].bitPattern >> 16) }
    guard let aBuf = ctx.buffer(aBits),
          let wBuf = ctx.buffer(matrix.packed),
          let sBuf = ctx.buffer(matrix.scales),
          let gBuf = ctx.buffer([matrix.globalScale]),
          let expanded = ctx.device.makeBuffer(length: N * K * 2, options: .storageModeShared),
          let cBuf = ctx.device.makeBuffer(length: mp * N * 4, options: .storageModeShared) else {
        throw MetalEngineError.commandBufferFailed
    }
    let expPso = try ctx.pipeline("expand_nvfp4", in: "nvfp4_gemv")
    func encodeExpand() throws {
        try ctx.run(expPso, buffers: [(wBuf, 0, 0), (sBuf, 0, 1), (gBuf, 0, 2), (expanded, 0, 3)],
                    constants: [(UInt32(K), 4)], threads: N * K)
    }
    try encodeExpand()
    let tilesM = mp / 32
    func encodeMPP() throws {
        try ctx.runGroups(mppPso, buffers: [(aBuf, 0, 0), (expanded, 0, 1), (cBuf, 0, 2)],
                          constants: [(UInt32(K), 3), (UInt32(N), 4), (UInt32(tilesM), 5)],
                          groups: tilesM * (N / 32), threadsPerGroup: 32)
    }
    try encodeMPP()
    let repeats = 20
    try ctx.beginBatch()
    for _ in 0..<repeats { try encodeExpand() }
    let expandSec = try ctx.endBatch() / Double(repeats)
    try ctx.beginBatch()
    for _ in 0..<repeats { try encodeMPP() }
    let mppSec = try ctx.endBatch() / Double(repeats)

    let c = cBuf.contents().bindMemory(to: Float.self, capacity: mp * N)
    var maxDiff: Float = 0
    var maxVal: Float = 0
    for t in 0..<tokens {
        for n in 0..<N {
            maxDiff = max(maxDiff, abs(c[t * N + n] - scalarY[t * N + n]))
            maxVal = max(maxVal, abs(scalarY[t * N + n]))
        }
    }
    let macs = Double(tokens) * Double(K) * Double(N)
    print(String(format: "staged M=%d: expand %.3f ms + tensorops %.3f ms = %.3f ms (%.1f GFLOP/s), parity max |diff| %.3g (scale %.3g)",
                 tokens, expandSec * 1e3, mppSec * 1e3, (expandSec + mppSec) * 1e3,
                 2 * macs / (expandSec + mppSec) / 1e9, maxDiff, maxVal))

    // Fused variant: expand tiles in threadgroup memory inside the kernel.
    guard let fusedFn = library.makeFunction(name: "proj_nvfp4") else {
        throw MetalEngineError.functionNotFound("proj_nvfp4")
    }
    let fusedPso = try ctx.device.makeComputePipelineState(function: fusedFn)
    guard let cBuf2 = ctx.device.makeBuffer(length: mp * N * 4, options: .storageModeShared) else {
        throw MetalEngineError.commandBufferFailed
    }
    memset(cBuf2.contents(), 0, mp * N * 4)
    func encodeFused() throws {
        try ctx.runGroups(
            fusedPso,
            buffers: [(wBuf, 0, 0), (sBuf, 0, 1), (gBuf, 0, 2), (aBuf, 0, 3), (cBuf2, 0, 4)],
            constants: [(UInt32(K), 5), (UInt32(N), 6), (UInt32(tilesM), 7), (UInt32(0), 8)],
            groups: tilesM * (N / 32),
            threadsPerGroup: 32
        )
    }
    try encodeFused()
    try ctx.beginBatch()
    for _ in 0..<repeats { try encodeFused() }
    let fusedSec = try ctx.endBatch() / Double(repeats)
    let c2 = cBuf2.contents().bindMemory(to: Float.self, capacity: mp * N)
    var fusedDiff: Float = 0
    for t in 0..<tokens {
        for n in 0..<N {
            fusedDiff = max(fusedDiff, abs(c2[t * N + n] - scalarY[t * N + n]))
        }
    }
    print(String(format: "fused  M=%d: %.3f ms (%.1f GFLOP/s), parity max |diff| %.3g (scale %.3g)",
                 tokens, fusedSec * 1e3, 2 * macs / fusedSec / 1e9, fusedDiff, maxVal))
    exit(0)
}

// MPP TensorOps availability probe: 32x32x32 BF16 matmul on the runtime
// compiler (no offline `metal` tool needed).
if args.contains("--mpp") {
    let ctx = try MetalContext()
    let source = try String(contentsOf: URL(fileURLWithPath: "evals/reference/mpp_toy.metal"), encoding: .utf8)
    let options = MTLCompileOptions()
    if #available(macOS 26.0, *) {
        options.languageVersion = .version4_0
    } else {
        print("mpp tensorops requires macOS 26")
        exit(1)
    }
    let library = try ctx.device.makeLibrary(source: source, options: options)
    guard let fn = library.makeFunction(name: "mul") else { throw MetalEngineError.functionNotFound("mul") }
    let pso = try ctx.device.makeComputePipelineState(function: fn)

    let s = 32
    var a = [Float](repeating: 0, count: s * s)
    var b = [Float](repeating: 0, count: s * s)
    var state: UInt64 = 7
    func next() -> Float {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        return Float(Int32(truncatingIfNeeded: state >> 33)) / Float(Int32.max)
    }
    for i in 0..<(s * s) { a[i] = next(); b[i] = next() }
    func toBF16(_ v: Float) -> UInt16 { UInt16(truncatingIfNeeded: v.bitPattern >> 16) }
    func fromBF16(_ v: UInt16) -> Float { Float(bitPattern: UInt32(v) << 16) }
    let aBits = a.map(toBF16)
    let bBits = b.map(toBF16)
    a = aBits.map(fromBF16)
    b = bBits.map(fromBF16)

    guard let aBuf = ctx.device.makeBuffer(length: aBits.count * 2, options: .storageModeShared),
          let bBuf = ctx.device.makeBuffer(length: bBits.count * 2, options: .storageModeShared),
          let cBuf = ctx.device.makeBuffer(length: s * s * 4, options: .storageModeShared) else {
        throw MetalEngineError.commandBufferFailed
    }
    aBits.withUnsafeBytes { memcpy(aBuf.contents(), $0.baseAddress!, $0.count) }
    bBits.withUnsafeBytes { memcpy(bBuf.contents(), $0.baseAddress!, $0.count) }
    memset(cBuf.contents(), 0, s * s * 4)

    guard let cb = ctx.queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else {
        throw MetalEngineError.commandBufferFailed
    }
    enc.setComputePipelineState(pso)
    enc.setBuffer(aBuf, offset: 0, index: 0)
    enc.setBuffer(bBuf, offset: 0, index: 1)
    enc.setBuffer(cBuf, offset: 0, index: 2)
    enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    enc.endEncoding()
    cb.commit()
    await cb.completed()
    if let e = cb.error { throw e }
    let cBits = cBuf.contents().bindMemory(to: Float.self, capacity: s * s)
    var maxDiff: Float = 0
    for r in 0..<s {
        for c in 0..<s {
            var acc: Float = 0
            for k in 0..<s { acc += a[r * s + k] * b[k * s + c] }
            maxDiff = max(maxDiff, abs(cBits[r * s + c] - acc))
        }
    }
    print(String(format: "mpp tensorops 32x32x32: max |gpu - cpu| = %.4g", maxDiff))
    exit(0)
}

// MPP TensorOps projection [tokens x K] x [K x 2560] vs a CPU reference.
// K defaults to 1024 (the real FFN projection, real w1 weights, full check).
if args.contains("--mpp-proj") {
    let pi = args.firstIndex(of: "--mpp-proj")!
    let tokens = Int(args[pi + 1]) ?? 308
    let K = args.count > pi + 2 ? Int(args[pi + 2])! : 1024
    let N = 2560
    let ctx = try MetalContext()
    let source = try String(contentsOf: URL(fileURLWithPath: "evals/reference/mpp_proj.metal"), encoding: .utf8)
    let options = MTLCompileOptions()
    if #available(macOS 26.0, *) { options.languageVersion = .version4_0 } else { exit(1) }
    let library = try ctx.device.makeLibrary(source: source, options: options)
    guard let fn = library.makeFunction(name: "proj") else { throw MetalEngineError.functionNotFound("proj") }
    let pso = try ctx.device.makeComputePipelineState(function: fn)

    let mp = (tokens + 31) / 32 * 32
    var state: UInt64 = 11
    func next() -> Float {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        return Float(Int32(truncatingIfNeeded: state >> 33)) / Float(Int32.max)
    }
    func bf16Round(_ v: Float) -> Float {
        Float(bitPattern: UInt32(UInt16(truncatingIfNeeded: v.bitPattern >> 16)) << 16)
    }
    var aBits = [UInt16](repeating: 0, count: mp * K)
    for i in 0..<(tokens * K) { aBits[i] = UInt16(truncatingIfNeeded: bf16Round(next()).bitPattern >> 16) }
    let aVals = aBits.map { Float(bitPattern: UInt32($0) << 16) }

    let real = K == 1024
    var bBits = [UInt16](repeating: 0, count: N * K)
    if real {
        let wName = "model.vision_tower.layers.0.feed_forward.w1.weight"
        let store = try OllamaModel(name: "lfm3-omni:latest")
        let wFile = try MappedSafetensors(url: store.url(wName))
        bBits = try wFile.withTensor(wName) { info, raw in
            (0..<(N * K)).map { raw.loadUnaligned(fromByteOffset: $0 * 2, as: UInt16.self) }
        }
    } else {
        for i in 0..<(N * K) { bBits[i] = UInt16(truncatingIfNeeded: bf16Round(next()).bitPattern >> 16) }
    }
    let bVals = bBits.map { Float(bitPattern: UInt32($0) << 16) }

    guard let aBuf = ctx.buffer(aBits), let bBuf = ctx.buffer(bBits),
          let cBuf = ctx.device.makeBuffer(length: mp * N * 4, options: .storageModeShared) else {
        throw MetalEngineError.commandBufferFailed
    }
    memset(cBuf.contents(), 0, mp * N * 4)
    let tilesM = mp / 32
    let tiles = tilesM * (N / 32)
    func encodeMPP() throws {
        try ctx.runGroups(pso, buffers: [(aBuf, 0, 0), (bBuf, 0, 1), (cBuf, 0, 2)],
                          constants: [(UInt32(K), 3), (UInt32(N), 4), (UInt32(tilesM), 5)],
                          groups: tiles, threadsPerGroup: 32)
    }
    try encodeMPP()
    let repeats = 20
    try ctx.beginBatch()
    for _ in 0..<repeats { try encodeMPP() }
    let mppSeconds = try ctx.endBatch() / Double(repeats)

    let c = cBuf.contents().bindMemory(to: Float.self, capacity: mp * N)
    var maxDiff: Float = 0
    var maxVal: Float = 0
    aVals.withUnsafeBufferPointer { ab in
        bVals.withUnsafeBufferPointer { bb in
            for t in 0..<tokens {
                for n in 0..<N {
                    var acc: Float = 0
                    let ao = t * K
                    let bo = n * K
                    for k in 0..<K { acc += ab[ao + k] * bb[bo + k] }
                    maxDiff = max(maxDiff, abs(c[t * N + n] - acc))
                    maxVal = max(maxVal, abs(acc))
                }
            }
        }
    }
    var tailMax: Float = 0
    for t in tokens..<mp {
        for n in 0..<N { tailMax = max(tailMax, abs(c[t * N + n])) }
    }
    let macs = Double(tokens) * Double(K) * Double(N)
    print(String(format: "mpp projection K=%d %d tokens (%@ weights): %.3f ms, %.1f GFLOP/s, full parity max |diff| %.3g (scale %.3g), tail max %.3g",
                 K, tokens, real ? "real w1" : "random", mppSeconds * 1e3, 2 * macs / mppSeconds / 1e9, maxDiff, maxVal, tailMax))
    exit(0)
}

// Image preprocessing cross-check against the media.go port.
if args.contains("--preprocess") {
    let raw = try Data(contentsOf: URL(fileURLWithPath: "evals/reference/image_test_rgb.bin"))
    let rgb = [UInt8](raw)
    let p = LFM3ImagePreprocess.prepare(rgb: rgb, width: 100, height: 61)
    var out = Data()
    p.pixels.withUnsafeBufferPointer { out.append(Data(buffer: $0)) }
    try out.write(to: URL(fileURLWithPath: "evals/reference/image_swift_patches.bin"))
    try "\(p.gridHeight) \(p.gridWidth)\n".write(toFile: "evals/reference/image_swift_geom.txt", atomically: true, encoding: .utf8)
    print("preprocess: grid \(p.gridHeight)x\(p.gridWidth), \(p.pixels.count) values")
    exit(0)
}

// BF16 FFN up-projection benchmark: [tokens x 1024] x [1024 x 2560].
if args.contains("--projection") {
    let tokens = Int(args[args.firstIndex(of: "--projection")! + 1]) ?? 308
    let store = try OllamaModel(name: "lfm3-omni:latest")
    let vision = LFM3VisionGPUModel(store: store, ctx: try MetalContext())
    _ = try vision.benchmarkProjection(tokens: tokens, repeats: 2)
    let (sec, dispatches) = try vision.benchmarkProjection(tokens: tokens, repeats: 20)
    let macs = Double(tokens) * 1024 * 2560
    let bytes = Double(dispatches) * 2560 * 1024 * 2
    print(String(format: "projection %d tokens: %.3f ms, %.1f GFLOP/s, %.1f GB/s, %d dispatches",
                 tokens, sec * 1e3, 2 * macs / sec / 1e9, bytes / sec / 1e9, dispatches))
    exit(0)
}

// Full image path: fresh-request TTFT, single timer around
// preprocess -> vision tower -> projector -> text decoder -> first token.
// --image [<png-or-jpeg> | <rgb.bin> <width> <height>]
if args.contains("--image") {
    let ii = args.firstIndex(of: "--image")!
    let mediaArgs = Array(args.dropFirst(ii + 1).prefix { !$0.hasPrefix("--") })
    let image: (width: Int, height: Int, rgb: [UInt8])
    switch mediaArgs.count {
    case 0:
        let data = try Data(contentsOf: URL(fileURLWithPath: "evals/reference/image_test_rgb.bin"))
        image = (100, 61, [UInt8](data))
    case 1:
        let data = try Data(contentsOf: URL(fileURLWithPath: mediaArgs[0]))
        do {
            image = try LFM3ImagePreprocess.decodeRGB(data)
        } catch {
            FileHandle.standardError.write(Data("--image could not decode an image file; raw RGB requires width and height\n".utf8))
            exit(2)
        }
    case 3:
        guard let width = Int(mediaArgs[1]), let height = Int(mediaArgs[2]), width > 0, height > 0 else {
            FileHandle.standardError.write(Data("--image requires positive raw RGB dimensions\n".utf8))
            exit(2)
        }
        let data = try Data(contentsOf: URL(fileURLWithPath: mediaArgs[0]))
        let (area, areaOverflow) = width.multipliedReportingOverflow(by: height)
        let (bytes, byteOverflow) = area.multipliedReportingOverflow(by: 3)
        guard !areaOverflow, !byteOverflow, data.count == bytes else {
            FileHandle.standardError.write(Data("--image raw RGB byte count does not match its dimensions\n".utf8))
            exit(2)
        }
        image = (width, height, [UInt8](data))
    default:
        FileHandle.standardError.write(Data("--image takes a PNG or JPEG, or a raw RGB file with width and height\n".utf8))
        exit(2)
    }
    let (imageW, imageH, rgb) = image
    let context = requestedContext(default: 4096)
    var generate = 1
    if let index = args.firstIndex(of: "--generate") {
        guard args.indices.contains(index + 1),
              let count = Int(args[index + 1]), count > 0 else {
            FileHandle.standardError.write(Data("--generate requires a positive integer\n".utf8))
            exit(2)
        }
        generate = count
    }
    let store = try OllamaModel(name: "lfm3-omni:latest")
    let ctx = try MetalContext()
    let vision = LFM3VisionGPUModel(
        store: store, ctx: ctx, useSIMDAttention: !args.contains("--scalar-vision-attn")
    )
    let gpuModel = try LFM3GPUModel(
        leanFrom: store, ctx: ctx, quantizedHead: args.contains("--fast-head")
    )
    let prefix: ArraySlice<Int>
    let suffix: ArraySlice<Int>
    if args.contains("--image-template") {
        guard let marker = ids.firstIndex(of: 125030), ids.lastIndex(of: 125030) == marker else {
            FileHandle.standardError.write(Data("--image-template requires exactly one image ID (125030) in the prompt file\n".utf8))
            exit(2)
        }
        prefix = ids[..<marker]
        suffix = ids[(marker + 1)...]
    } else {
        prefix = []
        suffix = try String(contentsOfFile: "evals/reference/image_prompt_text.ids", encoding: .utf8)
            .split(separator: " ").map { Int($0)! }[...]
    }
    let mediaStart = prefix.count + 1
    func imagePrompt(_ imageTokens: Int) -> [Int] {
        Array(prefix) + [125009] + Array(repeating: 125030, count: imageTokens) + [125010] + suffix
    }

    // Warm weights and pipelines first; the timed run below is a fresh request.
    let warm = LFM3ImagePreprocess.prepare(rgb: rgb, width: imageW, height: imageH)
    let warmIds = imagePrompt(warm.tokens)
    guard warmIds.count <= context, generate - 1 <= context - warmIds.count else {
        FileHandle.standardError.write(Data("Image, prompt and requested generation exceed --context \(context)\n".utf8))
        exit(2)
    }
    let warmFeatures = try vision.forward(pixels: warm.pixels, height: warm.gridHeight, width: warm.gridWidth)
    _ = try gpuModel.forward(tokenIDs: warmIds, session: try makeSession(gpuModel, context: context),
                             argmaxOnly: true,
                             media: MediaFeatures(startRow: mediaStart, rows: warm.tokens, values: warmFeatures))

    let t0 = Date()
    let prepared = LFM3ImagePreprocess.prepare(rgb: rgb, width: imageW, height: imageH)
    let tPre = Date()
    let features = try vision.forward(pixels: prepared.pixels, height: prepared.gridHeight, width: prepared.gridWidth)
    let tVis = Date()
    let ids = imagePrompt(prepared.tokens)
    let session = try makeSession(gpuModel, context: context)
    let out = try gpuModel.forward(tokenIDs: ids, session: session, argmaxOnly: dumpPath == nil,
                                  media: MediaFeatures(startRow: mediaStart, rows: prepared.tokens, values: features))
    let tEnd = Date()
    let first = dumpPath == nil ? Int(out[0]) : argmax(out)
    print(String(format: "TTFT %.1f ms (preprocess %.1f + vision %.1f + text %.1f) grid %dx%d %d img tokens %d prompt tokens first %d peak RSS %@ physical peak %@",
                 tEnd.timeIntervalSince(t0) * 1e3,
                 tPre.timeIntervalSince(t0) * 1e3,
                 tVis.timeIntervalSince(tPre) * 1e3,
                 tEnd.timeIntervalSince(tVis) * 1e3,
                 prepared.gridHeight, prepared.gridWidth, prepared.tokens, ids.count, first,
                 peakMB(), peakFootprintMB()))
    if let dumpPath {
        try features.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: dumpPath)) }
        try out.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: dumpPath + ".logits")) }
    }
    if generate > 1 {
        let stopping: Set<Int> = args.contains("--image-template") ? [124900, 125014] : []
        var token = first
        var generated: [Int] = []
        while generated.count < generate, !stopping.contains(token) {
            generated.append(token)
            if generated.count < generate {
                let next = try gpuModel.forward(tokenIDs: [token], session: session, argmaxOnly: true)
                token = Int(next[0])
            }
        }
        print("generated ids: " + generated.map(String.init).joined(separator: " "))
    }
    exit(0)
}

// Audio-only generation through the chat template, with the pinned
// suppression list and EOS stop. Usage: --audio-gen <wav> <maxTokens>
if args.contains("--audio-gen") {
    let ai = args.firstIndex(of: "--audio-gen")!
    guard args.indices.contains(ai + 2), let maxTokens = Int(args[ai + 2]), maxTokens > 0 else {
        FileHandle.standardError.write(Data("Usage: lfm3-check --audio-gen input.wav maxTokens [--speech-check]\n".utf8))
        exit(2)
    }
    let wavPath = args[ai + 1]
    let hasImage = args.count > ai + 5 && !args[ai + 3].hasPrefix("--")
    let promptFile = args.firstIndex(of: "--prompt").flatMap { index in
        args.indices.contains(index + 1) ? args[index + 1] : nil
    }
    let audioData = try Data(contentsOf: URL(fileURLWithPath: wavPath))
    let (samples, rate, isSilent) = try LFM3AudioFrontend.decodeWAVWithSilence(audioData)
    // Only the built-in transcription prompt can skip exact-zero audio.
    if !hasImage, promptFile == nil, isSilent {
        print("audio-gen: exact-zero PCM -> NO SPEECH (guard, no model run)")
        print("generated ids: ")
        exit(0)
    }
    let mono = LFM3AudioFrontend.resample(samples, from: rate, to: LFM3AudioFrontend.sampleRate)
    if !hasImage, !args.contains("--prompt"), args.contains("--speech-check"),
       SpeechScreen.likelyNonSpeech(mono) {
        print("audio-gen: low speech confidence -> NO SPEECH (screen, no model run)")
        print("generated ids: ")
        exit(0)
    }
    let store = try OllamaModel(name: "lfm3-omni:latest")
    let ctx = try MetalContext()
    let gpuModel = try LFM3GPUModel(leanFrom: store, ctx: ctx, quantizedHead: args.contains("--fast-head"))
    let encoder = LFM3AudioEncoder(store: store)
    let feats = LFM3AudioFrontend().extract(samples: mono)
    func idFile(_ name: String) throws -> [Int] {
        try String(contentsOfFile: name, encoding: .utf8).split(separator: " ").map { Int($0)! }
    }
    let prefix = try idFile("evals/reference/audio_prompt_prefix.ids")
    let suffix = try idFile("evals/reference/audio_prompt_suffix.ids") + [124901, 124902]
    let audio: (values: [Float], tokens: Int)
    var image: (values: [Float], tokens: Int)?
    if hasImage {
        let vision = LFM3VisionGPUModel(store: store, ctx: ctx)
        let media = try encoder.forward(
            features: feats.data, melBins: LFM3AudioFrontend.melBins, frames: feats.frames
        ) {
            let prepared = LFM3ImagePreprocess.prepare(
                rgb: [UInt8](try Data(contentsOf: URL(fileURLWithPath: args[ai + 3]))),
                width: Int(args[ai + 4])!, height: Int(args[ai + 5])!)
            let values = try vision.forward(
                pixels: prepared.pixels, height: prepared.gridHeight, width: prepared.gridWidth
            )
            return (values: values, tokens: prepared.tokens)
        }
        audio = media.audio
        image = media.other
    } else {
        audio = try encoder.forward(
            features: feats.data, melBins: LFM3AudioFrontend.melBins, frames: feats.frames
        )
    }
    var ids = prefix + [125009] + Array(repeating: 125031, count: audio.tokens) + [125010]
    var spans = [MediaFeatures.Span(startRow: prefix.count + 1, rows: audio.tokens, values: audio.values)]
    if let image {
        spans.append(MediaFeatures.Span(startRow: ids.count + 1, rows: image.tokens, values: image.values))
        ids += [125009] + Array(repeating: 125030, count: image.tokens) + [125010]
    }
    let text = try idFile(hasImage ? "evals/reference/mixed_prompt_text.ids" : (promptFile ?? "evals/reference/audio_prompt_text.ids"))
    ids += text + suffix
    let context = requestedContext(default: 4096)
    guard ids.count <= context, maxTokens <= context - ids.count else {
        FileHandle.standardError.write(Data("Prompt and requested generation exceed --context \(context)\n".utf8))
        exit(2)
    }
    let session = try makeSession(gpuModel, context: context)
    let suppressed: [UInt32] = [124899, 125012, 125015, 125032]
    let eos: Set<Int> = [124900, 125014]
    func pick(_ tokens: [Int], media: MediaFeatures? = nil) throws -> Int {
        let selected = try gpuModel.forward(tokenIDs: tokens, session: session, argmaxOnly: true,
                                            media: media, suppressing: suppressed)
        return Int(selected[0])
    }
    var token = try pick(ids, media: MediaFeatures(spans: spans))
    var generated: [Int] = []
    let t0 = Date()
    while token >= 0 && generated.count < maxTokens && !eos.contains(token) {
        generated.append(token)
        token = try pick([token])
    }
    let dt = Date().timeIntervalSince(t0)
    print(String(format: "audio-gen %d prompt tokens, %d generated in %.0f ms (%.1f tok/s), physical peak %@",
                 ids.count, generated.count, dt * 1e3, Double(generated.count) / dt, peakFootprintMB()))
    print("generated ids: " + generated.map(String.init).joined(separator: " "))
    exit(0)
}

// Mixed request: spoken question + image, both spliced into the decoder.
// Usage: --mixed <image.rgb> <width> <height> <speech.wav>
if args.contains("--mixed") {
    let mi = args.firstIndex(of: "--mixed")!
    let imagePath = args[mi + 1]
    let imageW = Int(args[mi + 2])!
    let imageH = Int(args[mi + 3])!
    let wavPath = args[mi + 4]
    let store = try OllamaModel(name: "lfm3-omni:latest")
    let ctx = try MetalContext()
    let vision = LFM3VisionGPUModel(store: store, ctx: ctx)
    let audioEncoder = LFM3AudioEncoder(store: store)
    let gpuModel = try LFM3GPUModel(leanFrom: store, ctx: ctx, quantizedHead: true)
    let textIds = try String(contentsOfFile: "evals/reference/image_prompt_text.ids", encoding: .utf8)
        .split(separator: " ").map { Int($0)! }

    let (samples, rate) = try LFM3AudioFrontend.decodeWAV(Data(contentsOf: URL(fileURLWithPath: wavPath)))
    let mono = LFM3AudioFrontend.resample(samples, from: rate, to: LFM3AudioFrontend.sampleRate)
    let feats = LFM3AudioFrontend().extract(samples: mono)
    let t0 = Date()
    let (audioEmb, audioTokens) = try audioEncoder.forward(features: feats.data,
                                                          melBins: LFM3AudioFrontend.melBins,
                                                          frames: feats.frames)
    let tAudio = Date()
    let prepared = LFM3ImagePreprocess.prepare(
        rgb: [UInt8](try Data(contentsOf: URL(fileURLWithPath: imagePath))),
        width: imageW, height: imageH)
    let visionFeatures = try vision.forward(pixels: prepared.pixels,
                                           height: prepared.gridHeight, width: prepared.gridWidth)
    let tVis = Date()

    let audioBlock = [125009] + Array(repeating: 125031, count: audioTokens) + [125010]
    let imageBlock = [125009] + Array(repeating: 125030, count: prepared.tokens) + [125010]
    let ids = audioBlock + imageBlock + textIds
    let spans = [
        MediaFeatures.Span(startRow: 1, rows: audioTokens, values: audioEmb),
        MediaFeatures.Span(startRow: audioBlock.count + 1, rows: prepared.tokens, values: visionFeatures),
    ]
    let session = try makeSession(gpuModel, context: requestedContext(default: 512))
    let tDec = Date()
    let out = try gpuModel.forward(tokenIDs: ids, session: session, argmaxOnly: true,
                                   media: MediaFeatures(spans: spans))
    let tEnd = Date()
    print(String(format: "mixed %d tokens (audio %d, image %d): first token %d",
                 ids.count, audioTokens, prepared.tokens, Int(out[0])))
    print(String(format: "  audio %.0f ms, vision %.0f ms, decoder %.0f ms, total %.0f ms",
                 tAudio.timeIntervalSince(t0) * 1e3, tVis.timeIntervalSince(tAudio) * 1e3,
                 tEnd.timeIntervalSince(tDec) * 1e3, tEnd.timeIntervalSince(t0) * 1e3))
    exit(0)
}

// Lean path: no host copy of any weight.
if args.contains("--vision") {
    let store = try OllamaModel(name: "lfm3-omni:latest")
    // Optional: --vision <pixels.bin> <height> <width>
    let vi = args.firstIndex(of: "--vision")!
    let hasFile = args.count > vi + 3
    let pixelsPath = hasFile ? args[vi + 1] : "evals/reference/vision_pixels.bin"
    let gridH = hasFile ? Int(args[vi + 2])! : 8
    let gridW = hasFile ? Int(args[vi + 3])! : 8
    let raw = try Data(contentsOf: URL(fileURLWithPath: pixelsPath))
    let pixels: [Float] = raw.withUnsafeBytes { r in
        (0..<(r.count / 4)).map { r.loadUnaligned(fromByteOffset: $0 * 4, as: Float.self) }
    }
    let t0 = Date()
    let out: [Float]
    if args.contains("--gpu") {
        let vision = LFM3VisionGPUModel(store: store, ctx: try MetalContext())
        _ = try vision.forward(pixels: pixels, height: gridH, width: gridW)
        out = try vision.forward(pixels: pixels, height: gridH, width: gridW)
        print(String(format: "vision gpu %dx%d: %d values in %.2f ms gpu (warm), %.2f s wall total",
                     gridH, gridW, out.count, vision.lastGPUSeconds * 1e3, Date().timeIntervalSince(t0)))
    } else {
        let vision = LFM3VisionModel(store: store)
        out = try vision.forward(pixels: pixels, height: gridH, width: gridW)
        print(String(format: "vision cpu %dx%d: %d values in %.2f s",
                     gridH, gridW, out.count, Date().timeIntervalSince(t0)))
    }
    try out.map { String($0) }.joined(separator: "\n")
        .write(toFile: args.contains("--gpu") ? "evals/reference/vision_gpu.txt" : "evals/reference/vision_swift.txt",
               atomically: true, encoding: .utf8)
    exit(0)
}

if args.contains("--lean") {
    let ctx = try MetalContext()
    let store = try OllamaModel(name: "lfm3-omni:latest")
    let t0 = Date()
    let gpuModel = try LFM3GPUModel(leanFrom: store, ctx: ctx, quantizedHead: args.contains("--fast-head"))
    print(String(format: "lean load: %.2f s, rss %@, peak %@",
                 Date().timeIntervalSince(t0), rssMB(), peakMB()))
    let session = try makeSession(gpuModel, context: requestedContext(default: 512))
    let prefill = try gpuModel.forward(tokenIDs: ids, session: session)
    print("prefill top-5: " + topK(prefill, 5).map { "\($0.0):\(String(format: "%.3f", $0.1))" }.joined(separator: " "))
    var token = argmax(prefill)
    _ = try gpuModel.forward(tokenIDs: [token], session: session)
    let n = 32
    let t1 = Date()
    for _ in 0..<n {
        let l = try gpuModel.forward(tokenIDs: [token], session: session, argmaxOnly: true)
        token = Int(l[0])
    }
    let dt = Date().timeIntervalSince(t1)
    print(String(format: "decode: %.2f ms/token (%.1f tok/s), context %d, rss %@, peak %@",
                 dt / Double(n) * 1e3, Double(n) / dt, session.position, rssMB(), peakMB()))
    exit(0)
}

let start = Date()
let model = try LFM3Model(modelName: "lfm3-omni:latest", maxPositions: ids.count + 1)
print("load: \(String(format: "%.2f", Date().timeIntervalSince(start))) s, peak \(peakMB())")

if args.contains("--session") {
    let gpuModel = try LFM3GPUModel(model: model, ctx: MetalContext(), quantizedHead: args.contains("--fast-head"))
    print("gpu model init, peak \(peakMB())")
    let session = try makeSession(gpuModel, context: requestedContext(default: 4096))
    print("session init, peak \(peakMB()), rss \(rssMB())")
    if dumpPath == nil {
        // The GPU has its own copy of every weight; drop the host copies.
        model.releaseWeights()
        print("released layers, rss \(rssMB())")
        model.releaseWeights(dropEmbedding: true)
        print("released embedding, rss \(rssMB())")
    }
    let prefill = try gpuModel.forward(tokenIDs: ids, session: session)
    print(String(format: "prefill: %.2f ms gpu", gpuModel.lastGPUSeconds * 1e3))
    let next = argmax(prefill)
    let cached = try gpuModel.forward(tokenIDs: [next], session: session)
    let full = try gpuModel.forward(tokenIDs: ids + [next])
    let maxDiff = zip(cached, full).map { abs($0 - $1) }.max() ?? 0
    let scale = full.map { abs($0) }.max() ?? 1
    print("prefill pos \(session.position - 1), decoded token \(next)")
    print(String(format: "decode vs full recompute: max |diff| = %.5g (logit scale %.3g)", maxDiff, scale))
    print("cached top-5: " + topK(cached, 5).map { "\($0.0):\(String(format: "%.3f", $0.1))" }.joined(separator: " "))
    print("full   top-5: " + topK(full, 5).map { "\($0.0):\(String(format: "%.3f", $0.1))" }.joined(separator: " "))

    // Decode throughput, after one warm-up token.
    var token = next
    _ = try gpuModel.forward(tokenIDs: [token], session: session)
    let n = 16
    let t0 = Date()
    var fwdSum = 0.0
    for _ in 0..<n {
        let l = try gpuModel.forward(tokenIDs: [token], session: session, argmaxOnly: true)
        fwdSum += gpuModel.lastGPUSeconds
        token = Int(l[0])
    }
    let dt = Date().timeIntervalSince(t0)
    print(String(format: "decode: %.2f ms/token (%.1f tok/s), context %d",
                 dt / Double(n) * 1e3, Double(n) / dt, session.position))
    print(String(format: "  forward gpu %.2f ms, rest (lm head, readback) %.2f ms",
                 fwdSum / Double(n) * 1e3, (dt - fwdSum) / Double(n) * 1e3))
    if !gpuModel.opLog.isEmpty {
        let s = gpuModel.opLog.prefix(16).map { "\($0.0)=\(String(format: "%.0f", $0.1 * 1e6))us" }
        print("ops us: " + s.joined(separator: " "))
    }
    if !gpuModel.perLayerSeconds.isEmpty {
        let s = gpuModel.perLayerSeconds.map { String(format: "%.2f", $0 * 1e3) }
        print("per layer ms: " + s.joined(separator: " "))
    }
    if ProcessInfo.processInfo.environment["HOLD"] == "1" {
        print("holding, pid \(ProcessInfo.processInfo.processIdentifier)")
        sleep(20)
    }
    exit(0)
}

var dumped: [String] = []
let capture: (String, [Float]) -> Void = { stage, hidden in
    dumped.append("\(stage) " + hidden.map { String(format: "%.8g", $0) }.joined(separator: " "))
}

let fwdStart = Date()
var logits: [Float] = []
if useGPU {
    let gpuModel = try LFM3GPUModel(model: model, ctx: MetalContext(), quantizedHead: args.contains("--fast-head"))
    let repeats = dumpPath == nil ? 4 : 1
    var times: [Double] = []
    for _ in 0..<repeats {
        logits = try gpuModel.forward(tokenIDs: ids, dump: dumpPath == nil ? nil : capture)
        times.append(gpuModel.lastGPUSeconds)
    }
    print("decode done, peak \(peakMB())")
    print("gpu ms: " + times.map { String(format: "%.2f", $0 * 1e3) }.joined(separator: " "))
    if !gpuModel.perLayerSeconds.isEmpty {
        let s = gpuModel.perLayerSeconds.map { String(format: "%.2f", $0 * 1e3) }
        print("per layer ms: " + s.joined(separator: " "))
    }
    if !gpuModel.opLog.isEmpty {
        let s = gpuModel.opLog.prefix(16).map { "\($0.0)=\(String(format: "%.0f", $0.1 * 1e6))us" }
        print("ops us (first attention layer): " + s.joined(separator: " "))
    }
} else {
    logits = try model.forward(tokenIDs: ids, dump: capture)
}
print("forward: \(String(format: "%.2f", Date().timeIntervalSince(fwdStart))) s")

if let dumpPath {
    try (dumped.joined(separator: "\n") + "\n").write(toFile: dumpPath, atomically: true, encoding: .utf8)
    print("dumped \(dumped.count) stages to \(dumpPath)")
}

let ranked = logits.enumerated().sorted { $0.element > $1.element }.prefix(topK)
let maxLogit = logits.max() ?? 0
for (id, value) in ranked {
    print("\(id)\t\(value - maxLogit)")
}
