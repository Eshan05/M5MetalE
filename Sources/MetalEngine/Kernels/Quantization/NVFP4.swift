import Foundation
import Metal

/// NVFP4 (NVIDIA ModelOpt): 4-bit E2M1 values, one FP8 E4M3 scale per 16
/// values, and one FP32 global scale per tensor.
///
/// Packing assumption (ModelOpt convention): within each byte, the even
/// element is the low nibble and the odd element the high nibble; bytes are
/// little-endian inside the stored U32 words. This is validated end-to-end
/// once a full forward pass can be compared against the reference model.
public struct NVFP4Matrix {
    public let rows: Int
    public let cols: Int
    public let packed: [UInt32]   // rows * cols/8
    public let scales: [UInt8]    // rows * cols/16, E4M3
    public let globalScale: Float

    public static let e2m1: [Float] = [
        0, 0.5, 1, 1.5, 2, 3, 4, 6,
        0, -0.5, -1, -1.5, -2, -3, -4, -6,
    ]

    public static let e4m3Table: [Float] = (0..<256).map { byte in
        let bits = UInt32(byte)
        let sign = (bits >> 7) & 1 == 1 ? -1.0 : 1.0
        let exp = Int((bits >> 3) & 0xF)
        let man = Double(bits & 0x7) / 8
        let value = exp == 0
            ? man * pow(2.0, -6.0)
            : (1 + man) * pow(2.0, Double(exp) - 7.0)
        return Float(sign * value)
    }

    public static func e4m3(_ byte: UInt8) -> Float {
        e4m3Table[Int(byte)]
    }

    public init(rows: Int, cols: Int, packed: [UInt32], scales: [UInt8], globalScale: Float) {
        self.rows = rows
        self.cols = cols
        self.packed = packed
        self.scales = scales
        self.globalScale = globalScale
    }

    /// Quantizes a matrix to NVFP4, reading one row at a time through
    /// `fillRow` (two passes), so callers can stream from a mapping instead
    /// of materializing the whole matrix.
    public static func quantize(
        rows: Int, cols: Int,
        fillRow: (Int, UnsafeMutableBufferPointer<Float>) -> Void
    ) -> NVFP4Matrix {
        precondition(cols % 16 == 0)
        let blocksPerRow = cols / 16
        let wordsPerRow = cols / 8
        var blockScales = [Float](repeating: 0, count: rows * blocksPerRow)
        var maxBlockScale: Float = 0
        var row = [Float](repeating: 0, count: cols)
        for r in 0..<rows {
            row.withUnsafeMutableBufferPointer { fillRow(r, $0) }
            for b in 0..<blocksPerRow {
                var amax: Float = 0
                for j in 0..<16 {
                    let v = abs(row[b * 16 + j])
                    if v > amax { amax = v }
                }
                let s = amax / 6
                blockScales[r * blocksPerRow + b] = s
                if s > maxBlockScale { maxBlockScale = s }
            }
        }
        let global = maxBlockScale > 0 ? maxBlockScale / 448 : 1
        var packed = [UInt32](repeating: 0, count: rows * wordsPerRow)
        var scales = [UInt8](repeating: 0, count: rows * blocksPerRow)
        for r in 0..<rows {
            row.withUnsafeMutableBufferPointer { fillRow(r, $0) }
            for b in 0..<blocksPerRow {
                let idx = r * blocksPerRow + b
                let enc = e4m3Encode(blockScales[idx] / global)
                scales[idx] = enc
                let actual = e4m3(enc) * global
                if actual == 0 { continue }
                let inv = 1 / actual
                for j in 0..<16 {
                    let code = e2m1Encode(row[b * 16 + j] * inv)
                    let elem = b * 16 + j
                    packed[r * wordsPerRow + elem / 8] |= UInt32(code) << (4 * UInt32(elem % 8))
                }
            }
        }
        return NVFP4Matrix(rows: rows, cols: cols, packed: packed, scales: scales, globalScale: global)
    }

    public static func quantize(bf16 bits: [UInt16], rows: Int, cols: Int) -> NVFP4Matrix {
        precondition(bits.count == rows * cols)
        return quantize(rows: rows, cols: cols) { r, out in
            for j in 0..<cols { out[j] = bf16ToFloat(bits[r * cols + j]) }
        }
    }

    public static func bf16ToFloat(_ b: UInt16) -> Float {
        Float(bitPattern: UInt32(b) << 16)
    }

    private static let e2m1Magnitudes: [Float] = [0, 0.5, 1, 1.5, 2, 3, 4, 6]

    static func e2m1Encode(_ v: Float) -> UInt8 {
        let sign: UInt8 = v < 0 ? 8 : 0
        let a = abs(v)
        var best: UInt8 = 0
        var bestDiff = Float.greatestFiniteMagnitude
        for (i, m) in e2m1Magnitudes.enumerated() {
            let diff = abs(m - a)
            if diff < bestDiff { bestDiff = diff; best = UInt8(i) }
        }
        return sign | best
    }

    /// Positive finite E4M3 values sorted, with their byte codes.
    static let e4m3Sorted: [(value: Float, code: UInt8)] = (0..<127)
        .map { (e4m3(UInt8($0)), UInt8($0)) }
        .sorted { $0.0 < $1.0 }

    static func e4m3Encode(_ v: Float) -> UInt8 {
        let a = min(abs(v), 448)
        var lo = 0, hi = e4m3Sorted.count - 1
        while lo < hi {
            let mid = (lo + hi) / 2
            if e4m3Sorted[mid].value < a { lo = mid + 1 } else { hi = mid }
        }
        var best = e4m3Sorted[lo]
        if lo > 0 && abs(e4m3Sorted[lo - 1].value - a) <= abs(best.value - a) {
            best = e4m3Sorted[lo - 1]
        }
        let sign: UInt8 = v < 0 ? 0x80 : 0
        return sign | best.code
    }

    public init(weight: Data, weightShape: [Int], scale: Data, scaleShape: [Int], globalScaleData: Data) {
        rows = weightShape[0]
        cols = weightShape[1] * 8
        precondition(scaleShape == [rows, cols / 16])

        var words = [UInt32](repeating: 0, count: weight.count / 4)
        weight.withUnsafeBytes { raw in
            for i in words.indices {
                words[i] = UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: i * 4, as: UInt32.self))
            }
        }
        packed = words
        scales = [UInt8](scale)
        globalScale = globalScaleData.withUnsafeBytes { $0.loadUnaligned(as: Float.self) }
    }

    public static func load(from model: OllamaModel, tensor baseName: String) throws -> NVFP4Matrix {
        let file = try model.open(baseName)
        let w = try file.tensor(named: baseName)
        let s = try file.tensor(named: baseName + ".scale")
        let g = try file.tensor(named: baseName + ".global_scale")
        return NVFP4Matrix(
            weight: w.data, weightShape: w.shape,
            scale: s.data, scaleShape: s.shape,
            globalScaleData: g.data
        )
    }

    /// Full dequantization (CPU reference; large for real weights).
    public func dequantized() -> [Float] {
        var out = [Float](repeating: 0, count: rows * cols)
        let wordsPerRow = cols / 8
        let blocksPerRow = cols / 16
        for r in 0..<rows {
            for b in 0..<blocksPerRow {
                let s = Self.e4m3(scales[r * blocksPerRow + b]) * globalScale
                for k in 0..<2 {
                    let word = packed[r * wordsPerRow + b * 2 + k]
                    for j in 0..<8 {
                        let nibble = Int((word >> (4 * UInt32(j))) & 0xF)
                        out[r * cols + b * 16 + k * 8 + j] = Self.e2m1[nibble] * s
                    }
                }
            }
        }
        return out
    }

    /// y = W x, dequantizing on the fly (CPU reference).
    public func matvecCPU(_ x: [Float]) -> [Float] {
        precondition(x.count == cols)
        let wordsPerRow = cols / 8
        let blocksPerRow = cols / 16
        var y = [Float](repeating: 0, count: rows)
        for r in 0..<rows {
            var acc: Float = 0
            for b in 0..<blocksPerRow {
                let s = Self.e4m3(scales[r * blocksPerRow + b]) * globalScale
                for k in 0..<2 {
                    let word = packed[r * wordsPerRow + b * 2 + k]
                    for j in 0..<8 {
                        let nibble = Int((word >> (4 * UInt32(j))) & 0xF)
                        acc += Self.e2m1[nibble] * s * x[b * 16 + k * 8 + j]
                    }
                }
            }
            y[r] = acc
        }
        return y
    }
}

public enum NVFP4GEMV {
    public static let threadsPerGroup = 128

    public static func gpu(_ ctx: MetalContext, matrix: NVFP4Matrix, x: [Float]) throws -> [Float] {
        try gpu(ctx, matrix: matrix, x: x, function: "gemv_nvfp4")
    }

    public static func gpuThreadgroup(_ ctx: MetalContext, matrix: NVFP4Matrix, x: [Float]) throws -> [Float] {
        try gpu(ctx, matrix: matrix, x: x, function: "gemv_nvfp4_tg")
    }

    private static func gpu(
        _ ctx: MetalContext, matrix: NVFP4Matrix, x: [Float], function: String
    ) throws -> [Float] {
        let (pso, buffers, constants) = try setup(ctx, matrix: matrix, x: x, function: function)
        guard let y = buffers.first(where: { $0.index == 4 })?.buffer else {
            throw MetalEngineError.commandBufferFailed
        }
        if function == "gemv_nvfp4_tg" {
            try ctx.runGroups(pso, buffers: buffers, constants: constants,
                              groups: matrix.rows, threadsPerGroup: threadsPerGroup)
        } else {
            try ctx.run(pso, buffers: buffers, constants: constants, threads: matrix.rows)
        }
        let out = y.contents().bindMemory(to: Float.self, capacity: matrix.rows)
        return Array(UnsafeBufferPointer(start: out, count: matrix.rows))
    }

    /// Average GPU seconds per dispatch of the v0 kernel.
    public static func time(
        _ ctx: MetalContext, matrix: NVFP4Matrix, x: [Float], repeats: Int
    ) throws -> Double {
        let (pso, buffers, constants) = try setup(ctx, matrix: matrix, x: x, function: "gemv_nvfp4")
        return try ctx.run(pso, buffers: buffers, constants: constants, threads: matrix.rows, repeats: repeats)
    }

    /// Average GPU seconds per dispatch of the threadgroup kernel.
    public static func timeThreadgroup(
        _ ctx: MetalContext, matrix: NVFP4Matrix, x: [Float], repeats: Int
    ) throws -> Double {
        let (pso, buffers, constants) = try setup(ctx, matrix: matrix, x: x, function: "gemv_nvfp4_tg")
        return try ctx.runGroups(pso, buffers: buffers, constants: constants,
                                 groups: matrix.rows, threadsPerGroup: threadsPerGroup, repeats: repeats)
    }

    private static func setup(
        _ ctx: MetalContext, matrix: NVFP4Matrix, x: [Float], function: String
    ) throws -> (MTLComputePipelineState, [(buffer: MTLBuffer, index: Int)], [(value: UInt32, index: Int)]) {
        precondition(x.count == matrix.cols)
        guard let w = ctx.buffer(matrix.packed),
              let s = ctx.buffer(matrix.scales),
              let g = ctx.buffer([matrix.globalScale]),
              let xb = ctx.buffer(x),
              let y = ctx.device.makeBuffer(
                  length: matrix.rows * MemoryLayout<Float>.stride,
                  options: .storageModeShared
              ) else {
            throw MetalEngineError.commandBufferFailed
        }
        let pso = try ctx.pipeline(function, in: "nvfp4_gemv")
        let buffers: [(MTLBuffer, Int)] = [(w, 0), (s, 1), (g, 2), (xb, 3), (y, 4)]
        let constants: [(UInt32, Int)] = [(UInt32(matrix.rows), 5), (UInt32(matrix.cols), 6)]
        return (pso, buffers, constants)
    }
}

/// Projection benchmarks for the prefill path (real checkpoint tensors).
public enum NVFP4Bench {
    /// Average seconds per multi-token projection through one tensor.
    public static func projection(
        store: OllamaModel, ctx: MetalContext, tensor: String, tokens: Int, repeats: Int = 20
    ) throws -> Double {
        let matrix = try NVFP4Matrix.load(from: store, tensor: tensor)
        let linear = try NVFP4Linear(ctx, matrix)
        guard let x = ctx.buffer((0..<(tokens * matrix.cols)).map { i in Float(i % 7) * 0.1 }),
              let y = ctx.device.makeBuffer(
                  length: tokens * matrix.rows * MemoryLayout<Float>.stride,
                  options: .storageModeShared) else {
            throw MetalEngineError.commandBufferFailed
        }
        func once() throws {
            if tokens == 1 { try linear.run(ctx, x: x, y: y) }
            else { try linear.runTokens(ctx, x: x, tokens: tokens, y: y) }
        }
        try ctx.beginBatch()
        try once()
        _ = try ctx.endBatch()
        try ctx.beginBatch()
        for _ in 0..<repeats { try once() }
        return try ctx.endBatch() / Double(repeats)
    }
}

extension NVFP4Bench {
    /// Single multi-token projection with explicit input, for parity checks.
    public static func projectionOutput(
        store: OllamaModel, ctx: MetalContext, tensor: String, tokens: Int, x values: [Float]
    ) throws -> [Float] {
        let matrix = try NVFP4Matrix.load(from: store, tensor: tensor)
        precondition(values.count == tokens * matrix.cols)
        let linear = try NVFP4Linear(ctx, matrix)
        guard let x = ctx.buffer(values),
              let y = ctx.device.makeBuffer(
                  length: tokens * matrix.rows * MemoryLayout<Float>.stride,
                  options: .storageModeShared) else {
            throw MetalEngineError.commandBufferFailed
        }
        try ctx.beginBatch()
        try linear.runTokens(ctx, x: x, tokens: tokens, y: y)
        try ctx.endBatch()
        let p = y.contents().bindMemory(to: Float.self, capacity: tokens * matrix.rows)
        return Array(UnsafeBufferPointer(start: p, count: tokens * matrix.rows))
    }
}
