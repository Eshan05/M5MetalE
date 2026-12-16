import Foundation
import Metal

extension NVFP4Matrix {
    /// Same two passes and rounding as quantize, directly into the shared GPU
    /// buffers. Finite BF16 magnitudes sort in unsigned bit order.
    static func packHead(_ ctx: MetalContext, bf16: UnsafeRawBufferPointer, rows: Int, cols: Int)
        throws -> (MTLBuffer, MTLBuffer, MTLBuffer) {
        guard rows > 0, cols > 0, cols.isMultiple(of: 16), rows <= Int.max / 2 / cols,
              bf16.count == rows * cols * 2 else { throw SafetensorsError.badHeader }
        let blocks = rows * cols / 16
        typealias Block = SIMD16<UInt16>
        let mask = Block(repeating: 0x7fff)
        var peak = Block.zero
        for b in 0..<blocks {
            peak = pointwiseMax(peak, bf16.loadUnaligned(fromByteOffset: b * 32, as: Block.self) & mask)
        }
        let maximum = bf16ToFloat(peak.max()) / 6
        let global = maximum > 0 ? maximum / 448 : 1
        guard maximum.isFinite, global > 0 else { throw SafetensorsError.badHeader }
        guard let packed = ctx.device.makeBuffer(length: blocks * 8, options: .storageModeShared),
              let scales = ctx.device.makeBuffer(length: blocks, options: .storageModeShared),
              let scale = ctx.buffer([global]) else { throw MetalEngineError.commandBufferFailed }

        // Both arguments to the quantizer have a small, discrete domain.
        // Lookup preserves the reference implementation's tie and sign rules.
        let scaleOf = (0..<32768).map { e4m3Encode((bf16ToFloat(UInt16($0)) / 6) / global) }
        var table = [UInt8](repeating: 0, count: 127 * 65536)
        for s in 1...126 {
            let inv = 1 / (e4m3(UInt8(s)) * global)
            for v in 0..<65536 {
                table[s * 65536 + v] = e2m1Encode(bf16ToFloat(UInt16(v)) * inv)
            }
        }

        // concurrentPerform joins before the borrowed buffers leave scope.
        // Each block owns one scale byte and one 64-bit word.
        nonisolated(unsafe) let input = bf16
        nonisolated(unsafe) let dst = packed.contents()
        nonisolated(unsafe) let enc = scales.contents()
        let codes = table
        let stride = 65536
        DispatchQueue.concurrentPerform(iterations: (blocks + stride - 1) / stride) { i in
            for b in i * stride..<min(blocks, (i + 1) * stride) {
                let v = input.loadUnaligned(fromByteOffset: b * 32, as: Block.self)
                let s = scaleOf[Int((v & mask).max())]
                enc.storeBytes(of: s, toByteOffset: b, as: UInt8.self)
                var word: UInt64 = 0
                for lane in 0..<16 {
                    let code = codes[Int(s) * 65536 + Int(v[lane])]
                    word |= UInt64(code) << (lane * 4)
                }
                dst.storeBytes(of: word, toByteOffset: b * 8, as: UInt64.self)
            }
        }
        return (packed, scales, scale)
    }
}
