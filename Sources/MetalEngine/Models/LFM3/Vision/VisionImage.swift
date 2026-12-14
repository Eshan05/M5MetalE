import Foundation
#if canImport(ImageIO)
import ImageIO
import CoreGraphics
#endif

/// Image preprocessing for the LFM3 vision tower: port of Ollama's
/// `lfm3/media.go` (resize grid, bicubic resample, patchify).
public enum LFM3ImagePreprocess {
    public static let patchSize = 16
    public static let mergeSize = 2
    public static let temporalPatch = 2
    public static let minPixels = 65536
    public static let maxPixels = 2097152
    static let maxPatches = maxPixels / (patchSize * patchSize)

    public struct Prepared {
        public let pixels: [Float]
        public let gridHeight: Int
        public let gridWidth: Int
        public var tokens: Int { gridHeight * gridWidth / (mergeSize * mergeSize) }
    }

    public enum Failure: Error { case badImage, badPlan }

    /// Decodes PNG/JPEG data into tightly packed RGB (alpha dropped).
    public static func decodeRGB(_ data: Data) throws -> (width: Int, height: Int, rgb: [UInt8]) {
        #if canImport(ImageIO)
        guard let source = CGImageSourceCreateWithData(data as CFData, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw Failure.badImage
        }
        return try decodeRGB(image)
        #else
        throw Failure.badImage
        #endif
    }

    #if canImport(ImageIO)
    /// Reuse the same RGB layout for decoded video frames and stills.
    package static func decodeRGB(_ image: CGImage) throws -> (width: Int, height: Int, rgb: [UInt8]) {
        let width = image.width
        let height = image.height
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        let space = CGColorSpaceCreateDeviceRGB()
        let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue)
        guard let context = CGContext(
            data: &rgba, width: width, height: height, bitsPerComponent: 8,
            bytesPerRow: width * 4, space: space, bitmapInfo: info.rawValue
        ) else { throw Failure.badImage }
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        var rgb = [UInt8](repeating: 0, count: width * height * 3)
        for i in 0..<(width * height) {
            rgb[i * 3] = rgba[i * 4]
            rgb[i * 3 + 1] = rgba[i * 4 + 1]
            rgb[i * 3 + 2] = rgba[i * 4 + 2]
        }
        return (width, height, rgb)
    }
    #endif

    public static func resizeGrid(height: Int, width: Int) -> (height: Int, width: Int) {
        resizeGrid(height: height, width: width, minPixels: minPixels, maxPixels: maxPixels)
    }

    /// Each merged 32x32 cell in a temporal pair consumes one decoder token.
    /// Share the checkpoint's pixel allowance across the full sampled clip.
    package static func videoGrid(height: Int, width: Int, pairs: Int,
                                  availableTokens: Int, patchLimit: Int) throws -> (height: Int, width: Int) {
        guard height > 0, width > 0, (1...192).contains(pairs),
              Double(max(width, height)) / Double(min(width, height)) <= 200 else { throw Failure.badImage }
        let tokens = min(availableTokens / pairs, patchLimit / (mergeSize * mergeSize), 12288 / pairs)
        guard tokens > 0 else { throw Failure.badPlan }
        let factor = patchSize * mergeSize
        let scale = max(1.0, Double(factor) / Double(min(height, width)))
        let budget = tokens * factor * factor
        return resizeGrid(height: Int(Double(height) * scale), width: Int(Double(width) * scale),
                          minPixels: min(budget, 4096 / (2 * pairs)), maxPixels: budget)
    }

    private static func resizeGrid(height: Int, width: Int, minPixels: Int, maxPixels: Int)
        -> (height: Int, width: Int) {
        let factor = patchSize * mergeSize
        let scaleUnit = Double(factor)
        let cap = maxPixels / (factor * factor)
        var rowBlocks = max(1, Int((Double(height) / scaleUnit).rounded(.toNearestOrEven)))
        var columnBlocks = max(1, Int((Double(width) / scaleUnit).rounded(.toNearestOrEven)))
        let area = Double(rowBlocks) * Double(columnBlocks) * scaleUnit * scaleUnit
        if area > Double(maxPixels) {
            let scale = (Double(height) * Double(width) / Double(maxPixels)).squareRoot()
            rowBlocks = max(1, Int((Double(height) / scale / scaleUnit).rounded(.down)))
            columnBlocks = max(1, Int((Double(width) / scale / scaleUnit).rounded(.down)))
        } else if area < Double(minPixels) {
            let scale = (Double(minPixels) / Double(height) / Double(width)).squareRoot()
            rowBlocks = max(1, Int((Double(height) * scale / scaleUnit).rounded(.up)))
            columnBlocks = max(1, Int((Double(width) * scale / scaleUnit).rounded(.up)))
        }
        // A minimum of one block on the shorter axis can overrun the
        // target after rounding an unusually wide or tall source.
        if rowBlocks >= columnBlocks {
            rowBlocks = min(rowBlocks, max(1, cap / columnBlocks))
        } else {
            columnBlocks = min(columnBlocks, max(1, cap / rowBlocks))
        }
        return (rowBlocks * factor, columnBlocks * factor)
    }

    static func cubicWeight(_ x0: Double) -> Double {
        let x = abs(x0)
        if x < 1 { return (1.5 * x - 2.5) * x * x + 1 }
        if x < 2 { return ((-0.5 * x + 2.5) * x - 4) * x + 2 }
        return 0
    }

    struct Tap { let index: Int; let weight: Double }

    static func bicubicPlan(source: Int, target: Int) -> [[Tap]] {
        var plan: [[Tap]] = []
        let scale = Double(source) / Double(target)
        let filterScale = max(scale, 1)
        for output in 0..<target {
            let center = (Double(output) + 0.5) * scale
            let first = max(0, Int((center - 2 * filterScale - 0.5).rounded(.down)))
            let last = min(source, Int((center + 2 * filterScale - 0.5).rounded(.up)) + 1)
            var taps: [Tap] = []
            var total = 0.0
            for input in first..<last {
                let weight = cubicWeight((Double(input) + 0.5 - center) / filterScale)
                if weight == 0 { continue }
                taps.append(Tap(index: input, weight: weight))
                total += weight
            }
            plan.append(taps.map { Tap(index: $0.index, weight: $0.weight / total) })
        }
        return plan
    }

    static func roundedByte(_ v: Double) -> UInt8 {
        UInt8(max(0, min(255, Int((v + 0.5).rounded(.down)))))
    }

    // Each worker owns complete, disjoint output rows. concurrentPerform joins
    // before the buffer borrow ends. Use workers only for input above the model pixel budget.
    private static func writeRows(
        _ output: inout [UInt8], width: Int, height: Int, parallel: Bool,
        write: @Sendable (Int, UnsafeMutablePointer<UInt8>) -> Void
    ) {
        let stride = width * 3
        precondition(output.count == stride * height)
        guard !output.isEmpty else { return }
        output.withUnsafeMutableBufferPointer { buffer in
            nonisolated(unsafe) let base = buffer.baseAddress!
            let workers = parallel ? min(4, height) : 1
            if workers == 1 {
                for row in 0..<height { write(row, base + row * stride) }
                return
            }
            DispatchQueue.concurrentPerform(iterations: workers) { i in
                for row in (i * height / workers)..<((i + 1) * height / workers) {
                    write(row, base + row * stride)
                }
            }
        }
    }

    /// Bicubic resample of an RGB image stored row-major [height][width][3].
    package static func resizeBicubic(
        _ source: [UInt8], width: Int, height: Int, targetWidth: Int, targetHeight: Int
    ) -> [UInt8] {
        let parallel = width * height > maxPixels
        var horizontal = source
        if width != targetWidth {
            horizontal = [UInt8](repeating: 0, count: height * targetWidth * 3)
            let plan = bicubicPlan(source: width, target: targetWidth)
            // Walk both buffers in row order and share each tap across RGB.
            writeRows(&horizontal, width: targetWidth, height: height, parallel: parallel) { y, row in
                let src = y * width * 3
                for (x, taps) in plan.enumerated() {
                    var r = 0.0, g = 0.0, b = 0.0
                    for tap in taps {
                        let i = src + 3 * tap.index
                        r += Double(source[i]) * tap.weight
                        g += Double(source[i + 1]) * tap.weight
                        b += Double(source[i + 2]) * tap.weight
                    }
                    let j = 3 * x
                    row[j] = roundedByte(r)
                    row[j + 1] = roundedByte(g)
                    row[j + 2] = roundedByte(b)
                }
            }
        }
        if height == targetHeight { return horizontal }

        var output = [UInt8](repeating: 0, count: targetHeight * targetWidth * 3)
        let plan = bicubicPlan(source: height, target: targetHeight)
        writeRows(&output, width: targetWidth, height: targetHeight, parallel: parallel) { [horizontal] y, row in
            let taps = plan[y]
            for x in 0..<targetWidth {
                var r = 0.0, g = 0.0, b = 0.0
                for tap in taps {
                    let i = (tap.index * targetWidth + x) * 3
                    r += Double(horizontal[i]) * tap.weight
                    g += Double(horizontal[i + 1]) * tap.weight
                    b += Double(horizontal[i + 2]) * tap.weight
                }
                let j = 3 * x
                row[j] = roundedByte(r)
                row[j + 1] = roundedByte(g)
                row[j + 2] = roundedByte(b)
            }
        }
        return output
    }

    /// Full pipeline from RGB pixels to the [patches, 1536] tensor.
    public static func prepare(rgb: [UInt8], width: Int, height: Int) -> Prepared {
        let (targetHeight, targetWidth) = resizeGrid(height: height, width: width)
        let resized = (width == targetWidth && height == targetHeight) ? rgb : resizeBicubic(
            rgb, width: width, height: height,
            targetWidth: targetWidth, targetHeight: targetHeight
        )
        return packPair(resized, resized, height: targetHeight, width: targetWidth)
    }

    /// RGB inputs already resized to the same merge-aligned grid. Within
    /// each patch the checkpoint expects [channel, time, y, x].
    package static func packPair(_ first: [UInt8], _ second: [UInt8],
                                 height targetHeight: Int, width targetWidth: Int) -> Prepared {
        precondition(first.count == targetHeight * targetWidth * 3 && first.count == second.count)
        precondition(targetHeight.isMultiple(of: patchSize * mergeSize)
                     && targetWidth.isMultiple(of: patchSize * mergeSize))
        let gridH = targetHeight / patchSize
        let gridW = targetWidth / patchSize
        let channels = 3 * temporalPatch * patchSize * patchSize
        var pixels = [Float](repeating: 0, count: gridH * gridW * channels)
        var row = 0
        for blockH in stride(from: 0, to: gridH, by: mergeSize) {
            for blockW in stride(from: 0, to: gridW, by: mergeSize) {
                for innerH in 0..<mergeSize {
                    for innerW in 0..<mergeSize {
                        let patchH = blockH + innerH
                        let patchW = blockW + innerW
                        for channel in 0..<3 {
                            let base = row * channels + channel * temporalPatch * patchSize * patchSize
                            for y in 0..<patchSize {
                                let src = ((patchH * patchSize + y) * targetWidth + patchW * patchSize) * 3 + channel
                                for x in 0..<patchSize {
                                    let index = base + y * patchSize + x
                                    pixels[index] = Float(first[src + x * 3]) / 127.5 - 1
                                    pixels[index + patchSize * patchSize] = Float(second[src + x * 3]) / 127.5 - 1
                                }
                            }
                        }
                        row += 1
                    }
                }
            }
        }
        return Prepared(pixels: pixels, gridHeight: gridH, gridWidth: gridW)
    }
}
