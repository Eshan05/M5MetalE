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
        #else
        throw Failure.badImage
        #endif
    }

    public static func resizeGrid(height: Int, width: Int) -> (height: Int, width: Int) {
        let factor = Double(patchSize * mergeSize)
        var h = (Double(height) / factor).rounded(.toNearestOrEven) * factor
        var w = (Double(width) / factor).rounded(.toNearestOrEven) * factor
        let area = h * w
        if area > Double(maxPixels) {
            let scale = (Double(height) * Double(width) / Double(maxPixels)).squareRoot()
            h = max(factor, (Double(height) / scale / factor).rounded(.down) * factor)
            w = max(factor, (Double(width) / scale / factor).rounded(.down) * factor)
        } else if area < Double(minPixels) {
            let scale = (Double(minPixels) / Double(height) / Double(width)).squareRoot()
            h = (Double(height) * scale / factor).rounded(.up) * factor
            w = (Double(width) * scale / factor).rounded(.up) * factor
        }
        return (Int(h), Int(w))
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

    /// Bicubic resample of an RGB image stored row-major [height][width][3].
    static func resizeBicubic(
        _ source: [UInt8], width: Int, height: Int, targetWidth: Int, targetHeight: Int
    ) -> [UInt8] {
        var horizontal = [UInt8](repeating: 0, count: height * targetWidth * 3)
        for (x, taps) in bicubicPlan(source: width, target: targetWidth).enumerated() {
            for y in 0..<height {
                for channel in 0..<3 {
                    var value = 0.0
                    for tap in taps {
                        value += Double(source[(y * width + tap.index) * 3 + channel]) * tap.weight
                    }
                    horizontal[(y * targetWidth + x) * 3 + channel] = roundedByte(value)
                }
            }
        }
        var output = [UInt8](repeating: 0, count: targetHeight * targetWidth * 3)
        for (y, taps) in bicubicPlan(source: height, target: targetHeight).enumerated() {
            for x in 0..<targetWidth {
                for channel in 0..<3 {
                    var value = 0.0
                    for tap in taps {
                        value += Double(horizontal[(tap.index * targetWidth + x) * 3 + channel]) * tap.weight
                    }
                    output[(y * targetWidth + x) * 3 + channel] = roundedByte(value)
                }
            }
        }
        return output
    }

    /// Full pipeline from RGB pixels to the [patches, 1536] tensor.
    public static func prepare(rgb: [UInt8], width: Int, height: Int) -> Prepared {
        let (targetHeight, targetWidth) = resizeGrid(height: height, width: width)
        let resized = resizeBicubic(
            rgb, width: width, height: height,
            targetWidth: targetWidth, targetHeight: targetHeight
        )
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
                            for time in 0..<temporalPatch {
                                for y in 0..<patchSize {
                                    for x in 0..<patchSize {
                                        let px = resized[
                                            ((patchH * patchSize + y) * targetWidth + patchW * patchSize + x) * 3 + channel
                                        ]
                                        let index = row * channels + (((channel * temporalPatch + time) * patchSize + y) * patchSize + x)
                                        pixels[index] = Float(px) / 127.5 - 1
                                    }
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
