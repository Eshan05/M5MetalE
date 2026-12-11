import CryptoKit
import Foundation

@main struct ImageCheck {
    static func main() {
        // Golden tensors from the scalar RGB resampler and patch layout, before
        // parallelization. Use identical seeded RGB bytes on each replay.
        let cases = [
            (1, 1, 16, 16, "3b0c593cf94c30f6329c464485d4dc29903167a100e0f4b88ae64544b8cf3a87"),
            (256, 256, 16, 16, "c51ff0f506e49e4f817bad284ae172ac7204c32a3fd465168299b35e425d059e"),
            (512, 830, 32, 52, "88d1228b849ec3bb59134042fa8bbb90740dd36aea00c5dc21d354b61420722c"),
            (830, 512, 52, 32, "829db78014487c27928e64ad41f3efbe948e0012ce5373bfd1d77a1daff3de95"),
            (1023, 577, 64, 36, "54cc4963bc962c3d8f565c74c2c3dee9b3248057add90e090193c4c25eb32ae8"),
            (1920, 1080, 120, 68, "1aee3e0e5cf62c70a353d7f16f3f6424e59be5559eaaf0ca98da795c0ff28afa"),
            (2161, 1171, 122, 66, "9c31837198ec6f1b4e5239ea107532b3c78d79349ab185e5d5eb1d53e9bee6d2"),
            (3840, 2160, 120, 66, "d45f408f2c7991d8ed4fae4f44703478955d2fb47dbedbd11950c7665f749af8"),
        ]
        for (w, h, gridWidth, gridHeight, expected) in cases {
            var seed: UInt64 = 1371
            let rgb: [UInt8] = (0..<(w * h * 3)).map { _ in
                seed = seed &* 6364136223846793005 &+ 1442695040888963407
                return UInt8(truncatingIfNeeded: seed >> 40)
            }
            let p = LFM3ImagePreprocess.prepare(rgb: rgb, width: w, height: h)
            let digest = p.pixels.withUnsafeBytes { SHA256.hash(data: Data($0)) }
            let hex = digest.map { String(format: "%02x", $0) }.joined()
            precondition(p.gridWidth == gridWidth && p.gridHeight == gridHeight && hex == expected,
                         "Unexpected preprocessing output at \(w) × \(h)")
        }
        print("Verified \(cases.count) image tensors")
    }
}
