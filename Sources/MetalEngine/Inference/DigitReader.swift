import Foundation
import Vision

/// Opt-in OCR for a cropped code. Preserve leading zeros. Abstain if there
/// is more than one observation, non-digit text, or the two passes disagree.
public enum DigitReader {
    public static func read(_ url: URL) throws -> String? {
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        func recognize(_ level: VNRequestTextRecognitionLevel) throws -> String? {
            let request = VNRecognizeTextRequest()
            request.recognitionLevel = level
            request.usesLanguageCorrection = false
            try VNImageRequestHandler(data: data).perform([request])
            guard let results = request.results, results.count == 1,
                  let hit = results[0].topCandidates(1).first,
                  level == .fast || hit.confidence >= 0.9,
                  !hit.string.isEmpty, hit.string.utf8.allSatisfy({ (48...57).contains($0) })
            else { return nil }
            return hit.string
        }

        guard let digits = try recognize(.accurate), try recognize(.fast) == digits else { return nil }
        return digits
    }
}
