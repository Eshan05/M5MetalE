import Foundation
import NaturalLanguage

public struct SpeechPrompt {
    private let tokenizer: OmniTokenizer

    public init(store: OllamaModel) throws {
        tokenizer = try OmniTokenizer(store: store)
    }

    public func english(_ text: String, female: Bool = true) throws -> [Int] {
        guard text.utf8.count <= 2048, !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw SpeechError.invalidInput
        }
        let voice = female ? "female" : "male"
        var ids = [124894,124899] + tokenizer.encode("system\nRead this with a \(voice) voice in English.")
        ids += [124900,207,124899] + tokenizer.encode("user\n") + tokenizer.encode(text)
        ids += [124900,207,124899,63514,207,124901,124902,125012]
        guard ids.count <= 512 else { throw SpeechError.invalidInput }
        return ids
    }

    /// Prefer complete sentences over a hard word limit. Keep the original
    /// substring within each group, including internal whitespace and quotes.
    static func groups(_ text: String) -> [String] {
        func words(_ s: Substring) -> Int { s.split(whereSeparator: \.isWhitespace).count }
        let target = 32
        guard words(text[...]) > target else { return [text] }
        let tokenizer = NLTokenizer(unit: .sentence)
        tokenizer.setLanguage(.english)
        tokenizer.string = text
        var groups = [String]()
        var start = text.startIndex
        var count = 0
        for range in tokenizer.tokens(for: text.startIndex..<text.endIndex) {
            let n = words(text[range])
            if count > 0 && count + n > target {
                groups.append(String(text[start..<range.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines))
                start = range.lowerBound
                count = 0
            }
            count += n
        }
        if groups.isEmpty { return [text] }
        groups.append(String(text[start...]).trimmingCharacters(in: .whitespacesAndNewlines))
        return groups
    }
}
