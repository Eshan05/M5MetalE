import Foundation

/// The Omni prompt uses fixed control IDs. Encode user text as ordinary
/// byte-level BPE so text resembling a control marker cannot start a turn.
package struct OmniTokenizer: Sendable {
    enum Failure: Error { case invalidVocabulary, invalidToken }
    private struct Tokenizer: Decodable {
        struct Model: Decodable {
            let vocab: [String: Int]
            let merges: [[String]]
            let ignore_merges: Bool?
        }
        let model: Model
    }
    private struct Pair: Hashable { let left: Int; let right: Int }
    private let bytes: [Int]
    private let byteSymbols: [UnicodeScalar]
    private let wholeTokens: [String: Int]?
    private let merges: [Pair: (rank: Int, token: Int)]
    private let pattern: NSRegularExpression

    private let vocabulary: [Int: String]
    private let byteValues: [UnicodeScalar: UInt8]

    package init(store: OllamaModel, decoding: Bool = false) throws {
        let model = try JSONDecoder().decode(Tokenizer.self, from: store.rawData("tokenizer.json")).model
        wholeTokens = model.ignore_merges == true ? model.vocab : nil
        vocabulary = decoding ? Dictionary(uniqueKeysWithValues: model.vocab.map { ($1, $0) }) : [:]
        var reverse: [UnicodeScalar: UInt8] = [:]
        var next = 256
        var bytes: [Int] = []
        var symbols: [UnicodeScalar] = []
        for b in 0..<256 {
            let visible = (33...126).contains(b) || (161...172).contains(b) || b >= 174
            let symbol = UnicodeScalar(visible ? b : next)!
            if !visible { next += 1 }
            guard let token = model.vocab[String(symbol)] else { throw Failure.invalidVocabulary }
            reverse[symbol] = UInt8(b)
            symbols.append(symbol)
            bytes.append(token)
        }
        byteValues = reverse
        byteSymbols = symbols
        self.bytes = bytes
        var pairs = Dictionary<Pair, (Int, Int)>(minimumCapacity: model.merges.count)
        for (rank, pair) in model.merges.enumerated() {
            guard pair.count == 2, let a = model.vocab[pair[0]], let b = model.vocab[pair[1]],
                  let c = model.vocab[pair[0] + pair[1]] else { throw Failure.invalidVocabulary }
            pairs[Pair(left: a, right: b)] = (rank, c)
        }
        merges = pairs
        pattern = try NSRegularExpression(pattern: #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#)
    }

    package func encode(_ text: String) -> [Int] {
        let raw = text as NSString
        var tokens: [Int] = []
        for match in pattern.matches(in: text, range: NSRange(location: 0, length: raw.length)) {
            let utf8 = raw.substring(with: match.range).utf8
            // With ignore_merges, try the complete byte-level pretoken first.
            // Only the model vocabulary participates, never added control tokens.
            if let wholeTokens, utf8.count > 1 {
                var piece = String()
                piece.reserveCapacity(utf8.count)
                for byte in utf8 { piece.unicodeScalars.append(byteSymbols[Int(byte)]) }
                if let token = wholeTokens[piece] {
                    tokens.append(token)
                    continue
                }
            }
            var segment = utf8.map { bytes[Int($0)] }
            while segment.count > 1 {
                var best = Int.max, index = 0, token = 0
                for j in 1..<segment.count {
                    if let rule = merges[Pair(left: segment[j-1], right: segment[j])], rule.rank < best {
                        best = rule.rank
                        token = rule.token
                        index = j
                    }
                }
                if best == Int.max { break }
                segment[index-1] = token
                segment.remove(at: index)
            }
            tokens += segment
        }
        return tokens
    }

    package func decodeBytes(_ ids: [Int]) throws -> [UInt8] {
        var result: [UInt8] = []
        for id in ids {
            guard let piece = vocabulary[id] else { throw Failure.invalidToken }
            for scalar in piece.unicodeScalars {
                guard let byte = byteValues[scalar] else { throw Failure.invalidToken }
                result.append(byte)
            }
        }
        return result
    }

    package func decode(_ ids: [Int]) throws -> String {
        String(decoding: try decodeBytes(ids), as: UTF8.self)
    }
}
