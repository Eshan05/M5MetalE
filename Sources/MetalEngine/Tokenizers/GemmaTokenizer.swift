import Foundation

/// Gemma SentencePiece-style BPE. Spaces become U+2581 before merging.
/// Track neighbors by index so long source files don't require repeated array shifts.
struct GemmaTokenizer {
    private struct Rule { let rank: Int; let token: Int }
    private let pieces: [Unicode.Scalar: Int]
    private let bytes: [Int]
    private let rules: [Int: Rule]
    private let specials: [String: Int]
    private let pattern: NSRegularExpression

    // Decode the two large BPE tables directly into their final maps. Swift
    // String keys merge 434 distinct, canonically equivalent vocabulary entries.
    // Keep keys as UTF-8. Let Foundation decode escapes and the metadata.
    private struct Metadata: Decodable {
        struct Token: Decodable { let content: String; let id: Int }
        let added_tokens: [Token]
    }

    private struct TableReader {
        let data: [UInt8]
        var pos: Int
        let decoder = JSONDecoder()

        mutating func take(_ byte: UInt8) -> Bool {
            while pos < data.count && data[pos] <= 32 { pos += 1 }
            guard pos < data.count && data[pos] == byte else { return false }
            pos += 1
            return true
        }

        mutating func expect(_ byte: UInt8) throws {
            guard take(byte) else { throw SafetensorsError.badHeader }
        }

        mutating func id() throws -> Int {
            try expect(58) // colon
            while pos < data.count && data[pos] <= 32 { pos += 1 }
            let start = pos
            var n = 0
            while pos < data.count && (48...57).contains(data[pos]) {
                n = n*10 + Int(data[pos]-48)
                guard n < 262144 else { throw SafetensorsError.badHeader }
                pos += 1
            }
            guard pos > start else { throw SafetensorsError.badHeader }
            return n
        }

        mutating func string() throws -> [UInt8] {
            try expect(34)
            let start = pos
            var escaped = false
            while pos < data.count {
                if data[pos] == 34 {
                    pos += 1
                    if escaped {
                        let token = try decoder.decode(String.self, from: Data(data[(start-1)..<pos]))
                        return Array(token.utf8)
                    }
                    return Array(data[start..<(pos-1)])
                }
                if data[pos] == 92 {
                    escaped = true
                    pos += 1
                }
                pos += 1
            }
            throw SafetensorsError.badHeader
        }
    }

    init(store: OllamaModel) throws {
        let data = try store.rawData("tokenizer.json")
        guard let key = data.range(of: Data("\"vocab\"".utf8)) else { throw SafetensorsError.badHeader }
        var reader = TableReader(data: Array(data), pos: key.upperBound)
        try reader.expect(58)
        try reader.expect(123) // {
        var vocab = [[UInt8]: Int](minimumCapacity: 262144)
        repeat {
            let token = try reader.string()
            vocab[token] = try reader.id()
        } while reader.take(44)
        try reader.expect(125)
        guard vocab.count == 262144 else { throw SafetensorsError.badHeader }
        var single = [Unicode.Scalar: Int]()
        for (bytes, id) in vocab where bytes.count <= 4 {
            let key = String(decoding: bytes, as: UTF8.self)
            if key.unicodeScalars.count == 1 { single[key.unicodeScalars.first!] = id }
        }
        pieces = single
        bytes = try (0..<256).map {
            guard let id = vocab[Array(String(format: "<0x%02X>", $0).utf8)] else { throw SafetensorsError.badHeader }
            return id
        }
        try reader.expect(44)
        guard try reader.string() == Array("merges".utf8) else { throw SafetensorsError.badHeader }
        try reader.expect(58)
        try reader.expect(91) // [
        var pairs = [Int: Rule](minimumCapacity: 515000)
        var rank = 0
        repeat {
            try reader.expect(91)
            let left = try reader.string()
            try reader.expect(44)
            let right = try reader.string()
            try reader.expect(93)
            guard let l = vocab[left], let r = vocab[right], let id = vocab[left + right]
            else { throw SafetensorsError.badHeader }
            let key = l << 32 | r
            if pairs[key] == nil { pairs[key] = Rule(rank: rank, token: id) }
            rank += 1
        } while reader.take(44)
        try reader.expect(93)
        rules = pairs
        // Keep only metadata for the general JSON decoder.
        var metadata = data.prefix(upTo: key.upperBound)
        metadata.append(contentsOf: ":null".utf8)
        metadata.append(data.suffix(from: reader.pos))
        let spec = try JSONDecoder().decode(Metadata.self, from: metadata)
        var tokens = [String: Int]()
        for token in spec.added_tokens { tokens[token.content] = token.id }
        specials = tokens
        let names = tokens.keys.sorted { $0.utf8.count > $1.utf8.count }
        pattern = try NSRegularExpression(pattern: names.map(NSRegularExpression.escapedPattern).joined(separator: "|"))
    }

    func encode(_ text: String) -> [Int] {
        var result: [Int] = []
        var start = text.startIndex
        for match in pattern.matches(in: text, range: NSRange(text.startIndex..., in: text)) {
            guard let range = Range(match.range, in: text), let id = specials[String(text[range])] else { continue }
            result += merge(text[start..<range.lowerBound])
            result.append(id)
            start = range.upperBound
        }
        return result + merge(text[start...])
    }

    private func merge(_ text: Substring) -> [Int] {
        var ids: [Int] = []
        for c in text.unicodeScalars {
            if let id = pieces[c == " " ? "▁" : c] { ids.append(id) }
            else { ids += c.utf8.map { bytes[Int($0)] } }
        }
        guard ids.count > 1 else { return ids }
        var next = Array(1...ids.count)
        var prev = Array(-1..<(ids.count-1))
        // Min-heap ordered by merge priority, with leftmost ties.
        var heap = [Int]()
        func offer(_ i: Int) {
            guard i >= 0, next[i] < ids.count, let rule = rules[ids[i] << 32 | ids[next[i]]] else { return }
            let key = rule.rank << 32 | i
            var child = heap.count
            heap.append(key)
            while child > 0 && heap[(child-1)/2] > key {
                heap[child] = heap[(child-1)/2]
                child = (child-1)/2
            }
            heap[child] = key
        }
        for i in ids.indices { offer(i) }
        while let key = heap.first {
            heap.swapAt(0, heap.count-1)
            heap.removeLast()
            var root = 0
            while root*2+1 < heap.count {
                var child = root*2+1
                if child+1 < heap.count && heap[child+1] < heap[child] { child += 1 }
                if heap[root] <= heap[child] { break }
                heap.swapAt(root, child)
                root = child
            }
            let i = key & 0xffff_ffff, j = next[i]
            guard ids[i] >= 0, j < ids.count, let rule = rules[ids[i] << 32 | ids[j]],
                  rule.rank == key >> 32 else { continue }
            ids[i] = rule.token
            ids[j] = -1
            next[i] = next[j]
            if next[i] < ids.count { prev[next[i]] = i }
            offer(prev[i])
            offer(i)
        }
        return ids.filter { $0 >= 0 }
    }
}
