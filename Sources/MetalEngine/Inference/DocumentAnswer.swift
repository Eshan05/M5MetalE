import Foundation

/// Local, opt-in document QA. Reuse serially, with a fresh session for every draft.
public final class DocumentAnswerer {
    public struct Answer: Encodable {
        public let text: String
        public let evidence: [String]
        public let attempts: Int
    }

    public enum Failure: Error { case invalidRequest }
    private let tokenizer: OmniTokenizer
    private let model: LFM3GPUModel

    public init(store: OllamaModel, context: MetalContext) throws {
        tokenizer = try OmniTokenizer(store: store, decoding: true)
        model = try LFM3GPUModel(leanFrom: store, ctx: context)
    }

    public func answer(document: String, question: String, limit: Int = 256) throws -> Answer {
        guard (1...1024).contains(limit), question.utf8.count <= 4096,
              document.utf8.count <= 4_194_304,
              !question.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw Failure.invalidRequest
        }
        let single = DocumentEvidence.requestsOneSymbol(question)
        let field = DocumentLookup.resolve(document, question: question)
        let passages = field?.passages ?? DocumentEvidence.select(document, for: question)
        let evidence = single ? DocumentEvidence.scopeVersions(passages, for: question) : passages
        return try Self.checked(evidence, single: single, fieldValue: field?.value) { retry in
            let source = evidence.joined(separator: "\n---\n")
            var ids: [Int]
            if field != nil {
                // Quoted records stay intact. Verify the answer against the matched
                // field below, even if the model copies a different literal.
                let user = retry
                    ? "Question: \(question)\nCopy the exact value from the matching record. Keep the original spelling and script. Output only the value.\n\n\(source)"
                    : "Answer the question using the record below. Output only the exact value, preserving spelling and script.\n\n\(question)\n\n\(source)"
                ids = [124894,124899,5922,207] + tokenizer.encode(user)
            } else {
                let instruction = "Use only the quoted source. Copy names, tags and identifiers verbatim. "
                    + "Never infer missing details. If the source does not answer the question for the exact subject, "
                    + "say UNKNOWN. Give just the requested value for a lookup. For a detailed answer, "
                    + "lead with the key facts, then explain briefly in plain text."
                let correction = !retry ? "" : single
                    ? "\nOutput exactly one identifier from the source, with no label, spaces or explanation. If absent output UNKNOWN."
                    : "\nRecheck every name against the source. Use literal spellings only. Omit speculation."
                let user = "Excerpts:\n" + source + "\n\nQuestion:\n" + question + correction
                ids = [124894,124899] + tokenizer.encode("system\n" + instruction)
                ids += [124900,207,124899,5922,207] + tokenizer.encode(user)
            }
            ids += [124900,207,124899,63514,207,124901,124902]
            let session = try LFM3Session(engine: model, maxContext: ids.count + limit, fullAttentionCache: .int8)
            var generated = [Int]()
            for _ in 0..<limit {
                let id = Int(try model.forward(tokenIDs: ids, session: session, argmaxOnly: true,
                                               suppressing: [124899,125012,125015,125032])[0])
                if id == 124900 || id == 125014 { break }
                generated.append(id)
                ids = [id]
            }
            return try tokenizer.decode(generated)
        }
    }

    // Do not stream unverified text or feed rejected identifiers back into the retry.
    static func checked(_ evidence: [String], single: Bool = false, fieldValue: String? = nil,
                        generate: (Bool) throws -> String) rethrows -> Answer {
        guard !evidence.isEmpty else { return Answer(text: "UNKNOWN", evidence: [], attempts: 0) }
        let source = evidence.joined(separator: "\n")
        for attempt in 1...2 {
            let draft = try generate(attempt == 2).trimmingCharacters(in: .whitespacesAndNewlines)
            let text: String
            if single {
                guard let value = DocumentEvidence.singleValue(draft) else { continue }
                text = value
            } else {
                text = draft
            }
            if let fieldValue, text != "UNKNOWN", text != fieldValue { continue }
            if !text.isEmpty && DocumentEvidence.supportsIdentifiers(in: text, source: source) {
                return Answer(text: text, evidence: evidence, attempts: attempt)
            }
        }
        return Answer(text: "UNKNOWN", evidence: evidence, attempts: 2)
    }
}

enum DocumentEvidence {
    private static let stop = Set("a an and are as at be by do does for from give how if in is it its just name of on only or reply return say the this to unknown use what which with write".split(separator: " ").map(String.init))

    private static func terms(_ text: String) -> Set<String> {
        Set(text.lowercased().split { !$0.isLetter && !$0.isNumber && $0 != "_" }.map(String.init)).subtracting(stop)
    }

    /// Rank by inverse passage frequency. Keep original document order on ties.
    static func select(_ document: String, for question: String) -> [String] {
        let query = terms(question)
        guard !query.isEmpty else { return [] }
        // A single named subject inside the first sentence is stronger evidence
        // than a shared field label. Keep linked passages for multi-step lookups.
        let first = question.prefix { !".?!".contains($0) }
        let names = first.split { !$0.isLetter && !$0.isNumber && $0 != "_" }
            .dropFirst().filter { $0.wholeMatch(of: #/\p{Lu}\p{Ll}+/#) != nil }
        let subject = names.count == 1 ? names.first?.lowercased() : nil
        var passages: [(text: String, hits: Set<String>, count: Int)] = []
        var frequency: [String: Int] = [:]
        var count = 0
        func add(_ passage: String) {
            let words = terms(passage)
            count += 1
            let hits = words.intersection(query)
            guard !hits.isEmpty else { return }
            for hit in hits { frequency[hit, default: 0] += 1 }
            passages.append((passage, hits, words.count))
        }
        var paragraph = ""
        for line in document.split(omittingEmptySubsequences: false, whereSeparator: { $0.isNewline }) {
            let blank = line.allSatisfy { $0.isWhitespace }
            if blank || paragraph.utf8.count + line.utf8.count > 1400 {
                if !paragraph.isEmpty { add(paragraph); paragraph = "" }
            }
            if blank { continue }
            var part = line
            while let cut = part.index(part.startIndex, offsetBy: 1200, limitedBy: part.endIndex), cut < part.endIndex {
                add(String(part[..<cut]))
                part = part[cut...]
            }
            if !paragraph.isEmpty { paragraph += "\n" }
            paragraph += part
        }
        if !paragraph.isEmpty { add(paragraph) }
        let weights = frequency.mapValues { log(1 + Double(count) / Double($0)) }
        var ranked: [(index: Int, score: Double)] = []
        for (i, p) in passages.enumerated() {
            let score = p.hits.sorted().reduce(0.0) { $0 + weights[$1, default: 0] }
            ranked.append((i, score / (1.0 + Double(p.count) / 100.0)))
        }
        ranked.sort { $0.score == $1.score ? $0.index < $1.index : $0.score > $1.score }
        if let subject {
            func links(_ s: String) -> Set<String> {
                Set(s.matches(of: #/\b[A-Za-z]+-?\d+\b/#).map { String($0.output) })
            }
            guard let best = ranked.first(where: { passages[$0.index].hits.contains(subject) }) else { return [] }
            let ids = links(passages[best.index].text)
            ranked = ranked.filter { item in
                let p = passages[item.index]
                return p.hits.contains(subject) || (!ids.isEmpty && !links(p.text).isDisjoint(with: ids))
            }
        }
        guard let best = ranked.first else { return [] }
        return ranked.prefix(3).filter { $0.score >= best.score * 0.55 }
            .map(\.index).sorted().map { passages[$0].text }
    }

    /// A name can be copied verbatim and still belong to a different release.
    /// In a versioned list keep the requested entry and its continuation sentences
    /// together. Don't try to resolve comparisons or infer a "latest" release.
    static func scopeVersions(_ passages: [String], for question: String) -> [String] {
        let version = #/\b(?i:release|version)\s+[vV]?([0-9]+(?:\.[0-9]+)*(?:[-+][\w-]+(?:\.[\w-]+)*)?)\b/#
        let requested = question.matches(of: version)
        guard requested.count == 1, let target = requested.first?.output.1 else { return passages }
        var entries = [String]()
        var sawHeading = false
        for passage in passages {
            let headings = passage.matches(of: version).filter { match in
                let prefix = passage[..<match.range.lowerBound]
                guard let previous = prefix.last(where: { !$0.isWhitespace || $0.isNewline }) else { return true }
                return previous.isNewline || ".!?;".contains(previous)
            }
            if !headings.isEmpty { sawHeading = true }
            for (i, heading) in headings.enumerated() where heading.output.1 == target {
                let end = i + 1 < headings.count ? headings[i + 1].range.lowerBound : passage.endIndex
                entries.append(passage[heading.range.lowerBound..<end].trimmingCharacters(in: .whitespacesAndNewlines))
            }
        }
        return sawHeading ? entries : passages
    }

    static var symbol: Regex<Substring> { #/[\p{L}_][\p{L}\p{N}_]*(?:-[\p{L}\p{N}_]+)*/# }

    // Strip only a code category label or Markdown delimiters. Never search
    // arbitrary prose for a matching substring or repair a misspelled symbol.
    static func singleValue(_ draft: String) -> String? {
        let literal = draft.replacing(#/^(?i:method|function|hook|identifier|exception|class|helper|name):?\s+/#, with: "")
        let value = literal.trimmingCharacters(in: CharacterSet(charactersIn: "`*"))
        return value.wholeMatch(of: symbol) == nil ? nil : value
    }

    // Reserve the single-value format for explicit code lookups.
    // Ordinary multi-word names, JSON objects and explanations stay free-form.
    static func requestsOneSymbol(_ question: String) -> Bool {
        let q = question.lowercased()
        return q.contains(#/\b(?:method|function|hook|identifier|exception|class|helper)\b/#)
            && q.contains(#/\b(?:only (?:with )?(?:the |its |one )?(?:exact )?(?:(?:method|function|class|exception|hook|helper) )?(?:name|identifier)|(?:name|identifier) only)\b/#)
    }

    /// Check whole symbols, including literal code spans, snake_case, camelCase and ticket IDs.
    static func supportsIdentifiers(in text: String, source: String) -> Bool {
        if text == "UNKNOWN" { return true }
        let available = Set(source.matches(of: symbol).map { String($0.output) })
        let matches = text.matches(of: symbol)
        for match in matches {
            let word = match.output
            let marked = text[..<match.range.lowerBound].last == "`" || text[match.range.upperBound...].first == "("
            if marked || word.contains("_") || word.contains(where: \.isNumber)
                || word.wholeMatch(of: #/[A-Z]{3,}/#) != nil
                || word.contains(#/[a-z][A-Z]/#) || matches.count == 1 {
                if !available.contains(String(word)) { return false }
            }
        }
        return true
    }
}
