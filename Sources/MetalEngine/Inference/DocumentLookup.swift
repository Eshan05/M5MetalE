import Foundation

/// A short, named lookup can often be grounded in a single labeled field.
/// nil leaves prose, comparisons and other formats to normal passage ranking.
/// An empty result means the records do not establish a unique answer.
struct DocumentLookup {
    let passages: [String]
    let value: String?

    private static let unknown = Self(passages: [], value: nil)

    private static func words(_ text: String) -> Set<String> {
        Set(text.lowercased().split { !$0.isLetter && !$0.isNumber && $0 != "_" }.map(String.init))
    }

    static func resolve(_ document: String, question: String) -> Self? {
        guard question.filter({ $0 == "?" }).count == 1,
              question.contains(#/(?i)\b(?:only|just)\b[^.!?\n]*\b(?:value|tag|code|number|identifier|name)\b/#),
              let first = question.split(separator: "?", maxSplits: 1).first else { return nil }
        let names = first.split { !$0.isLetter && !$0.isNumber && $0 != "_" }
            .dropFirst().filter { $0.wholeMatch(of: #/\p{Lu}\p{Ll}+/#) != nil }
        guard names.count == 1, let subject = names.first?.lowercased() else { return nil }
        let query = words(String(first))
        let times = first.matches(of: #/\b[0-9]{1,2}:[0-9]{2}\b/#).map { String($0.output) }
        let qualifiers = query.filter { $0.contains(where: \.isNumber) }
        let fields = query.subtracting([subject, "s", "what", "who", "which", "where", "is", "are",
                                        "the", "a", "an", "does", "do", "for", "in", "at", "of", "to"])
        guard !fields.isEmpty else { return nil }

        // Keep each subject's assertions separate, even within one paragraph.
        // A time such as 14:00 is part of the label, not the field separator.
        var anchors: [String] = []
        var records: [(label: String, value: String, source: String)] = []
        for line in document.split(whereSeparator: \.isNewline) {
            guard line.localizedCaseInsensitiveContains(subject) || line.contains(":") else { continue }
            for part in line.split(separator: #/[.!?;]+(?=\s|$)/#) {
                let text = part.trimmingCharacters(in: .whitespaces)
                guard !text.isEmpty, text.utf8.count <= 1400 else { continue }
                if words(text).contains(subject) { anchors.append(text) }
                guard let sep = text.firstRange(of: #/:\s+/#) else { continue }
                records.append((String(text[..<sep.lowerBound]), String(text[sep.upperBound...]), text))
            }
        }
        guard !anchors.isEmpty, !records.isEmpty else { return nil }

        // Some questions express the field as a verb ("who owns" → "owner").
        let predicate = first.firstMatch(
            of: #/\b(\p{Ll}{3,}s)\s+(?:the\s+)?\p{Lu}\p{Ll}+(?=['’\s]|$)/#
        ).map { String($0.output.1) }
        let required = fields.filter { $0 != predicate }
        let role = first.lowercased().hasPrefix("who ") ? predicate.map { String($0.dropLast()) + "er" } : nil

        // Join a typed reference ("locker 17") only from the named assertion.
        // The same number in an unrelated record is not a link.
        var links: [String: String] = [:]
        for anchor in anchors {
            for match in anchor.lowercased().matches(of: #/\b(\p{L}+)\s+#?([0-9]+)\b/#) {
                guard fields.contains(String(match.output.1)) else { continue }
                // With multiple subjects or references the join is ambiguous.
                guard words(anchor).isDisjoint(with: ["no", "not", "never", "formerly", "previously"]),
                      anchor.split(whereSeparator: { !$0.isLetter }).filter({
                    $0.wholeMatch(of: #/\p{Lu}\p{Ll}+/#) != nil
                }).count <= 1 else { return unknown }
                links["\(match.output.1) \(match.output.2)"] = anchor
            }
        }
        guard links.count <= 1 else { return unknown }

        var related = false
        var result: Self?
        for record in records {
            let keys = words(record.label)
            let path: [String]
            if keys.contains(subject) {
                related = true
                // Keep explicit modifiers such as "final" and "current".
                if let role, !keys.contains(role) { continue }
                guard times.allSatisfy({ record.label.contains($0) }),
                      required.allSatisfy({ keys.contains($0) || keys.contains($0 + "ed") }) else { continue }
                path = [record.source]
            } else if let ref = record.label.lowercased().firstMatch(of: #/^(\p{L}+)\s+#?([0-9]+)\b/#),
                      fields.contains(String(ref.output.1)) {
                related = true
                guard let anchor = links["\(ref.output.1) \(ref.output.2)"] else { continue }
                let attribute = keys.subtracting([String(ref.output.1), String(ref.output.2)])
                let requested = required.subtracting([String(ref.output.1)])
                guard !attribute.isEmpty, requested.isSubset(of: attribute) else { continue }
                if let role, !attribute.contains(role) { continue }
                guard role != nil || !requested.isEmpty else { continue }
                path = [anchor, record.source]
            } else { continue }
            if let result, result.value != record.value { return unknown }
            result = Self(passages: path, value: record.value)
        }
        if let result { return result }
        if related || !links.isEmpty || (!qualifiers.isEmpty && !anchors.contains(where: {
            qualifiers.isSubset(of: words($0))
        })) { return unknown }
        return nil
    }
}
