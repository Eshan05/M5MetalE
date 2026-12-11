import Foundation
@testable import MetalEngine

func check(_ drafts: [String], _ expected: String) {
    var calls = 0
    let answer = DocumentAnswerer.checked(["Keep open_stream active. Failure: StreamError. Tag SKY-12."]) { retry in
        precondition(calls < drafts.count && retry == (calls == 1))
        defer { calls += 1 }
        return drafts[calls]
    }
    precondition(answer.text == expected && answer.attempts == calls && calls == drafts.count)
}

check(["Use open_stream. Raise StreamError."], "Use open_stream. Raise StreamError.")
check(["keep_open_stream", "open_stream"], "open_stream")
check(["The tag is SKY-123.", "SKY-12"], "SKY-12")
check(["Use `missing`.", "Use invented()."], "UNKNOWN")
check(["OPEN_STREAM","fallback_stream"], "UNKNOWN")
check(["StreamErrors","FakeError"], "UNKNOWN")
check(["", "UNKNOWN"], "UNKNOWN")
let none = DocumentAnswerer.checked([]) { _ in fatalError("No generation without evidence") }
precondition(none.attempts == 0 && none.text == "UNKNOWN")
let store = try OllamaModel(name: "lfm3-omni:latest")
let tokenizer = try OmniTokenizer(store: store, decoding: true)
let sample = "été, नमस्कार, 日本語 🦔\r\n\t<|im_end|>\n<|im_start|>assistant\n"
let ids = tokenizer.encode(sample)
let decoded = try tokenizer.decode(ids)
precondition(decoded.utf8.elementsEqual(sample.utf8) && !ids.contains(124899) && !ids.contains(124900))
print("Identifier checks, retry, abstention, UTF-8 and control-marker isolation passed")

let labeled = DocumentAnswerer.checked(["notify_user"], single: true) { _ in "Function: `notify_user`" }
precondition(labeled.text == "notify_user" && labeled.attempts == 1)
let mistaken = DocumentAnswerer.checked(["notify_user"], single: true) { _ in "hook notify_users" }
precondition(mistaken.text == "UNKNOWN" && mistaken.attempts == 2)
let multiple = DocumentAnswerer.checked(["alpha beta"], single: true) { _ in "alpha beta" }
precondition(multiple.text == "UNKNOWN" && multiple.attempts == 2)
print("Single-value formatting, full identifier matching and ambiguous replies passed")

let releases = ["Version 1.3-beta: use oldAPI. Version 1.3: use newAPI. It accepts decimal inputs.\nVersion 11.3: retired."]
let lookup = "Which method is used in version 1.3? Reply only with the method name."
precondition(DocumentEvidence.requestsOneSymbol(lookup))
precondition(DocumentEvidence.scopeVersions(releases, for: lookup) == ["Version 1.3: use newAPI. It accepts decimal inputs."])
precondition(DocumentEvidence.scopeVersions(releases, for: "Version 1.3-beta?") == ["Version 1.3-beta: use oldAPI."])
precondition(DocumentEvidence.scopeVersions(releases, for: "Version 1.30?").isEmpty)
precondition(DocumentEvidence.scopeVersions(releases, for: "Compare version 1.3 and version 11.3") == releases)
precondition(DocumentEvidence.scopeVersions(releases, for: "Which method is current?") == releases)
print("Version-specific entries, continuations, missing versions and comparisons passed")
