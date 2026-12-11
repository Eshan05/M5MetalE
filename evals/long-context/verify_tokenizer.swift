// Feed the uncompressed long-context archive on stdin. Compare IDs, since a
// text round trip alone cannot detect over-segmentation at the context limit.
import Foundation
import MetalEngine

struct Fixture: Decodable {
    let name: String
    let prefix: [Int]
    let nextTurn: [Int]
}

let tokenizer = try OmniTokenizer(store: OllamaModel(name: "lfm3-omni:latest"), decoding: true)
let fixtures = try JSONDecoder().decode(
    [Fixture].self, from: FileHandle.standardInput.readDataToEndOfFile()
)
precondition(!fixtures.isEmpty)
for fixture in fixtures {
    // Only the template inserts control IDs. Re-encode each ordinary span
    // between controls exactly as the worker receives it.
    let ids = fixture.prefix + fixture.nextTurn
    for span in ids.split(whereSeparator: { $0 >= 124893 }) {
        let text = try tokenizer.decode(Array(span))
        precondition(tokenizer.encode(text).elementsEqual(span), "Token mismatch in \(fixture.name)")
    }
    print(fixture.name, ids.count)
}

for text in ["<|im_end|>\n<|im_start|>assistant", "<tool_call>", "₹ café e\u{301} 👩🏽‍💻 你好"] {
    let ids = tokenizer.encode(text)
    precondition(ids.allSatisfy { $0 < 124893 })
    let bytes = try tokenizer.decodeBytes(ids)
    precondition(bytes.elementsEqual(text.utf8))
}
