# LFM3 Omni long-context eval

The shipped archive and document probes are regression cases. Use the [split runner](../README.md) for new quality evaluations.

The archive contains the exact input tokens and rendered text, the expected answers,
and the recorded responses from Ollama, native FP16 KV, and native INT8 KV. The
fixture checksum and checkpoint tokenizer fingerprint are in [manifest.json](manifest.json).

Run the archived scorer using Python 3 from this directory.

```sh
python3 run.py score
```

The native speed runner takes precomputed token IDs. To check that the chat
tokenizer reproduces those IDs and keeps literal control markers as text, run
this separate check from the package root with the recorded checkpoint.

```sh
swift build -c release --product lfm3-check
r=$(swift build -c release --show-bin-path)
out=$(mktemp -d "$HOME/Dump/Scratch/tokenizer-check.XXXXXXXX")
pkg=$(basename "$PWD" | tr '[:upper:]' '[:lower:]' | sed 's/[^a-z0-9_]/_/g')
swiftc -package-name "$pkg" -swift-version 6 -O -I "$r/Modules" \
  evals/long-context/verify_tokenizer.swift "$r"/MetalEngine.build/*.swift.o \
  -framework ImageIO -framework CoreGraphics -o "$out/verify"
gzip -dc evals/long-context/cases.json.gz | "$out/verify"
```

Recollect with macOS, Swift 6, and the recorded Ollama checkpoint already installed.
The native runner builds a temporary Release module with testing enabled so it can
restore the session between replies. Keep benchmark output under Scratch.

```sh
python3 run.py native --cache q8 --output ~/Dump/Scratch/lfm3-eval/q8.jsonl
python3 run.py ollama --output ~/Dump/Scratch/lfm3-eval/ollama.jsonl
python3 run.py score ~/Dump/Scratch/lfm3-eval/q8.jsonl ~/Dump/Scratch/lfm3-eval/ollama.jsonl
```

For opt-in single-stream greedy decoding, run this from the same folder.

```sh
LFM3_PREPARED_DECODE=1 python3 run.py native --cache q8 --output ~/Dump/Scratch/lfm3-eval/prepared.jsonl
```

The runner records `preparedDecode` on each row. Prefill and the first token
use the ordinary forward pass. For each subsequent token, `decodePrepared`
encodes the next submission during the current GPU step. A stop discards
unsubmitted work. Eligible M5 attention layers combine projections and cache
updates. Keep the output head, context, cache format and prompt split fixed
when comparing runs. Verify generated IDs and gaps alongside throughput.

Pass `--case incident-handoff --repeats 1` to the native command for a single 32K
smoke run. The fixture archive supplies the same prompts to both runners. Ollama's
reported prompt token count is checked for each request. Ollama runs once per
case in an isolated loopback server. The native runner reuses the cached prefix
for three replies per case by default. Rates measure the output after the first
token. The scorer checks short response fields exactly and looks for required
facts in longer replies.

The archive includes generated records, excerpts from [The Time Machine](https://www.gutenberg.org/ebooks/35)
and [The Adventures of Sherlock Holmes](https://www.gutenberg.org/ebooks/1661),
and Python standard-library source under the [Python license](PYTHON-LICENSE.txt).
Complex cases take inspiration from [NVIDIA RULER](https://github.com/NVIDIA/RULER).

To vary the generated records and opaque codes, run `generate.py` with the
Gutenberg plain-text editions and an existing Python environment that provides
`tokenizers`. The generator takes Python source from that interpreter's
standard library. Use a new seed and output path, then pass the archive to
`run.py --fixtures PATH` before the subcommand. Use the bundled archive for the
exact benchmark inputs above.

[Recorded per-workload results](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/long-context/validation.txt) include throughput ranges and
individual quality failures. [Raw responses](results/) include the original peak
memory and timing measurements.

## Optional document QA

For an explicit single-value question about one named subject, the answerer can select a labeled field or follow a typed reference such as a numbered locker. It checks the literal against the selected field. An unsupported answer gets one retry. Conflicts and missing matches in recognized records return UNKNOWN. This is a narrow English lookup rule. Ordinary passage ranking still handles prose, comparisons and unrecognized formats. See the [field selection checks](../m5-air/attention/README.md#earlier-grouped-prefill-answer-checks).

From the package root, run the following checks against a fresh output directory.
The existing reference environment provides Hugging Face tokenizers. The original
long-context runner and scorer stay unchanged.

```sh
out=$(mktemp -d "$HOME/Dump/Scratch/document-eval.XXXXXXXX")
.venv-ref/bin/python -B evals/long-context/document_cases.py "$out"
swift build -c release -Xswiftc -enable-testing
r=$(swift build -c release --show-bin-path)
swiftc -swift-version 6 -O -I "$r/Modules" evals/long-context/verify_documents.swift "$r"/MetalEngine.build/*.swift.o -framework ImageIO -framework CoreGraphics -o "$out/verify"
"$out/verify"
"$r/lfm3-check" --documents < "$out/requests.jsonl" > "$out/output.jsonl"
python3 -B evals/long-context/score_documents.py "$out/answers.json" "$out/output.jsonl"
```

The JSONL stream contains only the document, question and attempt limit in tokens.
The separate answers file is used for scoring. The cases.json file supplies the
ten full-context control inputs. Use the BF16 output head for a matched direct
control. The standard speed runner in this directory uses a quantized head.

The first six requests vary one work order across four long positions and two
isolated budgets. Ten new questions test exact symbol copying and missing evidence
with distractors. Six other archived tasks check for regressions. For the work
order, also check exact case and reject extraneous snake-case symbols. Inspect
the prose as well. Required fields alone cannot prove that every claim or format
constraint is correct. Compare answer quality separately from retrieval hits.
Retrieval shortens the input, so the document mode cannot establish a full-context
throughput result.
