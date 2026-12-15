# Live transcription latency

The [paired trials](listen-latency.jsonl) replay four development clips at speaking speed on a 24 GB Apple M5 MacBook Air, macOS 26.6, Swift 6.3.3, AC power. The release binaries used the same local LFM3 Omni checkpoint, BF16 vocabulary projection, FP32 attention cache, prompt and greedy generation limit. One utterance per fresh process. The two passes reverse the order for each clip. Both versions produced all 54 reference words in each pass after case and punctuation normalization.

| Metric | Previous | Current |
|---|---:|---:|
| Median delay until a word stays visible | 958 ms | 400 ms |
| 95th percentile word delay | 1,628 ms | 1,194 ms |
| Word observations below 500 ms | 20/108 | 73/108 |
| Median time from last packet to final text | 306 ms | 143 ms |
| Longest finalization | 449 ms | 158 ms |
| Median first draft from stream start | 1,525 ms | 1,534 ms |

## Interpretation

The initial 1.28 s of context protects the first draft from very short cuts. The first draft can still contain errors. Subsequent drafts check every 160 ms of incoming audio until about 10 s, then every 320 ms. The encoder keeps the acoustic history. The decoder checks that cached audio vectors match, restores the convolution state at the prefix boundary, and checks up to three proposed successors alongside the current token in a single four-row pass. After a mismatch it keeps the target prediction and discards unverified successors. A pipe hangup or microphone stop can interrupt provisional work. The final pass still processes all the audio.

The [runner](listen_latency.py) feeds 20 ms packets on a monotonic clock. Sender lateness reached 10 ms. Word ends are approximate Apple SpeechTranscriber time ranges with trailing silence trimmed. The score aligns lowercase alphanumeric words against each draft and final result, walks backwards from the final result until a word disappears, and floors anticipatory guesses at zero delay. A missing final word has no delay score and fails the run. Repeated words can have ambiguous alignments. The p95 is the nearest rank over 108 word observations. These are two passes of the same 54 words, with no claim of statistical independence. Finish time runs from sending the last packet to reading the final line on stdout. These timings exclude microphone hardware and terminal rendering.

The four clips cover 2.89–8.29 seconds. Three longer or conversational development recordings (7.73–16.74 s) took 220, 205 and 256 ms to finalize in one pass each. For matched words, their estimated median stable word delays were 519, 517 and 474 ms, respectively. Those clips are private, excluded from the public measurements and absent from this repository. Shorter draft intervals can expose more temporary misrecognitions. A provisional result may even repeat the transcription instruction. Use the final output for downstream actions.

## Measure the current worker

Run the four development clips against the shipping worker. The [original comparison](https://github.com/Eshan05/M5MetalE/blob/eb0c53edf0f61e1a2d8d8483ee9f6098ce8ba600/evals/multimodal/listen-latency.md) documents the earlier control.

~~~sh
swift build -c release --product lfm3-check
python3 -B evals/multimodal/listen_latency.py .build/release/lfm3-check --rounds 2
~~~

## Optional Apple controls

On macOS 26 with the en_IN SpeechTranscriber and en_US DictationTranscriber locales already installed, run the same PCM through all three engines. The [Swift helper](AppleSpeech.swift) uses progressive transcription and progressive short dictation. It reads standard input, never requests the microphone and does not install language assets.

~~~sh
out=$(mktemp -d "$HOME/Dump/Scratch/metal-speech.XXXXXXXX")
swiftc -swift-version 6 -parse-as-library -O evals/multimodal/AppleSpeech.swift -o "$out/apple"
python3 -B evals/multimodal/listen_names.py "$out/names" --apple "$out/apple" > "$out/names.jsonl"
python3 -B evals/multimodal/listen_latency.py .build/release/lfm3-check --apple "$out/apple" --rounds 2 > "$out/latency.jsonl"
~~~

The [Apple control transcripts](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/multimodal/listen-apple-names.jsonl) and [MetalEngine transcripts](https://github.com/Eshan05/M5MetalE/blob/b942557a59806256f9ea1a4a624ca116a84a4680/evals/multimodal/listen-names.jsonl) cover the same 18 synthetic readings. MetalEngine matched 18 names, SpeechTranscriber matched 14 and DictationTranscriber matched 11. These scores describe this small development set with different locale settings. For timing, each arm runs in a fresh process with the same 20 ms packets. The order reverses across trials. Missing words have null delays. Check final accuracy before comparing delays. A control transcription error is recorded, while a failed process or a MetalEngine reference mismatch fails the command.
