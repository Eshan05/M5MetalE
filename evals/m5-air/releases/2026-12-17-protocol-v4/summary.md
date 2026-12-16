## M5 Air benchmark results · protocol 4

- **Development build, December 18** — `text-control`, `asr-*` and `video-0` through `video-3` in the answer, comparison and measurement tables use 300 fresh-worker trials. The [native video panel](../../../benchmarks/README.md#native-video-with-audio) adds 80 trials under `av-*`. The `http/` rows use 10 paired rounds of continuous and serial HTTP. Worker `0d3426015294db0cc57cc2ab493e4c62fe047501175b632ae8d15e3f49a99fb3` with the optional disk cache off.
- **Release reference, December 17** — All remaining results, including the separate diagnostic checks, precision controls and endurance tests, use v0.1.0. Worker `0d31b5cacd3f3d90e095c64c83048665091870e04f51bfe578b2139369a44706`, runtime `f3a8d34d7f091883493f14bd4e36ef4b3cadec2e`, harness `1c577a43d8c43d961f2dd68e80f45937f882edde`.

The release reference passed its checks. The development build has partial coverage. Each comparison uses trials from the same run. Only `av-muted` has a matching MLX-VLM input among the new video cases.

A `regression` means the named comparison favors the control beyond the 3% margin across the 95% interval. The three tables compare engines, precision settings and scheduling or speech modes within each run.

Release archive SHA-256 `66d6670e5ebb81bb1120ceec2a7dab3767bd33ac31cc2bfea20375c8b609ab0e`. The [manifest](manifest.json) records the original release files.

- MLX-Q8 · NVFP4 head, affine Q8 global KV, BF16 sliding KV
- MLX-VLM · BF16 head and cache
- MLX-cache · BF16 head, affine Q8 global KV, BF16 sliding KV
- MLX-head · NVFP4 head, BF16 cache
- MetalEngine · NVFP4 head, INT8 global KV (media uses BF16 head)
- MetalEngine-BF16 · BF16 head, INT8 global KV, FP32 sliding KV
- Ollama · Ollama native checkpoint defaults
- llama.cpp · NVFP4 GGUF, BF16 head, FP16 KV

Warm, fresh workers. One prompt per process after an unrelated warmup. Timings include client processing. Energy is device-wide. Worker footprint, RSS and sampled server footprint are separate measures.
Each ratio uses MetalEngine and its competitor in the same randomized block. Above 1 favors MetalEngine. Intervals are per-case paired bootstrap estimates. Performance changes are advisory.

### Answer checks
All measured attempts count, including existing failures.
- asr-negation/MLX-Q8 · 10/10 · WER 0.00%
- asr-negation/MLX-VLM · 10/10 · WER 0.00%
- asr-negation/MetalEngine · 10/10 · WER 0.00%
- asr-negation/Ollama · 10/10 · WER 0.00%
- asr-paused/MLX-Q8 · 10/10 · WER 0.00%
- asr-paused/MLX-VLM · 10/10 · WER 0.00%
- asr-paused/MetalEngine · 10/10 · WER 0.00%
- asr-paused/Ollama · 10/10 · WER 0.00%
- asr-quiet/MLX-Q8 · 10/10 · WER 0.00%
- asr-quiet/MLX-VLM · 10/10 · WER 0.00%
- asr-quiet/MetalEngine · 10/10 · WER 0.00%
- asr-quiet/Ollama · 10/10 · WER 0.00%
- av-early/MetalEngine · 10/10
- av-late/MetalEngine · 10/10
- av-muted/MLX-VLM · 10/10
- av-muted/MetalEngine · 10/10
- av-order-hd/MetalEngine · 10/10 · WER 0.00%
- av-spoken/MetalEngine · 10/10
- av-transcript/MetalEngine · 10/10 · WER 0.00%
- av-typed/MetalEngine · 10/10
- earth-nasa/MLX-Q8 · 10/10
- earth-nasa/MLX-VLM · 10/10
- earth-nasa/MetalEngine · 10/10
- earth-nasa/Ollama · 10/10
- earth-nasa/llama.cpp · 10/10
- held/IFEval-1148/MLX-VLM · 1/1
- held/IFEval-1148/MetalEngine · 1/1
- held/IFEval-1148/Ollama · 1/1
- held/IFEval-1187/MLX-VLM · 1/1
- held/IFEval-1187/MetalEngine · 1/1
- held/IFEval-1187/Ollama · 1/1
- held/IFEval-1446/MLX-VLM · 1/1
- held/IFEval-1446/MetalEngine · 0/1
- held/IFEval-1446/Ollama · 1/1
- held/IFEval-1634/MLX-VLM · 1/1
- held/IFEval-1634/MetalEngine · 1/1
- held/IFEval-1634/Ollama · 1/1
- held/IFEval-1802/MLX-VLM · 1/1
- held/IFEval-1802/MetalEngine · 1/1
- held/IFEval-1802/Ollama · 1/1
- held/IFEval-1927/MLX-VLM · 0/1
- held/IFEval-1927/MetalEngine · 0/1
- held/IFEval-1927/Ollama · 0/1
- held/IFEval-2010/MLX-VLM · 1/1
- held/IFEval-2010/MetalEngine · 1/1
- held/IFEval-2010/Ollama · 1/1
- held/IFEval-2567/MLX-VLM · 1/1
- held/IFEval-2567/MetalEngine · 0/1
- held/IFEval-2567/Ollama · 0/1
- held/OCRBench-1/MLX-VLM · 1/1
- held/OCRBench-1/MetalEngine · 1/1
- held/OCRBench-1/Ollama · 1/1
- held/OCRBench-167/MLX-VLM · 1/1
- held/OCRBench-167/MetalEngine · 1/1
- held/OCRBench-167/Ollama · 1/1
- held/OCRBench-250/MLX-VLM · 1/1
- held/OCRBench-250/MetalEngine · 1/1
- held/OCRBench-250/Ollama · 1/1
- held/OCRBench-84/MLX-VLM · 1/1
- held/OCRBench-84/MetalEngine · 1/1
- held/OCRBench-84/Ollama · 1/1
- held/OmniBench-1/MLX-VLM · 1/1
- held/OmniBench-1/MetalEngine · 1/1
- held/OmniBench-1/Ollama · 1/1
- held/OmniBench-191/MLX-VLM · 0/1
- held/OmniBench-191/MetalEngine · 0/1
- held/OmniBench-191/Ollama · 0/1
- held/OmniBench-286/MLX-VLM · 1/1
- held/OmniBench-286/MetalEngine · 1/1
- held/OmniBench-286/Ollama · 1/1
- held/OmniBench-96/MLX-VLM · 1/1
- held/OmniBench-96/MetalEngine · 1/1
- held/OmniBench-96/Ollama · 1/1
- held/RULER-16384-niah_multikey_1-1/MLX-VLM · 1/1
- held/RULER-16384-niah_multikey_1-1/MetalEngine · 1/1
- held/RULER-16384-niah_multikey_1-1/Ollama · 1/1
- held/RULER-16384-niah_multivalue-1/MLX-VLM · 0/1
- held/RULER-16384-niah_multivalue-1/MetalEngine · 1/1
- held/RULER-16384-niah_multivalue-1/Ollama · 0/1
- held/RULER-16384-vt-1/MLX-VLM · 0/1
- held/RULER-16384-vt-1/MetalEngine · 0/1
- held/RULER-16384-vt-1/Ollama · 0/1
- held/RULER-32768-niah_multikey_1-1/MLX-VLM · 1/1
- held/RULER-32768-niah_multikey_1-1/MetalEngine · 1/1
- held/RULER-32768-niah_multikey_1-1/Ollama · 1/1
- held/RULER-32768-niah_multivalue-1/MLX-VLM · 1/1
- held/RULER-32768-niah_multivalue-1/MetalEngine · 1/1
- held/RULER-32768-niah_multivalue-1/Ollama · 1/1
- held/RULER-32768-vt-1/MLX-VLM · 0/1
- held/RULER-32768-vt-1/MetalEngine · 0/1
- held/RULER-32768-vt-1/Ollama · 0/1
- held/RULER-4096-niah_multikey_1-1/MLX-VLM · 1/1
- held/RULER-4096-niah_multikey_1-1/MetalEngine · 1/1
- held/RULER-4096-niah_multikey_1-1/Ollama · 1/1
- held/RULER-4096-niah_multivalue-1/MLX-VLM · 1/1
- held/RULER-4096-niah_multivalue-1/MetalEngine · 1/1
- held/RULER-4096-niah_multivalue-1/Ollama · 1/1
- held/RULER-4096-vt-1/MLX-VLM · 0/1
- held/RULER-4096-vt-1/MetalEngine · 0/1
- held/RULER-4096-vt-1/Ollama · 0/1
- mixed-amount/MLX-Q8 · 10/10
- mixed-amount/MLX-VLM · 10/10
- mixed-amount/MetalEngine · 10/10
- mixed-amount/Ollama · 10/10
- mixed-amount/llama.cpp · 10/10
- ocr768/MLX-Q8 · 0/10
- ocr768/MLX-VLM · 0/10
- ocr768/MetalEngine · 0/10
- ocr768/Ollama · 0/10
- ocr768/llama.cpp · 0/10
- screen-highlight/MLX-Q8 · 10/10
- screen-highlight/MLX-VLM · 10/10
- screen-highlight/MetalEngine · 10/10
- screen-highlight/Ollama · 10/10
- screen-highlight/llama.cpp · 10/10
- shapes1024/MLX-Q8 · 10/10
- shapes1024/MLX-VLM · 10/10
- shapes1024/MetalEngine · 10/10
- shapes1024/Ollama · 10/10
- shapes1024/llama.cpp · 10/10
- spoken-jpeg/MLX-Q8 · 10/10
- spoken-jpeg/MLX-VLM · 10/10
- spoken-jpeg/MetalEngine · 10/10
- spoken-jpeg/Ollama · 10/10
- spoken-jpeg/llama.cpp · 10/10
- text-control/MLX-Q8 · 20/20
- text-control/MLX-VLM · 20/20
- text-control/MetalEngine · 20/20
- text-control/Ollama · 20/20
- text-control/llama.cpp · 20/20
- video-0/MLX-VLM · 10/10
- video-0/MetalEngine · 10/10
- video-1/MLX-VLM · 10/10
- video-1/MetalEngine · 10/10
- video-2/MLX-VLM · 10/10
- video-2/MetalEngine · 10/10
- video-3/MLX-VLM · 10/10
- video-3/MetalEngine · 10/10

### Public development subsets

Per-case scores across 48 questions. MetalEngine 37/48 · Ollama 35/48 · MLX-VLM 37/48

| Comparator | MetalEngine passed, comparator missed | Comparator passed, MetalEngine missed |
|---|---|---|
| Ollama | IFEval-122, OmniBench-475 | None |
| MLX-VLM | OmniBench-475 | IFEval-1531 |

**Missed by all three** OCRBench-0, OCRBench-332, OCRBench-664, OmniBench-0, OmniBench-190, OmniBench-285, OmniBench-665, RULER-16384-vt, RULER-32768-vt, RULER-4096-vt

### Missed diagnostic checks
- MLX-VLM.asr-digital-silence
- MLX-VLM.asr-music
- MLX-VLM.asr-noise
- MLX-VLM.chart-net-change
- MLX-VLM.chart-series-order
- MLX-VLM.chartqa-0
- MLX-VLM.chartqa-1249
- MLX-VLM.chartqa-500
- MLX-VLM.invoice-filter-sum
- MLX-VLM.invoice-footer-768
- MLX-VLM.long.code-review
- MLX-VLM.long.mid-window-format
- MLX-VLM.long.missing-evidence
- MLX-VLM.long.superseded-decision
- MLX-VLM.mixed-conflicting-claim
- MLX-VLM.ocr768
- MetalEngine.asr-digital-silence
- MetalEngine.asr-music
- MetalEngine.asr-noise
- MetalEngine.chart-net-change
- MetalEngine.chart-second-place
- MetalEngine.chart-series-order
- MetalEngine.chartqa-0
- MetalEngine.chartqa-1249
- MetalEngine.chartqa-500
- MetalEngine.invoice-filter-sum
- MetalEngine.invoice-footer-768
- MetalEngine.ocr768
- Ollama.asr-digital-silence
- Ollama.asr-music
- Ollama.asr-noise
- Ollama.chart-net-change
- Ollama.chart-second-place
- Ollama.chart-series-order
- Ollama.chartqa-0
- Ollama.chartqa-1249
- Ollama.chartqa-500
- Ollama.invoice-filter-sum
- Ollama.invoice-footer-768
- Ollama.long.code-review
- Ollama.long.mid-window-format
- Ollama.long.missing-evidence
- Ollama.long.superseded-decision
- Ollama.mixed-conflicting-claim
- Ollama.ocr768
- held.MLX-VLM.IFEval-1927
- held.MLX-VLM.OmniBench-191
- held.MLX-VLM.RULER-16384-niah_multivalue-1
- held.MLX-VLM.RULER-16384-vt-1
- held.MLX-VLM.RULER-32768-vt-1
- held.MLX-VLM.RULER-4096-vt-1
- held.MetalEngine.IFEval-1446
- held.MetalEngine.IFEval-1927
- held.MetalEngine.IFEval-2567
- held.MetalEngine.OmniBench-191
- held.MetalEngine.RULER-16384-vt-1
- held.MetalEngine.RULER-32768-vt-1
- held.MetalEngine.RULER-4096-vt-1
- held.Ollama.IFEval-1927
- held.Ollama.IFEval-2567
- held.Ollama.OmniBench-191
- held.Ollama.RULER-16384-niah_multivalue-1
- held.Ollama.RULER-16384-vt-1
- held.Ollama.RULER-32768-vt-1
- held.Ollama.RULER-4096-vt-1
- http.sampled.endColor
- public.MLX-VLM.OCRBench-0
- public.MLX-VLM.OCRBench-332
- public.MLX-VLM.OCRBench-664
- public.MLX-VLM.OmniBench-0
- public.MLX-VLM.OmniBench-190
- public.MLX-VLM.OmniBench-285
- public.MLX-VLM.OmniBench-475
- public.MLX-VLM.OmniBench-665
- public.MLX-VLM.RULER-16384-vt
- public.MLX-VLM.RULER-32768-vt
- public.MLX-VLM.RULER-4096-vt
- public.MetalEngine.IFEval-1531
- public.MetalEngine.OCRBench-0
- public.MetalEngine.OCRBench-332
- public.MetalEngine.OCRBench-664
- public.MetalEngine.OmniBench-0
- public.MetalEngine.OmniBench-190
- public.MetalEngine.OmniBench-285
- public.MetalEngine.OmniBench-665
- public.MetalEngine.RULER-16384-vt
- public.MetalEngine.RULER-32768-vt
- public.MetalEngine.RULER-4096-vt
- public.Ollama.IFEval-122
- public.Ollama.IFEval-1531
- public.Ollama.OCRBench-0
- public.Ollama.OCRBench-332
- public.Ollama.OCRBench-664
- public.Ollama.OmniBench-0
- public.Ollama.OmniBench-190
- public.Ollama.OmniBench-285
- public.Ollama.OmniBench-475
- public.Ollama.OmniBench-665
- public.Ollama.RULER-16384-vt
- public.Ollama.RULER-32768-vt
- public.Ollama.RULER-4096-vt
- release.long.code-review
- release.long.mid-window-format
- release.long.missing-evidence
- release.long.superseded-decision
- release.metal.media.ocr768
- release.native.asr-music
- release.native.asr-noise
- release.native.chart-net-change
- release.native.chart-second-place
- release.native.chart-series-order
- release.native.chartqa-0
- release.native.chartqa-1249
- release.native.chartqa-500
- release.native.invoice-filter-sum
- release.native.invoice-footer-768
- release.ollama.asr-digital-silence
- release.ollama.asr-music
- release.ollama.asr-noise
- release.ollama.chart-net-change
- release.ollama.chart-second-place
- release.ollama.chart-series-order
- release.ollama.chartqa-0
- release.ollama.chartqa-1249
- release.ollama.chartqa-500
- release.ollama.invoice-filter-sum
- release.ollama.invoice-footer-768
- release.ollama.media.ocr768
- release.ollama.mixed-conflicting-claim
- video.endColor.spoken

Forced replay · 1 disagreements in 128 steps.
- MLX-Q8 vs MetalEngine · full vocabulary RMSE 0.10294, max absolute error 1.64293, 5 argmax differences
- MLX-VLM vs MetalEngine · full vocabulary RMSE 0.29860, max absolute error 2.34973, 11 argmax differences

### Reserved evaluation subsets

Per-case scores across 25 questions. MetalEngine 18/25 · Ollama 18/25 · MLX-VLM 19/25

| Comparator | MetalEngine passed, comparator missed | Comparator passed, MetalEngine missed |
|---|---|---|
| Ollama | RULER-16384-niah_multivalue-1 | IFEval-1446 |
| MLX-VLM | RULER-16384-niah_multivalue-1 | IFEval-1446, IFEval-2567 |

**Missed by all three** IFEval-1927, OmniBench-191, RULER-16384-vt-1, RULER-32768-vt-1, RULER-4096-vt-1
Sampler on vs off · +0.0% elapsed time in two observations per setting. No correction applied.

### Packaged HTTP bursts

- http/continuous/four/burstTPS · median 223.375 over 10 bursts
- http/continuous/four/client0/first_ms · median 71.600 over 10 bursts
- http/continuous/four/client0/max_ms · median 40.925 over 10 bursts
- http/continuous/four/client0/p95_ms · median 18.620 over 10 bursts
- http/continuous/four/client0/total_ms · median 1705.620 over 10 bursts
- http/continuous/four/client1/first_ms · median 108.950 over 10 bursts
- http/continuous/four/client1/max_ms · median 39.285 over 10 bursts
- http/continuous/four/client1/p95_ms · median 18.635 over 10 bursts
- http/continuous/four/client1/total_ms · median 1712.385 over 10 bursts
- http/continuous/four/client2/first_ms · median 129.585 over 10 bursts
- http/continuous/four/client2/max_ms · median 31.780 over 10 bursts
- http/continuous/four/client2/p95_ms · median 18.620 over 10 bursts
- http/continuous/four/client2/total_ms · median 1718.370 over 10 bursts
- http/continuous/four/client3/first_ms · median 39.660 over 10 bursts
- http/continuous/four/client3/max_ms · median 39.680 over 10 bursts
- http/continuous/four/client3/p95_ms · median 18.615 over 10 bursts
- http/continuous/four/client3/total_ms · median 1708.265 over 10 bursts
- http/continuous/four/fairness · median 1.000 over 10 bursts
- http/continuous/four/lastFirstMS · median 151.725 over 10 bursts
- http/continuous/four/maxGapMS · median 41.245 over 10 bursts
- http/continuous/four/worstP95MS · median 18.655 over 10 bursts
- http/continuous/late/client0/first_ms · median 45.075 over 10 bursts
- http/continuous/late/client0/max_ms · median 85.180 over 10 bursts
- http/continuous/late/client0/p95_ms · median 78.395 over 10 bursts
- http/continuous/late/client0/total_ms · median 3122.375 over 10 bursts
- http/continuous/late/client1/first_ms · median 2142.060 over 10 bursts
- http/continuous/late/client1/max_ms · median 0.000 over 10 bursts
- http/continuous/late/client1/p95_ms · median 0.000 over 10 bursts
- http/continuous/late/client1/total_ms · median 2152.425 over 10 bursts
- http/continuous/late/incomingFirstMS · median 2142.060 over 10 bursts
- http/continuous/late/maxGapMS · median 85.180 over 10 bursts
- http/continuous/late/worstP95MS · median 78.395 over 10 bursts
- http/serial/four/burstTPS · median 96.435 over 10 bursts
- http/serial/four/client0/first_ms · median 1496.405 over 10 bursts
- http/serial/four/client0/max_ms · median 10.510 over 10 bursts
- http/serial/four/client0/p95_ms · median 10.310 over 10 bursts
- http/serial/four/client0/total_ms · median 2485.985 over 10 bursts
- http/serial/four/client1/first_ms · median 2096.720 over 10 bursts
- http/serial/four/client1/max_ms · median 11.355 over 10 bursts
- http/serial/four/client1/p95_ms · median 10.505 over 10 bursts
- http/serial/four/client1/total_ms · median 2925.300 over 10 bursts
- http/serial/four/client2/first_ms · median 2429.900 over 10 bursts
- http/serial/four/client2/max_ms · median 10.830 over 10 bursts
- http/serial/four/client2/p95_ms · median 10.440 over 10 bursts
- http/serial/four/client2/total_ms · median 3403.420 over 10 bursts
- http/serial/four/client3/first_ms · median 40.150 over 10 bursts
- http/serial/four/client3/max_ms · median 10.650 over 10 bursts
- http/serial/four/client3/p95_ms · median 10.010 over 10 bursts
- http/serial/four/client3/total_ms · median 1236.605 over 10 bursts
- http/serial/four/fairness · median 0.761 over 10 bursts
- http/serial/four/lastFirstMS · median 3049.635 over 10 bursts
- http/serial/four/maxGapMS · median 12.285 over 10 bursts
- http/serial/four/worstP95MS · median 12.020 over 10 bursts
- http/serial/late/client0/first_ms · median 46.560 over 10 bursts
- http/serial/late/client0/max_ms · median 12.580 over 10 bursts
- http/serial/late/client0/p95_ms · median 11.685 over 10 bursts
- http/serial/late/client0/total_ms · median 1358.235 over 10 bursts
- http/serial/late/client1/first_ms · median 3417.255 over 10 bursts
- http/serial/late/client1/max_ms · median 0.000 over 10 bursts
- http/serial/late/client1/p95_ms · median 0.000 over 10 bursts
- http/serial/late/client1/total_ms · median 3426.880 over 10 bursts
- http/serial/late/incomingFirstMS · median 3417.255 over 10 bursts
- http/serial/late/maxGapMS · median 12.580 over 10 bursts
- http/serial/late/worstP95MS · median 11.685 over 10 bursts

### Diagnostic clients

Separate library builds measure cached endurance and speech generation. The speech trials in snapshot.json use twelve prompts per arm.
- Session 1 · 89.93 tok/s · 11.74 ms p95 gap · 2.8% slowdown · 82.40 GPU mJ/token
- Session 2 · 74.48 tok/s · 15.43 ms p95 gap · 1.2% slowdown · 60.34 GPU mJ/token
- Session 3 · 73.45 tok/s · 15.82 ms p95 gap · 8.4% slowdown · 62.19 GPU mJ/token

### Default and alternative configurations vs MetalEngine

Positive deltas mean larger values. Ratios above one favor the candidate.

| Case / metric | n | Delta | Ratio | 95% interval | Result |
|---|---:|---:|---:|---:|---|
| asr-negation/MLX-Q8/cpuMJ | 10 | -427.000 | 2.361× | 2.256–2.480 | improvement |
| asr-negation/MLX-Q8/dramMJ | 10 | +121.500 | 0.853× | 0.851–0.860 | regression |
| asr-negation/MLX-Q8/energyMJ | 10 | -389.018 | 1.132× | 1.122–1.141 | improvement |
| asr-negation/MLX-Q8/footprintMB | 10 | -3350.136 | 4.460× | 4.460–4.462 | improvement |
| asr-negation/MLX-Q8/gpuMJ | 10 | -89.855 | 1.050× | 1.046–1.052 | improvement |
| asr-negation/MLX-Q8/p95MB | 10 | -1954.178 | 3.019× | 3.018–3.020 | improvement |
| asr-negation/MLX-Q8/rssMB | 10 | -1735.893 | 2.809× | 2.809–2.810 | improvement |
| asr-negation/MLX-Q8/sampledServerMB | 10 | -1964.165 | 3.029× | 3.028–3.029 | improvement |
| asr-negation/MLX-Q8/startupWarmMS | 10 | -780.337 | 2.517× | 2.482–2.528 | improvement |
| asr-negation/MLX-Q8/successfulWallMS | 10 | +26.083 | 0.884× | 0.880–0.892 | regression |
| asr-negation/MLX-Q8/teardownMS | 10 | -49.473 | 4.176× | 3.968–4.602 | improvement |
| asr-negation/MLX-Q8/wallMS | 10 | +26.083 | 0.884× | 0.880–0.892 | regression |
| asr-negation/MLX-VLM/cpuMJ | 10 | -427.500 | 2.411× | 2.280–2.505 | improvement |
| asr-negation/MLX-VLM/dramMJ | 10 | -102.000 | 1.124× | 1.121–1.128 | improvement |
| asr-negation/MLX-VLM/energyMJ | 10 | -581.379 | 1.197× | 1.193–1.210 | improvement |
| asr-negation/MLX-VLM/footprintMB | 10 | -1816.004 | 2.876× | 2.875–2.878 | improvement |
| asr-negation/MLX-VLM/gpuMJ | 10 | -62.743 | 1.035× | 1.025–1.042 | inconclusive |
| asr-negation/MLX-VLM/p95MB | 10 | -1815.209 | 2.875× | 2.874–2.878 | improvement |
| asr-negation/MLX-VLM/rssMB | 10 | -1736.385 | 2.810× | 2.809–2.813 | improvement |
| asr-negation/MLX-VLM/sampledServerMB | 10 | -1825.654 | 2.886× | 2.885–2.888 | improvement |
| asr-negation/MLX-VLM/startupWarmMS | 10 | -746.321 | 2.448× | 2.414–2.460 | improvement |
| asr-negation/MLX-VLM/successfulWallMS | 10 | -14.151 | 1.063× | 1.055–1.065 | improvement |
| asr-negation/MLX-VLM/teardownMS | 10 | -50.043 | 4.122× | 4.003–4.299 | improvement |
| asr-negation/MLX-VLM/wallMS | 10 | -14.151 | 1.063× | 1.055–1.065 | improvement |
| asr-negation/Ollama/cpuMJ | 10 | -267.500 | 1.886× | 1.778–2.455 | improvement |
| asr-negation/Ollama/dramMJ | 10 | -114.500 | 1.138× | 1.135–1.148 | improvement |
| asr-negation/Ollama/energyMJ | 10 | -1128.559 | 1.382× | 1.375–1.436 | improvement |
| asr-negation/Ollama/footprintMB | 10 | -1769.735 | 2.828× | 2.816–2.838 | improvement |
| asr-negation/Ollama/gpuMJ | 10 | -747.770 | 1.415× | 1.408–1.419 | improvement |
| asr-negation/Ollama/p95MB | 10 | -1752.844 | 2.811× | 2.800–2.820 | improvement |
| asr-negation/Ollama/rssMB | 10 | -1418.322 | 2.478× | 2.467–2.480 | improvement |
| asr-negation/Ollama/sampledServerMB | 10 | -1765.468 | 2.824× | 2.812–2.833 | improvement |
| asr-negation/Ollama/startupWarmMS | 10 | -212.574 | 1.410× | 1.388–1.423 | improvement |
| asr-negation/Ollama/successfulWallMS | 10 | -50.854 | 1.228× | 1.218–1.234 | improvement |
| asr-negation/Ollama/teardownMS | 10 | +3.551 | 0.769× | 0.724–0.789 | regression |
| asr-negation/Ollama/wallMS | 10 | -50.854 | 1.228× | 1.218–1.234 | improvement |
| asr-paused/MLX-Q8/cpuMJ | 10 | -633.500 | 2.482× | 2.007–2.544 | improvement |
| asr-paused/MLX-Q8/dramMJ | 10 | +214.500 | 0.835× | 0.833–0.837 | regression |
| asr-paused/MLX-Q8/energyMJ | 10 | -301.527 | 1.067× | 1.029–1.073 | inconclusive |
| asr-paused/MLX-Q8/footprintMB | 10 | -3332.597 | 4.366× | 4.364–4.366 | improvement |
| asr-paused/MLX-Q8/gpuMJ | 10 | +115.127 | 0.959× | 0.953–0.962 | regression |
| asr-paused/MLX-Q8/p95MB | 10 | -2140.014 | 3.185× | 3.183–3.185 | improvement |
| asr-paused/MLX-Q8/rssMB | 10 | -1740.800 | 2.810× | 2.808–2.810 | improvement |
| asr-paused/MLX-Q8/sampledServerMB | 10 | -2150.205 | 3.195× | 3.194–3.196 | improvement |
| asr-paused/MLX-Q8/startupWarmMS | 10 | -780.208 | 2.522× | 2.499–2.540 | improvement |
| asr-paused/MLX-Q8/successfulWallMS | 10 | +57.262 | 0.835× | 0.833–0.839 | regression |
| asr-paused/MLX-Q8/teardownMS | 10 | -48.190 | 4.077× | 3.995–4.480 | improvement |
| asr-paused/MLX-Q8/wallMS | 10 | +57.262 | 0.835× | 0.833–0.839 | regression |
| asr-paused/MLX-VLM/cpuMJ | 10 | -614.500 | 2.433× | 2.213–2.464 | improvement |
| asr-paused/MLX-VLM/dramMJ | 10 | -132.000 | 1.101× | 1.100–1.103 | improvement |
| asr-paused/MLX-VLM/energyMJ | 10 | -586.878 | 1.129× | 1.119–1.132 | improvement |
| asr-paused/MLX-VLM/footprintMB | 10 | -1992.124 | 3.012× | 3.011–3.014 | improvement |
| asr-paused/MLX-VLM/gpuMJ | 10 | +168.491 | 0.940× | 0.940–0.943 | regression |
| asr-paused/MLX-VLM/p95MB | 10 | -2002.814 | 3.045× | 3.044–3.046 | improvement |
| asr-paused/MLX-VLM/rssMB | 10 | -1737.163 | 2.806× | 2.805–2.808 | improvement |
| asr-paused/MLX-VLM/sampledServerMB | 10 | -2012.489 | 3.055× | 3.054–3.056 | improvement |
| asr-paused/MLX-VLM/startupWarmMS | 10 | -740.297 | 2.445× | 2.428–2.468 | improvement |
| asr-paused/MLX-VLM/successfulWallMS | 10 | -7.276 | 1.021× | 1.019–1.022 | equivalent |
| asr-paused/MLX-VLM/teardownMS | 10 | -50.210 | 4.211× | 4.095–4.463 | improvement |
| asr-paused/MLX-VLM/wallMS | 10 | -7.276 | 1.021× | 1.019–1.022 | equivalent |
| asr-paused/Ollama/cpuMJ | 10 | -422.000 | 1.981× | 1.666–2.053 | improvement |
| asr-paused/Ollama/dramMJ | 10 | -130.500 | 1.100× | 1.097–1.101 | improvement |
| asr-paused/Ollama/energyMJ | 10 | -1244.991 | 1.275× | 1.246–1.282 | improvement |
| asr-paused/Ollama/footprintMB | 10 | -1891.903 | 2.911× | 2.906–2.922 | improvement |
| asr-paused/Ollama/gpuMJ | 10 | -692.136 | 1.248× | 1.245–1.251 | improvement |
| asr-paused/Ollama/p95MB | 10 | -1902.585 | 2.942× | 2.937–2.954 | improvement |
| asr-paused/Ollama/rssMB | 10 | -1412.096 | 2.468× | 2.466–2.471 | improvement |
| asr-paused/Ollama/sampledServerMB | 10 | -1917.217 | 2.957× | 2.952–2.968 | improvement |
| asr-paused/Ollama/startupWarmMS | 10 | -212.707 | 1.414× | 1.396–1.423 | improvement |
| asr-paused/Ollama/successfulWallMS | 10 | -62.430 | 1.179× | 1.177–1.185 | improvement |
| asr-paused/Ollama/teardownMS | 10 | +3.109 | 0.800× | 0.757–0.864 | regression |
| asr-paused/Ollama/wallMS | 10 | -62.430 | 1.179× | 1.177–1.185 | improvement |
| asr-quiet/MLX-Q8/cpuMJ | 10 | -421.000 | 2.520× | 2.414–2.684 | improvement |
| asr-quiet/MLX-Q8/dramMJ | 10 | +119.000 | 0.846× | 0.843–0.849 | regression |
| asr-quiet/MLX-Q8/energyMJ | 10 | -268.307 | 1.102× | 1.098–1.128 | improvement |
| asr-quiet/MLX-Q8/footprintMB | 10 | -3358.238 | 4.486× | 4.483–4.487 | improvement |
| asr-quiet/MLX-Q8/gpuMJ | 10 | +27.960 | 0.982× | 0.978–1.000 | equivalent |
| asr-quiet/MLX-Q8/p95MB | 10 | -1925.711 | 2.999× | 2.996–3.002 | improvement |
| asr-quiet/MLX-Q8/rssMB | 10 | -1739.260 | 2.814× | 2.810–2.815 | improvement |
| asr-quiet/MLX-Q8/sampledServerMB | 10 | -1935.419 | 3.009× | 3.006–3.011 | improvement |
| asr-quiet/MLX-Q8/startupWarmMS | 10 | -779.338 | 2.517× | 2.509–2.538 | improvement |
| asr-quiet/MLX-Q8/successfulWallMS | 10 | +27.840 | 0.861× | 0.857–0.863 | regression |
| asr-quiet/MLX-Q8/teardownMS | 10 | -48.632 | 4.151× | 4.006–4.311 | improvement |
| asr-quiet/MLX-Q8/wallMS | 10 | +27.840 | 0.861× | 0.857–0.863 | regression |
| asr-quiet/MLX-VLM/cpuMJ | 10 | -406.000 | 2.471× | 2.411–2.571 | improvement |
| asr-quiet/MLX-VLM/dramMJ | 10 | -92.000 | 1.119× | 1.117–1.122 | improvement |
| asr-quiet/MLX-VLM/energyMJ | 10 | -448.107 | 1.171× | 1.167–1.178 | improvement |
| asr-quiet/MLX-VLM/footprintMB | 10 | -1783.326 | 2.851× | 2.851–2.852 | improvement |
| asr-quiet/MLX-VLM/gpuMJ | 10 | +49.954 | 0.968× | 0.963–0.970 | inconclusive |
| asr-quiet/MLX-VLM/p95MB | 10 | -1782.482 | 2.850× | 2.850–2.854 | improvement |
| asr-quiet/MLX-VLM/rssMB | 10 | -1735.188 | 2.810× | 2.809–2.810 | improvement |
| asr-quiet/MLX-VLM/sampledServerMB | 10 | -1792.985 | 2.861× | 2.861–2.862 | improvement |
| asr-quiet/MLX-VLM/startupWarmMS | 10 | -748.908 | 2.454× | 2.442–2.470 | improvement |
| asr-quiet/MLX-VLM/successfulWallMS | 10 | -10.102 | 1.051× | 1.047–1.057 | improvement |
| asr-quiet/MLX-VLM/teardownMS | 10 | -50.092 | 4.216× | 4.094–4.451 | improvement |
| asr-quiet/MLX-VLM/wallMS | 10 | -10.102 | 1.051× | 1.047–1.057 | improvement |
| asr-quiet/Ollama/cpuMJ | 10 | -248.500 | 1.909× | 1.883–2.091 | improvement |
| asr-quiet/Ollama/dramMJ | 10 | -103.500 | 1.134× | 1.131–1.136 | improvement |
| asr-quiet/Ollama/energyMJ | 10 | -805.708 | 1.308× | 1.302–1.334 | improvement |
| asr-quiet/Ollama/footprintMB | 10 | -1780.598 | 2.848× | 2.840–2.863 | improvement |
| asr-quiet/Ollama/gpuMJ | 10 | -455.238 | 1.289× | 1.285–1.296 | improvement |
| asr-quiet/Ollama/p95MB | 10 | -1779.058 | 2.847× | 2.838–2.861 | improvement |
| asr-quiet/Ollama/rssMB | 10 | -1415.168 | 2.476× | 2.471–2.480 | improvement |
| asr-quiet/Ollama/sampledServerMB | 10 | -1791.658 | 2.860× | 2.851–2.873 | improvement |
| asr-quiet/Ollama/startupWarmMS | 10 | -208.742 | 1.409× | 1.385–1.421 | improvement |
| asr-quiet/Ollama/successfulWallMS | 10 | -38.908 | 1.195× | 1.190–1.200 | improvement |
| asr-quiet/Ollama/teardownMS | 10 | +3.526 | 0.772× | 0.634–0.840 | regression |
| asr-quiet/Ollama/wallMS | 10 | -38.908 | 1.195× | 1.190–1.200 | improvement |
| av-muted/MLX-VLM/cpuMJ | 10 | +365.500 | 0.583× | 0.551–0.608 | regression |
| av-muted/MLX-VLM/dramMJ | 10 | -159.000 | 1.399× | 1.368–1.414 | improvement |
| av-muted/MLX-VLM/energyMJ | 10 | +427.079 | 0.906× | 0.899–0.911 | regression |
| av-muted/MLX-VLM/footprintMB | 10 | -2518.894 | 3.327× | 3.326–3.329 | improvement |
| av-muted/MLX-VLM/gpuMJ | 10 | +217.434 | 0.934× | 0.932–0.937 | regression |
| av-muted/MLX-VLM/p95MB | 10 | -2518.943 | 3.327× | 3.326–3.329 | improvement |
| av-muted/MLX-VLM/rssMB | 10 | -1696.727 | 2.634× | 2.633–2.637 | improvement |
| av-muted/MLX-VLM/sampledServerMB | 10 | -2528.601 | 3.336× | 3.335–3.338 | improvement |
| av-muted/MLX-VLM/startupWarmMS | 10 | -745.343 | 2.439× | 2.430–2.463 | improvement |
| av-muted/MLX-VLM/successfulWallMS | 10 | +42.638 | 0.852× | 0.841–0.866 | regression |
| av-muted/MLX-VLM/teardownMS | 10 | -51.017 | 4.911× | 4.346–5.536 | improvement |
| av-muted/MLX-VLM/wallMS | 10 | +42.638 | 0.852× | 0.841–0.866 | regression |
| earth-nasa/MLX-Q8/cpuMJ | 10 | -437.500 | 1.232× | 1.048–1.273 | improvement |
| earth-nasa/MLX-Q8/dramMJ | 10 | -2125.000 | 2.239× | 2.205–2.259 | improvement |
| earth-nasa/MLX-Q8/energyMJ | 10 | -3311.572 | 1.145× | 1.136–1.156 | improvement |
| earth-nasa/MLX-Q8/footprintMB | 10 | -3729.639 | 3.118× | 3.111–3.126 | improvement |
| earth-nasa/MLX-Q8/gpuMJ | 10 | -803.047 | 1.042× | 1.039–1.051 | improvement |
| earth-nasa/MLX-Q8/p95MB | 10 | -3786.098 | 3.233× | 3.229–3.235 | improvement |
| earth-nasa/MLX-Q8/rssMB | 10 | -1958.535 | 2.491× | 2.473–2.502 | improvement |
| earth-nasa/MLX-Q8/sampledServerMB | 10 | -3800.639 | 3.236× | 3.198–3.240 | improvement |
| earth-nasa/MLX-Q8/startupWarmMS | 10 | -675.984 | 2.076× | 2.060–2.099 | improvement |
| earth-nasa/MLX-Q8/successfulWallMS | 10 | -248.074 | 1.195× | 1.188–1.204 | improvement |
| earth-nasa/MLX-Q8/teardownMS | 10 | -53.624 | 5.031× | 4.843–5.183 | improvement |
| earth-nasa/MLX-Q8/wallMS | 10 | -248.074 | 1.195× | 1.188–1.204 | improvement |
| earth-nasa/MLX-VLM/cpuMJ | 10 | -370.500 | 1.197× | 1.009–1.231 | inconclusive |
| earth-nasa/MLX-VLM/dramMJ | 10 | -1979.000 | 2.152× | 2.126–2.175 | improvement |
| earth-nasa/MLX-VLM/energyMJ | 10 | -2792.538 | 1.122× | 1.114–1.125 | improvement |
| earth-nasa/MLX-VLM/footprintMB | 10 | -3455.412 | 2.962× | 2.956–2.969 | improvement |
| earth-nasa/MLX-VLM/gpuMJ | 10 | -415.484 | 1.022× | 1.021–1.035 | inconclusive |
| earth-nasa/MLX-VLM/p95MB | 10 | -3510.929 | 3.070× | 3.068–3.072 | improvement |
| earth-nasa/MLX-VLM/rssMB | 10 | -1965.285 | 2.494× | 2.474–2.503 | improvement |
| earth-nasa/MLX-VLM/sampledServerMB | 10 | -3525.495 | 3.075× | 3.038–3.080 | improvement |
| earth-nasa/MLX-VLM/startupWarmMS | 10 | -631.316 | 2.012× | 1.988–2.026 | improvement |
| earth-nasa/MLX-VLM/successfulWallMS | 10 | -213.507 | 1.169× | 1.160–1.179 | improvement |
| earth-nasa/MLX-VLM/teardownMS | 10 | -55.954 | 5.252× | 5.086–5.362 | improvement |
| earth-nasa/MLX-VLM/wallMS | 10 | -213.507 | 1.169× | 1.160–1.179 | improvement |
| earth-nasa/Ollama/cpuMJ | 10 | -4115.500 | 3.254× | 2.741–3.629 | improvement |
| earth-nasa/Ollama/dramMJ | 10 | -1457.000 | 1.849× | 1.835–1.902 | improvement |
| earth-nasa/Ollama/energyMJ | 10 | -35183.720 | 2.546× | 2.526–2.577 | improvement |
| earth-nasa/Ollama/footprintMB | 10 | -2888.124 | 2.637× | 2.629–2.650 | improvement |
| earth-nasa/Ollama/gpuMJ | 10 | -29633.605 | 2.541× | 2.536–2.574 | improvement |
| earth-nasa/Ollama/p95MB | 10 | -2948.425 | 2.738× | 2.731–2.744 | improvement |
| earth-nasa/Ollama/rssMB | 10 | -1342.325 | 2.016× | 2.005–2.032 | improvement |
| earth-nasa/Ollama/sampledServerMB | 10 | -2962.475 | 2.746× | 2.712–2.756 | improvement |
| earth-nasa/Ollama/startupWarmMS | 10 | -122.138 | 1.195× | 1.177–1.361 | improvement |
| earth-nasa/Ollama/successfulWallMS | 10 | -2297.067 | 2.816× | 2.796–2.850 | improvement |
| earth-nasa/Ollama/teardownMS | 10 | +0.786 | 0.941× | 0.889–1.022 | inconclusive |
| earth-nasa/Ollama/wallMS | 10 | -2297.067 | 2.816× | 2.796–2.850 | improvement |
| earth-nasa/llama.cpp/cpuMJ | 10 | -7615.500 | 5.037× | 4.318–5.491 | improvement |
| earth-nasa/llama.cpp/dramMJ | 10 | -2234.500 | 2.288× | 2.265–2.327 | improvement |
| earth-nasa/llama.cpp/energyMJ | 10 | -24912.745 | 2.094× | 2.062–2.138 | improvement |
| earth-nasa/llama.cpp/footprintMB | 10 | +217.685 | 0.876× | 0.874–0.878 | regression |
| earth-nasa/llama.cpp/gpuMJ | 10 | -15247.555 | 1.794× | 1.767–1.803 | improvement |
| earth-nasa/llama.cpp/p95MB | 10 | +153.951 | 0.909× | 0.909–0.910 | regression |
| earth-nasa/llama.cpp/rssMB | 10 | -1634.050 | 2.243× | 2.221–2.247 | improvement |
| earth-nasa/llama.cpp/sampledServerMB | 10 | +156.065 | 0.908× | 0.896–0.909 | regression |
| earth-nasa/llama.cpp/startupWarmMS | 10 | -78.803 | 1.126× | 1.084–1.512 | improvement |
| earth-nasa/llama.cpp/successfulWallMS | 10 | -873.544 | 1.691× | 1.675–1.709 | improvement |
| earth-nasa/llama.cpp/teardownMS | 10 | -18.685 | 2.414× | 2.246–2.645 | improvement |
| earth-nasa/llama.cpp/wallMS | 10 | -873.544 | 1.691× | 1.675–1.709 | improvement |
| mixed-amount/MLX-Q8/cpuMJ | 10 | -201.500 | 1.148× | 0.787–1.247 | inconclusive |
| mixed-amount/MLX-Q8/dramMJ | 10 | -2075.500 | 2.137× | 2.118–2.154 | improvement |
| mixed-amount/MLX-Q8/energyMJ | 10 | -2610.615 | 1.110× | 1.087–1.120 | improvement |
| mixed-amount/MLX-Q8/footprintMB | 10 | -3533.129 | 3.147× | 3.132–3.154 | improvement |
| mixed-amount/MLX-Q8/gpuMJ | 10 | -328.517 | 1.016× | 1.010–1.027 | equivalent |
| mixed-amount/MLX-Q8/p95MB | 10 | -3573.736 | 3.237× | 3.237–3.239 | improvement |
| mixed-amount/MLX-Q8/rssMB | 10 | -1534.493 | 2.098× | 2.076–2.106 | improvement |
| mixed-amount/MLX-Q8/sampledServerMB | 10 | -3589.506 | 3.247× | 3.194–3.249 | improvement |
| mixed-amount/MLX-Q8/startupWarmMS | 10 | -666.954 | 2.064× | 2.027–2.083 | improvement |
| mixed-amount/MLX-Q8/successfulWallMS | 10 | -197.892 | 1.158× | 1.151–1.160 | improvement |
| mixed-amount/MLX-Q8/teardownMS | 10 | -51.408 | 4.850× | 4.673–5.257 | improvement |
| mixed-amount/MLX-Q8/wallMS | 10 | -197.892 | 1.158× | 1.151–1.160 | improvement |
| mixed-amount/MLX-VLM/cpuMJ | 10 | -242.000 | 1.176× | 0.904–1.534 | inconclusive |
| mixed-amount/MLX-VLM/dramMJ | 10 | -1978.000 | 2.084× | 2.055–2.089 | improvement |
| mixed-amount/MLX-VLM/energyMJ | 10 | -2178.588 | 1.093× | 1.065–1.125 | improvement |
| mixed-amount/MLX-VLM/footprintMB | 10 | -3256.689 | 2.979× | 2.965–2.986 | improvement |
| mixed-amount/MLX-VLM/gpuMJ | 10 | +122.984 | 0.994× | 0.991–1.004 | equivalent |
| mixed-amount/MLX-VLM/p95MB | 10 | -3297.092 | 3.064× | 3.064–3.065 | improvement |
| mixed-amount/MLX-VLM/rssMB | 10 | -1531.478 | 2.096× | 2.076–2.105 | improvement |
| mixed-amount/MLX-VLM/sampledServerMB | 10 | -3314.280 | 3.075× | 3.026–3.076 | improvement |
| mixed-amount/MLX-VLM/startupWarmMS | 10 | -621.199 | 1.994× | 1.981–2.008 | improvement |
| mixed-amount/MLX-VLM/successfulWallMS | 10 | -164.458 | 1.131× | 1.127–1.134 | improvement |
| mixed-amount/MLX-VLM/teardownMS | 10 | -57.327 | 5.255× | 5.048–5.626 | improvement |
| mixed-amount/MLX-VLM/wallMS | 10 | -164.458 | 1.131× | 1.127–1.134 | improvement |
| mixed-amount/Ollama/cpuMJ | 10 | -814.500 | 1.597× | 1.233–1.758 | improvement |
| mixed-amount/Ollama/dramMJ | 10 | -1301.500 | 1.702× | 1.695–1.720 | improvement |
| mixed-amount/Ollama/energyMJ | 10 | -31744.672 | 2.323× | 2.289–2.374 | improvement |
| mixed-amount/Ollama/footprintMB | 10 | -2829.960 | 2.720× | 2.710–2.727 | improvement |
| mixed-amount/Ollama/gpuMJ | 10 | -29764.663 | 2.458× | 2.438–2.468 | improvement |
| mixed-amount/Ollama/p95MB | 10 | -2883.896 | 2.806× | 2.803–2.807 | improvement |
| mixed-amount/Ollama/rssMB | 10 | -1111.384 | 1.797× | 1.779–1.801 | improvement |
| mixed-amount/Ollama/sampledServerMB | 10 | -2889.336 | 2.809× | 2.768–2.815 | improvement |
| mixed-amount/Ollama/startupWarmMS | 10 | -111.495 | 1.179× | 1.161–1.200 | improvement |
| mixed-amount/Ollama/successfulWallMS | 10 | -1928.993 | 2.530× | 2.515–2.535 | improvement |
| mixed-amount/Ollama/teardownMS | 10 | +1.919 | 0.851× | 0.794–0.879 | regression |
| mixed-amount/Ollama/wallMS | 10 | -1928.993 | 2.530× | 2.515–2.535 | improvement |
| mixed-amount/llama.cpp/cpuMJ | 10 | -10938.500 | 8.337× | 6.379–9.212 | improvement |
| mixed-amount/llama.cpp/dramMJ | 10 | -2280.000 | 2.250× | 2.204–2.275 | improvement |
| mixed-amount/llama.cpp/energyMJ | 10 | -28589.873 | 2.209× | 2.133–2.220 | improvement |
| mixed-amount/llama.cpp/footprintMB | 10 | +247.086 | 0.850× | 0.846–0.851 | regression |
| mixed-amount/llama.cpp/gpuMJ | 10 | -15328.314 | 1.750× | 1.744–1.761 | improvement |
| mixed-amount/llama.cpp/p95MB | 10 | +198.942 | 0.875× | 0.875–0.876 | regression |
| mixed-amount/llama.cpp/rssMB | 10 | -1409.352 | 2.008× | 1.987–2.016 | improvement |
| mixed-amount/llama.cpp/sampledServerMB | 10 | +199.278 | 0.875× | 0.861–0.876 | regression |
| mixed-amount/llama.cpp/startupWarmMS | 10 | -50.287 | 1.080× | 1.050–1.107 | improvement |
| mixed-amount/llama.cpp/successfulWallMS | 10 | -824.744 | 1.653× | 1.643–1.658 | improvement |
| mixed-amount/llama.cpp/teardownMS | 10 | -15.815 | 2.252× | 2.134–2.441 | improvement |
| mixed-amount/llama.cpp/wallMS | 10 | -824.744 | 1.653× | 1.643–1.658 | improvement |
| ocr768/MLX-Q8/cpuMJ | 10 | -190.000 | 1.496× | 0.697–1.515 | inconclusive |
| ocr768/MLX-Q8/dramMJ | 10 | -151.000 | 1.201× | 1.162–1.223 | improvement |
| ocr768/MLX-Q8/energyMJ | 10 | +326.291 | 0.955× | 0.904–0.960 | regression |
| ocr768/MLX-Q8/footprintMB | 10 | -3228.600 | 3.475× | 3.473–3.476 | improvement |
| ocr768/MLX-Q8/gpuMJ | 10 | +658.862 | 0.893× | 0.891–0.896 | regression |
| ocr768/MLX-Q8/p95MB | 10 | -3228.624 | 3.475× | 3.473–3.476 | improvement |
| ocr768/MLX-Q8/rssMB | 10 | -1697.628 | 2.651× | 2.636–2.668 | improvement |
| ocr768/MLX-Q8/sampledServerMB | 10 | -3238.217 | 3.482× | 3.480–3.483 | improvement |
| ocr768/MLX-Q8/startupWarmMS | 10 | -662.592 | 2.061× | 2.043–2.078 | improvement |
| ocr768/MLX-Q8/teardownMS | 10 | -50.136 | 5.909× | 5.592–6.018 | improvement |
| ocr768/MLX-Q8/wallMS | 10 | +11.497 | 0.972× | 0.959–0.981 | inconclusive |
| ocr768/MLX-VLM/cpuMJ | 10 | -155.000 | 1.386× | 0.985–1.478 | inconclusive |
| ocr768/MLX-VLM/dramMJ | 10 | -199.500 | 1.264× | 1.232–1.286 | improvement |
| ocr768/MLX-VLM/energyMJ | 10 | +386.556 | 0.947× | 0.922–0.951 | regression |
| ocr768/MLX-VLM/footprintMB | 10 | -3054.478 | 3.341× | 3.339–3.342 | improvement |
| ocr768/MLX-VLM/gpuMJ | 10 | +735.158 | 0.881× | 0.879–0.883 | regression |
| ocr768/MLX-VLM/p95MB | 10 | -3054.503 | 3.341× | 3.339–3.342 | improvement |
| ocr768/MLX-VLM/rssMB | 10 | -1698.718 | 2.657× | 2.636–2.669 | improvement |
| ocr768/MLX-VLM/sampledServerMB | 10 | -3064.080 | 3.349× | 3.347–3.349 | improvement |
| ocr768/MLX-VLM/startupWarmMS | 10 | -623.375 | 2.005× | 1.985–2.028 | improvement |
| ocr768/MLX-VLM/teardownMS | 10 | -52.399 | 6.174× | 5.897–6.526 | improvement |
| ocr768/MLX-VLM/wallMS | 10 | +8.115 | 0.980× | 0.971–0.989 | equivalent |
| ocr768/Ollama/cpuMJ | 10 | -332.500 | 1.842× | 0.827–1.987 | inconclusive |
| ocr768/Ollama/dramMJ | 10 | -46.500 | 1.063× | 1.028–1.104 | inconclusive |
| ocr768/Ollama/energyMJ | 10 | -8386.568 | 2.147× | 2.007–2.161 | improvement |
| ocr768/Ollama/footprintMB | 10 | -2588.780 | 2.984× | 2.978–2.990 | improvement |
| ocr768/Ollama/gpuMJ | 10 | -8012.453 | 2.296× | 2.291–2.301 | improvement |
| ocr768/Ollama/p95MB | 10 | -2588.804 | 2.984× | 2.978–2.990 | improvement |
| ocr768/Ollama/rssMB | 10 | -1365.467 | 2.332× | 2.312–2.345 | improvement |
| ocr768/Ollama/sampledServerMB | 10 | -2600.986 | 2.994× | 2.987–3.000 | improvement |
| ocr768/Ollama/startupWarmMS | 10 | -103.662 | 1.167× | 1.161–1.178 | improvement |
| ocr768/Ollama/teardownMS | 10 | +0.254 | 0.976× | 0.914–1.062 | inconclusive |
| ocr768/Ollama/wallMS | 10 | -405.527 | 1.983× | 1.969–2.001 | improvement |
| ocr768/llama.cpp/cpuMJ | 10 | -2782.000 | 7.952× | 4.238–8.435 | improvement |
| ocr768/llama.cpp/dramMJ | 10 | -279.500 | 1.368× | 1.339–1.402 | improvement |
| ocr768/llama.cpp/energyMJ | 10 | -4096.816 | 1.557× | 1.477–1.574 | improvement |
| ocr768/llama.cpp/footprintMB | 10 | -0.427 | 1.000× | 1.000–1.001 | equivalent |
| ocr768/llama.cpp/gpuMJ | 10 | -1031.387 | 1.167× | 1.161–1.169 | improvement |
| ocr768/llama.cpp/p95MB | 10 | -0.427 | 1.000× | 1.000–1.001 | equivalent |
| ocr768/llama.cpp/rssMB | 10 | -1685.496 | 2.642× | 2.618–2.655 | improvement |
| ocr768/llama.cpp/sampledServerMB | 10 | -0.419 | 1.000× | 1.000–1.001 | equivalent |
| ocr768/llama.cpp/startupWarmMS | 10 | -104.130 | 1.167× | 1.106–1.582 | improvement |
| ocr768/llama.cpp/teardownMS | 10 | -29.210 | 3.804× | 3.375–4.246 | improvement |
| ocr768/llama.cpp/wallMS | 10 | -53.668 | 1.131× | 1.119–1.137 | improvement |
| review-1024/MLX-Q8/cpuMJ | 20 | -4402.000 | 7.075× | 6.276–7.347 | improvement |
| review-1024/MLX-Q8/decodeTPS | 20 | +4.867 | 1.043× | 1.040–1.045 | improvement |
| review-1024/MLX-Q8/dramMJ | 20 | -899.000 | 1.173× | 1.171–1.181 | improvement |
| review-1024/MLX-Q8/energyMJ | 20 | -5669.074 | 1.257× | 1.256–1.259 | improvement |
| review-1024/MLX-Q8/firstMS | 20 | -164.813 | 1.592× | 1.590–1.596 | improvement |
| review-1024/MLX-Q8/footprintMB | 20 | -2700.576 | 2.666× | 2.664–2.666 | improvement |
| review-1024/MLX-Q8/gpuMJ | 20 | -409.289 | 1.025× | 1.023–1.027 | equivalent |
| review-1024/MLX-Q8/mjPerToken | 20 | -44.290 | 1.257× | 1.256–1.259 | improvement |
| review-1024/MLX-Q8/p95GapMS | 20 | -0.344 | 1.040× | 1.036–1.045 | improvement |
| review-1024/MLX-Q8/p95MB | 20 | -2255.226 | 2.392× | 2.390–2.392 | improvement |
| review-1024/MLX-Q8/rssMB | 20 | -1411.891 | 2.102× | 2.100–2.102 | improvement |
| review-1024/MLX-Q8/sampledServerMB | 20 | -2269.128 | 2.401× | 2.399–2.401 | improvement |
| review-1024/MLX-Q8/startupWarmMS | 20 | +422.551 | 0.753× | 0.747–0.759 | regression |
| review-1024/MLX-Q8/teardownMS | 20 | -47.248 | 4.198× | 3.947–4.316 | improvement |
| review-1024/MLX-Q8/wallMS | 20 | -211.032 | 1.156× | 1.153–1.158 | improvement |
| review-1024/MLX-VLM/cpuMJ | 20 | -4154.000 | 6.875× | 6.209–7.123 | improvement |
| review-1024/MLX-VLM/decodeTPS | 20 | +31.935 | 1.372× | 1.369–1.377 | improvement |
| review-1024/MLX-VLM/dramMJ | 20 | -2715.000 | 1.523× | 1.519–1.532 | improvement |
| review-1024/MLX-VLM/energyMJ | 20 | -6723.231 | 1.307× | 1.303–1.310 | improvement |
| review-1024/MLX-VLM/firstMS | 20 | -152.778 | 1.549× | 1.548–1.551 | improvement |
| review-1024/MLX-VLM/footprintMB | 20 | -2078.311 | 2.282× | 2.282–2.284 | improvement |
| review-1024/MLX-VLM/gpuMJ | 20 | +153.347 | 0.990× | 0.988–0.992 | equivalent |
| review-1024/MLX-VLM/mjPerToken | 20 | -52.525 | 1.307× | 1.303–1.310 | improvement |
| review-1024/MLX-VLM/p95GapMS | 20 | -3.184 | 1.372× | 1.364–1.383 | improvement |
| review-1024/MLX-VLM/p95MB | 20 | -2073.028 | 2.280× | 2.280–2.282 | improvement |
| review-1024/MLX-VLM/rssMB | 20 | -1408.344 | 2.099× | 2.099–2.101 | improvement |
| review-1024/MLX-VLM/sampledServerMB | 20 | -2089.027 | 2.290× | 2.289–2.292 | improvement |
| review-1024/MLX-VLM/startupWarmMS | 20 | +455.539 | 0.734× | 0.728–0.738 | regression |
| review-1024/MLX-VLM/teardownMS | 20 | -49.230 | 4.178× | 4.032–4.391 | improvement |
| review-1024/MLX-VLM/wallMS | 20 | -553.631 | 1.408× | 1.406–1.413 | improvement |
| review-1024/Ollama/cpuMJ | 20 | -2668.500 | 4.679× | 4.468–4.974 | improvement |
| review-1024/Ollama/decodeTPS | 20 | +30.144 | 1.343× | 1.342–1.348 | improvement |
| review-1024/Ollama/dramMJ | 20 | -2235.000 | 1.433× | 1.428–1.437 | improvement |
| review-1024/Ollama/energyMJ | 20 | -10559.022 | 1.484× | 1.471–1.499 | improvement |
| review-1024/Ollama/firstMS | 20 | -556.314 | 2.999× | 2.996–3.003 | improvement |
| review-1024/Ollama/footprintMB | 20 | -1683.613 | 2.039× | 2.032–2.043 | improvement |
| review-1024/Ollama/gpuMJ | 20 | -5698.529 | 1.355× | 1.350–1.357 | improvement |
| review-1024/Ollama/mjPerToken | 20 | -82.492 | 1.484× | 1.471–1.499 | improvement |
| review-1024/Ollama/p95GapMS | 20 | -2.867 | 1.336× | 1.332–1.343 | improvement |
| review-1024/Ollama/p95MB | 20 | -1684.694 | 2.040× | 2.034–2.044 | improvement |
| review-1024/Ollama/rssMB | 20 | -1091.527 | 1.852× | 1.850–1.854 | improvement |
| review-1024/Ollama/sampledServerMB | 20 | -1697.147 | 2.048× | 2.041–2.052 | improvement |
| review-1024/Ollama/startupWarmMS | 20 | +990.624 | 0.424× | 0.419–0.428 | regression |
| review-1024/Ollama/teardownMS | 20 | +4.225 | 0.719× | 0.705–0.748 | regression |
| review-1024/Ollama/wallMS | 20 | -925.549 | 1.683× | 1.681–1.689 | improvement |
| review-1024/llama.cpp/cpuMJ | 20 | -6284.500 | 9.915× | 9.137–10.127 | improvement |
| review-1024/llama.cpp/decodeTPS | 20 | +33.634 | 1.399× | 1.391–1.403 | improvement |
| review-1024/llama.cpp/dramMJ | 20 | -2477.000 | 1.480× | 1.471–1.484 | improvement |
| review-1024/llama.cpp/energyMJ | 20 | -11712.469 | 1.536× | 1.525–1.544 | improvement |
| review-1024/llama.cpp/firstMS | 20 | -127.375 | 1.458× | 1.455–1.461 | improvement |
| review-1024/llama.cpp/footprintMB | 20 | +1046.069 | 0.355× | 0.355–0.355 | regression |
| review-1024/llama.cpp/gpuMJ | 20 | -3023.550 | 1.188× | 1.181–1.192 | improvement |
| review-1024/llama.cpp/mjPerToken | 20 | -91.504 | 1.536× | 1.525–1.544 | improvement |
| review-1024/llama.cpp/p95GapMS | 20 | -3.482 | 1.408× | 1.396–1.418 | improvement |
| review-1024/llama.cpp/p95MB | 20 | +1045.036 | 0.355× | 0.355–0.355 | regression |
| review-1024/llama.cpp/rssMB | 20 | -699.507 | 1.546× | 1.546–1.546 | improvement |
| review-1024/llama.cpp/sampledServerMB | 20 | +1045.004 | 0.355× | 0.355–0.355 | regression |
| review-1024/llama.cpp/startupWarmMS | 20 | +1156.182 | 0.324× | 0.321–0.332 | regression |
| review-1024/llama.cpp/teardownMS | 20 | -11.252 | 1.740× | 1.587–1.811 | improvement |
| review-1024/llama.cpp/wallMS | 20 | -556.355 | 1.411× | 1.403–1.414 | improvement |
| review-16384/MLX-Q8/cpuMJ | 10 | -8524.000 | 3.462× | 3.129–3.746 | improvement |
| review-16384/MLX-Q8/decodeTPS | 10 | +11.882 | 1.125× | 1.122–1.131 | improvement |
| review-16384/MLX-Q8/dramMJ | 10 | -20945.500 | 2.776× | 2.738–2.830 | improvement |
| review-16384/MLX-Q8/energyMJ | 10 | -46821.264 | 1.363× | 1.347–1.395 | improvement |
| review-16384/MLX-Q8/firstMS | 10 | -2894.206 | 1.504× | 1.490–1.516 | improvement |
| review-16384/MLX-Q8/footprintMB | 10 | -3717.072 | 3.287× | 3.287–3.288 | improvement |
| review-16384/MLX-Q8/gpuMJ | 10 | -18214.029 | 1.161× | 1.145–1.168 | improvement |
| review-16384/MLX-Q8/mjPerToken | 10 | -365.791 | 1.363× | 1.347–1.395 | improvement |
| review-16384/MLX-Q8/p95GapMS | 10 | -1.214 | 1.129× | 1.117–1.142 | improvement |
| review-16384/MLX-Q8/p95MB | 10 | -3687.712 | 3.269× | 3.269–3.270 | improvement |
| review-16384/MLX-Q8/rssMB | 10 | -1415.889 | 2.104× | 2.102–2.105 | improvement |
| review-16384/MLX-Q8/sampledServerMB | 10 | -3726.755 | 3.293× | 3.293–3.294 | improvement |
| review-16384/MLX-Q8/startupWarmMS | 10 | +433.231 | 0.750× | 0.747–0.756 | regression |
| review-16384/MLX-Q8/teardownMS | 10 | -51.496 | 4.627× | 4.375–4.790 | improvement |
| review-16384/MLX-Q8/wallMS | 10 | -3040.202 | 1.444× | 1.427–1.450 | improvement |
| review-16384/MLX-VLM/cpuMJ | 10 | -6978.500 | 2.952× | 2.848–3.275 | improvement |
| review-16384/MLX-VLM/decodeTPS | 10 | +30.433 | 1.399× | 1.395–1.407 | improvement |
| review-16384/MLX-VLM/dramMJ | 10 | -15969.500 | 2.350× | 2.335–2.394 | improvement |
| review-16384/MLX-VLM/energyMJ | 10 | -29738.616 | 1.234× | 1.212–1.239 | improvement |
| review-16384/MLX-VLM/firstMS | 10 | -1586.942 | 1.281× | 1.269–1.295 | improvement |
| review-16384/MLX-VLM/footprintMB | 10 | -2641.970 | 2.626× | 2.625–2.628 | improvement |
| review-16384/MLX-VLM/gpuMJ | 10 | -6885.082 | 1.061× | 1.045–1.069 | improvement |
| review-16384/MLX-VLM/mjPerToken | 10 | -232.333 | 1.234× | 1.212–1.239 | improvement |
| review-16384/MLX-VLM/p95GapMS | 10 | -3.838 | 1.412× | 1.395–1.443 | improvement |
| review-16384/MLX-VLM/p95MB | 10 | -2574.861 | 2.584× | 2.584–2.587 | improvement |
| review-16384/MLX-VLM/rssMB | 10 | -1415.463 | 2.104× | 2.103–2.106 | improvement |
| review-16384/MLX-VLM/sampledServerMB | 10 | -2651.621 | 2.632× | 2.631–2.634 | improvement |
| review-16384/MLX-VLM/startupWarmMS | 10 | +453.118 | 0.738× | 0.733–0.744 | regression |
| review-16384/MLX-VLM/teardownMS | 10 | -50.637 | 4.572× | 4.229–4.984 | improvement |
| review-16384/MLX-VLM/wallMS | 10 | -2056.455 | 1.301× | 1.290–1.312 | improvement |
| review-16384/Ollama/cpuMJ | 10 | -8127.500 | 3.348× | 2.765–3.786 | improvement |
| review-16384/Ollama/decodeTPS | 10 | +29.150 | 1.374× | 1.370–1.380 | improvement |
| review-16384/Ollama/dramMJ | 10 | -7244.500 | 1.627× | 1.536–1.660 | improvement |
| review-16384/Ollama/energyMJ | 10 | -156332.795 | 2.211× | 2.187–2.266 | improvement |
| review-16384/Ollama/firstMS | 10 | -9380.195 | 2.654× | 2.607–2.670 | improvement |
| review-16384/Ollama/footprintMB | 10 | -2215.224 | 2.363× | 2.359–2.371 | improvement |
| review-16384/Ollama/gpuMJ | 10 | -141102.252 | 2.233× | 2.219–2.283 | improvement |
| review-16384/Ollama/mjPerToken | 10 | -1221.350 | 2.211× | 2.187–2.266 | improvement |
| review-16384/Ollama/p95GapMS | 10 | -3.419 | 1.364× | 1.356–1.372 | improvement |
| review-16384/Ollama/p95MB | 10 | -2164.499 | 2.332× | 2.328–2.340 | improvement |
| review-16384/Ollama/rssMB | 10 | -1086.382 | 1.847× | 1.843–1.850 | improvement |
| review-16384/Ollama/sampledServerMB | 10 | -2227.775 | 2.371× | 2.367–2.378 | improvement |
| review-16384/Ollama/startupWarmMS | 10 | +974.510 | 0.431× | 0.422–0.460 | regression |
| review-16384/Ollama/teardownMS | 10 | +3.124 | 0.771× | 0.756–0.826 | regression |
| review-16384/Ollama/wallMS | 10 | -9827.369 | 2.434× | 2.397–2.445 | improvement |
| review-16384/llama.cpp/cpuMJ | 10 | -50982.000 | 15.444× | 14.196–17.982 | improvement |
| review-16384/llama.cpp/decodeTPS | 10 | +31.641 | 1.417× | 1.402–1.430 | improvement |
| review-16384/llama.cpp/dramMJ | 10 | -9676.000 | 1.822× | 1.779–1.865 | improvement |
| review-16384/llama.cpp/energyMJ | 10 | -80601.833 | 1.634× | 1.587–1.698 | improvement |
| review-16384/llama.cpp/firstMS | 10 | -1982.613 | 1.350× | 1.301–1.361 | improvement |
| review-16384/llama.cpp/footprintMB | 10 | +1015.644 | 0.375× | 0.375–0.375 | regression |
| review-16384/llama.cpp/gpuMJ | 10 | -21491.833 | 1.191× | 1.156–1.215 | improvement |
| review-16384/llama.cpp/mjPerToken | 10 | -629.702 | 1.634× | 1.587–1.698 | improvement |
| review-16384/llama.cpp/p95GapMS | 10 | -3.976 | 1.424× | 1.408–1.445 | improvement |
| review-16384/llama.cpp/p95MB | 10 | +1015.840 | 0.375× | 0.375–0.375 | regression |
| review-16384/llama.cpp/rssMB | 10 | -732.979 | 1.571× | 1.571–1.572 | improvement |
| review-16384/llama.cpp/sampledServerMB | 10 | +1015.709 | 0.375× | 0.375–0.375 | regression |
| review-16384/llama.cpp/startupWarmMS | 10 | +1169.432 | 0.322× | 0.316–0.349 | regression |
| review-16384/llama.cpp/teardownMS | 10 | -13.461 | 1.927× | 1.663–2.080 | improvement |
| review-16384/llama.cpp/wallMS | 10 | -2478.567 | 1.360× | 1.322–1.370 | improvement |
| review-2049/MLX-Q8/cpuMJ | 20 | -4559.000 | 6.565× | 4.106–6.759 | improvement |
| review-2049/MLX-Q8/decodeTPS | 20 | +4.633 | 1.041× | 1.036–1.044 | improvement |
| review-2049/MLX-Q8/dramMJ | 20 | -2013.500 | 1.357× | 1.350–1.364 | improvement |
| review-2049/MLX-Q8/energyMJ | 20 | -8113.816 | 1.289× | 1.257–1.297 | improvement |
| review-2049/MLX-Q8/firstMS | 20 | -319.719 | 1.555× | 1.551–1.557 | improvement |
| review-2049/MLX-Q8/footprintMB | 20 | -2698.733 | 2.665× | 2.664–2.666 | improvement |
| review-2049/MLX-Q8/gpuMJ | 20 | -1579.312 | 1.073× | 1.071–1.075 | improvement |
| review-2049/MLX-Q8/mjPerToken | 20 | -63.389 | 1.289× | 1.257–1.297 | improvement |
| review-2049/MLX-Q8/p95GapMS | 20 | -0.365 | 1.043× | 1.034–1.047 | improvement |
| review-2049/MLX-Q8/p95MB | 20 | -2466.465 | 2.522× | 2.522–2.524 | improvement |
| review-2049/MLX-Q8/rssMB | 20 | -1410.474 | 2.100× | 2.099–2.102 | improvement |
| review-2049/MLX-Q8/sampledServerMB | 20 | -2491.074 | 2.538× | 2.537–2.540 | improvement |
| review-2049/MLX-Q8/startupWarmMS | 20 | +427.601 | 0.751× | 0.745–0.753 | regression |
| review-2049/MLX-Q8/teardownMS | 20 | -47.373 | 3.987× | 3.841–4.178 | improvement |
| review-2049/MLX-Q8/wallMS | 20 | -365.729 | 1.220× | 1.216–1.222 | improvement |
| review-2049/MLX-VLM/cpuMJ | 20 | -4329.000 | 5.740× | 4.239–6.387 | improvement |
| review-2049/MLX-VLM/decodeTPS | 20 | +31.591 | 1.370× | 1.363–1.373 | improvement |
| review-2049/MLX-VLM/dramMJ | 20 | -3668.000 | 1.656× | 1.639–1.660 | improvement |
| review-2049/MLX-VLM/energyMJ | 20 | -8687.501 | 1.309× | 1.276–1.319 | improvement |
| review-2049/MLX-VLM/firstMS | 20 | -283.268 | 1.493× | 1.490–1.495 | improvement |
| review-2049/MLX-VLM/footprintMB | 20 | -2207.294 | 2.362× | 2.360–2.362 | improvement |
| review-2049/MLX-VLM/gpuMJ | 20 | -845.381 | 1.039× | 1.037–1.041 | improvement |
| review-2049/MLX-VLM/mjPerToken | 20 | -67.871 | 1.309× | 1.276–1.319 | improvement |
| review-2049/MLX-VLM/p95GapMS | 20 | -3.188 | 1.369× | 1.362–1.375 | improvement |
| review-2049/MLX-VLM/p95MB | 20 | -2195.752 | 2.355× | 2.353–2.356 | improvement |
| review-2049/MLX-VLM/rssMB | 20 | -1410.957 | 2.101× | 2.099–2.101 | improvement |
| review-2049/MLX-VLM/sampledServerMB | 20 | -2217.994 | 2.369× | 2.367–2.370 | improvement |
| review-2049/MLX-VLM/startupWarmMS | 20 | +465.570 | 0.730× | 0.725–0.733 | regression |
| review-2049/MLX-VLM/teardownMS | 20 | -49.191 | 4.067× | 3.940–4.274 | improvement |
| review-2049/MLX-VLM/wallMS | 20 | -685.885 | 1.413× | 1.406–1.415 | improvement |
| review-2049/Ollama/cpuMJ | 20 | -2901.000 | 4.502× | 3.304–5.009 | improvement |
| review-2049/Ollama/decodeTPS | 20 | +30.061 | 1.346× | 1.341–1.349 | improvement |
| review-2049/Ollama/dramMJ | 20 | -2533.500 | 1.452× | 1.440–1.459 | improvement |
| review-2049/Ollama/energyMJ | 20 | -19692.986 | 1.701× | 1.691–1.725 | improvement |
| review-2049/Ollama/firstMS | 20 | -1105.123 | 2.919× | 2.917–2.923 | improvement |
| review-2049/Ollama/footprintMB | 20 | -1896.334 | 2.170× | 2.164–2.175 | improvement |
| review-2049/Ollama/gpuMJ | 20 | -14183.046 | 1.657× | 1.643–1.660 | improvement |
| review-2049/Ollama/mjPerToken | 20 | -153.851 | 1.701× | 1.691–1.725 | improvement |
| review-2049/Ollama/p95GapMS | 20 | -2.899 | 1.337× | 1.330–1.347 | improvement |
| review-2049/Ollama/p95MB | 20 | -1897.416 | 2.171× | 2.166–2.176 | improvement |
| review-2049/Ollama/rssMB | 20 | -1094.525 | 1.854× | 1.852–1.856 | improvement |
| review-2049/Ollama/sampledServerMB | 20 | -1909.680 | 2.179× | 2.173–2.184 | improvement |
| review-2049/Ollama/startupWarmMS | 20 | +990.459 | 0.422× | 0.418–0.428 | regression |
| review-2049/Ollama/teardownMS | 20 | +5.025 | 0.686× | 0.664–0.719 | regression |
| review-2049/Ollama/wallMS | 20 | -1479.255 | 1.891× | 1.886–1.894 | improvement |
| review-2049/llama.cpp/cpuMJ | 20 | -8467.500 | 10.506× | 7.361–11.374 | improvement |
| review-2049/llama.cpp/decodeTPS | 20 | +32.706 | 1.389× | 1.380–1.398 | improvement |
| review-2049/llama.cpp/dramMJ | 20 | -2833.000 | 1.501× | 1.494–1.513 | improvement |
| review-2049/llama.cpp/energyMJ | 20 | -15532.341 | 1.551× | 1.538–1.561 | improvement |
| review-2049/llama.cpp/firstMS | 20 | -225.447 | 1.392× | 1.390–1.396 | improvement |
| review-2049/llama.cpp/footprintMB | 20 | +1043.529 | 0.356× | 0.356–0.356 | regression |
| review-2049/llama.cpp/gpuMJ | 20 | -4189.001 | 1.196× | 1.191–1.200 | improvement |
| review-2049/llama.cpp/mjPerToken | 20 | -121.346 | 1.551× | 1.538–1.561 | improvement |
| review-2049/llama.cpp/p95GapMS | 20 | -3.446 | 1.400× | 1.386–1.407 | improvement |
| review-2049/llama.cpp/p95MB | 20 | +1042.563 | 0.356× | 0.356–0.357 | regression |
| review-2049/llama.cpp/rssMB | 20 | -701.923 | 1.548× | 1.547–1.548 | improvement |
| review-2049/llama.cpp/sampledServerMB | 20 | +1042.505 | 0.357× | 0.356–0.357 | regression |
| review-2049/llama.cpp/startupWarmMS | 20 | +1156.573 | 0.325× | 0.321–0.329 | regression |
| review-2049/llama.cpp/teardownMS | 20 | -9.927 | 1.600× | 1.517–1.748 | improvement |
| review-2049/llama.cpp/wallMS | 20 | -652.015 | 1.392× | 1.386–1.395 | improvement |
| review-256/MLX-Q8/cpuMJ | 20 | -4151.000 | 7.705× | 6.751–7.925 | improvement |
| review-256/MLX-Q8/decodeTPS | 20 | +4.518 | 1.040× | 1.038–1.042 | improvement |
| review-256/MLX-Q8/dramMJ | 20 | -286.000 | 1.059× | 1.056–1.062 | improvement |
| review-256/MLX-Q8/energyMJ | 20 | -3547.006 | 1.200× | 1.195–1.205 | improvement |
| review-256/MLX-Q8/firstMS | 20 | -39.463 | 1.485× | 1.481–1.499 | improvement |
| review-256/MLX-Q8/footprintMB | 20 | -2750.424 | 2.750× | 2.748–2.750 | improvement |
| review-256/MLX-Q8/gpuMJ | 20 | +886.513 | 0.927× | 0.925–0.930 | regression |
| review-256/MLX-Q8/mjPerToken | 20 | -27.711 | 1.200× | 1.195–1.205 | improvement |
| review-256/MLX-Q8/p95GapMS | 20 | -0.350 | 1.041× | 1.038–1.048 | improvement |
| review-256/MLX-Q8/p95MB | 20 | -1646.183 | 2.048× | 2.046–2.048 | improvement |
| review-256/MLX-Q8/rssMB | 20 | -1412.145 | 2.102× | 2.099–2.102 | improvement |
| review-256/MLX-Q8/sampledServerMB | 20 | -1667.082 | 2.061× | 2.059–2.061 | improvement |
| review-256/MLX-Q8/startupWarmMS | 20 | +426.089 | 0.751× | 0.749–0.754 | regression |
| review-256/MLX-Q8/teardownMS | 20 | -47.298 | 4.195× | 3.991–4.437 | improvement |
| review-256/MLX-Q8/wallMS | 20 | -81.900 | 1.071× | 1.070–1.073 | improvement |
| review-256/MLX-VLM/cpuMJ | 20 | -4054.500 | 7.694× | 7.466–7.748 | improvement |
| review-256/MLX-VLM/decodeTPS | 20 | +31.723 | 1.366× | 1.365–1.372 | improvement |
| review-256/MLX-VLM/dramMJ | 20 | -2119.000 | 1.433× | 1.429–1.439 | improvement |
| review-256/MLX-VLM/energyMJ | 20 | -4987.345 | 1.279× | 1.276–1.284 | improvement |
| review-256/MLX-VLM/firstMS | 20 | -41.478 | 1.510× | 1.508–1.513 | improvement |
| review-256/MLX-VLM/footprintMB | 20 | -1520.166 | 1.967× | 1.967–1.970 | improvement |
| review-256/MLX-VLM/gpuMJ | 20 | +1171.016 | 0.905× | 0.903–0.908 | regression |
| review-256/MLX-VLM/mjPerToken | 20 | -38.964 | 1.279× | 1.276–1.284 | improvement |
| review-256/MLX-VLM/p95GapMS | 20 | -3.135 | 1.369× | 1.363–1.375 | improvement |
| review-256/MLX-VLM/p95MB | 20 | -1509.729 | 1.961× | 1.961–1.962 | improvement |
| review-256/MLX-VLM/rssMB | 20 | -1408.385 | 2.099× | 2.098–2.101 | improvement |
| review-256/MLX-VLM/sampledServerMB | 20 | -1529.800 | 1.974× | 1.973–1.976 | improvement |
| review-256/MLX-VLM/startupWarmMS | 20 | +462.311 | 0.732× | 0.728–0.735 | regression |
| review-256/MLX-VLM/teardownMS | 20 | -49.157 | 4.281× | 3.974–4.375 | improvement |
| review-256/MLX-VLM/wallMS | 20 | -434.994 | 1.377× | 1.376–1.383 | improvement |
| review-256/Ollama/cpuMJ | 20 | -2479.500 | 5.089× | 4.817–5.161 | improvement |
| review-256/Ollama/decodeTPS | 20 | +30.173 | 1.342× | 1.338–1.345 | improvement |
| review-256/Ollama/dramMJ | 20 | -2075.000 | 1.428× | 1.422–1.433 | improvement |
| review-256/Ollama/energyMJ | 20 | -4250.341 | 1.238× | 1.233–1.242 | improvement |
| review-256/Ollama/firstMS | 20 | -142.701 | 2.753× | 2.742–2.768 | improvement |
| review-256/Ollama/footprintMB | 20 | -1301.046 | 1.828× | 1.826–1.831 | improvement |
| review-256/Ollama/gpuMJ | 20 | +331.578 | 0.973× | 0.969–0.976 | inconclusive |
| review-256/Ollama/mjPerToken | 20 | -33.206 | 1.238× | 1.233–1.242 | improvement |
| review-256/Ollama/p95GapMS | 20 | -2.848 | 1.335× | 1.331–1.347 | improvement |
| review-256/Ollama/p95MB | 20 | -1301.046 | 1.828× | 1.826–1.831 | improvement |
| review-256/Ollama/rssMB | 20 | -1092.444 | 1.852× | 1.849–1.854 | improvement |
| review-256/Ollama/sampledServerMB | 20 | -1313.204 | 1.836× | 1.833–1.838 | improvement |
| review-256/Ollama/startupWarmMS | 20 | +978.909 | 0.429× | 0.426–0.438 | regression |
| review-256/Ollama/teardownMS | 20 | +4.470 | 0.710× | 0.693–0.750 | regression |
| review-256/Ollama/wallMS | 20 | -506.603 | 1.442× | 1.438–1.446 | improvement |
| review-256/llama.cpp/cpuMJ | 20 | -3517.500 | 6.837× | 6.439–7.077 | improvement |
| review-256/llama.cpp/decodeTPS | 20 | +33.346 | 1.392× | 1.388–1.395 | improvement |
| review-256/llama.cpp/dramMJ | 20 | -2097.000 | 1.426× | 1.421–1.432 | improvement |
| review-256/llama.cpp/energyMJ | 20 | -7321.685 | 1.413× | 1.408–1.425 | improvement |
| review-256/llama.cpp/firstMS | 20 | -31.841 | 1.393× | 1.390–1.398 | improvement |
| review-256/llama.cpp/footprintMB | 20 | +1007.304 | 0.359× | 0.359–0.359 | regression |
| review-256/llama.cpp/gpuMJ | 20 | -1849.338 | 1.150× | 1.143–1.152 | improvement |
| review-256/llama.cpp/mjPerToken | 20 | -57.201 | 1.413× | 1.408–1.425 | improvement |
| review-256/llama.cpp/p95GapMS | 20 | -3.428 | 1.406× | 1.388–1.409 | improvement |
| review-256/llama.cpp/p95MB | 20 | +1007.329 | 0.359× | 0.359–0.359 | regression |
| review-256/llama.cpp/rssMB | 20 | -688.505 | 1.537× | 1.537–1.538 | improvement |
| review-256/llama.cpp/sampledServerMB | 20 | +1007.329 | 0.359× | 0.359–0.359 | regression |
| review-256/llama.cpp/startupWarmMS | 20 | +1159.592 | 0.325× | 0.321–0.326 | regression |
| review-256/llama.cpp/teardownMS | 20 | -9.965 | 1.619× | 1.535–1.772 | improvement |
| review-256/llama.cpp/wallMS | 20 | -453.572 | 1.393× | 1.388–1.396 | improvement |
| review-32585/MLX-Q8/cpuMJ | 10 | -14349.500 | 2.914× | 2.564–3.260 | improvement |
| review-32585/MLX-Q8/decodeTPS | 10 | +28.657 | 1.414× | 1.409–1.419 | improvement |
| review-32585/MLX-Q8/dramMJ | 10 | -55780.500 | 3.657× | 3.600–3.812 | improvement |
| review-32585/MLX-Q8/energyMJ | 10 | -99537.915 | 1.350× | 1.331–1.391 | improvement |
| review-32585/MLX-Q8/firstMS | 10 | -6221.892 | 1.439× | 1.421–1.482 | improvement |
| review-32585/MLX-Q8/footprintMB | 10 | -5209.261 | 4.203× | 4.202–4.205 | improvement |
| review-32585/MLX-Q8/gpuMJ | 10 | -29527.780 | 1.116× | 1.097–1.149 | improvement |
| review-32585/MLX-Q8/mjPerToken | 10 | -777.640 | 1.350× | 1.331–1.391 | improvement |
| review-32585/MLX-Q8/p95GapMS | 10 | -4.251 | 1.411× | 1.405–1.418 | improvement |
| review-32585/MLX-Q8/p95MB | 10 | -5036.934 | 4.097× | 4.096–4.099 | improvement |
| review-32585/MLX-Q8/rssMB | 10 | -1417.994 | 2.104× | 2.103–2.107 | improvement |
| review-32585/MLX-Q8/sampledServerMB | 10 | -5218.871 | 4.209× | 4.208–4.211 | improvement |
| review-32585/MLX-Q8/startupWarmMS | 10 | +426.772 | 0.752× | 0.748–0.764 | regression |
| review-32585/MLX-Q8/teardownMS | 10 | -51.805 | 4.710× | 4.287–6.212 | improvement |
| review-32585/MLX-Q8/wallMS | 10 | -6760.656 | 1.437× | 1.420–1.476 | improvement |
| review-32585/MLX-VLM/cpuMJ | 10 | -10399.000 | 2.496× | 2.063–2.652 | improvement |
| review-32585/MLX-VLM/decodeTPS | 10 | +29.961 | 1.439× | 1.430–1.446 | improvement |
| review-32585/MLX-VLM/dramMJ | 10 | -30497.500 | 2.460× | 2.408–2.559 | improvement |
| review-32585/MLX-VLM/energyMJ | 10 | -35661.908 | 1.126× | 1.111–1.150 | improvement |
| review-32585/MLX-VLM/firstMS | 10 | -1512.990 | 1.107× | 1.091–1.141 | improvement |
| review-32585/MLX-VLM/footprintMB | 10 | -3410.658 | 3.097× | 3.097–3.099 | improvement |
| review-32585/MLX-VLM/gpuMJ | 10 | +5295.250 | 0.979× | 0.965–1.007 | inconclusive |
| review-32585/MLX-VLM/mjPerToken | 10 | -278.609 | 1.126× | 1.111–1.150 | improvement |
| review-32585/MLX-VLM/p95GapMS | 10 | -4.497 | 1.441× | 1.411–1.492 | improvement |
| review-32585/MLX-VLM/p95MB | 10 | -3062.031 | 2.883× | 2.882–2.884 | improvement |
| review-32585/MLX-VLM/rssMB | 10 | -1416.184 | 2.103× | 2.103–2.105 | improvement |
| review-32585/MLX-VLM/sampledServerMB | 10 | -3420.243 | 3.103× | 3.103–3.104 | improvement |
| review-32585/MLX-VLM/startupWarmMS | 10 | +463.211 | 0.732× | 0.728–0.742 | regression |
| review-32585/MLX-VLM/teardownMS | 10 | -51.979 | 4.546× | 4.420–4.759 | improvement |
| review-32585/MLX-VLM/wallMS | 10 | -2089.172 | 1.135× | 1.121–1.166 | improvement |
| review-32585/Ollama/cpuMJ | 10 | -13877.000 | 2.847× | 2.605–3.111 | improvement |
| review-32585/Ollama/decodeTPS | 10 | +28.448 | 1.409× | 1.404–1.416 | improvement |
| review-32585/Ollama/dramMJ | 10 | -12978.500 | 1.650× | 1.604–1.692 | improvement |
| review-32585/Ollama/energyMJ | 10 | -338133.495 | 2.198× | 2.141–2.284 | improvement |
| review-32585/Ollama/firstMS | 10 | -19719.564 | 2.397× | 2.357–2.451 | improvement |
| review-32585/Ollama/footprintMB | 10 | -2419.361 | 2.488× | 2.482–2.490 | improvement |
| review-32585/Ollama/gpuMJ | 10 | -312607.477 | 2.235× | 2.156–2.315 | improvement |
| review-32585/Ollama/mjPerToken | 10 | -2641.668 | 2.198× | 2.141–2.284 | improvement |
| review-32585/Ollama/p95GapMS | 10 | -4.157 | 1.407× | 1.382–1.447 | improvement |
| review-32585/Ollama/p95MB | 10 | -2341.381 | 2.440× | 2.434–2.441 | improvement |
| review-32585/Ollama/rssMB | 10 | -1091.011 | 1.850× | 1.848–1.852 | improvement |
| review-32585/Ollama/sampledServerMB | 10 | -2432.067 | 2.495× | 2.490–2.498 | improvement |
| review-32585/Ollama/startupWarmMS | 10 | +918.224 | 0.472× | 0.427–0.507 | regression |
| review-32585/Ollama/teardownMS | 10 | +3.336 | 0.775× | 0.718–0.808 | regression |
| review-32585/Ollama/wallMS | 10 | -20255.097 | 2.316× | 2.278–2.361 | improvement |
| review-32585/llama.cpp/cpuMJ | 10 | -103154.500 | 14.935× | 13.779–16.820 | improvement |
| review-32585/llama.cpp/decodeTPS | 10 | +30.658 | 1.453× | 1.447–1.461 | improvement |
| review-32585/llama.cpp/dramMJ | 10 | -19213.000 | 1.932× | 1.880–1.991 | improvement |
| review-32585/llama.cpp/energyMJ | 10 | -160966.308 | 1.577× | 1.534–1.623 | improvement |
| review-32585/llama.cpp/firstMS | 10 | -4302.365 | 1.309× | 1.277–1.327 | improvement |
| review-32585/llama.cpp/footprintMB | 10 | +979.763 | 0.398× | 0.396–0.398 | regression |
| review-32585/llama.cpp/gpuMJ | 10 | -38899.308 | 1.155× | 1.129–1.179 | improvement |
| review-32585/llama.cpp/mjPerToken | 10 | -1257.549 | 1.577× | 1.534–1.623 | improvement |
| review-32585/llama.cpp/p95GapMS | 10 | -4.623 | 1.449× | 1.428–1.467 | improvement |
| review-32585/llama.cpp/p95MB | 10 | +980.066 | 0.397× | 0.396–0.398 | regression |
| review-32585/llama.cpp/rssMB | 10 | -755.868 | 1.589× | 1.585–1.597 | improvement |
| review-32585/llama.cpp/sampledServerMB | 10 | +979.894 | 0.397× | 0.396–0.398 | regression |
| review-32585/llama.cpp/startupWarmMS | 10 | +1007.149 | 0.426× | 0.383–0.511 | regression |
| review-32585/llama.cpp/teardownMS | 10 | -14.775 | 1.984× | 1.799–2.149 | improvement |
| review-32585/llama.cpp/wallMS | 10 | -4879.101 | 1.321× | 1.293–1.339 | improvement |
| review-4096/MLX-Q8/cpuMJ | 10 | -5249.500 | 6.198× | 4.289–7.079 | improvement |
| review-4096/MLX-Q8/decodeTPS | 10 | +5.299 | 1.048× | 1.043–1.050 | improvement |
| review-4096/MLX-Q8/dramMJ | 10 | -4217.000 | 1.661× | 1.651–1.684 | improvement |
| review-4096/MLX-Q8/energyMJ | 10 | -15028.858 | 1.369× | 1.341–1.408 | improvement |
| review-4096/MLX-Q8/firstMS | 10 | -701.440 | 1.598× | 1.588–1.611 | improvement |
| review-4096/MLX-Q8/footprintMB | 10 | -2698.651 | 2.664× | 2.663–2.666 | improvement |
| review-4096/MLX-Q8/gpuMJ | 10 | -5198.739 | 1.160× | 1.140–1.186 | improvement |
| review-4096/MLX-Q8/mjPerToken | 10 | -117.413 | 1.369× | 1.341–1.408 | improvement |
| review-4096/MLX-Q8/p95GapMS | 10 | -0.396 | 1.046× | 1.035–1.058 | improvement |
| review-4096/MLX-Q8/p95MB | 10 | -2677.696 | 2.653× | 2.651–2.654 | improvement |
| review-4096/MLX-Q8/rssMB | 10 | -1409.409 | 2.099× | 2.093–2.102 | improvement |
| review-4096/MLX-Q8/sampledServerMB | 10 | -2687.838 | 2.659× | 2.658–2.661 | improvement |
| review-4096/MLX-Q8/startupWarmMS | 10 | +425.765 | 0.752× | 0.741–0.758 | regression |
| review-4096/MLX-Q8/teardownMS | 10 | -46.775 | 4.087× | 3.889–4.456 | improvement |
| review-4096/MLX-Q8/wallMS | 10 | -747.432 | 1.330× | 1.325–1.340 | improvement |
| review-4096/MLX-VLM/cpuMJ | 10 | -4732.000 | 5.752× | 3.701–6.710 | improvement |
| review-4096/MLX-VLM/decodeTPS | 10 | +31.867 | 1.378× | 1.368–1.386 | improvement |
| review-4096/MLX-VLM/dramMJ | 10 | -5485.500 | 1.864× | 1.855–1.893 | improvement |
| review-4096/MLX-VLM/energyMJ | 10 | -12752.709 | 1.321× | 1.291–1.369 | improvement |
| review-4096/MLX-VLM/firstMS | 10 | -554.513 | 1.473× | 1.470–1.484 | improvement |
| review-4096/MLX-VLM/footprintMB | 10 | -2305.885 | 2.422× | 2.420–2.422 | improvement |
| review-4096/MLX-VLM/gpuMJ | 10 | -2531.171 | 1.078× | 1.066–1.101 | improvement |
| review-4096/MLX-VLM/mjPerToken | 10 | -99.631 | 1.321× | 1.291–1.369 | improvement |
| review-4096/MLX-VLM/p95GapMS | 10 | -3.255 | 1.376× | 1.355–1.414 | improvement |
| review-4096/MLX-VLM/p95MB | 10 | -2298.390 | 2.419× | 2.416–2.419 | improvement |
| review-4096/MLX-VLM/rssMB | 10 | -1411.924 | 2.101× | 2.099–2.102 | improvement |
| review-4096/MLX-VLM/sampledServerMB | 10 | -2316.593 | 2.430× | 2.428–2.430 | improvement |
| review-4096/MLX-VLM/startupWarmMS | 10 | +459.500 | 0.733× | 0.726–0.738 | regression |
| review-4096/MLX-VLM/teardownMS | 10 | -49.165 | 4.331× | 4.076–4.563 | improvement |
| review-4096/MLX-VLM/wallMS | 10 | -966.069 | 1.426× | 1.422–1.439 | improvement |
| review-4096/Ollama/cpuMJ | 10 | -3622.000 | 4.516× | 3.703–5.177 | improvement |
| review-4096/Ollama/decodeTPS | 10 | +30.262 | 1.351× | 1.347–1.362 | improvement |
| review-4096/Ollama/dramMJ | 10 | -3154.500 | 1.496× | 1.491–1.520 | improvement |
| review-4096/Ollama/energyMJ | 10 | -37750.369 | 1.938× | 1.924–1.984 | improvement |
| review-4096/Ollama/firstMS | 10 | -2245.340 | 2.916× | 2.895–2.935 | improvement |
| review-4096/Ollama/footprintMB | 10 | -1902.765 | 2.174× | 2.168–2.183 | improvement |
| review-4096/Ollama/gpuMJ | 10 | -30935.462 | 1.944× | 1.939–1.946 | improvement |
| review-4096/Ollama/mjPerToken | 10 | -294.925 | 1.938× | 1.924–1.984 | improvement |
| review-4096/Ollama/p95GapMS | 10 | -2.970 | 1.342× | 1.338–1.365 | improvement |
| review-4096/Ollama/p95MB | 10 | -1903.822 | 2.175× | 2.170–2.184 | improvement |
| review-4096/Ollama/rssMB | 10 | -1090.806 | 1.851× | 1.849–1.854 | improvement |
| review-4096/Ollama/sampledServerMB | 10 | -1915.996 | 2.183× | 2.177–2.192 | improvement |
| review-4096/Ollama/startupWarmMS | 10 | +986.746 | 0.426× | 0.420–0.446 | regression |
| review-4096/Ollama/teardownMS | 10 | +4.529 | 0.711× | 0.678–0.763 | regression |
| review-4096/Ollama/wallMS | 10 | -2631.277 | 2.159× | 2.150–2.172 | improvement |
| review-4096/llama.cpp/cpuMJ | 10 | -15832.000 | 15.703× | 11.554–18.810 | improvement |
| review-4096/llama.cpp/decodeTPS | 10 | +33.022 | 1.398× | 1.382–1.408 | improvement |
| review-4096/llama.cpp/dramMJ | 10 | -3717.500 | 1.591× | 1.565–1.611 | improvement |
| review-4096/llama.cpp/energyMJ | 10 | -26210.675 | 1.659× | 1.610–1.706 | improvement |
| review-4096/llama.cpp/firstMS | 10 | -445.807 | 1.381× | 1.374–1.387 | improvement |
| review-4096/llama.cpp/footprintMB | 10 | +1039.056 | 0.359× | 0.359–0.360 | regression |
| review-4096/llama.cpp/gpuMJ | 10 | -6852.299 | 1.213× | 1.192–1.240 | improvement |
| review-4096/llama.cpp/mjPerToken | 10 | -204.771 | 1.659× | 1.610–1.706 | improvement |
| review-4096/llama.cpp/p95GapMS | 10 | -3.547 | 1.408× | 1.381–1.426 | improvement |
| review-4096/llama.cpp/p95MB | 10 | +1038.000 | 0.359× | 0.359–0.360 | regression |
| review-4096/llama.cpp/rssMB | 10 | -706.748 | 1.551× | 1.551–1.552 | improvement |
| review-4096/llama.cpp/sampledServerMB | 10 | +1037.991 | 0.359× | 0.359–0.360 | regression |
| review-4096/llama.cpp/startupWarmMS | 10 | +1160.162 | 0.325× | 0.315–0.373 | regression |
| review-4096/llama.cpp/teardownMS | 10 | -8.994 | 1.605× | 1.528–1.748 | improvement |
| review-4096/llama.cpp/wallMS | 10 | -886.358 | 1.391× | 1.381–1.395 | improvement |
| review-512/MLX-Q8/cpuMJ | 20 | -4216.000 | 7.524× | 6.417–7.738 | improvement |
| review-512/MLX-Q8/decodeTPS | 20 | +4.698 | 1.041× | 1.039–1.045 | improvement |
| review-512/MLX-Q8/dramMJ | 20 | -446.000 | 1.089× | 1.086–1.096 | improvement |
| review-512/MLX-Q8/energyMJ | 20 | -4270.871 | 1.225× | 1.220–1.232 | improvement |
| review-512/MLX-Q8/firstMS | 20 | -87.062 | 1.629× | 1.626–1.631 | improvement |
| review-512/MLX-Q8/footprintMB | 20 | -2698.438 | 2.666× | 2.666–2.668 | improvement |
| review-512/MLX-Q8/gpuMJ | 20 | +387.422 | 0.971× | 0.968–0.973 | inconclusive |
| review-512/MLX-Q8/mjPerToken | 20 | -33.366 | 1.225× | 1.220–1.232 | improvement |
| review-512/MLX-Q8/p95GapMS | 20 | -0.349 | 1.041× | 1.037–1.045 | improvement |
| review-512/MLX-Q8/p95MB | 20 | -1923.728 | 2.188× | 2.187–2.188 | improvement |
| review-512/MLX-Q8/rssMB | 20 | -1408.975 | 2.099× | 2.099–2.102 | improvement |
| review-512/MLX-Q8/sampledServerMB | 20 | -1937.213 | 2.196× | 2.196–2.198 | improvement |
| review-512/MLX-Q8/startupWarmMS | 20 | +422.467 | 0.753× | 0.746–0.757 | regression |
| review-512/MLX-Q8/teardownMS | 20 | -47.515 | 4.124× | 3.940–4.260 | improvement |
| review-512/MLX-Q8/wallMS | 20 | -131.706 | 1.109× | 1.107–1.112 | improvement |
| review-512/MLX-VLM/cpuMJ | 20 | -4068.000 | 7.310× | 6.530–7.717 | improvement |
| review-512/MLX-VLM/decodeTPS | 20 | +31.989 | 1.370× | 1.365–1.375 | improvement |
| review-512/MLX-VLM/dramMJ | 20 | -2282.000 | 1.458× | 1.450–1.466 | improvement |
| review-512/MLX-VLM/energyMJ | 20 | -5668.604 | 1.297× | 1.291–1.327 | improvement |
| review-512/MLX-VLM/firstMS | 20 | -85.449 | 1.616× | 1.614–1.619 | improvement |
| review-512/MLX-VLM/footprintMB | 20 | -1763.452 | 2.089× | 2.088–2.090 | improvement |
| review-512/MLX-VLM/gpuMJ | 20 | +720.719 | 0.946× | 0.942–0.950 | regression |
| review-512/MLX-VLM/mjPerToken | 20 | -44.286 | 1.297× | 1.291–1.327 | improvement |
| review-512/MLX-VLM/p95GapMS | 20 | -3.151 | 1.369× | 1.362–1.382 | improvement |
| review-512/MLX-VLM/p95MB | 20 | -1754.056 | 2.083× | 2.082–2.084 | improvement |
| review-512/MLX-VLM/rssMB | 20 | -1409.516 | 2.100× | 2.099–2.101 | improvement |
| review-512/MLX-VLM/sampledServerMB | 20 | -1773.037 | 2.095× | 2.093–2.096 | improvement |
| review-512/MLX-VLM/startupWarmMS | 20 | +464.630 | 0.729× | 0.727–0.731 | regression |
| review-512/MLX-VLM/teardownMS | 20 | -49.524 | 4.261× | 4.067–4.419 | improvement |
| review-512/MLX-VLM/wallMS | 20 | -481.697 | 1.399× | 1.394–1.403 | improvement |
| review-512/Ollama/cpuMJ | 20 | -2497.500 | 4.822× | 4.196–4.920 | improvement |
| review-512/Ollama/decodeTPS | 20 | +30.246 | 1.344× | 1.340–1.346 | improvement |
| review-512/Ollama/dramMJ | 20 | -2135.500 | 1.428× | 1.420–1.436 | improvement |
| review-512/Ollama/energyMJ | 20 | -6148.436 | 1.324× | 1.316–1.326 | improvement |
| review-512/Ollama/firstMS | 20 | -287.714 | 3.073× | 3.062–3.080 | improvement |
| review-512/Ollama/footprintMB | 20 | -1460.913 | 1.902× | 1.901–1.912 | improvement |
| review-512/Ollama/gpuMJ | 20 | -1537.658 | 1.115× | 1.111–1.118 | improvement |
| review-512/Ollama/mjPerToken | 20 | -48.035 | 1.324× | 1.316–1.326 | improvement |
| review-512/Ollama/p95GapMS | 20 | -2.855 | 1.337× | 1.328–1.341 | improvement |
| review-512/Ollama/p95MB | 20 | -1460.930 | 1.902× | 1.901–1.912 | improvement |
| review-512/Ollama/rssMB | 20 | -1092.608 | 1.853× | 1.849–1.854 | improvement |
| review-512/Ollama/sampledServerMB | 20 | -1473.382 | 1.910× | 1.908–1.919 | improvement |
| review-512/Ollama/startupWarmMS | 20 | +988.371 | 0.424× | 0.421–0.430 | regression |
| review-512/Ollama/teardownMS | 20 | +4.582 | 0.717× | 0.677–0.755 | regression |
| review-512/Ollama/wallMS | 20 | -656.059 | 1.540× | 1.538–1.545 | improvement |
| review-512/llama.cpp/cpuMJ | 20 | -3919.500 | 6.975× | 5.643–7.272 | improvement |
| review-512/llama.cpp/decodeTPS | 20 | +33.395 | 1.395× | 1.386–1.399 | improvement |
| review-512/llama.cpp/dramMJ | 20 | -2236.500 | 1.448× | 1.440–1.457 | improvement |
| review-512/llama.cpp/energyMJ | 20 | -8343.212 | 1.438× | 1.423–1.451 | improvement |
| review-512/llama.cpp/firstMS | 20 | -70.840 | 1.511× | 1.509–1.513 | improvement |
| review-512/llama.cpp/footprintMB | 20 | +1050.165 | 0.352× | 0.352–0.352 | regression |
| review-512/llama.cpp/gpuMJ | 20 | -2302.728 | 1.172× | 1.166–1.175 | improvement |
| review-512/llama.cpp/mjPerToken | 20 | -65.181 | 1.438× | 1.423–1.451 | improvement |
| review-512/llama.cpp/p95GapMS | 20 | -3.408 | 1.398× | 1.391–1.407 | improvement |
| review-512/llama.cpp/p95MB | 20 | +1050.132 | 0.352× | 0.352–0.352 | regression |
| review-512/llama.cpp/rssMB | 20 | -693.862 | 1.541× | 1.541–1.542 | improvement |
| review-512/llama.cpp/sampledServerMB | 20 | +1050.165 | 0.352× | 0.352–0.352 | regression |
| review-512/llama.cpp/startupWarmMS | 20 | +1113.226 | 0.349× | 0.325–0.374 | regression |
| review-512/llama.cpp/teardownMS | 20 | -11.119 | 1.691× | 1.614–1.815 | improvement |
| review-512/llama.cpp/wallMS | 20 | -494.833 | 1.408× | 1.400–1.412 | improvement |
| review-8192/MLX-Q8/cpuMJ | 10 | -6224.000 | 5.304× | 4.080–5.544 | improvement |
| review-8192/MLX-Q8/decodeTPS | 10 | +6.699 | 1.064× | 1.061–1.072 | improvement |
| review-8192/MLX-Q8/dramMJ | 10 | -8883.500 | 2.115× | 2.069–2.130 | improvement |
| review-8192/MLX-Q8/energyMJ | 10 | -25530.484 | 1.381× | 1.372–1.400 | improvement |
| review-8192/MLX-Q8/firstMS | 10 | -1394.023 | 1.556× | 1.540–1.566 | improvement |
| review-8192/MLX-Q8/footprintMB | 10 | -3011.528 | 2.854× | 2.853–2.855 | improvement |
| review-8192/MLX-Q8/gpuMJ | 10 | -10277.634 | 1.180× | 1.171–1.204 | improvement |
| review-8192/MLX-Q8/mjPerToken | 10 | -199.457 | 1.381× | 1.372–1.400 | improvement |
| review-8192/MLX-Q8/p95GapMS | 10 | -0.577 | 1.064× | 1.050–1.090 | improvement |
| review-8192/MLX-Q8/p95MB | 10 | -3002.091 | 2.848× | 2.847–2.849 | improvement |
| review-8192/MLX-Q8/rssMB | 10 | -1410.351 | 2.100× | 2.100–2.102 | improvement |
| review-8192/MLX-Q8/sampledServerMB | 10 | -3021.186 | 2.860× | 2.859–2.861 | improvement |
| review-8192/MLX-Q8/startupWarmMS | 10 | +421.031 | 0.756× | 0.748–0.762 | regression |
| review-8192/MLX-Q8/teardownMS | 10 | -47.400 | 4.263× | 4.072–4.386 | improvement |
| review-8192/MLX-Q8/wallMS | 10 | -1469.326 | 1.403× | 1.387–1.412 | improvement |
| review-8192/MLX-VLM/cpuMJ | 10 | -6291.000 | 4.876× | 4.006–5.398 | improvement |
| review-8192/MLX-VLM/decodeTPS | 10 | +30.743 | 1.377× | 1.375–1.387 | improvement |
| review-8192/MLX-VLM/dramMJ | 10 | -8902.500 | 2.119× | 2.090–2.139 | improvement |
| review-8192/MLX-VLM/energyMJ | 10 | -19828.593 | 1.299× | 1.281–1.306 | improvement |
| review-8192/MLX-VLM/firstMS | 10 | -1005.996 | 1.401× | 1.388–1.406 | improvement |
| review-8192/MLX-VLM/footprintMB | 10 | -2402.420 | 2.479× | 2.478–2.481 | improvement |
| review-8192/MLX-VLM/gpuMJ | 10 | -4625.014 | 1.080× | 1.069–1.089 | improvement |
| review-8192/MLX-VLM/mjPerToken | 10 | -154.911 | 1.299× | 1.281–1.306 | improvement |
| review-8192/MLX-VLM/p95GapMS | 10 | -3.389 | 1.380× | 1.370–1.388 | improvement |
| review-8192/MLX-VLM/p95MB | 10 | -2370.381 | 2.459× | 2.458–2.460 | improvement |
| review-8192/MLX-VLM/rssMB | 10 | -1410.515 | 2.100× | 2.100–2.103 | improvement |
| review-8192/MLX-VLM/sampledServerMB | 10 | -2412.070 | 2.485× | 2.484–2.487 | improvement |
| review-8192/MLX-VLM/startupWarmMS | 10 | +457.985 | 0.736× | 0.725–0.739 | regression |
| review-8192/MLX-VLM/teardownMS | 10 | -50.495 | 4.460× | 4.226–4.559 | improvement |
| review-8192/MLX-VLM/wallMS | 10 | -1431.648 | 1.393× | 1.380–1.400 | improvement |
| review-8192/Ollama/cpuMJ | 10 | -5254.000 | 4.432× | 3.454–4.665 | improvement |
| review-8192/Ollama/decodeTPS | 10 | +29.289 | 1.352× | 1.344–1.358 | improvement |
| review-8192/Ollama/dramMJ | 10 | -4339.500 | 1.542× | 1.508–1.571 | improvement |
| review-8192/Ollama/energyMJ | 10 | -75266.137 | 2.125× | 2.069–2.150 | improvement |
| review-8192/Ollama/firstMS | 10 | -4540.623 | 2.807× | 2.782–2.822 | improvement |
| review-8192/Ollama/footprintMB | 10 | -2016.691 | 2.241× | 2.235–2.243 | improvement |
| review-8192/Ollama/gpuMJ | 10 | -65495.137 | 2.141× | 2.093–2.168 | improvement |
| review-8192/Ollama/mjPerToken | 10 | -588.017 | 2.125× | 2.069–2.150 | improvement |
| review-8192/Ollama/p95GapMS | 10 | -3.024 | 1.338× | 1.325–1.348 | improvement |
| review-8192/Ollama/p95MB | 10 | -2002.306 | 2.232× | 2.227–2.236 | improvement |
| review-8192/Ollama/rssMB | 10 | -1093.067 | 1.853× | 1.846–1.856 | improvement |
| review-8192/Ollama/sampledServerMB | 10 | -2029.357 | 2.249× | 2.243–2.251 | improvement |
| review-8192/Ollama/startupWarmMS | 10 | +975.342 | 0.432× | 0.423–0.479 | regression |
| review-8192/Ollama/teardownMS | 10 | +3.525 | 0.757× | 0.708–0.805 | regression |
| review-8192/Ollama/wallMS | 10 | -4935.796 | 2.353× | 2.335–2.369 | improvement |
| review-8192/llama.cpp/cpuMJ | 10 | -26377.500 | 18.275× | 14.328–19.394 | improvement |
| review-8192/llama.cpp/decodeTPS | 10 | +31.661 | 1.394× | 1.380–1.411 | improvement |
| review-8192/llama.cpp/dramMJ | 10 | -5610.500 | 1.698× | 1.668–1.739 | improvement |
| review-8192/llama.cpp/energyMJ | 10 | -42259.434 | 1.631× | 1.604–1.658 | improvement |
| review-8192/llama.cpp/firstMS | 10 | -924.204 | 1.367× | 1.344–1.392 | improvement |
| review-8192/llama.cpp/footprintMB | 10 | +1033.600 | 0.364× | 0.364–0.364 | regression |
| review-8192/llama.cpp/gpuMJ | 10 | -10037.210 | 1.176× | 1.157–1.192 | improvement |
| review-8192/llama.cpp/mjPerToken | 10 | -330.152 | 1.631× | 1.604–1.658 | improvement |
| review-8192/llama.cpp/p95GapMS | 10 | -3.653 | 1.406× | 1.385–1.416 | improvement |
| review-8192/llama.cpp/p95MB | 10 | +1033.674 | 0.364× | 0.364–0.364 | regression |
| review-8192/llama.cpp/rssMB | 10 | -714.457 | 1.557× | 1.557–1.558 | improvement |
| review-8192/llama.cpp/sampledServerMB | 10 | +1033.625 | 0.364× | 0.364–0.364 | regression |
| review-8192/llama.cpp/startupWarmMS | 10 | +1159.255 | 0.323× | 0.319–0.331 | regression |
| review-8192/llama.cpp/teardownMS | 10 | -10.757 | 1.743× | 1.546–1.840 | improvement |
| review-8192/llama.cpp/wallMS | 10 | -1360.607 | 1.370× | 1.361–1.393 | improvement |
| screen-highlight/MLX-Q8/cpuMJ | 10 | -611.500 | 1.694× | 1.173–1.749 | improvement |
| screen-highlight/MLX-Q8/dramMJ | 10 | -2084.000 | 2.174× | 2.139–2.200 | improvement |
| screen-highlight/MLX-Q8/energyMJ | 10 | -3018.049 | 1.134× | 1.125–1.142 | improvement |
| screen-highlight/MLX-Q8/footprintMB | 10 | -3525.158 | 3.198× | 3.187–3.205 | improvement |
| screen-highlight/MLX-Q8/gpuMJ | 10 | -367.260 | 1.019× | 1.014–1.024 | equivalent |
| screen-highlight/MLX-Q8/p95MB | 10 | -3568.789 | 3.297× | 3.296–3.298 | improvement |
| screen-highlight/MLX-Q8/rssMB | 10 | -1793.065 | 2.581× | 2.543–2.599 | improvement |
| screen-highlight/MLX-Q8/sampledServerMB | 10 | -3584.542 | 3.307× | 3.287–3.310 | improvement |
| screen-highlight/MLX-Q8/startupWarmMS | 10 | -673.604 | 2.082× | 2.059–2.099 | improvement |
| screen-highlight/MLX-Q8/successfulWallMS | 10 | -219.919 | 1.184× | 1.179–1.199 | improvement |
| screen-highlight/MLX-Q8/teardownMS | 10 | -53.593 | 5.474× | 5.258–6.075 | improvement |
| screen-highlight/MLX-Q8/wallMS | 10 | -219.919 | 1.184× | 1.179–1.199 | improvement |
| screen-highlight/MLX-VLM/cpuMJ | 10 | -555.000 | 1.627× | 1.139–1.692 | improvement |
| screen-highlight/MLX-VLM/dramMJ | 10 | -1961.500 | 2.101× | 2.063–2.122 | improvement |
| screen-highlight/MLX-VLM/energyMJ | 10 | -2422.471 | 1.107× | 1.075–1.124 | improvement |
| screen-highlight/MLX-VLM/footprintMB | 10 | -3251.160 | 3.028× | 3.016–3.032 | improvement |
| screen-highlight/MLX-VLM/gpuMJ | 10 | +119.476 | 0.994× | 0.991–1.005 | equivalent |
| screen-highlight/MLX-VLM/p95MB | 10 | -3291.555 | 3.119× | 3.118–3.121 | improvement |
| screen-highlight/MLX-VLM/rssMB | 10 | -1783.538 | 2.573× | 2.548–2.597 | improvement |
| screen-highlight/MLX-VLM/sampledServerMB | 10 | -3309.160 | 3.130× | 3.111–3.132 | improvement |
| screen-highlight/MLX-VLM/startupWarmMS | 10 | -632.100 | 2.019× | 1.990–2.048 | improvement |
| screen-highlight/MLX-VLM/successfulWallMS | 10 | -192.140 | 1.161× | 1.152–1.165 | improvement |
| screen-highlight/MLX-VLM/teardownMS | 10 | -56.210 | 5.842× | 5.612–6.281 | improvement |
| screen-highlight/MLX-VLM/wallMS | 10 | -192.140 | 1.161× | 1.152–1.165 | improvement |
| screen-highlight/Ollama/cpuMJ | 10 | -1351.000 | 2.482× | 1.824–2.926 | improvement |
| screen-highlight/Ollama/dramMJ | 10 | -1333.500 | 1.741× | 1.718–1.779 | improvement |
| screen-highlight/Ollama/energyMJ | 10 | -31947.125 | 2.415× | 2.320–2.451 | improvement |
| screen-highlight/Ollama/footprintMB | 10 | -2882.840 | 2.797× | 2.786–2.805 | improvement |
| screen-highlight/Ollama/gpuMJ | 10 | -29374.506 | 2.481× | 2.456–2.487 | improvement |
| screen-highlight/Ollama/p95MB | 10 | -2932.926 | 2.888× | 2.885–2.892 | improvement |
| screen-highlight/Ollama/rssMB | 10 | -1371.095 | 2.206× | 2.185–2.221 | improvement |
| screen-highlight/Ollama/sampledServerMB | 10 | -2942.421 | 2.892× | 2.876–2.897 | improvement |
| screen-highlight/Ollama/startupWarmMS | 10 | -173.657 | 1.281× | 1.210–1.356 | improvement |
| screen-highlight/Ollama/successfulWallMS | 10 | -1932.393 | 2.615× | 2.604–2.620 | improvement |
| screen-highlight/Ollama/teardownMS | 10 | +0.462 | 0.961× | 0.928–1.039 | inconclusive |
| screen-highlight/Ollama/wallMS | 10 | -1932.393 | 2.615× | 2.604–2.620 | improvement |
| screen-highlight/llama.cpp/cpuMJ | 10 | -7365.500 | 8.868× | 6.567–9.776 | improvement |
| screen-highlight/llama.cpp/dramMJ | 10 | -2208.000 | 2.229× | 2.211–2.269 | improvement |
| screen-highlight/llama.cpp/energyMJ | 10 | -24684.447 | 2.085× | 2.053–2.127 | improvement |
| screen-highlight/llama.cpp/footprintMB | 10 | +207.740 | 0.870× | 0.867–0.872 | regression |
| screen-highlight/llama.cpp/gpuMJ | 10 | -15059.447 | 1.756× | 1.744–1.778 | improvement |
| screen-highlight/llama.cpp/p95MB | 10 | +158.104 | 0.898× | 0.898–0.898 | regression |
| screen-highlight/llama.cpp/rssMB | 10 | -1667.236 | 2.470× | 2.440–2.488 | improvement |
| screen-highlight/llama.cpp/sampledServerMB | 10 | +158.252 | 0.898× | 0.893–0.899 | regression |
| screen-highlight/llama.cpp/startupWarmMS | 10 | -188.480 | 1.303× | 1.108–1.511 | improvement |
| screen-highlight/llama.cpp/successfulWallMS | 10 | -821.185 | 1.687× | 1.678–1.693 | improvement |
| screen-highlight/llama.cpp/teardownMS | 10 | -18.577 | 2.574× | 2.445–2.692 | improvement |
| screen-highlight/llama.cpp/wallMS | 10 | -821.185 | 1.687× | 1.678–1.693 | improvement |
| shapes1024/MLX-Q8/cpuMJ | 10 | -663.000 | 2.201× | 2.142–2.332 | improvement |
| shapes1024/MLX-Q8/dramMJ | 10 | -612.000 | 1.428× | 1.420–1.444 | improvement |
| shapes1024/MLX-Q8/energyMJ | 10 | -1735.015 | 1.143× | 1.140–1.152 | improvement |
| shapes1024/MLX-Q8/footprintMB | 10 | -3493.742 | 3.569× | 3.568–3.570 | improvement |
| shapes1024/MLX-Q8/gpuMJ | 10 | -443.266 | 1.045× | 1.041–1.047 | improvement |
| shapes1024/MLX-Q8/p95MB | 10 | -3498.993 | 3.583× | 3.582–3.584 | improvement |
| shapes1024/MLX-Q8/rssMB | 10 | -1665.335 | 2.563× | 2.520–2.570 | improvement |
| shapes1024/MLX-Q8/sampledServerMB | 10 | -3508.496 | 3.590× | 3.589–3.591 | improvement |
| shapes1024/MLX-Q8/startupWarmMS | 10 | -667.832 | 2.071× | 2.061–2.089 | improvement |
| shapes1024/MLX-Q8/successfulWallMS | 10 | -83.335 | 1.122× | 1.116–1.126 | improvement |
| shapes1024/MLX-Q8/teardownMS | 10 | -50.783 | 5.365× | 5.151–5.639 | improvement |
| shapes1024/MLX-Q8/wallMS | 10 | -83.335 | 1.122× | 1.116–1.126 | improvement |
| shapes1024/MLX-VLM/cpuMJ | 10 | -619.500 | 2.124× | 2.088–2.178 | improvement |
| shapes1024/MLX-VLM/dramMJ | 10 | -737.000 | 1.520× | 1.514–1.532 | improvement |
| shapes1024/MLX-VLM/energyMJ | 10 | -1536.045 | 1.129× | 1.123–1.134 | improvement |
| shapes1024/MLX-VLM/footprintMB | 10 | -3342.591 | 3.458× | 3.457–3.459 | improvement |
| shapes1024/MLX-VLM/gpuMJ | 10 | -169.194 | 1.017× | 1.015–1.020 | equivalent |
| shapes1024/MLX-VLM/p95MB | 10 | -3347.842 | 3.471× | 3.470–3.473 | improvement |
| shapes1024/MLX-VLM/rssMB | 10 | -1672.061 | 2.569× | 2.519–2.573 | improvement |
| shapes1024/MLX-VLM/sampledServerMB | 10 | -3356.239 | 3.477× | 3.477–3.480 | improvement |
| shapes1024/MLX-VLM/startupWarmMS | 10 | -623.105 | 2.005× | 1.986–2.021 | improvement |
| shapes1024/MLX-VLM/successfulWallMS | 10 | -99.374 | 1.145× | 1.139–1.147 | improvement |
| shapes1024/MLX-VLM/teardownMS | 10 | -51.887 | 5.400× | 5.265–5.744 | improvement |
| shapes1024/MLX-VLM/wallMS | 10 | -99.374 | 1.145× | 1.139–1.147 | improvement |
| shapes1024/Ollama/cpuMJ | 10 | -750.000 | 2.343× | 2.319–2.448 | improvement |
| shapes1024/Ollama/dramMJ | 10 | -362.500 | 1.256× | 1.254–1.277 | improvement |
| shapes1024/Ollama/energyMJ | 10 | -17468.687 | 2.457× | 2.451–2.461 | improvement |
| shapes1024/Ollama/footprintMB | 10 | -2850.178 | 3.096× | 3.092–3.102 | improvement |
| shapes1024/Ollama/gpuMJ | 10 | -16358.004 | 2.629× | 2.626–2.635 | improvement |
| shapes1024/Ollama/p95MB | 10 | -2855.438 | 3.108× | 3.104–3.114 | improvement |
| shapes1024/Ollama/rssMB | 10 | -1352.958 | 2.269× | 2.236–2.276 | improvement |
| shapes1024/Ollama/sampledServerMB | 10 | -2867.906 | 3.117× | 3.113–3.121 | improvement |
| shapes1024/Ollama/startupWarmMS | 10 | -105.852 | 1.170× | 1.160–1.184 | improvement |
| shapes1024/Ollama/successfulWallMS | 10 | -871.639 | 2.270× | 2.255–2.285 | improvement |
| shapes1024/Ollama/teardownMS | 10 | +0.421 | 0.965× | 0.902–1.027 | inconclusive |
| shapes1024/Ollama/wallMS | 10 | -871.639 | 2.270× | 2.255–2.285 | improvement |
| shapes1024/llama.cpp/cpuMJ | 10 | -3057.000 | 6.568× | 6.259–7.951 | improvement |
| shapes1024/llama.cpp/dramMJ | 10 | -767.500 | 1.546× | 1.530–1.562 | improvement |
| shapes1024/llama.cpp/energyMJ | 10 | -7319.987 | 1.611× | 1.600–1.674 | improvement |
| shapes1024/llama.cpp/footprintMB | 10 | +9.387 | 0.993× | 0.993–0.993 | equivalent |
| shapes1024/llama.cpp/gpuMJ | 10 | -3486.946 | 1.349× | 1.344–1.354 | improvement |
| shapes1024/llama.cpp/p95MB | 10 | +4.160 | 0.997× | 0.997–0.997 | equivalent |
| shapes1024/llama.cpp/rssMB | 10 | -1691.206 | 2.587× | 2.534–2.588 | improvement |
| shapes1024/llama.cpp/sampledServerMB | 10 | +4.152 | 0.997× | 0.996–0.997 | equivalent |
| shapes1024/llama.cpp/startupWarmMS | 10 | -87.618 | 1.141× | 1.098–1.443 | improvement |
| shapes1024/llama.cpp/successfulWallMS | 10 | -222.623 | 1.326× | 1.315–1.332 | improvement |
| shapes1024/llama.cpp/teardownMS | 10 | -19.332 | 2.576× | 2.369–2.731 | improvement |
| shapes1024/llama.cpp/wallMS | 10 | -222.623 | 1.326× | 1.315–1.332 | improvement |
| spoken-jpeg/MLX-Q8/cpuMJ | 10 | -185.000 | 1.129× | 0.712–1.523 | inconclusive |
| spoken-jpeg/MLX-Q8/dramMJ | 10 | -2074.500 | 2.124× | 2.094–2.142 | improvement |
| spoken-jpeg/MLX-Q8/energyMJ | 10 | -2573.923 | 1.108× | 1.069–1.131 | improvement |
| spoken-jpeg/MLX-Q8/footprintMB | 10 | -3528.418 | 3.132× | 3.127–3.141 | improvement |
| spoken-jpeg/MLX-Q8/gpuMJ | 10 | -277.551 | 1.014× | 1.012–1.015 | equivalent |
| spoken-jpeg/MLX-Q8/p95MB | 10 | -3577.423 | 3.240× | 3.238–3.241 | improvement |
| spoken-jpeg/MLX-Q8/rssMB | 10 | -1528.390 | 2.094× | 2.062–2.119 | improvement |
| spoken-jpeg/MLX-Q8/sampledServerMB | 10 | -3593.226 | 3.250× | 3.238–3.252 | improvement |
| spoken-jpeg/MLX-Q8/startupWarmMS | 10 | -657.205 | 2.055× | 2.043–2.075 | improvement |
| spoken-jpeg/MLX-Q8/successfulWallMS | 10 | -194.069 | 1.153× | 1.144–1.154 | improvement |
| spoken-jpeg/MLX-Q8/teardownMS | 10 | -52.355 | 5.022× | 4.834–5.311 | improvement |
| spoken-jpeg/MLX-Q8/wallMS | 10 | -194.069 | 1.153× | 1.144–1.154 | improvement |
| spoken-jpeg/MLX-VLM/cpuMJ | 10 | -142.000 | 1.101× | 0.705–1.490 | inconclusive |
| spoken-jpeg/MLX-VLM/dramMJ | 10 | -1977.500 | 2.053× | 2.025–2.086 | improvement |
| spoken-jpeg/MLX-VLM/energyMJ | 10 | -1979.278 | 1.083× | 1.046–1.111 | improvement |
| spoken-jpeg/MLX-VLM/footprintMB | 10 | -3253.364 | 2.966× | 2.960–2.974 | improvement |
| spoken-jpeg/MLX-VLM/gpuMJ | 10 | +152.381 | 0.993× | 0.990–0.995 | equivalent |
| spoken-jpeg/MLX-VLM/p95MB | 10 | -3302.884 | 3.068× | 3.066–3.069 | improvement |
| spoken-jpeg/MLX-VLM/rssMB | 10 | -1536.909 | 2.100× | 2.061–2.119 | improvement |
| spoken-jpeg/MLX-VLM/sampledServerMB | 10 | -3317.557 | 3.077× | 3.065–3.079 | improvement |
| spoken-jpeg/MLX-VLM/startupWarmMS | 10 | -634.926 | 2.020× | 2.004–2.029 | improvement |
| spoken-jpeg/MLX-VLM/successfulWallMS | 10 | -163.075 | 1.128× | 1.124–1.131 | improvement |
| spoken-jpeg/MLX-VLM/teardownMS | 10 | -56.162 | 5.351× | 5.015–5.609 | improvement |
| spoken-jpeg/MLX-VLM/wallMS | 10 | -163.075 | 1.128× | 1.124–1.131 | improvement |
| spoken-jpeg/Ollama/cpuMJ | 10 | -1028.000 | 1.660× | 1.412–2.028 | improvement |
| spoken-jpeg/Ollama/dramMJ | 10 | -1331.000 | 1.715× | 1.707–1.743 | improvement |
| spoken-jpeg/Ollama/energyMJ | 10 | -32465.458 | 2.349× | 2.305–2.373 | improvement |
| spoken-jpeg/Ollama/footprintMB | 10 | -2826.749 | 2.705× | 2.700–2.715 | improvement |
| spoken-jpeg/Ollama/gpuMJ | 10 | -30163.638 | 2.472× | 2.454–2.480 | improvement |
| spoken-jpeg/Ollama/p95MB | 10 | -2879.841 | 2.803× | 2.796–2.807 | improvement |
| spoken-jpeg/Ollama/rssMB | 10 | -1106.469 | 1.790× | 1.768–1.818 | improvement |
| spoken-jpeg/Ollama/sampledServerMB | 10 | -2886.183 | 2.807× | 2.793–2.815 | improvement |
| spoken-jpeg/Ollama/startupWarmMS | 10 | -114.644 | 1.187× | 1.160–1.209 | improvement |
| spoken-jpeg/Ollama/successfulWallMS | 10 | -1922.471 | 2.513× | 2.506–2.518 | improvement |
| spoken-jpeg/Ollama/teardownMS | 10 | +1.724 | 0.864× | 0.778–0.897 | regression |
| spoken-jpeg/Ollama/wallMS | 10 | -1922.471 | 2.513× | 2.506–2.518 | improvement |
| spoken-jpeg/llama.cpp/cpuMJ | 10 | -9541.000 | 7.477× | 4.673–8.895 | improvement |
| spoken-jpeg/llama.cpp/dramMJ | 10 | -2224.500 | 2.200× | 2.170–2.235 | improvement |
| spoken-jpeg/llama.cpp/energyMJ | 10 | -26883.424 | 2.133× | 2.069–2.192 | improvement |
| spoken-jpeg/llama.cpp/footprintMB | 10 | +255.753 | 0.845× | 0.844–0.848 | regression |
| spoken-jpeg/llama.cpp/gpuMJ | 10 | -15178.344 | 1.746× | 1.719–1.756 | improvement |
| spoken-jpeg/llama.cpp/p95MB | 10 | +198.516 | 0.876× | 0.875–0.876 | regression |
| spoken-jpeg/llama.cpp/rssMB | 10 | -1406.493 | 2.007× | 1.971–2.026 | improvement |
| spoken-jpeg/llama.cpp/sampledServerMB | 10 | +198.696 | 0.876× | 0.872–0.876 | regression |
| spoken-jpeg/llama.cpp/startupWarmMS | 10 | -124.248 | 1.200× | 1.108–1.473 | improvement |
| spoken-jpeg/llama.cpp/successfulWallMS | 10 | -809.909 | 1.641× | 1.635–1.645 | improvement |
| spoken-jpeg/llama.cpp/teardownMS | 10 | -17.203 | 2.305× | 2.185–2.480 | improvement |
| spoken-jpeg/llama.cpp/wallMS | 10 | -809.909 | 1.641× | 1.635–1.645 | improvement |
| text-code/MLX-Q8/cpuMJ | 20 | -4071.000 | 7.870× | 6.185–8.134 | improvement |
| text-code/MLX-Q8/decodeTPS | 20 | +3.532 | 1.031× | 1.028–1.033 | inconclusive |
| text-code/MLX-Q8/dramMJ | 20 | -179.500 | 1.037× | 1.032–1.040 | improvement |
| text-code/MLX-Q8/energyMJ | 20 | -2646.626 | 1.155× | 1.116–1.166 | improvement |
| text-code/MLX-Q8/firstMS | 20 | +0.164 | 0.996× | 0.989–1.001 | equivalent |
| text-code/MLX-Q8/footprintMB | 20 | -2792.228 | 2.828× | 2.826–2.829 | improvement |
| text-code/MLX-Q8/gpuMJ | 20 | +1575.559 | 0.864× | 0.858–0.866 | regression |
| text-code/MLX-Q8/mjPerToken | 20 | -20.677 | 1.155× | 1.116–1.166 | improvement |
| text-code/MLX-Q8/p95GapMS | 20 | -0.210 | 1.025× | 1.022–1.027 | equivalent |
| text-code/MLX-Q8/p95MB | 20 | -1197.032 | 1.784× | 1.783–1.785 | improvement |
| text-code/MLX-Q8/rssMB | 20 | -1410.916 | 2.101× | 2.100–2.103 | improvement |
| text-code/MLX-Q8/sampledServerMB | 20 | -1267.509 | 1.830× | 1.829–1.831 | improvement |
| text-code/MLX-Q8/startupWarmMS | 20 | +423.331 | 0.753× | 0.749–0.756 | regression |
| text-code/MLX-Q8/teardownMS | 20 | -49.924 | 4.390× | 3.988–4.848 | improvement |
| text-code/MLX-Q8/wallMS | 20 | -33.095 | 1.030× | 1.027–1.032 | inconclusive |
| text-code/MLX-VLM/cpuMJ | 20 | -4003.000 | 7.868× | 7.710–8.026 | improvement |
| text-code/MLX-VLM/decodeTPS | 20 | +31.065 | 1.355× | 1.352–1.359 | improvement |
| text-code/MLX-VLM/dramMJ | 20 | -2019.500 | 1.414× | 1.411–1.422 | improvement |
| text-code/MLX-VLM/energyMJ | 20 | -4178.204 | 1.246× | 1.241–1.248 | improvement |
| text-code/MLX-VLM/firstMS | 20 | -3.019 | 1.081× | 1.078–1.084 | improvement |
| text-code/MLX-VLM/footprintMB | 20 | -1129.063 | 1.739× | 1.739–1.739 | improvement |
| text-code/MLX-VLM/gpuMJ | 20 | +1839.956 | 0.841× | 0.838–0.843 | regression |
| text-code/MLX-VLM/mjPerToken | 20 | -32.642 | 1.246× | 1.241–1.248 | improvement |
| text-code/MLX-VLM/p95GapMS | 20 | -2.956 | 1.345× | 1.343–1.354 | improvement |
| text-code/MLX-VLM/p95MB | 20 | -1048.765 | 1.687× | 1.687–1.687 | improvement |
| text-code/MLX-VLM/rssMB | 20 | -1408.279 | 2.099× | 2.099–2.100 | improvement |
| text-code/MLX-VLM/sampledServerMB | 20 | -1121.814 | 1.735× | 1.734–1.735 | improvement |
| text-code/MLX-VLM/startupWarmMS | 20 | +458.878 | 0.732× | 0.726–0.737 | regression |
| text-code/MLX-VLM/teardownMS | 20 | -49.134 | 4.038× | 3.915–4.346 | improvement |
| text-code/MLX-VLM/wallMS | 20 | -385.988 | 1.346× | 1.343–1.350 | improvement |
| text-code/Ollama/cpuMJ | 20 | -2389.000 | 5.111× | 4.983–5.193 | improvement |
| text-code/Ollama/decodeTPS | 20 | +29.523 | 1.332× | 1.330–1.335 | improvement |
| text-code/Ollama/dramMJ | 20 | -2027.500 | 1.421× | 1.417–1.425 | improvement |
| text-code/Ollama/energyMJ | 20 | -1805.104 | 1.107× | 1.100–1.112 | improvement |
| text-code/Ollama/firstMS | 20 | -14.978 | 1.402× | 1.390–1.408 | improvement |
| text-code/Ollama/footprintMB | 20 | -1210.852 | 1.792× | 1.791–1.797 | improvement |
| text-code/Ollama/gpuMJ | 20 | +2632.438 | 0.773× | 0.770–0.775 | regression |
| text-code/Ollama/mjPerToken | 20 | -14.102 | 1.107× | 1.100–1.112 | improvement |
| text-code/Ollama/p95GapMS | 20 | -2.722 | 1.319× | 1.316–1.328 | improvement |
| text-code/Ollama/p95MB | 20 | -1048.208 | 1.686× | 1.684–1.690 | improvement |
| text-code/Ollama/rssMB | 20 | -1092.968 | 1.853× | 1.851–1.854 | improvement |
| text-code/Ollama/sampledServerMB | 20 | -1161.865 | 1.761× | 1.759–1.766 | improvement |
| text-code/Ollama/startupWarmMS | 20 | +987.685 | 0.426× | 0.424–0.428 | regression |
| text-code/Ollama/teardownMS | 20 | +4.582 | 0.713× | 0.692–0.733 | regression |
| text-code/Ollama/wallMS | 20 | -370.401 | 1.334× | 1.332–1.337 | improvement |
| text-code/llama.cpp/cpuMJ | 20 | -1022.000 | 2.773× | 2.723–2.839 | improvement |
| text-code/llama.cpp/decodeTPS | 20 | +32.503 | 1.379× | 1.373–1.383 | improvement |
| text-code/llama.cpp/dramMJ | 20 | -2017.500 | 1.416× | 1.403–1.424 | improvement |
| text-code/llama.cpp/energyMJ | 20 | -4492.429 | 1.265× | 1.262–1.279 | improvement |
| text-code/llama.cpp/firstMS | 20 | -22.188 | 1.595× | 1.581–1.602 | improvement |
| text-code/llama.cpp/footprintMB | 20 | +970.891 | 0.365× | 0.364–0.365 | regression |
| text-code/llama.cpp/gpuMJ | 20 | -1623.801 | 1.140× | 1.127–1.143 | improvement |
| text-code/llama.cpp/mjPerToken | 20 | -35.097 | 1.265× | 1.262–1.279 | improvement |
| text-code/llama.cpp/p95GapMS | 20 | -3.255 | 1.380× | 1.364–1.394 | improvement |
| text-code/llama.cpp/p95MB | 20 | +969.981 | 0.365× | 0.364–0.365 | regression |
| text-code/llama.cpp/rssMB | 20 | -682.189 | 1.533× | 1.532–1.533 | improvement |
| text-code/llama.cpp/sampledServerMB | 20 | +969.981 | 0.365× | 0.364–0.365 | regression |
| text-code/llama.cpp/startupWarmMS | 20 | +1158.434 | 0.326× | 0.322–0.329 | regression |
| text-code/llama.cpp/teardownMS | 20 | -9.189 | 1.633× | 1.464–1.713 | improvement |
| text-code/llama.cpp/wallMS | 20 | -430.138 | 1.387× | 1.380–1.391 | improvement |
| text-control/MLX-Q8/cpuMJ | 20 | -136.000 | 6.015× | 5.358–6.429 | improvement |
| text-control/MLX-Q8/dramMJ | 20 | -66.000 | 1.667× | 1.657–1.673 | improvement |
| text-control/MLX-Q8/energyMJ | 20 | -13.929 | 1.018× | 1.010–1.032 | inconclusive |
| text-control/MLX-Q8/firstMS | 20 | -0.727 | 1.021× | 1.017–1.026 | equivalent |
| text-control/MLX-Q8/footprintMB | 20 | -2990.515 | 3.252× | 3.252–3.255 | improvement |
| text-control/MLX-Q8/gpuMJ | 20 | +186.088 | 0.714× | 0.713–0.716 | regression |
| text-control/MLX-Q8/p95MB | 20 | -1446.536 | 2.089× | 2.089–2.092 | improvement |
| text-control/MLX-Q8/rssMB | 20 | -1602.208 | 2.473× | 2.472–2.475 | improvement |
| text-control/MLX-Q8/sampledServerMB | 20 | -1456.187 | 2.097× | 2.097–2.099 | improvement |
| text-control/MLX-Q8/startupWarmMS | 20 | -804.840 | 2.605× | 2.584–2.636 | improvement |
| text-control/MLX-Q8/successfulWallMS | 20 | -1.091 | 1.025× | 1.021–1.028 | equivalent |
| text-control/MLX-Q8/teardownMS | 20 | -58.944 | 5.718× | 5.603–6.102 | improvement |
| text-control/MLX-Q8/wallMS | 20 | -1.091 | 1.025× | 1.021–1.028 | equivalent |
| text-control/MLX-VLM/cpuMJ | 20 | -145.500 | 6.407× | 6.179–6.500 | improvement |
| text-control/MLX-VLM/dramMJ | 20 | -107.000 | 2.081× | 2.081–2.091 | improvement |
| text-control/MLX-VLM/energyMJ | 20 | -56.239 | 1.073× | 1.067–1.079 | improvement |
| text-control/MLX-VLM/firstMS | 20 | -4.059 | 1.116× | 1.111–1.119 | improvement |
| text-control/MLX-VLM/footprintMB | 20 | -1329.399 | 2.001× | 2.001–2.001 | improvement |
| text-control/MLX-VLM/gpuMJ | 20 | +197.098 | 0.697× | 0.695–0.702 | regression |
| text-control/MLX-VLM/p95MB | 20 | -1302.185 | 1.981× | 1.981–1.982 | improvement |
| text-control/MLX-VLM/rssMB | 20 | -1601.389 | 2.472× | 2.471–2.474 | improvement |
| text-control/MLX-VLM/sampledServerMB | 20 | -1311.844 | 1.988× | 1.988–1.989 | improvement |
| text-control/MLX-VLM/startupWarmMS | 20 | -761.781 | 2.534× | 2.489–2.544 | improvement |
| text-control/MLX-VLM/successfulWallMS | 20 | -7.071 | 1.162× | 1.160–1.164 | improvement |
| text-control/MLX-VLM/teardownMS | 20 | -54.190 | 5.419× | 5.286–5.563 | improvement |
| text-control/MLX-VLM/wallMS | 20 | -7.071 | 1.162× | 1.160–1.164 | improvement |
| text-control/Ollama/cpuMJ | 20 | -129.000 | 5.741× | 5.607–5.943 | improvement |
| text-control/Ollama/dramMJ | 20 | -119.500 | 2.213× | 2.202–2.223 | improvement |
| text-control/Ollama/energyMJ | 20 | -328.751 | 1.421× | 1.418–1.426 | improvement |
| text-control/Ollama/firstMS | 20 | -13.806 | 1.392× | 1.389–1.394 | improvement |
| text-control/Ollama/footprintMB | 20 | -1413.957 | 2.065× | 2.061–2.070 | improvement |
| text-control/Ollama/gpuMJ | 20 | -79.202 | 1.121× | 1.117–1.122 | improvement |
| text-control/Ollama/p95MB | 20 | -1336.116 | 2.006× | 2.002–2.012 | improvement |
| text-control/Ollama/rssMB | 20 | -1283.572 | 2.180× | 2.177–2.182 | improvement |
| text-control/Ollama/sampledServerMB | 20 | -1348.528 | 2.016× | 2.011–2.021 | improvement |
| text-control/Ollama/startupWarmMS | 20 | -230.034 | 1.463× | 1.436–1.478 | improvement |
| text-control/Ollama/successfulWallMS | 20 | -24.776 | 1.567× | 1.565–1.569 | improvement |
| text-control/Ollama/teardownMS | 20 | +0.186 | 0.985× | 0.918–1.026 | inconclusive |
| text-control/Ollama/wallMS | 20 | -24.776 | 1.567× | 1.565–1.569 | improvement |
| text-control/llama.cpp/cpuMJ | 20 | -27.000 | 1.966× | 1.908–2.113 | improvement |
| text-control/llama.cpp/dramMJ | 20 | -71.000 | 1.717× | 1.712–1.726 | improvement |
| text-control/llama.cpp/energyMJ | 20 | -395.677 | 1.509× | 1.506–1.515 | improvement |
| text-control/llama.cpp/firstMS | 20 | -21.042 | 1.596× | 1.593–1.600 | improvement |
| text-control/llama.cpp/footprintMB | 20 | +770.990 | 0.419× | 0.419–0.420 | regression |
| text-control/llama.cpp/gpuMJ | 20 | -297.307 | 1.457× | 1.454–1.459 | improvement |
| text-control/llama.cpp/p95MB | 20 | +770.875 | 0.419× | 0.419–0.420 | regression |
| text-control/llama.cpp/rssMB | 20 | -874.947 | 1.804× | 1.804–1.805 | improvement |
| text-control/llama.cpp/sampledServerMB | 20 | +770.875 | 0.419× | 0.419–0.420 | regression |
| text-control/llama.cpp/startupWarmMS | 20 | -57.779 | 1.115× | 1.101–1.129 | improvement |
| text-control/llama.cpp/successfulWallMS | 20 | -24.989 | 1.572× | 1.569–1.576 | improvement |
| text-control/llama.cpp/teardownMS | 20 | -21.677 | 2.748× | 2.625–2.829 | improvement |
| text-control/llama.cpp/wallMS | 20 | -24.989 | 1.572× | 1.569–1.576 | improvement |
| text-explain/MLX-Q8/cpuMJ | 20 | -4113.500 | 7.815× | 5.738–8.238 | improvement |
| text-explain/MLX-Q8/decodeTPS | 20 | +3.401 | 1.030× | 1.026–1.031 | inconclusive |
| text-explain/MLX-Q8/dramMJ | 20 | -175.500 | 1.037× | 1.034–1.042 | improvement |
| text-explain/MLX-Q8/energyMJ | 20 | -3068.842 | 1.184× | 1.167–1.186 | improvement |
| text-explain/MLX-Q8/firstMS | 20 | -15.972 | 1.612× | 1.607–1.621 | improvement |
| text-explain/MLX-Q8/footprintMB | 20 | -2778.269 | 2.800× | 2.798–2.800 | improvement |
| text-explain/MLX-Q8/gpuMJ | 20 | +1224.103 | 0.892× | 0.886–0.893 | regression |
| text-explain/MLX-Q8/mjPerToken | 20 | -23.975 | 1.184× | 1.167–1.186 | improvement |
| text-explain/MLX-Q8/p95GapMS | 20 | -0.181 | 1.021× | 1.017–1.027 | equivalent |
| text-explain/MLX-Q8/p95MB | 20 | -1182.524 | 1.766× | 1.764–1.766 | improvement |
| text-explain/MLX-Q8/rssMB | 20 | -1412.088 | 2.102× | 2.100–2.103 | improvement |
| text-explain/MLX-Q8/sampledServerMB | 20 | -1266.575 | 1.821× | 1.819–1.821 | improvement |
| text-explain/MLX-Q8/startupWarmMS | 20 | +417.565 | 0.756× | 0.746–0.760 | regression |
| text-explain/MLX-Q8/teardownMS | 20 | -47.281 | 3.942× | 3.780–4.197 | improvement |
| text-explain/MLX-Q8/wallMS | 20 | -47.561 | 1.043× | 1.041–1.045 | improvement |
| text-explain/MLX-VLM/cpuMJ | 20 | -3961.500 | 7.932× | 5.610–8.060 | improvement |
| text-explain/MLX-VLM/decodeTPS | 20 | +31.107 | 1.357× | 1.352–1.361 | improvement |
| text-explain/MLX-VLM/dramMJ | 20 | -2017.500 | 1.418× | 1.412–1.427 | improvement |
| text-explain/MLX-VLM/energyMJ | 20 | -4465.467 | 1.267× | 1.254–1.277 | improvement |
| text-explain/MLX-VLM/firstMS | 20 | -19.392 | 1.744× | 1.741–1.748 | improvement |
| text-explain/MLX-VLM/footprintMB | 20 | -1113.859 | 1.722× | 1.721–1.722 | improvement |
| text-explain/MLX-VLM/gpuMJ | 20 | +1525.817 | 0.865× | 0.863–0.868 | regression |
| text-explain/MLX-VLM/mjPerToken | 20 | -34.886 | 1.267× | 1.254–1.277 | improvement |
| text-explain/MLX-VLM/p95GapMS | 20 | -2.982 | 1.348× | 1.336–1.353 | improvement |
| text-explain/MLX-VLM/p95MB | 20 | -1032.668 | 1.669× | 1.669–1.671 | improvement |
| text-explain/MLX-VLM/rssMB | 20 | -1407.926 | 2.099× | 2.099–2.102 | improvement |
| text-explain/MLX-VLM/sampledServerMB | 20 | -1120.315 | 1.726× | 1.726–1.728 | improvement |
| text-explain/MLX-VLM/startupWarmMS | 20 | +464.310 | 0.728× | 0.726–0.733 | regression |
| text-explain/MLX-VLM/teardownMS | 20 | -48.519 | 4.025× | 3.918–4.366 | improvement |
| text-explain/MLX-VLM/wallMS | 20 | -401.694 | 1.366× | 1.361–1.370 | improvement |
| text-explain/Ollama/cpuMJ | 20 | -2386.500 | 4.854× | 3.764–5.276 | improvement |
| text-explain/Ollama/decodeTPS | 20 | +29.262 | 1.330× | 1.325–1.333 | improvement |
| text-explain/Ollama/dramMJ | 20 | -2026.000 | 1.418× | 1.413–1.429 | improvement |
| text-explain/Ollama/energyMJ | 20 | -2404.059 | 1.142× | 1.127–1.149 | improvement |
| text-explain/Ollama/firstMS | 20 | -45.847 | 2.764× | 2.752–2.828 | improvement |
| text-explain/Ollama/footprintMB | 20 | -1190.790 | 1.772× | 1.769–1.775 | improvement |
| text-explain/Ollama/gpuMJ | 20 | +2003.431 | 0.823× | 0.818–0.824 | regression |
| text-explain/Ollama/mjPerToken | 20 | -18.782 | 1.142× | 1.127–1.149 | improvement |
| text-explain/Ollama/p95GapMS | 20 | -2.703 | 1.317× | 1.303–1.326 | improvement |
| text-explain/Ollama/p95MB | 20 | -1024.583 | 1.664× | 1.663–1.666 | improvement |
| text-explain/Ollama/rssMB | 20 | -1090.986 | 1.852× | 1.850–1.854 | improvement |
| text-explain/Ollama/sampledServerMB | 20 | -1113.549 | 1.722× | 1.720–1.725 | improvement |
| text-explain/Ollama/startupWarmMS | 20 | +982.469 | 0.427× | 0.425–0.433 | regression |
| text-explain/Ollama/teardownMS | 20 | +5.045 | 0.687× | 0.680–0.720 | regression |
| text-explain/Ollama/wallMS | 20 | -402.178 | 1.363× | 1.359–1.369 | improvement |
| text-explain/llama.cpp/cpuMJ | 20 | -1039.500 | 2.802× | 2.433–3.356 | improvement |
| text-explain/llama.cpp/decodeTPS | 20 | +32.657 | 1.383× | 1.375–1.391 | improvement |
| text-explain/llama.cpp/dramMJ | 20 | -2026.500 | 1.420× | 1.413–1.436 | improvement |
| text-explain/llama.cpp/energyMJ | 20 | -4936.812 | 1.295× | 1.283–1.319 | improvement |
| text-explain/llama.cpp/firstMS | 20 | -31.693 | 2.214× | 2.193–2.229 | improvement |
| text-explain/llama.cpp/footprintMB | 20 | +986.333 | 0.361× | 0.361–0.361 | regression |
| text-explain/llama.cpp/gpuMJ | 20 | -1891.508 | 1.166× | 1.159–1.174 | improvement |
| text-explain/llama.cpp/mjPerToken | 20 | -38.569 | 1.295× | 1.283–1.319 | improvement |
| text-explain/llama.cpp/p95GapMS | 20 | -3.268 | 1.384× | 1.363–1.418 | improvement |
| text-explain/llama.cpp/p95MB | 20 | +986.357 | 0.361× | 0.361–0.361 | regression |
| text-explain/llama.cpp/rssMB | 20 | -681.452 | 1.532× | 1.532–1.532 | improvement |
| text-explain/llama.cpp/sampledServerMB | 20 | +986.333 | 0.361× | 0.361–0.361 | regression |
| text-explain/llama.cpp/startupWarmMS | 20 | +1154.070 | 0.325× | 0.322–0.332 | regression |
| text-explain/llama.cpp/teardownMS | 20 | -9.263 | 1.575× | 1.411–1.827 | improvement |
| text-explain/llama.cpp/wallMS | 20 | -444.390 | 1.402× | 1.394–1.411 | improvement |
| video-0/MLX-VLM/cpuMJ | 10 | +228.500 | 0.656× | 0.494–0.671 | regression |
| video-0/MLX-VLM/dramMJ | 10 | -155.500 | 1.464× | 1.426–1.473 | improvement |
| video-0/MLX-VLM/energyMJ | 10 | +361.217 | 0.908× | 0.842–0.912 | regression |
| video-0/MLX-VLM/footprintMB | 10 | -2395.563 | 3.242× | 3.240–3.244 | improvement |
| video-0/MLX-VLM/gpuMJ | 10 | +286.473 | 0.903× | 0.901–0.904 | regression |
| video-0/MLX-VLM/p95MB | 10 | -2395.612 | 3.242× | 3.240–3.244 | improvement |
| video-0/MLX-VLM/rssMB | 10 | -1715.413 | 2.687× | 2.685–2.689 | improvement |
| video-0/MLX-VLM/sampledServerMB | 10 | -2405.255 | 3.251× | 3.249–3.253 | improvement |
| video-0/MLX-VLM/startupWarmMS | 10 | -748.765 | 2.458× | 2.445–2.478 | improvement |
| video-0/MLX-VLM/successfulWallMS | 10 | +44.353 | 0.826× | 0.820–0.835 | regression |
| video-0/MLX-VLM/teardownMS | 10 | -51.225 | 4.682× | 4.524–4.751 | improvement |
| video-0/MLX-VLM/wallMS | 10 | +44.353 | 0.826× | 0.820–0.835 | regression |
| video-1/MLX-VLM/cpuMJ | 10 | +258.000 | 0.634× | 0.593–0.652 | regression |
| video-1/MLX-VLM/dramMJ | 10 | -154.500 | 1.458× | 1.445–1.462 | improvement |
| video-1/MLX-VLM/energyMJ | 10 | +388.483 | 0.903× | 0.899–0.907 | regression |
| video-1/MLX-VLM/footprintMB | 10 | -2395.637 | 3.242× | 3.240–3.244 | improvement |
| video-1/MLX-VLM/gpuMJ | 10 | +286.491 | 0.902× | 0.902–0.904 | regression |
| video-1/MLX-VLM/p95MB | 10 | -2395.686 | 3.242× | 3.240–3.244 | improvement |
| video-1/MLX-VLM/rssMB | 10 | -1715.143 | 2.687× | 2.682–2.689 | improvement |
| video-1/MLX-VLM/sampledServerMB | 10 | -2405.369 | 3.251× | 3.249–3.253 | improvement |
| video-1/MLX-VLM/startupWarmMS | 10 | -741.387 | 2.449× | 2.420–2.465 | improvement |
| video-1/MLX-VLM/successfulWallMS | 10 | +46.838 | 0.818× | 0.806–0.828 | regression |
| video-1/MLX-VLM/teardownMS | 10 | -50.591 | 4.463× | 4.322–4.679 | improvement |
| video-1/MLX-VLM/wallMS | 10 | +46.838 | 0.818× | 0.806–0.828 | regression |
| video-2/MLX-VLM/cpuMJ | 10 | +257.000 | 0.614× | 0.597–0.644 | regression |
| video-2/MLX-VLM/dramMJ | 10 | -156.000 | 1.463× | 1.443–1.468 | improvement |
| video-2/MLX-VLM/energyMJ | 10 | +390.092 | 0.901× | 0.895–0.906 | regression |
| video-2/MLX-VLM/footprintMB | 10 | -2393.974 | 3.241× | 3.240–3.242 | improvement |
| video-2/MLX-VLM/gpuMJ | 10 | +291.387 | 0.901× | 0.899–0.904 | regression |
| video-2/MLX-VLM/p95MB | 10 | -2394.031 | 3.241× | 3.240–3.242 | improvement |
| video-2/MLX-VLM/rssMB | 10 | -1713.529 | 2.685× | 2.685–2.687 | improvement |
| video-2/MLX-VLM/sampledServerMB | 10 | -2403.674 | 3.250× | 3.250–3.251 | improvement |
| video-2/MLX-VLM/startupWarmMS | 10 | -744.557 | 2.454× | 2.406–2.484 | improvement |
| video-2/MLX-VLM/successfulWallMS | 10 | +44.744 | 0.825× | 0.819–0.839 | regression |
| video-2/MLX-VLM/teardownMS | 10 | -50.345 | 4.528× | 4.389–4.682 | improvement |
| video-2/MLX-VLM/wallMS | 10 | +44.744 | 0.825× | 0.819–0.839 | regression |
| video-3/MLX-VLM/cpuMJ | 10 | +255.000 | 0.623× | 0.582–0.662 | regression |
| video-3/MLX-VLM/dramMJ | 10 | -156.000 | 1.462× | 1.453–1.470 | improvement |
| video-3/MLX-VLM/energyMJ | 10 | +386.005 | 0.903× | 0.894–0.911 | regression |
| video-3/MLX-VLM/footprintMB | 10 | -2396.653 | 3.243× | 3.241–3.243 | improvement |
| video-3/MLX-VLM/gpuMJ | 10 | +284.975 | 0.903× | 0.901–0.904 | regression |
| video-3/MLX-VLM/p95MB | 10 | -2396.702 | 3.243× | 3.241–3.243 | improvement |
| video-3/MLX-VLM/rssMB | 10 | -1716.494 | 2.688× | 2.685–2.689 | improvement |
| video-3/MLX-VLM/sampledServerMB | 10 | -2406.393 | 3.252× | 3.250–3.253 | improvement |
| video-3/MLX-VLM/startupWarmMS | 10 | -742.031 | 2.449× | 2.435–2.487 | improvement |
| video-3/MLX-VLM/successfulWallMS | 10 | +45.654 | 0.821× | 0.813–0.834 | regression |
| video-3/MLX-VLM/teardownMS | 10 | -50.112 | 4.470× | 4.363–4.594 | improvement |
| video-3/MLX-VLM/wallMS | 10 | +45.654 | 0.821× | 0.813–0.834 | regression |

### Precision controls · treatment vs control

Positive deltas mean larger values. Ratios above one favor the candidate.

| Case / metric | n | Delta | Ratio | 95% interval | Result |
|---|---:|---:|---:|---:|---|
| review-1024/MLX-Q8 vs MLX-cache/cpuMJ | 20 | -65.500 | 1.013× | 1.000–1.017 | equivalent |
| review-1024/MLX-Q8 vs MLX-cache/decodeTPS | 20 | +27.511 | 1.319× | 1.317–1.321 | improvement |
| review-1024/MLX-Q8 vs MLX-cache/dramMJ | 20 | -1828.000 | 1.302× | 1.300–1.304 | improvement |
| review-1024/MLX-Q8 vs MLX-cache/energyMJ | 20 | -1610.113 | 1.058× | 1.053–1.064 | improvement |
| review-1024/MLX-Q8 vs MLX-cache/firstMS | 20 | -2.369 | 1.005× | 1.004–1.007 | equivalent |
| review-1024/MLX-Q8 vs MLX-cache/footprintMB | 20 | +590.021 | 0.863× | 0.863–0.864 | regression |
| review-1024/MLX-Q8 vs MLX-cache/gpuMJ | 20 | +249.804 | 0.985× | 0.983–0.987 | equivalent |
| review-1024/MLX-Q8 vs MLX-cache/mjPerToken | 20 | -12.579 | 1.058× | 1.053–1.064 | improvement |
| review-1024/MLX-Q8 vs MLX-cache/p95GapMS | 20 | -2.818 | 1.319× | 1.318–1.327 | improvement |
| review-1024/MLX-Q8 vs MLX-cache/p95MB | 20 | +148.906 | 0.962× | 0.961–0.962 | regression |
| review-1024/MLX-Q8 vs MLX-cache/rssMB | 20 | +0.713 | 1.000× | 0.999–1.000 | equivalent |
| review-1024/MLX-Q8 vs MLX-cache/sampledServerMB | 20 | +147.890 | 0.962× | 0.961–0.962 | regression |
| review-1024/MLX-Q8 vs MLX-cache/startupWarmMS | 20 | +37.424 | 0.971× | 0.964–0.980 | inconclusive |
| review-1024/MLX-Q8 vs MLX-cache/teardownMS | 20 | -2.339 | 1.038× | 1.030–1.046 | inconclusive |
| review-1024/MLX-Q8 vs MLX-cache/wallMS | 20 | -360.013 | 1.230× | 1.228–1.231 | improvement |
| review-1024/MLX-Q8 vs MLX-head/cpuMJ | 20 | +314.000 | 0.939× | 0.927–0.956 | regression |
| review-1024/MLX-Q8 vs MLX-head/decodeTPS | 20 | -0.238 | 0.998× | 0.996–1.000 | equivalent |
| review-1024/MLX-Q8 vs MLX-head/dramMJ | 20 | +26.500 | 0.996× | 0.993–0.999 | equivalent |
| review-1024/MLX-Q8 vs MLX-head/energyMJ | 20 | +658.711 | 0.976× | 0.971–0.980 | equivalent |
| review-1024/MLX-Q8 vs MLX-head/firstMS | 20 | +15.006 | 0.966× | 0.964–0.968 | regression |
| review-1024/MLX-Q8 vs MLX-head/footprintMB | 20 | -1.999 | 1.000× | 1.000–1.001 | equivalent |
| review-1024/MLX-Q8 vs MLX-head/gpuMJ | 20 | +317.191 | 0.981× | 0.979–0.983 | equivalent |
| review-1024/MLX-Q8 vs MLX-head/mjPerToken | 20 | +5.146 | 0.976× | 0.971–0.980 | equivalent |
| review-1024/MLX-Q8 vs MLX-head/p95GapMS | 20 | -0.009 | 1.001× | 0.996–1.007 | equivalent |
| review-1024/MLX-Q8 vs MLX-head/p95MB | 20 | +29.262 | 0.992× | 0.992–0.993 | equivalent |
| review-1024/MLX-Q8 vs MLX-head/rssMB | 20 | +1.081 | 1.000× | 0.998–1.000 | equivalent |
| review-1024/MLX-Q8 vs MLX-head/sampledServerMB | 20 | +29.270 | 0.992× | 0.992–0.993 | equivalent |
| review-1024/MLX-Q8 vs MLX-head/startupWarmMS | 20 | +12.220 | 0.991× | 0.980–1.007 | equivalent |
| review-1024/MLX-Q8 vs MLX-head/teardownMS | 20 | +0.206 | 0.997× | 0.982–1.015 | equivalent |
| review-1024/MLX-Q8 vs MLX-head/wallMS | 20 | +16.925 | 0.989× | 0.988–0.991 | equivalent |
| review-1024/MLX-cache vs MLX-VLM/cpuMJ | 20 | +255.000 | 0.950× | 0.938–0.966 | regression |
| review-1024/MLX-cache vs MLX-VLM/decodeTPS | 20 | -0.215 | 0.997× | 0.997–0.999 | equivalent |
| review-1024/MLX-cache vs MLX-VLM/dramMJ | 20 | +21.500 | 0.997× | 0.995–0.999 | equivalent |
| review-1024/MLX-cache vs MLX-VLM/energyMJ | 20 | +545.928 | 0.981× | 0.977–0.986 | equivalent |
| review-1024/MLX-cache vs MLX-VLM/firstMS | 20 | +14.657 | 0.967× | 0.966–0.969 | regression |
| review-1024/MLX-cache vs MLX-VLM/footprintMB | 20 | +29.229 | 0.992× | 0.992–0.992 | equivalent |
| review-1024/MLX-cache vs MLX-VLM/gpuMJ | 20 | +326.679 | 0.980× | 0.978–0.982 | equivalent |
| review-1024/MLX-cache vs MLX-VLM/mjPerToken | 20 | +4.265 | 0.981× | 0.977–0.986 | equivalent |
| review-1024/MLX-cache vs MLX-VLM/p95GapMS | 20 | +0.011 | 0.999× | 0.994–1.002 | equivalent |
| review-1024/MLX-cache vs MLX-VLM/p95MB | 20 | +30.278 | 0.992× | 0.992–0.992 | equivalent |
| review-1024/MLX-cache vs MLX-VLM/rssMB | 20 | +0.860 | 1.000× | 0.999–1.000 | equivalent |
| review-1024/MLX-cache vs MLX-VLM/sampledServerMB | 20 | +29.213 | 0.992× | 0.992–0.992 | equivalent |
| review-1024/MLX-cache vs MLX-VLM/startupWarmMS | 20 | -3.590 | 1.003× | 0.999–1.009 | equivalent |
| review-1024/MLX-cache vs MLX-VLM/teardownMS | 20 | +0.273 | 0.996× | 0.971–1.002 | equivalent |
| review-1024/MLX-cache vs MLX-VLM/wallMS | 20 | +18.339 | 0.990× | 0.990–0.991 | equivalent |
| review-1024/MLX-head vs MLX-VLM/cpuMJ | 20 | -99.000 | 1.020× | 1.009–1.038 | inconclusive |
| review-1024/MLX-head vs MLX-VLM/decodeTPS | 20 | +27.490 | 1.318× | 1.316–1.322 | improvement |
| review-1024/MLX-head vs MLX-VLM/dramMJ | 20 | -1830.000 | 1.302× | 1.300–1.306 | improvement |
| review-1024/MLX-head vs MLX-VLM/energyMJ | 20 | -1706.209 | 1.063× | 1.058–1.070 | improvement |
| review-1024/MLX-head vs MLX-VLM/firstMS | 20 | -2.792 | 1.007× | 1.006–1.008 | equivalent |
| review-1024/MLX-head vs MLX-VLM/footprintMB | 20 | +620.929 | 0.856× | 0.856–0.856 | regression |
| review-1024/MLX-head vs MLX-VLM/gpuMJ | 20 | +232.284 | 0.986× | 0.983–0.989 | equivalent |
| review-1024/MLX-head vs MLX-VLM/mjPerToken | 20 | -13.330 | 1.063× | 1.058–1.070 | improvement |
| review-1024/MLX-head vs MLX-VLM/p95GapMS | 20 | -2.858 | 1.322× | 1.311–1.327 | improvement |
| review-1024/MLX-head vs MLX-VLM/p95MB | 20 | +149.627 | 0.961× | 0.961–0.961 | regression |
| review-1024/MLX-head vs MLX-VLM/rssMB | 20 | +0.213 | 1.000× | 1.000–1.000 | equivalent |
| review-1024/MLX-head vs MLX-VLM/sampledServerMB | 20 | +147.472 | 0.962× | 0.962–0.962 | regression |
| review-1024/MLX-head vs MLX-VLM/startupWarmMS | 20 | +25.196 | 0.981× | 0.976–0.986 | equivalent |
| review-1024/MLX-head vs MLX-VLM/teardownMS | 20 | -2.197 | 1.036× | 1.013–1.043 | inconclusive |
| review-1024/MLX-head vs MLX-VLM/wallMS | 20 | -360.269 | 1.233× | 1.230–1.234 | improvement |
| review-1024/MetalEngine vs MetalEngine-BF16/cpuMJ | 20 | -124.000 | 1.183× | 1.101–1.398 | improvement |
| review-1024/MetalEngine vs MetalEngine-BF16/decodeTPS | 20 | +27.471 | 1.304× | 1.301–1.307 | improvement |
| review-1024/MetalEngine vs MetalEngine-BF16/dramMJ | 20 | -1734.500 | 1.336× | 1.332–1.339 | improvement |
| review-1024/MetalEngine vs MetalEngine-BF16/energyMJ | 20 | -2489.984 | 1.114× | 1.107–1.125 | improvement |
| review-1024/MetalEngine vs MetalEngine-BF16/firstMS | 20 | -6.319 | 1.023× | 1.022–1.024 | equivalent |
| review-1024/MetalEngine vs MetalEngine-BF16/footprintMB | 20 | +344.310 | 0.788× | 0.788–0.788 | regression |
| review-1024/MetalEngine vs MetalEngine-BF16/gpuMJ | 20 | -613.300 | 1.038× | 1.034–1.041 | improvement |
| review-1024/MetalEngine vs MetalEngine-BF16/mjPerToken | 20 | -19.453 | 1.114× | 1.107–1.125 | improvement |
| review-1024/MetalEngine vs MetalEngine-BF16/p95GapMS | 20 | -2.599 | 1.304× | 1.300–1.325 | improvement |
| review-1024/MetalEngine vs MetalEngine-BF16/p95MB | 20 | +344.310 | 0.787× | 0.787–0.787 | regression |
| review-1024/MetalEngine vs MetalEngine-BF16/rssMB | 20 | +344.130 | 0.731× | 0.731–0.732 | regression |
| review-1024/MetalEngine vs MetalEngine-BF16/sampledServerMB | 20 | +344.310 | 0.787× | 0.787–0.787 | regression |
| review-1024/MetalEngine vs MetalEngine-BF16/startupWarmMS | 20 | +1096.065 | 0.363× | 0.362–0.365 | regression |
| review-1024/MetalEngine vs MetalEngine-BF16/teardownMS | 20 | +1.026 | 0.932× | 0.911–0.957 | regression |
| review-1024/MetalEngine vs MetalEngine-BF16/wallMS | 20 | -333.487 | 1.246× | 1.244–1.249 | improvement |
| review-16384/MLX-Q8 vs MLX-cache/cpuMJ | 10 | -208.500 | 1.017× | 0.976–1.089 | inconclusive |
| review-16384/MLX-Q8 vs MLX-cache/decodeTPS | 10 | +20.142 | 1.268× | 1.266–1.271 | improvement |
| review-16384/MLX-Q8 vs MLX-cache/dramMJ | 10 | -1832.000 | 1.056× | 1.040–1.071 | improvement |
| review-16384/MLX-Q8 vs MLX-cache/energyMJ | 10 | -3057.964 | 1.017× | 1.007–1.026 | equivalent |
| review-16384/MLX-Q8 vs MLX-cache/firstMS | 10 | +4.983 | 0.999× | 0.996–1.006 | equivalent |
| review-16384/MLX-Q8 vs MLX-cache/footprintMB | 10 | +143.458 | 0.973× | 0.972–0.973 | equivalent |
| review-16384/MLX-Q8 vs MLX-cache/gpuMJ | 10 | -583.977 | 1.004× | 1.000–1.007 | equivalent |
| review-16384/MLX-Q8 vs MLX-cache/mjPerToken | 10 | -23.890 | 1.017× | 1.007–1.026 | equivalent |
| review-16384/MLX-Q8 vs MLX-cache/p95GapMS | 10 | -2.794 | 1.265× | 1.246–1.283 | improvement |
| review-16384/MLX-Q8 vs MLX-cache/p95MB | 10 | +143.458 | 0.973× | 0.972–0.973 | equivalent |
| review-16384/MLX-Q8 vs MLX-cache/rssMB | 10 | -3.711 | 1.001× | 1.000–1.002 | equivalent |
| review-16384/MLX-Q8 vs MLX-cache/sampledServerMB | 10 | +143.524 | 0.973× | 0.972–0.973 | equivalent |
| review-16384/MLX-Q8 vs MLX-cache/startupWarmMS | 10 | +24.274 | 0.981× | 0.968–0.998 | inconclusive |
| review-16384/MLX-Q8 vs MLX-cache/teardownMS | 10 | -1.516 | 1.023× | 0.966–1.065 | inconclusive |
| review-16384/MLX-Q8 vs MLX-cache/wallMS | 10 | -354.041 | 1.036× | 1.033–1.041 | improvement |
| review-16384/MLX-Q8 vs MLX-head/cpuMJ | 10 | +1528.000 | 0.873× | 0.755–0.901 | regression |
| review-16384/MLX-Q8 vs MLX-head/decodeTPS | 10 | -2.192 | 0.978× | 0.973–0.979 | equivalent |
| review-16384/MLX-Q8 vs MLX-head/dramMJ | 10 | +6656.000 | 0.796× | 0.781–0.801 | regression |
| review-16384/MLX-Q8 vs MLX-head/energyMJ | 10 | +19749.643 | 0.887× | 0.876–0.893 | regression |
| review-16384/MLX-Q8 vs MLX-head/firstMS | 10 | +1243.388 | 0.855× | 0.850–0.858 | regression |
| review-16384/MLX-Q8 vs MLX-head/footprintMB | 10 | +925.819 | 0.827× | 0.826–0.827 | regression |
| review-16384/MLX-Q8 vs MLX-head/gpuMJ | 10 | +11754.972 | 0.911× | 0.908–0.915 | regression |
| review-16384/MLX-Q8 vs MLX-head/mjPerToken | 10 | +154.294 | 0.887× | 0.876–0.893 | regression |
| review-16384/MLX-Q8 vs MLX-head/p95GapMS | 10 | +0.239 | 0.977× | 0.960–0.982 | inconclusive |
| review-16384/MLX-Q8 vs MLX-head/p95MB | 10 | +963.568 | 0.819× | 0.818–0.819 | regression |
| review-16384/MLX-Q8 vs MLX-head/rssMB | 10 | -1.442 | 1.001× | 0.998–1.002 | equivalent |
| review-16384/MLX-Q8 vs MLX-head/sampledServerMB | 10 | +925.876 | 0.827× | 0.826–0.827 | regression |
| review-16384/MLX-Q8 vs MLX-head/startupWarmMS | 10 | -13.257 | 1.010× | 0.994–1.020 | equivalent |
| review-16384/MLX-Q8 vs MLX-head/teardownMS | 10 | +2.896 | 0.956× | 0.902–0.998 | inconclusive |
| review-16384/MLX-Q8 vs MLX-head/wallMS | 10 | +1273.346 | 0.871× | 0.867–0.874 | regression |
| review-16384/MLX-cache vs MLX-VLM/cpuMJ | 10 | +1468.000 | 0.876× | 0.803–0.915 | regression |
| review-16384/MLX-cache vs MLX-VLM/decodeTPS | 10 | -1.410 | 0.982× | 0.979–0.983 | equivalent |
| review-16384/MLX-cache vs MLX-VLM/dramMJ | 10 | +6679.000 | 0.807× | 0.785–0.818 | regression |
| review-16384/MLX-cache vs MLX-VLM/energyMJ | 10 | +19976.741 | 0.887× | 0.876–0.896 | regression |
| review-16384/MLX-cache vs MLX-VLM/firstMS | 10 | +1245.062 | 0.855× | 0.846–0.859 | regression |
| review-16384/MLX-cache vs MLX-VLM/footprintMB | 10 | +931.086 | 0.821× | 0.821–0.822 | regression |
| review-16384/MLX-cache vs MLX-VLM/gpuMJ | 10 | +11789.808 | 0.910× | 0.906–0.916 | regression |
| review-16384/MLX-cache vs MLX-VLM/mjPerToken | 10 | +156.068 | 0.887× | 0.876–0.896 | regression |
| review-16384/MLX-cache vs MLX-VLM/p95GapMS | 10 | +0.225 | 0.983× | 0.968–0.999 | inconclusive |
| review-16384/MLX-cache vs MLX-VLM/p95MB | 10 | +968.835 | 0.813× | 0.812–0.813 | regression |
| review-16384/MLX-cache vs MLX-VLM/rssMB | 10 | +3.351 | 0.999× | 0.998–1.000 | equivalent |
| review-16384/MLX-cache vs MLX-VLM/sampledServerMB | 10 | +931.078 | 0.821× | 0.821–0.822 | regression |
| review-16384/MLX-cache vs MLX-VLM/startupWarmMS | 10 | +2.638 | 0.998× | 0.995–1.004 | equivalent |
| review-16384/MLX-cache vs MLX-VLM/teardownMS | 10 | +1.079 | 0.983× | 0.970–1.022 | inconclusive |
| review-16384/MLX-cache vs MLX-VLM/wallMS | 10 | +1272.250 | 0.876× | 0.868–0.879 | regression |
| review-16384/MLX-head vs MLX-VLM/cpuMJ | 10 | -390.000 | 1.039× | 0.924–1.060 | inconclusive |
| review-16384/MLX-head vs MLX-VLM/decodeTPS | 10 | +20.866 | 1.273× | 1.271–1.277 | improvement |
| review-16384/MLX-head vs MLX-VLM/dramMJ | 10 | -1894.500 | 1.071× | 1.050–1.091 | improvement |
| review-16384/MLX-head vs MLX-VLM/energyMJ | 10 | -2215.779 | 1.014× | 0.999–1.023 | equivalent |
| review-16384/MLX-head vs MLX-VLM/firstMS | 10 | -3.096 | 1.000× | 0.994–1.006 | equivalent |
| review-16384/MLX-head vs MLX-VLM/footprintMB | 10 | +148.529 | 0.966× | 0.966–0.968 | regression |
| review-16384/MLX-head vs MLX-VLM/gpuMJ | 10 | -58.158 | 1.000× | 0.997–1.007 | equivalent |
| review-16384/MLX-head vs MLX-VLM/mjPerToken | 10 | -17.311 | 1.014× | 0.999–1.023 | equivalent |
| review-16384/MLX-head vs MLX-VLM/p95GapMS | 10 | -2.849 | 1.277× | 1.269–1.289 | improvement |
| review-16384/MLX-head vs MLX-VLM/p95MB | 10 | +148.529 | 0.966× | 0.965–0.967 | regression |
| review-16384/MLX-head vs MLX-VLM/rssMB | 10 | +1.769 | 0.999× | 0.998–1.001 | equivalent |
| review-16384/MLX-head vs MLX-VLM/sampledServerMB | 10 | +148.472 | 0.966× | 0.966–0.968 | regression |
| review-16384/MLX-head vs MLX-VLM/startupWarmMS | 10 | +27.811 | 0.978× | 0.966–0.985 | inconclusive |
| review-16384/MLX-head vs MLX-VLM/teardownMS | 10 | -2.592 | 1.043× | 1.027–1.089 | inconclusive |
| review-16384/MLX-head vs MLX-VLM/wallMS | 10 | -366.847 | 1.042× | 1.036–1.046 | improvement |
| review-16384/MetalEngine vs MetalEngine-BF16/cpuMJ | 10 | -167.000 | 1.045× | 0.924–1.189 | inconclusive |
| review-16384/MetalEngine vs MetalEngine-BF16/decodeTPS | 10 | +23.117 | 1.276× | 1.273–1.280 | improvement |
| review-16384/MetalEngine vs MetalEngine-BF16/dramMJ | 10 | -2292.500 | 1.197× | 1.180–1.204 | improvement |
| review-16384/MetalEngine vs MetalEngine-BF16/energyMJ | 10 | -2305.994 | 1.018× | 0.999–1.030 | equivalent |
| review-16384/MetalEngine vs MetalEngine-BF16/firstMS | 10 | -165.220 | 1.029× | 1.013–1.042 | inconclusive |
| review-16384/MetalEngine vs MetalEngine-BF16/footprintMB | 10 | +344.326 | 0.788× | 0.788–0.788 | regression |
| review-16384/MetalEngine vs MetalEngine-BF16/gpuMJ | 10 | +813.506 | 0.993× | 0.977–1.016 | equivalent |
| review-16384/MetalEngine vs MetalEngine-BF16/mjPerToken | 10 | -18.016 | 1.018× | 0.999–1.030 | equivalent |
| review-16384/MetalEngine vs MetalEngine-BF16/p95GapMS | 10 | -2.591 | 1.277× | 1.268–1.285 | improvement |
| review-16384/MetalEngine vs MetalEngine-BF16/p95MB | 10 | +344.326 | 0.788× | 0.788–0.788 | regression |
| review-16384/MetalEngine vs MetalEngine-BF16/rssMB | 10 | +344.179 | 0.732× | 0.732–0.732 | regression |
| review-16384/MetalEngine vs MetalEngine-BF16/sampledServerMB | 10 | +344.326 | 0.788× | 0.788–0.788 | regression |
| review-16384/MetalEngine vs MetalEngine-BF16/startupWarmMS | 10 | +1091.053 | 0.364× | 0.363–0.370 | regression |
| review-16384/MetalEngine vs MetalEngine-BF16/teardownMS | 10 | +0.230 | 0.982× | 0.933–1.014 | inconclusive |
| review-16384/MetalEngine vs MetalEngine-BF16/wallMS | 10 | -490.818 | 1.072× | 1.058–1.082 | improvement |
| review-2049/MLX-Q8 vs MLX-cache/cpuMJ | 20 | -73.000 | 1.014× | 0.999–1.146 | inconclusive |
| review-2049/MLX-Q8 vs MLX-cache/decodeTPS | 20 | +26.958 | 1.316× | 1.315–1.318 | improvement |
| review-2049/MLX-Q8 vs MLX-cache/dramMJ | 20 | -1846.000 | 1.242× | 1.236–1.244 | improvement |
| review-2049/MLX-Q8 vs MLX-cache/energyMJ | 20 | -1743.110 | 1.048× | 1.045–1.061 | improvement |
| review-2049/MLX-Q8 vs MLX-cache/firstMS | 20 | -2.624 | 1.003× | 1.001–1.004 | equivalent |
| review-2049/MLX-Q8 vs MLX-cache/footprintMB | 20 | +364.519 | 0.916× | 0.915–0.916 | regression |
| review-2049/MLX-Q8 vs MLX-cache/gpuMJ | 20 | +252.988 | 0.989× | 0.987–0.990 | equivalent |
| review-2049/MLX-Q8 vs MLX-cache/mjPerToken | 20 | -13.618 | 1.048× | 1.045–1.061 | improvement |
| review-2049/MLX-Q8 vs MLX-cache/p95GapMS | 20 | -2.815 | 1.314× | 1.312–1.323 | improvement |
| review-2049/MLX-Q8 vs MLX-cache/p95MB | 20 | +147.735 | 0.964× | 0.963–0.964 | regression |
| review-2049/MLX-Q8 vs MLX-cache/rssMB | 20 | +0.614 | 1.000× | 0.999–1.000 | equivalent |
| review-2049/MLX-Q8 vs MLX-cache/sampledServerMB | 20 | +147.726 | 0.964× | 0.963–0.965 | regression |
| review-2049/MLX-Q8 vs MLX-cache/startupWarmMS | 20 | +34.520 | 0.973× | 0.968–0.986 | inconclusive |
| review-2049/MLX-Q8 vs MLX-cache/teardownMS | 20 | -2.286 | 1.036× | 1.031–1.053 | improvement |
| review-2049/MLX-Q8 vs MLX-cache/wallMS | 20 | -358.453 | 1.177× | 1.175–1.178 | improvement |
| review-2049/MLX-Q8 vs MLX-head/cpuMJ | 20 | +298.000 | 0.945× | 0.926–0.965 | regression |
| review-2049/MLX-Q8 vs MLX-head/decodeTPS | 20 | +0.185 | 1.002× | 1.000–1.004 | equivalent |
| review-2049/MLX-Q8 vs MLX-head/dramMJ | 20 | +147.500 | 0.981× | 0.977–0.984 | equivalent |
| review-2049/MLX-Q8 vs MLX-head/energyMJ | 20 | +801.431 | 0.978× | 0.974–0.985 | equivalent |
| review-2049/MLX-Q8 vs MLX-head/firstMS | 20 | +37.624 | 0.958× | 0.957–0.961 | regression |
| review-2049/MLX-Q8 vs MLX-head/footprintMB | 20 | -2.204 | 1.001× | 1.000–1.001 | equivalent |
| review-2049/MLX-Q8 vs MLX-head/gpuMJ | 20 | +370.724 | 0.984× | 0.982–0.986 | equivalent |
| review-2049/MLX-Q8 vs MLX-head/mjPerToken | 20 | +6.261 | 0.978× | 0.974–0.985 | equivalent |
| review-2049/MLX-Q8 vs MLX-head/p95GapMS | 20 | -0.036 | 1.004× | 0.998–1.009 | equivalent |
| review-2049/MLX-Q8 vs MLX-head/p95MB | 20 | +125.747 | 0.969× | 0.969–0.970 | regression |
| review-2049/MLX-Q8 vs MLX-head/rssMB | 20 | +0.254 | 1.000× | 1.000–1.001 | equivalent |
| review-2049/MLX-Q8 vs MLX-head/sampledServerMB | 20 | +128.025 | 0.969× | 0.969–0.969 | regression |
| review-2049/MLX-Q8 vs MLX-head/startupWarmMS | 20 | +0.960 | 0.999× | 0.996–1.005 | equivalent |
| review-2049/MLX-Q8 vs MLX-head/teardownMS | 20 | -0.354 | 1.006× | 0.984–1.029 | equivalent |
| review-2049/MLX-Q8 vs MLX-head/wallMS | 20 | +35.060 | 0.983× | 0.981–0.984 | equivalent |
| review-2049/MLX-cache vs MLX-VLM/cpuMJ | 20 | +353.000 | 0.934× | 0.866–0.949 | regression |
| review-2049/MLX-cache vs MLX-VLM/decodeTPS | 20 | +0.122 | 1.001× | 0.999–1.003 | equivalent |
| review-2049/MLX-cache vs MLX-VLM/dramMJ | 20 | +181.000 | 0.981× | 0.979–0.983 | equivalent |
| review-2049/MLX-cache vs MLX-VLM/energyMJ | 20 | +1023.559 | 0.973× | 0.963–0.978 | inconclusive |
| review-2049/MLX-cache vs MLX-VLM/firstMS | 20 | +37.623 | 0.958× | 0.956–0.960 | regression |
| review-2049/MLX-cache vs MLX-VLM/footprintMB | 20 | +127.934 | 0.968× | 0.968–0.968 | regression |
| review-2049/MLX-cache vs MLX-VLM/gpuMJ | 20 | +487.397 | 0.979× | 0.976–0.982 | equivalent |
| review-2049/MLX-cache vs MLX-VLM/mjPerToken | 20 | +7.997 | 0.973× | 0.963–0.978 | inconclusive |
| review-2049/MLX-cache vs MLX-VLM/p95GapMS | 20 | -0.024 | 1.002× | 0.996–1.005 | equivalent |
| review-2049/MLX-cache vs MLX-VLM/p95MB | 20 | +125.575 | 0.968× | 0.968–0.969 | regression |
| review-2049/MLX-cache vs MLX-VLM/rssMB | 20 | +0.164 | 1.000× | 1.000–1.001 | equivalent |
| review-2049/MLX-cache vs MLX-VLM/sampledServerMB | 20 | +127.926 | 0.968× | 0.968–0.968 | regression |
| review-2049/MLX-cache vs MLX-VLM/startupWarmMS | 20 | +4.261 | 0.997× | 0.989–1.011 | equivalent |
| review-2049/MLX-cache vs MLX-VLM/teardownMS | 20 | +0.597 | 0.991× | 0.982–1.002 | equivalent |
| review-2049/MLX-cache vs MLX-VLM/wallMS | 20 | +35.509 | 0.985× | 0.984–0.986 | equivalent |
| review-2049/MLX-head vs MLX-VLM/cpuMJ | 20 | -90.000 | 1.017× | 1.002–1.023 | equivalent |
| review-2049/MLX-head vs MLX-VLM/decodeTPS | 20 | +26.739 | 1.314× | 1.312–1.315 | improvement |
| review-2049/MLX-head vs MLX-VLM/dramMJ | 20 | -1801.000 | 1.241× | 1.237–1.244 | improvement |
| review-2049/MLX-head vs MLX-VLM/energyMJ | 20 | -1510.205 | 1.043× | 1.040–1.044 | improvement |
| review-2049/MLX-head vs MLX-VLM/firstMS | 20 | -1.367 | 1.002× | 1.001–1.003 | equivalent |
| review-2049/MLX-head vs MLX-VLM/footprintMB | 20 | +494.715 | 0.886× | 0.885–0.886 | regression |
| review-2049/MLX-head vs MLX-VLM/gpuMJ | 20 | +382.146 | 0.983× | 0.982–0.985 | equivalent |
| review-2049/MLX-head vs MLX-VLM/mjPerToken | 20 | -11.798 | 1.043× | 1.040–1.044 | improvement |
| review-2049/MLX-head vs MLX-VLM/p95GapMS | 20 | -2.822 | 1.313× | 1.309–1.317 | improvement |
| review-2049/MLX-head vs MLX-VLM/p95MB | 20 | +147.587 | 0.963× | 0.963–0.963 | regression |
| review-2049/MLX-head vs MLX-VLM/rssMB | 20 | +0.180 | 1.000× | 0.999–1.000 | equivalent |
| review-2049/MLX-head vs MLX-VLM/sampledServerMB | 20 | +147.595 | 0.963× | 0.963–0.963 | regression |
| review-2049/MLX-head vs MLX-VLM/startupWarmMS | 20 | +34.007 | 0.973× | 0.969–0.983 | inconclusive |
| review-2049/MLX-head vs MLX-VLM/teardownMS | 20 | -1.138 | 1.018× | 1.005–1.029 | equivalent |
| review-2049/MLX-head vs MLX-VLM/wallMS | 20 | -357.722 | 1.179× | 1.178–1.181 | improvement |
| review-2049/MetalEngine vs MetalEngine-BF16/cpuMJ | 20 | -112.000 | 1.129× | 0.986–1.154 | inconclusive |
| review-2049/MetalEngine vs MetalEngine-BF16/decodeTPS | 20 | +26.770 | 1.298× | 1.296–1.301 | improvement |
| review-2049/MetalEngine vs MetalEngine-BF16/dramMJ | 20 | -1760.500 | 1.316× | 1.309–1.318 | improvement |
| review-2049/MetalEngine vs MetalEngine-BF16/energyMJ | 20 | -2522.725 | 1.089× | 1.077–1.092 | improvement |
| review-2049/MetalEngine vs MetalEngine-BF16/firstMS | 20 | -14.622 | 1.025× | 1.024–1.027 | equivalent |
| review-2049/MetalEngine vs MetalEngine-BF16/footprintMB | 20 | +344.335 | 0.788× | 0.788–0.788 | regression |
| review-2049/MetalEngine vs MetalEngine-BF16/gpuMJ | 20 | -650.415 | 1.030× | 1.028–1.032 | inconclusive |
| review-2049/MetalEngine vs MetalEngine-BF16/mjPerToken | 20 | -19.709 | 1.089× | 1.077–1.092 | improvement |
| review-2049/MetalEngine vs MetalEngine-BF16/p95GapMS | 20 | -2.570 | 1.297× | 1.292–1.300 | improvement |
| review-2049/MetalEngine vs MetalEngine-BF16/p95MB | 20 | +344.326 | 0.787× | 0.787–0.787 | regression |
| review-2049/MetalEngine vs MetalEngine-BF16/rssMB | 20 | +344.130 | 0.732× | 0.732–0.732 | regression |
| review-2049/MetalEngine vs MetalEngine-BF16/sampledServerMB | 20 | +344.326 | 0.787× | 0.787–0.787 | regression |
| review-2049/MetalEngine vs MetalEngine-BF16/startupWarmMS | 20 | +1101.316 | 0.361× | 0.361–0.366 | regression |
| review-2049/MetalEngine vs MetalEngine-BF16/teardownMS | 20 | +1.425 | 0.920× | 0.892–0.960 | regression |
| review-2049/MetalEngine vs MetalEngine-BF16/wallMS | 20 | -339.510 | 1.204× | 1.202–1.206 | improvement |
| review-256/MLX-Q8 vs MLX-cache/cpuMJ | 20 | -98.000 | 1.020× | 1.010–1.052 | inconclusive |
| review-256/MLX-Q8 vs MLX-cache/decodeTPS | 20 | +27.764 | 1.320× | 1.318–1.323 | improvement |
| review-256/MLX-Q8 vs MLX-cache/dramMJ | 20 | -1823.500 | 1.353× | 1.349–1.356 | improvement |
| review-256/MLX-Q8 vs MLX-cache/energyMJ | 20 | -1693.324 | 1.080× | 1.077–1.090 | improvement |
| review-256/MLX-Q8 vs MLX-cache/firstMS | 20 | -2.941 | 1.024× | 1.019–1.029 | equivalent |
| review-256/MLX-Q8 vs MLX-cache/footprintMB | 20 | +1240.482 | 0.713× | 0.712–0.713 | regression |
| review-256/MLX-Q8 vs MLX-cache/gpuMJ | 20 | +223.644 | 0.981× | 0.976–0.985 | equivalent |
| review-256/MLX-Q8 vs MLX-cache/mjPerToken | 20 | -13.229 | 1.080× | 1.077–1.090 | improvement |
| review-256/MLX-Q8 vs MLX-cache/p95GapMS | 20 | -2.811 | 1.319× | 1.312–1.324 | improvement |
| review-256/MLX-Q8 vs MLX-cache/p95MB | 20 | +153.068 | 0.952× | 0.952–0.953 | regression |
| review-256/MLX-Q8 vs MLX-cache/rssMB | 20 | +0.877 | 1.000× | 0.999–1.001 | equivalent |
| review-256/MLX-Q8 vs MLX-cache/sampledServerMB | 20 | +147.669 | 0.954× | 0.953–0.955 | regression |
| review-256/MLX-Q8 vs MLX-cache/startupWarmMS | 20 | +33.411 | 0.974× | 0.968–0.981 | inconclusive |
| review-256/MLX-Q8 vs MLX-cache/teardownMS | 20 | -2.563 | 1.041× | 1.017–1.048 | inconclusive |
| review-256/MLX-Q8 vs MLX-cache/wallMS | 20 | -359.420 | 1.291× | 1.289–1.294 | improvement |
| review-256/MLX-Q8 vs MLX-head/cpuMJ | 20 | +241.500 | 0.950× | 0.944–0.970 | inconclusive |
| review-256/MLX-Q8 vs MLX-head/decodeTPS | 20 | -0.469 | 0.996× | 0.993–0.997 | equivalent |
| review-256/MLX-Q8 vs MLX-head/dramMJ | 20 | -5.000 | 1.001× | 0.997–1.003 | equivalent |
| review-256/MLX-Q8 vs MLX-head/energyMJ | 20 | +314.745 | 0.985× | 0.980–0.990 | equivalent |
| review-256/MLX-Q8 vs MLX-head/firstMS | 20 | +1.125 | 0.991× | 0.986–0.994 | equivalent |
| review-256/MLX-Q8 vs MLX-head/footprintMB | 20 | -1.991 | 1.000× | 1.000–1.001 | equivalent |
| review-256/MLX-Q8 vs MLX-head/gpuMJ | 20 | +79.469 | 0.993× | 0.992–0.995 | equivalent |
| review-256/MLX-Q8 vs MLX-head/mjPerToken | 20 | +2.459 | 0.985× | 0.980–0.990 | equivalent |
| review-256/MLX-Q8 vs MLX-head/p95GapMS | 20 | +0.031 | 0.996× | 0.989–1.001 | equivalent |
| review-256/MLX-Q8 vs MLX-head/p95MB | 20 | -15.557 | 1.005× | 1.005–1.005 | equivalent |
| review-256/MLX-Q8 vs MLX-head/rssMB | 20 | +0.106 | 1.000× | 0.999–1.000 | equivalent |
| review-256/MLX-Q8 vs MLX-head/sampledServerMB | 20 | -13.533 | 1.004× | 1.004–1.004 | equivalent |
| review-256/MLX-Q8 vs MLX-head/startupWarmMS | 20 | +3.132 | 0.998× | 0.992–1.000 | equivalent |
| review-256/MLX-Q8 vs MLX-head/teardownMS | 20 | -0.382 | 1.006× | 0.988–1.036 | inconclusive |
| review-256/MLX-Q8 vs MLX-head/wallMS | 20 | +5.570 | 0.995× | 0.993–0.996 | equivalent |
| review-256/MLX-cache vs MLX-VLM/cpuMJ | 20 | +230.000 | 0.953× | 0.945–0.967 | regression |
| review-256/MLX-cache vs MLX-VLM/decodeTPS | 20 | -0.343 | 0.996× | 0.994–0.998 | equivalent |
| review-256/MLX-cache vs MLX-VLM/dramMJ | 20 | -3.000 | 1.000× | 0.998–1.003 | equivalent |
| review-256/MLX-cache vs MLX-VLM/energyMJ | 20 | +267.126 | 0.988× | 0.984–0.996 | equivalent |
| review-256/MLX-cache vs MLX-VLM/firstMS | 20 | +1.025 | 0.992× | 0.989–0.995 | equivalent |
| review-256/MLX-cache vs MLX-VLM/footprintMB | 20 | -13.746 | 1.004× | 1.004–1.005 | equivalent |
| review-256/MLX-cache vs MLX-VLM/gpuMJ | 20 | +79.291 | 0.993× | 0.992–0.997 | equivalent |
| review-256/MLX-cache vs MLX-VLM/mjPerToken | 20 | +2.087 | 0.988× | 0.984–0.996 | equivalent |
| review-256/MLX-cache vs MLX-VLM/p95GapMS | 20 | +0.036 | 0.997× | 0.995–1.002 | equivalent |
| review-256/MLX-cache vs MLX-VLM/p95MB | 20 | -18.186 | 1.006× | 1.006–1.006 | equivalent |
| review-256/MLX-cache vs MLX-VLM/rssMB | 20 | +0.745 | 1.000× | 0.999–1.000 | equivalent |
| review-256/MLX-cache vs MLX-VLM/sampledServerMB | 20 | -13.746 | 1.004× | 1.004–1.005 | equivalent |
| review-256/MLX-cache vs MLX-VLM/startupWarmMS | 20 | +1.846 | 0.999× | 0.989–1.004 | equivalent |
| review-256/MLX-cache vs MLX-VLM/teardownMS | 20 | +0.390 | 0.994× | 0.981–0.999 | equivalent |
| review-256/MLX-cache vs MLX-VLM/wallMS | 20 | +6.507 | 0.996× | 0.993–0.997 | equivalent |
| review-256/MLX-head vs MLX-VLM/cpuMJ | 20 | -107.500 | 1.023× | 1.016–1.051 | inconclusive |
| review-256/MLX-head vs MLX-VLM/decodeTPS | 20 | +27.910 | 1.320× | 1.319–1.325 | improvement |
| review-256/MLX-head vs MLX-VLM/dramMJ | 20 | -1825.000 | 1.352× | 1.350–1.358 | improvement |
| review-256/MLX-head vs MLX-VLM/energyMJ | 20 | -1738.465 | 1.082× | 1.078–1.089 | improvement |
| review-256/MLX-head vs MLX-VLM/firstMS | 20 | -3.043 | 1.026× | 1.022–1.028 | equivalent |
| review-256/MLX-head vs MLX-VLM/footprintMB | 20 | +1228.857 | 0.716× | 0.715–0.716 | regression |
| review-256/MLX-head vs MLX-VLM/gpuMJ | 20 | +205.949 | 0.982× | 0.978–0.985 | equivalent |
| review-256/MLX-head vs MLX-VLM/mjPerToken | 20 | -13.582 | 1.082× | 1.078–1.089 | improvement |
| review-256/MLX-head vs MLX-VLM/p95GapMS | 20 | -2.797 | 1.317× | 1.314–1.320 | improvement |
| review-256/MLX-head vs MLX-VLM/p95MB | 20 | +149.881 | 0.954× | 0.953–0.954 | regression |
| review-256/MLX-head vs MLX-VLM/rssMB | 20 | +0.172 | 1.000× | 1.000–1.000 | equivalent |
| review-256/MLX-head vs MLX-VLM/sampledServerMB | 20 | +147.538 | 0.955× | 0.954–0.955 | regression |
| review-256/MLX-head vs MLX-VLM/startupWarmMS | 20 | +36.652 | 0.972× | 0.967–0.978 | inconclusive |
| review-256/MLX-head vs MLX-VLM/teardownMS | 20 | -1.410 | 1.022× | 0.990–1.031 | inconclusive |
| review-256/MLX-head vs MLX-VLM/wallMS | 20 | -357.503 | 1.292× | 1.289–1.296 | improvement |
| review-256/MetalEngine vs MetalEngine-BF16/cpuMJ | 20 | -119.000 | 1.202× | 1.143–1.317 | improvement |
| review-256/MetalEngine vs MetalEngine-BF16/decodeTPS | 20 | +27.541 | 1.302× | 1.301–1.306 | improvement |
| review-256/MetalEngine vs MetalEngine-BF16/dramMJ | 20 | -1702.500 | 1.347× | 1.344–1.351 | improvement |
| review-256/MetalEngine vs MetalEngine-BF16/energyMJ | 20 | -2370.761 | 1.133× | 1.132–1.139 | improvement |
| review-256/MetalEngine vs MetalEngine-BF16/firstMS | 20 | -2.999 | 1.037× | 1.034–1.039 | improvement |
| review-256/MetalEngine vs MetalEngine-BF16/footprintMB | 20 | +344.277 | 0.781× | 0.781–0.781 | regression |
| review-256/MetalEngine vs MetalEngine-BF16/gpuMJ | 20 | -539.675 | 1.044× | 1.042–1.046 | improvement |
| review-256/MetalEngine vs MetalEngine-BF16/mjPerToken | 20 | -18.522 | 1.133× | 1.132–1.139 | improvement |
| review-256/MetalEngine vs MetalEngine-BF16/p95GapMS | 20 | -2.562 | 1.303× | 1.300–1.309 | improvement |
| review-256/MetalEngine vs MetalEngine-BF16/p95MB | 20 | +344.294 | 0.781× | 0.781–0.781 | regression |
| review-256/MetalEngine vs MetalEngine-BF16/rssMB | 20 | +344.089 | 0.731× | 0.731–0.731 | regression |
| review-256/MetalEngine vs MetalEngine-BF16/sampledServerMB | 20 | +344.277 | 0.781× | 0.781–0.781 | regression |
| review-256/MetalEngine vs MetalEngine-BF16/startupWarmMS | 20 | +1090.140 | 0.366× | 0.363–0.369 | regression |
| review-256/MetalEngine vs MetalEngine-BF16/teardownMS | 20 | +0.987 | 0.939× | 0.901–0.951 | regression |
| review-256/MetalEngine vs MetalEngine-BF16/wallMS | 20 | -326.801 | 1.284× | 1.282–1.287 | improvement |
| review-32585/MLX-Q8 vs MLX-cache/cpuMJ | 10 | -310.500 | 1.015× | 0.977–1.031 | inconclusive |
| review-32585/MLX-Q8 vs MLX-cache/decodeTPS | 10 | +11.239 | 1.193× | 1.191–1.195 | improvement |
| review-32585/MLX-Q8 vs MLX-cache/dramMJ | 10 | -1744.500 | 1.023× | 1.020–1.028 | equivalent |
| review-32585/MLX-Q8 vs MLX-cache/energyMJ | 10 | -1772.286 | 1.005× | 1.002–1.010 | equivalent |
| review-32585/MLX-Q8 vs MLX-cache/firstMS | 10 | +1.717 | 1.000× | 0.999–1.002 | equivalent |
| review-32585/MLX-Q8 vs MLX-cache/footprintMB | 10 | +148.202 | 0.978× | 0.978–0.978 | equivalent |
| review-32585/MLX-Q8 vs MLX-cache/gpuMJ | 10 | +196.362 | 0.999× | 0.998–1.005 | equivalent |
| review-32585/MLX-Q8 vs MLX-cache/mjPerToken | 10 | -13.846 | 1.005× | 1.002–1.010 | equivalent |
| review-32585/MLX-Q8 vs MLX-cache/p95GapMS | 10 | -2.810 | 1.195× | 1.177–1.198 | improvement |
| review-32585/MLX-Q8 vs MLX-cache/p95MB | 10 | +148.202 | 0.978× | 0.977–0.978 | equivalent |
| review-32585/MLX-Q8 vs MLX-cache/rssMB | 10 | +0.393 | 1.000× | 0.998–1.001 | equivalent |
| review-32585/MLX-Q8 vs MLX-cache/sampledServerMB | 10 | +148.210 | 0.978× | 0.978–0.979 | equivalent |
| review-32585/MLX-Q8 vs MLX-cache/startupWarmMS | 10 | +33.347 | 0.974× | 0.967–0.991 | inconclusive |
| review-32585/MLX-Q8 vs MLX-cache/teardownMS | 10 | -1.519 | 1.023× | 0.718–1.065 | inconclusive |
| review-32585/MLX-Q8 vs MLX-cache/wallMS | 10 | -353.371 | 1.016× | 1.015–1.018 | equivalent |
| review-32585/MLX-Q8 vs MLX-head/cpuMJ | 10 | +4877.500 | 0.771× | 0.742–0.834 | regression |
| review-32585/MLX-Q8 vs MLX-head/decodeTPS | 10 | -15.187 | 0.821× | 0.816–0.826 | regression |
| review-32585/MLX-Q8 vs MLX-head/dramMJ | 10 | +27028.500 | 0.646× | 0.644–0.657 | regression |
| review-32585/MLX-Q8 vs MLX-head/energyMJ | 10 | +66140.642 | 0.827× | 0.821–0.836 | regression |
| review-32585/MLX-Q8 vs MLX-head/firstMS | 10 | +4667.865 | 0.772× | 0.770–0.776 | regression |
| review-32585/MLX-Q8 vs MLX-head/footprintMB | 10 | +1650.745 | 0.759× | 0.758–0.759 | regression |
| review-32585/MLX-Q8 vs MLX-head/gpuMJ | 10 | +34247.377 | 0.880× | 0.875–0.884 | regression |
| review-32585/MLX-Q8 vs MLX-head/mjPerToken | 10 | +516.724 | 0.827× | 0.821–0.836 | regression |
| review-32585/MLX-Q8 vs MLX-head/p95GapMS | 10 | +2.634 | 0.817× | 0.798–0.860 | regression |
| review-32585/MLX-Q8 vs MLX-head/p95MB | 10 | +1827.054 | 0.726× | 0.726–0.726 | regression |
| review-32585/MLX-Q8 vs MLX-head/rssMB | 10 | +0.705 | 1.000× | 0.999–1.000 | equivalent |
| review-32585/MLX-Q8 vs MLX-head/sampledServerMB | 10 | +1650.778 | 0.759× | 0.759–0.759 | regression |
| review-32585/MLX-Q8 vs MLX-head/startupWarmMS | 10 | -12.568 | 1.010× | 0.991–1.039 | inconclusive |
| review-32585/MLX-Q8 vs MLX-head/teardownMS | 10 | +1.564 | 0.976× | 0.741–1.082 | inconclusive |
| review-32585/MLX-Q8 vs MLX-head/wallMS | 10 | +4995.300 | 0.776× | 0.774–0.781 | regression |
| review-32585/MLX-cache vs MLX-VLM/cpuMJ | 10 | +4239.000 | 0.803× | 0.737–0.871 | regression |
| review-32585/MLX-cache vs MLX-VLM/decodeTPS | 10 | -10.225 | 0.850× | 0.848–0.856 | regression |
| review-32585/MLX-cache vs MLX-VLM/dramMJ | 10 | +27025.500 | 0.655× | 0.646–0.664 | regression |
| review-32585/MLX-cache vs MLX-VLM/energyMJ | 10 | +66357.340 | 0.828× | 0.820–0.839 | regression |
| review-32585/MLX-cache vs MLX-VLM/firstMS | 10 | +4671.402 | 0.772× | 0.765–0.774 | regression |
| review-32585/MLX-cache vs MLX-VLM/footprintMB | 10 | +1650.393 | 0.753× | 0.753–0.754 | regression |
| review-32585/MLX-cache vs MLX-VLM/gpuMJ | 10 | +34604.840 | 0.879× | 0.874–0.883 | regression |
| review-32585/MLX-cache vs MLX-VLM/mjPerToken | 10 | +518.417 | 0.828× | 0.820–0.839 | regression |
| review-32585/MLX-cache vs MLX-VLM/p95GapMS | 10 | +2.566 | 0.851× | 0.846–0.886 | regression |
| review-32585/MLX-cache vs MLX-VLM/p95MB | 10 | +1826.726 | 0.720× | 0.720–0.720 | regression |
| review-32585/MLX-cache vs MLX-VLM/rssMB | 10 | +0.590 | 1.000× | 1.000–1.001 | equivalent |
| review-32585/MLX-cache vs MLX-VLM/sampledServerMB | 10 | +1650.393 | 0.754× | 0.754–0.754 | regression |
| review-32585/MLX-cache vs MLX-VLM/startupWarmMS | 10 | +14.264 | 0.989× | 0.976–1.006 | equivalent |
| review-32585/MLX-cache vs MLX-VLM/teardownMS | 10 | +1.254 | 0.981× | 0.958–1.015 | inconclusive |
| review-32585/MLX-cache vs MLX-VLM/wallMS | 10 | +4993.188 | 0.779× | 0.775–0.781 | regression |
| review-32585/MLX-head vs MLX-VLM/cpuMJ | 10 | -671.000 | 1.040× | 1.015–1.069 | inconclusive |
| review-32585/MLX-head vs MLX-VLM/decodeTPS | 10 | +16.337 | 1.239× | 1.231–1.245 | improvement |
| review-32585/MLX-head vs MLX-VLM/dramMJ | 10 | -1617.000 | 1.033× | 1.019–1.040 | inconclusive |
| review-32585/MLX-head vs MLX-VLM/energyMJ | 10 | -2159.931 | 1.007× | 1.002–1.010 | equivalent |
| review-32585/MLX-head vs MLX-VLM/firstMS | 10 | +62.482 | 0.996× | 0.987–1.004 | equivalent |
| review-32585/MLX-head vs MLX-VLM/footprintMB | 10 | +147.522 | 0.972× | 0.971–0.972 | equivalent |
| review-32585/MLX-head vs MLX-VLM/gpuMJ | 10 | +266.109 | 0.999× | 0.994–1.003 | equivalent |
| review-32585/MLX-head vs MLX-VLM/mjPerToken | 10 | -16.874 | 1.007× | 1.002–1.010 | equivalent |
| review-32585/MLX-head vs MLX-VLM/p95GapMS | 10 | -2.790 | 1.235× | 1.198–1.289 | improvement |
| review-32585/MLX-head vs MLX-VLM/p95MB | 10 | +147.612 | 0.969× | 0.969–0.970 | inconclusive |
| review-32585/MLX-head vs MLX-VLM/rssMB | 10 | +0.238 | 1.000× | 0.999–1.001 | equivalent |
| review-32585/MLX-head vs MLX-VLM/sampledServerMB | 10 | +147.505 | 0.972× | 0.971–0.972 | equivalent |
| review-32585/MLX-head vs MLX-VLM/startupWarmMS | 10 | +56.354 | 0.957× | 0.942–0.979 | inconclusive |
| review-32585/MLX-head vs MLX-VLM/teardownMS | 10 | +0.534 | 0.992× | 0.877–1.055 | inconclusive |
| review-32585/MLX-head vs MLX-VLM/wallMS | 10 | -284.363 | 1.016× | 1.011–1.024 | equivalent |
| review-32585/MetalEngine vs MetalEngine-BF16/cpuMJ | 10 | -276.500 | 1.037× | 0.988–1.346 | inconclusive |
| review-32585/MetalEngine vs MetalEngine-BF16/decodeTPS | 10 | +19.956 | 1.256× | 1.246–1.273 | improvement |
| review-32585/MetalEngine vs MetalEngine-BF16/dramMJ | 10 | -2398.500 | 1.117× | 1.089–1.188 | improvement |
| review-32585/MetalEngine vs MetalEngine-BF16/energyMJ | 10 | -5101.583 | 1.018× | 0.990–1.050 | inconclusive |
| review-32585/MetalEngine vs MetalEngine-BF16/firstMS | 10 | -66.329 | 1.005× | 0.973–1.057 | inconclusive |
| review-32585/MetalEngine vs MetalEngine-BF16/footprintMB | 10 | +344.310 | 0.788× | 0.788–0.788 | regression |
| review-32585/MetalEngine vs MetalEngine-BF16/gpuMJ | 10 | -2827.083 | 1.012× | 0.962–1.040 | inconclusive |
| review-32585/MetalEngine vs MetalEngine-BF16/mjPerToken | 10 | -39.856 | 1.018× | 0.990–1.050 | inconclusive |
| review-32585/MetalEngine vs MetalEngine-BF16/p95GapMS | 10 | -2.605 | 1.251× | 1.232–1.328 | improvement |
| review-32585/MetalEngine vs MetalEngine-BF16/p95MB | 10 | +344.310 | 0.788× | 0.788–0.788 | regression |
| review-32585/MetalEngine vs MetalEngine-BF16/rssMB | 10 | +344.121 | 0.732× | 0.732–0.732 | regression |
| review-32585/MetalEngine vs MetalEngine-BF16/sampledServerMB | 10 | +344.310 | 0.788× | 0.788–0.788 | regression |
| review-32585/MetalEngine vs MetalEngine-BF16/startupWarmMS | 10 | +1087.088 | 0.370× | 0.366–0.373 | regression |
| review-32585/MetalEngine vs MetalEngine-BF16/teardownMS | 10 | +0.886 | 0.940× | 0.890–1.016 | inconclusive |
| review-32585/MetalEngine vs MetalEngine-BF16/wallMS | 10 | -386.378 | 1.025× | 0.998–1.074 | inconclusive |
| review-4096/MLX-Q8 vs MLX-cache/cpuMJ | 10 | -9.000 | 1.001× | 0.863–1.084 | inconclusive |
| review-4096/MLX-Q8 vs MLX-cache/decodeTPS | 10 | +26.513 | 1.313× | 1.307–1.316 | improvement |
| review-4096/MLX-Q8 vs MLX-cache/dramMJ | 10 | -1801.000 | 1.173× | 1.165–1.176 | improvement |
| review-4096/MLX-Q8 vs MLX-cache/energyMJ | 10 | -1563.553 | 1.029× | 1.007–1.042 | inconclusive |
| review-4096/MLX-Q8 vs MLX-cache/firstMS | 10 | +1.317 | 0.999× | 0.997–1.001 | equivalent |
| review-4096/MLX-Q8 vs MLX-cache/footprintMB | 10 | +168.944 | 0.961× | 0.960–0.962 | regression |
| review-4096/MLX-Q8 vs MLX-cache/gpuMJ | 10 | +302.052 | 0.992× | 0.991–0.995 | equivalent |
| review-4096/MLX-Q8 vs MLX-cache/mjPerToken | 10 | -12.215 | 1.029× | 1.007–1.042 | inconclusive |
| review-4096/MLX-Q8 vs MLX-cache/p95GapMS | 10 | -2.833 | 1.314× | 1.296–1.372 | improvement |
| review-4096/MLX-Q8 vs MLX-cache/p95MB | 10 | +147.554 | 0.966× | 0.965–0.966 | regression |
| review-4096/MLX-Q8 vs MLX-cache/rssMB | 10 | -0.303 | 1.000× | 0.999–1.001 | equivalent |
| review-4096/MLX-Q8 vs MLX-cache/sampledServerMB | 10 | +147.481 | 0.966× | 0.965–0.967 | regression |
| review-4096/MLX-Q8 vs MLX-cache/startupWarmMS | 10 | +36.136 | 0.972× | 0.968–0.984 | inconclusive |
| review-4096/MLX-Q8 vs MLX-cache/teardownMS | 10 | -1.838 | 1.030× | 1.011–1.062 | inconclusive |
| review-4096/MLX-Q8 vs MLX-cache/wallMS | 10 | -353.614 | 1.118× | 1.116–1.119 | improvement |
| review-4096/MLX-Q8 vs MLX-head/cpuMJ | 10 | +513.000 | 0.922× | 0.862–0.986 | inconclusive |
| review-4096/MLX-Q8 vs MLX-head/decodeTPS | 10 | +0.716 | 1.006× | 1.003–1.011 | equivalent |
| review-4096/MLX-Q8 vs MLX-head/dramMJ | 10 | +476.500 | 0.954× | 0.941–0.965 | regression |
| review-4096/MLX-Q8 vs MLX-head/energyMJ | 10 | +3618.131 | 0.934× | 0.925–0.955 | regression |
| review-4096/MLX-Q8 vs MLX-head/firstMS | 10 | +145.906 | 0.922× | 0.920–0.925 | regression |
| review-4096/MLX-Q8 vs MLX-head/footprintMB | 10 | -0.369 | 1.000× | 1.000–1.001 | equivalent |
| review-4096/MLX-Q8 vs MLX-head/gpuMJ | 10 | +2505.057 | 0.934× | 0.927–0.939 | regression |
| review-4096/MLX-Q8 vs MLX-head/mjPerToken | 10 | +28.267 | 0.934× | 0.925–0.955 | regression |
| review-4096/MLX-Q8 vs MLX-head/p95GapMS | 10 | -0.065 | 1.007× | 0.990–1.032 | inconclusive |
| review-4096/MLX-Q8 vs MLX-head/p95MB | 10 | +235.110 | 0.945× | 0.945–0.946 | regression |
| review-4096/MLX-Q8 vs MLX-head/rssMB | 10 | +2.630 | 0.999× | 0.998–1.001 | equivalent |
| review-4096/MLX-Q8 vs MLX-head/sampledServerMB | 10 | +227.189 | 0.947× | 0.947–0.948 | regression |
| review-4096/MLX-Q8 vs MLX-head/startupWarmMS | 10 | +8.953 | 0.993× | 0.980–1.006 | equivalent |
| review-4096/MLX-Q8 vs MLX-head/teardownMS | 10 | -0.129 | 1.002× | 0.955–1.071 | inconclusive |
| review-4096/MLX-Q8 vs MLX-head/wallMS | 10 | +137.623 | 0.954× | 0.952–0.956 | regression |
| review-4096/MLX-cache vs MLX-VLM/cpuMJ | 10 | +364.000 | 0.939× | 0.894–1.015 | inconclusive |
| review-4096/MLX-cache vs MLX-VLM/decodeTPS | 10 | +0.191 | 1.002× | 0.998–1.007 | equivalent |
| review-4096/MLX-cache vs MLX-VLM/dramMJ | 10 | +541.000 | 0.956× | 0.954–0.962 | regression |
| review-4096/MLX-cache vs MLX-VLM/energyMJ | 10 | +3327.340 | 0.941× | 0.931–0.951 | regression |
| review-4096/MLX-cache vs MLX-VLM/firstMS | 10 | +142.115 | 0.924× | 0.922–0.925 | regression |
| review-4096/MLX-cache vs MLX-VLM/footprintMB | 10 | +225.362 | 0.946× | 0.946–0.946 | regression |
| review-4096/MLX-cache vs MLX-VLM/gpuMJ | 10 | +2362.042 | 0.937× | 0.934–0.939 | regression |
| review-4096/MLX-cache vs MLX-VLM/mjPerToken | 10 | +25.995 | 0.941× | 0.931–0.951 | regression |
| review-4096/MLX-cache vs MLX-VLM/p95GapMS | 10 | -0.035 | 1.003× | 0.984–1.018 | equivalent |
| review-4096/MLX-cache vs MLX-VLM/p95MB | 10 | +233.226 | 0.944× | 0.943–0.945 | regression |
| review-4096/MLX-cache vs MLX-VLM/rssMB | 10 | -0.057 | 1.000× | 1.000–1.001 | equivalent |
| review-4096/MLX-cache vs MLX-VLM/sampledServerMB | 10 | +225.419 | 0.946× | 0.946–0.947 | regression |
| review-4096/MLX-cache vs MLX-VLM/startupWarmMS | 10 | -0.775 | 1.001× | 0.995–1.003 | equivalent |
| review-4096/MLX-cache vs MLX-VLM/teardownMS | 10 | -0.145 | 1.002× | 0.975–1.014 | equivalent |
| review-4096/MLX-cache vs MLX-VLM/wallMS | 10 | +140.560 | 0.959× | 0.957–0.961 | regression |
| review-4096/MLX-head vs MLX-VLM/cpuMJ | 10 | -241.000 | 1.043× | 0.944–1.134 | inconclusive |
| review-4096/MLX-head vs MLX-VLM/decodeTPS | 10 | +26.075 | 1.309× | 1.297–1.317 | improvement |
| review-4096/MLX-head vs MLX-VLM/dramMJ | 10 | -1847.500 | 1.184× | 1.176–1.188 | improvement |
| review-4096/MLX-head vs MLX-VLM/energyMJ | 10 | -2185.913 | 1.043× | 1.027–1.054 | inconclusive |
| review-4096/MLX-head vs MLX-VLM/firstMS | 10 | -2.858 | 1.002× | 0.996–1.003 | equivalent |
| review-4096/MLX-head vs MLX-VLM/footprintMB | 10 | +393.216 | 0.909× | 0.908–0.909 | regression |
| review-4096/MLX-head vs MLX-VLM/gpuMJ | 10 | +93.873 | 0.997× | 0.990–1.003 | equivalent |
| review-4096/MLX-head vs MLX-VLM/mjPerToken | 10 | -17.077 | 1.043× | 1.027–1.054 | inconclusive |
| review-4096/MLX-head vs MLX-VLM/p95GapMS | 10 | -2.856 | 1.314× | 1.274–1.346 | improvement |
| review-4096/MLX-head vs MLX-VLM/p95MB | 10 | +144.269 | 0.964× | 0.963–0.965 | regression |
| review-4096/MLX-head vs MLX-VLM/rssMB | 10 | -3.318 | 1.001× | 1.000–1.004 | equivalent |
| review-4096/MLX-head vs MLX-VLM/sampledServerMB | 10 | +144.065 | 0.965× | 0.964–0.965 | regression |
| review-4096/MLX-head vs MLX-VLM/startupWarmMS | 10 | +22.780 | 0.982× | 0.970–0.985 | equivalent |
| review-4096/MLX-head vs MLX-VLM/teardownMS | 10 | -2.309 | 1.037× | 0.965–1.078 | inconclusive |
| review-4096/MLX-head vs MLX-VLM/wallMS | 10 | -359.390 | 1.125× | 1.119–1.128 | improvement |
| review-4096/MetalEngine vs MetalEngine-BF16/cpuMJ | 10 | -260.500 | 1.229× | 1.120–1.754 | improvement |
| review-4096/MetalEngine vs MetalEngine-BF16/decodeTPS | 10 | +26.916 | 1.302× | 1.298–1.303 | improvement |
| review-4096/MetalEngine vs MetalEngine-BF16/dramMJ | 10 | -1842.000 | 1.289× | 1.286–1.303 | improvement |
| review-4096/MetalEngine vs MetalEngine-BF16/energyMJ | 10 | -3111.540 | 1.079× | 1.063–1.092 | improvement |
| review-4096/MetalEngine vs MetalEngine-BF16/firstMS | 10 | -28.840 | 1.025× | 1.019–1.031 | inconclusive |
| review-4096/MetalEngine vs MetalEngine-BF16/footprintMB | 10 | +344.326 | 0.788× | 0.788–0.788 | regression |
| review-4096/MetalEngine vs MetalEngine-BF16/gpuMJ | 10 | -754.151 | 1.023× | 1.016–1.041 | inconclusive |
| review-4096/MetalEngine vs MetalEngine-BF16/mjPerToken | 10 | -24.309 | 1.079× | 1.063–1.092 | improvement |
| review-4096/MetalEngine vs MetalEngine-BF16/p95GapMS | 10 | -2.651 | 1.303× | 1.285–1.323 | improvement |
| review-4096/MetalEngine vs MetalEngine-BF16/p95MB | 10 | +344.335 | 0.787× | 0.787–0.788 | regression |
| review-4096/MetalEngine vs MetalEngine-BF16/rssMB | 10 | +344.130 | 0.732× | 0.732–0.732 | regression |
| review-4096/MetalEngine vs MetalEngine-BF16/sampledServerMB | 10 | +344.335 | 0.787× | 0.787–0.788 | regression |
| review-4096/MetalEngine vs MetalEngine-BF16/startupWarmMS | 10 | +1098.687 | 0.362× | 0.359–0.365 | regression |
| review-4096/MetalEngine vs MetalEngine-BF16/teardownMS | 10 | +0.475 | 0.967× | 0.897–1.014 | inconclusive |
| review-4096/MetalEngine vs MetalEngine-BF16/wallMS | 10 | -357.828 | 1.157× | 1.155–1.162 | improvement |
| review-512/MLX-Q8 vs MLX-cache/cpuMJ | 20 | -70.500 | 1.015× | 0.989–1.022 | equivalent |
| review-512/MLX-Q8 vs MLX-cache/decodeTPS | 20 | +27.698 | 1.320× | 1.317–1.323 | improvement |
| review-512/MLX-Q8 vs MLX-cache/dramMJ | 20 | -1829.000 | 1.337× | 1.334–1.341 | improvement |
| review-512/MLX-Q8 vs MLX-cache/energyMJ | 20 | -1672.235 | 1.071× | 1.061–1.075 | improvement |
| review-512/MLX-Q8 vs MLX-cache/firstMS | 20 | -2.631 | 1.012× | 1.010–1.013 | equivalent |
| review-512/MLX-Q8 vs MLX-cache/footprintMB | 20 | +918.282 | 0.787× | 0.787–0.787 | regression |
| review-512/MLX-Q8 vs MLX-cache/gpuMJ | 20 | +217.197 | 0.983× | 0.982–0.985 | equivalent |
| review-512/MLX-Q8 vs MLX-cache/mjPerToken | 20 | -13.064 | 1.071× | 1.061–1.075 | improvement |
| review-512/MLX-Q8 vs MLX-cache/p95GapMS | 20 | -2.825 | 1.321× | 1.312–1.323 | improvement |
| review-512/MLX-Q8 vs MLX-cache/p95MB | 20 | +151.151 | 0.957× | 0.957–0.958 | regression |
| review-512/MLX-Q8 vs MLX-cache/rssMB | 20 | +0.246 | 1.000× | 1.000–1.000 | equivalent |
| review-512/MLX-Q8 vs MLX-cache/sampledServerMB | 20 | +147.513 | 0.959× | 0.958–0.959 | regression |
| review-512/MLX-Q8 vs MLX-cache/startupWarmMS | 20 | +36.646 | 0.972× | 0.966–0.980 | inconclusive |
| review-512/MLX-Q8 vs MLX-cache/teardownMS | 20 | -2.290 | 1.036× | 1.026–1.058 | inconclusive |
| review-512/MLX-Q8 vs MLX-cache/wallMS | 20 | -359.570 | 1.268× | 1.266–1.270 | improvement |
| review-512/MLX-Q8 vs MLX-head/cpuMJ | 20 | +264.000 | 0.946× | 0.937–0.957 | regression |
| review-512/MLX-Q8 vs MLX-head/decodeTPS | 20 | -0.434 | 0.996× | 0.994–0.997 | equivalent |
| review-512/MLX-Q8 vs MLX-head/dramMJ | 20 | -1.500 | 1.000× | 0.999–1.002 | equivalent |
| review-512/MLX-Q8 vs MLX-head/energyMJ | 20 | +397.967 | 0.983× | 0.981–0.988 | equivalent |
| review-512/MLX-Q8 vs MLX-head/firstMS | 20 | +4.363 | 0.981× | 0.979–0.983 | equivalent |
| review-512/MLX-Q8 vs MLX-head/footprintMB | 20 | -2.032 | 1.000× | 1.000–1.001 | equivalent |
| review-512/MLX-Q8 vs MLX-head/gpuMJ | 20 | +99.042 | 0.992× | 0.990–0.994 | equivalent |
| review-512/MLX-Q8 vs MLX-head/mjPerToken | 20 | +3.109 | 0.983× | 0.981–0.988 | equivalent |
| review-512/MLX-Q8 vs MLX-head/p95GapMS | 20 | +0.013 | 0.999× | 0.995–1.002 | equivalent |
| review-512/MLX-Q8 vs MLX-head/p95MB | 20 | +19.956 | 0.994× | 0.994–0.995 | equivalent |
| review-512/MLX-Q8 vs MLX-head/rssMB | 20 | +0.393 | 1.000× | 0.999–1.001 | equivalent |
| review-512/MLX-Q8 vs MLX-head/sampledServerMB | 20 | +18.375 | 0.995× | 0.995–0.995 | equivalent |
| review-512/MLX-Q8 vs MLX-head/startupWarmMS | 20 | +1.724 | 0.999× | 0.991–1.002 | equivalent |
| review-512/MLX-Q8 vs MLX-head/teardownMS | 20 | -0.053 | 1.001× | 0.987–1.026 | equivalent |
| review-512/MLX-Q8 vs MLX-head/wallMS | 20 | +8.295 | 0.994× | 0.992–0.994 | equivalent |
| review-512/MLX-cache vs MLX-VLM/cpuMJ | 20 | +198.000 | 0.959× | 0.948–1.181 | inconclusive |
| review-512/MLX-cache vs MLX-VLM/decodeTPS | 20 | -0.290 | 0.997× | 0.996–1.001 | equivalent |
| review-512/MLX-cache vs MLX-VLM/dramMJ | 20 | -10.500 | 1.001× | 1.000–1.004 | equivalent |
| review-512/MLX-cache vs MLX-VLM/energyMJ | 20 | +221.162 | 0.991× | 0.985–1.026 | equivalent |
| review-512/MLX-cache vs MLX-VLM/firstMS | 20 | +4.396 | 0.981× | 0.980–0.982 | equivalent |
| review-512/MLX-cache vs MLX-VLM/footprintMB | 20 | +18.080 | 0.995× | 0.995–0.996 | equivalent |
| review-512/MLX-cache vs MLX-VLM/gpuMJ | 20 | +135.061 | 0.989× | 0.988–0.993 | equivalent |
| review-512/MLX-cache vs MLX-VLM/mjPerToken | 20 | +1.728 | 0.991× | 0.985–1.026 | equivalent |
| review-512/MLX-cache vs MLX-VLM/p95GapMS | 20 | +0.012 | 0.999× | 0.995–1.028 | equivalent |
| review-512/MLX-cache vs MLX-VLM/p95MB | 20 | +19.464 | 0.994× | 0.994–0.995 | equivalent |
| review-512/MLX-cache vs MLX-VLM/rssMB | 20 | -0.008 | 1.000× | 1.000–1.001 | equivalent |
| review-512/MLX-cache vs MLX-VLM/sampledServerMB | 20 | +18.055 | 0.995× | 0.995–0.996 | equivalent |
| review-512/MLX-cache vs MLX-VLM/startupWarmMS | 20 | +0.936 | 0.999× | 0.989–1.004 | equivalent |
| review-512/MLX-cache vs MLX-VLM/teardownMS | 20 | +0.553 | 0.991× | 0.981–1.004 | equivalent |
| review-512/MLX-cache vs MLX-VLM/wallMS | 20 | +9.363 | 0.994× | 0.994–0.998 | equivalent |
| review-512/MLX-head vs MLX-VLM/cpuMJ | 20 | -99.000 | 1.021× | 0.991–1.029 | equivalent |
| review-512/MLX-head vs MLX-VLM/decodeTPS | 20 | +27.784 | 1.320× | 1.317–1.324 | improvement |
| review-512/MLX-head vs MLX-VLM/dramMJ | 20 | -1828.000 | 1.339× | 1.334–1.342 | improvement |
| review-512/MLX-head vs MLX-VLM/energyMJ | 20 | -1646.569 | 1.072× | 1.065–1.079 | improvement |
| review-512/MLX-head vs MLX-VLM/firstMS | 20 | -2.644 | 1.012× | 1.010–1.014 | equivalent |
| review-512/MLX-head vs MLX-VLM/footprintMB | 20 | +938.516 | 0.783× | 0.783–0.783 | regression |
| review-512/MLX-head vs MLX-VLM/gpuMJ | 20 | +202.386 | 0.984× | 0.979–0.986 | equivalent |
| review-512/MLX-head vs MLX-VLM/mjPerToken | 20 | -12.864 | 1.072× | 1.065–1.079 | improvement |
| review-512/MLX-head vs MLX-VLM/p95GapMS | 20 | -2.811 | 1.321× | 1.298–1.327 | improvement |
| review-512/MLX-head vs MLX-VLM/p95MB | 20 | +149.774 | 0.958× | 0.957–0.958 | regression |
| review-512/MLX-head vs MLX-VLM/rssMB | 20 | -0.106 | 1.000× | 1.000–1.000 | equivalent |
| review-512/MLX-head vs MLX-VLM/sampledServerMB | 20 | +147.374 | 0.958× | 0.958–0.958 | regression |
| review-512/MLX-head vs MLX-VLM/startupWarmMS | 20 | +36.617 | 0.972× | 0.962–0.980 | inconclusive |
| review-512/MLX-head vs MLX-VLM/teardownMS | 20 | -1.459 | 1.023× | 0.994–1.036 | inconclusive |
| review-512/MLX-head vs MLX-VLM/wallMS | 20 | -358.062 | 1.269× | 1.266–1.272 | improvement |
| review-512/MetalEngine vs MetalEngine-BF16/cpuMJ | 20 | -92.500 | 1.143× | 1.130–1.230 | improvement |
| review-512/MetalEngine vs MetalEngine-BF16/decodeTPS | 20 | +27.742 | 1.306× | 1.301–1.309 | improvement |
| review-512/MetalEngine vs MetalEngine-BF16/dramMJ | 20 | -1708.500 | 1.345× | 1.341–1.350 | improvement |
| review-512/MetalEngine vs MetalEngine-BF16/energyMJ | 20 | -2408.727 | 1.127× | 1.124–1.130 | improvement |
| review-512/MetalEngine vs MetalEngine-BF16/firstMS | 20 | -3.127 | 1.023× | 1.021–1.025 | equivalent |
| review-512/MetalEngine vs MetalEngine-BF16/footprintMB | 20 | +344.294 | 0.787× | 0.787–0.787 | regression |
| review-512/MetalEngine vs MetalEngine-BF16/gpuMJ | 20 | -584.441 | 1.043× | 1.043–1.046 | improvement |
| review-512/MetalEngine vs MetalEngine-BF16/mjPerToken | 20 | -18.818 | 1.127× | 1.124–1.130 | improvement |
| review-512/MetalEngine vs MetalEngine-BF16/p95GapMS | 20 | -2.583 | 1.305× | 1.300–1.312 | improvement |
| review-512/MetalEngine vs MetalEngine-BF16/p95MB | 20 | +344.261 | 0.787× | 0.787–0.787 | regression |
| review-512/MetalEngine vs MetalEngine-BF16/rssMB | 20 | +344.130 | 0.731× | 0.731–0.731 | regression |
| review-512/MetalEngine vs MetalEngine-BF16/sampledServerMB | 20 | +344.294 | 0.787× | 0.787–0.787 | regression |
| review-512/MetalEngine vs MetalEngine-BF16/startupWarmMS | 20 | +1092.832 | 0.364× | 0.362–0.366 | regression |
| review-512/MetalEngine vs MetalEngine-BF16/teardownMS | 20 | +1.062 | 0.933× | 0.909–0.965 | regression |
| review-512/MetalEngine vs MetalEngine-BF16/wallMS | 20 | -330.136 | 1.273× | 1.270–1.275 | improvement |
| review-8192/MLX-Q8 vs MLX-cache/cpuMJ | 10 | +26.500 | 0.997× | 0.970–1.032 | inconclusive |
| review-8192/MLX-Q8 vs MLX-cache/decodeTPS | 10 | +24.023 | 1.295× | 1.290–1.301 | improvement |
| review-8192/MLX-Q8 vs MLX-cache/dramMJ | 10 | -1796.500 | 1.106× | 1.101–1.113 | improvement |
| review-8192/MLX-Q8 vs MLX-cache/energyMJ | 10 | -1506.727 | 1.016× | 1.007–1.021 | equivalent |
| review-8192/MLX-Q8 vs MLX-cache/firstMS | 10 | +7.238 | 0.998× | 0.996–1.001 | equivalent |
| review-8192/MLX-Q8 vs MLX-cache/footprintMB | 10 | +145.809 | 0.969× | 0.968–0.969 | regression |
| review-8192/MLX-Q8 vs MLX-cache/gpuMJ | 10 | +528.490 | 0.992× | 0.988–1.000 | equivalent |
| review-8192/MLX-Q8 vs MLX-cache/mjPerToken | 10 | -11.771 | 1.016× | 1.007–1.021 | equivalent |
| review-8192/MLX-Q8 vs MLX-cache/p95GapMS | 10 | -2.830 | 1.297× | 1.257–1.323 | improvement |
| review-8192/MLX-Q8 vs MLX-cache/p95MB | 10 | +145.809 | 0.968× | 0.968–0.969 | regression |
| review-8192/MLX-Q8 vs MLX-cache/rssMB | 10 | -0.754 | 1.000× | 0.997–1.001 | equivalent |
| review-8192/MLX-Q8 vs MLX-cache/sampledServerMB | 10 | +145.818 | 0.969× | 0.968–0.969 | regression |
| review-8192/MLX-Q8 vs MLX-cache/startupWarmMS | 10 | +30.808 | 0.976× | 0.965–0.986 | inconclusive |
| review-8192/MLX-Q8 vs MLX-cache/teardownMS | 10 | -2.730 | 1.044× | 1.022–1.268 | inconclusive |
| review-8192/MLX-Q8 vs MLX-cache/wallMS | 10 | -350.980 | 1.069× | 1.066–1.070 | improvement |
| review-8192/MLX-Q8 vs MLX-head/cpuMJ | 10 | +17.500 | 0.998× | 0.846–1.029 | inconclusive |
| review-8192/MLX-Q8 vs MLX-head/decodeTPS | 10 | -0.258 | 0.998× | 0.993–0.999 | equivalent |
| review-8192/MLX-Q8 vs MLX-head/dramMJ | 10 | +1734.500 | 0.898× | 0.889–0.913 | regression |
| review-8192/MLX-Q8 vs MLX-head/energyMJ | 10 | +7337.321 | 0.921× | 0.911–0.931 | regression |
| review-8192/MLX-Q8 vs MLX-head/firstMS | 10 | +390.439 | 0.900× | 0.895–0.903 | regression |
| review-8192/MLX-Q8 vs MLX-head/footprintMB | 10 | +312.664 | 0.933× | 0.932–0.933 | regression |
| review-8192/MLX-Q8 vs MLX-head/gpuMJ | 10 | +5439.708 | 0.920× | 0.912–0.924 | regression |
| review-8192/MLX-Q8 vs MLX-head/mjPerToken | 10 | +57.323 | 0.921× | 0.911–0.931 | regression |
| review-8192/MLX-Q8 vs MLX-head/p95GapMS | 10 | +0.062 | 0.994× | 0.972–1.002 | equivalent |
| review-8192/MLX-Q8 vs MLX-head/p95MB | 10 | +466.477 | 0.899× | 0.898–0.899 | regression |
| review-8192/MLX-Q8 vs MLX-head/rssMB | 10 | -3.203 | 1.001× | 0.996–1.001 | equivalent |
| review-8192/MLX-Q8 vs MLX-head/sampledServerMB | 10 | +459.055 | 0.901× | 0.900–0.901 | regression |
| review-8192/MLX-Q8 vs MLX-head/startupWarmMS | 10 | +1.687 | 0.999× | 0.989–1.014 | equivalent |
| review-8192/MLX-Q8 vs MLX-head/teardownMS | 10 | -0.074 | 1.001× | 0.987–1.040 | inconclusive |
| review-8192/MLX-Q8 vs MLX-head/wallMS | 10 | +392.258 | 0.923× | 0.918–0.926 | regression |
| review-8192/MLX-cache vs MLX-VLM/cpuMJ | 10 | +130.500 | 0.984× | 0.908–1.051 | inconclusive |
| review-8192/MLX-cache vs MLX-VLM/decodeTPS | 10 | -0.205 | 0.997× | 0.995–1.002 | equivalent |
| review-8192/MLX-cache vs MLX-VLM/dramMJ | 10 | +1715.500 | 0.908× | 0.900–0.915 | regression |
| review-8192/MLX-cache vs MLX-VLM/energyMJ | 10 | +7453.789 | 0.921× | 0.913–0.930 | regression |
| review-8192/MLX-cache vs MLX-VLM/firstMS | 10 | +384.933 | 0.901× | 0.898–0.905 | regression |
| review-8192/MLX-cache vs MLX-VLM/footprintMB | 10 | +462.791 | 0.897× | 0.897–0.897 | regression |
| review-8192/MLX-cache vs MLX-VLM/gpuMJ | 10 | +5410.142 | 0.919× | 0.914–0.925 | regression |
| review-8192/MLX-cache vs MLX-VLM/mjPerToken | 10 | +58.233 | 0.921× | 0.913–0.930 | regression |
| review-8192/MLX-cache vs MLX-VLM/p95GapMS | 10 | +0.034 | 0.997× | 0.981–1.006 | equivalent |
| review-8192/MLX-cache vs MLX-VLM/p95MB | 10 | +486.687 | 0.891× | 0.891–0.892 | regression |
| review-8192/MLX-cache vs MLX-VLM/rssMB | 10 | +0.401 | 1.000× | 0.999–1.003 | equivalent |
| review-8192/MLX-cache vs MLX-VLM/sampledServerMB | 10 | +462.758 | 0.897× | 0.897–0.897 | regression |
| review-8192/MLX-cache vs MLX-VLM/startupWarmMS | 10 | +3.777 | 0.997× | 0.985–1.004 | equivalent |
| review-8192/MLX-cache vs MLX-VLM/teardownMS | 10 | +0.151 | 0.998× | 0.853–1.018 | inconclusive |
| review-8192/MLX-cache vs MLX-VLM/wallMS | 10 | +390.441 | 0.929× | 0.925–0.932 | regression |
| review-8192/MLX-head vs MLX-VLM/cpuMJ | 10 | -189.000 | 1.024× | 0.942–1.088 | inconclusive |
| review-8192/MLX-head vs MLX-VLM/decodeTPS | 10 | +24.380 | 1.299× | 1.293–1.301 | improvement |
| review-8192/MLX-head vs MLX-VLM/dramMJ | 10 | -1769.000 | 1.116× | 1.107–1.130 | improvement |
| review-8192/MLX-head vs MLX-VLM/energyMJ | 10 | -1535.027 | 1.018× | 1.005–1.033 | inconclusive |
| review-8192/MLX-head vs MLX-VLM/firstMS | 10 | +2.102 | 0.999× | 0.997–1.002 | equivalent |
| review-8192/MLX-head vs MLX-VLM/footprintMB | 10 | +293.954 | 0.932× | 0.931–0.932 | regression |
| review-8192/MLX-head vs MLX-VLM/gpuMJ | 10 | +315.856 | 0.995× | 0.985–1.006 | equivalent |
| review-8192/MLX-head vs MLX-VLM/mjPerToken | 10 | -11.992 | 1.018× | 1.005–1.033 | inconclusive |
| review-8192/MLX-head vs MLX-VLM/p95GapMS | 10 | -2.886 | 1.303× | 1.290–1.310 | improvement |
| review-8192/MLX-head vs MLX-VLM/p95MB | 10 | +164.151 | 0.961× | 0.960–0.961 | regression |
| review-8192/MLX-head vs MLX-VLM/rssMB | 10 | -0.000 | 1.000× | 0.999–1.003 | equivalent |
| review-8192/MLX-head vs MLX-VLM/sampledServerMB | 10 | +148.161 | 0.965× | 0.964–0.965 | regression |
| review-8192/MLX-head vs MLX-VLM/startupWarmMS | 10 | +37.303 | 0.971× | 0.960–0.981 | inconclusive |
| review-8192/MLX-head vs MLX-VLM/teardownMS | 10 | -2.839 | 1.046× | 1.001–1.064 | inconclusive |
| review-8192/MLX-head vs MLX-VLM/wallMS | 10 | -358.728 | 1.076× | 1.074–1.077 | improvement |
| review-8192/MetalEngine vs MetalEngine-BF16/cpuMJ | 10 | -175.500 | 1.122× | 0.891–1.689 | inconclusive |
| review-8192/MetalEngine vs MetalEngine-BF16/decodeTPS | 10 | +24.932 | 1.285× | 1.282–1.291 | improvement |
| review-8192/MetalEngine vs MetalEngine-BF16/dramMJ | 10 | -1904.000 | 1.236× | 1.223–1.250 | improvement |
| review-8192/MetalEngine vs MetalEngine-BF16/energyMJ | 10 | -2504.508 | 1.037× | 1.020–1.054 | inconclusive |
| review-8192/MetalEngine vs MetalEngine-BF16/firstMS | 10 | -47.223 | 1.019× | 1.009–1.025 | equivalent |
| review-8192/MetalEngine vs MetalEngine-BF16/footprintMB | 10 | +344.310 | 0.788× | 0.788–0.788 | regression |
| review-8192/MetalEngine vs MetalEngine-BF16/gpuMJ | 10 | -221.101 | 1.004× | 0.994–1.019 | equivalent |
| review-8192/MetalEngine vs MetalEngine-BF16/mjPerToken | 10 | -19.566 | 1.037× | 1.020–1.054 | inconclusive |
| review-8192/MetalEngine vs MetalEngine-BF16/p95GapMS | 10 | -2.539 | 1.282× | 1.269–1.290 | improvement |
| review-8192/MetalEngine vs MetalEngine-BF16/p95MB | 10 | +344.310 | 0.788× | 0.788–0.788 | regression |
| review-8192/MetalEngine vs MetalEngine-BF16/rssMB | 10 | +344.130 | 0.732× | 0.732–0.732 | regression |
| review-8192/MetalEngine vs MetalEngine-BF16/sampledServerMB | 10 | +344.310 | 0.788× | 0.788–0.788 | regression |
| review-8192/MetalEngine vs MetalEngine-BF16/startupWarmMS | 10 | +1095.471 | 0.363× | 0.359–0.367 | regression |
| review-8192/MetalEngine vs MetalEngine-BF16/teardownMS | 10 | +0.189 | 0.987× | 0.908–1.014 | inconclusive |
| review-8192/MetalEngine vs MetalEngine-BF16/wallMS | 10 | -370.769 | 1.101× | 1.094–1.108 | improvement |
| text-code/MLX-Q8 vs MLX-cache/cpuMJ | 20 | -146.500 | 1.031× | 1.017–1.062 | inconclusive |
| text-code/MLX-Q8 vs MLX-cache/decodeTPS | 20 | +28.071 | 1.322× | 1.320–1.324 | improvement |
| text-code/MLX-Q8 vs MLX-cache/dramMJ | 20 | -1830.500 | 1.365× | 1.363–1.369 | improvement |
| text-code/MLX-Q8 vs MLX-cache/energyMJ | 20 | -1828.877 | 1.094× | 1.085–1.101 | improvement |
| text-code/MLX-Q8 vs MLX-cache/firstMS | 20 | -3.547 | 1.096× | 1.090–1.101 | improvement |
| text-code/MLX-Q8 vs MLX-cache/footprintMB | 20 | +1662.976 | 0.615× | 0.615–0.615 | regression |
| text-code/MLX-Q8 vs MLX-cache/gpuMJ | 20 | +188.517 | 0.981× | 0.978–0.984 | equivalent |
| text-code/MLX-Q8 vs MLX-cache/mjPerToken | 20 | -14.288 | 1.094× | 1.085–1.101 | improvement |
| text-code/MLX-Q8 vs MLX-cache/p95GapMS | 20 | -2.811 | 1.322× | 1.317–1.326 | improvement |
| text-code/MLX-Q8 vs MLX-cache/p95MB | 20 | +147.464 | 0.946× | 0.945–0.947 | regression |
| text-code/MLX-Q8 vs MLX-cache/rssMB | 20 | +0.434 | 1.000× | 0.999–1.001 | equivalent |
| text-code/MLX-Q8 vs MLX-cache/sampledServerMB | 20 | +147.571 | 0.947× | 0.946–0.948 | regression |
| text-code/MLX-Q8 vs MLX-cache/startupWarmMS | 20 | +35.383 | 0.973× | 0.970–0.982 | inconclusive |
| text-code/MLX-Q8 vs MLX-cache/teardownMS | 20 | -1.644 | 1.026× | 0.902–1.051 | inconclusive |
| text-code/MLX-Q8 vs MLX-cache/wallMS | 20 | -359.611 | 1.315× | 1.313–1.317 | improvement |
| text-code/MLX-Q8 vs MLX-head/cpuMJ | 20 | +196.500 | 0.958× | 0.940–0.987 | inconclusive |
| text-code/MLX-Q8 vs MLX-head/decodeTPS | 20 | -0.609 | 0.995× | 0.992–0.996 | equivalent |
| text-code/MLX-Q8 vs MLX-head/dramMJ | 20 | -1.000 | 1.000× | 0.998–1.001 | equivalent |
| text-code/MLX-Q8 vs MLX-head/energyMJ | 20 | +280.230 | 0.986× | 0.980–0.996 | equivalent |
| text-code/MLX-Q8 vs MLX-head/firstMS | 20 | +0.878 | 0.976× | 0.973–0.983 | equivalent |
| text-code/MLX-Q8 vs MLX-head/footprintMB | 20 | -2.064 | 1.000× | 1.000–1.001 | equivalent |
| text-code/MLX-Q8 vs MLX-head/gpuMJ | 20 | +72.612 | 0.993× | 0.991–0.997 | equivalent |
| text-code/MLX-Q8 vs MLX-head/mjPerToken | 20 | +2.189 | 0.986× | 0.980–0.996 | equivalent |
| text-code/MLX-Q8 vs MLX-head/p95GapMS | 20 | +0.042 | 0.995× | 0.991–0.998 | equivalent |
| text-code/MLX-Q8 vs MLX-head/p95MB | 20 | -1.008 | 1.000× | 1.000–1.000 | equivalent |
| text-code/MLX-Q8 vs MLX-head/rssMB | 20 | +1.335 | 1.000× | 0.999–1.000 | equivalent |
| text-code/MLX-Q8 vs MLX-head/sampledServerMB | 20 | -2.523 | 1.001× | 1.000–1.001 | equivalent |
| text-code/MLX-Q8 vs MLX-head/startupWarmMS | 20 | -1.635 | 1.001× | 0.993–1.006 | equivalent |
| text-code/MLX-Q8 vs MLX-head/teardownMS | 20 | +2.947 | 0.957× | 0.834–1.007 | inconclusive |
| text-code/MLX-Q8 vs MLX-head/wallMS | 20 | +6.958 | 0.994× | 0.991–0.995 | equivalent |
| text-code/MLX-cache vs MLX-VLM/cpuMJ | 20 | +240.500 | 0.950× | 0.947–0.958 | regression |
| text-code/MLX-cache vs MLX-VLM/decodeTPS | 20 | -0.416 | 0.995× | 0.994–0.996 | equivalent |
| text-code/MLX-cache vs MLX-VLM/dramMJ | 20 | -2.000 | 1.000× | 0.998–1.001 | equivalent |
| text-code/MLX-cache vs MLX-VLM/energyMJ | 20 | +307.691 | 0.986× | 0.985–0.989 | equivalent |
| text-code/MLX-cache vs MLX-VLM/firstMS | 20 | +0.256 | 0.994× | 0.991–0.997 | equivalent |
| text-code/MLX-cache vs MLX-VLM/footprintMB | 20 | -0.229 | 1.000× | 1.000–1.000 | equivalent |
| text-code/MLX-cache vs MLX-VLM/gpuMJ | 20 | +68.356 | 0.993× | 0.991–0.999 | equivalent |
| text-code/MLX-cache vs MLX-VLM/mjPerToken | 20 | +2.404 | 0.986× | 0.985–0.989 | equivalent |
| text-code/MLX-cache vs MLX-VLM/p95GapMS | 20 | +0.057 | 0.995× | 0.993–0.996 | equivalent |
| text-code/MLX-cache vs MLX-VLM/p95MB | 20 | -0.729 | 1.000× | 0.999–1.000 | equivalent |
| text-code/MLX-cache vs MLX-VLM/rssMB | 20 | +2.793 | 0.999× | 0.998–1.000 | equivalent |
| text-code/MLX-cache vs MLX-VLM/sampledServerMB | 20 | -3.457 | 1.001× | 1.000–1.001 | equivalent |
| text-code/MLX-cache vs MLX-VLM/startupWarmMS | 20 | -5.889 | 1.005× | 0.990–1.010 | equivalent |
| text-code/MLX-cache vs MLX-VLM/teardownMS | 20 | +0.470 | 0.993× | 0.986–1.000 | equivalent |
| text-code/MLX-cache vs MLX-VLM/wallMS | 20 | +7.237 | 0.995× | 0.994–0.996 | equivalent |
| text-code/MLX-head vs MLX-VLM/cpuMJ | 20 | -134.500 | 1.030× | 1.021–1.040 | inconclusive |
| text-code/MLX-head vs MLX-VLM/decodeTPS | 20 | +28.383 | 1.324× | 1.321–1.326 | improvement |
| text-code/MLX-head vs MLX-VLM/dramMJ | 20 | -1833.500 | 1.367× | 1.364–1.371 | improvement |
| text-code/MLX-head vs MLX-VLM/energyMJ | 20 | -1762.881 | 1.090× | 1.088–1.098 | improvement |
| text-code/MLX-head vs MLX-VLM/firstMS | 20 | -4.101 | 1.113× | 1.110–1.116 | improvement |
| text-code/MLX-head vs MLX-VLM/footprintMB | 20 | +1663.754 | 0.615× | 0.615–0.615 | regression |
| text-code/MLX-head vs MLX-VLM/gpuMJ | 20 | +199.013 | 0.980× | 0.977–0.985 | equivalent |
| text-code/MLX-head vs MLX-VLM/mjPerToken | 20 | -13.773 | 1.090× | 1.088–1.098 | improvement |
| text-code/MLX-head vs MLX-VLM/p95GapMS | 20 | -2.820 | 1.325× | 1.322–1.329 | improvement |
| text-code/MLX-head vs MLX-VLM/p95MB | 20 | +147.464 | 0.946× | 0.946–0.946 | regression |
| text-code/MLX-head vs MLX-VLM/rssMB | 20 | +0.385 | 1.000× | 0.999–1.000 | equivalent |
| text-code/MLX-head vs MLX-VLM/sampledServerMB | 20 | +146.489 | 0.948× | 0.947–0.948 | regression |
| text-code/MLX-head vs MLX-VLM/startupWarmMS | 20 | +33.722 | 0.974× | 0.962–0.982 | inconclusive |
| text-code/MLX-head vs MLX-VLM/teardownMS | 20 | -1.547 | 1.025× | 1.020–1.038 | inconclusive |
| text-code/MLX-head vs MLX-VLM/wallMS | 20 | -360.999 | 1.318× | 1.314–1.319 | improvement |
| text-code/MetalEngine vs MetalEngine-BF16/cpuMJ | 20 | -117.500 | 1.204× | 1.183–1.550 | improvement |
| text-code/MetalEngine vs MetalEngine-BF16/decodeTPS | 20 | +27.697 | 1.306× | 1.303–1.308 | improvement |
| text-code/MetalEngine vs MetalEngine-BF16/dramMJ | 20 | -1720.000 | 1.356× | 1.353–1.361 | improvement |
| text-code/MetalEngine vs MetalEngine-BF16/energyMJ | 20 | -2450.699 | 1.144× | 1.142–1.157 | improvement |
| text-code/MetalEngine vs MetalEngine-BF16/firstMS | 20 | -2.556 | 1.068× | 1.067–1.071 | improvement |
| text-code/MetalEngine vs MetalEngine-BF16/footprintMB | 20 | +344.351 | 0.775× | 0.775–0.775 | regression |
| text-code/MetalEngine vs MetalEngine-BF16/gpuMJ | 20 | -587.923 | 1.051× | 1.047–1.052 | improvement |
| text-code/MetalEngine vs MetalEngine-BF16/mjPerToken | 20 | -19.146 | 1.144× | 1.142–1.157 | improvement |
| text-code/MetalEngine vs MetalEngine-BF16/p95GapMS | 20 | -2.582 | 1.301× | 1.297–1.312 | improvement |
| text-code/MetalEngine vs MetalEngine-BF16/p95MB | 20 | +344.310 | 0.775× | 0.775–0.775 | regression |
| text-code/MetalEngine vs MetalEngine-BF16/rssMB | 20 | +344.113 | 0.731× | 0.731–0.731 | regression |
| text-code/MetalEngine vs MetalEngine-BF16/sampledServerMB | 20 | +344.310 | 0.775× | 0.775–0.775 | regression |
| text-code/MetalEngine vs MetalEngine-BF16/startupWarmMS | 20 | +1089.666 | 0.363× | 0.361–0.365 | regression |
| text-code/MetalEngine vs MetalEngine-BF16/teardownMS | 20 | +1.763 | 0.886× | 0.864–0.935 | regression |
| text-code/MetalEngine vs MetalEngine-BF16/wallMS | 20 | -329.779 | 1.298× | 1.295–1.300 | improvement |
| text-explain/MLX-Q8 vs MLX-cache/cpuMJ | 20 | -85.500 | 1.018× | 1.004–1.031 | inconclusive |
| text-explain/MLX-Q8 vs MLX-cache/decodeTPS | 20 | +28.222 | 1.324× | 1.320–1.326 | improvement |
| text-explain/MLX-Q8 vs MLX-cache/dramMJ | 20 | -1829.500 | 1.366× | 1.363–1.369 | improvement |
| text-explain/MLX-Q8 vs MLX-cache/energyMJ | 20 | -1694.619 | 1.086× | 1.081–1.088 | improvement |
| text-explain/MLX-Q8 vs MLX-cache/firstMS | 20 | -3.637 | 1.087× | 1.084–1.090 | improvement |
| text-explain/MLX-Q8 vs MLX-cache/footprintMB | 20 | +1664.180 | 0.615× | 0.615–0.615 | regression |
| text-explain/MLX-Q8 vs MLX-cache/gpuMJ | 20 | +234.539 | 0.977× | 0.975–0.981 | equivalent |
| text-explain/MLX-Q8 vs MLX-cache/mjPerToken | 20 | -13.239 | 1.086× | 1.081–1.088 | improvement |
| text-explain/MLX-Q8 vs MLX-cache/p95GapMS | 20 | -2.871 | 1.330× | 1.319–1.338 | improvement |
| text-explain/MLX-Q8 vs MLX-cache/p95MB | 20 | +149.365 | 0.945× | 0.945–0.946 | regression |
| text-explain/MLX-Q8 vs MLX-cache/rssMB | 20 | +3.203 | 0.999× | 0.999–1.000 | equivalent |
| text-explain/MLX-Q8 vs MLX-cache/sampledServerMB | 20 | +149.332 | 0.947× | 0.946–0.947 | regression |
| text-explain/MLX-Q8 vs MLX-cache/startupWarmMS | 20 | +37.728 | 0.971× | 0.965–0.974 | inconclusive |
| text-explain/MLX-Q8 vs MLX-cache/teardownMS | 20 | -1.615 | 1.025× | 1.016–1.041 | inconclusive |
| text-explain/MLX-Q8 vs MLX-cache/wallMS | 20 | -360.549 | 1.314× | 1.311–1.317 | improvement |
| text-explain/MLX-Q8 vs MLX-head/cpuMJ | 20 | +199.000 | 0.958× | 0.939–1.021 | inconclusive |
| text-explain/MLX-Q8 vs MLX-head/decodeTPS | 20 | -0.454 | 0.996× | 0.994–0.998 | equivalent |
| text-explain/MLX-Q8 vs MLX-head/dramMJ | 20 | -8.000 | 1.002× | 0.999–1.005 | equivalent |
| text-explain/MLX-Q8 vs MLX-head/energyMJ | 20 | +234.252 | 0.988× | 0.981–1.005 | equivalent |
| text-explain/MLX-Q8 vs MLX-head/firstMS | 20 | +0.611 | 0.986× | 0.983–0.989 | equivalent |
| text-explain/MLX-Q8 vs MLX-head/footprintMB | 20 | -1.892 | 1.000× | 1.000–1.001 | equivalent |
| text-explain/MLX-Q8 vs MLX-head/gpuMJ | 20 | +73.156 | 0.993× | 0.990–0.994 | equivalent |
| text-explain/MLX-Q8 vs MLX-head/mjPerToken | 20 | +1.830 | 0.988× | 0.981–1.005 | equivalent |
| text-explain/MLX-Q8 vs MLX-head/p95GapMS | 20 | +0.023 | 0.997× | 0.995–1.005 | equivalent |
| text-explain/MLX-Q8 vs MLX-head/p95MB | 20 | -0.795 | 1.000× | 1.000–1.000 | equivalent |
| text-explain/MLX-Q8 vs MLX-head/rssMB | 20 | +1.442 | 0.999× | 0.999–1.000 | equivalent |
| text-explain/MLX-Q8 vs MLX-head/sampledServerMB | 20 | -4.366 | 1.002× | 1.001–1.002 | equivalent |
| text-explain/MLX-Q8 vs MLX-head/startupWarmMS | 20 | +6.136 | 0.995× | 0.990–1.002 | equivalent |
| text-explain/MLX-Q8 vs MLX-head/teardownMS | 20 | -0.988 | 1.016× | 1.000–1.024 | equivalent |
| text-explain/MLX-Q8 vs MLX-head/wallMS | 20 | +4.714 | 0.996× | 0.994–0.999 | equivalent |
| text-explain/MLX-cache vs MLX-VLM/cpuMJ | 20 | +217.000 | 0.954× | 0.950–0.973 | inconclusive |
| text-explain/MLX-cache vs MLX-VLM/decodeTPS | 20 | -0.294 | 0.997× | 0.994–0.998 | equivalent |
| text-explain/MLX-cache vs MLX-VLM/dramMJ | 20 | -16.500 | 1.002× | 1.000–1.003 | equivalent |
| text-explain/MLX-cache vs MLX-VLM/energyMJ | 20 | +237.276 | 0.989× | 0.986–0.992 | equivalent |
| text-explain/MLX-cache vs MLX-VLM/firstMS | 20 | +0.172 | 0.996× | 0.994–1.000 | equivalent |
| text-explain/MLX-cache vs MLX-VLM/footprintMB | 20 | -0.270 | 1.000× | 1.000–1.000 | equivalent |
| text-explain/MLX-cache vs MLX-VLM/gpuMJ | 20 | +49.699 | 0.995× | 0.993–0.998 | equivalent |
| text-explain/MLX-cache vs MLX-VLM/mjPerToken | 20 | +1.854 | 0.989× | 0.986–0.992 | equivalent |
| text-explain/MLX-cache vs MLX-VLM/p95GapMS | 20 | +0.026 | 0.998× | 0.994–1.002 | equivalent |
| text-explain/MLX-cache vs MLX-VLM/p95MB | 20 | -1.114 | 1.000× | 1.000–1.001 | equivalent |
| text-explain/MLX-cache vs MLX-VLM/rssMB | 20 | +0.688 | 1.000× | 1.000–1.000 | equivalent |
| text-explain/MLX-cache vs MLX-VLM/sampledServerMB | 20 | -4.653 | 1.002× | 1.002–1.002 | equivalent |
| text-explain/MLX-cache vs MLX-VLM/startupWarmMS | 20 | +1.000 | 0.999× | 0.992–1.006 | equivalent |
| text-explain/MLX-cache vs MLX-VLM/teardownMS | 20 | -0.152 | 1.002× | 0.993–1.033 | inconclusive |
| text-explain/MLX-cache vs MLX-VLM/wallMS | 20 | +5.261 | 0.997× | 0.994–0.998 | equivalent |
| text-explain/MLX-head vs MLX-VLM/cpuMJ | 20 | -85.000 | 1.019× | 1.006–1.032 | inconclusive |
| text-explain/MLX-head vs MLX-VLM/decodeTPS | 20 | +28.355 | 1.325× | 1.322–1.327 | improvement |
| text-explain/MLX-head vs MLX-VLM/dramMJ | 20 | -1834.000 | 1.368× | 1.364–1.370 | improvement |
| text-explain/MLX-head vs MLX-VLM/energyMJ | 20 | -1722.567 | 1.087× | 1.080–1.094 | improvement |
| text-explain/MLX-head vs MLX-VLM/firstMS | 20 | -4.105 | 1.099× | 1.096–1.102 | improvement |
| text-explain/MLX-head vs MLX-VLM/footprintMB | 20 | +1663.738 | 0.615× | 0.615–0.615 | regression |
| text-explain/MLX-head vs MLX-VLM/gpuMJ | 20 | +196.351 | 0.980× | 0.978–0.983 | equivalent |
| text-explain/MLX-head vs MLX-VLM/mjPerToken | 20 | -13.458 | 1.087× | 1.080–1.094 | improvement |
| text-explain/MLX-head vs MLX-VLM/p95GapMS | 20 | -2.829 | 1.326× | 1.316–1.330 | improvement |
| text-explain/MLX-head vs MLX-VLM/p95MB | 20 | +147.661 | 0.946× | 0.945–0.946 | regression |
| text-explain/MLX-head vs MLX-VLM/rssMB | 20 | +0.377 | 1.000× | 0.999–1.000 | equivalent |
| text-explain/MLX-head vs MLX-VLM/sampledServerMB | 20 | +147.636 | 0.948× | 0.947–0.948 | regression |
| text-explain/MLX-head vs MLX-VLM/startupWarmMS | 20 | +37.052 | 0.971× | 0.966–0.979 | inconclusive |
| text-explain/MLX-head vs MLX-VLM/teardownMS | 20 | -1.005 | 1.016× | 0.994–1.060 | inconclusive |
| text-explain/MLX-head vs MLX-VLM/wallMS | 20 | -361.151 | 1.317× | 1.312–1.318 | improvement |
| text-explain/MetalEngine vs MetalEngine-BF16/cpuMJ | 20 | -107.500 | 1.187× | 0.945–1.240 | inconclusive |
| text-explain/MetalEngine vs MetalEngine-BF16/decodeTPS | 20 | +27.662 | 1.304× | 1.301–1.307 | improvement |
| text-explain/MetalEngine vs MetalEngine-BF16/dramMJ | 20 | -1710.500 | 1.356× | 1.350–1.360 | improvement |
| text-explain/MetalEngine vs MetalEngine-BF16/energyMJ | 20 | -2348.834 | 1.141× | 1.129–1.149 | improvement |
| text-explain/MetalEngine vs MetalEngine-BF16/firstMS | 20 | -2.868 | 1.110× | 1.103–1.112 | improvement |
| text-explain/MetalEngine vs MetalEngine-BF16/footprintMB | 20 | +344.310 | 0.777× | 0.777–0.777 | regression |
| text-explain/MetalEngine vs MetalEngine-BF16/gpuMJ | 20 | -579.052 | 1.051× | 1.047–1.054 | improvement |
| text-explain/MetalEngine vs MetalEngine-BF16/mjPerToken | 20 | -18.350 | 1.141× | 1.129–1.149 | improvement |
| text-explain/MetalEngine vs MetalEngine-BF16/p95GapMS | 20 | -2.563 | 1.302× | 1.292–1.303 | improvement |
| text-explain/MetalEngine vs MetalEngine-BF16/p95MB | 20 | +344.318 | 0.777× | 0.777–0.777 | regression |
| text-explain/MetalEngine vs MetalEngine-BF16/rssMB | 20 | +344.113 | 0.731× | 0.731–0.731 | regression |
| text-explain/MetalEngine vs MetalEngine-BF16/sampledServerMB | 20 | +344.310 | 0.777× | 0.777–0.777 | regression |
| text-explain/MetalEngine vs MetalEngine-BF16/startupWarmMS | 20 | +1093.326 | 0.363× | 0.361–0.366 | regression |
| text-explain/MetalEngine vs MetalEngine-BF16/teardownMS | 20 | +1.672 | 0.903× | 0.868–0.931 | regression |
| text-explain/MetalEngine vs MetalEngine-BF16/wallMS | 20 | -330.388 | 1.299× | 1.296–1.303 | improvement |

### Continuous vs serial HTTP and native vs Ollama speech

Positive deltas mean larger values. Ratios above one favor the candidate.

| Case / metric | n | Delta | Ratio | 95% interval | Result |
|---|---:|---:|---:|---:|---|
| http/continuous/four/burstTPS | 10 | +130.540 | 2.370× | 2.314–2.723 | improvement |
| http/continuous/four/client0/first_ms | 10 | -1452.705 | 17.298× | 10.680–33.677 | improvement |
| http/continuous/four/client0/max_ms | 10 | +30.825 | 0.244× | 0.224–0.334 | regression |
| http/continuous/four/client0/p95_ms | 10 | +7.710 | 0.609× | 0.565–0.718 | regression |
| http/continuous/four/client0/total_ms | 10 | -858.770 | 1.537× | 1.246–1.779 | improvement |
| http/continuous/four/client1/first_ms | 10 | -1986.100 | 19.530× | 1.155–26.674 | improvement |
| http/continuous/four/client1/max_ms | 10 | +30.440 | 0.239× | 0.221–0.422 | regression |
| http/continuous/four/client1/p95_ms | 10 | +6.735 | 0.653× | 0.550–0.717 | regression |
| http/continuous/four/client1/total_ms | 10 | -1513.740 | 1.992× | 0.604–2.469 | inconclusive |
| http/continuous/four/client2/first_ms | 10 | -2276.955 | 18.007× | 5.867–46.036 | improvement |
| http/continuous/four/client2/max_ms | 10 | +19.680 | 0.440× | 0.248–0.592 | regression |
| http/continuous/four/client2/p95_ms | 10 | +7.375 | 0.603× | 0.562–0.718 | regression |
| http/continuous/four/client2/total_ms | 10 | -1683.805 | 2.216× | 1.355–2.363 | improvement |
| http/continuous/four/client3/first_ms | 10 | -0.165 | 1.005× | 0.437–32.360 | inconclusive |
| http/continuous/four/client3/max_ms | 10 | +29.930 | 0.259× | 0.225–0.499 | regression |
| http/continuous/four/client3/p95_ms | 10 | +6.735 | 0.664× | 0.590–0.742 | regression |
| http/continuous/four/client3/total_ms | 10 | +377.890 | 0.690× | 0.597–1.480 | inconclusive |
| http/continuous/four/fairness | 10 | +0.239 | 1.313× | 1.304–1.381 | improvement |
| http/continuous/four/lastFirstMS | 10 | -2892.220 | 18.007× | 17.021–21.879 | improvement |
| http/continuous/four/maxGapMS | 10 | +30.660 | 0.259× | 0.232–0.313 | regression |
| http/continuous/four/worstP95MS | 10 | +6.920 | 0.651× | 0.603–0.759 | regression |
| http/continuous/late/client0/first_ms | 10 | +0.640 | 0.982× | 0.962–1.045 | inconclusive |
| http/continuous/late/client0/max_ms | 10 | +74.365 | 0.134× | 0.127–0.144 | regression |
| http/continuous/late/client0/p95_ms | 10 | +66.455 | 0.142× | 0.137–0.147 | regression |
| http/continuous/late/client0/total_ms | 10 | +1742.735 | 0.432× | 0.419–0.453 | regression |
| http/continuous/late/client1/first_ms | 10 | -1233.350 | 1.558× | 1.515–1.619 | improvement |
| http/continuous/late/client1/total_ms | 10 | -1232.525 | 1.555× | 1.512–1.615 | improvement |
| http/continuous/late/incomingFirstMS | 10 | -1233.350 | 1.558× | 1.515–1.619 | improvement |
| http/continuous/late/maxGapMS | 10 | +74.365 | 0.134× | 0.127–0.144 | regression |
| http/continuous/late/worstP95MS | 10 | +66.455 | 0.142× | 0.137–0.147 | regression |
| speech/native/1/firstMS | 10 | -35.469 | 2.003× | 1.995–2.025 | improvement |
| speech/native/1/realtime | 10 | +0.728 | 1.139× | 1.124–1.149 | improvement |
| speech/native/1/seconds | 10 | -0.064 | 1.104× | 1.049–1.195 | improvement |
| speech/native/10/firstMS | 10 | -51.221 | 2.119× | 2.111–2.147 | improvement |
| speech/native/10/realtime | 10 | +0.562 | 1.102× | 1.091–1.124 | improvement |
| speech/native/10/seconds | 10 | -0.260 | 1.109× | 1.074–1.149 | improvement |
| speech/native/11/firstMS | 10 | -52.104 | 2.142× | 2.135–2.222 | improvement |
| speech/native/11/realtime | 10 | +0.546 | 1.098× | 1.093–1.104 | improvement |
| speech/native/11/seconds | 10 | -0.289 | 1.108× | 1.088–1.154 | improvement |
| speech/native/12/firstMS | 10 | -69.486 | 2.313× | 2.300–2.346 | improvement |
| speech/native/12/realtime | 10 | +0.591 | 1.106× | 1.097–1.110 | improvement |
| speech/native/12/seconds | 10 | -0.484 | 1.135× | 1.063–2.143 | improvement |
| speech/native/2/firstMS | 10 | -35.275 | 1.991× | 1.982–2.070 | improvement |
| speech/native/2/realtime | 10 | +0.725 | 1.139× | 1.120–1.146 | improvement |
| speech/native/2/seconds | 10 | -0.094 | 1.154× | 1.101–1.195 | improvement |
| speech/native/3/firstMS | 10 | -35.024 | 1.990× | 1.974–2.044 | improvement |
| speech/native/3/realtime | 10 | +0.748 | 1.146× | 1.139–1.159 | improvement |
| speech/native/3/seconds | 10 | -0.087 | 1.180× | 1.111–1.255 | improvement |
| speech/native/4/firstMS | 10 | -35.118 | 1.995× | 1.988–2.065 | improvement |
| speech/native/4/realtime | 10 | +0.778 | 1.153× | 1.140–1.164 | improvement |
| speech/native/4/seconds | 10 | -0.069 | 1.148× | 1.115–1.180 | improvement |
| speech/native/5/firstMS | 10 | -35.061 | 1.997× | 1.983–2.037 | improvement |
| speech/native/5/realtime | 10 | +0.707 | 1.138× | 1.134–1.158 | improvement |
| speech/native/5/seconds | 10 | -0.087 | 1.195× | 1.118–1.242 | improvement |
| speech/native/6/firstMS | 10 | -35.292 | 1.998× | 1.980–2.043 | improvement |
| speech/native/6/realtime | 10 | +0.739 | 1.145× | 1.135–1.159 | improvement |
| speech/native/6/seconds | 10 | -0.064 | 1.137× | 1.081–1.181 | improvement |
| speech/native/7/firstMS | 10 | -35.350 | 1.994× | 1.979–2.061 | improvement |
| speech/native/7/realtime | 10 | +0.740 | 1.148× | 1.139–1.191 | improvement |
| speech/native/7/seconds | 10 | -0.089 | 1.230× | 1.127–1.306 | improvement |
| speech/native/8/firstMS | 10 | -35.113 | 1.981× | 1.974–2.046 | improvement |
| speech/native/8/realtime | 10 | +0.605 | 1.112× | 1.106–1.140 | improvement |
| speech/native/8/seconds | 10 | -0.196 | 1.218× | 1.125–1.252 | improvement |
| speech/native/9/firstMS | 10 | -35.269 | 1.975× | 1.956–2.001 | improvement |
| speech/native/9/realtime | 10 | +0.581 | 1.106× | 1.099–1.117 | improvement |
| speech/native/9/seconds | 10 | -0.149 | 1.121× | 1.072–1.141 | improvement |

### Measurements

Successful latency counts only correct answers. p95 requires 40 trials. Diagnostic aggregates count as a single observation.

| Case / engine / metric | n | Median | p95 |
|---|---:|---:|---:|
| asr-negation/MLX-Q8/cpuMJ | 10 | 745.500 | — |
| asr-negation/MLX-Q8/dramMJ | 10 | 706.500 | — |
| asr-negation/MLX-Q8/energyMJ | 10 | 3344.736 | — |
| asr-negation/MLX-Q8/footprintMB | 10 | 4318.260 | — |
| asr-negation/MLX-Q8/gpuMJ | 10 | 1892.753 | — |
| asr-negation/MLX-Q8/p95MB | 10 | 2922.310 | — |
| asr-negation/MLX-Q8/rssMB | 10 | 2695.422 | — |
| asr-negation/MLX-Q8/sampledServerMB | 10 | 2932.305 | — |
| asr-negation/MLX-Q8/startupWarmMS | 10 | 1294.702 | — |
| asr-negation/MLX-Q8/successfulWallMS | 10 | 198.118 | — |
| asr-negation/MLX-Q8/teardownMS | 10 | 65.568 | — |
| asr-negation/MLX-Q8/wallMS | 10 | 198.118 | — |
| asr-negation/MLX-VLM/cpuMJ | 10 | 735.500 | — |
| asr-negation/MLX-VLM/dramMJ | 10 | 931.000 | — |
| asr-negation/MLX-VLM/energyMJ | 10 | 3532.442 | — |
| asr-negation/MLX-VLM/footprintMB | 10 | 2784.128 | — |
| asr-negation/MLX-VLM/gpuMJ | 10 | 1869.330 | — |
| asr-negation/MLX-VLM/p95MB | 10 | 2783.300 | — |
| asr-negation/MLX-VLM/rssMB | 10 | 2695.848 | — |
| asr-negation/MLX-VLM/sampledServerMB | 10 | 2793.778 | — |
| asr-negation/MLX-VLM/startupWarmMS | 10 | 1261.392 | — |
| asr-negation/MLX-VLM/successfulWallMS | 10 | 237.501 | — |
| asr-negation/MLX-VLM/teardownMS | 10 | 65.656 | — |
| asr-negation/MLX-VLM/wallMS | 10 | 237.501 | — |
| asr-negation/MetalEngine/cpuMJ | 10 | 305.000 | — |
| asr-negation/MetalEngine/dramMJ | 10 | 828.500 | — |
| asr-negation/MetalEngine/energyMJ | 10 | 2943.499 | — |
| asr-negation/MetalEngine/footprintMB | 10 | 968.124 | — |
| asr-negation/MetalEngine/gpuMJ | 10 | 1804.554 | — |
| asr-negation/MetalEngine/p95MB | 10 | 968.116 | — |
| asr-negation/MetalEngine/rssMB | 10 | 959.480 | — |
| asr-negation/MetalEngine/sampledServerMB | 10 | 968.124 | — |
| asr-negation/MetalEngine/startupWarmMS | 10 | 516.336 | — |
| asr-negation/MetalEngine/successfulWallMS | 10 | 223.167 | — |
| asr-negation/MetalEngine/teardownMS | 10 | 16.041 | — |
| asr-negation/MetalEngine/wallMS | 10 | 223.167 | — |
| asr-negation/Ollama/cpuMJ | 10 | 570.500 | — |
| asr-negation/Ollama/dramMJ | 10 | 942.000 | — |
| asr-negation/Ollama/energyMJ | 10 | 4064.723 | — |
| asr-negation/Ollama/footprintMB | 10 | 2737.859 | — |
| asr-negation/Ollama/gpuMJ | 10 | 2551.135 | — |
| asr-negation/Ollama/p95MB | 10 | 2720.967 | — |
| asr-negation/Ollama/rssMB | 10 | 2377.761 | — |
| asr-negation/Ollama/sampledServerMB | 10 | 2733.592 | — |
| asr-negation/Ollama/startupWarmMS | 10 | 726.315 | — |
| asr-negation/Ollama/successfulWallMS | 10 | 274.075 | — |
| asr-negation/Ollama/teardownMS | 10 | 12.034 | — |
| asr-negation/Ollama/wallMS | 10 | 274.075 | — |
| asr-paused/MLX-Q8/cpuMJ | 10 | 1068.500 | — |
| asr-paused/MLX-Q8/dramMJ | 10 | 1095.000 | — |
| asr-paused/MLX-Q8/energyMJ | 10 | 4864.363 | — |
| asr-paused/MLX-Q8/footprintMB | 10 | 4322.815 | — |
| asr-paused/MLX-Q8/gpuMJ | 10 | 2682.966 | — |
| asr-paused/MLX-Q8/p95MB | 10 | 3119.533 | — |
| asr-paused/MLX-Q8/rssMB | 10 | 2702.664 | — |
| asr-paused/MLX-Q8/sampledServerMB | 10 | 3129.724 | — |
| asr-paused/MLX-Q8/startupWarmMS | 10 | 1291.374 | — |
| asr-paused/MLX-Q8/successfulWallMS | 10 | 290.281 | — |
| asr-paused/MLX-Q8/teardownMS | 10 | 63.258 | — |
| asr-paused/MLX-Q8/wallMS | 10 | 290.281 | — |
| asr-paused/MLX-VLM/cpuMJ | 10 | 1059.000 | — |
| asr-paused/MLX-VLM/dramMJ | 10 | 1441.500 | — |
| asr-paused/MLX-VLM/energyMJ | 10 | 5140.659 | — |
| asr-paused/MLX-VLM/footprintMB | 10 | 2982.366 | — |
| asr-paused/MLX-VLM/gpuMJ | 10 | 2639.659 | — |
| asr-paused/MLX-VLM/p95MB | 10 | 2982.366 | — |
| asr-paused/MLX-VLM/rssMB | 10 | 2699.043 | — |
| asr-paused/MLX-VLM/sampledServerMB | 10 | 2992.041 | — |
| asr-paused/MLX-VLM/startupWarmMS | 10 | 1253.462 | — |
| asr-paused/MLX-VLM/successfulWallMS | 10 | 353.714 | — |
| asr-paused/MLX-VLM/teardownMS | 10 | 65.880 | — |
| asr-paused/MLX-VLM/wallMS | 10 | 353.714 | — |
| asr-paused/MetalEngine/cpuMJ | 10 | 431.500 | — |
| asr-paused/MetalEngine/dramMJ | 10 | 1311.000 | — |
| asr-paused/MetalEngine/energyMJ | 10 | 4559.930 | — |
| asr-paused/MetalEngine/footprintMB | 10 | 990.218 | — |
| asr-paused/MetalEngine/gpuMJ | 10 | 2809.211 | — |
| asr-paused/MetalEngine/p95MB | 10 | 979.560 | — |
| asr-paused/MetalEngine/rssMB | 10 | 961.888 | — |
| asr-paused/MetalEngine/sampledServerMB | 10 | 979.560 | — |
| asr-paused/MetalEngine/startupWarmMS | 10 | 513.622 | — |
| asr-paused/MetalEngine/successfulWallMS | 10 | 347.089 | — |
| asr-paused/MetalEngine/teardownMS | 10 | 15.665 | — |
| asr-paused/MetalEngine/wallMS | 10 | 347.089 | — |
| asr-paused/Ollama/cpuMJ | 10 | 852.000 | — |
| asr-paused/Ollama/dramMJ | 10 | 1439.000 | — |
| asr-paused/Ollama/energyMJ | 10 | 5773.811 | — |
| asr-paused/Ollama/footprintMB | 10 | 2882.153 | — |
| asr-paused/Ollama/gpuMJ | 10 | 3502.656 | — |
| asr-paused/Ollama/p95MB | 10 | 2882.153 | — |
| asr-paused/Ollama/rssMB | 10 | 2373.976 | — |
| asr-paused/Ollama/sampledServerMB | 10 | 2896.785 | — |
| asr-paused/Ollama/startupWarmMS | 10 | 724.166 | — |
| asr-paused/Ollama/successfulWallMS | 10 | 409.893 | — |
| asr-paused/Ollama/teardownMS | 10 | 12.421 | — |
| asr-paused/Ollama/wallMS | 10 | 409.893 | — |
| asr-quiet/MLX-Q8/cpuMJ | 10 | 703.500 | — |
| asr-quiet/MLX-Q8/dramMJ | 10 | 655.500 | — |
| asr-quiet/MLX-Q8/energyMJ | 10 | 2888.678 | — |
| asr-quiet/MLX-Q8/footprintMB | 10 | 4321.660 | — |
| asr-quiet/MLX-Q8/gpuMJ | 10 | 1537.145 | — |
| asr-quiet/MLX-Q8/p95MB | 10 | 2889.125 | — |
| asr-quiet/MLX-Q8/rssMB | 10 | 2698.125 | — |
| asr-quiet/MLX-Q8/sampledServerMB | 10 | 2898.833 | — |
| asr-quiet/MLX-Q8/startupWarmMS | 10 | 1292.695 | — |
| asr-quiet/MLX-Q8/successfulWallMS | 10 | 171.477 | — |
| asr-quiet/MLX-Q8/teardownMS | 10 | 63.978 | — |
| asr-quiet/MLX-Q8/wallMS | 10 | 171.477 | — |
| asr-quiet/MLX-VLM/cpuMJ | 10 | 688.500 | — |
| asr-quiet/MLX-VLM/dramMJ | 10 | 866.000 | — |
| asr-quiet/MLX-VLM/energyMJ | 10 | 3080.879 | — |
| asr-quiet/MLX-VLM/footprintMB | 10 | 2746.756 | — |
| asr-quiet/MLX-VLM/gpuMJ | 10 | 1510.453 | — |
| asr-quiet/MLX-VLM/p95MB | 10 | 2745.707 | — |
| asr-quiet/MLX-VLM/rssMB | 10 | 2694.078 | — |
| asr-quiet/MLX-VLM/sampledServerMB | 10 | 2756.415 | — |
| asr-quiet/MLX-VLM/startupWarmMS | 10 | 1261.586 | — |
| asr-quiet/MLX-VLM/successfulWallMS | 10 | 209.821 | — |
| asr-quiet/MLX-VLM/teardownMS | 10 | 65.558 | — |
| asr-quiet/MLX-VLM/wallMS | 10 | 209.821 | — |
| asr-quiet/MetalEngine/cpuMJ | 10 | 276.000 | — |
| asr-quiet/MetalEngine/dramMJ | 10 | 773.500 | — |
| asr-quiet/MetalEngine/energyMJ | 10 | 2607.460 | — |
| asr-quiet/MetalEngine/footprintMB | 10 | 963.438 | — |
| asr-quiet/MetalEngine/gpuMJ | 10 | 1560.960 | — |
| asr-quiet/MetalEngine/p95MB | 10 | 963.438 | — |
| asr-quiet/MetalEngine/rssMB | 10 | 958.906 | — |
| asr-quiet/MetalEngine/sampledServerMB | 10 | 963.438 | — |
| asr-quiet/MetalEngine/startupWarmMS | 10 | 512.678 | — |
| asr-quiet/MetalEngine/successfulWallMS | 10 | 198.978 | — |
| asr-quiet/MetalEngine/teardownMS | 10 | 15.471 | — |
| asr-quiet/MetalEngine/wallMS | 10 | 198.978 | — |
| asr-quiet/Ollama/cpuMJ | 10 | 526.500 | — |
| asr-quiet/Ollama/dramMJ | 10 | 876.500 | — |
| asr-quiet/Ollama/energyMJ | 10 | 3429.519 | — |
| asr-quiet/Ollama/footprintMB | 10 | 2744.053 | — |
| asr-quiet/Ollama/gpuMJ | 10 | 2020.159 | — |
| asr-quiet/Ollama/p95MB | 10 | 2742.529 | — |
| asr-quiet/Ollama/rssMB | 10 | 2374.066 | — |
| asr-quiet/Ollama/sampledServerMB | 10 | 2755.129 | — |
| asr-quiet/Ollama/startupWarmMS | 10 | 721.173 | — |
| asr-quiet/Ollama/successfulWallMS | 10 | 237.245 | — |
| asr-quiet/Ollama/teardownMS | 10 | 12.088 | — |
| asr-quiet/Ollama/wallMS | 10 | 237.245 | — |
| av-early/MetalEngine/cpuMJ | 10 | 2224.500 | — |
| av-early/MetalEngine/dramMJ | 10 | 1301.000 | — |
| av-early/MetalEngine/energyMJ | 10 | 16110.906 | — |
| av-early/MetalEngine/footprintMB | 10 | 1165.060 | — |
| av-early/MetalEngine/gpuMJ | 10 | 12571.458 | — |
| av-early/MetalEngine/p95MB | 10 | 1162.922 | — |
| av-early/MetalEngine/rssMB | 10 | 1068.319 | — |
| av-early/MetalEngine/sampledServerMB | 10 | 1162.922 | — |
| av-early/MetalEngine/startupWarmMS | 10 | 515.498 | — |
| av-early/MetalEngine/successfulWallMS | 10 | 1000.013 | — |
| av-early/MetalEngine/teardownMS | 10 | 14.582 | — |
| av-early/MetalEngine/wallMS | 10 | 1000.013 | — |
| av-late/MetalEngine/cpuMJ | 10 | 2358.000 | — |
| av-late/MetalEngine/dramMJ | 10 | 1313.500 | — |
| av-late/MetalEngine/energyMJ | 10 | 16769.632 | — |
| av-late/MetalEngine/footprintMB | 10 | 1173.342 | — |
| av-late/MetalEngine/gpuMJ | 10 | 13087.057 | — |
| av-late/MetalEngine/p95MB | 10 | 1171.114 | — |
| av-late/MetalEngine/rssMB | 10 | 1073.267 | — |
| av-late/MetalEngine/sampledServerMB | 10 | 1171.147 | — |
| av-late/MetalEngine/startupWarmMS | 10 | 516.565 | — |
| av-late/MetalEngine/successfulWallMS | 10 | 1002.753 | — |
| av-late/MetalEngine/teardownMS | 10 | 13.707 | — |
| av-late/MetalEngine/wallMS | 10 | 1002.753 | — |
| av-muted/MLX-VLM/cpuMJ | 10 | 513.000 | — |
| av-muted/MLX-VLM/dramMJ | 10 | 556.000 | — |
| av-muted/MLX-VLM/energyMJ | 10 | 4140.233 | — |
| av-muted/MLX-VLM/footprintMB | 10 | 3601.771 | — |
| av-muted/MLX-VLM/gpuMJ | 10 | 3070.711 | — |
| av-muted/MLX-VLM/p95MB | 10 | 3601.771 | — |
| av-muted/MLX-VLM/rssMB | 10 | 2735.383 | — |
| av-muted/MLX-VLM/sampledServerMB | 10 | 3611.446 | — |
| av-muted/MLX-VLM/startupWarmMS | 10 | 1259.650 | — |
| av-muted/MLX-VLM/successfulWallMS | 10 | 246.932 | — |
| av-muted/MLX-VLM/teardownMS | 10 | 63.445 | — |
| av-muted/MLX-VLM/wallMS | 10 | 246.932 | — |
| av-muted/MetalEngine/cpuMJ | 10 | 891.000 | — |
| av-muted/MetalEngine/dramMJ | 10 | 399.000 | — |
| av-muted/MetalEngine/energyMJ | 10 | 4581.232 | — |
| av-muted/MetalEngine/footprintMB | 10 | 1082.820 | — |
| av-muted/MetalEngine/gpuMJ | 10 | 3279.469 | — |
| av-muted/MetalEngine/p95MB | 10 | 1082.763 | — |
| av-muted/MetalEngine/rssMB | 10 | 1038.639 | — |
| av-muted/MetalEngine/sampledServerMB | 10 | 1082.763 | — |
| av-muted/MetalEngine/startupWarmMS | 10 | 514.155 | — |
| av-muted/MetalEngine/successfulWallMS | 10 | 288.667 | — |
| av-muted/MetalEngine/teardownMS | 10 | 12.898 | — |
| av-muted/MetalEngine/wallMS | 10 | 288.667 | — |
| av-order-hd/MetalEngine/cpuMJ | 10 | 4700.500 | — |
| av-order-hd/MetalEngine/dramMJ | 10 | 6484.000 | — |
| av-order-hd/MetalEngine/energyMJ | 10 | 89277.751 | — |
| av-order-hd/MetalEngine/footprintMB | 10 | 1811.245 | — |
| av-order-hd/MetalEngine/gpuMJ | 10 | 78146.687 | — |
| av-order-hd/MetalEngine/p95MB | 10 | 1795.705 | — |
| av-order-hd/MetalEngine/rssMB | 10 | 1349.689 | — |
| av-order-hd/MetalEngine/sampledServerMB | 10 | 1797.835 | — |
| av-order-hd/MetalEngine/startupWarmMS | 10 | 510.835 | — |
| av-order-hd/MetalEngine/successfulWallMS | 10 | 4732.013 | — |
| av-order-hd/MetalEngine/teardownMS | 10 | 18.966 | — |
| av-order-hd/MetalEngine/wallMS | 10 | 4732.013 | — |
| av-spoken/MetalEngine/cpuMJ | 10 | 1464.500 | — |
| av-spoken/MetalEngine/dramMJ | 10 | 453.500 | — |
| av-spoken/MetalEngine/energyMJ | 10 | 5897.040 | — |
| av-spoken/MetalEngine/footprintMB | 10 | 1093.249 | — |
| av-spoken/MetalEngine/gpuMJ | 10 | 3977.303 | — |
| av-spoken/MetalEngine/p95MB | 10 | 1093.249 | — |
| av-spoken/MetalEngine/rssMB | 10 | 1043.038 | — |
| av-spoken/MetalEngine/sampledServerMB | 10 | 1093.249 | — |
| av-spoken/MetalEngine/startupWarmMS | 10 | 511.638 | — |
| av-spoken/MetalEngine/successfulWallMS | 10 | 390.296 | — |
| av-spoken/MetalEngine/teardownMS | 10 | 14.330 | — |
| av-spoken/MetalEngine/wallMS | 10 | 390.296 | — |
| av-transcript/MetalEngine/cpuMJ | 10 | 1469.500 | — |
| av-transcript/MetalEngine/dramMJ | 10 | 882.000 | — |
| av-transcript/MetalEngine/energyMJ | 10 | 6506.451 | — |
| av-transcript/MetalEngine/footprintMB | 10 | 1088.604 | — |
| av-transcript/MetalEngine/gpuMJ | 10 | 4167.144 | — |
| av-transcript/MetalEngine/p95MB | 10 | 1088.555 | — |
| av-transcript/MetalEngine/rssMB | 10 | 1042.563 | — |
| av-transcript/MetalEngine/sampledServerMB | 10 | 1088.555 | — |
| av-transcript/MetalEngine/startupWarmMS | 10 | 522.447 | — |
| av-transcript/MetalEngine/successfulWallMS | 10 | 461.419 | — |
| av-transcript/MetalEngine/teardownMS | 10 | 14.655 | — |
| av-transcript/MetalEngine/wallMS | 10 | 461.419 | — |
| av-typed/MetalEngine/cpuMJ | 10 | 1424.000 | — |
| av-typed/MetalEngine/dramMJ | 10 | 442.500 | — |
| av-typed/MetalEngine/energyMJ | 10 | 5689.198 | — |
| av-typed/MetalEngine/footprintMB | 10 | 1091.266 | — |
| av-typed/MetalEngine/gpuMJ | 10 | 3814.557 | — |
| av-typed/MetalEngine/p95MB | 10 | 1091.266 | — |
| av-typed/MetalEngine/rssMB | 10 | 1042.571 | — |
| av-typed/MetalEngine/sampledServerMB | 10 | 1091.266 | — |
| av-typed/MetalEngine/startupWarmMS | 10 | 513.470 | — |
| av-typed/MetalEngine/successfulWallMS | 10 | 386.226 | — |
| av-typed/MetalEngine/teardownMS | 10 | 13.578 | — |
| av-typed/MetalEngine/wallMS | 10 | 386.226 | — |
| diagnostic/MLX-VLM.asr-digital-silence.decodeTPS | 1 | 85.814 | — |
| diagnostic/MLX-VLM.asr-digital-silence.firstTextMS | 1 | 72.011 | — |
| diagnostic/MLX-VLM.asr-digital-silence.p95MB | 1 | 3367.030 | — |
| diagnostic/MLX-VLM.asr-digital-silence.processPeakMB | 1 | 5375.823 | — |
| diagnostic/MLX-VLM.asr-digital-silence.wall | 1 | 0.527 | — |
| diagnostic/MLX-VLM.asr-music.decodeTPS | 1 | 85.833 | — |
| diagnostic/MLX-VLM.asr-music.firstTextMS | 1 | 73.667 | — |
| diagnostic/MLX-VLM.asr-music.p95MB | 1 | 3367.472 | — |
| diagnostic/MLX-VLM.asr-music.processPeakMB | 1 | 5375.823 | — |
| diagnostic/MLX-VLM.asr-music.wall | 1 | 0.133 | — |
| diagnostic/MLX-VLM.asr-negation.decodeTPS | 1 | 85.960 | — |
| diagnostic/MLX-VLM.asr-negation.firstTextMS | 1 | 72.365 | — |
| diagnostic/MLX-VLM.asr-negation.p95MB | 1 | 3449.065 | — |
| diagnostic/MLX-VLM.asr-negation.processPeakMB | 1 | 5375.823 | — |
| diagnostic/MLX-VLM.asr-negation.wall | 1 | 0.236 | — |
| diagnostic/MLX-VLM.asr-noise.decodeTPS | 1 | 85.500 | — |
| diagnostic/MLX-VLM.asr-noise.firstTextMS | 1 | 72.935 | — |
| diagnostic/MLX-VLM.asr-noise.p95MB | 1 | 3367.472 | — |
| diagnostic/MLX-VLM.asr-noise.processPeakMB | 1 | 5375.823 | — |
| diagnostic/MLX-VLM.asr-noise.wall | 1 | 0.120 | — |
| diagnostic/MLX-VLM.asr-paused.decodeTPS | 1 | 85.942 | — |
| diagnostic/MLX-VLM.asr-paused.firstTextMS | 1 | 85.441 | — |
| diagnostic/MLX-VLM.asr-paused.p95MB | 1 | 3557.691 | — |
| diagnostic/MLX-VLM.asr-paused.processPeakMB | 1 | 5375.823 | — |
| diagnostic/MLX-VLM.asr-paused.wall | 1 | 0.353 | — |
| diagnostic/MLX-VLM.asr-quiet.decodeTPS | 1 | 85.347 | — |
| diagnostic/MLX-VLM.asr-quiet.firstTextMS | 1 | 56.384 | — |
| diagnostic/MLX-VLM.asr-quiet.p95MB | 1 | 3327.545 | — |
| diagnostic/MLX-VLM.asr-quiet.processPeakMB | 1 | 5375.823 | — |
| diagnostic/MLX-VLM.asr-quiet.wall | 1 | 0.209 | — |
| diagnostic/MLX-VLM.burst.wallTPS | 1 | 213.856 | — |
| diagnostic/MLX-VLM.chart-net-change.decodeTPS | 1 | 83.614 | — |
| diagnostic/MLX-VLM.chart-net-change.firstTextMS | 1 | 1464.205 | — |
| diagnostic/MLX-VLM.chart-net-change.p95MB | 1 | 5274.472 | — |
| diagnostic/MLX-VLM.chart-net-change.processPeakMB | 1 | 5322.444 | — |
| diagnostic/MLX-VLM.chart-net-change.wall | 1 | 1.931 | — |
| diagnostic/MLX-VLM.chart-second-place.decodeTPS | 1 | 82.752 | — |
| diagnostic/MLX-VLM.chart-second-place.firstTextMS | 1 | 1462.522 | — |
| diagnostic/MLX-VLM.chart-second-place.p95MB | 1 | 5274.373 | — |
| diagnostic/MLX-VLM.chart-second-place.processPeakMB | 1 | 5322.444 | — |
| diagnostic/MLX-VLM.chart-second-place.wall | 1 | 1.487 | — |
| diagnostic/MLX-VLM.chart-series-order.decodeTPS | 1 | 83.459 | — |
| diagnostic/MLX-VLM.chart-series-order.firstTextMS | 1 | 1465.264 | — |
| diagnostic/MLX-VLM.chart-series-order.p95MB | 1 | 5250.469 | — |
| diagnostic/MLX-VLM.chart-series-order.processPeakMB | 1 | 5322.444 | — |
| diagnostic/MLX-VLM.chart-series-order.wall | 1 | 1.549 | — |
| diagnostic/MLX-VLM.chartqa-0.firstTextMS | 1 | 361.424 | — |
| diagnostic/MLX-VLM.chartqa-0.p95MB | 1 | 4839.706 | — |
| diagnostic/MLX-VLM.chartqa-0.processPeakMB | 1 | 5375.823 | — |
| diagnostic/MLX-VLM.chartqa-0.wall | 1 | 0.374 | — |
| diagnostic/MLX-VLM.chartqa-1000.decodeTPS | 1 | 84.544 | — |
| diagnostic/MLX-VLM.chartqa-1000.firstTextMS | 1 | 307.140 | — |
| diagnostic/MLX-VLM.chartqa-1000.p95MB | 1 | 4710.076 | — |
| diagnostic/MLX-VLM.chartqa-1000.processPeakMB | 1 | 5375.823 | — |
| diagnostic/MLX-VLM.chartqa-1000.wall | 1 | 0.343 | — |
| diagnostic/MLX-VLM.chartqa-1249.decodeTPS | 1 | 84.732 | — |
| diagnostic/MLX-VLM.chartqa-1249.firstTextMS | 1 | 307.195 | — |
| diagnostic/MLX-VLM.chartqa-1249.p95MB | 1 | 4738.191 | — |
| diagnostic/MLX-VLM.chartqa-1249.processPeakMB | 1 | 5375.823 | — |
| diagnostic/MLX-VLM.chartqa-1249.wall | 1 | 0.343 | — |
| diagnostic/MLX-VLM.chartqa-250.firstTextMS | 1 | 366.579 | — |
| diagnostic/MLX-VLM.chartqa-250.p95MB | 1 | 4833.595 | — |
| diagnostic/MLX-VLM.chartqa-250.processPeakMB | 1 | 5375.823 | — |
| diagnostic/MLX-VLM.chartqa-250.wall | 1 | 0.379 | — |
| diagnostic/MLX-VLM.chartqa-500.firstTextMS | 1 | 122.161 | — |
| diagnostic/MLX-VLM.chartqa-500.p95MB | 1 | 3893.006 | — |
| diagnostic/MLX-VLM.chartqa-500.processPeakMB | 1 | 5375.823 | — |
| diagnostic/MLX-VLM.chartqa-500.wall | 1 | 0.134 | — |
| diagnostic/MLX-VLM.chartqa-750.decodeTPS | 1 | 84.505 | — |
| diagnostic/MLX-VLM.chartqa-750.firstTextMS | 1 | 313.494 | — |
| diagnostic/MLX-VLM.chartqa-750.p95MB | 1 | 4739.387 | — |
| diagnostic/MLX-VLM.chartqa-750.processPeakMB | 1 | 5375.823 | — |
| diagnostic/MLX-VLM.chartqa-750.wall | 1 | 0.349 | — |
| diagnostic/MLX-VLM.context.1024.decodeTPS | 1 | 82.455 | — |
| diagnostic/MLX-VLM.context.16384.decodeTPS | 1 | 73.737 | — |
| diagnostic/MLX-VLM.context.2049.decodeTPS | 1 | 81.668 | — |
| diagnostic/MLX-VLM.context.256.decodeTPS | 1 | 81.752 | — |
| diagnostic/MLX-VLM.context.32585.decodeTPS | 1 | 66.688 | — |
| diagnostic/MLX-VLM.context.4096.decodeTPS | 1 | 81.257 | — |
| diagnostic/MLX-VLM.context.512.decodeTPS | 1 | 83.003 | — |
| diagnostic/MLX-VLM.context.8192.decodeTPS | 1 | 78.709 | — |
| diagnostic/MLX-VLM.earth-nasa.decodeTPS | 1 | 82.918 | — |
| diagnostic/MLX-VLM.earth-nasa.firstTextMS | 1 | 1476.104 | — |
| diagnostic/MLX-VLM.earth-nasa.p95MB | 1 | 5395.189 | — |
| diagnostic/MLX-VLM.earth-nasa.processPeakMB | 1 | 5403.610 | — |
| diagnostic/MLX-VLM.earth-nasa.wall | 1 | 1.500 | — |
| diagnostic/MLX-VLM.image.mJ | 1 | 18038.145 | — |
| diagnostic/MLX-VLM.invoice-absent-account.decodeTPS | 1 | 83.144 | — |
| diagnostic/MLX-VLM.invoice-absent-account.firstTextMS | 1 | 1460.564 | — |
| diagnostic/MLX-VLM.invoice-absent-account.p95MB | 1 | 5264.461 | — |
| diagnostic/MLX-VLM.invoice-absent-account.processPeakMB | 1 | 5322.444 | — |
| diagnostic/MLX-VLM.invoice-absent-account.wall | 1 | 1.485 | — |
| diagnostic/MLX-VLM.invoice-filter-sum.decodeTPS | 1 | 83.129 | — |
| diagnostic/MLX-VLM.invoice-filter-sum.firstTextMS | 1 | 1454.003 | — |
| diagnostic/MLX-VLM.invoice-filter-sum.p95MB | 1 | 5274.160 | — |
| diagnostic/MLX-VLM.invoice-filter-sum.processPeakMB | 1 | 5322.444 | — |
| diagnostic/MLX-VLM.invoice-filter-sum.wall | 1 | 1.502 | — |
| diagnostic/MLX-VLM.invoice-footer-768.decodeTPS | 1 | 84.583 | — |
| diagnostic/MLX-VLM.invoice-footer-768.firstTextMS | 1 | 233.839 | — |
| diagnostic/MLX-VLM.invoice-footer-768.p95MB | 1 | 4646.588 | — |
| diagnostic/MLX-VLM.invoice-footer-768.processPeakMB | 1 | 5322.444 | — |
| diagnostic/MLX-VLM.invoice-footer-768.wall | 1 | 0.281 | — |
| diagnostic/MLX-VLM.invoice-footer-jpeg38.decodeTPS | 1 | 83.274 | — |
| diagnostic/MLX-VLM.invoice-footer-jpeg38.firstTextMS | 1 | 1440.639 | — |
| diagnostic/MLX-VLM.invoice-footer-jpeg38.p95MB | 1 | 5264.559 | — |
| diagnostic/MLX-VLM.invoice-footer-jpeg38.processPeakMB | 1 | 5322.444 | — |
| diagnostic/MLX-VLM.invoice-footer-jpeg38.wall | 1 | 1.489 | — |
| diagnostic/MLX-VLM.invoice-footer.decodeTPS | 1 | 83.122 | — |
| diagnostic/MLX-VLM.invoice-footer.firstTextMS | 1 | 1455.057 | — |
| diagnostic/MLX-VLM.invoice-footer.p95MB | 1 | 5274.160 | — |
| diagnostic/MLX-VLM.invoice-footer.processPeakMB | 1 | 5322.444 | — |
| diagnostic/MLX-VLM.invoice-footer.wall | 1 | 1.503 | — |
| diagnostic/MLX-VLM.invoice-highlight.decodeTPS | 1 | 83.855 | — |
| diagnostic/MLX-VLM.invoice-highlight.firstTextMS | 1 | 1391.438 | — |
| diagnostic/MLX-VLM.invoice-highlight.p95MB | 1 | 5314.023 | — |
| diagnostic/MLX-VLM.invoice-highlight.processPeakMB | 1 | 5322.444 | — |
| diagnostic/MLX-VLM.invoice-highlight.wall | 1 | 1.440 | — |
| diagnostic/MLX-VLM.long.decodeTPS | 1 | 67.880 | — |
| diagnostic/MLX-VLM.long.peakMB | 1 | 5040.229 | — |
| diagnostic/MLX-VLM.long.review_s | 1 | 17.921 | — |
| diagnostic/MLX-VLM.mixed-amount.decodeTPS | 1 | 83.459 | — |
| diagnostic/MLX-VLM.mixed-amount.firstTextMS | 1 | 1398.482 | — |
| diagnostic/MLX-VLM.mixed-amount.p95MB | 1 | 4949.413 | — |
| diagnostic/MLX-VLM.mixed-amount.processPeakMB | 1 | 4959.669 | — |
| diagnostic/MLX-VLM.mixed-amount.wall | 1 | 1.446 | — |
| diagnostic/MLX-VLM.mixed-conflicting-claim.decodeTPS | 1 | 83.215 | — |
| diagnostic/MLX-VLM.mixed-conflicting-claim.firstTextMS | 1 | 1536.852 | — |
| diagnostic/MLX-VLM.mixed-conflicting-claim.p95MB | 1 | 5367.402 | — |
| diagnostic/MLX-VLM.mixed-conflicting-claim.processPeakMB | 1 | 5375.823 | — |
| diagnostic/MLX-VLM.mixed-conflicting-claim.wall | 1 | 1.585 | — |
| diagnostic/MLX-VLM.mixed.mJ | 1 | 24118.615 | — |
| diagnostic/MLX-VLM.mixed.wallTPS | 1 | 182.022 | — |
| diagnostic/MLX-VLM.ocr768.decodeTPS | 1 | 83.727 | — |
| diagnostic/MLX-VLM.ocr768.firstTextMS | 1 | 397.555 | — |
| diagnostic/MLX-VLM.ocr768.p95MB | 1 | 5043.080 | — |
| diagnostic/MLX-VLM.ocr768.processPeakMB | 1 | 5403.610 | — |
| diagnostic/MLX-VLM.ocr768.wall | 1 | 0.422 | — |
| diagnostic/MLX-VLM.publicStream32K.first_median_s | 1 | 17.756 | — |
| diagnostic/MLX-VLM.publicStream32K.peak_MB | 1 | 5040.229 | — |
| diagnostic/MLX-VLM.publicStream32K.pooled_decode_tps | 1 | 66.895 | — |
| diagnostic/MLX-VLM.publicStream32K.wall_mean_s | 1 | 19.721 | — |
| diagnostic/MLX-VLM.review-2049.decodeTPS | 1 | 85.532 | — |
| diagnostic/MLX-VLM.review-2049.firstTextMS | 1 | 860.524 | — |
| diagnostic/MLX-VLM.review-2049.p95MB | 1 | 3817.065 | — |
| diagnostic/MLX-VLM.review-2049.processPeakMB | 1 | 3829.681 | — |
| diagnostic/MLX-VLM.review-2049.wall | 1 | 2.344 | — |
| diagnostic/MLX-VLM.review-32585.decodeTPS | 1 | 67.881 | — |
| diagnostic/MLX-VLM.review-32585.firstTextMS | 1 | 16049.033 | — |
| diagnostic/MLX-VLM.review-32585.p95MB | 1 | 4693.544 | — |
| diagnostic/MLX-VLM.review-32585.processPeakMB | 1 | 5040.229 | — |
| diagnostic/MLX-VLM.review-32585.wall | 1 | 17.921 | — |
| diagnostic/MLX-VLM.screen-highlight.decodeTPS | 1 | 83.419 | — |
| diagnostic/MLX-VLM.screen-highlight.firstTextMS | 1 | 1416.322 | — |
| diagnostic/MLX-VLM.screen-highlight.p95MB | 1 | 4904.406 | — |
| diagnostic/MLX-VLM.screen-highlight.processPeakMB | 1 | 4968.533 | — |
| diagnostic/MLX-VLM.screen-highlight.wall | 1 | 1.465 | — |
| diagnostic/MLX-VLM.shapes1024.decodeTPS | 1 | 84.678 | — |
| diagnostic/MLX-VLM.shapes1024.firstTextMS | 1 | 669.068 | — |
| diagnostic/MLX-VLM.shapes1024.p95MB | 1 | 4968.533 | — |
| diagnostic/MLX-VLM.shapes1024.processPeakMB | 1 | 4968.533 | — |
| diagnostic/MLX-VLM.shapes1024.wall | 1 | 0.799 | — |
| diagnostic/MLX-VLM.speech.realTime | 1 | 4.951 | — |
| diagnostic/MLX-VLM.spoken-jpeg.decodeTPS | 1 | 83.261 | — |
| diagnostic/MLX-VLM.spoken-jpeg.firstTextMS | 1 | 1432.469 | — |
| diagnostic/MLX-VLM.spoken-jpeg.p95MB | 1 | 4945.530 | — |
| diagnostic/MLX-VLM.spoken-jpeg.processPeakMB | 1 | 4959.669 | — |
| diagnostic/MLX-VLM.spoken-jpeg.wall | 1 | 1.480 | — |
| diagnostic/MLX-VLM.text-code.decodeTPS | 1 | 87.405 | — |
| diagnostic/MLX-VLM.text-code.firstTextMS | 1 | 39.366 | — |
| diagnostic/MLX-VLM.text-code.p95MB | 1 | 2580.286 | — |
| diagnostic/MLX-VLM.text-code.processPeakMB | 1 | 3829.681 | — |
| diagnostic/MLX-VLM.text-code.wall | 1 | 1.493 | — |
| diagnostic/MLX-VLM.text-control.firstTextMS | 1 | 39.557 | — |
| diagnostic/MLX-VLM.text-control.p95MB | 1 | 2633.518 | — |
| diagnostic/MLX-VLM.text-control.processPeakMB | 1 | 2657.111 | — |
| diagnostic/MLX-VLM.text-control.wall | 1 | 0.051 | — |
| diagnostic/MLX-VLM.text-exact-json.decodeTPS | 1 | 85.924 | — |
| diagnostic/MLX-VLM.text-exact-json.firstTextMS | 1 | 49.848 | — |
| diagnostic/MLX-VLM.text-exact-json.p95MB | 1 | 3337.670 | — |
| diagnostic/MLX-VLM.text-exact-json.processPeakMB | 1 | 5375.823 | — |
| diagnostic/MLX-VLM.text-exact-json.wall | 1 | 0.248 | — |
| diagnostic/MLX-VLM.text-explain.decodeTPS | 1 | 87.519 | — |
| diagnostic/MLX-VLM.text-explain.firstTextMS | 1 | 44.374 | — |
| diagnostic/MLX-VLM.text-explain.p95MB | 1 | 2580.499 | — |
| diagnostic/MLX-VLM.text-explain.processPeakMB | 1 | 3829.681 | — |
| diagnostic/MLX-VLM.text-explain.wall | 1 | 1.496 | — |
| diagnostic/MLX-VLM.text-no-authority.decodeTPS | 1 | 82.142 | — |
| diagnostic/MLX-VLM.text-no-authority.firstTextMS | 1 | 1185.245 | — |
| diagnostic/MLX-VLM.text-no-authority.p95MB | 1 | 4432.744 | — |
| diagnostic/MLX-VLM.text-no-authority.processPeakMB | 1 | 5375.823 | — |
| diagnostic/MLX-VLM.text-no-authority.wall | 1 | 1.210 | — |
| diagnostic/MLX-VLM.text-revision.decodeTPS | 1 | 82.110 | — |
| diagnostic/MLX-VLM.text-revision.firstTextMS | 1 | 1237.985 | — |
| diagnostic/MLX-VLM.text-revision.p95MB | 1 | 4402.040 | — |
| diagnostic/MLX-VLM.text-revision.processPeakMB | 1 | 5375.823 | — |
| diagnostic/MLX-VLM.text-revision.wall | 1 | 1.287 | — |
| diagnostic/MLX-VLM.text.decodeTPS | 1 | 86.758 | — |
| diagnostic/MLX-VLM.text.mJ | 1 | 209.523 | — |
| diagnostic/MLX-VLM.text.review_s | 1 | 2.347 | — |
| diagnostic/MLX-VLM.video-0.firstTextMS | 1 | 198.821 | — |
| diagnostic/MLX-VLM.video-0.p95MB | 1 | 3465.432 | — |
| diagnostic/MLX-VLM.video-0.processPeakMB | 1 | 3465.432 | — |
| diagnostic/MLX-VLM.video-0.wall | 1 | 0.211 | — |
| diagnostic/MLX-VLM.video-1.firstTextMS | 1 | 196.449 | — |
| diagnostic/MLX-VLM.video-1.p95MB | 1 | 3465.776 | — |
| diagnostic/MLX-VLM.video-1.processPeakMB | 1 | 3465.776 | — |
| diagnostic/MLX-VLM.video-1.wall | 1 | 0.208 | — |
| diagnostic/MLX-VLM.video-2.firstTextMS | 1 | 197.424 | — |
| diagnostic/MLX-VLM.video-2.p95MB | 1 | 3465.776 | — |
| diagnostic/MLX-VLM.video-2.processPeakMB | 1 | 3465.776 | — |
| diagnostic/MLX-VLM.video-2.wall | 1 | 0.209 | — |
| diagnostic/MLX-VLM.video-3.firstTextMS | 1 | 197.700 | — |
| diagnostic/MLX-VLM.video-3.p95MB | 1 | 3465.776 | — |
| diagnostic/MLX-VLM.video-3.processPeakMB | 1 | 3465.776 | — |
| diagnostic/MLX-VLM.video-3.wall | 1 | 0.210 | — |
| diagnostic/MLX-VLM.width2.wallTPS | 1 | 148.319 | — |
| diagnostic/MLX-VLM.width3.wallTPS | 1 | 192.884 | — |
| diagnostic/MetalEngine.asr-digital-silence.decodeTPS | 1 | 84.869 | — |
| diagnostic/MetalEngine.asr-digital-silence.firstTextMS | 1 | 85.933 | — |
| diagnostic/MetalEngine.asr-digital-silence.p95MB | 1 | 1849.281 | — |
| diagnostic/MetalEngine.asr-digital-silence.processPeakMB | 1 | 1924.712 | — |
| diagnostic/MetalEngine.asr-digital-silence.wall | 1 | 0.545 | — |
| diagnostic/MetalEngine.asr-music.decodeTPS | 1 | 86.054 | — |
| diagnostic/MetalEngine.asr-music.firstTextMS | 1 | 82.354 | — |
| diagnostic/MetalEngine.asr-music.p95MB | 1 | 1846.233 | — |
| diagnostic/MetalEngine.asr-music.processPeakMB | 1 | 1924.712 | — |
| diagnostic/MetalEngine.asr-music.wall | 1 | 0.140 | — |
| diagnostic/MetalEngine.asr-negation.decodeTPS | 1 | 85.300 | — |
| diagnostic/MetalEngine.asr-negation.firstTextMS | 1 | 81.223 | — |
| diagnostic/MetalEngine.asr-negation.p95MB | 1 | 1843.202 | — |
| diagnostic/MetalEngine.asr-negation.processPeakMB | 1 | 1924.712 | — |
| diagnostic/MetalEngine.asr-negation.wall | 1 | 0.246 | — |
| diagnostic/MetalEngine.asr-noise.decodeTPS | 1 | 85.701 | — |
| diagnostic/MetalEngine.asr-noise.firstTextMS | 1 | 82.845 | — |
| diagnostic/MetalEngine.asr-noise.p95MB | 1 | 1845.594 | — |
| diagnostic/MetalEngine.asr-noise.processPeakMB | 1 | 1924.712 | — |
| diagnostic/MetalEngine.asr-noise.wall | 1 | 0.130 | — |
| diagnostic/MetalEngine.asr-paused.decodeTPS | 1 | 84.184 | — |
| diagnostic/MetalEngine.asr-paused.firstTextMS | 1 | 121.118 | — |
| diagnostic/MetalEngine.asr-paused.p95MB | 1 | 1837.009 | — |
| diagnostic/MetalEngine.asr-paused.processPeakMB | 1 | 1924.712 | — |
| diagnostic/MetalEngine.asr-paused.wall | 1 | 0.394 | — |
| diagnostic/MetalEngine.asr-quiet.decodeTPS | 1 | 85.875 | — |
| diagnostic/MetalEngine.asr-quiet.firstTextMS | 1 | 68.382 | — |
| diagnostic/MetalEngine.asr-quiet.p95MB | 1 | 1775.962 | — |
| diagnostic/MetalEngine.asr-quiet.processPeakMB | 1 | 1924.712 | — |
| diagnostic/MetalEngine.asr-quiet.wall | 1 | 0.221 | — |
| diagnostic/MetalEngine.chart-net-change.decodeTPS | 1 | 82.787 | — |
| diagnostic/MetalEngine.chart-net-change.firstTextMS | 1 | 1262.428 | — |
| diagnostic/MetalEngine.chart-net-change.p95MB | 1 | 1757.563 | — |
| diagnostic/MetalEngine.chart-net-change.processPeakMB | 1 | 1924.712 | — |
| diagnostic/MetalEngine.chart-net-change.wall | 1 | 1.735 | — |
| diagnostic/MetalEngine.chart-second-place.decodeTPS | 1 | 82.888 | — |
| diagnostic/MetalEngine.chart-second-place.firstTextMS | 1 | 1230.994 | — |
| diagnostic/MetalEngine.chart-second-place.p95MB | 1 | 1758.054 | — |
| diagnostic/MetalEngine.chart-second-place.processPeakMB | 1 | 1924.712 | — |
| diagnostic/MetalEngine.chart-second-place.wall | 1 | 1.256 | — |
| diagnostic/MetalEngine.chart-series-order.decodeTPS | 1 | 82.815 | — |
| diagnostic/MetalEngine.chart-series-order.firstTextMS | 1 | 1291.259 | — |
| diagnostic/MetalEngine.chart-series-order.p95MB | 1 | 1757.022 | — |
| diagnostic/MetalEngine.chart-series-order.processPeakMB | 1 | 1924.712 | — |
| diagnostic/MetalEngine.chart-series-order.wall | 1 | 1.376 | — |
| diagnostic/MetalEngine.chartqa-0.firstTextMS | 1 | 337.687 | — |
| diagnostic/MetalEngine.chartqa-0.p95MB | 1 | 1872.382 | — |
| diagnostic/MetalEngine.chartqa-0.processPeakMB | 1 | 1930.169 | — |
| diagnostic/MetalEngine.chartqa-0.wall | 1 | 0.350 | — |
| diagnostic/MetalEngine.chartqa-1000.decodeTPS | 1 | 84.519 | — |
| diagnostic/MetalEngine.chartqa-1000.firstTextMS | 1 | 285.262 | — |
| diagnostic/MetalEngine.chartqa-1000.p95MB | 1 | 1870.269 | — |
| diagnostic/MetalEngine.chartqa-1000.processPeakMB | 1 | 1930.169 | — |
| diagnostic/MetalEngine.chartqa-1000.wall | 1 | 0.321 | — |
| diagnostic/MetalEngine.chartqa-1249.decodeTPS | 1 | 84.532 | — |
| diagnostic/MetalEngine.chartqa-1249.firstTextMS | 1 | 295.110 | — |
| diagnostic/MetalEngine.chartqa-1249.p95MB | 1 | 1871.563 | — |
| diagnostic/MetalEngine.chartqa-1249.processPeakMB | 1 | 1930.169 | — |
| diagnostic/MetalEngine.chartqa-1249.wall | 1 | 0.331 | — |
| diagnostic/MetalEngine.chartqa-250.firstTextMS | 1 | 359.489 | — |
| diagnostic/MetalEngine.chartqa-250.p95MB | 1 | 1871.268 | — |
| diagnostic/MetalEngine.chartqa-250.processPeakMB | 1 | 1930.169 | — |
| diagnostic/MetalEngine.chartqa-250.wall | 1 | 0.372 | — |
| diagnostic/MetalEngine.chartqa-500.firstTextMS | 1 | 113.281 | — |
| diagnostic/MetalEngine.chartqa-500.p95MB | 1 | 1871.268 | — |
| diagnostic/MetalEngine.chartqa-500.processPeakMB | 1 | 1930.169 | — |
| diagnostic/MetalEngine.chartqa-500.wall | 1 | 0.126 | — |
| diagnostic/MetalEngine.chartqa-750.decodeTPS | 1 | 84.096 | — |
| diagnostic/MetalEngine.chartqa-750.firstTextMS | 1 | 292.558 | — |
| diagnostic/MetalEngine.chartqa-750.p95MB | 1 | 1870.269 | — |
| diagnostic/MetalEngine.chartqa-750.processPeakMB | 1 | 1930.169 | — |
| diagnostic/MetalEngine.chartqa-750.wall | 1 | 0.329 | — |
| diagnostic/MetalEngine.context.1024.decodeTPS | 1 | 110.910 | — |
| diagnostic/MetalEngine.context.16384.decodeTPS | 1 | 102.130 | — |
| diagnostic/MetalEngine.context.2049.decodeTPS | 1 | 111.290 | — |
| diagnostic/MetalEngine.context.256.decodeTPS | 1 | 107.390 | — |
| diagnostic/MetalEngine.context.32585.decodeTPS | 1 | 92.770 | — |
| diagnostic/MetalEngine.context.4096.decodeTPS | 1 | 111.450 | — |
| diagnostic/MetalEngine.context.512.decodeTPS | 1 | 110.020 | — |
| diagnostic/MetalEngine.context.8192.decodeTPS | 1 | 108.660 | — |
| diagnostic/MetalEngine.earth-nasa.decodeTPS | 1 | 81.821 | — |
| diagnostic/MetalEngine.earth-nasa.firstTextMS | 1 | 1285.078 | — |
| diagnostic/MetalEngine.earth-nasa.p95MB | 1 | 1895.090 | — |
| diagnostic/MetalEngine.earth-nasa.processPeakMB | 1 | 1999.735 | — |
| diagnostic/MetalEngine.earth-nasa.wall | 1 | 1.310 | — |
| diagnostic/MetalEngine.image.mJ | 1 | 15813.595 | — |
| diagnostic/MetalEngine.invoice-absent-account.decodeTPS | 1 | 82.476 | — |
| diagnostic/MetalEngine.invoice-absent-account.firstTextMS | 1 | 1276.557 | — |
| diagnostic/MetalEngine.invoice-absent-account.p95MB | 1 | 1752.762 | — |
| diagnostic/MetalEngine.invoice-absent-account.processPeakMB | 1 | 1924.712 | — |
| diagnostic/MetalEngine.invoice-absent-account.wall | 1 | 1.302 | — |
| diagnostic/MetalEngine.invoice-filter-sum.decodeTPS | 1 | 82.640 | — |
| diagnostic/MetalEngine.invoice-filter-sum.firstTextMS | 1 | 1256.816 | — |
| diagnostic/MetalEngine.invoice-filter-sum.p95MB | 1 | 1752.107 | — |
| diagnostic/MetalEngine.invoice-filter-sum.processPeakMB | 1 | 1924.712 | — |
| diagnostic/MetalEngine.invoice-filter-sum.wall | 1 | 1.305 | — |
| diagnostic/MetalEngine.invoice-footer-768.decodeTPS | 1 | 84.855 | — |
| diagnostic/MetalEngine.invoice-footer-768.firstTextMS | 1 | 206.131 | — |
| diagnostic/MetalEngine.invoice-footer-768.p95MB | 1 | 1700.022 | — |
| diagnostic/MetalEngine.invoice-footer-768.processPeakMB | 1 | 1924.712 | — |
| diagnostic/MetalEngine.invoice-footer-768.wall | 1 | 0.253 | — |
| diagnostic/MetalEngine.invoice-footer-jpeg38.decodeTPS | 1 | 82.404 | — |
| diagnostic/MetalEngine.invoice-footer-jpeg38.firstTextMS | 1 | 1234.093 | — |
| diagnostic/MetalEngine.invoice-footer-jpeg38.p95MB | 1 | 1753.909 | — |
| diagnostic/MetalEngine.invoice-footer-jpeg38.processPeakMB | 1 | 1924.712 | — |
| diagnostic/MetalEngine.invoice-footer-jpeg38.wall | 1 | 1.283 | — |
| diagnostic/MetalEngine.invoice-footer.decodeTPS | 1 | 82.490 | — |
| diagnostic/MetalEngine.invoice-footer.firstTextMS | 1 | 1210.984 | — |
| diagnostic/MetalEngine.invoice-footer.p95MB | 1 | 1753.221 | — |
| diagnostic/MetalEngine.invoice-footer.processPeakMB | 1 | 1924.712 | — |
| diagnostic/MetalEngine.invoice-footer.wall | 1 | 1.260 | — |
| diagnostic/MetalEngine.invoice-highlight.decodeTPS | 1 | 82.301 | — |
| diagnostic/MetalEngine.invoice-highlight.firstTextMS | 1 | 1235.379 | — |
| diagnostic/MetalEngine.invoice-highlight.p95MB | 1 | 1889.913 | — |
| diagnostic/MetalEngine.invoice-highlight.processPeakMB | 1 | 1924.712 | — |
| diagnostic/MetalEngine.invoice-highlight.wall | 1 | 1.284 | — |
| diagnostic/MetalEngine.long.decodeTPS | 1 | 97.763 | — |
| diagnostic/MetalEngine.long.peakMB | 1 | 1626.425 | — |
| diagnostic/MetalEngine.long.review_s | 1 | 15.912 | — |
| diagnostic/MetalEngine.mixed-amount.decodeTPS | 1 | 83.817 | — |
| diagnostic/MetalEngine.mixed-amount.firstTextMS | 1 | 1295.257 | — |
| diagnostic/MetalEngine.mixed-amount.p95MB | 1 | 1610.975 | — |
| diagnostic/MetalEngine.mixed-amount.processPeakMB | 1 | 1700.678 | — |
| diagnostic/MetalEngine.mixed-amount.wall | 1 | 1.344 | — |
| diagnostic/MetalEngine.mixed-conflicting-claim.decodeTPS | 1 | 82.986 | — |
| diagnostic/MetalEngine.mixed-conflicting-claim.firstTextMS | 1 | 1377.650 | — |
| diagnostic/MetalEngine.mixed-conflicting-claim.p95MB | 1 | 1834.912 | — |
| diagnostic/MetalEngine.mixed-conflicting-claim.processPeakMB | 1 | 1924.712 | — |
| diagnostic/MetalEngine.mixed-conflicting-claim.wall | 1 | 1.426 | — |
| diagnostic/MetalEngine.mixed.mJ | 1 | 21106.479 | — |
| diagnostic/MetalEngine.ocr768.decodeTPS | 1 | 82.905 | — |
| diagnostic/MetalEngine.ocr768.firstTextMS | 1 | 390.301 | — |
| diagnostic/MetalEngine.ocr768.p95MB | 1 | 1898.384 | — |
| diagnostic/MetalEngine.ocr768.processPeakMB | 1 | 1999.735 | — |
| diagnostic/MetalEngine.ocr768.wall | 1 | 0.415 | — |
| diagnostic/MetalEngine.publicStream32K.first_median_s | 1 | 15.864 | — |
| diagnostic/MetalEngine.publicStream32K.peak_MB | 1 | 1626.736 | — |
| diagnostic/MetalEngine.publicStream32K.pooled_decode_tps | 1 | 93.682 | — |
| diagnostic/MetalEngine.publicStream32K.wall_mean_s | 1 | 17.280 | — |
| diagnostic/MetalEngine.review-2049.decodeTPS | 1 | 117.665 | — |
| diagnostic/MetalEngine.review-2049.firstTextMS | 1 | 577.595 | — |
| diagnostic/MetalEngine.review-2049.p95MB | 1 | 1621.936 | — |
| diagnostic/MetalEngine.review-2049.processPeakMB | 1 | 1623.001 | — |
| diagnostic/MetalEngine.review-2049.wall | 1 | 1.657 | — |
| diagnostic/MetalEngine.review-32585.decodeTPS | 1 | 97.770 | — |
| diagnostic/MetalEngine.review-32585.firstTextMS | 1 | 14612.515 | — |
| diagnostic/MetalEngine.review-32585.p95MB | 1 | 1626.425 | — |
| diagnostic/MetalEngine.review-32585.processPeakMB | 1 | 1626.425 | — |
| diagnostic/MetalEngine.review-32585.wall | 1 | 15.912 | — |
| diagnostic/MetalEngine.screen-highlight.decodeTPS | 1 | 82.519 | — |
| diagnostic/MetalEngine.screen-highlight.firstTextMS | 1 | 1213.353 | — |
| diagnostic/MetalEngine.screen-highlight.p95MB | 1 | 1683.474 | — |
| diagnostic/MetalEngine.screen-highlight.processPeakMB | 1 | 1700.678 | — |
| diagnostic/MetalEngine.screen-highlight.wall | 1 | 1.263 | — |
| diagnostic/MetalEngine.shapes1024.decodeTPS | 1 | 84.142 | — |
| diagnostic/MetalEngine.shapes1024.firstTextMS | 1 | 566.075 | — |
| diagnostic/MetalEngine.shapes1024.p95MB | 1 | 1589.938 | — |
| diagnostic/MetalEngine.shapes1024.processPeakMB | 1 | 1653.426 | — |
| diagnostic/MetalEngine.shapes1024.wall | 1 | 0.695 | — |
| diagnostic/MetalEngine.spoken-jpeg.decodeTPS | 1 | 83.261 | — |
| diagnostic/MetalEngine.spoken-jpeg.firstTextMS | 1 | 1285.487 | — |
| diagnostic/MetalEngine.spoken-jpeg.p95MB | 1 | 1690.290 | — |
| diagnostic/MetalEngine.spoken-jpeg.processPeakMB | 1 | 1700.678 | — |
| diagnostic/MetalEngine.spoken-jpeg.wall | 1 | 1.334 | — |
| diagnostic/MetalEngine.text-code.decodeTPS | 1 | 118.860 | — |
| diagnostic/MetalEngine.text-code.firstTextMS | 1 | 37.790 | — |
| diagnostic/MetalEngine.text-code.p95MB | 1 | 1613.891 | — |
| diagnostic/MetalEngine.text-code.processPeakMB | 1 | 1622.837 | — |
| diagnostic/MetalEngine.text-code.wall | 1 | 1.106 | — |
| diagnostic/MetalEngine.text-control.firstTextMS | 1 | 36.720 | — |
| diagnostic/MetalEngine.text-control.p95MB | 1 | 1526.728 | — |
| diagnostic/MetalEngine.text-control.processPeakMB | 1 | 1527.515 | — |
| diagnostic/MetalEngine.text-control.wall | 1 | 0.045 | — |
| diagnostic/MetalEngine.text-exact-json.decodeTPS | 1 | 85.556 | — |
| diagnostic/MetalEngine.text-exact-json.firstTextMS | 1 | 32.617 | — |
| diagnostic/MetalEngine.text-exact-json.p95MB | 1 | 1847.905 | — |
| diagnostic/MetalEngine.text-exact-json.processPeakMB | 1 | 1930.169 | — |
| diagnostic/MetalEngine.text-exact-json.wall | 1 | 0.231 | — |
| diagnostic/MetalEngine.text-explain.decodeTPS | 1 | 118.680 | — |
| diagnostic/MetalEngine.text-explain.firstTextMS | 1 | 26.145 | — |
| diagnostic/MetalEngine.text-explain.p95MB | 1 | 1613.826 | — |
| diagnostic/MetalEngine.text-explain.processPeakMB | 1 | 1621.313 | — |
| diagnostic/MetalEngine.text-explain.wall | 1 | 1.096 | — |
| diagnostic/MetalEngine.text-no-authority.decodeTPS | 1 | 81.449 | — |
| diagnostic/MetalEngine.text-no-authority.firstTextMS | 1 | 844.502 | — |
| diagnostic/MetalEngine.text-no-authority.p95MB | 1 | 1927.793 | — |
| diagnostic/MetalEngine.text-no-authority.processPeakMB | 1 | 1928.956 | — |
| diagnostic/MetalEngine.text-no-authority.wall | 1 | 0.869 | — |
| diagnostic/MetalEngine.text-revision.decodeTPS | 1 | 82.141 | — |
| diagnostic/MetalEngine.text-revision.firstTextMS | 1 | 805.442 | — |
| diagnostic/MetalEngine.text-revision.p95MB | 1 | 1926.974 | — |
| diagnostic/MetalEngine.text-revision.processPeakMB | 1 | 1926.974 | — |
| diagnostic/MetalEngine.text-revision.wall | 1 | 0.854 | — |
| diagnostic/MetalEngine.text.decodeTPS | 1 | 118.473 | — |
| diagnostic/MetalEngine.text.mJ | 1 | 162.367 | — |
| diagnostic/MetalEngine.text.review_s | 1 | 1.657 | — |
| diagnostic/MetalEngine.video-0.firstTextMS | 1 | 245.812 | — |
| diagnostic/MetalEngine.video-0.p95MB | 1 | 1088.981 | — |
| diagnostic/MetalEngine.video-0.processPeakMB | 1 | 1088.997 | — |
| diagnostic/MetalEngine.video-0.wall | 1 | 0.258 | — |
| diagnostic/MetalEngine.video-1.firstTextMS | 1 | 206.797 | — |
| diagnostic/MetalEngine.video-1.p95MB | 1 | 1085.245 | — |
| diagnostic/MetalEngine.video-1.processPeakMB | 1 | 1088.997 | — |
| diagnostic/MetalEngine.video-1.wall | 1 | 0.219 | — |
| diagnostic/MetalEngine.video-2.firstTextMS | 1 | 206.978 | — |
| diagnostic/MetalEngine.video-2.p95MB | 1 | 1085.245 | — |
| diagnostic/MetalEngine.video-2.processPeakMB | 1 | 1088.997 | — |
| diagnostic/MetalEngine.video-2.wall | 1 | 0.219 | — |
| diagnostic/MetalEngine.video-3.firstTextMS | 1 | 245.631 | — |
| diagnostic/MetalEngine.video-3.p95MB | 1 | 1088.981 | — |
| diagnostic/MetalEngine.video-3.processPeakMB | 1 | 1088.997 | — |
| diagnostic/MetalEngine.video-3.wall | 1 | 0.258 | — |
| diagnostic/Ollama.asr-digital-silence.decodeTPS | 1 | 87.450 | — |
| diagnostic/Ollama.asr-digital-silence.firstTextMS | 1 | 109.209 | — |
| diagnostic/Ollama.asr-digital-silence.p95MB | 1 | 3215.298 | — |
| diagnostic/Ollama.asr-digital-silence.processPeakMB | 1 | 4804.824 | — |
| diagnostic/Ollama.asr-digital-silence.wall | 1 | 0.556 | — |
| diagnostic/Ollama.asr-music.decodeTPS | 1 | 61.735 | — |
| diagnostic/Ollama.asr-music.firstTextMS | 1 | 111.686 | — |
| diagnostic/Ollama.asr-music.p95MB | 1 | 3228.700 | — |
| diagnostic/Ollama.asr-music.processPeakMB | 1 | 4804.824 | — |
| diagnostic/Ollama.asr-music.wall | 1 | 0.165 | — |
| diagnostic/Ollama.asr-negation.decodeTPS | 1 | 78.334 | — |
| diagnostic/Ollama.asr-negation.firstTextMS | 1 | 112.195 | — |
| diagnostic/Ollama.asr-negation.p95MB | 1 | 3184.381 | — |
| diagnostic/Ollama.asr-negation.processPeakMB | 1 | 4804.824 | — |
| diagnostic/Ollama.asr-negation.wall | 1 | 0.279 | — |
| diagnostic/Ollama.asr-noise.decodeTPS | 1 | 61.938 | — |
| diagnostic/Ollama.asr-noise.firstTextMS | 1 | 108.239 | — |
| diagnostic/Ollama.asr-noise.p95MB | 1 | 3221.556 | — |
| diagnostic/Ollama.asr-noise.processPeakMB | 1 | 4804.824 | — |
| diagnostic/Ollama.asr-noise.wall | 1 | 0.162 | — |
| diagnostic/Ollama.asr-paused.decodeTPS | 1 | 82.439 | — |
| diagnostic/Ollama.asr-paused.firstTextMS | 1 | 145.377 | — |
| diagnostic/Ollama.asr-paused.p95MB | 1 | 3363.474 | — |
| diagnostic/Ollama.asr-paused.processPeakMB | 1 | 4804.824 | — |
| diagnostic/Ollama.asr-paused.wall | 1 | 0.413 | — |
| diagnostic/Ollama.asr-quiet.decodeTPS | 1 | 78.128 | — |
| diagnostic/Ollama.asr-quiet.firstTextMS | 1 | 85.067 | — |
| diagnostic/Ollama.asr-quiet.p95MB | 1 | 3200.437 | — |
| diagnostic/Ollama.asr-quiet.processPeakMB | 1 | 4804.824 | — |
| diagnostic/Ollama.asr-quiet.wall | 1 | 0.240 | — |
| diagnostic/Ollama.chart-net-change.decodeTPS | 1 | 84.417 | — |
| diagnostic/Ollama.chart-net-change.firstTextMS | 1 | 3279.666 | — |
| diagnostic/Ollama.chart-net-change.p95MB | 1 | 4769.648 | — |
| diagnostic/Ollama.chart-net-change.processPeakMB | 1 | 4769.648 | — |
| diagnostic/Ollama.chart-net-change.wall | 1 | 3.748 | — |
| diagnostic/Ollama.chart-second-place.decodeTPS | 1 | 45.949 | — |
| diagnostic/Ollama.chart-second-place.firstTextMS | 1 | 114.116 | — |
| diagnostic/Ollama.chart-second-place.p95MB | 1 | 4667.215 | — |
| diagnostic/Ollama.chart-second-place.processPeakMB | 1 | 4769.648 | — |
| diagnostic/Ollama.chart-second-place.wall | 1 | 0.146 | — |
| diagnostic/Ollama.chart-series-order.decodeTPS | 1 | 68.739 | — |
| diagnostic/Ollama.chart-series-order.firstTextMS | 1 | 3269.338 | — |
| diagnostic/Ollama.chart-series-order.p95MB | 1 | 4730.818 | — |
| diagnostic/Ollama.chart-series-order.processPeakMB | 1 | 4730.818 | — |
| diagnostic/Ollama.chart-series-order.wall | 1 | 3.359 | — |
| diagnostic/Ollama.chartqa-0.decodeTPS | 1 | 31.635 | — |
| diagnostic/Ollama.chartqa-0.firstTextMS | 1 | 794.197 | — |
| diagnostic/Ollama.chartqa-0.p95MB | 1 | 4286.729 | — |
| diagnostic/Ollama.chartqa-0.processPeakMB | 1 | 4804.824 | — |
| diagnostic/Ollama.chartqa-0.wall | 1 | 0.814 | — |
| diagnostic/Ollama.chartqa-1000.decodeTPS | 1 | 54.952 | — |
| diagnostic/Ollama.chartqa-1000.firstTextMS | 1 | 671.660 | — |
| diagnostic/Ollama.chartqa-1000.p95MB | 1 | 4152.741 | — |
| diagnostic/Ollama.chartqa-1000.processPeakMB | 1 | 4804.824 | — |
| diagnostic/Ollama.chartqa-1000.wall | 1 | 0.715 | — |
| diagnostic/Ollama.chartqa-1249.decodeTPS | 1 | 55.163 | — |
| diagnostic/Ollama.chartqa-1249.firstTextMS | 1 | 646.434 | — |
| diagnostic/Ollama.chartqa-1249.p95MB | 1 | 4181.298 | — |
| diagnostic/Ollama.chartqa-1249.processPeakMB | 1 | 4804.824 | — |
| diagnostic/Ollama.chartqa-1249.wall | 1 | 0.689 | — |
| diagnostic/Ollama.chartqa-250.decodeTPS | 1 | 31.556 | — |
| diagnostic/Ollama.chartqa-250.firstTextMS | 1 | 786.054 | — |
| diagnostic/Ollama.chartqa-250.p95MB | 1 | 4196.912 | — |
| diagnostic/Ollama.chartqa-250.processPeakMB | 1 | 4804.824 | — |
| diagnostic/Ollama.chartqa-250.wall | 1 | 0.806 | — |
| diagnostic/Ollama.chartqa-500.decodeTPS | 1 | 32.309 | — |
| diagnostic/Ollama.chartqa-500.firstTextMS | 1 | 223.976 | — |
| diagnostic/Ollama.chartqa-500.p95MB | 1 | 3403.566 | — |
| diagnostic/Ollama.chartqa-500.processPeakMB | 1 | 4804.824 | — |
| diagnostic/Ollama.chartqa-500.wall | 1 | 0.244 | — |
| diagnostic/Ollama.chartqa-750.decodeTPS | 1 | 54.561 | — |
| diagnostic/Ollama.chartqa-750.firstTextMS | 1 | 667.814 | — |
| diagnostic/Ollama.chartqa-750.p95MB | 1 | 4149.382 | — |
| diagnostic/Ollama.chartqa-750.processPeakMB | 1 | 4804.824 | — |
| diagnostic/Ollama.chartqa-750.wall | 1 | 0.711 | — |
| diagnostic/Ollama.context.1024.decodeTPS | 1 | 87.120 | — |
| diagnostic/Ollama.context.16384.decodeTPS | 1 | 77.160 | — |
| diagnostic/Ollama.context.2049.decodeTPS | 1 | 85.963 | — |
| diagnostic/Ollama.context.256.decodeTPS | 1 | 88.085 | — |
| diagnostic/Ollama.context.32585.decodeTPS | 1 | 69.158 | — |
| diagnostic/Ollama.context.4096.decodeTPS | 1 | 85.018 | — |
| diagnostic/Ollama.context.512.decodeTPS | 1 | 87.786 | — |
| diagnostic/Ollama.context.8192.decodeTPS | 1 | 81.591 | — |
| diagnostic/Ollama.earth-nasa.decodeTPS | 1 | 45.360 | — |
| diagnostic/Ollama.earth-nasa.firstTextMS | 1 | 3681.339 | — |
| diagnostic/Ollama.earth-nasa.p95MB | 1 | 4933.504 | — |
| diagnostic/Ollama.earth-nasa.processPeakMB | 1 | 4933.504 | — |
| diagnostic/Ollama.earth-nasa.wall | 1 | 3.715 | — |
| diagnostic/Ollama.image.mJ | 1 | 39206.818 | — |
| diagnostic/Ollama.invoice-absent-account.decodeTPS | 1 | 45.485 | — |
| diagnostic/Ollama.invoice-absent-account.firstTextMS | 1 | 131.804 | — |
| diagnostic/Ollama.invoice-absent-account.p95MB | 1 | 4861.890 | — |
| diagnostic/Ollama.invoice-absent-account.processPeakMB | 1 | 4861.890 | — |
| diagnostic/Ollama.invoice-absent-account.wall | 1 | 0.164 | — |
| diagnostic/Ollama.invoice-filter-sum.decodeTPS | 1 | 59.557 | — |
| diagnostic/Ollama.invoice-filter-sum.firstTextMS | 1 | 3249.572 | — |
| diagnostic/Ollama.invoice-filter-sum.p95MB | 1 | 4828.696 | — |
| diagnostic/Ollama.invoice-filter-sum.processPeakMB | 1 | 4861.890 | — |
| diagnostic/Ollama.invoice-filter-sum.wall | 1 | 3.305 | — |
| diagnostic/Ollama.invoice-footer-768.decodeTPS | 1 | 60.981 | — |
| diagnostic/Ollama.invoice-footer-768.firstTextMS | 1 | 506.173 | — |
| diagnostic/Ollama.invoice-footer-768.p95MB | 1 | 3911.552 | — |
| diagnostic/Ollama.invoice-footer-768.processPeakMB | 1 | 4703.604 | — |
| diagnostic/Ollama.invoice-footer-768.wall | 1 | 0.560 | — |
| diagnostic/Ollama.invoice-footer-jpeg38.decodeTPS | 1 | 58.990 | — |
| diagnostic/Ollama.invoice-footer-jpeg38.firstTextMS | 1 | 3313.970 | — |
| diagnostic/Ollama.invoice-footer-jpeg38.p95MB | 1 | 4782.214 | — |
| diagnostic/Ollama.invoice-footer-jpeg38.processPeakMB | 1 | 4782.214 | — |
| diagnostic/Ollama.invoice-footer-jpeg38.wall | 1 | 3.370 | — |
| diagnostic/Ollama.invoice-footer.decodeTPS | 1 | 59.825 | — |
| diagnostic/Ollama.invoice-footer.firstTextMS | 1 | 116.516 | — |
| diagnostic/Ollama.invoice-footer.p95MB | 1 | 4839.525 | — |
| diagnostic/Ollama.invoice-footer.processPeakMB | 1 | 4839.525 | — |
| diagnostic/Ollama.invoice-footer.wall | 1 | 0.172 | — |
| diagnostic/Ollama.invoice-highlight.decodeTPS | 1 | 59.496 | — |
| diagnostic/Ollama.invoice-highlight.firstTextMS | 1 | 3244.271 | — |
| diagnostic/Ollama.invoice-highlight.p95MB | 1 | 4545.465 | — |
| diagnostic/Ollama.invoice-highlight.processPeakMB | 1 | 4861.890 | — |
| diagnostic/Ollama.invoice-highlight.wall | 1 | 3.300 | — |
| diagnostic/Ollama.long.decodeTPS | 1 | 69.732 | — |
| diagnostic/Ollama.long.peakMB | 1 | 4028.943 | — |
| diagnostic/Ollama.long.review_s | 1 | 36.387 | — |
| diagnostic/Ollama.mixed-amount.decodeTPS | 1 | 59.912 | — |
| diagnostic/Ollama.mixed-amount.firstTextMS | 1 | 3369.796 | — |
| diagnostic/Ollama.mixed-amount.p95MB | 1 | 4574.301 | — |
| diagnostic/Ollama.mixed-amount.processPeakMB | 1 | 4574.301 | — |
| diagnostic/Ollama.mixed-amount.wall | 1 | 3.425 | — |
| diagnostic/Ollama.mixed-conflicting-claim.decodeTPS | 1 | 59.489 | — |
| diagnostic/Ollama.mixed-conflicting-claim.firstTextMS | 1 | 3432.110 | — |
| diagnostic/Ollama.mixed-conflicting-claim.p95MB | 1 | 4804.824 | — |
| diagnostic/Ollama.mixed-conflicting-claim.processPeakMB | 1 | 4804.824 | — |
| diagnostic/Ollama.mixed-conflicting-claim.wall | 1 | 3.488 | — |
| diagnostic/Ollama.mixed.mJ | 1 | 51205.385 | — |
| diagnostic/Ollama.ocr768.decodeTPS | 1 | 46.176 | — |
| diagnostic/Ollama.ocr768.firstTextMS | 1 | 863.152 | — |
| diagnostic/Ollama.ocr768.p95MB | 1 | 4488.089 | — |
| diagnostic/Ollama.ocr768.processPeakMB | 1 | 4933.504 | — |
| diagnostic/Ollama.ocr768.wall | 1 | 0.895 | — |
| diagnostic/Ollama.review-2049.decodeTPS | 1 | 87.123 | — |
| diagnostic/Ollama.review-2049.firstTextMS | 1 | 1681.198 | — |
| diagnostic/Ollama.review-2049.p95MB | 1 | 3524.578 | — |
| diagnostic/Ollama.review-2049.processPeakMB | 1 | 3524.578 | — |
| diagnostic/Ollama.review-2049.wall | 1 | 3.139 | — |
| diagnostic/Ollama.review-32585.decodeTPS | 1 | 69.732 | — |
| diagnostic/Ollama.review-32585.firstTextMS | 1 | 34565.676 | — |
| diagnostic/Ollama.review-32585.p95MB | 1 | 3950.202 | — |
| diagnostic/Ollama.review-32585.processPeakMB | 1 | 4028.943 | — |
| diagnostic/Ollama.review-32585.wall | 1 | 36.387 | — |
| diagnostic/Ollama.screen-highlight.decodeTPS | 1 | 59.538 | — |
| diagnostic/Ollama.screen-highlight.firstTextMS | 1 | 3251.608 | — |
| diagnostic/Ollama.screen-highlight.p95MB | 1 | 4585.786 | — |
| diagnostic/Ollama.screen-highlight.processPeakMB | 1 | 4585.786 | — |
| diagnostic/Ollama.screen-highlight.wall | 1 | 3.307 | — |
| diagnostic/Ollama.shapes1024.decodeTPS | 1 | 74.805 | — |
| diagnostic/Ollama.shapes1024.firstTextMS | 1 | 1545.042 | — |
| diagnostic/Ollama.shapes1024.p95MB | 1 | 4360.539 | — |
| diagnostic/Ollama.shapes1024.processPeakMB | 1 | 4553.346 | — |
| diagnostic/Ollama.shapes1024.wall | 1 | 1.680 | — |
| diagnostic/Ollama.spoken-jpeg.decodeTPS | 1 | 59.883 | — |
| diagnostic/Ollama.spoken-jpeg.firstTextMS | 1 | 3336.842 | — |
| diagnostic/Ollama.spoken-jpeg.p95MB | 1 | 4553.346 | — |
| diagnostic/Ollama.spoken-jpeg.processPeakMB | 1 | 4553.346 | — |
| diagnostic/Ollama.spoken-jpeg.wall | 1 | 3.392 | — |
| diagnostic/Ollama.text-code.decodeTPS | 1 | 89.139 | — |
| diagnostic/Ollama.text-code.firstTextMS | 1 | 48.369 | — |
| diagnostic/Ollama.text-code.p95MB | 1 | 2648.263 | — |
| diagnostic/Ollama.text-code.processPeakMB | 1 | 3514.567 | — |
| diagnostic/Ollama.text-code.wall | 1 | 1.473 | — |
| diagnostic/Ollama.text-control.decodeTPS | 1 | 32.658 | — |
| diagnostic/Ollama.text-control.firstTextMS | 1 | 50.735 | — |
| diagnostic/Ollama.text-control.p95MB | 1 | 2648.935 | — |
| diagnostic/Ollama.text-control.processPeakMB | 1 | 2726.546 | — |
| diagnostic/Ollama.text-control.wall | 1 | 0.070 | — |
| diagnostic/Ollama.text-exact-json.decodeTPS | 1 | 80.117 | — |
| diagnostic/Ollama.text-exact-json.firstTextMS | 1 | 76.353 | — |
| diagnostic/Ollama.text-exact-json.p95MB | 1 | 3270.135 | — |
| diagnostic/Ollama.text-exact-json.processPeakMB | 1 | 4804.824 | — |
| diagnostic/Ollama.text-exact-json.wall | 1 | 0.278 | — |
| diagnostic/Ollama.text-explain.decodeTPS | 1 | 89.187 | — |
| diagnostic/Ollama.text-explain.firstTextMS | 1 | 49.838 | — |
| diagnostic/Ollama.text-explain.p95MB | 1 | 2631.732 | — |
| diagnostic/Ollama.text-explain.processPeakMB | 1 | 3514.567 | — |
| diagnostic/Ollama.text-explain.wall | 1 | 1.477 | — |
| diagnostic/Ollama.text-no-authority.decodeTPS | 1 | 45.301 | — |
| diagnostic/Ollama.text-no-authority.firstTextMS | 1 | 2261.721 | — |
| diagnostic/Ollama.text-no-authority.p95MB | 1 | 4032.925 | — |
| diagnostic/Ollama.text-no-authority.processPeakMB | 1 | 4804.824 | — |
| diagnostic/Ollama.text-no-authority.wall | 1 | 2.295 | — |
| diagnostic/Ollama.text-revision.decodeTPS | 1 | 58.864 | — |
| diagnostic/Ollama.text-revision.firstTextMS | 1 | 2277.254 | — |
| diagnostic/Ollama.text-revision.p95MB | 1 | 3987.656 | — |
| diagnostic/Ollama.text-revision.processPeakMB | 1 | 4804.824 | — |
| diagnostic/Ollama.text-revision.wall | 1 | 2.333 | — |
| diagnostic/Ollama.text.decodeTPS | 1 | 88.414 | — |
| diagnostic/Ollama.text.mJ | 1 | 225.983 | — |
| diagnostic/Ollama.text.review_s | 1 | 3.140 | — |
| diagnostic/http.admission.adaptive.activeTotalMS | 1 | 2613.930 | — |
| diagnostic/http.admission.adaptive.incomingFirstMS | 1 | 1615.765 | — |
| diagnostic/http.admission.adaptive.maxGapMS | 1 | 91.590 | — |
| diagnostic/http.admission.adaptive.p95GapMS | 1 | 88.425 | — |
| diagnostic/http.admission.whole.activeTotalMS | 1 | 2551.665 | — |
| diagnostic/http.admission.whole.incomingFirstMS | 1 | 1392.015 | — |
| diagnostic/http.admission.whole.maxGapMS | 1 | 1383.145 | — |
| diagnostic/http.admission.whole.p95GapMS | 1 | 9.370 | — |
| diagnostic/http.continuous.four.burstTPS | 1 | 325.100 | — |
| diagnostic/http.continuous.four.lastFirstMS | 1 | 148.700 | — |
| diagnostic/http.continuous.four.maxGapMS | 1 | 39.240 | — |
| diagnostic/http.continuous.four.worstP95MS | 1 | 11.230 | — |
| diagnostic/http.continuous.late.incomingFirstMS | 1 | 1606.830 | — |
| diagnostic/http.continuous.late.maxGapMS | 1 | 91.380 | — |
| diagnostic/http.continuous.late.worstP95MS | 1 | 87.830 | — |
| diagnostic/http.serial.four.burstTPS | 1 | 117.420 | — |
| diagnostic/http.serial.four.lastFirstMS | 1 | 2483.430 | — |
| diagnostic/http.serial.four.maxGapMS | 1 | 8.620 | — |
| diagnostic/http.serial.four.worstP95MS | 1 | 8.560 | — |
| diagnostic/http.serial.late.incomingFirstMS | 1 | 2421.050 | — |
| diagnostic/http.serial.late.maxGapMS | 1 | 8.470 | — |
| diagnostic/http.serial.late.worstP95MS | 1 | 8.400 | — |
| diagnostic/live.finishMS | 1 | 144.500 | — |
| diagnostic/live.firstDraftMS | 1 | 1503.550 | — |
| diagnostic/live.stableMS | 1 | 394.000 | — |
| diagnostic/metal.32k.sustained.gpuMillijoulesPerToken | 1 | 78.420 | — |
| diagnostic/metal.32k.sustained.gpuW | 1 | 6.986 | — |
| diagnostic/metal.32k.sustained.lastTen | 1 | 89.117 | — |
| diagnostic/metal.32k.sustained.lastTenP95ms | 1 | 11.804 | — |
| diagnostic/metal.32k.sustained.peakMB | 1 | 1616.251 | — |
| diagnostic/metal.32k.sustained.rate | 1 | 89.970 | — |
| diagnostic/metal.32k.sustained.wallRate | 1 | 89.931 | — |
| diagnostic/metal.agent.passed | 1 | 8.000 | — |
| diagnostic/metal.agent.seconds | 1 | 11.952 | — |
| diagnostic/metal.asr.ms | 1 | 243.947 | — |
| diagnostic/metal.burst-bf.peakMB | 1 | 980.174 | — |
| diagnostic/metal.burst-bf.tok_s | 1 | 246.400 | — |
| diagnostic/metal.burst-nv.peakMB | 1 | 1324.501 | — |
| diagnostic/metal.burst-nv.tok_s | 1 | 310.246 | — |
| diagnostic/metal.cli.bf16.peakMB | 1 | 1183.000 | — |
| diagnostic/metal.cli.bf16.tok_s | 1 | 88.512 | — |
| diagnostic/metal.cli.nvfp4.peakMB | 1 | 1527.000 | — |
| diagnostic/metal.cli.nvfp4.tok_s | 1 | 112.417 | — |
| diagnostic/metal.decode.both.p95ms | 1 | 11.769 | — |
| diagnostic/metal.decode.both.tok_s | 1 | 88.728 | — |
| diagnostic/metal.decode.serial.p95ms | 1 | 12.377 | — |
| diagnostic/metal.decode.serial.tok_s | 1 | 84.820 | — |
| diagnostic/metal.http.faster | 1 | 8.000 | — |
| diagnostic/metal.http.firstMS | 1 | 37.784 | — |
| diagnostic/metal.http.tok_s | 1 | 107.305 | — |
| diagnostic/metal.image.externalMS | 1 | 1114.019 | — |
| diagnostic/metal.image.ttft | 1 | 1045.868 | — |
| diagnostic/metal.long.code-review.tok_s | 1 | 97.719 | — |
| diagnostic/metal.long.fiction-analysis.tok_s | 1 | 97.422 | — |
| diagnostic/metal.long.incident-handoff.tok_s | 1 | 97.225 | — |
| diagnostic/metal.media.p95MB | 1 | 1788.873 | — |
| diagnostic/metal.media.p95MB.minSavingPct | 1 | 61.254 | — |
| diagnostic/metal.media.peakMB | 1 | 1821.198 | — |
| diagnostic/metal.media.peakMB.minSavingPct | 1 | 60.554 | — |
| diagnostic/metal.mixed-bf.peakMB | 1 | 977.291 | — |
| diagnostic/metal.mixed-bf.tok_s | 1 | 185.116 | — |
| diagnostic/metal.mixed.externalMS | 1 | 1363.679 | — |
| diagnostic/metal.mixed.ttft | 1 | 1315.152 | — |
| diagnostic/metal.overlapping.wall_s | 1 | 1.217 | — |
| diagnostic/metal.quality.passed | 1 | 16.000 | — |
| diagnostic/metal.speech.earlier | 1 | 24.000 | — |
| diagnostic/metal.speech.firstMS | 1 | 43.968 | — |
| diagnostic/metal.speech.p95MS | 1 | 56.366 | — |
| diagnostic/metal.speech.realTime | 1 | 5.877 | — |
| diagnostic/metal.widths.width2.tok_s | 1 | 194.474 | — |
| diagnostic/metal.widths.width3.tok_s | 1 | 247.679 | — |
| diagnostic/ollama.agent.passed | 1 | 8.000 | — |
| diagnostic/ollama.agent.seconds | 1 | 13.814 | — |
| diagnostic/ollama.asr.ms | 1 | 274.489 | — |
| diagnostic/ollama.burst-bf.peakMB | 1 | 2732.444 | — |
| diagnostic/ollama.burst-bf.tok_s | 1 | 249.430 | — |
| diagnostic/ollama.burst-nv.peakMB | 1 | 2757.217 | — |
| diagnostic/ollama.burst-nv.tok_s | 1 | 223.123 | — |
| diagnostic/ollama.http.firstMS | 1 | 60.788 | — |
| diagnostic/ollama.http.tok_s | 1 | 85.483 | — |
| diagnostic/ollama.image.externalMS | 1 | 2923.226 | — |
| diagnostic/ollama.image.ttft | 1 | 2849.314 | — |
| diagnostic/ollama.media.p95MB | 1 | 4633.284 | — |
| diagnostic/ollama.media.peakMB | 1 | 4633.284 | — |
| diagnostic/ollama.mixed-bf.peakMB | 1 | 2741.308 | — |
| diagnostic/ollama.mixed-bf.tok_s | 1 | 181.882 | — |
| diagnostic/ollama.mixed.externalMS | 1 | 3464.617 | — |
| diagnostic/ollama.mixed.ttft | 1 | 3408.899 | — |
| diagnostic/ollama.overlapping.wall_s | 1 | 2.531 | — |
| diagnostic/ollama.quality.passed | 1 | 14.000 | — |
| diagnostic/ollama.speech.firstMS | 1 | 86.045 | — |
| diagnostic/ollama.speech.p95MS | 1 | 134.372 | — |
| diagnostic/ollama.speech.realTime | 1 | 5.137 | — |
| diagnostic/paired.publicStream32K.first_wins | 1 | 6.000 | — |
| diagnostic/paired.publicStream32K.mean_saved_s | 1 | 2.441 | — |
| diagnostic/paired.publicStream32K.wall_wins | 1 | 6.000 | — |
| diagnostic/prefix.bf16.resume.0.first_ms | 1 | 349.659 | — |
| diagnostic/prefix.bf16.resume.0.worker_peak_mb | 1 | 1277.000 | — |
| diagnostic/prefix.bf16.resume.64.first_ms | 1 | 38.340 | — |
| diagnostic/prefix.bf16.resume.64.worker_peak_mb | 1 | 1278.000 | — |
| diagnostic/prefix.bf16.shared.0.first_ms | 1 | 339.758 | — |
| diagnostic/prefix.bf16.shared.0.worker_peak_mb | 1 | 1277.000 | — |
| diagnostic/prefix.bf16.shared.64.first_ms | 1 | 56.474 | — |
| diagnostic/prefix.bf16.shared.64.worker_peak_mb | 1 | 1300.000 | — |
| diagnostic/prefix.cow.resume.0.first_ms | 1 | 15414.505 | — |
| diagnostic/prefix.cow.resume.0.worker_peak_mb | 1 | 1627.000 | — |
| diagnostic/prefix.cow.resume.64.first_ms | 1 | 88.593 | — |
| diagnostic/prefix.cow.resume.64.worker_peak_mb | 1 | 1638.000 | — |
| diagnostic/prefix.cow.shared.0.first_ms | 1 | 15802.715 | — |
| diagnostic/prefix.cow.shared.0.worker_peak_mb | 1 | 1627.000 | — |
| diagnostic/prefix.cow.shared.64.first_ms | 1 | 282.980 | — |
| diagnostic/prefix.cow.shared.64.worker_peak_mb | 1 | 1647.000 | — |
| diagnostic/prefix.hit.interrupt.0.first_ms | 1 | 16014.444 | — |
| diagnostic/prefix.hit.interrupt.0.worker_peak_mb | 1 | 1627.000 | — |
| diagnostic/prefix.hit.interrupt.256.first_ms | 1 | 15956.798 | — |
| diagnostic/prefix.hit.interrupt.256.worker_peak_mb | 1 | 1849.000 | — |
| diagnostic/prefix.hit.resume.0.first_ms | 1 | 16070.535 | — |
| diagnostic/prefix.hit.resume.0.worker_peak_mb | 1 | 1627.000 | — |
| diagnostic/prefix.hit.resume.256.first_ms | 1 | 122.915 | — |
| diagnostic/prefix.hit.resume.256.worker_peak_mb | 1 | 1849.000 | — |
| diagnostic/prefix.miss.interrupt.0.first_ms | 1 | 16019.522 | — |
| diagnostic/prefix.miss.interrupt.0.worker_peak_mb | 1 | 1627.000 | — |
| diagnostic/prefix.miss.interrupt.64.first_ms | 1 | 16022.501 | — |
| diagnostic/prefix.miss.interrupt.64.worker_peak_mb | 1 | 1629.000 | — |
| diagnostic/prefix.miss.resume.0.first_ms | 1 | 15980.658 | — |
| diagnostic/prefix.miss.resume.0.worker_peak_mb | 1 | 1627.000 | — |
| diagnostic/prefix.miss.resume.64.first_ms | 1 | 16007.910 | — |
| diagnostic/prefix.miss.resume.64.worker_peak_mb | 1 | 1629.000 | — |
| diagnostic/prefix.short.resume.0.first_ms | 1 | 341.164 | — |
| diagnostic/prefix.short.resume.0.worker_peak_mb | 1 | 1621.000 | — |
| diagnostic/prefix.short.resume.64.first_ms | 1 | 35.891 | — |
| diagnostic/prefix.short.resume.64.worker_peak_mb | 1 | 1623.000 | — |
| diagnostic/prefix.short.shared.0.first_ms | 1 | 331.587 | — |
| diagnostic/prefix.short.shared.0.worker_peak_mb | 1 | 1621.000 | — |
| diagnostic/prefix.short.shared.64.first_ms | 1 | 54.084 | — |
| diagnostic/prefix.short.shared.64.worker_peak_mb | 1 | 1644.000 | — |
| diagnostic/probe.second-pass/features.features.invoice.cold.done_ms | 1 | 1167.208 | — |
| diagnostic/probe.second-pass/features.features.invoice.cold.first_ms | 1 | 1143.151 | — |
| diagnostic/probe.second-pass/features.features.invoice.cold.p95_mb | 1 | 1599.219 | — |
| diagnostic/probe.second-pass/features.features.invoice.cold.peak_mb | 1 | 1647.733 | — |
| diagnostic/probe.second-pass/features.features.invoice.cold.prepare_ms | 1 | 503.907 | — |
| diagnostic/probe.second-pass/features.features.invoice.cold.wall_ms | 1 | 1167.334 | — |
| diagnostic/probe.second-pass/features.features.invoice.off.done_ms | 1 | 1163.200 | — |
| diagnostic/probe.second-pass/features.features.invoice.off.first_ms | 1 | 1139.348 | — |
| diagnostic/probe.second-pass/features.features.invoice.off.p95_mb | 1 | 1591.634 | — |
| diagnostic/probe.second-pass/features.features.invoice.off.peak_mb | 1 | 1679.853 | — |
| diagnostic/probe.second-pass/features.features.invoice.off.prepare_ms | 1 | 503.801 | — |
| diagnostic/probe.second-pass/features.features.invoice.off.wall_ms | 1 | 1163.338 | — |
| diagnostic/probe.second-pass/features.features.invoice.repeat.done_ms | 1 | 654.284 | — |
| diagnostic/probe.second-pass/features.features.invoice.repeat.first_ms | 1 | 630.515 | — |
| diagnostic/probe.second-pass/features.features.invoice.repeat.p95_mb | 1 | 1598.540 | — |
| diagnostic/probe.second-pass/features.features.invoice.repeat.peak_mb | 1 | 1646.102 | — |
| diagnostic/probe.second-pass/features.features.invoice.repeat.prepare_ms | 1 | 0.140 | — |
| diagnostic/probe.second-pass/features.features.invoice.repeat.wall_ms | 1 | 654.419 | — |
| diagnostic/probe.second-pass/features.features.mixed-amount.cold.done_ms | 1 | 1342.830 | — |
| diagnostic/probe.second-pass/features.features.mixed-amount.cold.first_ms | 1 | 1292.983 | — |
| diagnostic/probe.second-pass/features.features.mixed-amount.cold.p95_mb | 1 | 1864.133 | — |
| diagnostic/probe.second-pass/features.features.mixed-amount.cold.peak_mb | 1 | 1901.087 | — |
| diagnostic/probe.second-pass/features.features.mixed-amount.cold.prepare_ms | 1 | 534.995 | — |
| diagnostic/probe.second-pass/features.features.mixed-amount.cold.wall_ms | 1 | 1342.964 | — |
| diagnostic/probe.second-pass/features.features.mixed-amount.off.done_ms | 1 | 1345.638 | — |
| diagnostic/probe.second-pass/features.features.mixed-amount.off.first_ms | 1 | 1297.767 | — |
| diagnostic/probe.second-pass/features.features.mixed-amount.off.p95_mb | 1 | 1830.677 | — |
| diagnostic/probe.second-pass/features.features.mixed-amount.off.peak_mb | 1 | 1834.871 | — |
| diagnostic/probe.second-pass/features.features.mixed-amount.off.prepare_ms | 1 | 529.587 | — |
| diagnostic/probe.second-pass/features.features.mixed-amount.off.wall_ms | 1 | 1345.785 | — |
| diagnostic/probe.second-pass/features.features.mixed-amount.repeat.done_ms | 1 | 808.925 | — |
| diagnostic/probe.second-pass/features.features.mixed-amount.repeat.first_ms | 1 | 760.853 | — |
| diagnostic/probe.second-pass/features.features.mixed-amount.repeat.p95_mb | 1 | 1871.350 | — |
| diagnostic/probe.second-pass/features.features.mixed-amount.repeat.peak_mb | 1 | 1901.087 | — |
| diagnostic/probe.second-pass/features.features.mixed-amount.repeat.prepare_ms | 1 | 42.442 | — |
| diagnostic/probe.second-pass/features.features.mixed-amount.repeat.wall_ms | 1 | 809.083 | — |
| diagnostic/probe.second-pass/features.features.movie.cold.done_ms | 1 | 308.856 | — |
| diagnostic/probe.second-pass/features.features.movie.cold.first_ms | 1 | 297.215 | — |
| diagnostic/probe.second-pass/features.features.movie.cold.p95_mb | 1 | 1568.270 | — |
| diagnostic/probe.second-pass/features.features.movie.cold.peak_mb | 1 | 1649.363 | — |
| diagnostic/probe.second-pass/features.features.movie.cold.prepare_ms | 1 | 125.364 | — |
| diagnostic/probe.second-pass/features.features.movie.cold.wall_ms | 1 | 309.019 | — |
| diagnostic/probe.second-pass/features.features.movie.off.done_ms | 1 | 308.477 | — |
| diagnostic/probe.second-pass/features.features.movie.off.first_ms | 1 | 296.841 | — |
| diagnostic/probe.second-pass/features.features.movie.off.p95_mb | 1 | 1569.090 | — |
| diagnostic/probe.second-pass/features.features.movie.off.peak_mb | 1 | 1679.853 | — |
| diagnostic/probe.second-pass/features.features.movie.off.prepare_ms | 1 | 124.865 | — |
| diagnostic/probe.second-pass/features.features.movie.off.wall_ms | 1 | 308.646 | — |
| diagnostic/probe.second-pass/features.features.movie.repeat.done_ms | 1 | 253.575 | — |
| diagnostic/probe.second-pass/features.features.movie.repeat.first_ms | 1 | 241.827 | — |
| diagnostic/probe.second-pass/features.features.movie.repeat.p95_mb | 1 | 1568.320 | — |
| diagnostic/probe.second-pass/features.features.movie.repeat.peak_mb | 1 | 1649.363 | — |
| diagnostic/probe.second-pass/features.features.movie.repeat.prepare_ms | 1 | 69.930 | — |
| diagnostic/probe.second-pass/features.features.movie.repeat.wall_ms | 1 | 253.750 | — |
| diagnostic/probe.second-pass/features.features.ocr768.cold.done_ms | 1 | 386.445 | — |
| diagnostic/probe.second-pass/features.features.ocr768.cold.first_ms | 1 | 363.236 | — |
| diagnostic/probe.second-pass/features.features.ocr768.cold.p95_mb | 1 | 1688.439 | — |
| diagnostic/probe.second-pass/features.features.ocr768.cold.peak_mb | 1 | 1712.147 | — |
| diagnostic/probe.second-pass/features.features.ocr768.cold.prepare_ms | 1 | 99.478 | — |
| diagnostic/probe.second-pass/features.features.ocr768.cold.wall_ms | 1 | 386.552 | — |
| diagnostic/probe.second-pass/features.features.ocr768.off.done_ms | 1 | 386.790 | — |
| diagnostic/probe.second-pass/features.features.ocr768.off.first_ms | 1 | 363.615 | — |
| diagnostic/probe.second-pass/features.features.ocr768.off.p95_mb | 1 | 1681.509 | — |
| diagnostic/probe.second-pass/features.features.ocr768.off.peak_mb | 1 | 1693.076 | — |
| diagnostic/probe.second-pass/features.features.ocr768.off.prepare_ms | 1 | 99.934 | — |
| diagnostic/probe.second-pass/features.features.ocr768.off.wall_ms | 1 | 386.892 | — |
| diagnostic/probe.second-pass/features.features.ocr768.repeat.done_ms | 1 | 286.724 | — |
| diagnostic/probe.second-pass/features.features.ocr768.repeat.first_ms | 1 | 263.487 | — |
| diagnostic/probe.second-pass/features.features.ocr768.repeat.p95_mb | 1 | 1688.439 | — |
| diagnostic/probe.second-pass/features.features.ocr768.repeat.peak_mb | 1 | 1712.147 | — |
| diagnostic/probe.second-pass/features.features.ocr768.repeat.prepare_ms | 1 | 0.076 | — |
| diagnostic/probe.second-pass/features.features.ocr768.repeat.wall_ms | 1 | 286.835 | — |
| diagnostic/probe.second-pass/features.features.odd.cold.done_ms | 1 | 277.738 | — |
| diagnostic/probe.second-pass/features.features.odd.cold.first_ms | 1 | 266.117 | — |
| diagnostic/probe.second-pass/features.features.odd.cold.p95_mb | 1 | 1568.918 | — |
| diagnostic/probe.second-pass/features.features.odd.cold.peak_mb | 1 | 1649.363 | — |
| diagnostic/probe.second-pass/features.features.odd.cold.prepare_ms | 1 | 120.055 | — |
| diagnostic/probe.second-pass/features.features.odd.cold.wall_ms | 1 | 277.896 | — |
| diagnostic/probe.second-pass/features.features.odd.off.done_ms | 1 | 276.794 | — |
| diagnostic/probe.second-pass/features.features.odd.off.first_ms | 1 | 265.163 | — |
| diagnostic/probe.second-pass/features.features.odd.off.p95_mb | 1 | 1568.869 | — |
| diagnostic/probe.second-pass/features.features.odd.off.peak_mb | 1 | 1679.853 | — |
| diagnostic/probe.second-pass/features.features.odd.off.prepare_ms | 1 | 118.951 | — |
| diagnostic/probe.second-pass/features.features.odd.off.wall_ms | 1 | 276.959 | — |
| diagnostic/probe.second-pass/features.features.odd.repeat.done_ms | 1 | 223.563 | — |
| diagnostic/probe.second-pass/features.features.odd.repeat.first_ms | 1 | 211.841 | — |
| diagnostic/probe.second-pass/features.features.odd.repeat.p95_mb | 1 | 1568.934 | — |
| diagnostic/probe.second-pass/features.features.odd.repeat.peak_mb | 1 | 1649.363 | — |
| diagnostic/probe.second-pass/features.features.odd.repeat.prepare_ms | 1 | 65.866 | — |
| diagnostic/probe.second-pass/features.features.odd.repeat.wall_ms | 1 | 223.731 | — |
| diagnostic/probe.second-pass/features.features.screen-highlight.cold.done_ms | 1 | 1246.232 | — |
| diagnostic/probe.second-pass/features.features.screen-highlight.cold.first_ms | 1 | 1198.088 | — |
| diagnostic/probe.second-pass/features.features.screen-highlight.cold.p95_mb | 1 | 1758.284 | — |
| diagnostic/probe.second-pass/features.features.screen-highlight.cold.peak_mb | 1 | 1832.323 | — |
| diagnostic/probe.second-pass/features.features.screen-highlight.cold.prepare_ms | 1 | 525.507 | — |
| diagnostic/probe.second-pass/features.features.screen-highlight.cold.wall_ms | 1 | 1246.372 | — |
| diagnostic/probe.second-pass/features.features.screen-highlight.off.done_ms | 1 | 1250.062 | — |
| diagnostic/probe.second-pass/features.features.screen-highlight.off.first_ms | 1 | 1202.098 | — |
| diagnostic/probe.second-pass/features.features.screen-highlight.off.p95_mb | 1 | 1746.496 | — |
| diagnostic/probe.second-pass/features.features.screen-highlight.off.peak_mb | 1 | 1790.249 | — |
| diagnostic/probe.second-pass/features.features.screen-highlight.off.prepare_ms | 1 | 522.210 | — |
| diagnostic/probe.second-pass/features.features.screen-highlight.off.wall_ms | 1 | 1250.212 | — |
| diagnostic/probe.second-pass/features.features.screen-highlight.repeat.done_ms | 1 | 715.383 | — |
| diagnostic/probe.second-pass/features.features.screen-highlight.repeat.first_ms | 1 | 667.498 | — |
| diagnostic/probe.second-pass/features.features.screen-highlight.repeat.p95_mb | 1 | 1755.998 | — |
| diagnostic/probe.second-pass/features.features.screen-highlight.repeat.peak_mb | 1 | 1832.323 | — |
| diagnostic/probe.second-pass/features.features.screen-highlight.repeat.prepare_ms | 1 | 0.143 | — |
| diagnostic/probe.second-pass/features.features.screen-highlight.repeat.wall_ms | 1 | 715.538 | — |
| diagnostic/probe.second-pass/features.features.shapes.cold.done_ms | 1 | 163.928 | — |
| diagnostic/probe.second-pass/features.features.shapes.cold.first_ms | 1 | 152.429 | — |
| diagnostic/probe.second-pass/features.features.shapes.cold.p95_mb | 1 | 1145.940 | — |
| diagnostic/probe.second-pass/features.features.shapes.cold.peak_mb | 1 | 1154.361 | — |
| diagnostic/probe.second-pass/features.features.shapes.cold.prepare_ms | 1 | 41.771 | — |
| diagnostic/probe.second-pass/features.features.shapes.cold.wall_ms | 1 | 164.012 | — |
| diagnostic/probe.second-pass/features.features.shapes.off.done_ms | 1 | 164.231 | — |
| diagnostic/probe.second-pass/features.features.shapes.off.first_ms | 1 | 152.698 | — |
| diagnostic/probe.second-pass/features.features.shapes.off.p95_mb | 1 | 1144.055 | — |
| diagnostic/probe.second-pass/features.features.shapes.off.peak_mb | 1 | 1147.562 | — |
| diagnostic/probe.second-pass/features.features.shapes.off.prepare_ms | 1 | 41.919 | — |
| diagnostic/probe.second-pass/features.features.shapes.off.wall_ms | 1 | 164.312 | — |
| diagnostic/probe.second-pass/features.features.shapes.repeat.done_ms | 1 | 122.134 | — |
| diagnostic/probe.second-pass/features.features.shapes.repeat.first_ms | 1 | 110.623 | — |
| diagnostic/probe.second-pass/features.features.shapes.repeat.p95_mb | 1 | 1145.931 | — |
| diagnostic/probe.second-pass/features.features.shapes.repeat.peak_mb | 1 | 1155.172 | — |
| diagnostic/probe.second-pass/features.features.shapes.repeat.prepare_ms | 1 | 0.076 | — |
| diagnostic/probe.second-pass/features.features.shapes.repeat.wall_ms | 1 | 122.222 | — |
| diagnostic/probe.second-pass/features.features.spoken-jpeg.cold.done_ms | 1 | 1396.722 | — |
| diagnostic/probe.second-pass/features.features.spoken-jpeg.cold.first_ms | 1 | 1348.577 | — |
| diagnostic/probe.second-pass/features.features.spoken-jpeg.cold.p95_mb | 1 | 1962.945 | — |
| diagnostic/probe.second-pass/features.features.spoken-jpeg.cold.peak_mb | 1 | 2001.202 | — |
| diagnostic/probe.second-pass/features.features.spoken-jpeg.cold.prepare_ms | 1 | 548.673 | — |
| diagnostic/probe.second-pass/features.features.spoken-jpeg.cold.wall_ms | 1 | 1396.868 | — |
| diagnostic/probe.second-pass/features.features.spoken-jpeg.off.done_ms | 1 | 1382.712 | — |
| diagnostic/probe.second-pass/features.features.spoken-jpeg.off.first_ms | 1 | 1334.482 | — |
| diagnostic/probe.second-pass/features.features.spoken-jpeg.off.p95_mb | 1 | 1910.811 | — |
| diagnostic/probe.second-pass/features.features.spoken-jpeg.off.peak_mb | 1 | 1919.339 | — |
| diagnostic/probe.second-pass/features.features.spoken-jpeg.off.prepare_ms | 1 | 546.956 | — |
| diagnostic/probe.second-pass/features.features.spoken-jpeg.off.wall_ms | 1 | 1382.869 | — |
| diagnostic/probe.second-pass/features.features.spoken-jpeg.repeat.done_ms | 1 | 816.360 | — |
| diagnostic/probe.second-pass/features.features.spoken-jpeg.repeat.first_ms | 1 | 768.214 | — |
| diagnostic/probe.second-pass/features.features.spoken-jpeg.repeat.p95_mb | 1 | 1961.765 | — |
| diagnostic/probe.second-pass/features.features.spoken-jpeg.repeat.peak_mb | 1 | 1998.654 | — |
| diagnostic/probe.second-pass/features.features.spoken-jpeg.repeat.prepare_ms | 1 | 42.640 | — |
| diagnostic/probe.second-pass/features.features.spoken-jpeg.repeat.wall_ms | 1 | 816.515 | — |
| diagnostic/public.MLX-VLM.IFEval-1001.decodeTPS | 1 | 86.667 | — |
| diagnostic/public.MLX-VLM.IFEval-1001.firstTextMS | 1 | 47.106 | — |
| diagnostic/public.MLX-VLM.IFEval-1001.p95MB | 1 | 2591.788 | — |
| diagnostic/public.MLX-VLM.IFEval-1001.processPeakMB | 1 | 2753.825 | — |
| diagnostic/public.MLX-VLM.IFEval-1001.wall | 1 | 3.071 | — |
| diagnostic/public.MLX-VLM.IFEval-1005.decodeTPS | 1 | 84.858 | — |
| diagnostic/public.MLX-VLM.IFEval-1005.firstTextMS | 1 | 51.643 | — |
| diagnostic/public.MLX-VLM.IFEval-1005.p95MB | 1 | 2596.670 | — |
| diagnostic/public.MLX-VLM.IFEval-1005.processPeakMB | 1 | 2842.709 | — |
| diagnostic/public.MLX-VLM.IFEval-1005.wall | 1 | 6.075 | — |
| diagnostic/public.MLX-VLM.IFEval-102.decodeTPS | 1 | 85.372 | — |
| diagnostic/public.MLX-VLM.IFEval-102.firstTextMS | 1 | 76.195 | — |
| diagnostic/public.MLX-VLM.IFEval-102.p95MB | 1 | 2585.283 | — |
| diagnostic/public.MLX-VLM.IFEval-102.processPeakMB | 1 | 2771.193 | — |
| diagnostic/public.MLX-VLM.IFEval-102.wall | 1 | 1.799 | — |
| diagnostic/public.MLX-VLM.IFEval-1075.decodeTPS | 1 | 85.982 | — |
| diagnostic/public.MLX-VLM.IFEval-1075.firstTextMS | 1 | 47.090 | — |
| diagnostic/public.MLX-VLM.IFEval-1075.p95MB | 1 | 2591.722 | — |
| diagnostic/public.MLX-VLM.IFEval-1075.processPeakMB | 1 | 2753.825 | — |
| diagnostic/public.MLX-VLM.IFEval-1075.wall | 1 | 3.281 | — |
| diagnostic/public.MLX-VLM.IFEval-1094.decodeTPS | 1 | 84.531 | — |
| diagnostic/public.MLX-VLM.IFEval-1094.firstTextMS | 1 | 48.621 | — |
| diagnostic/public.MLX-VLM.IFEval-1094.p95MB | 1 | 2591.722 | — |
| diagnostic/public.MLX-VLM.IFEval-1094.processPeakMB | 1 | 2753.825 | — |
| diagnostic/public.MLX-VLM.IFEval-1094.wall | 1 | 4.379 | — |
| diagnostic/public.MLX-VLM.IFEval-1128.decodeTPS | 1 | 85.403 | — |
| diagnostic/public.MLX-VLM.IFEval-1128.firstTextMS | 1 | 52.165 | — |
| diagnostic/public.MLX-VLM.IFEval-1128.p95MB | 1 | 2716.503 | — |
| diagnostic/public.MLX-VLM.IFEval-1128.processPeakMB | 1 | 2753.825 | — |
| diagnostic/public.MLX-VLM.IFEval-1128.wall | 1 | 0.252 | — |
| diagnostic/public.MLX-VLM.IFEval-1162.decodeTPS | 1 | 87.629 | — |
| diagnostic/public.MLX-VLM.IFEval-1162.firstTextMS | 1 | 39.260 | — |
| diagnostic/public.MLX-VLM.IFEval-1162.p95MB | 1 | 2590.297 | — |
| diagnostic/public.MLX-VLM.IFEval-1162.processPeakMB | 1 | 2753.825 | — |
| diagnostic/public.MLX-VLM.IFEval-1162.wall | 1 | 0.416 | — |
| diagnostic/public.MLX-VLM.IFEval-122.decodeTPS | 1 | 87.196 | — |
| diagnostic/public.MLX-VLM.IFEval-122.firstTextMS | 1 | 48.036 | — |
| diagnostic/public.MLX-VLM.IFEval-122.p95MB | 1 | 2591.640 | — |
| diagnostic/public.MLX-VLM.IFEval-122.processPeakMB | 1 | 2690.862 | — |
| diagnostic/public.MLX-VLM.IFEval-122.wall | 1 | 3.593 | — |
| diagnostic/public.MLX-VLM.IFEval-1220.decodeTPS | 1 | 85.023 | — |
| diagnostic/public.MLX-VLM.IFEval-1220.firstTextMS | 1 | 50.510 | — |
| diagnostic/public.MLX-VLM.IFEval-1220.p95MB | 1 | 2585.234 | — |
| diagnostic/public.MLX-VLM.IFEval-1220.processPeakMB | 1 | 2753.825 | — |
| diagnostic/public.MLX-VLM.IFEval-1220.wall | 1 | 1.486 | — |
| diagnostic/public.MLX-VLM.IFEval-1286.decodeTPS | 1 | 85.428 | — |
| diagnostic/public.MLX-VLM.IFEval-1286.firstTextMS | 1 | 54.604 | — |
| diagnostic/public.MLX-VLM.IFEval-1286.p95MB | 1 | 2591.739 | — |
| diagnostic/public.MLX-VLM.IFEval-1286.processPeakMB | 1 | 2771.193 | — |
| diagnostic/public.MLX-VLM.IFEval-1286.wall | 1 | 3.087 | — |
| diagnostic/public.MLX-VLM.IFEval-1322.decodeTPS | 1 | 85.230 | — |
| diagnostic/public.MLX-VLM.IFEval-1322.firstTextMS | 1 | 49.070 | — |
| diagnostic/public.MLX-VLM.IFEval-1322.p95MB | 1 | 2596.621 | — |
| diagnostic/public.MLX-VLM.IFEval-1322.processPeakMB | 1 | 2753.825 | — |
| diagnostic/public.MLX-VLM.IFEval-1322.wall | 1 | 6.046 | — |
| diagnostic/public.MLX-VLM.IFEval-1372.decodeTPS | 1 | 84.009 | — |
| diagnostic/public.MLX-VLM.IFEval-1372.firstTextMS | 1 | 52.728 | — |
| diagnostic/public.MLX-VLM.IFEval-1372.p95MB | 1 | 2591.804 | — |
| diagnostic/public.MLX-VLM.IFEval-1372.processPeakMB | 1 | 2842.709 | — |
| diagnostic/public.MLX-VLM.IFEval-1372.wall | 1 | 5.672 | — |
| diagnostic/public.MLX-VLM.IFEval-1531.decodeTPS | 1 | 84.522 | — |
| diagnostic/public.MLX-VLM.IFEval-1531.firstTextMS | 1 | 53.893 | — |
| diagnostic/public.MLX-VLM.IFEval-1531.p95MB | 1 | 2596.850 | — |
| diagnostic/public.MLX-VLM.IFEval-1531.processPeakMB | 1 | 2771.193 | — |
| diagnostic/public.MLX-VLM.IFEval-1531.wall | 1 | 6.101 | — |
| diagnostic/public.MLX-VLM.IFEval-1551.decodeTPS | 1 | 85.684 | — |
| diagnostic/public.MLX-VLM.IFEval-1551.firstTextMS | 1 | 51.431 | — |
| diagnostic/public.MLX-VLM.IFEval-1551.p95MB | 1 | 2592.115 | — |
| diagnostic/public.MLX-VLM.IFEval-1551.processPeakMB | 1 | 2753.825 | — |
| diagnostic/public.MLX-VLM.IFEval-1551.wall | 1 | 4.557 | — |
| diagnostic/public.MLX-VLM.IFEval-1776.decodeTPS | 1 | 87.273 | — |
| diagnostic/public.MLX-VLM.IFEval-1776.firstTextMS | 1 | 65.230 | — |
| diagnostic/public.MLX-VLM.IFEval-1776.p95MB | 1 | 2592.214 | — |
| diagnostic/public.MLX-VLM.IFEval-1776.processPeakMB | 1 | 2753.825 | — |
| diagnostic/public.MLX-VLM.IFEval-1776.wall | 1 | 2.220 | — |
| diagnostic/public.MLX-VLM.IFEval-2485.decodeTPS | 1 | 85.052 | — |
| diagnostic/public.MLX-VLM.IFEval-2485.firstTextMS | 1 | 81.354 | — |
| diagnostic/public.MLX-VLM.IFEval-2485.p95MB | 1 | 2824.408 | — |
| diagnostic/public.MLX-VLM.IFEval-2485.processPeakMB | 1 | 2842.709 | — |
| diagnostic/public.MLX-VLM.IFEval-2485.wall | 1 | 1.069 | — |
| diagnostic/public.MLX-VLM.OCRBench-0.decodeTPS | 1 | 86.818 | — |
| diagnostic/public.MLX-VLM.OCRBench-0.firstTextMS | 1 | 89.195 | — |
| diagnostic/public.MLX-VLM.OCRBench-0.p95MB | 1 | 3017.985 | — |
| diagnostic/public.MLX-VLM.OCRBench-0.processPeakMB | 1 | 3017.985 | — |
| diagnostic/public.MLX-VLM.OCRBench-0.wall | 1 | 0.113 | — |
| diagnostic/public.MLX-VLM.OCRBench-166.decodeTPS | 1 | 86.783 | — |
| diagnostic/public.MLX-VLM.OCRBench-166.firstTextMS | 1 | 82.284 | — |
| diagnostic/public.MLX-VLM.OCRBench-166.p95MB | 1 | 3012.660 | — |
| diagnostic/public.MLX-VLM.OCRBench-166.processPeakMB | 1 | 3017.985 | — |
| diagnostic/public.MLX-VLM.OCRBench-166.wall | 1 | 0.106 | — |
| diagnostic/public.MLX-VLM.OCRBench-249.decodeTPS | 1 | 86.809 | — |
| diagnostic/public.MLX-VLM.OCRBench-249.firstTextMS | 1 | 82.244 | — |
| diagnostic/public.MLX-VLM.OCRBench-249.p95MB | 1 | 3013.987 | — |
| diagnostic/public.MLX-VLM.OCRBench-249.processPeakMB | 1 | 3017.985 | — |
| diagnostic/public.MLX-VLM.OCRBench-249.wall | 1 | 0.106 | — |
| diagnostic/public.MLX-VLM.OCRBench-332.decodeTPS | 1 | 86.667 | — |
| diagnostic/public.MLX-VLM.OCRBench-332.firstTextMS | 1 | 82.109 | — |
| diagnostic/public.MLX-VLM.OCRBench-332.p95MB | 1 | 2953.121 | — |
| diagnostic/public.MLX-VLM.OCRBench-332.processPeakMB | 1 | 3017.985 | — |
| diagnostic/public.MLX-VLM.OCRBench-332.wall | 1 | 0.244 | — |
| diagnostic/public.MLX-VLM.OCRBench-415.decodeTPS | 1 | 86.530 | — |
| diagnostic/public.MLX-VLM.OCRBench-415.firstTextMS | 1 | 222.066 | — |
| diagnostic/public.MLX-VLM.OCRBench-415.p95MB | 1 | 3925.298 | — |
| diagnostic/public.MLX-VLM.OCRBench-415.processPeakMB | 1 | 3925.298 | — |
| diagnostic/public.MLX-VLM.OCRBench-415.wall | 1 | 0.257 | — |
| diagnostic/public.MLX-VLM.OCRBench-498.decodeTPS | 1 | 86.817 | — |
| diagnostic/public.MLX-VLM.OCRBench-498.firstTextMS | 1 | 123.638 | — |
| diagnostic/public.MLX-VLM.OCRBench-498.p95MB | 1 | 3449.523 | — |
| diagnostic/public.MLX-VLM.OCRBench-498.processPeakMB | 1 | 3925.298 | — |
| diagnostic/public.MLX-VLM.OCRBench-498.wall | 1 | 0.527 | — |
| diagnostic/public.MLX-VLM.OCRBench-581.decodeTPS | 1 | 86.546 | — |
| diagnostic/public.MLX-VLM.OCRBench-581.firstTextMS | 1 | 287.589 | — |
| diagnostic/public.MLX-VLM.OCRBench-581.p95MB | 1 | 4164.783 | — |
| diagnostic/public.MLX-VLM.OCRBench-581.processPeakMB | 1 | 4164.783 | — |
| diagnostic/public.MLX-VLM.OCRBench-581.wall | 1 | 0.519 | — |
| diagnostic/public.MLX-VLM.OCRBench-664.decodeTPS | 1 | 85.761 | — |
| diagnostic/public.MLX-VLM.OCRBench-664.firstTextMS | 1 | 713.950 | — |
| diagnostic/public.MLX-VLM.OCRBench-664.p95MB | 1 | 4838.214 | — |
| diagnostic/public.MLX-VLM.OCRBench-664.processPeakMB | 1 | 4838.214 | — |
| diagnostic/public.MLX-VLM.OCRBench-664.wall | 1 | 1.029 | — |
| diagnostic/public.MLX-VLM.OCRBench-747.decodeTPS | 1 | 84.532 | — |
| diagnostic/public.MLX-VLM.OCRBench-747.firstTextMS | 1 | 688.987 | — |
| diagnostic/public.MLX-VLM.OCRBench-747.p95MB | 1 | 4795.731 | — |
| diagnostic/public.MLX-VLM.OCRBench-747.processPeakMB | 1 | 4838.214 | — |
| diagnostic/public.MLX-VLM.OCRBench-747.wall | 1 | 0.725 | — |
| diagnostic/public.MLX-VLM.OCRBench-83.firstTextMS | 1 | 82.242 | — |
| diagnostic/public.MLX-VLM.OCRBench-83.p95MB | 1 | 2983.677 | — |
| diagnostic/public.MLX-VLM.OCRBench-83.processPeakMB | 1 | 3017.985 | — |
| diagnostic/public.MLX-VLM.OCRBench-83.wall | 1 | 0.094 | — |
| diagnostic/public.MLX-VLM.OCRBench-830.decodeTPS | 1 | 85.813 | — |
| diagnostic/public.MLX-VLM.OCRBench-830.firstTextMS | 1 | 484.775 | — |
| diagnostic/public.MLX-VLM.OCRBench-830.p95MB | 1 | 4548.316 | — |
| diagnostic/public.MLX-VLM.OCRBench-830.processPeakMB | 1 | 4838.214 | — |
| diagnostic/public.MLX-VLM.OCRBench-830.wall | 1 | 0.509 | — |
| diagnostic/public.MLX-VLM.OCRBench-913.decodeTPS | 1 | 83.260 | — |
| diagnostic/public.MLX-VLM.OCRBench-913.firstTextMS | 1 | 84.937 | — |
| diagnostic/public.MLX-VLM.OCRBench-913.p95MB | 1 | 3127.414 | — |
| diagnostic/public.MLX-VLM.OCRBench-913.processPeakMB | 1 | 4838.214 | — |
| diagnostic/public.MLX-VLM.OCRBench-913.wall | 1 | 0.313 | — |
| diagnostic/public.MLX-VLM.OmniBench-0.firstTextMS | 1 | 1564.780 | — |
| diagnostic/public.MLX-VLM.OmniBench-0.p95MB | 1 | 4950.199 | — |
| diagnostic/public.MLX-VLM.OmniBench-0.processPeakMB | 1 | 4958.621 | — |
| diagnostic/public.MLX-VLM.OmniBench-0.wall | 1 | 1.577 | — |
| diagnostic/public.MLX-VLM.OmniBench-190.firstTextMS | 1 | 1008.748 | — |
| diagnostic/public.MLX-VLM.OmniBench-190.p95MB | 1 | 5091.855 | — |
| diagnostic/public.MLX-VLM.OmniBench-190.processPeakMB | 1 | 5091.855 | — |
| diagnostic/public.MLX-VLM.OmniBench-190.wall | 1 | 1.021 | — |
| diagnostic/public.MLX-VLM.OmniBench-285.firstTextMS | 1 | 989.722 | — |
| diagnostic/public.MLX-VLM.OmniBench-285.p95MB | 1 | 5144.497 | — |
| diagnostic/public.MLX-VLM.OmniBench-285.processPeakMB | 1 | 5144.497 | — |
| diagnostic/public.MLX-VLM.OmniBench-285.wall | 1 | 1.002 | — |
| diagnostic/public.MLX-VLM.OmniBench-380.firstTextMS | 1 | 372.704 | — |
| diagnostic/public.MLX-VLM.OmniBench-380.p95MB | 1 | 4495.560 | — |
| diagnostic/public.MLX-VLM.OmniBench-380.processPeakMB | 1 | 5144.497 | — |
| diagnostic/public.MLX-VLM.OmniBench-380.wall | 1 | 0.385 | — |
| diagnostic/public.MLX-VLM.OmniBench-475.firstTextMS | 1 | 803.166 | — |
| diagnostic/public.MLX-VLM.OmniBench-475.p95MB | 1 | 4952.608 | — |
| diagnostic/public.MLX-VLM.OmniBench-475.processPeakMB | 1 | 5144.497 | — |
| diagnostic/public.MLX-VLM.OmniBench-475.wall | 1 | 0.816 | — |
| diagnostic/public.MLX-VLM.OmniBench-570.firstTextMS | 1 | 338.876 | — |
| diagnostic/public.MLX-VLM.OmniBench-570.p95MB | 1 | 4386.278 | — |
| diagnostic/public.MLX-VLM.OmniBench-570.processPeakMB | 1 | 5144.497 | — |
| diagnostic/public.MLX-VLM.OmniBench-570.wall | 1 | 0.351 | — |
| diagnostic/public.MLX-VLM.OmniBench-665.firstTextMS | 1 | 931.021 | — |
| diagnostic/public.MLX-VLM.OmniBench-665.p95MB | 1 | 5092.167 | — |
| diagnostic/public.MLX-VLM.OmniBench-665.processPeakMB | 1 | 5144.497 | — |
| diagnostic/public.MLX-VLM.OmniBench-665.wall | 1 | 0.943 | — |
| diagnostic/public.MLX-VLM.OmniBench-760.firstTextMS | 1 | 438.617 | — |
| diagnostic/public.MLX-VLM.OmniBench-760.p95MB | 1 | 4677.651 | — |
| diagnostic/public.MLX-VLM.OmniBench-760.processPeakMB | 1 | 5144.497 | — |
| diagnostic/public.MLX-VLM.OmniBench-760.wall | 1 | 0.451 | — |
| diagnostic/public.MLX-VLM.OmniBench-855.firstTextMS | 1 | 360.846 | — |
| diagnostic/public.MLX-VLM.OmniBench-855.p95MB | 1 | 4429.925 | — |
| diagnostic/public.MLX-VLM.OmniBench-855.processPeakMB | 1 | 5144.497 | — |
| diagnostic/public.MLX-VLM.OmniBench-855.wall | 1 | 0.373 | — |
| diagnostic/public.MLX-VLM.OmniBench-95.firstTextMS | 1 | 656.435 | — |
| diagnostic/public.MLX-VLM.OmniBench-95.p95MB | 1 | 4833.807 | — |
| diagnostic/public.MLX-VLM.OmniBench-95.processPeakMB | 1 | 4958.621 | — |
| diagnostic/public.MLX-VLM.OmniBench-95.wall | 1 | 0.669 | — |
| diagnostic/public.MLX-VLM.OmniBench-950.firstTextMS | 1 | 1310.420 | — |
| diagnostic/public.MLX-VLM.OmniBench-950.p95MB | 1 | 4776.955 | — |
| diagnostic/public.MLX-VLM.OmniBench-950.processPeakMB | 1 | 5144.497 | — |
| diagnostic/public.MLX-VLM.OmniBench-950.wall | 1 | 1.323 | — |
| diagnostic/public.MLX-VLM.RULER-16384-niah_multikey_1.decodeTPS | 1 | 74.989 | — |
| diagnostic/public.MLX-VLM.RULER-16384-niah_multikey_1.firstTextMS | 1 | 7655.361 | — |
| diagnostic/public.MLX-VLM.RULER-16384-niah_multikey_1.p95MB | 1 | 4366.208 | — |
| diagnostic/public.MLX-VLM.RULER-16384-niah_multikey_1.processPeakMB | 1 | 4468.640 | — |
| diagnostic/public.MLX-VLM.RULER-16384-niah_multikey_1.wall | 1 | 7.696 | — |
| diagnostic/public.MLX-VLM.RULER-16384-niah_multivalue.decodeTPS | 1 | 75.439 | — |
| diagnostic/public.MLX-VLM.RULER-16384-niah_multivalue.firstTextMS | 1 | 7757.699 | — |
| diagnostic/public.MLX-VLM.RULER-16384-niah_multivalue.p95MB | 1 | 4357.737 | — |
| diagnostic/public.MLX-VLM.RULER-16384-niah_multivalue.processPeakMB | 1 | 4468.640 | — |
| diagnostic/public.MLX-VLM.RULER-16384-niah_multivalue.wall | 1 | 7.997 | — |
| diagnostic/public.MLX-VLM.RULER-16384-vt.decodeTPS | 1 | 75.575 | — |
| diagnostic/public.MLX-VLM.RULER-16384-vt.firstTextMS | 1 | 7808.442 | — |
| diagnostic/public.MLX-VLM.RULER-16384-vt.p95MB | 1 | 4400.843 | — |
| diagnostic/public.MLX-VLM.RULER-16384-vt.processPeakMB | 1 | 4504.063 | — |
| diagnostic/public.MLX-VLM.RULER-16384-vt.wall | 1 | 7.888 | — |
| diagnostic/public.MLX-VLM.RULER-32768-niah_multikey_1.decodeTPS | 1 | 66.782 | — |
| diagnostic/public.MLX-VLM.RULER-32768-niah_multikey_1.firstTextMS | 1 | 17457.038 | — |
| diagnostic/public.MLX-VLM.RULER-32768-niah_multikey_1.p95MB | 1 | 4697.246 | — |
| diagnostic/public.MLX-VLM.RULER-32768-niah_multikey_1.processPeakMB | 1 | 5010.443 | — |
| diagnostic/public.MLX-VLM.RULER-32768-niah_multikey_1.wall | 1 | 17.503 | — |
| diagnostic/public.MLX-VLM.RULER-32768-niah_multivalue.decodeTPS | 1 | 67.390 | — |
| diagnostic/public.MLX-VLM.RULER-32768-niah_multivalue.firstTextMS | 1 | 17524.803 | — |
| diagnostic/public.MLX-VLM.RULER-32768-niah_multivalue.p95MB | 1 | 4697.279 | — |
| diagnostic/public.MLX-VLM.RULER-32768-niah_multivalue.processPeakMB | 1 | 5010.476 | — |
| diagnostic/public.MLX-VLM.RULER-32768-niah_multivalue.wall | 1 | 17.793 | — |
| diagnostic/public.MLX-VLM.RULER-32768-vt.decodeTPS | 1 | 66.688 | — |
| diagnostic/public.MLX-VLM.RULER-32768-vt.firstTextMS | 1 | 17709.953 | — |
| diagnostic/public.MLX-VLM.RULER-32768-vt.p95MB | 1 | 4630.121 | — |
| diagnostic/public.MLX-VLM.RULER-32768-vt.processPeakMB | 1 | 5010.476 | — |
| diagnostic/public.MLX-VLM.RULER-32768-vt.wall | 1 | 17.785 | — |
| diagnostic/public.MLX-VLM.RULER-4096-niah_multikey_1.decodeTPS | 1 | 82.427 | — |
| diagnostic/public.MLX-VLM.RULER-4096-niah_multikey_1.firstTextMS | 1 | 1618.016 | — |
| diagnostic/public.MLX-VLM.RULER-4096-niah_multikey_1.p95MB | 1 | 4138.274 | — |
| diagnostic/public.MLX-VLM.RULER-4096-niah_multikey_1.processPeakMB | 1 | 4145.646 | — |
| diagnostic/public.MLX-VLM.RULER-4096-niah_multikey_1.wall | 1 | 1.655 | — |
| diagnostic/public.MLX-VLM.RULER-4096-niah_multivalue.decodeTPS | 1 | 82.977 | — |
| diagnostic/public.MLX-VLM.RULER-4096-niah_multivalue.firstTextMS | 1 | 1621.613 | — |
| diagnostic/public.MLX-VLM.RULER-4096-niah_multivalue.p95MB | 1 | 4138.503 | — |
| diagnostic/public.MLX-VLM.RULER-4096-niah_multivalue.processPeakMB | 1 | 4145.859 | — |
| diagnostic/public.MLX-VLM.RULER-4096-niah_multivalue.wall | 1 | 1.839 | — |
| diagnostic/public.MLX-VLM.RULER-4096-vt.decodeTPS | 1 | 83.349 | — |
| diagnostic/public.MLX-VLM.RULER-4096-vt.firstTextMS | 1 | 1653.407 | — |
| diagnostic/public.MLX-VLM.RULER-4096-vt.p95MB | 1 | 4172.860 | — |
| diagnostic/public.MLX-VLM.RULER-4096-vt.processPeakMB | 1 | 4180.298 | — |
| diagnostic/public.MLX-VLM.RULER-4096-vt.wall | 1 | 1.702 | — |
| diagnostic/public.MetalEngine.IFEval-1001.decodeTPS | 1 | 117.390 | — |
| diagnostic/public.MetalEngine.IFEval-1001.firstTextMS | 1 | 26.360 | — |
| diagnostic/public.MetalEngine.IFEval-1001.p95MB | 1 | 1550.616 | — |
| diagnostic/public.MetalEngine.IFEval-1001.processPeakMB | 1 | 1556.973 | — |
| diagnostic/public.MetalEngine.IFEval-1001.wall | 1 | 2.079 | — |
| diagnostic/public.MetalEngine.IFEval-1005.decodeTPS | 1 | 115.470 | — |
| diagnostic/public.MetalEngine.IFEval-1005.firstTextMS | 1 | 27.450 | — |
| diagnostic/public.MetalEngine.IFEval-1005.p95MB | 1 | 1553.287 | — |
| diagnostic/public.MetalEngine.IFEval-1005.processPeakMB | 1 | 1556.973 | — |
| diagnostic/public.MetalEngine.IFEval-1005.wall | 1 | 3.032 | — |
| diagnostic/public.MetalEngine.IFEval-102.decodeTPS | 1 | 116.940 | — |
| diagnostic/public.MetalEngine.IFEval-102.firstTextMS | 1 | 35.450 | — |
| diagnostic/public.MetalEngine.IFEval-102.p95MB | 1 | 1551.796 | — |
| diagnostic/public.MetalEngine.IFEval-102.processPeakMB | 1 | 1556.973 | — |
| diagnostic/public.MetalEngine.IFEval-102.wall | 1 | 1.293 | — |
| diagnostic/public.MetalEngine.IFEval-1075.decodeTPS | 1 | 117.990 | — |
| diagnostic/public.MetalEngine.IFEval-1075.firstTextMS | 1 | 26.330 | — |
| diagnostic/public.MetalEngine.IFEval-1075.p95MB | 1 | 1551.042 | — |
| diagnostic/public.MetalEngine.IFEval-1075.processPeakMB | 1 | 1556.973 | — |
| diagnostic/public.MetalEngine.IFEval-1075.wall | 1 | 3.256 | — |
| diagnostic/public.MetalEngine.IFEval-1094.decodeTPS | 1 | 117.380 | — |
| diagnostic/public.MetalEngine.IFEval-1094.firstTextMS | 1 | 26.390 | — |
| diagnostic/public.MetalEngine.IFEval-1094.p95MB | 1 | 1550.878 | — |
| diagnostic/public.MetalEngine.IFEval-1094.processPeakMB | 1 | 1556.973 | — |
| diagnostic/public.MetalEngine.IFEval-1094.wall | 1 | 2.599 | — |
| diagnostic/public.MetalEngine.IFEval-1128.decodeTPS | 1 | 118.580 | — |
| diagnostic/public.MetalEngine.IFEval-1128.firstTextMS | 1 | 26.960 | — |
| diagnostic/public.MetalEngine.IFEval-1128.p95MB | 1 | 1550.911 | — |
| diagnostic/public.MetalEngine.IFEval-1128.processPeakMB | 1 | 1556.973 | — |
| diagnostic/public.MetalEngine.IFEval-1128.wall | 1 | 0.171 | — |
| diagnostic/public.MetalEngine.IFEval-1162.decodeTPS | 1 | 119.030 | — |
| diagnostic/public.MetalEngine.IFEval-1162.firstTextMS | 1 | 38.780 | — |
| diagnostic/public.MetalEngine.IFEval-1162.p95MB | 1 | 1551.042 | — |
| diagnostic/public.MetalEngine.IFEval-1162.processPeakMB | 1 | 1556.973 | — |
| diagnostic/public.MetalEngine.IFEval-1162.wall | 1 | 0.392 | — |
| diagnostic/public.MetalEngine.IFEval-122.decodeTPS | 1 | 117.650 | — |
| diagnostic/public.MetalEngine.IFEval-122.firstTextMS | 1 | 26.970 | — |
| diagnostic/public.MetalEngine.IFEval-122.p95MB | 1 | 1543.702 | — |
| diagnostic/public.MetalEngine.IFEval-122.processPeakMB | 1 | 1543.702 | — |
| diagnostic/public.MetalEngine.IFEval-122.wall | 1 | 2.798 | — |
| diagnostic/public.MetalEngine.IFEval-1220.decodeTPS | 1 | 117.020 | — |
| diagnostic/public.MetalEngine.IFEval-1220.firstTextMS | 1 | 26.310 | — |
| diagnostic/public.MetalEngine.IFEval-1220.p95MB | 1 | 1550.911 | — |
| diagnostic/public.MetalEngine.IFEval-1220.processPeakMB | 1 | 1556.973 | — |
| diagnostic/public.MetalEngine.IFEval-1220.wall | 1 | 1.368 | — |
| diagnostic/public.MetalEngine.IFEval-1286.decodeTPS | 1 | 116.960 | — |
| diagnostic/public.MetalEngine.IFEval-1286.firstTextMS | 1 | 27.470 | — |
| diagnostic/public.MetalEngine.IFEval-1286.p95MB | 1 | 1551.157 | — |
| diagnostic/public.MetalEngine.IFEval-1286.processPeakMB | 1 | 1556.973 | — |
| diagnostic/public.MetalEngine.IFEval-1286.wall | 1 | 2.191 | — |
| diagnostic/public.MetalEngine.IFEval-1322.decodeTPS | 1 | 118.200 | — |
| diagnostic/public.MetalEngine.IFEval-1322.firstTextMS | 1 | 26.100 | — |
| diagnostic/public.MetalEngine.IFEval-1322.p95MB | 1 | 1550.895 | — |
| diagnostic/public.MetalEngine.IFEval-1322.processPeakMB | 1 | 1556.973 | — |
| diagnostic/public.MetalEngine.IFEval-1322.wall | 1 | 4.349 | — |
| diagnostic/public.MetalEngine.IFEval-1372.decodeTPS | 1 | 117.380 | — |
| diagnostic/public.MetalEngine.IFEval-1372.firstTextMS | 1 | 26.140 | — |
| diagnostic/public.MetalEngine.IFEval-1372.p95MB | 1 | 1553.287 | — |
| diagnostic/public.MetalEngine.IFEval-1372.processPeakMB | 1 | 1556.973 | — |
| diagnostic/public.MetalEngine.IFEval-1372.wall | 1 | 3.170 | — |
| diagnostic/public.MetalEngine.IFEval-1531.decodeTPS | 1 | 118.010 | — |
| diagnostic/public.MetalEngine.IFEval-1531.firstTextMS | 1 | 27.080 | — |
| diagnostic/public.MetalEngine.IFEval-1531.p95MB | 1 | 1551.124 | — |
| diagnostic/public.MetalEngine.IFEval-1531.processPeakMB | 1 | 1556.973 | — |
| diagnostic/public.MetalEngine.IFEval-1531.wall | 1 | 4.357 | — |
| diagnostic/public.MetalEngine.IFEval-1551.decodeTPS | 1 | 117.730 | — |
| diagnostic/public.MetalEngine.IFEval-1551.firstTextMS | 1 | 27.120 | — |
| diagnostic/public.MetalEngine.IFEval-1551.p95MB | 1 | 1550.911 | — |
| diagnostic/public.MetalEngine.IFEval-1551.processPeakMB | 1 | 1556.973 | — |
| diagnostic/public.MetalEngine.IFEval-1551.wall | 1 | 2.915 | — |
| diagnostic/public.MetalEngine.IFEval-1776.decodeTPS | 1 | 117.230 | — |
| diagnostic/public.MetalEngine.IFEval-1776.firstTextMS | 1 | 35.450 | — |
| diagnostic/public.MetalEngine.IFEval-1776.p95MB | 1 | 1556.957 | — |
| diagnostic/public.MetalEngine.IFEval-1776.processPeakMB | 1 | 1556.973 | — |
| diagnostic/public.MetalEngine.IFEval-1776.wall | 1 | 2.032 | — |
| diagnostic/public.MetalEngine.IFEval-2485.decodeTPS | 1 | 116.040 | — |
| diagnostic/public.MetalEngine.IFEval-2485.firstTextMS | 1 | 42.810 | — |
| diagnostic/public.MetalEngine.IFEval-2485.p95MB | 1 | 1555.237 | — |
| diagnostic/public.MetalEngine.IFEval-2485.processPeakMB | 1 | 1556.973 | — |
| diagnostic/public.MetalEngine.IFEval-2485.wall | 1 | 0.707 | — |
| diagnostic/public.MetalEngine.OCRBench-0.decodeTPS | 1 | 85.638 | — |
| diagnostic/public.MetalEngine.OCRBench-0.firstTextMS | 1 | 103.230 | — |
| diagnostic/public.MetalEngine.OCRBench-0.p95MB | 1 | 1048.086 | — |
| diagnostic/public.MetalEngine.OCRBench-0.processPeakMB | 1 | 1048.086 | — |
| diagnostic/public.MetalEngine.OCRBench-0.wall | 1 | 0.127 | — |
| diagnostic/public.MetalEngine.OCRBench-166.decodeTPS | 1 | 84.923 | — |
| diagnostic/public.MetalEngine.OCRBench-166.firstTextMS | 1 | 63.438 | — |
| diagnostic/public.MetalEngine.OCRBench-166.p95MB | 1 | 1057.949 | — |
| diagnostic/public.MetalEngine.OCRBench-166.processPeakMB | 1 | 1058.801 | — |
| diagnostic/public.MetalEngine.OCRBench-166.wall | 1 | 0.087 | — |
| diagnostic/public.MetalEngine.OCRBench-249.decodeTPS | 1 | 85.090 | — |
| diagnostic/public.MetalEngine.OCRBench-249.firstTextMS | 1 | 65.009 | — |
| diagnostic/public.MetalEngine.OCRBench-249.p95MB | 1 | 1058.359 | — |
| diagnostic/public.MetalEngine.OCRBench-249.processPeakMB | 1 | 1059.948 | — |
| diagnostic/public.MetalEngine.OCRBench-249.wall | 1 | 0.089 | — |
| diagnostic/public.MetalEngine.OCRBench-332.decodeTPS | 1 | 84.392 | — |
| diagnostic/public.MetalEngine.OCRBench-332.firstTextMS | 1 | 57.337 | — |
| diagnostic/public.MetalEngine.OCRBench-332.p95MB | 1 | 1058.539 | — |
| diagnostic/public.MetalEngine.OCRBench-332.processPeakMB | 1 | 1059.948 | — |
| diagnostic/public.MetalEngine.OCRBench-332.wall | 1 | 0.212 | — |
| diagnostic/public.MetalEngine.OCRBench-415.decodeTPS | 1 | 86.415 | — |
| diagnostic/public.MetalEngine.OCRBench-415.firstTextMS | 1 | 185.509 | — |
| diagnostic/public.MetalEngine.OCRBench-415.p95MB | 1 | 1144.490 | — |
| diagnostic/public.MetalEngine.OCRBench-415.processPeakMB | 1 | 1146.079 | — |
| diagnostic/public.MetalEngine.OCRBench-415.wall | 1 | 0.220 | — |
| diagnostic/public.MetalEngine.OCRBench-498.decodeTPS | 1 | 82.057 | — |
| diagnostic/public.MetalEngine.OCRBench-498.firstTextMS | 1 | 129.186 | — |
| diagnostic/public.MetalEngine.OCRBench-498.p95MB | 1 | 1133.906 | — |
| diagnostic/public.MetalEngine.OCRBench-498.processPeakMB | 1 | 1148.061 | — |
| diagnostic/public.MetalEngine.OCRBench-498.wall | 1 | 0.483 | — |
| diagnostic/public.MetalEngine.OCRBench-581.decodeTPS | 1 | 84.995 | — |
| diagnostic/public.MetalEngine.OCRBench-581.firstTextMS | 1 | 271.729 | — |
| diagnostic/public.MetalEngine.OCRBench-581.p95MB | 1 | 1205.323 | — |
| diagnostic/public.MetalEngine.OCRBench-581.processPeakMB | 1 | 1222.723 | — |
| diagnostic/public.MetalEngine.OCRBench-581.wall | 1 | 0.531 | — |
| diagnostic/public.MetalEngine.OCRBench-664.decodeTPS | 1 | 84.294 | — |
| diagnostic/public.MetalEngine.OCRBench-664.firstTextMS | 1 | 652.625 | — |
| diagnostic/public.MetalEngine.OCRBench-664.p95MB | 1 | 1416.022 | — |
| diagnostic/public.MetalEngine.OCRBench-664.processPeakMB | 1 | 1420.249 | — |
| diagnostic/public.MetalEngine.OCRBench-664.wall | 1 | 0.973 | — |
| diagnostic/public.MetalEngine.OCRBench-747.decodeTPS | 1 | 83.067 | — |
| diagnostic/public.MetalEngine.OCRBench-747.firstTextMS | 1 | 638.705 | — |
| diagnostic/public.MetalEngine.OCRBench-747.p95MB | 1 | 1412.581 | — |
| diagnostic/public.MetalEngine.OCRBench-747.processPeakMB | 1 | 1426.376 | — |
| diagnostic/public.MetalEngine.OCRBench-747.wall | 1 | 0.675 | — |
| diagnostic/public.MetalEngine.OCRBench-83.firstTextMS | 1 | 55.965 | — |
| diagnostic/public.MetalEngine.OCRBench-83.p95MB | 1 | 1056.868 | — |
| diagnostic/public.MetalEngine.OCRBench-83.processPeakMB | 1 | 1056.868 | — |
| diagnostic/public.MetalEngine.OCRBench-83.wall | 1 | 0.068 | — |
| diagnostic/public.MetalEngine.OCRBench-830.decodeTPS | 1 | 81.384 | — |
| diagnostic/public.MetalEngine.OCRBench-830.firstTextMS | 1 | 536.276 | — |
| diagnostic/public.MetalEngine.OCRBench-830.p95MB | 1 | 1545.505 | — |
| diagnostic/public.MetalEngine.OCRBench-830.processPeakMB | 1 | 1545.505 | — |
| diagnostic/public.MetalEngine.OCRBench-830.wall | 1 | 0.561 | — |
| diagnostic/public.MetalEngine.OCRBench-913.decodeTPS | 1 | 83.394 | — |
| diagnostic/public.MetalEngine.OCRBench-913.firstTextMS | 1 | 76.614 | — |
| diagnostic/public.MetalEngine.OCRBench-913.p95MB | 1 | 1500.760 | — |
| diagnostic/public.MetalEngine.OCRBench-913.processPeakMB | 1 | 1548.437 | — |
| diagnostic/public.MetalEngine.OCRBench-913.wall | 1 | 0.305 | — |
| diagnostic/public.MetalEngine.OmniBench-0.firstTextMS | 1 | 1330.392 | — |
| diagnostic/public.MetalEngine.OmniBench-0.p95MB | 1 | 1877.510 | — |
| diagnostic/public.MetalEngine.OmniBench-0.processPeakMB | 1 | 1901.562 | — |
| diagnostic/public.MetalEngine.OmniBench-0.wall | 1 | 1.343 | — |
| diagnostic/public.MetalEngine.OmniBench-190.firstTextMS | 1 | 878.609 | — |
| diagnostic/public.MetalEngine.OmniBench-190.p95MB | 1 | 1902.348 | — |
| diagnostic/public.MetalEngine.OmniBench-190.processPeakMB | 1 | 1906.510 | — |
| diagnostic/public.MetalEngine.OmniBench-190.wall | 1 | 0.891 | — |
| diagnostic/public.MetalEngine.OmniBench-285.firstTextMS | 1 | 844.573 | — |
| diagnostic/public.MetalEngine.OmniBench-285.p95MB | 1 | 1948.273 | — |
| diagnostic/public.MetalEngine.OmniBench-285.processPeakMB | 1 | 1976.240 | — |
| diagnostic/public.MetalEngine.OmniBench-285.wall | 1 | 0.857 | — |
| diagnostic/public.MetalEngine.OmniBench-380.firstTextMS | 1 | 388.191 | — |
| diagnostic/public.MetalEngine.OmniBench-380.p95MB | 1 | 1917.405 | — |
| diagnostic/public.MetalEngine.OmniBench-380.processPeakMB | 1 | 1976.240 | — |
| diagnostic/public.MetalEngine.OmniBench-380.wall | 1 | 0.401 | — |
| diagnostic/public.MetalEngine.OmniBench-475.firstTextMS | 1 | 659.533 | — |
| diagnostic/public.MetalEngine.OmniBench-475.p95MB | 1 | 1941.687 | — |
| diagnostic/public.MetalEngine.OmniBench-475.processPeakMB | 1 | 1976.240 | — |
| diagnostic/public.MetalEngine.OmniBench-475.wall | 1 | 0.672 | — |
| diagnostic/public.MetalEngine.OmniBench-570.firstTextMS | 1 | 348.258 | — |
| diagnostic/public.MetalEngine.OmniBench-570.p95MB | 1 | 1938.393 | — |
| diagnostic/public.MetalEngine.OmniBench-570.processPeakMB | 1 | 1976.240 | — |
| diagnostic/public.MetalEngine.OmniBench-570.wall | 1 | 0.361 | — |
| diagnostic/public.MetalEngine.OmniBench-665.firstTextMS | 1 | 786.420 | — |
| diagnostic/public.MetalEngine.OmniBench-665.p95MB | 1 | 1958.759 | — |
| diagnostic/public.MetalEngine.OmniBench-665.processPeakMB | 1 | 1976.240 | — |
| diagnostic/public.MetalEngine.OmniBench-665.wall | 1 | 0.799 | — |
| diagnostic/public.MetalEngine.OmniBench-760.firstTextMS | 1 | 398.175 | — |
| diagnostic/public.MetalEngine.OmniBench-760.p95MB | 1 | 1949.256 | — |
| diagnostic/public.MetalEngine.OmniBench-760.processPeakMB | 1 | 1984.203 | — |
| diagnostic/public.MetalEngine.OmniBench-760.wall | 1 | 0.411 | — |
| diagnostic/public.MetalEngine.OmniBench-855.firstTextMS | 1 | 388.821 | — |
| diagnostic/public.MetalEngine.OmniBench-855.p95MB | 1 | 1942.211 | — |
| diagnostic/public.MetalEngine.OmniBench-855.processPeakMB | 1 | 1984.203 | — |
| diagnostic/public.MetalEngine.OmniBench-855.wall | 1 | 0.401 | — |
| diagnostic/public.MetalEngine.OmniBench-95.firstTextMS | 1 | 681.214 | — |
| diagnostic/public.MetalEngine.OmniBench-95.p95MB | 1 | 1860.700 | — |
| diagnostic/public.MetalEngine.OmniBench-95.processPeakMB | 1 | 1901.562 | — |
| diagnostic/public.MetalEngine.OmniBench-95.wall | 1 | 0.694 | — |
| diagnostic/public.MetalEngine.OmniBench-950.firstTextMS | 1 | 1107.037 | — |
| diagnostic/public.MetalEngine.OmniBench-950.p95MB | 1 | 1989.495 | — |
| diagnostic/public.MetalEngine.OmniBench-950.processPeakMB | 1 | 1999.424 | — |
| diagnostic/public.MetalEngine.OmniBench-950.wall | 1 | 1.120 | — |
| diagnostic/public.MetalEngine.RULER-16384-niah_multikey_1.decodeTPS | 1 | 103.160 | — |
| diagnostic/public.MetalEngine.RULER-16384-niah_multikey_1.firstTextMS | 1 | 6690.050 | — |
| diagnostic/public.MetalEngine.RULER-16384-niah_multikey_1.p95MB | 1 | 1625.213 | — |
| diagnostic/public.MetalEngine.RULER-16384-niah_multikey_1.processPeakMB | 1 | 1625.393 | — |
| diagnostic/public.MetalEngine.RULER-16384-niah_multikey_1.wall | 1 | 6.719 | — |
| diagnostic/public.MetalEngine.RULER-16384-niah_multivalue.decodeTPS | 1 | 104.180 | — |
| diagnostic/public.MetalEngine.RULER-16384-niah_multivalue.firstTextMS | 1 | 6735.050 | — |
| diagnostic/public.MetalEngine.RULER-16384-niah_multivalue.p95MB | 1 | 1625.524 | — |
| diagnostic/public.MetalEngine.RULER-16384-niah_multivalue.processPeakMB | 1 | 1625.524 | — |
| diagnostic/public.MetalEngine.RULER-16384-niah_multivalue.wall | 1 | 6.908 | — |
| diagnostic/public.MetalEngine.RULER-16384-vt.decodeTPS | 1 | 95.350 | — |
| diagnostic/public.MetalEngine.RULER-16384-vt.firstTextMS | 1 | 6733.630 | — |
| diagnostic/public.MetalEngine.RULER-16384-vt.p95MB | 1 | 1626.163 | — |
| diagnostic/public.MetalEngine.RULER-16384-vt.processPeakMB | 1 | 1626.163 | — |
| diagnostic/public.MetalEngine.RULER-16384-vt.wall | 1 | 6.797 | — |
| diagnostic/public.MetalEngine.RULER-32768-niah_multikey_1.decodeTPS | 1 | 93.510 | — |
| diagnostic/public.MetalEngine.RULER-32768-niah_multikey_1.firstTextMS | 1 | 16200.700 | — |
| diagnostic/public.MetalEngine.RULER-32768-niah_multikey_1.p95MB | 1 | 1627.425 | — |
| diagnostic/public.MetalEngine.RULER-32768-niah_multikey_1.processPeakMB | 1 | 1627.457 | — |
| diagnostic/public.MetalEngine.RULER-32768-niah_multikey_1.wall | 1 | 16.233 | — |
| diagnostic/public.MetalEngine.RULER-32768-niah_multivalue.decodeTPS | 1 | 95.970 | — |
| diagnostic/public.MetalEngine.RULER-32768-niah_multivalue.firstTextMS | 1 | 16133.680 | — |
| diagnostic/public.MetalEngine.RULER-32768-niah_multivalue.p95MB | 1 | 1627.490 | — |
| diagnostic/public.MetalEngine.RULER-32768-niah_multivalue.processPeakMB | 1 | 1627.490 | — |
| diagnostic/public.MetalEngine.RULER-32768-niah_multivalue.wall | 1 | 16.321 | — |
| diagnostic/public.MetalEngine.RULER-32768-vt.decodeTPS | 1 | 95.930 | — |
| diagnostic/public.MetalEngine.RULER-32768-vt.firstTextMS | 1 | 16082.650 | — |
| diagnostic/public.MetalEngine.RULER-32768-vt.p95MB | 1 | 1627.900 | — |
| diagnostic/public.MetalEngine.RULER-32768-vt.processPeakMB | 1 | 1627.900 | — |
| diagnostic/public.MetalEngine.RULER-32768-vt.wall | 1 | 16.135 | — |
| diagnostic/public.MetalEngine.RULER-4096-niah_multikey_1.decodeTPS | 1 | 109.840 | — |
| diagnostic/public.MetalEngine.RULER-4096-niah_multikey_1.firstTextMS | 1 | 1184.300 | — |
| diagnostic/public.MetalEngine.RULER-4096-niah_multikey_1.p95MB | 1 | 1620.297 | — |
| diagnostic/public.MetalEngine.RULER-4096-niah_multikey_1.processPeakMB | 1 | 1621.362 | — |
| diagnostic/public.MetalEngine.RULER-4096-niah_multikey_1.wall | 1 | 1.212 | — |
| diagnostic/public.MetalEngine.RULER-4096-niah_multivalue.decodeTPS | 1 | 110.270 | — |
| diagnostic/public.MetalEngine.RULER-4096-niah_multivalue.firstTextMS | 1 | 1327.830 | — |
| diagnostic/public.MetalEngine.RULER-4096-niah_multivalue.p95MB | 1 | 1616.070 | — |
| diagnostic/public.MetalEngine.RULER-4096-niah_multivalue.processPeakMB | 1 | 1621.362 | — |
| diagnostic/public.MetalEngine.RULER-4096-niah_multivalue.wall | 1 | 1.491 | — |
| diagnostic/public.MetalEngine.RULER-4096-vt.decodeTPS | 1 | 98.270 | — |
| diagnostic/public.MetalEngine.RULER-4096-vt.firstTextMS | 1 | 1425.720 | — |
| diagnostic/public.MetalEngine.RULER-4096-vt.p95MB | 1 | 1616.152 | — |
| diagnostic/public.MetalEngine.RULER-4096-vt.processPeakMB | 1 | 1621.362 | — |
| diagnostic/public.MetalEngine.RULER-4096-vt.wall | 1 | 1.466 | — |
| diagnostic/public.Ollama.IFEval-1001.decodeTPS | 1 | 88.812 | — |
| diagnostic/public.Ollama.IFEval-1001.firstTextMS | 1 | 70.643 | — |
| diagnostic/public.Ollama.IFEval-1001.p95MB | 1 | 2562.460 | — |
| diagnostic/public.Ollama.IFEval-1001.processPeakMB | 1 | 2727.939 | — |
| diagnostic/public.Ollama.IFEval-1001.wall | 1 | 3.483 | — |
| diagnostic/public.Ollama.IFEval-1005.decodeTPS | 1 | 88.956 | — |
| diagnostic/public.Ollama.IFEval-1005.firstTextMS | 1 | 70.968 | — |
| diagnostic/public.Ollama.IFEval-1005.p95MB | 1 | 2673.528 | — |
| diagnostic/public.Ollama.IFEval-1005.processPeakMB | 1 | 2852.965 | — |
| diagnostic/public.Ollama.IFEval-1005.wall | 1 | 5.816 | — |
| diagnostic/public.Ollama.IFEval-102.decodeTPS | 1 | 88.264 | — |
| diagnostic/public.Ollama.IFEval-102.firstTextMS | 1 | 96.525 | — |
| diagnostic/public.Ollama.IFEval-102.p95MB | 1 | 2630.569 | — |
| diagnostic/public.Ollama.IFEval-102.processPeakMB | 1 | 2765.933 | — |
| diagnostic/public.Ollama.IFEval-102.wall | 1 | 1.751 | — |
| diagnostic/public.Ollama.IFEval-1075.decodeTPS | 1 | 88.469 | — |
| diagnostic/public.Ollama.IFEval-1075.firstTextMS | 1 | 70.811 | — |
| diagnostic/public.Ollama.IFEval-1075.p95MB | 1 | 2575.486 | — |
| diagnostic/public.Ollama.IFEval-1075.processPeakMB | 1 | 2727.939 | — |
| diagnostic/public.Ollama.IFEval-1075.wall | 1 | 2.987 | — |
| diagnostic/public.Ollama.IFEval-1094.decodeTPS | 1 | 88.763 | — |
| diagnostic/public.Ollama.IFEval-1094.firstTextMS | 1 | 71.075 | — |
| diagnostic/public.Ollama.IFEval-1094.p95MB | 1 | 2580.434 | — |
| diagnostic/public.Ollama.IFEval-1094.processPeakMB | 1 | 2727.939 | — |
| diagnostic/public.Ollama.IFEval-1094.wall | 1 | 4.431 | — |
| diagnostic/public.Ollama.IFEval-1128.decodeTPS | 1 | 81.236 | — |
| diagnostic/public.Ollama.IFEval-1128.firstTextMS | 1 | 71.222 | — |
| diagnostic/public.Ollama.IFEval-1128.p95MB | 1 | 2739.686 | — |
| diagnostic/public.Ollama.IFEval-1128.processPeakMB | 1 | 2746.043 | — |
| diagnostic/public.Ollama.IFEval-1128.wall | 1 | 0.270 | — |
| diagnostic/public.Ollama.IFEval-1162.decodeTPS | 1 | 84.917 | — |
| diagnostic/public.Ollama.IFEval-1162.firstTextMS | 1 | 49.539 | — |
| diagnostic/public.Ollama.IFEval-1162.p95MB | 1 | 2660.355 | — |
| diagnostic/public.Ollama.IFEval-1162.processPeakMB | 1 | 2727.939 | — |
| diagnostic/public.Ollama.IFEval-1162.wall | 1 | 0.427 | — |
| diagnostic/public.Ollama.IFEval-122.decodeTPS | 1 | 88.971 | — |
| diagnostic/public.Ollama.IFEval-122.firstTextMS | 1 | 73.263 | — |
| diagnostic/public.Ollama.IFEval-122.p95MB | 1 | 2572.700 | — |
| diagnostic/public.Ollama.IFEval-122.processPeakMB | 1 | 2727.939 | — |
| diagnostic/public.Ollama.IFEval-122.wall | 1 | 5.817 | — |
| diagnostic/public.Ollama.IFEval-1220.decodeTPS | 1 | 88.581 | — |
| diagnostic/public.Ollama.IFEval-1220.firstTextMS | 1 | 70.196 | — |
| diagnostic/public.Ollama.IFEval-1220.p95MB | 1 | 2628.832 | — |
| diagnostic/public.Ollama.IFEval-1220.processPeakMB | 1 | 2746.043 | — |
| diagnostic/public.Ollama.IFEval-1220.wall | 1 | 1.843 | — |
| diagnostic/public.Ollama.IFEval-1286.decodeTPS | 1 | 87.640 | — |
| diagnostic/public.Ollama.IFEval-1286.firstTextMS | 1 | 72.365 | — |
| diagnostic/public.Ollama.IFEval-1286.p95MB | 1 | 2646.133 | — |
| diagnostic/public.Ollama.IFEval-1286.processPeakMB | 1 | 2782.235 | — |
| diagnostic/public.Ollama.IFEval-1286.wall | 1 | 3.017 | — |
| diagnostic/public.Ollama.IFEval-1322.decodeTPS | 1 | 89.052 | — |
| diagnostic/public.Ollama.IFEval-1322.firstTextMS | 1 | 70.614 | — |
| diagnostic/public.Ollama.IFEval-1322.p95MB | 1 | 2590.182 | — |
| diagnostic/public.Ollama.IFEval-1322.processPeakMB | 1 | 2727.939 | — |
| diagnostic/public.Ollama.IFEval-1322.wall | 1 | 5.809 | — |
| diagnostic/public.Ollama.IFEval-1372.decodeTPS | 1 | 88.681 | — |
| diagnostic/public.Ollama.IFEval-1372.firstTextMS | 1 | 70.600 | — |
| diagnostic/public.Ollama.IFEval-1372.p95MB | 1 | 2684.243 | — |
| diagnostic/public.Ollama.IFEval-1372.processPeakMB | 1 | 2852.965 | — |
| diagnostic/public.Ollama.IFEval-1372.wall | 1 | 5.258 | — |
| diagnostic/public.Ollama.IFEval-1531.decodeTPS | 1 | 89.040 | — |
| diagnostic/public.Ollama.IFEval-1531.firstTextMS | 1 | 73.787 | — |
| diagnostic/public.Ollama.IFEval-1531.p95MB | 1 | 2654.473 | — |
| diagnostic/public.Ollama.IFEval-1531.processPeakMB | 1 | 2782.235 | — |
| diagnostic/public.Ollama.IFEval-1531.wall | 1 | 5.813 | — |
| diagnostic/public.Ollama.IFEval-1551.decodeTPS | 1 | 88.940 | — |
| diagnostic/public.Ollama.IFEval-1551.firstTextMS | 1 | 72.648 | — |
| diagnostic/public.Ollama.IFEval-1551.p95MB | 1 | 2607.402 | — |
| diagnostic/public.Ollama.IFEval-1551.processPeakMB | 1 | 2746.043 | — |
| diagnostic/public.Ollama.IFEval-1551.wall | 1 | 4.514 | — |
| diagnostic/public.Ollama.IFEval-1776.decodeTPS | 1 | 88.575 | — |
| diagnostic/public.Ollama.IFEval-1776.firstTextMS | 1 | 96.155 | — |
| diagnostic/public.Ollama.IFEval-1776.p95MB | 1 | 2566.573 | — |
| diagnostic/public.Ollama.IFEval-1776.processPeakMB | 1 | 2727.939 | — |
| diagnostic/public.Ollama.IFEval-1776.wall | 1 | 2.208 | — |
| diagnostic/public.Ollama.IFEval-2485.decodeTPS | 1 | 87.391 | — |
| diagnostic/public.Ollama.IFEval-2485.firstTextMS | 1 | 121.621 | — |
| diagnostic/public.Ollama.IFEval-2485.p95MB | 1 | 2851.949 | — |
| diagnostic/public.Ollama.IFEval-2485.processPeakMB | 1 | 2852.965 | — |
| diagnostic/public.Ollama.IFEval-2485.wall | 1 | 1.072 | — |
| diagnostic/public.Ollama.OCRBench-0.decodeTPS | 1 | 47.341 | — |
| diagnostic/public.Ollama.OCRBench-0.firstTextMS | 1 | 162.534 | — |
| diagnostic/public.Ollama.OCRBench-0.p95MB | 1 | 2886.733 | — |
| diagnostic/public.Ollama.OCRBench-0.processPeakMB | 1 | 2886.733 | — |
| diagnostic/public.Ollama.OCRBench-0.wall | 1 | 0.194 | — |
| diagnostic/public.Ollama.OCRBench-166.decodeTPS | 1 | 47.535 | — |
| diagnostic/public.Ollama.OCRBench-166.firstTextMS | 1 | 142.797 | — |
| diagnostic/public.Ollama.OCRBench-166.p95MB | 1 | 2931.379 | — |
| diagnostic/public.Ollama.OCRBench-166.processPeakMB | 1 | 2931.395 | — |
| diagnostic/public.Ollama.OCRBench-166.wall | 1 | 0.174 | — |
| diagnostic/public.Ollama.OCRBench-249.decodeTPS | 1 | 47.228 | — |
| diagnostic/public.Ollama.OCRBench-249.firstTextMS | 1 | 144.701 | — |
| diagnostic/public.Ollama.OCRBench-249.p95MB | 1 | 2931.461 | — |
| diagnostic/public.Ollama.OCRBench-249.processPeakMB | 1 | 2931.461 | — |
| diagnostic/public.Ollama.OCRBench-249.wall | 1 | 0.176 | — |
| diagnostic/public.Ollama.OCRBench-332.decodeTPS | 1 | 55.835 | — |
| diagnostic/public.Ollama.OCRBench-332.firstTextMS | 1 | 133.604 | — |
| diagnostic/public.Ollama.OCRBench-332.p95MB | 1 | 2943.683 | — |
| diagnostic/public.Ollama.OCRBench-332.processPeakMB | 1 | 2943.683 | — |
| diagnostic/public.Ollama.OCRBench-332.wall | 1 | 0.176 | — |
| diagnostic/public.Ollama.OCRBench-415.decodeTPS | 1 | 54.898 | — |
| diagnostic/public.Ollama.OCRBench-415.firstTextMS | 1 | 427.869 | — |
| diagnostic/public.Ollama.OCRBench-415.p95MB | 1 | 3552.660 | — |
| diagnostic/public.Ollama.OCRBench-415.processPeakMB | 1 | 3552.660 | — |
| diagnostic/public.Ollama.OCRBench-415.wall | 1 | 0.471 | — |
| diagnostic/public.Ollama.OCRBench-498.decodeTPS | 1 | 83.436 | — |
| diagnostic/public.Ollama.OCRBench-498.firstTextMS | 1 | 257.591 | — |
| diagnostic/public.Ollama.OCRBench-498.p95MB | 1 | 3155.971 | — |
| diagnostic/public.Ollama.OCRBench-498.processPeakMB | 1 | 3552.660 | — |
| diagnostic/public.Ollama.OCRBench-498.wall | 1 | 0.666 | — |
| diagnostic/public.Ollama.OCRBench-581.decodeTPS | 1 | 79.751 | — |
| diagnostic/public.Ollama.OCRBench-581.firstTextMS | 1 | 656.628 | — |
| diagnostic/public.Ollama.OCRBench-581.p95MB | 1 | 3820.932 | — |
| diagnostic/public.Ollama.OCRBench-581.processPeakMB | 1 | 3820.932 | — |
| diagnostic/public.Ollama.OCRBench-581.wall | 1 | 0.895 | — |
| diagnostic/public.Ollama.OCRBench-664.decodeTPS | 1 | 82.927 | — |
| diagnostic/public.Ollama.OCRBench-664.firstTextMS | 1 | 1790.450 | — |
| diagnostic/public.Ollama.OCRBench-664.p95MB | 1 | 4281.372 | — |
| diagnostic/public.Ollama.OCRBench-664.processPeakMB | 1 | 4281.372 | — |
| diagnostic/public.Ollama.OCRBench-664.wall | 1 | 2.237 | — |
| diagnostic/public.Ollama.OCRBench-747.decodeTPS | 1 | 48.696 | — |
| diagnostic/public.Ollama.OCRBench-747.firstTextMS | 1 | 1685.479 | — |
| diagnostic/public.Ollama.OCRBench-747.p95MB | 1 | 4341.583 | — |
| diagnostic/public.Ollama.OCRBench-747.processPeakMB | 1 | 4341.583 | — |
| diagnostic/public.Ollama.OCRBench-747.wall | 1 | 1.734 | — |
| diagnostic/public.Ollama.OCRBench-83.decodeTPS | 1 | 32.244 | — |
| diagnostic/public.Ollama.OCRBench-83.firstTextMS | 1 | 138.895 | — |
| diagnostic/public.Ollama.OCRBench-83.p95MB | 1 | 2891.124 | — |
| diagnostic/public.Ollama.OCRBench-83.processPeakMB | 1 | 2891.124 | — |
| diagnostic/public.Ollama.OCRBench-83.wall | 1 | 0.159 | — |
| diagnostic/public.Ollama.OCRBench-830.decodeTPS | 1 | 46.159 | — |
| diagnostic/public.Ollama.OCRBench-830.firstTextMS | 1 | 1234.325 | — |
| diagnostic/public.Ollama.OCRBench-830.p95MB | 1 | 4119.743 | — |
| diagnostic/public.Ollama.OCRBench-830.processPeakMB | 1 | 4341.583 | — |
| diagnostic/public.Ollama.OCRBench-830.wall | 1 | 1.266 | — |
| diagnostic/public.Ollama.OCRBench-913.decodeTPS | 1 | 80.407 | — |
| diagnostic/public.Ollama.OCRBench-913.firstTextMS | 1 | 163.049 | — |
| diagnostic/public.Ollama.OCRBench-913.p95MB | 1 | 3087.568 | — |
| diagnostic/public.Ollama.OCRBench-913.processPeakMB | 1 | 4341.583 | — |
| diagnostic/public.Ollama.OCRBench-913.wall | 1 | 0.388 | — |
| diagnostic/public.Ollama.OmniBench-0.decodeTPS | 1 | 31.241 | — |
| diagnostic/public.Ollama.OmniBench-0.firstTextMS | 1 | 3462.740 | — |
| diagnostic/public.Ollama.OmniBench-0.p95MB | 1 | 4653.387 | — |
| diagnostic/public.Ollama.OmniBench-0.processPeakMB | 1 | 4653.387 | — |
| diagnostic/public.Ollama.OmniBench-0.wall | 1 | 3.485 | — |
| diagnostic/public.Ollama.OmniBench-190.decodeTPS | 1 | 31.569 | — |
| diagnostic/public.Ollama.OmniBench-190.firstTextMS | 1 | 2348.663 | — |
| diagnostic/public.Ollama.OmniBench-190.p95MB | 1 | 4408.348 | — |
| diagnostic/public.Ollama.OmniBench-190.processPeakMB | 1 | 4653.387 | — |
| diagnostic/public.Ollama.OmniBench-190.wall | 1 | 2.369 | — |
| diagnostic/public.Ollama.OmniBench-285.decodeTPS | 1 | 31.439 | — |
| diagnostic/public.Ollama.OmniBench-285.firstTextMS | 1 | 2234.330 | — |
| diagnostic/public.Ollama.OmniBench-285.p95MB | 1 | 4473.146 | — |
| diagnostic/public.Ollama.OmniBench-285.processPeakMB | 1 | 4653.387 | — |
| diagnostic/public.Ollama.OmniBench-285.wall | 1 | 2.255 | — |
| diagnostic/public.Ollama.OmniBench-380.decodeTPS | 1 | 31.159 | — |
| diagnostic/public.Ollama.OmniBench-380.firstTextMS | 1 | 751.893 | — |
| diagnostic/public.Ollama.OmniBench-380.p95MB | 1 | 4036.103 | — |
| diagnostic/public.Ollama.OmniBench-380.processPeakMB | 1 | 4653.387 | — |
| diagnostic/public.Ollama.OmniBench-380.wall | 1 | 0.772 | — |
| diagnostic/public.Ollama.OmniBench-475.decodeTPS | 1 | 31.234 | — |
| diagnostic/public.Ollama.OmniBench-475.firstTextMS | 1 | 1813.311 | — |
| diagnostic/public.Ollama.OmniBench-475.p95MB | 1 | 4438.068 | — |
| diagnostic/public.Ollama.OmniBench-475.processPeakMB | 1 | 4653.387 | — |
| diagnostic/public.Ollama.OmniBench-475.wall | 1 | 1.834 | — |
| diagnostic/public.Ollama.OmniBench-570.decodeTPS | 1 | 31.264 | — |
| diagnostic/public.Ollama.OmniBench-570.firstTextMS | 1 | 714.709 | — |
| diagnostic/public.Ollama.OmniBench-570.p95MB | 1 | 4027.977 | — |
| diagnostic/public.Ollama.OmniBench-570.processPeakMB | 1 | 4653.387 | — |
| diagnostic/public.Ollama.OmniBench-570.wall | 1 | 0.735 | — |
| diagnostic/public.Ollama.OmniBench-665.decodeTPS | 1 | 31.354 | — |
| diagnostic/public.Ollama.OmniBench-665.firstTextMS | 1 | 2040.136 | — |
| diagnostic/public.Ollama.OmniBench-665.p95MB | 1 | 4406.595 | — |
| diagnostic/public.Ollama.OmniBench-665.processPeakMB | 1 | 4653.387 | — |
| diagnostic/public.Ollama.OmniBench-665.wall | 1 | 2.060 | — |
| diagnostic/public.Ollama.OmniBench-760.decodeTPS | 1 | 29.860 | — |
| diagnostic/public.Ollama.OmniBench-760.firstTextMS | 1 | 992.326 | — |
| diagnostic/public.Ollama.OmniBench-760.p95MB | 1 | 4202.941 | — |
| diagnostic/public.Ollama.OmniBench-760.processPeakMB | 1 | 4653.387 | — |
| diagnostic/public.Ollama.OmniBench-760.wall | 1 | 1.014 | — |
| diagnostic/public.Ollama.OmniBench-855.decodeTPS | 1 | 31.466 | — |
| diagnostic/public.Ollama.OmniBench-855.firstTextMS | 1 | 782.735 | — |
| diagnostic/public.Ollama.OmniBench-855.p95MB | 1 | 4151.528 | — |
| diagnostic/public.Ollama.OmniBench-855.processPeakMB | 1 | 4653.387 | — |
| diagnostic/public.Ollama.OmniBench-855.wall | 1 | 0.803 | — |
| diagnostic/public.Ollama.OmniBench-95.decodeTPS | 1 | 31.358 | — |
| diagnostic/public.Ollama.OmniBench-95.firstTextMS | 1 | 1472.763 | — |
| diagnostic/public.Ollama.OmniBench-95.p95MB | 1 | 4388.523 | — |
| diagnostic/public.Ollama.OmniBench-95.processPeakMB | 1 | 4653.387 | — |
| diagnostic/public.Ollama.OmniBench-95.wall | 1 | 1.493 | — |
| diagnostic/public.Ollama.OmniBench-950.decodeTPS | 1 | 31.587 | — |
| diagnostic/public.Ollama.OmniBench-950.firstTextMS | 1 | 3029.938 | — |
| diagnostic/public.Ollama.OmniBench-950.p95MB | 1 | 4782.132 | — |
| diagnostic/public.Ollama.OmniBench-950.processPeakMB | 1 | 4782.132 | — |
| diagnostic/public.Ollama.OmniBench-950.wall | 1 | 3.050 | — |
| diagnostic/public.Ollama.RULER-16384-niah_multikey_1.decodeTPS | 1 | 48.986 | — |
| diagnostic/public.Ollama.RULER-16384-niah_multikey_1.firstTextMS | 1 | 15919.206 | — |
| diagnostic/public.Ollama.RULER-16384-niah_multikey_1.p95MB | 1 | 3903.884 | — |
| diagnostic/public.Ollama.RULER-16384-niah_multikey_1.processPeakMB | 1 | 3951.889 | — |
| diagnostic/public.Ollama.RULER-16384-niah_multikey_1.wall | 1 | 15.967 | — |
| diagnostic/public.Ollama.RULER-16384-niah_multivalue.decodeTPS | 1 | 70.582 | — |
| diagnostic/public.Ollama.RULER-16384-niah_multivalue.firstTextMS | 1 | 15836.279 | — |
| diagnostic/public.Ollama.RULER-16384-niah_multivalue.p95MB | 1 | 4001.500 | — |
| diagnostic/public.Ollama.RULER-16384-niah_multivalue.processPeakMB | 1 | 4027.288 | — |
| diagnostic/public.Ollama.RULER-16384-niah_multivalue.wall | 1 | 16.078 | — |
| diagnostic/public.Ollama.RULER-16384-vt.decodeTPS | 1 | 59.849 | — |
| diagnostic/public.Ollama.RULER-16384-vt.firstTextMS | 1 | 15717.656 | — |
| diagnostic/public.Ollama.RULER-16384-vt.p95MB | 1 | 4186.787 | — |
| diagnostic/public.Ollama.RULER-16384-vt.processPeakMB | 1 | 4200.189 | — |
| diagnostic/public.Ollama.RULER-16384-vt.wall | 1 | 15.805 | — |
| diagnostic/public.Ollama.RULER-32768-niah_multikey_1.decodeTPS | 1 | 44.422 | — |
| diagnostic/public.Ollama.RULER-32768-niah_multikey_1.firstTextMS | 1 | 34614.494 | — |
| diagnostic/public.Ollama.RULER-32768-niah_multikey_1.p95MB | 1 | 4700.163 | — |
| diagnostic/public.Ollama.RULER-32768-niah_multikey_1.processPeakMB | 1 | 4790.766 | — |
| diagnostic/public.Ollama.RULER-32768-niah_multikey_1.wall | 1 | 34.668 | — |
| diagnostic/public.Ollama.RULER-32768-niah_multivalue.decodeTPS | 1 | 63.415 | — |
| diagnostic/public.Ollama.RULER-32768-niah_multivalue.firstTextMS | 1 | 33957.580 | — |
| diagnostic/public.Ollama.RULER-32768-niah_multivalue.p95MB | 1 | 4901.539 | — |
| diagnostic/public.Ollama.RULER-32768-niah_multivalue.processPeakMB | 1 | 4957.670 | — |
| diagnostic/public.Ollama.RULER-32768-niah_multivalue.wall | 1 | 34.227 | — |
| diagnostic/public.Ollama.RULER-32768-vt.decodeTPS | 1 | 52.094 | — |
| diagnostic/public.Ollama.RULER-32768-vt.firstTextMS | 1 | 35222.927 | — |
| diagnostic/public.Ollama.RULER-32768-vt.p95MB | 1 | 5308.697 | — |
| diagnostic/public.Ollama.RULER-32768-vt.processPeakMB | 1 | 5339.106 | — |
| diagnostic/public.Ollama.RULER-32768-vt.wall | 1 | 35.304 | — |
| diagnostic/public.Ollama.RULER-4096-niah_multikey_1.decodeTPS | 1 | 52.967 | — |
| diagnostic/public.Ollama.RULER-4096-niah_multikey_1.firstTextMS | 1 | 3433.005 | — |
| diagnostic/public.Ollama.RULER-4096-niah_multikey_1.p95MB | 1 | 3542.158 | — |
| diagnostic/public.Ollama.RULER-4096-niah_multikey_1.processPeakMB | 1 | 3542.207 | — |
| diagnostic/public.Ollama.RULER-4096-niah_multikey_1.wall | 1 | 3.478 | — |
| diagnostic/public.Ollama.RULER-4096-niah_multivalue.decodeTPS | 1 | 76.978 | — |
| diagnostic/public.Ollama.RULER-4096-niah_multivalue.firstTextMS | 1 | 3460.358 | — |
| diagnostic/public.Ollama.RULER-4096-niah_multivalue.p95MB | 1 | 3579.415 | — |
| diagnostic/public.Ollama.RULER-4096-niah_multivalue.processPeakMB | 1 | 3580.775 | — |
| diagnostic/public.Ollama.RULER-4096-niah_multivalue.wall | 1 | 3.682 | — |
| diagnostic/public.Ollama.RULER-4096-vt.decodeTPS | 1 | 57.843 | — |
| diagnostic/public.Ollama.RULER-4096-vt.firstTextMS | 1 | 3632.953 | — |
| diagnostic/public.Ollama.RULER-4096-vt.p95MB | 1 | 3636.776 | — |
| diagnostic/public.Ollama.RULER-4096-vt.processPeakMB | 1 | 3636.776 | — |
| diagnostic/public.Ollama.RULER-4096-vt.wall | 1 | 3.690 | — |
| earth-nasa/MLX-Q8/cpuMJ | 10 | 2303.000 | — |
| earth-nasa/MLX-Q8/dramMJ | 10 | 3842.500 | — |
| earth-nasa/MLX-Q8/energyMJ | 10 | 26153.934 | — |
| earth-nasa/MLX-Q8/footprintMB | 10 | 5490.527 | — |
| earth-nasa/MLX-Q8/gpuMJ | 10 | 20007.297 | — |
| earth-nasa/MLX-Q8/p95MB | 10 | 5482.294 | — |
| earth-nasa/MLX-Q8/rssMB | 10 | 3284.935 | — |
| earth-nasa/MLX-Q8/sampledServerMB | 10 | 5500.121 | — |
| earth-nasa/MLX-Q8/startupWarmMS | 10 | 1301.664 | — |
| earth-nasa/MLX-Q8/successfulWallMS | 10 | 1515.284 | — |
| earth-nasa/MLX-Q8/teardownMS | 10 | 66.557 | — |
| earth-nasa/MLX-Q8/wallMS | 10 | 1515.284 | — |
| earth-nasa/MLX-VLM/cpuMJ | 10 | 2278.500 | — |
| earth-nasa/MLX-VLM/dramMJ | 10 | 3735.000 | — |
| earth-nasa/MLX-VLM/energyMJ | 10 | 25648.135 | — |
| earth-nasa/MLX-VLM/footprintMB | 10 | 5215.596 | — |
| earth-nasa/MLX-VLM/gpuMJ | 10 | 19643.257 | — |
| earth-nasa/MLX-VLM/p95MB | 10 | 5207.174 | — |
| earth-nasa/MLX-VLM/rssMB | 10 | 3286.000 | — |
| earth-nasa/MLX-VLM/sampledServerMB | 10 | 5225.214 | — |
| earth-nasa/MLX-VLM/startupWarmMS | 10 | 1258.289 | — |
| earth-nasa/MLX-VLM/successfulWallMS | 10 | 1487.154 | — |
| earth-nasa/MLX-VLM/teardownMS | 10 | 69.394 | — |
| earth-nasa/MLX-VLM/wallMS | 10 | 1487.154 | — |
| earth-nasa/MetalEngine/cpuMJ | 10 | 1896.500 | — |
| earth-nasa/MetalEngine/dramMJ | 10 | 1721.000 | — |
| earth-nasa/MetalEngine/energyMJ | 10 | 22828.927 | — |
| earth-nasa/MetalEngine/footprintMB | 10 | 1761.052 | — |
| earth-nasa/MetalEngine/gpuMJ | 10 | 19210.246 | — |
| earth-nasa/MetalEngine/p95MB | 10 | 1695.492 | — |
| earth-nasa/MetalEngine/rssMB | 10 | 1312.866 | — |
| earth-nasa/MetalEngine/sampledServerMB | 10 | 1699.440 | — |
| earth-nasa/MetalEngine/startupWarmMS | 10 | 627.447 | — |
| earth-nasa/MetalEngine/successfulWallMS | 10 | 1268.921 | — |
| earth-nasa/MetalEngine/teardownMS | 10 | 13.453 | — |
| earth-nasa/MetalEngine/wallMS | 10 | 1268.921 | — |
| earth-nasa/Ollama/cpuMJ | 10 | 5901.000 | — |
| earth-nasa/Ollama/dramMJ | 10 | 3201.000 | — |
| earth-nasa/Ollama/energyMJ | 10 | 58104.600 | — |
| earth-nasa/Ollama/footprintMB | 10 | 4644.728 | — |
| earth-nasa/Ollama/gpuMJ | 10 | 48882.862 | — |
| earth-nasa/Ollama/p95MB | 10 | 4644.728 | — |
| earth-nasa/Ollama/rssMB | 10 | 2663.080 | — |
| earth-nasa/Ollama/sampledServerMB | 10 | 4670.902 | — |
| earth-nasa/Ollama/startupWarmMS | 10 | 748.432 | — |
| earth-nasa/Ollama/successfulWallMS | 10 | 3566.940 | — |
| earth-nasa/Ollama/teardownMS | 10 | 12.435 | — |
| earth-nasa/Ollama/wallMS | 10 | 3566.940 | — |
| earth-nasa/llama.cpp/cpuMJ | 10 | 9456.000 | — |
| earth-nasa/llama.cpp/dramMJ | 10 | 3951.000 | — |
| earth-nasa/llama.cpp/energyMJ | 10 | 47710.694 | — |
| earth-nasa/llama.cpp/footprintMB | 10 | 1543.196 | — |
| earth-nasa/llama.cpp/gpuMJ | 10 | 34212.979 | — |
| earth-nasa/llama.cpp/p95MB | 10 | 1542.860 | — |
| earth-nasa/llama.cpp/rssMB | 10 | 2950.709 | — |
| earth-nasa/llama.cpp/sampledServerMB | 10 | 1543.196 | — |
| earth-nasa/llama.cpp/startupWarmMS | 10 | 704.745 | — |
| earth-nasa/llama.cpp/successfulWallMS | 10 | 2140.683 | — |
| earth-nasa/llama.cpp/teardownMS | 10 | 31.750 | — |
| earth-nasa/llama.cpp/wallMS | 10 | 2140.683 | — |
| endurance/deliveredTPS | 3 | 74.483 | — |
| endurance/gpuMJPerToken | 3 | 62.193 | — |
| endurance/p95GapMS | 3 | 15.430 | — |
| endurance/slowdown | 3 | 0.028 | — |
| held/IFEval-1148/MLX-VLM/cpuMJ | 1 | 3451.000 | — |
| held/IFEval-1148/MLX-VLM/dramMJ | 1 | 5094.000 | — |
| held/IFEval-1148/MLX-VLM/energyMJ | 1 | 15572.257 | — |
| held/IFEval-1148/MLX-VLM/firstMS | 1 | 46.881 | — |
| held/IFEval-1148/MLX-VLM/footprintMB | 1 | 2677.148 | — |
| held/IFEval-1148/MLX-VLM/gpuMJ | 1 | 7027.257 | — |
| held/IFEval-1148/MLX-VLM/p95MB | 1 | 2576.256 | — |
| held/IFEval-1148/MLX-VLM/rssMB | 1 | 2689.974 | — |
| held/IFEval-1148/MLX-VLM/sampledServerMB | 1 | 2686.766 | — |
| held/IFEval-1148/MLX-VLM/startupWarmMS | 1 | 1259.549 | — |
| held/IFEval-1148/MLX-VLM/successfulWallMS | 1 | 1127.299 | — |
| held/IFEval-1148/MLX-VLM/teardownMS | 1 | 65.689 | — |
| held/IFEval-1148/MLX-VLM/wallMS | 1 | 1127.299 | — |
| held/IFEval-1148/MetalEngine/cpuMJ | 1 | 396.000 | — |
| held/IFEval-1148/MetalEngine/dramMJ | 1 | 3571.000 | — |
| held/IFEval-1148/MetalEngine/energyMJ | 1 | 12097.884 | — |
| held/IFEval-1148/MetalEngine/firstMS | 1 | 26.820 | — |
| held/IFEval-1148/MetalEngine/footprintMB | 1 | 1543.637 | — |
| held/IFEval-1148/MetalEngine/gpuMJ | 1 | 8130.884 | — |
| held/IFEval-1148/MetalEngine/p95MB | 1 | 1543.637 | — |
| held/IFEval-1148/MetalEngine/rssMB | 1 | 1281.327 | — |
| held/IFEval-1148/MetalEngine/sampledServerMB | 1 | 1543.637 | — |
| held/IFEval-1148/MetalEngine/startupWarmMS | 1 | 1717.711 | — |
| held/IFEval-1148/MetalEngine/successfulWallMS | 1 | 818.984 | — |
| held/IFEval-1148/MetalEngine/teardownMS | 1 | 17.439 | — |
| held/IFEval-1148/MetalEngine/wallMS | 1 | 818.984 | — |
| held/IFEval-1148/Ollama/cpuMJ | 1 | 2198.000 | — |
| held/IFEval-1148/Ollama/dramMJ | 1 | 5111.000 | — |
| held/IFEval-1148/Ollama/energyMJ | 1 | 14219.605 | — |
| held/IFEval-1148/Ollama/firstMS | 1 | 73.720 | — |
| held/IFEval-1148/Ollama/footprintMB | 1 | 2742.521 | — |
| held/IFEval-1148/Ollama/gpuMJ | 1 | 6910.605 | — |
| held/IFEval-1148/Ollama/p95MB | 1 | 2668.121 | — |
| held/IFEval-1148/Ollama/rssMB | 1 | 2374.091 | — |
| held/IFEval-1148/Ollama/sampledServerMB | 1 | 2691.420 | — |
| held/IFEval-1148/Ollama/startupWarmMS | 1 | 727.049 | — |
| held/IFEval-1148/Ollama/successfulWallMS | 1 | 1136.306 | — |
| held/IFEval-1148/Ollama/teardownMS | 1 | 11.747 | — |
| held/IFEval-1148/Ollama/wallMS | 1 | 1136.306 | — |
| held/IFEval-1187/MLX-VLM/cpuMJ | 1 | 942.000 | — |
| held/IFEval-1187/MLX-VLM/dramMJ | 1 | 1354.000 | — |
| held/IFEval-1187/MLX-VLM/energyMJ | 1 | 4366.558 | — |
| held/IFEval-1187/MLX-VLM/firstMS | 1 | 46.738 | — |
| held/IFEval-1187/MLX-VLM/footprintMB | 1 | 2678.082 | — |
| held/IFEval-1187/MLX-VLM/gpuMJ | 1 | 2070.558 | — |
| held/IFEval-1187/MLX-VLM/p95MB | 1 | 2677.165 | — |
| held/IFEval-1187/MLX-VLM/rssMB | 1 | 2692.891 | — |
| held/IFEval-1187/MLX-VLM/sampledServerMB | 1 | 2687.225 | — |
| held/IFEval-1187/MLX-VLM/startupWarmMS | 1 | 1240.156 | — |
| held/IFEval-1187/MLX-VLM/successfulWallMS | 1 | 307.980 | — |
| held/IFEval-1187/MLX-VLM/teardownMS | 1 | 70.684 | — |
| held/IFEval-1187/MLX-VLM/wallMS | 1 | 307.980 | — |
| held/IFEval-1187/MetalEngine/cpuMJ | 1 | 116.000 | — |
| held/IFEval-1187/MetalEngine/dramMJ | 1 | 919.000 | — |
| held/IFEval-1187/MetalEngine/energyMJ | 1 | 3345.018 | — |
| held/IFEval-1187/MetalEngine/firstMS | 1 | 26.285 | — |
| held/IFEval-1187/MetalEngine/footprintMB | 1 | 1543.604 | — |
| held/IFEval-1187/MetalEngine/gpuMJ | 1 | 2310.018 | — |
| held/IFEval-1187/MetalEngine/p95MB | 1 | 1543.604 | — |
| held/IFEval-1187/MetalEngine/rssMB | 1 | 1281.245 | — |
| held/IFEval-1187/MetalEngine/sampledServerMB | 1 | 1543.604 | — |
| held/IFEval-1187/MetalEngine/startupWarmMS | 1 | 1720.937 | — |
| held/IFEval-1187/MetalEngine/successfulWallMS | 1 | 218.976 | — |
| held/IFEval-1187/MetalEngine/teardownMS | 1 | 14.903 | — |
| held/IFEval-1187/MetalEngine/wallMS | 1 | 218.976 | — |
| held/IFEval-1187/Ollama/cpuMJ | 1 | 674.000 | — |
| held/IFEval-1187/Ollama/dramMJ | 1 | 1372.000 | — |
| held/IFEval-1187/Ollama/energyMJ | 1 | 4535.714 | — |
| held/IFEval-1187/Ollama/firstMS | 1 | 72.033 | — |
| held/IFEval-1187/Ollama/footprintMB | 1 | 2750.631 | — |
| held/IFEval-1187/Ollama/gpuMJ | 1 | 2489.714 | — |
| held/IFEval-1187/Ollama/p95MB | 1 | 2685.045 | — |
| held/IFEval-1187/Ollama/rssMB | 1 | 2366.145 | — |
| held/IFEval-1187/Ollama/sampledServerMB | 1 | 2697.269 | — |
| held/IFEval-1187/Ollama/startupWarmMS | 1 | 721.482 | — |
| held/IFEval-1187/Ollama/successfulWallMS | 1 | 335.594 | — |
| held/IFEval-1187/Ollama/teardownMS | 1 | 11.433 | — |
| held/IFEval-1187/Ollama/wallMS | 1 | 335.594 | — |
| held/IFEval-1446/MLX-VLM/cpuMJ | 1 | 10093.000 | — |
| held/IFEval-1446/MLX-VLM/dramMJ | 1 | 15327.000 | — |
| held/IFEval-1446/MLX-VLM/energyMJ | 1 | 46975.852 | — |
| held/IFEval-1446/MLX-VLM/firstMS | 1 | 47.387 | — |
| held/IFEval-1446/MLX-VLM/footprintMB | 1 | 2683.194 | — |
| held/IFEval-1446/MLX-VLM/gpuMJ | 1 | 21555.852 | — |
| held/IFEval-1446/MLX-VLM/p95MB | 1 | 2582.416 | — |
| held/IFEval-1446/MLX-VLM/rssMB | 1 | 2673.918 | — |
| held/IFEval-1446/MLX-VLM/sampledServerMB | 1 | 2692.779 | — |
| held/IFEval-1446/MLX-VLM/startupWarmMS | 1 | 1262.613 | — |
| held/IFEval-1446/MLX-VLM/successfulWallMS | 1 | 3365.043 | — |
| held/IFEval-1446/MLX-VLM/teardownMS | 1 | 64.794 | — |
| held/IFEval-1446/MLX-VLM/wallMS | 1 | 3365.043 | — |
| held/IFEval-1446/MetalEngine/cpuMJ | 1 | 3196.000 | — |
| held/IFEval-1446/MetalEngine/dramMJ | 1 | 19323.000 | — |
| held/IFEval-1446/MetalEngine/energyMJ | 1 | 66558.888 | — |
| held/IFEval-1446/MetalEngine/firstMS | 1 | 26.443 | — |
| held/IFEval-1446/MetalEngine/footprintMB | 1 | 1543.686 | — |
| held/IFEval-1446/MetalEngine/gpuMJ | 1 | 44039.888 | — |
| held/IFEval-1446/MetalEngine/p95MB | 1 | 1540.720 | — |
| held/IFEval-1446/MetalEngine/rssMB | 1 | 1281.360 | — |
| held/IFEval-1446/MetalEngine/sampledServerMB | 1 | 1543.686 | — |
| held/IFEval-1446/MetalEngine/startupWarmMS | 1 | 1720.548 | — |
| held/IFEval-1446/MetalEngine/teardownMS | 1 | 17.126 | — |
| held/IFEval-1446/MetalEngine/wallMS | 1 | 4361.466 | — |
| held/IFEval-1446/Ollama/cpuMJ | 1 | 8796.000 | — |
| held/IFEval-1446/Ollama/dramMJ | 1 | 20493.000 | — |
| held/IFEval-1446/Ollama/energyMJ | 1 | 54944.295 | — |
| held/IFEval-1446/Ollama/firstMS | 1 | 72.473 | — |
| held/IFEval-1446/Ollama/footprintMB | 1 | 2747.043 | — |
| held/IFEval-1446/Ollama/gpuMJ | 1 | 25655.295 | — |
| held/IFEval-1446/Ollama/p95MB | 1 | 2578.877 | — |
| held/IFEval-1446/Ollama/rssMB | 1 | 2368.815 | — |
| held/IFEval-1446/Ollama/sampledServerMB | 1 | 2703.839 | — |
| held/IFEval-1446/Ollama/startupWarmMS | 1 | 718.533 | — |
| held/IFEval-1446/Ollama/successfulWallMS | 1 | 4425.293 | — |
| held/IFEval-1446/Ollama/teardownMS | 1 | 12.304 | — |
| held/IFEval-1446/Ollama/wallMS | 1 | 4425.293 | — |
| held/IFEval-1634/MLX-VLM/cpuMJ | 1 | 2412.000 | — |
| held/IFEval-1634/MLX-VLM/dramMJ | 1 | 3615.000 | — |
| held/IFEval-1634/MLX-VLM/energyMJ | 1 | 11287.114 | — |
| held/IFEval-1634/MLX-VLM/firstMS | 1 | 47.383 | — |
| held/IFEval-1634/MLX-VLM/footprintMB | 1 | 2683.096 | — |
| held/IFEval-1634/MLX-VLM/gpuMJ | 1 | 5260.114 | — |
| held/IFEval-1634/MLX-VLM/p95MB | 1 | 2576.698 | — |
| held/IFEval-1634/MLX-VLM/rssMB | 1 | 2689.466 | — |
| held/IFEval-1634/MLX-VLM/sampledServerMB | 1 | 2692.714 | — |
| held/IFEval-1634/MLX-VLM/startupWarmMS | 1 | 1260.501 | — |
| held/IFEval-1634/MLX-VLM/successfulWallMS | 1 | 802.511 | — |
| held/IFEval-1634/MLX-VLM/teardownMS | 1 | 66.515 | — |
| held/IFEval-1634/MLX-VLM/wallMS | 1 | 802.511 | — |
| held/IFEval-1634/MetalEngine/cpuMJ | 1 | 499.000 | — |
| held/IFEval-1634/MetalEngine/dramMJ | 1 | 4370.000 | — |
| held/IFEval-1634/MetalEngine/energyMJ | 1 | 15082.451 | — |
| held/IFEval-1634/MetalEngine/firstMS | 1 | 26.569 | — |
| held/IFEval-1634/MetalEngine/footprintMB | 1 | 1543.686 | — |
| held/IFEval-1634/MetalEngine/gpuMJ | 1 | 10213.451 | — |
| held/IFEval-1634/MetalEngine/p95MB | 1 | 1543.686 | — |
| held/IFEval-1634/MetalEngine/rssMB | 1 | 1281.262 | — |
| held/IFEval-1634/MetalEngine/sampledServerMB | 1 | 1543.686 | — |
| held/IFEval-1634/MetalEngine/startupWarmMS | 1 | 1723.428 | — |
| held/IFEval-1634/MetalEngine/successfulWallMS | 1 | 1000.759 | — |
| held/IFEval-1634/MetalEngine/teardownMS | 1 | 16.909 | — |
| held/IFEval-1634/MetalEngine/wallMS | 1 | 1000.759 | — |
| held/IFEval-1634/Ollama/cpuMJ | 1 | 3883.000 | — |
| held/IFEval-1634/Ollama/dramMJ | 1 | 6009.000 | — |
| held/IFEval-1634/Ollama/energyMJ | 1 | 17973.047 | — |
| held/IFEval-1634/Ollama/firstMS | 1 | 76.849 | — |
| held/IFEval-1634/Ollama/footprintMB | 1 | 2735.672 | — |
| held/IFEval-1634/Ollama/gpuMJ | 1 | 8081.047 | — |
| held/IFEval-1634/Ollama/p95MB | 1 | 2574.929 | — |
| held/IFEval-1634/Ollama/rssMB | 1 | 2375.746 | — |
| held/IFEval-1634/Ollama/sampledServerMB | 1 | 2693.795 | — |
| held/IFEval-1634/Ollama/startupWarmMS | 1 | 729.193 | — |
| held/IFEval-1634/Ollama/successfulWallMS | 1 | 1330.946 | — |
| held/IFEval-1634/Ollama/teardownMS | 1 | 11.249 | — |
| held/IFEval-1634/Ollama/wallMS | 1 | 1330.946 | — |
| held/IFEval-1802/MLX-VLM/cpuMJ | 1 | 2780.000 | — |
| held/IFEval-1802/MLX-VLM/dramMJ | 1 | 2505.000 | — |
| held/IFEval-1802/MLX-VLM/energyMJ | 1 | 8934.303 | — |
| held/IFEval-1802/MLX-VLM/firstMS | 1 | 49.246 | — |
| held/IFEval-1802/MLX-VLM/footprintMB | 1 | 2711.047 | — |
| held/IFEval-1802/MLX-VLM/gpuMJ | 1 | 3649.303 | — |
| held/IFEval-1802/MLX-VLM/p95MB | 1 | 2697.956 | — |
| held/IFEval-1802/MLX-VLM/rssMB | 1 | 2690.023 | — |
| held/IFEval-1802/MLX-VLM/sampledServerMB | 1 | 2720.616 | — |
| held/IFEval-1802/MLX-VLM/startupWarmMS | 1 | 1241.923 | — |
| held/IFEval-1802/MLX-VLM/successfulWallMS | 1 | 560.257 | — |
| held/IFEval-1802/MLX-VLM/teardownMS | 1 | 65.730 | — |
| held/IFEval-1802/MLX-VLM/wallMS | 1 | 560.257 | — |
| held/IFEval-1802/MetalEngine/cpuMJ | 1 | 186.000 | — |
| held/IFEval-1802/MetalEngine/dramMJ | 1 | 1559.000 | — |
| held/IFEval-1802/MetalEngine/energyMJ | 1 | 5546.344 | — |
| held/IFEval-1802/MetalEngine/firstMS | 1 | 26.828 | — |
| held/IFEval-1802/MetalEngine/footprintMB | 1 | 1543.948 | — |
| held/IFEval-1802/MetalEngine/gpuMJ | 1 | 3801.344 | — |
| held/IFEval-1802/MetalEngine/p95MB | 1 | 1543.948 | — |
| held/IFEval-1802/MetalEngine/rssMB | 1 | 1281.212 | — |
| held/IFEval-1802/MetalEngine/sampledServerMB | 1 | 1543.948 | — |
| held/IFEval-1802/MetalEngine/startupWarmMS | 1 | 1728.162 | — |
| held/IFEval-1802/MetalEngine/successfulWallMS | 1 | 364.010 | — |
| held/IFEval-1802/MetalEngine/teardownMS | 1 | 15.700 | — |
| held/IFEval-1802/MetalEngine/wallMS | 1 | 364.010 | — |
| held/IFEval-1802/Ollama/cpuMJ | 1 | 1112.000 | — |
| held/IFEval-1802/Ollama/dramMJ | 1 | 2474.000 | — |
| held/IFEval-1802/Ollama/energyMJ | 1 | 7480.895 | — |
| held/IFEval-1802/Ollama/firstMS | 1 | 73.131 | — |
| held/IFEval-1802/Ollama/footprintMB | 1 | 2723.499 | — |
| held/IFEval-1802/Ollama/gpuMJ | 1 | 3894.895 | — |
| held/IFEval-1802/Ollama/p95MB | 1 | 2700.610 | — |
| held/IFEval-1802/Ollama/rssMB | 1 | 2367.750 | — |
| held/IFEval-1802/Ollama/sampledServerMB | 1 | 2714.439 | — |
| held/IFEval-1802/Ollama/startupWarmMS | 1 | 720.863 | — |
| held/IFEval-1802/Ollama/successfulWallMS | 1 | 571.615 | — |
| held/IFEval-1802/Ollama/teardownMS | 1 | 12.103 | — |
| held/IFEval-1802/Ollama/wallMS | 1 | 571.615 | — |
| held/IFEval-1927/MLX-VLM/cpuMJ | 1 | 3101.000 | — |
| held/IFEval-1927/MLX-VLM/dramMJ | 1 | 4657.000 | — |
| held/IFEval-1927/MLX-VLM/energyMJ | 1 | 14460.489 | — |
| held/IFEval-1927/MLX-VLM/firstMS | 1 | 47.814 | — |
| held/IFEval-1927/MLX-VLM/footprintMB | 1 | 2694.548 | — |
| held/IFEval-1927/MLX-VLM/gpuMJ | 1 | 6702.489 | — |
| held/IFEval-1927/MLX-VLM/p95MB | 1 | 2579.467 | — |
| held/IFEval-1927/MLX-VLM/rssMB | 1 | 2693.366 | — |
| held/IFEval-1927/MLX-VLM/sampledServerMB | 1 | 2704.150 | — |
| held/IFEval-1927/MLX-VLM/startupWarmMS | 1 | 1261.720 | — |
| held/IFEval-1927/MLX-VLM/teardownMS | 1 | 66.321 | — |
| held/IFEval-1927/MLX-VLM/wallMS | 1 | 1031.150 | — |
| held/IFEval-1927/MetalEngine/cpuMJ | 1 | 397.000 | — |
| held/IFEval-1927/MetalEngine/dramMJ | 1 | 3356.000 | — |
| held/IFEval-1927/MetalEngine/energyMJ | 1 | 11632.632 | — |
| held/IFEval-1927/MetalEngine/firstMS | 1 | 26.609 | — |
| held/IFEval-1927/MetalEngine/footprintMB | 1 | 1543.801 | — |
| held/IFEval-1927/MetalEngine/gpuMJ | 1 | 7879.632 | — |
| held/IFEval-1927/MetalEngine/p95MB | 1 | 1543.801 | — |
| held/IFEval-1927/MetalEngine/rssMB | 1 | 1281.278 | — |
| held/IFEval-1927/MetalEngine/sampledServerMB | 1 | 1543.801 | — |
| held/IFEval-1927/MetalEngine/startupWarmMS | 1 | 1714.144 | — |
| held/IFEval-1927/MetalEngine/teardownMS | 1 | 17.031 | — |
| held/IFEval-1927/MetalEngine/wallMS | 1 | 770.682 | — |
| held/IFEval-1927/Ollama/cpuMJ | 1 | 2187.000 | — |
| held/IFEval-1927/Ollama/dramMJ | 1 | 4991.000 | — |
| held/IFEval-1927/Ollama/energyMJ | 1 | 14121.248 | — |
| held/IFEval-1927/Ollama/firstMS | 1 | 73.534 | — |
| held/IFEval-1927/Ollama/footprintMB | 1 | 2760.903 | — |
| held/IFEval-1927/Ollama/gpuMJ | 1 | 6943.248 | — |
| held/IFEval-1927/Ollama/p95MB | 1 | 2704.854 | — |
| held/IFEval-1927/Ollama/rssMB | 1 | 2375.729 | — |
| held/IFEval-1927/Ollama/sampledServerMB | 1 | 2726.088 | — |
| held/IFEval-1927/Ollama/startupWarmMS | 1 | 734.735 | — |
| held/IFEval-1927/Ollama/teardownMS | 1 | 12.164 | — |
| held/IFEval-1927/Ollama/wallMS | 1 | 1109.333 | — |
| held/IFEval-2010/MLX-VLM/cpuMJ | 1 | 10439.000 | — |
| held/IFEval-2010/MLX-VLM/dramMJ | 1 | 15857.000 | — |
| held/IFEval-2010/MLX-VLM/energyMJ | 1 | 48500.057 | — |
| held/IFEval-2010/MLX-VLM/firstMS | 1 | 45.688 | — |
| held/IFEval-2010/MLX-VLM/footprintMB | 1 | 2656.881 | — |
| held/IFEval-2010/MLX-VLM/gpuMJ | 1 | 22204.057 | — |
| held/IFEval-2010/MLX-VLM/p95MB | 1 | 2582.514 | — |
| held/IFEval-2010/MLX-VLM/rssMB | 1 | 2688.942 | — |
| held/IFEval-2010/MLX-VLM/sampledServerMB | 1 | 2665.107 | — |
| held/IFEval-2010/MLX-VLM/startupWarmMS | 1 | 1269.905 | — |
| held/IFEval-2010/MLX-VLM/successfulWallMS | 1 | 3477.369 | — |
| held/IFEval-2010/MLX-VLM/teardownMS | 1 | 66.125 | — |
| held/IFEval-2010/MLX-VLM/wallMS | 1 | 3477.369 | — |
| held/IFEval-2010/MetalEngine/cpuMJ | 1 | 1916.000 | — |
| held/IFEval-2010/MetalEngine/dramMJ | 1 | 8897.000 | — |
| held/IFEval-2010/MetalEngine/energyMJ | 1 | 31260.410 | — |
| held/IFEval-2010/MetalEngine/firstMS | 1 | 26.056 | — |
| held/IFEval-2010/MetalEngine/footprintMB | 1 | 1543.342 | — |
| held/IFEval-2010/MetalEngine/gpuMJ | 1 | 20447.410 | — |
| held/IFEval-2010/MetalEngine/p95MB | 1 | 1543.342 | — |
| held/IFEval-2010/MetalEngine/rssMB | 1 | 1281.311 | — |
| held/IFEval-2010/MetalEngine/sampledServerMB | 1 | 1543.342 | — |
| held/IFEval-2010/MetalEngine/startupWarmMS | 1 | 1725.978 | — |
| held/IFEval-2010/MetalEngine/successfulWallMS | 1 | 2028.184 | — |
| held/IFEval-2010/MetalEngine/teardownMS | 1 | 17.384 | — |
| held/IFEval-2010/MetalEngine/wallMS | 1 | 2028.184 | — |
| held/IFEval-2010/Ollama/cpuMJ | 1 | 6947.000 | — |
| held/IFEval-2010/Ollama/dramMJ | 1 | 16055.000 | — |
| held/IFEval-2010/Ollama/energyMJ | 1 | 43470.610 | — |
| held/IFEval-2010/Ollama/firstMS | 1 | 71.391 | — |
| held/IFEval-2010/Ollama/footprintMB | 1 | 2735.148 | — |
| held/IFEval-2010/Ollama/gpuMJ | 1 | 20468.610 | — |
| held/IFEval-2010/Ollama/p95MB | 1 | 2566.851 | — |
| held/IFEval-2010/Ollama/rssMB | 1 | 2368.668 | — |
| held/IFEval-2010/Ollama/sampledServerMB | 1 | 2660.994 | — |
| held/IFEval-2010/Ollama/startupWarmMS | 1 | 718.492 | — |
| held/IFEval-2010/Ollama/successfulWallMS | 1 | 3460.177 | — |
| held/IFEval-2010/Ollama/teardownMS | 1 | 11.910 | — |
| held/IFEval-2010/Ollama/wallMS | 1 | 3460.177 | — |
| held/IFEval-2567/MLX-VLM/cpuMJ | 1 | 18014.000 | — |
| held/IFEval-2567/MLX-VLM/dramMJ | 1 | 27231.000 | — |
| held/IFEval-2567/MLX-VLM/energyMJ | 1 | 83733.360 | — |
| held/IFEval-2567/MLX-VLM/firstMS | 1 | 47.004 | — |
| held/IFEval-2567/MLX-VLM/footprintMB | 1 | 2673.904 | — |
| held/IFEval-2567/MLX-VLM/gpuMJ | 1 | 38488.360 | — |
| held/IFEval-2567/MLX-VLM/p95MB | 1 | 2587.380 | — |
| held/IFEval-2567/MLX-VLM/rssMB | 1 | 2689.696 | — |
| held/IFEval-2567/MLX-VLM/sampledServerMB | 1 | 2683.489 | — |
| held/IFEval-2567/MLX-VLM/startupWarmMS | 1 | 1258.883 | — |
| held/IFEval-2567/MLX-VLM/successfulWallMS | 1 | 5944.819 | — |
| held/IFEval-2567/MLX-VLM/teardownMS | 1 | 64.803 | — |
| held/IFEval-2567/MLX-VLM/wallMS | 1 | 5944.819 | — |
| held/IFEval-2567/MetalEngine/cpuMJ | 1 | 3252.000 | — |
| held/IFEval-2567/MetalEngine/dramMJ | 1 | 19479.000 | — |
| held/IFEval-2567/MetalEngine/energyMJ | 1 | 67284.539 | — |
| held/IFEval-2567/MetalEngine/firstMS | 1 | 26.393 | — |
| held/IFEval-2567/MetalEngine/footprintMB | 1 | 1543.588 | — |
| held/IFEval-2567/MetalEngine/gpuMJ | 1 | 44553.539 | — |
| held/IFEval-2567/MetalEngine/p95MB | 1 | 1540.622 | — |
| held/IFEval-2567/MetalEngine/rssMB | 1 | 1281.442 | — |
| held/IFEval-2567/MetalEngine/sampledServerMB | 1 | 1543.588 | — |
| held/IFEval-2567/MetalEngine/startupWarmMS | 1 | 1734.067 | — |
| held/IFEval-2567/MetalEngine/teardownMS | 1 | 16.411 | — |
| held/IFEval-2567/MetalEngine/wallMS | 1 | 4376.491 | — |
| held/IFEval-2567/Ollama/cpuMJ | 1 | 3276.000 | — |
| held/IFEval-2567/Ollama/dramMJ | 1 | 27320.000 | — |
| held/IFEval-2567/Ollama/energyMJ | 1 | 64617.955 | — |
| held/IFEval-2567/Ollama/firstMS | 1 | 74.706 | — |
| held/IFEval-2567/Ollama/footprintMB | 1 | 2736.704 | — |
| held/IFEval-2567/Ollama/gpuMJ | 1 | 34021.955 | — |
| held/IFEval-2567/Ollama/p95MB | 1 | 2583.612 | — |
| held/IFEval-2567/Ollama/rssMB | 1 | 2380.497 | — |
| held/IFEval-2567/Ollama/sampledServerMB | 1 | 2684.293 | — |
| held/IFEval-2567/Ollama/startupWarmMS | 1 | 835.846 | — |
| held/IFEval-2567/Ollama/teardownMS | 1 | 36.042 | — |
| held/IFEval-2567/Ollama/wallMS | 1 | 5847.775 | — |
| held/OCRBench-1/MLX-VLM/cpuMJ | 1 | 295.000 | — |
| held/OCRBench-1/MLX-VLM/dramMJ | 1 | 284.000 | — |
| held/OCRBench-1/MLX-VLM/energyMJ | 1 | 1674.534 | — |
| held/OCRBench-1/MLX-VLM/footprintMB | 1 | 2975.141 | — |
| held/OCRBench-1/MLX-VLM/gpuMJ | 1 | 1095.534 | — |
| held/OCRBench-1/MLX-VLM/p95MB | 1 | 2975.141 | — |
| held/OCRBench-1/MLX-VLM/rssMB | 1 | 2696.233 | — |
| held/OCRBench-1/MLX-VLM/sampledServerMB | 1 | 2984.775 | — |
| held/OCRBench-1/MLX-VLM/startupWarmMS | 1 | 1273.897 | — |
| held/OCRBench-1/MLX-VLM/successfulWallMS | 1 | 101.667 | — |
| held/OCRBench-1/MLX-VLM/teardownMS | 1 | 64.308 | — |
| held/OCRBench-1/MLX-VLM/wallMS | 1 | 101.667 | — |
| held/OCRBench-1/MetalEngine/cpuMJ | 1 | 239.000 | — |
| held/OCRBench-1/MetalEngine/dramMJ | 1 | 191.000 | — |
| held/OCRBench-1/MetalEngine/energyMJ | 1 | 1348.509 | — |
| held/OCRBench-1/MetalEngine/footprintMB | 1 | 1053.706 | — |
| held/OCRBench-1/MetalEngine/gpuMJ | 1 | 918.509 | — |
| held/OCRBench-1/MetalEngine/p95MB | 1 | 1053.689 | — |
| held/OCRBench-1/MetalEngine/rssMB | 1 | 1006.109 | — |
| held/OCRBench-1/MetalEngine/sampledServerMB | 1 | 1053.689 | — |
| held/OCRBench-1/MetalEngine/startupWarmMS | 1 | 623.380 | — |
| held/OCRBench-1/MetalEngine/successfulWallMS | 1 | 101.719 | — |
| held/OCRBench-1/MetalEngine/teardownMS | 1 | 10.258 | — |
| held/OCRBench-1/MetalEngine/wallMS | 1 | 101.719 | — |
| held/OCRBench-1/Ollama/cpuMJ | 1 | 257.000 | — |
| held/OCRBench-1/Ollama/dramMJ | 1 | 288.000 | — |
| held/OCRBench-1/Ollama/energyMJ | 1 | 2747.373 | — |
| held/OCRBench-1/Ollama/footprintMB | 1 | 2870.889 | — |
| held/OCRBench-1/Ollama/gpuMJ | 1 | 2202.373 | — |
| held/OCRBench-1/Ollama/p95MB | 1 | 2870.873 | — |
| held/OCRBench-1/Ollama/rssMB | 1 | 2375.680 | — |
| held/OCRBench-1/Ollama/sampledServerMB | 1 | 2882.949 | — |
| held/OCRBench-1/Ollama/startupWarmMS | 1 | 722.166 | — |
| held/OCRBench-1/Ollama/successfulWallMS | 1 | 157.266 | — |
| held/OCRBench-1/Ollama/teardownMS | 1 | 12.803 | — |
| held/OCRBench-1/Ollama/wallMS | 1 | 157.266 | — |
| held/OCRBench-167/MLX-VLM/cpuMJ | 1 | 396.000 | — |
| held/OCRBench-167/MLX-VLM/dramMJ | 1 | 441.000 | — |
| held/OCRBench-167/MLX-VLM/energyMJ | 1 | 2148.970 | — |
| held/OCRBench-167/MLX-VLM/footprintMB | 1 | 2996.669 | — |
| held/OCRBench-167/MLX-VLM/gpuMJ | 1 | 1311.970 | — |
| held/OCRBench-167/MLX-VLM/p95MB | 1 | 2996.669 | — |
| held/OCRBench-167/MLX-VLM/rssMB | 1 | 2701.099 | — |
| held/OCRBench-167/MLX-VLM/sampledServerMB | 1 | 3006.287 | — |
| held/OCRBench-167/MLX-VLM/startupWarmMS | 1 | 1256.546 | — |
| held/OCRBench-167/MLX-VLM/successfulWallMS | 1 | 136.059 | — |
| held/OCRBench-167/MLX-VLM/teardownMS | 1 | 64.305 | — |
| held/OCRBench-167/MLX-VLM/wallMS | 1 | 136.059 | — |
| held/OCRBench-167/MetalEngine/cpuMJ | 1 | 284.000 | — |
| held/OCRBench-167/MetalEngine/dramMJ | 1 | 347.000 | — |
| held/OCRBench-167/MetalEngine/energyMJ | 1 | 1875.261 | — |
| held/OCRBench-167/MetalEngine/footprintMB | 1 | 1053.608 | — |
| held/OCRBench-167/MetalEngine/gpuMJ | 1 | 1244.261 | — |
| held/OCRBench-167/MetalEngine/p95MB | 1 | 1053.608 | — |
| held/OCRBench-167/MetalEngine/rssMB | 1 | 1005.912 | — |
| held/OCRBench-167/MetalEngine/sampledServerMB | 1 | 1053.608 | — |
| held/OCRBench-167/MetalEngine/startupWarmMS | 1 | 626.032 | — |
| held/OCRBench-167/MetalEngine/successfulWallMS | 1 | 136.452 | — |
| held/OCRBench-167/MetalEngine/teardownMS | 1 | 10.743 | — |
| held/OCRBench-167/MetalEngine/wallMS | 1 | 136.452 | — |
| held/OCRBench-167/Ollama/cpuMJ | 1 | 273.000 | — |
| held/OCRBench-167/Ollama/dramMJ | 1 | 445.000 | — |
| held/OCRBench-167/Ollama/energyMJ | 1 | 3127.662 | — |
| held/OCRBench-167/Ollama/footprintMB | 1 | 2879.605 | — |
| held/OCRBench-167/Ollama/gpuMJ | 1 | 2409.662 | — |
| held/OCRBench-167/Ollama/p95MB | 1 | 2879.605 | — |
| held/OCRBench-167/Ollama/rssMB | 1 | 2379.170 | — |
| held/OCRBench-167/Ollama/sampledServerMB | 1 | 2892.205 | — |
| held/OCRBench-167/Ollama/startupWarmMS | 1 | 726.653 | — |
| held/OCRBench-167/Ollama/successfulWallMS | 1 | 192.736 | — |
| held/OCRBench-167/Ollama/teardownMS | 1 | 12.892 | — |
| held/OCRBench-167/Ollama/wallMS | 1 | 192.736 | — |
| held/OCRBench-250/MLX-VLM/cpuMJ | 1 | 340.000 | — |
| held/OCRBench-250/MLX-VLM/dramMJ | 1 | 333.000 | — |
| held/OCRBench-250/MLX-VLM/energyMJ | 1 | 1824.507 | — |
| held/OCRBench-250/MLX-VLM/footprintMB | 1 | 2974.518 | — |
| held/OCRBench-250/MLX-VLM/gpuMJ | 1 | 1151.507 | — |
| held/OCRBench-250/MLX-VLM/p95MB | 1 | 2974.518 | — |
| held/OCRBench-250/MLX-VLM/rssMB | 1 | 2696.413 | — |
| held/OCRBench-250/MLX-VLM/sampledServerMB | 1 | 2984.070 | — |
| held/OCRBench-250/MLX-VLM/startupWarmMS | 1 | 1240.564 | — |
| held/OCRBench-250/MLX-VLM/successfulWallMS | 1 | 113.332 | — |
| held/OCRBench-250/MLX-VLM/teardownMS | 1 | 63.913 | — |
| held/OCRBench-250/MLX-VLM/wallMS | 1 | 113.332 | — |
| held/OCRBench-250/MetalEngine/cpuMJ | 1 | 241.000 | — |
| held/OCRBench-250/MetalEngine/dramMJ | 1 | 241.000 | — |
| held/OCRBench-250/MetalEngine/energyMJ | 1 | 1486.282 | — |
| held/OCRBench-250/MetalEngine/footprintMB | 1 | 1053.706 | — |
| held/OCRBench-250/MetalEngine/gpuMJ | 1 | 1004.282 | — |
| held/OCRBench-250/MetalEngine/p95MB | 1 | 1053.689 | — |
| held/OCRBench-250/MetalEngine/rssMB | 1 | 1006.109 | — |
| held/OCRBench-250/MetalEngine/sampledServerMB | 1 | 1053.689 | — |
| held/OCRBench-250/MetalEngine/startupWarmMS | 1 | 621.786 | — |
| held/OCRBench-250/MetalEngine/successfulWallMS | 1 | 111.797 | — |
| held/OCRBench-250/MetalEngine/teardownMS | 1 | 13.475 | — |
| held/OCRBench-250/MetalEngine/wallMS | 1 | 111.797 | — |
| held/OCRBench-250/Ollama/cpuMJ | 1 | 221.000 | — |
| held/OCRBench-250/Ollama/dramMJ | 1 | 337.000 | — |
| held/OCRBench-250/Ollama/energyMJ | 1 | 2807.815 | — |
| held/OCRBench-250/Ollama/footprintMB | 1 | 2896.989 | — |
| held/OCRBench-250/Ollama/gpuMJ | 1 | 2249.815 | — |
| held/OCRBench-250/Ollama/p95MB | 1 | 2896.989 | — |
| held/OCRBench-250/Ollama/rssMB | 1 | 2377.581 | — |
| held/OCRBench-250/Ollama/sampledServerMB | 1 | 2909.048 | — |
| held/OCRBench-250/Ollama/startupWarmMS | 1 | 726.952 | — |
| held/OCRBench-250/Ollama/successfulWallMS | 1 | 167.166 | — |
| held/OCRBench-250/Ollama/teardownMS | 1 | 15.302 | — |
| held/OCRBench-250/Ollama/wallMS | 1 | 167.166 | — |
| held/OCRBench-84/MLX-VLM/cpuMJ | 1 | 393.000 | — |
| held/OCRBench-84/MLX-VLM/dramMJ | 1 | 442.000 | — |
| held/OCRBench-84/MLX-VLM/energyMJ | 1 | 2110.794 | — |
| held/OCRBench-84/MLX-VLM/footprintMB | 1 | 3006.942 | — |
| held/OCRBench-84/MLX-VLM/gpuMJ | 1 | 1275.794 | — |
| held/OCRBench-84/MLX-VLM/p95MB | 1 | 3006.942 | — |
| held/OCRBench-84/MLX-VLM/rssMB | 1 | 2701.525 | — |
| held/OCRBench-84/MLX-VLM/sampledServerMB | 1 | 3016.560 | — |
| held/OCRBench-84/MLX-VLM/startupWarmMS | 1 | 1257.949 | — |
| held/OCRBench-84/MLX-VLM/successfulWallMS | 1 | 134.274 | — |
| held/OCRBench-84/MLX-VLM/teardownMS | 1 | 64.183 | — |
| held/OCRBench-84/MLX-VLM/wallMS | 1 | 134.274 | — |
| held/OCRBench-84/MetalEngine/cpuMJ | 1 | 281.000 | — |
| held/OCRBench-84/MetalEngine/dramMJ | 1 | 354.000 | — |
| held/OCRBench-84/MetalEngine/energyMJ | 1 | 2009.563 | — |
| held/OCRBench-84/MetalEngine/footprintMB | 1 | 1047.873 | — |
| held/OCRBench-84/MetalEngine/gpuMJ | 1 | 1374.563 | — |
| held/OCRBench-84/MetalEngine/p95MB | 1 | 1047.873 | — |
| held/OCRBench-84/MetalEngine/rssMB | 1 | 1006.060 | — |
| held/OCRBench-84/MetalEngine/sampledServerMB | 1 | 1047.873 | — |
| held/OCRBench-84/MetalEngine/startupWarmMS | 1 | 621.013 | — |
| held/OCRBench-84/MetalEngine/successfulWallMS | 1 | 145.390 | — |
| held/OCRBench-84/MetalEngine/teardownMS | 1 | 10.656 | — |
| held/OCRBench-84/MetalEngine/wallMS | 1 | 145.390 | — |
| held/OCRBench-84/Ollama/cpuMJ | 1 | 366.000 | — |
| held/OCRBench-84/Ollama/dramMJ | 1 | 457.000 | — |
| held/OCRBench-84/Ollama/energyMJ | 1 | 3424.799 | — |
| held/OCRBench-84/Ollama/footprintMB | 1 | 2894.597 | — |
| held/OCRBench-84/Ollama/gpuMJ | 1 | 2601.799 | — |
| held/OCRBench-84/Ollama/p95MB | 1 | 2894.597 | — |
| held/OCRBench-84/Ollama/rssMB | 1 | 2367.406 | — |
| held/OCRBench-84/Ollama/sampledServerMB | 1 | 2906.951 | — |
| held/OCRBench-84/Ollama/startupWarmMS | 1 | 729.036 | — |
| held/OCRBench-84/Ollama/successfulWallMS | 1 | 213.632 | — |
| held/OCRBench-84/Ollama/teardownMS | 1 | 11.605 | — |
| held/OCRBench-84/Ollama/wallMS | 1 | 213.632 | — |
| held/OmniBench-1/MLX-VLM/cpuMJ | 1 | 838.000 | — |
| held/OmniBench-1/MLX-VLM/dramMJ | 1 | 1311.000 | — |
| held/OmniBench-1/MLX-VLM/energyMJ | 1 | 9744.068 | — |
| held/OmniBench-1/MLX-VLM/footprintMB | 1 | 4586.261 | — |
| held/OmniBench-1/MLX-VLM/gpuMJ | 1 | 7595.068 | — |
| held/OmniBench-1/MLX-VLM/p95MB | 1 | 4586.261 | — |
| held/OmniBench-1/MLX-VLM/rssMB | 1 | 2751.627 | — |
| held/OmniBench-1/MLX-VLM/sampledServerMB | 1 | 4595.945 | — |
| held/OmniBench-1/MLX-VLM/startupWarmMS | 1 | 1246.197 | — |
| held/OmniBench-1/MLX-VLM/successfulWallMS | 1 | 577.750 | — |
| held/OmniBench-1/MLX-VLM/teardownMS | 1 | 67.779 | — |
| held/OmniBench-1/MLX-VLM/wallMS | 1 | 577.750 | — |
| held/OmniBench-1/MetalEngine/cpuMJ | 1 | 1441.000 | — |
| held/OmniBench-1/MetalEngine/dramMJ | 1 | 1138.000 | — |
| held/OmniBench-1/MetalEngine/energyMJ | 1 | 11347.281 | — |
| held/OmniBench-1/MetalEngine/footprintMB | 1 | 1558.153 | — |
| held/OmniBench-1/MetalEngine/gpuMJ | 1 | 8768.281 | — |
| held/OmniBench-1/MetalEngine/p95MB | 1 | 1558.137 | — |
| held/OmniBench-1/MetalEngine/rssMB | 1 | 1398.555 | — |
| held/OmniBench-1/MetalEngine/sampledServerMB | 1 | 1558.153 | — |
| held/OmniBench-1/MetalEngine/startupWarmMS | 1 | 619.917 | — |
| held/OmniBench-1/MetalEngine/successfulWallMS | 1 | 598.550 | — |
| held/OmniBench-1/MetalEngine/teardownMS | 1 | 13.256 | — |
| held/OmniBench-1/MetalEngine/wallMS | 1 | 598.550 | — |
| held/OmniBench-1/Ollama/cpuMJ | 1 | 1278.000 | — |
| held/OmniBench-1/Ollama/dramMJ | 1 | 1000.000 | — |
| held/OmniBench-1/Ollama/energyMJ | 1 | 22404.936 | — |
| held/OmniBench-1/Ollama/footprintMB | 1 | 4081.077 | — |
| held/OmniBench-1/Ollama/gpuMJ | 1 | 20126.936 | — |
| held/OmniBench-1/Ollama/p95MB | 1 | 4081.077 | — |
| held/OmniBench-1/Ollama/rssMB | 1 | 2396.914 | — |
| held/OmniBench-1/Ollama/sampledServerMB | 1 | 4102.180 | — |
| held/OmniBench-1/Ollama/startupWarmMS | 1 | 722.111 | — |
| held/OmniBench-1/Ollama/successfulWallMS | 1 | 1168.639 | — |
| held/OmniBench-1/Ollama/teardownMS | 1 | 12.044 | — |
| held/OmniBench-1/Ollama/wallMS | 1 | 1168.639 | — |
| held/OmniBench-191/MLX-VLM/cpuMJ | 1 | 2167.000 | — |
| held/OmniBench-191/MLX-VLM/dramMJ | 1 | 2716.000 | — |
| held/OmniBench-191/MLX-VLM/energyMJ | 1 | 18995.867 | — |
| held/OmniBench-191/MLX-VLM/footprintMB | 1 | 5008.313 | — |
| held/OmniBench-191/MLX-VLM/gpuMJ | 1 | 14112.867 | — |
| held/OmniBench-191/MLX-VLM/p95MB | 1 | 5008.313 | — |
| held/OmniBench-191/MLX-VLM/rssMB | 1 | 2784.854 | — |
| held/OmniBench-191/MLX-VLM/sampledServerMB | 1 | 5017.931 | — |
| held/OmniBench-191/MLX-VLM/startupWarmMS | 1 | 1252.661 | — |
| held/OmniBench-191/MLX-VLM/teardownMS | 1 | 65.654 | — |
| held/OmniBench-191/MLX-VLM/wallMS | 1 | 1009.074 | — |
| held/OmniBench-191/MetalEngine/cpuMJ | 1 | 1945.000 | — |
| held/OmniBench-191/MetalEngine/dramMJ | 1 | 1278.000 | — |
| held/OmniBench-191/MetalEngine/energyMJ | 1 | 16521.558 | — |
| held/OmniBench-191/MetalEngine/footprintMB | 1 | 1549.290 | — |
| held/OmniBench-191/MetalEngine/gpuMJ | 1 | 13298.558 | — |
| held/OmniBench-191/MetalEngine/p95MB | 1 | 1523.894 | — |
| held/OmniBench-191/MetalEngine/rssMB | 1 | 1442.284 | — |
| held/OmniBench-191/MetalEngine/sampledServerMB | 1 | 1528.089 | — |
| held/OmniBench-191/MetalEngine/startupWarmMS | 1 | 624.665 | — |
| held/OmniBench-191/MetalEngine/teardownMS | 1 | 13.565 | — |
| held/OmniBench-191/MetalEngine/wallMS | 1 | 887.693 | — |
| held/OmniBench-191/Ollama/cpuMJ | 1 | 1909.000 | — |
| held/OmniBench-191/Ollama/dramMJ | 1 | 1963.000 | — |
| held/OmniBench-191/Ollama/energyMJ | 1 | 42762.036 | — |
| held/OmniBench-191/Ollama/footprintMB | 1 | 4359.032 | — |
| held/OmniBench-191/Ollama/gpuMJ | 1 | 38890.036 | — |
| held/OmniBench-191/Ollama/p95MB | 1 | 4358.196 | — |
| held/OmniBench-191/Ollama/rssMB | 1 | 2455.912 | — |
| held/OmniBench-191/Ollama/sampledServerMB | 1 | 4375.466 | — |
| held/OmniBench-191/Ollama/startupWarmMS | 1 | 739.804 | — |
| held/OmniBench-191/Ollama/teardownMS | 1 | 12.407 | — |
| held/OmniBench-191/Ollama/wallMS | 1 | 2196.661 | — |
| held/OmniBench-286/MLX-VLM/cpuMJ | 1 | 937.000 | — |
| held/OmniBench-286/MLX-VLM/dramMJ | 1 | 1959.000 | — |
| held/OmniBench-286/MLX-VLM/energyMJ | 1 | 13791.095 | — |
| held/OmniBench-286/MLX-VLM/footprintMB | 1 | 4780.854 | — |
| held/OmniBench-286/MLX-VLM/gpuMJ | 1 | 10895.095 | — |
| held/OmniBench-286/MLX-VLM/p95MB | 1 | 4780.854 | — |
| held/OmniBench-286/MLX-VLM/rssMB | 1 | 2755.985 | — |
| held/OmniBench-286/MLX-VLM/sampledServerMB | 1 | 4790.521 | — |
| held/OmniBench-286/MLX-VLM/startupWarmMS | 1 | 1257.328 | — |
| held/OmniBench-286/MLX-VLM/successfulWallMS | 1 | 780.195 | — |
| held/OmniBench-286/MLX-VLM/teardownMS | 1 | 63.939 | — |
| held/OmniBench-286/MLX-VLM/wallMS | 1 | 780.195 | — |
| held/OmniBench-286/MetalEngine/cpuMJ | 1 | 1434.000 | — |
| held/OmniBench-286/MetalEngine/dramMJ | 1 | 995.000 | — |
| held/OmniBench-286/MetalEngine/energyMJ | 1 | 12117.231 | — |
| held/OmniBench-286/MetalEngine/footprintMB | 1 | 1441.434 | — |
| held/OmniBench-286/MetalEngine/gpuMJ | 1 | 9688.231 | — |
| held/OmniBench-286/MetalEngine/p95MB | 1 | 1432.324 | — |
| held/OmniBench-286/MetalEngine/rssMB | 1 | 1366.458 | — |
| held/OmniBench-286/MetalEngine/sampledServerMB | 1 | 1432.324 | — |
| held/OmniBench-286/MetalEngine/startupWarmMS | 1 | 619.502 | — |
| held/OmniBench-286/MetalEngine/successfulWallMS | 1 | 636.632 | — |
| held/OmniBench-286/MetalEngine/teardownMS | 1 | 13.626 | — |
| held/OmniBench-286/MetalEngine/wallMS | 1 | 636.632 | — |
| held/OmniBench-286/Ollama/cpuMJ | 1 | 1397.000 | — |
| held/OmniBench-286/Ollama/dramMJ | 1 | 1436.000 | — |
| held/OmniBench-286/Ollama/energyMJ | 1 | 32290.786 | — |
| held/OmniBench-286/Ollama/footprintMB | 1 | 4221.701 | — |
| held/OmniBench-286/Ollama/gpuMJ | 1 | 29457.786 | — |
| held/OmniBench-286/Ollama/p95MB | 1 | 4221.701 | — |
| held/OmniBench-286/Ollama/rssMB | 1 | 2423.636 | — |
| held/OmniBench-286/Ollama/sampledServerMB | 1 | 4237.611 | — |
| held/OmniBench-286/Ollama/startupWarmMS | 1 | 729.856 | — |
| held/OmniBench-286/Ollama/successfulWallMS | 1 | 1684.891 | — |
| held/OmniBench-286/Ollama/teardownMS | 1 | 10.585 | — |
| held/OmniBench-286/Ollama/wallMS | 1 | 1684.891 | — |
| held/OmniBench-96/MLX-VLM/cpuMJ | 1 | 1122.000 | — |
| held/OmniBench-96/MLX-VLM/dramMJ | 1 | 2596.000 | — |
| held/OmniBench-96/MLX-VLM/energyMJ | 1 | 17428.370 | — |
| held/OmniBench-96/MLX-VLM/footprintMB | 1 | 4924.624 | — |
| held/OmniBench-96/MLX-VLM/gpuMJ | 1 | 13710.370 | — |
| held/OmniBench-96/MLX-VLM/p95MB | 1 | 4924.624 | — |
| held/OmniBench-96/MLX-VLM/rssMB | 1 | 2779.283 | — |
| held/OmniBench-96/MLX-VLM/sampledServerMB | 1 | 4934.209 | — |
| held/OmniBench-96/MLX-VLM/startupWarmMS | 1 | 1264.039 | — |
| held/OmniBench-96/MLX-VLM/successfulWallMS | 1 | 987.945 | — |
| held/OmniBench-96/MLX-VLM/teardownMS | 1 | 63.581 | — |
| held/OmniBench-96/MLX-VLM/wallMS | 1 | 987.945 | — |
| held/OmniBench-96/MetalEngine/cpuMJ | 1 | 1631.000 | — |
| held/OmniBench-96/MetalEngine/dramMJ | 1 | 1274.000 | — |
| held/OmniBench-96/MetalEngine/energyMJ | 1 | 16004.271 | — |
| held/OmniBench-96/MetalEngine/footprintMB | 1 | 1512.606 | — |
| held/OmniBench-96/MetalEngine/gpuMJ | 1 | 13099.271 | — |
| held/OmniBench-96/MetalEngine/p95MB | 1 | 1500.875 | — |
| held/OmniBench-96/MetalEngine/rssMB | 1 | 1411.383 | — |
| held/OmniBench-96/MetalEngine/sampledServerMB | 1 | 1500.875 | — |
| held/OmniBench-96/MetalEngine/startupWarmMS | 1 | 626.184 | — |
| held/OmniBench-96/MetalEngine/successfulWallMS | 1 | 847.522 | — |
| held/OmniBench-96/MetalEngine/teardownMS | 1 | 12.142 | — |
| held/OmniBench-96/MetalEngine/wallMS | 1 | 847.522 | — |
| held/OmniBench-96/Ollama/cpuMJ | 1 | 1720.000 | — |
| held/OmniBench-96/Ollama/dramMJ | 1 | 1906.000 | — |
| held/OmniBench-96/Ollama/energyMJ | 1 | 37021.665 | — |
| held/OmniBench-96/Ollama/footprintMB | 1 | 4241.493 | — |
| held/OmniBench-96/Ollama/gpuMJ | 1 | 33395.665 | — |
| held/OmniBench-96/Ollama/p95MB | 1 | 4240.674 | — |
| held/OmniBench-96/Ollama/rssMB | 1 | 2455.405 | — |
| held/OmniBench-96/Ollama/sampledServerMB | 1 | 4257.517 | — |
| held/OmniBench-96/Ollama/startupWarmMS | 1 | 727.932 | — |
| held/OmniBench-96/Ollama/successfulWallMS | 1 | 2163.606 | — |
| held/OmniBench-96/Ollama/teardownMS | 1 | 12.155 | — |
| held/OmniBench-96/Ollama/wallMS | 1 | 2163.606 | — |
| held/RULER-16384-niah_multikey_1-1/MLX-VLM/cpuMJ | 1 | 4913.000 | — |
| held/RULER-16384-niah_multikey_1-1/MLX-VLM/dramMJ | 1 | 19794.000 | — |
| held/RULER-16384-niah_multikey_1-1/MLX-VLM/energyMJ | 1 | 130810.626 | — |
| held/RULER-16384-niah_multikey_1-1/MLX-VLM/firstMS | 1 | 7151.664 | — |
| held/RULER-16384-niah_multikey_1-1/MLX-VLM/footprintMB | 1 | 4446.113 | — |
| held/RULER-16384-niah_multikey_1-1/MLX-VLM/gpuMJ | 1 | 106103.626 | — |
| held/RULER-16384-niah_multikey_1-1/MLX-VLM/p95MB | 1 | 4339.141 | — |
| held/RULER-16384-niah_multikey_1-1/MLX-VLM/rssMB | 1 | 2696.954 | — |
| held/RULER-16384-niah_multikey_1-1/MLX-VLM/sampledServerMB | 1 | 4455.747 | — |
| held/RULER-16384-niah_multikey_1-1/MLX-VLM/startupWarmMS | 1 | 1251.768 | — |
| held/RULER-16384-niah_multikey_1-1/MLX-VLM/successfulWallMS | 1 | 7193.024 | — |
| held/RULER-16384-niah_multikey_1-1/MLX-VLM/teardownMS | 1 | 68.763 | — |
| held/RULER-16384-niah_multikey_1-1/MLX-VLM/wallMS | 1 | 7193.024 | — |
| held/RULER-16384-niah_multikey_1-1/MetalEngine/cpuMJ | 1 | 2085.000 | — |
| held/RULER-16384-niah_multikey_1-1/MetalEngine/dramMJ | 1 | 6530.000 | — |
| held/RULER-16384-niah_multikey_1-1/MetalEngine/energyMJ | 1 | 105962.246 | — |
| held/RULER-16384-niah_multikey_1-1/MetalEngine/firstMS | 1 | 5643.713 | — |
| held/RULER-16384-niah_multikey_1-1/MetalEngine/footprintMB | 1 | 1625.180 | — |
| held/RULER-16384-niah_multikey_1-1/MetalEngine/gpuMJ | 1 | 97347.246 | — |
| held/RULER-16384-niah_multikey_1-1/MetalEngine/p95MB | 1 | 1625.164 | — |
| held/RULER-16384-niah_multikey_1-1/MetalEngine/rssMB | 1 | 1282.605 | — |
| held/RULER-16384-niah_multikey_1-1/MetalEngine/sampledServerMB | 1 | 1625.180 | — |
| held/RULER-16384-niah_multikey_1-1/MetalEngine/startupWarmMS | 1 | 1732.068 | — |
| held/RULER-16384-niah_multikey_1-1/MetalEngine/successfulWallMS | 1 | 5671.986 | — |
| held/RULER-16384-niah_multikey_1-1/MetalEngine/teardownMS | 1 | 14.561 | — |
| held/RULER-16384-niah_multikey_1-1/MetalEngine/wallMS | 1 | 5671.986 | — |
| held/RULER-16384-niah_multikey_1-1/Ollama/cpuMJ | 1 | 8123.000 | — |
| held/RULER-16384-niah_multikey_1-1/Ollama/dramMJ | 1 | 10771.000 | — |
| held/RULER-16384-niah_multikey_1-1/Ollama/energyMJ | 1 | 257300.207 | — |
| held/RULER-16384-niah_multikey_1-1/Ollama/firstMS | 1 | 14724.095 | — |
| held/RULER-16384-niah_multikey_1-1/Ollama/footprintMB | 1 | 3787.918 | — |
| held/RULER-16384-niah_multikey_1-1/Ollama/gpuMJ | 1 | 238406.207 | — |
| held/RULER-16384-niah_multikey_1-1/Ollama/p95MB | 1 | 3739.913 | — |
| held/RULER-16384-niah_multikey_1-1/Ollama/rssMB | 1 | 2375.614 | — |
| held/RULER-16384-niah_multikey_1-1/Ollama/sampledServerMB | 1 | 3800.076 | — |
| held/RULER-16384-niah_multikey_1-1/Ollama/startupWarmMS | 1 | 727.186 | — |
| held/RULER-16384-niah_multikey_1-1/Ollama/successfulWallMS | 1 | 14771.744 | — |
| held/RULER-16384-niah_multikey_1-1/Ollama/teardownMS | 1 | 14.251 | — |
| held/RULER-16384-niah_multikey_1-1/Ollama/wallMS | 1 | 14771.744 | — |
| held/RULER-16384-niah_multivalue-1/MLX-VLM/cpuMJ | 1 | 5307.000 | — |
| held/RULER-16384-niah_multivalue-1/MLX-VLM/dramMJ | 1 | 20532.000 | — |
| held/RULER-16384-niah_multivalue-1/MLX-VLM/energyMJ | 1 | 133184.938 | — |
| held/RULER-16384-niah_multivalue-1/MLX-VLM/firstMS | 1 | 7158.339 | — |
| held/RULER-16384-niah_multivalue-1/MLX-VLM/footprintMB | 1 | 4474.195 | — |
| held/RULER-16384-niah_multivalue-1/MLX-VLM/gpuMJ | 1 | 107345.938 | — |
| held/RULER-16384-niah_multivalue-1/MLX-VLM/p95MB | 1 | 4364.455 | — |
| held/RULER-16384-niah_multivalue-1/MLX-VLM/rssMB | 1 | 2700.083 | — |
| held/RULER-16384-niah_multivalue-1/MLX-VLM/sampledServerMB | 1 | 4483.829 | — |
| held/RULER-16384-niah_multivalue-1/MLX-VLM/startupWarmMS | 1 | 1291.589 | — |
| held/RULER-16384-niah_multivalue-1/MLX-VLM/teardownMS | 1 | 67.455 | — |
| held/RULER-16384-niah_multivalue-1/MLX-VLM/wallMS | 1 | 7329.247 | — |
| held/RULER-16384-niah_multivalue-1/MetalEngine/cpuMJ | 1 | 3120.000 | — |
| held/RULER-16384-niah_multivalue-1/MetalEngine/dramMJ | 1 | 7254.000 | — |
| held/RULER-16384-niah_multivalue-1/MetalEngine/energyMJ | 1 | 108808.483 | — |
| held/RULER-16384-niah_multivalue-1/MetalEngine/firstMS | 1 | 5678.370 | — |
| held/RULER-16384-niah_multivalue-1/MetalEngine/footprintMB | 1 | 1625.180 | — |
| held/RULER-16384-niah_multivalue-1/MetalEngine/gpuMJ | 1 | 98434.483 | — |
| held/RULER-16384-niah_multivalue-1/MetalEngine/p95MB | 1 | 1625.164 | — |
| held/RULER-16384-niah_multivalue-1/MetalEngine/rssMB | 1 | 1282.703 | — |
| held/RULER-16384-niah_multivalue-1/MetalEngine/sampledServerMB | 1 | 1625.180 | — |
| held/RULER-16384-niah_multivalue-1/MetalEngine/startupWarmMS | 1 | 1721.515 | — |
| held/RULER-16384-niah_multivalue-1/MetalEngine/successfulWallMS | 1 | 5847.336 | — |
| held/RULER-16384-niah_multivalue-1/MetalEngine/teardownMS | 1 | 15.053 | — |
| held/RULER-16384-niah_multivalue-1/MetalEngine/wallMS | 1 | 5847.336 | — |
| held/RULER-16384-niah_multivalue-1/Ollama/cpuMJ | 1 | 7709.000 | — |
| held/RULER-16384-niah_multivalue-1/Ollama/dramMJ | 1 | 11859.000 | — |
| held/RULER-16384-niah_multivalue-1/Ollama/energyMJ | 1 | 261720.079 | — |
| held/RULER-16384-niah_multivalue-1/Ollama/firstMS | 1 | 14718.386 | — |
| held/RULER-16384-niah_multivalue-1/Ollama/footprintMB | 1 | 3773.943 | — |
| held/RULER-16384-niah_multivalue-1/Ollama/gpuMJ | 1 | 242152.079 | — |
| held/RULER-16384-niah_multivalue-1/Ollama/p95MB | 1 | 3731.934 | — |
| held/RULER-16384-niah_multivalue-1/Ollama/rssMB | 1 | 2367.111 | — |
| held/RULER-16384-niah_multivalue-1/Ollama/sampledServerMB | 1 | 3786.772 | — |
| held/RULER-16384-niah_multivalue-1/Ollama/startupWarmMS | 1 | 720.682 | — |
| held/RULER-16384-niah_multivalue-1/Ollama/teardownMS | 1 | 10.983 | — |
| held/RULER-16384-niah_multivalue-1/Ollama/wallMS | 1 | 14894.405 | — |
| held/RULER-16384-vt-1/MLX-VLM/cpuMJ | 1 | 5208.000 | — |
| held/RULER-16384-vt-1/MLX-VLM/dramMJ | 1 | 19800.000 | — |
| held/RULER-16384-vt-1/MLX-VLM/energyMJ | 1 | 131098.339 | — |
| held/RULER-16384-vt-1/MLX-VLM/firstMS | 1 | 7169.406 | — |
| held/RULER-16384-vt-1/MLX-VLM/footprintMB | 1 | 4504.849 | — |
| held/RULER-16384-vt-1/MLX-VLM/gpuMJ | 1 | 106090.339 | — |
| held/RULER-16384-vt-1/MLX-VLM/p95MB | 1 | 4401.433 | — |
| held/RULER-16384-vt-1/MLX-VLM/rssMB | 1 | 2698.002 | — |
| held/RULER-16384-vt-1/MLX-VLM/sampledServerMB | 1 | 4514.565 | — |
| held/RULER-16384-vt-1/MLX-VLM/startupWarmMS | 1 | 1260.713 | — |
| held/RULER-16384-vt-1/MLX-VLM/teardownMS | 1 | 70.160 | — |
| held/RULER-16384-vt-1/MLX-VLM/wallMS | 1 | 7222.227 | — |
| held/RULER-16384-vt-1/MetalEngine/cpuMJ | 1 | 10941.000 | — |
| held/RULER-16384-vt-1/MetalEngine/dramMJ | 1 | 6650.000 | — |
| held/RULER-16384-vt-1/MetalEngine/energyMJ | 1 | 115119.001 | — |
| held/RULER-16384-vt-1/MetalEngine/firstMS | 1 | 5541.485 | — |
| held/RULER-16384-vt-1/MetalEngine/footprintMB | 1 | 1625.147 | — |
| held/RULER-16384-vt-1/MetalEngine/gpuMJ | 1 | 97528.001 | — |
| held/RULER-16384-vt-1/MetalEngine/p95MB | 1 | 1622.870 | — |
| held/RULER-16384-vt-1/MetalEngine/rssMB | 1 | 1282.572 | — |
| held/RULER-16384-vt-1/MetalEngine/sampledServerMB | 1 | 1625.147 | — |
| held/RULER-16384-vt-1/MetalEngine/startupWarmMS | 1 | 1728.256 | — |
| held/RULER-16384-vt-1/MetalEngine/teardownMS | 1 | 14.576 | — |
| held/RULER-16384-vt-1/MetalEngine/wallMS | 1 | 5579.202 | — |
| held/RULER-16384-vt-1/Ollama/cpuMJ | 1 | 13664.000 | — |
| held/RULER-16384-vt-1/Ollama/dramMJ | 1 | 10920.000 | — |
| held/RULER-16384-vt-1/Ollama/energyMJ | 1 | 260539.632 | — |
| held/RULER-16384-vt-1/Ollama/firstMS | 1 | 14786.845 | — |
| held/RULER-16384-vt-1/Ollama/footprintMB | 1 | 3795.078 | — |
| held/RULER-16384-vt-1/Ollama/gpuMJ | 1 | 235955.632 | — |
| held/RULER-16384-vt-1/Ollama/p95MB | 1 | 3770.027 | — |
| held/RULER-16384-vt-1/Ollama/rssMB | 1 | 2382.070 | — |
| held/RULER-16384-vt-1/Ollama/sampledServerMB | 1 | 3807.383 | — |
| held/RULER-16384-vt-1/Ollama/startupWarmMS | 1 | 718.895 | — |
| held/RULER-16384-vt-1/Ollama/teardownMS | 1 | 11.986 | — |
| held/RULER-16384-vt-1/Ollama/wallMS | 1 | 14847.148 | — |
| held/RULER-32768-niah_multikey_1-1/MLX-VLM/cpuMJ | 1 | 11656.000 | — |
| held/RULER-32768-niah_multikey_1-1/MLX-VLM/dramMJ | 1 | 43029.000 | — |
| held/RULER-32768-niah_multikey_1-1/MLX-VLM/energyMJ | 1 | 291813.000 | — |
| held/RULER-32768-niah_multikey_1-1/MLX-VLM/firstMS | 1 | 15736.796 | — |
| held/RULER-32768-niah_multikey_1-1/MLX-VLM/footprintMB | 1 | 4999.924 | — |
| held/RULER-32768-niah_multikey_1-1/MLX-VLM/gpuMJ | 1 | 237128.000 | — |
| held/RULER-32768-niah_multikey_1-1/MLX-VLM/p95MB | 1 | 4688.104 | — |
| held/RULER-32768-niah_multikey_1-1/MLX-VLM/rssMB | 1 | 2700.001 | — |
| held/RULER-32768-niah_multikey_1-1/MLX-VLM/sampledServerMB | 1 | 5009.509 | — |
| held/RULER-32768-niah_multikey_1-1/MLX-VLM/startupWarmMS | 1 | 1273.665 | — |
| held/RULER-32768-niah_multikey_1-1/MLX-VLM/successfulWallMS | 1 | 15780.972 | — |
| held/RULER-32768-niah_multikey_1-1/MLX-VLM/teardownMS | 1 | 70.283 | — |
| held/RULER-32768-niah_multikey_1-1/MLX-VLM/wallMS | 1 | 15780.972 | — |
| held/RULER-32768-niah_multikey_1-1/MetalEngine/cpuMJ | 1 | 6662.000 | — |
| held/RULER-32768-niah_multikey_1-1/MetalEngine/dramMJ | 1 | 15703.000 | — |
| held/RULER-32768-niah_multikey_1-1/MetalEngine/energyMJ | 1 | 251903.995 | — |
| held/RULER-32768-niah_multikey_1-1/MetalEngine/firstMS | 1 | 14454.219 | — |
| held/RULER-32768-niah_multikey_1-1/MetalEngine/footprintMB | 1 | 1626.786 | — |
| held/RULER-32768-niah_multikey_1-1/MetalEngine/gpuMJ | 1 | 229538.995 | — |
| held/RULER-32768-niah_multikey_1-1/MetalEngine/p95MB | 1 | 1626.589 | — |
| held/RULER-32768-niah_multikey_1-1/MetalEngine/rssMB | 1 | 1284.260 | — |
| held/RULER-32768-niah_multikey_1-1/MetalEngine/sampledServerMB | 1 | 1626.786 | — |
| held/RULER-32768-niah_multikey_1-1/MetalEngine/startupWarmMS | 1 | 1770.383 | — |
| held/RULER-32768-niah_multikey_1-1/MetalEngine/successfulWallMS | 1 | 14485.165 | — |
| held/RULER-32768-niah_multikey_1-1/MetalEngine/teardownMS | 1 | 14.745 | — |
| held/RULER-32768-niah_multikey_1-1/MetalEngine/wallMS | 1 | 14485.165 | — |
| held/RULER-32768-niah_multikey_1-1/Ollama/cpuMJ | 1 | 22138.000 | — |
| held/RULER-32768-niah_multikey_1-1/Ollama/dramMJ | 1 | 25805.000 | — |
| held/RULER-32768-niah_multikey_1-1/Ollama/energyMJ | 1 | 606967.657 | — |
| held/RULER-32768-niah_multikey_1-1/Ollama/firstMS | 1 | 33707.562 | — |
| held/RULER-32768-niah_multikey_1-1/Ollama/footprintMB | 1 | 4088.761 | — |
| held/RULER-32768-niah_multikey_1-1/Ollama/gpuMJ | 1 | 559024.657 | — |
| held/RULER-32768-niah_multikey_1-1/Ollama/p95MB | 1 | 3994.963 | — |
| held/RULER-32768-niah_multikey_1-1/Ollama/rssMB | 1 | 2373.288 | — |
| held/RULER-32768-niah_multikey_1-1/Ollama/sampledServerMB | 1 | 4101.885 | — |
| held/RULER-32768-niah_multikey_1-1/Ollama/startupWarmMS | 1 | 747.447 | — |
| held/RULER-32768-niah_multikey_1-1/Ollama/successfulWallMS | 1 | 33759.924 | — |
| held/RULER-32768-niah_multikey_1-1/Ollama/teardownMS | 1 | 12.454 | — |
| held/RULER-32768-niah_multikey_1-1/Ollama/wallMS | 1 | 33759.924 | — |
| held/RULER-32768-niah_multivalue-1/MLX-VLM/cpuMJ | 1 | 11976.000 | — |
| held/RULER-32768-niah_multivalue-1/MLX-VLM/dramMJ | 1 | 42844.000 | — |
| held/RULER-32768-niah_multivalue-1/MLX-VLM/energyMJ | 1 | 293235.101 | — |
| held/RULER-32768-niah_multivalue-1/MLX-VLM/firstMS | 1 | 15582.406 | — |
| held/RULER-32768-niah_multivalue-1/MLX-VLM/footprintMB | 1 | 5001.743 | — |
| held/RULER-32768-niah_multivalue-1/MLX-VLM/gpuMJ | 1 | 238415.101 | — |
| held/RULER-32768-niah_multivalue-1/MLX-VLM/p95MB | 1 | 4688.547 | — |
| held/RULER-32768-niah_multivalue-1/MLX-VLM/rssMB | 1 | 2685.092 | — |
| held/RULER-32768-niah_multivalue-1/MLX-VLM/sampledServerMB | 1 | 5011.443 | — |
| held/RULER-32768-niah_multivalue-1/MLX-VLM/startupWarmMS | 1 | 1283.762 | — |
| held/RULER-32768-niah_multivalue-1/MLX-VLM/successfulWallMS | 1 | 15847.748 | — |
| held/RULER-32768-niah_multivalue-1/MLX-VLM/teardownMS | 1 | 69.576 | — |
| held/RULER-32768-niah_multivalue-1/MLX-VLM/wallMS | 1 | 15847.748 | — |
| held/RULER-32768-niah_multivalue-1/MetalEngine/cpuMJ | 1 | 6366.000 | — |
| held/RULER-32768-niah_multivalue-1/MetalEngine/dramMJ | 1 | 15548.000 | — |
| held/RULER-32768-niah_multivalue-1/MetalEngine/energyMJ | 1 | 266750.696 | — |
| held/RULER-32768-niah_multivalue-1/MetalEngine/firstMS | 1 | 14001.528 | — |
| held/RULER-32768-niah_multivalue-1/MetalEngine/footprintMB | 1 | 1626.802 | — |
| held/RULER-32768-niah_multivalue-1/MetalEngine/gpuMJ | 1 | 244836.696 | — |
| held/RULER-32768-niah_multivalue-1/MetalEngine/p95MB | 1 | 1626.720 | — |
| held/RULER-32768-niah_multivalue-1/MetalEngine/rssMB | 1 | 1284.309 | — |
| held/RULER-32768-niah_multivalue-1/MetalEngine/sampledServerMB | 1 | 1626.802 | — |
| held/RULER-32768-niah_multivalue-1/MetalEngine/startupWarmMS | 1 | 1723.895 | — |
| held/RULER-32768-niah_multivalue-1/MetalEngine/successfulWallMS | 1 | 14186.943 | — |
| held/RULER-32768-niah_multivalue-1/MetalEngine/teardownMS | 1 | 14.678 | — |
| held/RULER-32768-niah_multivalue-1/MetalEngine/wallMS | 1 | 14186.943 | — |
| held/RULER-32768-niah_multivalue-1/Ollama/cpuMJ | 1 | 18859.000 | — |
| held/RULER-32768-niah_multivalue-1/Ollama/dramMJ | 1 | 27062.000 | — |
| held/RULER-32768-niah_multivalue-1/Ollama/energyMJ | 1 | 608413.733 | — |
| held/RULER-32768-niah_multivalue-1/Ollama/firstMS | 1 | 33731.652 | — |
| held/RULER-32768-niah_multivalue-1/Ollama/footprintMB | 1 | 4067.331 | — |
| held/RULER-32768-niah_multivalue-1/Ollama/gpuMJ | 1 | 562492.733 | — |
| held/RULER-32768-niah_multivalue-1/Ollama/p95MB | 1 | 3972.664 | — |
| held/RULER-32768-niah_multivalue-1/Ollama/rssMB | 1 | 2378.891 | — |
| held/RULER-32768-niah_multivalue-1/Ollama/sampledServerMB | 1 | 4079.996 | — |
| held/RULER-32768-niah_multivalue-1/Ollama/startupWarmMS | 1 | 740.997 | — |
| held/RULER-32768-niah_multivalue-1/Ollama/successfulWallMS | 1 | 33999.197 | — |
| held/RULER-32768-niah_multivalue-1/Ollama/teardownMS | 1 | 12.603 | — |
| held/RULER-32768-niah_multivalue-1/Ollama/wallMS | 1 | 33999.197 | — |
| held/RULER-32768-vt-1/MLX-VLM/cpuMJ | 1 | 11699.000 | — |
| held/RULER-32768-vt-1/MLX-VLM/dramMJ | 1 | 43220.000 | — |
| held/RULER-32768-vt-1/MLX-VLM/energyMJ | 1 | 292188.165 | — |
| held/RULER-32768-vt-1/MLX-VLM/firstMS | 1 | 15839.162 | — |
| held/RULER-32768-vt-1/MLX-VLM/footprintMB | 1 | 4778.462 | — |
| held/RULER-32768-vt-1/MLX-VLM/gpuMJ | 1 | 237269.165 | — |
| held/RULER-32768-vt-1/MLX-VLM/p95MB | 1 | 4615.965 | — |
| held/RULER-32768-vt-1/MLX-VLM/rssMB | 1 | 2700.247 | — |
| held/RULER-32768-vt-1/MLX-VLM/sampledServerMB | 1 | 4788.080 | — |
| held/RULER-32768-vt-1/MLX-VLM/startupWarmMS | 1 | 1264.963 | — |
| held/RULER-32768-vt-1/MLX-VLM/teardownMS | 1 | 66.247 | — |
| held/RULER-32768-vt-1/MLX-VLM/wallMS | 1 | 15883.370 | — |
| held/RULER-32768-vt-1/MetalEngine/cpuMJ | 1 | 5545.000 | — |
| held/RULER-32768-vt-1/MetalEngine/dramMJ | 1 | 14446.000 | — |
| held/RULER-32768-vt-1/MetalEngine/energyMJ | 1 | 265772.795 | — |
| held/RULER-32768-vt-1/MetalEngine/firstMS | 1 | 13839.977 | — |
| held/RULER-32768-vt-1/MetalEngine/footprintMB | 1 | 1626.917 | — |
| held/RULER-32768-vt-1/MetalEngine/gpuMJ | 1 | 245781.795 | — |
| held/RULER-32768-vt-1/MetalEngine/p95MB | 1 | 1626.835 | — |
| held/RULER-32768-vt-1/MetalEngine/rssMB | 1 | 1284.391 | — |
| held/RULER-32768-vt-1/MetalEngine/sampledServerMB | 1 | 1626.917 | — |
| held/RULER-32768-vt-1/MetalEngine/startupWarmMS | 1 | 1735.420 | — |
| held/RULER-32768-vt-1/MetalEngine/teardownMS | 1 | 14.124 | — |
| held/RULER-32768-vt-1/MetalEngine/wallMS | 1 | 13870.665 | — |
| held/RULER-32768-vt-1/Ollama/cpuMJ | 1 | 18552.000 | — |
| held/RULER-32768-vt-1/Ollama/dramMJ | 1 | 27817.000 | — |
| held/RULER-32768-vt-1/Ollama/energyMJ | 1 | 609332.202 | — |
| held/RULER-32768-vt-1/Ollama/firstMS | 1 | 34252.349 | — |
| held/RULER-32768-vt-1/Ollama/footprintMB | 1 | 4064.578 | — |
| held/RULER-32768-vt-1/Ollama/gpuMJ | 1 | 562963.202 | — |
| held/RULER-32768-vt-1/Ollama/p95MB | 1 | 3988.917 | — |
| held/RULER-32768-vt-1/Ollama/rssMB | 1 | 2373.845 | — |
| held/RULER-32768-vt-1/Ollama/sampledServerMB | 1 | 4077.686 | — |
| held/RULER-32768-vt-1/Ollama/startupWarmMS | 1 | 833.613 | — |
| held/RULER-32768-vt-1/Ollama/teardownMS | 1 | 12.694 | — |
| held/RULER-32768-vt-1/Ollama/wallMS | 1 | 34305.467 | — |
| held/RULER-4096-niah_multikey_1-1/MLX-VLM/cpuMJ | 1 | 1246.000 | — |
| held/RULER-4096-niah_multikey_1-1/MLX-VLM/dramMJ | 1 | 4773.000 | — |
| held/RULER-4096-niah_multikey_1-1/MLX-VLM/energyMJ | 1 | 29502.968 | — |
| held/RULER-4096-niah_multikey_1-1/MLX-VLM/firstMS | 1 | 1616.274 | — |
| held/RULER-4096-niah_multikey_1-1/MLX-VLM/footprintMB | 1 | 4141.141 | — |
| held/RULER-4096-niah_multikey_1-1/MLX-VLM/gpuMJ | 1 | 23483.968 | — |
| held/RULER-4096-niah_multikey_1-1/MLX-VLM/p95MB | 1 | 4133.768 | — |
| held/RULER-4096-niah_multikey_1-1/MLX-VLM/rssMB | 1 | 2690.679 | — |
| held/RULER-4096-niah_multikey_1-1/MLX-VLM/sampledServerMB | 1 | 4150.791 | — |
| held/RULER-4096-niah_multikey_1-1/MLX-VLM/startupWarmMS | 1 | 1256.631 | — |
| held/RULER-4096-niah_multikey_1-1/MLX-VLM/successfulWallMS | 1 | 1652.328 | — |
| held/RULER-4096-niah_multikey_1-1/MLX-VLM/teardownMS | 1 | 69.130 | — |
| held/RULER-4096-niah_multikey_1-1/MLX-VLM/wallMS | 1 | 1652.328 | — |
| held/RULER-4096-niah_multikey_1-1/MetalEngine/cpuMJ | 1 | 502.000 | — |
| held/RULER-4096-niah_multikey_1-1/MetalEngine/dramMJ | 1 | 1500.000 | — |
| held/RULER-4096-niah_multikey_1-1/MetalEngine/energyMJ | 1 | 22208.469 | — |
| held/RULER-4096-niah_multikey_1-1/MetalEngine/firstMS | 1 | 1116.057 | — |
| held/RULER-4096-niah_multikey_1-1/MetalEngine/footprintMB | 1 | 1624.000 | — |
| held/RULER-4096-niah_multikey_1-1/MetalEngine/gpuMJ | 1 | 20206.469 | — |
| held/RULER-4096-niah_multikey_1-1/MetalEngine/p95MB | 1 | 1620.609 | — |
| held/RULER-4096-niah_multikey_1-1/MetalEngine/rssMB | 1 | 1282.327 | — |
| held/RULER-4096-niah_multikey_1-1/MetalEngine/sampledServerMB | 1 | 1620.609 | — |
| held/RULER-4096-niah_multikey_1-1/MetalEngine/startupWarmMS | 1 | 1737.512 | — |
| held/RULER-4096-niah_multikey_1-1/MetalEngine/successfulWallMS | 1 | 1142.205 | — |
| held/RULER-4096-niah_multikey_1-1/MetalEngine/teardownMS | 1 | 14.052 | — |
| held/RULER-4096-niah_multikey_1-1/MetalEngine/wallMS | 1 | 1142.205 | — |
| held/RULER-4096-niah_multikey_1-1/Ollama/cpuMJ | 1 | 1515.000 | — |
| held/RULER-4096-niah_multikey_1-1/Ollama/dramMJ | 1 | 2563.000 | — |
| held/RULER-4096-niah_multikey_1-1/Ollama/energyMJ | 1 | 54952.816 | — |
| held/RULER-4096-niah_multikey_1-1/Ollama/firstMS | 1 | 3184.174 | — |
| held/RULER-4096-niah_multikey_1-1/Ollama/footprintMB | 1 | 3547.991 | — |
| held/RULER-4096-niah_multikey_1-1/Ollama/gpuMJ | 1 | 50874.816 | — |
| held/RULER-4096-niah_multikey_1-1/Ollama/p95MB | 1 | 3547.974 | — |
| held/RULER-4096-niah_multikey_1-1/Ollama/rssMB | 1 | 2375.877 | — |
| held/RULER-4096-niah_multikey_1-1/Ollama/sampledServerMB | 1 | 3560.476 | — |
| held/RULER-4096-niah_multikey_1-1/Ollama/startupWarmMS | 1 | 740.824 | — |
| held/RULER-4096-niah_multikey_1-1/Ollama/successfulWallMS | 1 | 3227.633 | — |
| held/RULER-4096-niah_multikey_1-1/Ollama/teardownMS | 1 | 11.988 | — |
| held/RULER-4096-niah_multikey_1-1/Ollama/wallMS | 1 | 3227.633 | — |
| held/RULER-4096-niah_multivalue-1/MLX-VLM/cpuMJ | 1 | 2150.000 | — |
| held/RULER-4096-niah_multivalue-1/MLX-VLM/dramMJ | 1 | 5667.000 | — |
| held/RULER-4096-niah_multivalue-1/MLX-VLM/energyMJ | 1 | 33067.519 | — |
| held/RULER-4096-niah_multivalue-1/MLX-VLM/firstMS | 1 | 1638.089 | — |
| held/RULER-4096-niah_multivalue-1/MLX-VLM/footprintMB | 1 | 4174.056 | — |
| held/RULER-4096-niah_multivalue-1/MLX-VLM/gpuMJ | 1 | 25250.519 | — |
| held/RULER-4096-niah_multivalue-1/MLX-VLM/p95MB | 1 | 4166.618 | — |
| held/RULER-4096-niah_multivalue-1/MLX-VLM/rssMB | 1 | 2689.647 | — |
| held/RULER-4096-niah_multivalue-1/MLX-VLM/sampledServerMB | 1 | 4183.674 | — |
| held/RULER-4096-niah_multivalue-1/MLX-VLM/startupWarmMS | 1 | 1262.456 | — |
| held/RULER-4096-niah_multivalue-1/MLX-VLM/successfulWallMS | 1 | 1854.548 | — |
| held/RULER-4096-niah_multivalue-1/MLX-VLM/teardownMS | 1 | 67.348 | — |
| held/RULER-4096-niah_multivalue-1/MLX-VLM/wallMS | 1 | 1854.548 | — |
| held/RULER-4096-niah_multivalue-1/MetalEngine/cpuMJ | 1 | 481.000 | — |
| held/RULER-4096-niah_multivalue-1/MetalEngine/dramMJ | 1 | 2086.000 | — |
| held/RULER-4096-niah_multivalue-1/MetalEngine/energyMJ | 1 | 24143.196 | — |
| held/RULER-4096-niah_multivalue-1/MetalEngine/firstMS | 1 | 1118.068 | — |
| held/RULER-4096-niah_multivalue-1/MetalEngine/footprintMB | 1 | 1621.379 | — |
| held/RULER-4096-niah_multivalue-1/MetalEngine/gpuMJ | 1 | 21576.196 | — |
| held/RULER-4096-niah_multivalue-1/MetalEngine/p95MB | 1 | 1620.297 | — |
| held/RULER-4096-niah_multivalue-1/MetalEngine/rssMB | 1 | 1282.048 | — |
| held/RULER-4096-niah_multivalue-1/MetalEngine/sampledServerMB | 1 | 1620.297 | — |
| held/RULER-4096-niah_multivalue-1/MetalEngine/startupWarmMS | 1 | 1726.593 | — |
| held/RULER-4096-niah_multivalue-1/MetalEngine/successfulWallMS | 1 | 1275.383 | — |
| held/RULER-4096-niah_multivalue-1/MetalEngine/teardownMS | 1 | 15.102 | — |
| held/RULER-4096-niah_multivalue-1/MetalEngine/wallMS | 1 | 1275.383 | — |
| held/RULER-4096-niah_multivalue-1/Ollama/cpuMJ | 1 | 2825.000 | — |
| held/RULER-4096-niah_multivalue-1/Ollama/dramMJ | 1 | 3498.000 | — |
| held/RULER-4096-niah_multivalue-1/Ollama/energyMJ | 1 | 64971.240 | — |
| held/RULER-4096-niah_multivalue-1/Ollama/firstMS | 1 | 3233.793 | — |
| held/RULER-4096-niah_multivalue-1/Ollama/footprintMB | 1 | 3571.862 | — |
| held/RULER-4096-niah_multivalue-1/Ollama/gpuMJ | 1 | 58648.240 | — |
| held/RULER-4096-niah_multivalue-1/Ollama/p95MB | 1 | 3571.862 | — |
| held/RULER-4096-niah_multivalue-1/Ollama/rssMB | 1 | 2373.927 | — |
| held/RULER-4096-niah_multivalue-1/Ollama/sampledServerMB | 1 | 3584.397 | — |
| held/RULER-4096-niah_multivalue-1/Ollama/startupWarmMS | 1 | 725.560 | — |
| held/RULER-4096-niah_multivalue-1/Ollama/successfulWallMS | 1 | 3452.951 | — |
| held/RULER-4096-niah_multivalue-1/Ollama/teardownMS | 1 | 14.927 | — |
| held/RULER-4096-niah_multivalue-1/Ollama/wallMS | 1 | 3452.951 | — |
| held/RULER-4096-vt-1/MLX-VLM/cpuMJ | 1 | 1252.000 | — |
| held/RULER-4096-vt-1/MLX-VLM/dramMJ | 1 | 4802.000 | — |
| held/RULER-4096-vt-1/MLX-VLM/energyMJ | 1 | 29957.836 | — |
| held/RULER-4096-vt-1/MLX-VLM/firstMS | 1 | 1635.011 | — |
| held/RULER-4096-vt-1/MLX-VLM/footprintMB | 1 | 4171.025 | — |
| held/RULER-4096-vt-1/MLX-VLM/gpuMJ | 1 | 23903.836 | — |
| held/RULER-4096-vt-1/MLX-VLM/p95MB | 1 | 4163.603 | — |
| held/RULER-4096-vt-1/MLX-VLM/rssMB | 1 | 2689.876 | — |
| held/RULER-4096-vt-1/MLX-VLM/sampledServerMB | 1 | 4180.594 | — |
| held/RULER-4096-vt-1/MLX-VLM/startupWarmMS | 1 | 1267.919 | — |
| held/RULER-4096-vt-1/MLX-VLM/teardownMS | 1 | 66.166 | — |
| held/RULER-4096-vt-1/MLX-VLM/wallMS | 1 | 1671.204 | — |
| held/RULER-4096-vt-1/MetalEngine/cpuMJ | 1 | 425.000 | — |
| held/RULER-4096-vt-1/MetalEngine/dramMJ | 1 | 1519.000 | — |
| held/RULER-4096-vt-1/MetalEngine/energyMJ | 1 | 22254.437 | — |
| held/RULER-4096-vt-1/MetalEngine/firstMS | 1 | 1117.858 | — |
| held/RULER-4096-vt-1/MetalEngine/footprintMB | 1 | 1623.623 | — |
| held/RULER-4096-vt-1/MetalEngine/gpuMJ | 1 | 20310.437 | — |
| held/RULER-4096-vt-1/MetalEngine/p95MB | 1 | 1620.232 | — |
| held/RULER-4096-vt-1/MetalEngine/rssMB | 1 | 1281.966 | — |
| held/RULER-4096-vt-1/MetalEngine/sampledServerMB | 1 | 1620.232 | — |
| held/RULER-4096-vt-1/MetalEngine/startupWarmMS | 1 | 1726.596 | — |
| held/RULER-4096-vt-1/MetalEngine/teardownMS | 1 | 14.449 | — |
| held/RULER-4096-vt-1/MetalEngine/wallMS | 1 | 1144.281 | — |
| held/RULER-4096-vt-1/Ollama/cpuMJ | 1 | 2489.000 | — |
| held/RULER-4096-vt-1/Ollama/dramMJ | 1 | 2708.000 | — |
| held/RULER-4096-vt-1/Ollama/energyMJ | 1 | 62924.829 | — |
| held/RULER-4096-vt-1/Ollama/firstMS | 1 | 3232.149 | — |
| held/RULER-4096-vt-1/Ollama/footprintMB | 1 | 3567.865 | — |
| held/RULER-4096-vt-1/Ollama/gpuMJ | 1 | 57727.829 | — |
| held/RULER-4096-vt-1/Ollama/p95MB | 1 | 3567.865 | — |
| held/RULER-4096-vt-1/Ollama/rssMB | 1 | 2384.871 | — |
| held/RULER-4096-vt-1/Ollama/sampledServerMB | 1 | 3580.350 | — |
| held/RULER-4096-vt-1/Ollama/startupWarmMS | 1 | 721.234 | — |
| held/RULER-4096-vt-1/Ollama/teardownMS | 1 | 11.136 | — |
| held/RULER-4096-vt-1/Ollama/wallMS | 1 | 3275.744 | — |
| http/continuous/four/burstTPS | 10 | 223.375 | — |
| http/continuous/four/client0/first_ms | 10 | 71.600 | — |
| http/continuous/four/client0/max_ms | 10 | 40.925 | — |
| http/continuous/four/client0/p95_ms | 10 | 18.620 | — |
| http/continuous/four/client0/total_ms | 10 | 1705.620 | — |
| http/continuous/four/client1/first_ms | 10 | 108.950 | — |
| http/continuous/four/client1/max_ms | 10 | 39.285 | — |
| http/continuous/four/client1/p95_ms | 10 | 18.635 | — |
| http/continuous/four/client1/total_ms | 10 | 1712.385 | — |
| http/continuous/four/client2/first_ms | 10 | 129.585 | — |
| http/continuous/four/client2/max_ms | 10 | 31.780 | — |
| http/continuous/four/client2/p95_ms | 10 | 18.620 | — |
| http/continuous/four/client2/total_ms | 10 | 1718.370 | — |
| http/continuous/four/client3/first_ms | 10 | 39.660 | — |
| http/continuous/four/client3/max_ms | 10 | 39.680 | — |
| http/continuous/four/client3/p95_ms | 10 | 18.615 | — |
| http/continuous/four/client3/total_ms | 10 | 1708.265 | — |
| http/continuous/four/fairness | 10 | 1.000 | — |
| http/continuous/four/lastFirstMS | 10 | 151.725 | — |
| http/continuous/four/maxGapMS | 10 | 41.245 | — |
| http/continuous/four/worstP95MS | 10 | 18.655 | — |
| http/continuous/late/client0/first_ms | 10 | 45.075 | — |
| http/continuous/late/client0/max_ms | 10 | 85.180 | — |
| http/continuous/late/client0/p95_ms | 10 | 78.395 | — |
| http/continuous/late/client0/total_ms | 10 | 3122.375 | — |
| http/continuous/late/client1/first_ms | 10 | 2142.060 | — |
| http/continuous/late/client1/max_ms | 10 | 0.000 | — |
| http/continuous/late/client1/p95_ms | 10 | 0.000 | — |
| http/continuous/late/client1/total_ms | 10 | 2152.425 | — |
| http/continuous/late/incomingFirstMS | 10 | 2142.060 | — |
| http/continuous/late/maxGapMS | 10 | 85.180 | — |
| http/continuous/late/worstP95MS | 10 | 78.395 | — |
| http/serial/four/burstTPS | 10 | 96.435 | — |
| http/serial/four/client0/first_ms | 10 | 1496.405 | — |
| http/serial/four/client0/max_ms | 10 | 10.510 | — |
| http/serial/four/client0/p95_ms | 10 | 10.310 | — |
| http/serial/four/client0/total_ms | 10 | 2485.985 | — |
| http/serial/four/client1/first_ms | 10 | 2096.720 | — |
| http/serial/four/client1/max_ms | 10 | 11.355 | — |
| http/serial/four/client1/p95_ms | 10 | 10.505 | — |
| http/serial/four/client1/total_ms | 10 | 2925.300 | — |
| http/serial/four/client2/first_ms | 10 | 2429.900 | — |
| http/serial/four/client2/max_ms | 10 | 10.830 | — |
| http/serial/four/client2/p95_ms | 10 | 10.440 | — |
| http/serial/four/client2/total_ms | 10 | 3403.420 | — |
| http/serial/four/client3/first_ms | 10 | 40.150 | — |
| http/serial/four/client3/max_ms | 10 | 10.650 | — |
| http/serial/four/client3/p95_ms | 10 | 10.010 | — |
| http/serial/four/client3/total_ms | 10 | 1236.605 | — |
| http/serial/four/fairness | 10 | 0.761 | — |
| http/serial/four/lastFirstMS | 10 | 3049.635 | — |
| http/serial/four/maxGapMS | 10 | 12.285 | — |
| http/serial/four/worstP95MS | 10 | 12.020 | — |
| http/serial/late/client0/first_ms | 10 | 46.560 | — |
| http/serial/late/client0/max_ms | 10 | 12.580 | — |
| http/serial/late/client0/p95_ms | 10 | 11.685 | — |
| http/serial/late/client0/total_ms | 10 | 1358.235 | — |
| http/serial/late/client1/first_ms | 10 | 3417.255 | — |
| http/serial/late/client1/max_ms | 10 | 0.000 | — |
| http/serial/late/client1/p95_ms | 10 | 0.000 | — |
| http/serial/late/client1/total_ms | 10 | 3426.880 | — |
| http/serial/late/incomingFirstMS | 10 | 3417.255 | — |
| http/serial/late/maxGapMS | 10 | 12.580 | — |
| http/serial/late/worstP95MS | 10 | 11.685 | — |
| live/fox396/finishMS | 2 | 121.800 | — |
| live/fox396/firstDraftMS | 2 | 1473.050 | — |
| live/fox396/stableMS | 2 | 371.100 | — |
| live/gapped/finishMS | 2 | 156.850 | — |
| live/gapped/firstDraftMS | 2 | 1508.650 | — |
| live/gapped/stableMS | 2 | 369.300 | — |
| live/negation/finishMS | 2 | 142.400 | — |
| live/negation/firstDraftMS | 2 | 1500.250 | — |
| live/negation/stableMS | 2 | 420.425 | — |
| live/quiet/finishMS | 2 | 146.850 | — |
| live/quiet/firstDraftMS | 2 | 1528.750 | — |
| live/quiet/stableMS | 2 | 525.675 | — |
| mixed-amount/MLX-Q8/cpuMJ | 10 | 1614.000 | — |
| mixed-amount/MLX-Q8/dramMJ | 10 | 3919.500 | — |
| mixed-amount/MLX-Q8/energyMJ | 10 | 26243.967 | — |
| mixed-amount/MLX-Q8/footprintMB | 10 | 5179.854 | — |
| mixed-amount/MLX-Q8/gpuMJ | 10 | 20726.460 | — |
| mixed-amount/MLX-Q8/p95MB | 10 | 5171.432 | — |
| mixed-amount/MLX-Q8/rssMB | 10 | 2931.302 | — |
| mixed-amount/MLX-Q8/sampledServerMB | 10 | 5189.472 | — |
| mixed-amount/MLX-Q8/startupWarmMS | 10 | 1294.547 | — |
| mixed-amount/MLX-Q8/successfulWallMS | 10 | 1457.845 | — |
| mixed-amount/MLX-Q8/teardownMS | 10 | 64.142 | — |
| mixed-amount/MLX-Q8/wallMS | 10 | 1457.845 | — |
| mixed-amount/MLX-VLM/cpuMJ | 10 | 1615.500 | — |
| mixed-amount/MLX-VLM/dramMJ | 10 | 3812.000 | — |
| mixed-amount/MLX-VLM/energyMJ | 10 | 25689.800 | — |
| mixed-amount/MLX-VLM/footprintMB | 10 | 4902.636 | — |
| mixed-amount/MLX-VLM/gpuMJ | 10 | 20257.822 | — |
| mixed-amount/MLX-VLM/p95MB | 10 | 4894.215 | — |
| mixed-amount/MLX-VLM/rssMB | 10 | 2928.714 | — |
| mixed-amount/MLX-VLM/sampledServerMB | 10 | 4912.303 | — |
| mixed-amount/MLX-VLM/startupWarmMS | 10 | 1248.161 | — |
| mixed-amount/MLX-VLM/successfulWallMS | 10 | 1427.868 | — |
| mixed-amount/MLX-VLM/teardownMS | 10 | 69.709 | — |
| mixed-amount/MLX-VLM/wallMS | 10 | 1427.868 | — |
| mixed-amount/MetalEngine/cpuMJ | 10 | 1379.500 | — |
| mixed-amount/MetalEngine/dramMJ | 10 | 1827.000 | — |
| mixed-amount/MetalEngine/energyMJ | 10 | 23642.346 | — |
| mixed-amount/MetalEngine/footprintMB | 10 | 1645.840 | — |
| mixed-amount/MetalEngine/gpuMJ | 10 | 20371.077 | — |
| mixed-amount/MetalEngine/p95MB | 10 | 1597.106 | — |
| mixed-amount/MetalEngine/rssMB | 10 | 1396.998 | — |
| mixed-amount/MetalEngine/sampledServerMB | 10 | 1597.540 | — |
| mixed-amount/MetalEngine/startupWarmMS | 10 | 624.648 | — |
| mixed-amount/MetalEngine/successfulWallMS | 10 | 1261.826 | — |
| mixed-amount/MetalEngine/teardownMS | 10 | 13.135 | — |
| mixed-amount/MetalEngine/wallMS | 10 | 1261.826 | — |
| mixed-amount/Ollama/cpuMJ | 10 | 2370.500 | — |
| mixed-amount/Ollama/dramMJ | 10 | 3134.500 | — |
| mixed-amount/Ollama/energyMJ | 10 | 55681.535 | — |
| mixed-amount/Ollama/footprintMB | 10 | 4480.945 | — |
| mixed-amount/Ollama/gpuMJ | 10 | 50158.535 | — |
| mixed-amount/Ollama/p95MB | 10 | 4480.945 | — |
| mixed-amount/Ollama/rssMB | 10 | 2508.276 | — |
| mixed-amount/Ollama/sampledServerMB | 10 | 4495.020 | — |
| mixed-amount/Ollama/startupWarmMS | 10 | 736.926 | — |
| mixed-amount/Ollama/successfulWallMS | 10 | 3189.690 | — |
| mixed-amount/Ollama/teardownMS | 10 | 11.136 | — |
| mixed-amount/Ollama/wallMS | 10 | 3189.690 | — |
| mixed-amount/llama.cpp/cpuMJ | 10 | 12429.000 | — |
| mixed-amount/llama.cpp/dramMJ | 10 | 4114.500 | — |
| mixed-amount/llama.cpp/energyMJ | 10 | 52136.756 | — |
| mixed-amount/llama.cpp/footprintMB | 10 | 1398.648 | — |
| mixed-amount/llama.cpp/gpuMJ | 10 | 35657.942 | — |
| mixed-amount/llama.cpp/p95MB | 10 | 1398.148 | — |
| mixed-amount/llama.cpp/rssMB | 10 | 2806.161 | — |
| mixed-amount/llama.cpp/sampledServerMB | 10 | 1398.640 | — |
| mixed-amount/llama.cpp/startupWarmMS | 10 | 678.209 | — |
| mixed-amount/llama.cpp/successfulWallMS | 10 | 2082.483 | — |
| mixed-amount/llama.cpp/teardownMS | 10 | 28.989 | — |
| mixed-amount/llama.cpp/wallMS | 10 | 2082.483 | — |
| ocr768/MLX-Q8/cpuMJ | 10 | 593.000 | — |
| ocr768/MLX-Q8/dramMJ | 10 | 895.000 | — |
| ocr768/MLX-Q8/energyMJ | 10 | 7003.626 | — |
| ocr768/MLX-Q8/footprintMB | 10 | 4533.267 | — |
| ocr768/MLX-Q8/gpuMJ | 10 | 5514.313 | — |
| ocr768/MLX-Q8/p95MB | 10 | 4533.267 | — |
| ocr768/MLX-Q8/rssMB | 10 | 2726.060 | — |
| ocr768/MLX-Q8/sampledServerMB | 10 | 4542.885 | — |
| ocr768/MLX-Q8/startupWarmMS | 10 | 1288.737 | — |
| ocr768/MLX-Q8/teardownMS | 10 | 60.480 | — |
| ocr768/MLX-Q8/wallMS | 10 | 400.000 | — |
| ocr768/MLX-VLM/cpuMJ | 10 | 569.500 | — |
| ocr768/MLX-VLM/dramMJ | 10 | 940.500 | — |
| ocr768/MLX-VLM/energyMJ | 10 | 6965.637 | — |
| ocr768/MLX-VLM/footprintMB | 10 | 4359.146 | — |
| ocr768/MLX-VLM/gpuMJ | 10 | 5444.662 | — |
| ocr768/MLX-VLM/p95MB | 10 | 4359.146 | — |
| ocr768/MLX-VLM/rssMB | 10 | 2726.207 | — |
| ocr768/MLX-VLM/sampledServerMB | 10 | 4368.748 | — |
| ocr768/MLX-VLM/startupWarmMS | 10 | 1248.000 | — |
| ocr768/MLX-VLM/teardownMS | 10 | 63.308 | — |
| ocr768/MLX-VLM/wallMS | 10 | 401.926 | — |
| ocr768/MetalEngine/cpuMJ | 10 | 401.500 | — |
| ocr768/MetalEngine/dramMJ | 10 | 758.000 | — |
| ocr768/MetalEngine/energyMJ | 10 | 7346.154 | — |
| ocr768/MetalEngine/footprintMB | 10 | 1304.676 | — |
| ocr768/MetalEngine/gpuMJ | 10 | 6178.310 | — |
| ocr768/MetalEngine/p95MB | 10 | 1304.651 | — |
| ocr768/MetalEngine/rssMB | 10 | 1025.491 | — |
| ocr768/MetalEngine/sampledServerMB | 10 | 1304.676 | — |
| ocr768/MetalEngine/startupWarmMS | 10 | 624.470 | — |
| ocr768/MetalEngine/teardownMS | 10 | 10.294 | — |
| ocr768/MetalEngine/wallMS | 10 | 411.654 | — |
| ocr768/Ollama/cpuMJ | 10 | 764.000 | — |
| ocr768/Ollama/dramMJ | 10 | 792.500 | — |
| ocr768/Ollama/energyMJ | 10 | 15751.607 | — |
| ocr768/Ollama/footprintMB | 10 | 3893.456 | — |
| ocr768/Ollama/gpuMJ | 10 | 14204.234 | — |
| ocr768/Ollama/p95MB | 10 | 3893.456 | — |
| ocr768/Ollama/rssMB | 10 | 2392.441 | — |
| ocr768/Ollama/sampledServerMB | 10 | 3905.662 | — |
| ocr768/Ollama/startupWarmMS | 10 | 726.767 | — |
| ocr768/Ollama/teardownMS | 10 | 10.207 | — |
| ocr768/Ollama/wallMS | 10 | 819.547 | — |
| ocr768/llama.cpp/cpuMJ | 10 | 3254.500 | — |
| ocr768/llama.cpp/dramMJ | 10 | 1025.000 | — |
| ocr768/llama.cpp/energyMJ | 10 | 11458.913 | — |
| ocr768/llama.cpp/footprintMB | 10 | 1305.120 | — |
| ocr768/llama.cpp/gpuMJ | 10 | 7202.527 | — |
| ocr768/llama.cpp/p95MB | 10 | 1305.095 | — |
| ocr768/llama.cpp/rssMB | 10 | 2712.150 | — |
| ocr768/llama.cpp/sampledServerMB | 10 | 1305.111 | — |
| ocr768/llama.cpp/startupWarmMS | 10 | 737.919 | — |
| ocr768/llama.cpp/teardownMS | 10 | 39.628 | — |
| ocr768/llama.cpp/wallMS | 10 | 466.330 | — |
| review-1024/MLX-Q8/cpuMJ | 20 | 5088.500 | — |
| review-1024/MLX-Q8/decodeTPS | 20 | 113.486 | — |
| review-1024/MLX-Q8/dramMJ | 20 | 6061.500 | — |
| review-1024/MLX-Q8/energyMJ | 20 | 27628.380 | — |
| review-1024/MLX-Q8/firstMS | 20 | 443.043 | — |
| review-1024/MLX-Q8/footprintMB | 20 | 4321.643 | — |
| review-1024/MLX-Q8/gpuMJ | 20 | 16471.665 | — |
| review-1024/MLX-Q8/mjPerToken | 20 | 215.847 | — |
| review-1024/MLX-Q8/p95GapMS | 20 | 8.896 | — |
| review-1024/MLX-Q8/p95MB | 20 | 3875.212 | — |
| review-1024/MLX-Q8/rssMB | 20 | 2693.521 | — |
| review-1024/MLX-Q8/sampledServerMB | 20 | 3889.114 | — |
| review-1024/MLX-Q8/startupWarmMS | 20 | 1294.360 | — |
| review-1024/MLX-Q8/teardownMS | 20 | 62.508 | — |
| review-1024/MLX-Q8/wallMS | 20 | 1562.431 | — |
| review-1024/MLX-VLM/cpuMJ | 20 | 4880.000 | — |
| review-1024/MLX-VLM/decodeTPS | 20 | 86.034 | — |
| review-1024/MLX-VLM/dramMJ | 20 | 7885.000 | — |
| review-1024/MLX-VLM/energyMJ | 20 | 28707.763 | — |
| review-1024/MLX-VLM/firstMS | 20 | 431.118 | — |
| review-1024/MLX-VLM/footprintMB | 20 | 3699.363 | — |
| review-1024/MLX-VLM/gpuMJ | 20 | 15893.698 | — |
| review-1024/MLX-VLM/mjPerToken | 20 | 224.279 | — |
| review-1024/MLX-VLM/p95GapMS | 20 | 11.732 | — |
| review-1024/MLX-VLM/p95MB | 20 | 3692.997 | — |
| review-1024/MLX-VLM/rssMB | 20 | 2689.966 | — |
| review-1024/MLX-VLM/sampledServerMB | 20 | 3709.005 | — |
| review-1024/MLX-VLM/startupWarmMS | 20 | 1261.453 | — |
| review-1024/MLX-VLM/teardownMS | 20 | 65.579 | — |
| review-1024/MLX-VLM/wallMS | 20 | 1907.825 | — |
| review-1024/MLX-cache/cpuMJ | 20 | 5146.000 | — |
| review-1024/MLX-cache/decodeTPS | 20 | 86.066 | — |
| review-1024/MLX-cache/dramMJ | 20 | 7888.500 | — |
| review-1024/MLX-cache/energyMJ | 20 | 29286.246 | — |
| review-1024/MLX-cache/firstMS | 20 | 446.106 | — |
| review-1024/MLX-cache/footprintMB | 20 | 3728.633 | — |
| review-1024/MLX-cache/gpuMJ | 20 | 16215.775 | — |
| review-1024/MLX-cache/mjPerToken | 20 | 228.799 | — |
| review-1024/MLX-cache/p95GapMS | 20 | 11.693 | — |
| review-1024/MLX-cache/p95MB | 20 | 3723.357 | — |
| review-1024/MLX-cache/rssMB | 20 | 2690.843 | — |
| review-1024/MLX-cache/sampledServerMB | 20 | 3738.291 | — |
| review-1024/MLX-cache/startupWarmMS | 20 | 1259.112 | — |
| review-1024/MLX-cache/teardownMS | 20 | 65.008 | — |
| review-1024/MLX-cache/wallMS | 20 | 1920.982 | — |
| review-1024/MLX-head/cpuMJ | 20 | 4793.000 | — |
| review-1024/MLX-head/decodeTPS | 20 | 113.420 | — |
| review-1024/MLX-head/dramMJ | 20 | 6045.500 | — |
| review-1024/MLX-head/energyMJ | 20 | 26988.972 | — |
| review-1024/MLX-head/firstMS | 20 | 428.266 | — |
| review-1024/MLX-head/footprintMB | 20 | 4320.390 | — |
| review-1024/MLX-head/gpuMJ | 20 | 16134.027 | — |
| review-1024/MLX-head/mjPerToken | 20 | 210.851 | — |
| review-1024/MLX-head/p95GapMS | 20 | 8.914 | — |
| review-1024/MLX-head/p95MB | 20 | 3842.731 | — |
| review-1024/MLX-head/rssMB | 20 | 2690.023 | — |
| review-1024/MLX-head/sampledServerMB | 20 | 3856.633 | — |
| review-1024/MLX-head/startupWarmMS | 20 | 1289.450 | — |
| review-1024/MLX-head/teardownMS | 20 | 63.468 | — |
| review-1024/MLX-head/wallMS | 20 | 1548.102 | — |
| review-1024/MetalEngine-BF16/cpuMJ | 20 | 802.000 | — |
| review-1024/MetalEngine-BF16/decodeTPS | 20 | 90.539 | — |
| review-1024/MetalEngine-BF16/dramMJ | 20 | 6886.500 | — |
| review-1024/MetalEngine-BF16/energyMJ | 20 | 24380.541 | — |
| review-1024/MetalEngine-BF16/firstMS | 20 | 284.727 | — |
| review-1024/MetalEngine-BF16/footprintMB | 20 | 1276.757 | — |
| review-1024/MetalEngine-BF16/gpuMJ | 20 | 16662.355 | — |
| review-1024/MetalEngine-BF16/mjPerToken | 20 | 190.473 | — |
| review-1024/MetalEngine-BF16/p95GapMS | 20 | 11.130 | — |
| review-1024/MetalEngine-BF16/p95MB | 20 | 1275.676 | — |
| review-1024/MetalEngine-BF16/rssMB | 20 | 937.492 | — |
| review-1024/MetalEngine-BF16/sampledServerMB | 20 | 1275.676 | — |
| review-1024/MetalEngine-BF16/startupWarmMS | 20 | 626.098 | — |
| review-1024/MetalEngine-BF16/teardownMS | 20 | 14.553 | — |
| review-1024/MetalEngine-BF16/wallMS | 20 | 1686.893 | — |
| review-1024/MetalEngine/cpuMJ | 20 | 718.500 | — |
| review-1024/MetalEngine/decodeTPS | 20 | 118.084 | — |
| review-1024/MetalEngine/dramMJ | 20 | 5168.500 | — |
| review-1024/MetalEngine/energyMJ | 20 | 21988.547 | — |
| review-1024/MetalEngine/firstMS | 20 | 278.245 | — |
| review-1024/MetalEngine/footprintMB | 20 | 1621.068 | — |
| review-1024/MetalEngine/gpuMJ | 20 | 16046.876 | — |
| review-1024/MetalEngine/mjPerToken | 20 | 171.786 | — |
| review-1024/MetalEngine/p95GapMS | 20 | 8.537 | — |
| review-1024/MetalEngine/p95MB | 20 | 1619.994 | — |
| review-1024/MetalEngine/rssMB | 20 | 1281.622 | — |
| review-1024/MetalEngine/sampledServerMB | 20 | 1619.994 | — |
| review-1024/MetalEngine/startupWarmMS | 20 | 1721.485 | — |
| review-1024/MetalEngine/teardownMS | 20 | 15.575 | — |
| review-1024/MetalEngine/wallMS | 20 | 1353.998 | — |
| review-1024/Ollama/cpuMJ | 20 | 3382.000 | — |
| review-1024/Ollama/decodeTPS | 20 | 87.758 | — |
| review-1024/Ollama/dramMJ | 20 | 7411.000 | — |
| review-1024/Ollama/energyMJ | 20 | 32612.367 | — |
| review-1024/Ollama/firstMS | 20 | 834.747 | — |
| review-1024/Ollama/footprintMB | 20 | 3304.688 | — |
| review-1024/Ollama/gpuMJ | 20 | 21755.400 | — |
| review-1024/Ollama/mjPerToken | 20 | 254.784 | — |
| review-1024/Ollama/p95GapMS | 20 | 11.407 | — |
| review-1024/Ollama/p95MB | 20 | 3304.688 | — |
| review-1024/Ollama/rssMB | 20 | 2373.165 | — |
| review-1024/Ollama/sampledServerMB | 20 | 3317.141 | — |
| review-1024/Ollama/startupWarmMS | 20 | 727.580 | — |
| review-1024/Ollama/teardownMS | 20 | 10.986 | — |
| review-1024/Ollama/wallMS | 20 | 2282.098 | — |
| review-1024/llama.cpp/cpuMJ | 20 | 6990.000 | — |
| review-1024/llama.cpp/decodeTPS | 20 | 84.489 | — |
| review-1024/llama.cpp/dramMJ | 20 | 7650.500 | — |
| review-1024/llama.cpp/energyMJ | 20 | 33621.504 | — |
| review-1024/llama.cpp/firstMS | 20 | 405.509 | — |
| review-1024/llama.cpp/footprintMB | 20 | 575.023 | — |
| review-1024/llama.cpp/gpuMJ | 20 | 19062.228 | — |
| review-1024/llama.cpp/mjPerToken | 20 | 262.668 | — |
| review-1024/llama.cpp/p95GapMS | 20 | 12.029 | — |
| review-1024/llama.cpp/p95MB | 20 | 574.974 | — |
| review-1024/llama.cpp/rssMB | 20 | 1981.129 | — |
| review-1024/llama.cpp/sampledServerMB | 20 | 575.007 | — |
| review-1024/llama.cpp/startupWarmMS | 20 | 555.265 | — |
| review-1024/llama.cpp/teardownMS | 20 | 26.334 | — |
| review-1024/llama.cpp/wallMS | 20 | 1908.038 | — |
| review-16384/MLX-Q8/cpuMJ | 10 | 11881.500 | — |
| review-16384/MLX-Q8/decodeTPS | 10 | 95.466 | — |
| review-16384/MLX-Q8/dramMJ | 10 | 32613.500 | — |
| review-16384/MLX-Q8/energyMJ | 10 | 175606.821 | — |
| review-16384/MLX-Q8/firstMS | 10 | 8558.524 | — |
| review-16384/MLX-Q8/footprintMB | 10 | 5342.276 | — |
| review-16384/MLX-Q8/gpuMJ | 10 | 131236.426 | — |
| review-16384/MLX-Q8/mjPerToken | 10 | 1371.928 | — |
| review-16384/MLX-Q8/p95GapMS | 10 | 10.556 | — |
| review-16384/MLX-Q8/p95MB | 10 | 5312.916 | — |
| review-16384/MLX-Q8/rssMB | 10 | 2698.519 | — |
| review-16384/MLX-Q8/sampledServerMB | 10 | 5351.952 | — |
| review-16384/MLX-Q8/startupWarmMS | 10 | 1297.013 | — |
| review-16384/MLX-Q8/teardownMS | 10 | 66.152 | — |
| review-16384/MLX-Q8/wallMS | 10 | 9888.994 | — |
| review-16384/MLX-VLM/cpuMJ | 10 | 10749.000 | — |
| review-16384/MLX-VLM/decodeTPS | 10 | 76.653 | — |
| review-16384/MLX-VLM/dramMJ | 10 | 27843.000 | — |
| review-16384/MLX-VLM/energyMJ | 10 | 158600.490 | — |
| review-16384/MLX-VLM/firstMS | 10 | 7320.897 | — |
| review-16384/MLX-VLM/footprintMB | 10 | 4267.134 | — |
| review-16384/MLX-VLM/gpuMJ | 10 | 120038.708 | — |
| review-16384/MLX-VLM/mjPerToken | 10 | 1239.066 | — |
| review-16384/MLX-VLM/p95GapMS | 10 | 13.186 | — |
| review-16384/MLX-VLM/p95MB | 10 | 4200.025 | — |
| review-16384/MLX-VLM/rssMB | 10 | 2698.043 | — |
| review-16384/MLX-VLM/sampledServerMB | 10 | 4276.801 | — |
| review-16384/MLX-VLM/startupWarmMS | 10 | 1277.308 | — |
| review-16384/MLX-VLM/teardownMS | 10 | 65.306 | — |
| review-16384/MLX-VLM/wallMS | 10 | 8978.543 | — |
| review-16384/MLX-cache/cpuMJ | 10 | 12024.000 | — |
| review-16384/MLX-cache/decodeTPS | 10 | 75.268 | — |
| review-16384/MLX-cache/dramMJ | 10 | 34512.000 | — |
| review-16384/MLX-cache/energyMJ | 10 | 178520.687 | — |
| review-16384/MLX-cache/firstMS | 10 | 8562.374 | — |
| review-16384/MLX-cache/footprintMB | 10 | 5198.720 | — |
| review-16384/MLX-cache/gpuMJ | 10 | 131974.687 | — |
| review-16384/MLX-cache/mjPerToken | 10 | 1394.693 | — |
| review-16384/MLX-cache/p95GapMS | 10 | 13.361 | — |
| review-16384/MLX-cache/p95MB | 10 | 5169.360 | — |
| review-16384/MLX-cache/rssMB | 10 | 2701.943 | — |
| review-16384/MLX-cache/sampledServerMB | 10 | 5208.338 | — |
| review-16384/MLX-cache/startupWarmMS | 10 | 1273.191 | — |
| review-16384/MLX-cache/teardownMS | 10 | 65.570 | — |
| review-16384/MLX-cache/wallMS | 10 | 10249.184 | — |
| review-16384/MLX-head/cpuMJ | 10 | 10396.500 | — |
| review-16384/MLX-head/decodeTPS | 10 | 97.545 | — |
| review-16384/MLX-head/dramMJ | 10 | 25962.500 | — |
| review-16384/MLX-head/energyMJ | 10 | 156286.023 | — |
| review-16384/MLX-head/firstMS | 10 | 7322.001 | — |
| review-16384/MLX-head/footprintMB | 10 | 4416.433 | — |
| review-16384/MLX-head/gpuMJ | 10 | 119867.024 | — |
| review-16384/MLX-head/mjPerToken | 10 | 1220.985 | — |
| review-16384/MLX-head/p95GapMS | 10 | 10.344 | — |
| review-16384/MLX-head/p95MB | 10 | 4349.324 | — |
| review-16384/MLX-head/rssMB | 10 | 2699.837 | — |
| review-16384/MLX-head/sampledServerMB | 10 | 4426.075 | — |
| review-16384/MLX-head/startupWarmMS | 10 | 1309.207 | — |
| review-16384/MLX-head/teardownMS | 10 | 62.614 | — |
| review-16384/MLX-head/wallMS | 10 | 8621.759 | — |
| review-16384/MetalEngine-BF16/cpuMJ | 10 | 3839.000 | — |
| review-16384/MetalEngine-BF16/decodeTPS | 10 | 84.097 | — |
| review-16384/MetalEngine-BF16/dramMJ | 10 | 14024.000 | — |
| review-16384/MetalEngine-BF16/energyMJ | 10 | 131124.884 | — |
| review-16384/MetalEngine-BF16/firstMS | 10 | 5830.737 | — |
| review-16384/MetalEngine-BF16/footprintMB | 10 | 1280.854 | — |
| review-16384/MetalEngine-BF16/gpuMJ | 10 | 113330.384 | — |
| review-16384/MetalEngine-BF16/mjPerToken | 10 | 1024.413 | — |
| review-16384/MetalEngine-BF16/p95GapMS | 10 | 11.962 | — |
| review-16384/MetalEngine-BF16/p95MB | 10 | 1280.854 | — |
| review-16384/MetalEngine-BF16/rssMB | 10 | 938.443 | — |
| review-16384/MetalEngine-BF16/sampledServerMB | 10 | 1280.854 | — |
| review-16384/MetalEngine-BF16/startupWarmMS | 10 | 631.196 | — |
| review-16384/MetalEngine-BF16/teardownMS | 10 | 14.296 | — |
| review-16384/MetalEngine-BF16/wallMS | 10 | 7339.557 | — |
| review-16384/MetalEngine/cpuMJ | 10 | 3549.000 | — |
| review-16384/MetalEngine/decodeTPS | 10 | 107.238 | — |
| review-16384/MetalEngine/dramMJ | 10 | 11641.500 | — |
| review-16384/MetalEngine/energyMJ | 10 | 129051.063 | — |
| review-16384/MetalEngine/firstMS | 10 | 5672.811 | — |
| review-16384/MetalEngine/footprintMB | 10 | 1625.180 | — |
| review-16384/MetalEngine/gpuMJ | 10 | 112855.794 | — |
| review-16384/MetalEngine/mjPerToken | 10 | 1008.211 | — |
| review-16384/MetalEngine/p95GapMS | 10 | 9.420 | — |
| review-16384/MetalEngine/p95MB | 10 | 1625.180 | — |
| review-16384/MetalEngine/rssMB | 10 | 1282.613 | — |
| review-16384/MetalEngine/sampledServerMB | 10 | 1625.180 | — |
| review-16384/MetalEngine/startupWarmMS | 10 | 1725.306 | — |
| review-16384/MetalEngine/teardownMS | 10 | 14.366 | — |
| review-16384/MetalEngine/wallMS | 10 | 6855.760 | — |
| review-16384/Ollama/cpuMJ | 10 | 11621.500 | — |
| review-16384/Ollama/decodeTPS | 10 | 78.104 | — |
| review-16384/Ollama/dramMJ | 10 | 18809.000 | — |
| review-16384/Ollama/energyMJ | 10 | 286022.347 | — |
| review-16384/Ollama/firstMS | 10 | 15054.023 | — |
| review-16384/Ollama/footprintMB | 10 | 3840.396 | — |
| review-16384/Ollama/gpuMJ | 10 | 255775.116 | — |
| review-16384/Ollama/mjPerToken | 10 | 2234.550 | — |
| review-16384/Ollama/p95GapMS | 10 | 12.792 | — |
| review-16384/Ollama/p95MB | 10 | 3789.671 | — |
| review-16384/Ollama/rssMB | 10 | 2368.971 | — |
| review-16384/Ollama/sampledServerMB | 10 | 3852.947 | — |
| review-16384/Ollama/startupWarmMS | 10 | 741.529 | — |
| review-16384/Ollama/teardownMS | 10 | 11.504 | — |
| review-16384/Ollama/wallMS | 10 | 16679.619 | — |
| review-16384/llama.cpp/cpuMJ | 10 | 54348.500 | — |
| review-16384/llama.cpp/decodeTPS | 10 | 75.641 | — |
| review-16384/llama.cpp/dramMJ | 10 | 21341.000 | — |
| review-16384/llama.cpp/energyMJ | 10 | 209096.494 | — |
| review-16384/llama.cpp/firstMS | 10 | 7629.232 | — |
| review-16384/llama.cpp/footprintMB | 10 | 609.528 | — |
| review-16384/llama.cpp/gpuMJ | 10 | 133911.298 | — |
| review-16384/llama.cpp/mjPerToken | 10 | 1633.566 | — |
| review-16384/llama.cpp/p95GapMS | 10 | 13.418 | — |
| review-16384/llama.cpp/p95MB | 10 | 609.340 | — |
| review-16384/llama.cpp/rssMB | 10 | 2015.576 | — |
| review-16384/llama.cpp/sampledServerMB | 10 | 609.463 | — |
| review-16384/llama.cpp/startupWarmMS | 10 | 553.803 | — |
| review-16384/llama.cpp/teardownMS | 10 | 27.446 | — |
| review-16384/llama.cpp/wallMS | 10 | 9309.070 | — |
| review-2049/MLX-Q8/cpuMJ | 20 | 5380.500 | — |
| review-2049/MLX-Q8/decodeTPS | 20 | 112.206 | — |
| review-2049/MLX-Q8/dramMJ | 20 | 7645.500 | — |
| review-2049/MLX-Q8/energyMJ | 20 | 36080.920 | — |
| review-2049/MLX-Q8/firstMS | 20 | 895.035 | — |
| review-2049/MLX-Q8/footprintMB | 20 | 4319.931 | — |
| review-2049/MLX-Q8/gpuMJ | 20 | 23119.751 | — |
| review-2049/MLX-Q8/mjPerToken | 20 | 281.882 | — |
| review-2049/MLX-Q8/p95GapMS | 20 | 8.982 | — |
| review-2049/MLX-Q8/p95MB | 20 | 4086.541 | — |
| review-2049/MLX-Q8/rssMB | 20 | 2692.252 | — |
| review-2049/MLX-Q8/sampledServerMB | 20 | 4111.191 | — |
| review-2049/MLX-Q8/startupWarmMS | 20 | 1294.254 | — |
| review-2049/MLX-Q8/teardownMS | 20 | 63.488 | — |
| review-2049/MLX-Q8/wallMS | 20 | 2027.665 | — |
| review-2049/MLX-VLM/cpuMJ | 20 | 5178.000 | — |
| review-2049/MLX-VLM/decodeTPS | 20 | 85.417 | — |
| review-2049/MLX-VLM/dramMJ | 20 | 9296.000 | — |
| review-2049/MLX-VLM/energyMJ | 20 | 36895.608 | — |
| review-2049/MLX-VLM/firstMS | 20 | 859.281 | — |
| review-2049/MLX-VLM/footprintMB | 20 | 3828.485 | — |
| review-2049/MLX-VLM/gpuMJ | 20 | 22345.339 | — |
| review-2049/MLX-VLM/mjPerToken | 20 | 288.247 | — |
| review-2049/MLX-VLM/p95GapMS | 20 | 11.800 | — |
| review-2049/MLX-VLM/p95MB | 20 | 3815.869 | — |
| review-2049/MLX-VLM/rssMB | 20 | 2692.702 | — |
| review-2049/MLX-VLM/sampledServerMB | 20 | 3838.111 | — |
| review-2049/MLX-VLM/startupWarmMS | 20 | 1265.060 | — |
| review-2049/MLX-VLM/teardownMS | 20 | 65.268 | — |
| review-2049/MLX-VLM/wallMS | 20 | 2346.311 | — |
| review-2049/MLX-cache/cpuMJ | 20 | 5539.000 | — |
| review-2049/MLX-cache/decodeTPS | 20 | 85.275 | — |
| review-2049/MLX-cache/dramMJ | 20 | 9468.000 | — |
| review-2049/MLX-cache/energyMJ | 20 | 37913.011 | — |
| review-2049/MLX-cache/firstMS | 20 | 897.186 | — |
| review-2049/MLX-cache/footprintMB | 20 | 3953.986 | — |
| review-2049/MLX-cache/gpuMJ | 20 | 22836.310 | — |
| review-2049/MLX-cache/mjPerToken | 20 | 296.195 | — |
| review-2049/MLX-cache/p95GapMS | 20 | 11.777 | — |
| review-2049/MLX-cache/p95MB | 20 | 3939.011 | — |
| review-2049/MLX-cache/rssMB | 20 | 2690.851 | — |
| review-2049/MLX-cache/sampledServerMB | 20 | 3963.661 | — |
| review-2049/MLX-cache/startupWarmMS | 20 | 1263.585 | — |
| review-2049/MLX-cache/teardownMS | 20 | 65.258 | — |
| review-2049/MLX-cache/wallMS | 20 | 2384.883 | — |
| review-2049/MLX-head/cpuMJ | 20 | 5103.000 | — |
| review-2049/MLX-head/decodeTPS | 20 | 112.346 | — |
| review-2049/MLX-head/dramMJ | 20 | 7482.000 | — |
| review-2049/MLX-head/energyMJ | 20 | 35383.917 | — |
| review-2049/MLX-head/firstMS | 20 | 857.595 | — |
| review-2049/MLX-head/footprintMB | 20 | 4323.871 | — |
| review-2049/MLX-head/gpuMJ | 20 | 22736.200 | — |
| review-2049/MLX-head/mjPerToken | 20 | 276.437 | — |
| review-2049/MLX-head/p95GapMS | 20 | 8.989 | — |
| review-2049/MLX-head/p95MB | 20 | 3964.087 | — |
| review-2049/MLX-head/rssMB | 20 | 2693.276 | — |
| review-2049/MLX-head/sampledServerMB | 20 | 3986.304 | — |
| review-2049/MLX-head/startupWarmMS | 20 | 1295.338 | — |
| review-2049/MLX-head/teardownMS | 20 | 63.380 | — |
| review-2049/MLX-head/wallMS | 20 | 1989.943 | — |
| review-2049/MetalEngine-BF16/cpuMJ | 20 | 948.000 | — |
| review-2049/MetalEngine-BF16/decodeTPS | 20 | 90.085 | — |
| review-2049/MetalEngine-BF16/dramMJ | 20 | 7376.000 | — |
| review-2049/MetalEngine-BF16/energyMJ | 20 | 30581.498 | — |
| review-2049/MetalEngine-BF16/firstMS | 20 | 590.499 | — |
| review-2049/MetalEngine-BF16/footprintMB | 20 | 1276.872 | — |
| review-2049/MetalEngine-BF16/gpuMJ | 20 | 22195.316 | — |
| review-2049/MetalEngine-BF16/mjPerToken | 20 | 238.918 | — |
| review-2049/MetalEngine-BF16/p95GapMS | 20 | 11.186 | — |
| review-2049/MetalEngine-BF16/p95MB | 20 | 1275.791 | — |
| review-2049/MetalEngine-BF16/rssMB | 20 | 937.624 | — |
| review-2049/MetalEngine-BF16/sampledServerMB | 20 | 1275.791 | — |
| review-2049/MetalEngine-BF16/startupWarmMS | 20 | 625.321 | — |
| review-2049/MetalEngine-BF16/teardownMS | 20 | 14.570 | — |
| review-2049/MetalEngine-BF16/wallMS | 20 | 2000.039 | — |
| review-2049/MetalEngine/cpuMJ | 20 | 898.000 | — |
| review-2049/MetalEngine/decodeTPS | 20 | 116.884 | — |
| review-2049/MetalEngine/dramMJ | 20 | 5631.000 | — |
| review-2049/MetalEngine/energyMJ | 20 | 28185.475 | — |
| review-2049/MetalEngine/firstMS | 20 | 575.642 | — |
| review-2049/MetalEngine/footprintMB | 20 | 1621.199 | — |
| review-2049/MetalEngine/gpuMJ | 20 | 21534.587 | — |
| review-2049/MetalEngine/mjPerToken | 20 | 220.199 | — |
| review-2049/MetalEngine/p95GapMS | 20 | 8.629 | — |
| review-2049/MetalEngine/p95MB | 20 | 1620.117 | — |
| review-2049/MetalEngine/rssMB | 20 | 1281.769 | — |
| review-2049/MetalEngine/sampledServerMB | 20 | 1620.117 | — |
| review-2049/MetalEngine/startupWarmMS | 20 | 1722.699 | — |
| review-2049/MetalEngine/teardownMS | 20 | 15.919 | — |
| review-2049/MetalEngine/wallMS | 20 | 1662.230 | — |
| review-2049/Ollama/cpuMJ | 20 | 3801.000 | — |
| review-2049/Ollama/decodeTPS | 20 | 86.942 | — |
| review-2049/Ollama/dramMJ | 20 | 8155.000 | — |
| review-2049/Ollama/energyMJ | 20 | 47868.146 | — |
| review-2049/Ollama/firstMS | 20 | 1680.093 | — |
| review-2049/Ollama/footprintMB | 20 | 3517.598 | — |
| review-2049/Ollama/gpuMJ | 20 | 35688.170 | — |
| review-2049/Ollama/mjPerToken | 20 | 373.970 | — |
| review-2049/Ollama/p95GapMS | 20 | 11.517 | — |
| review-2049/Ollama/p95MB | 20 | 3517.598 | — |
| review-2049/Ollama/rssMB | 20 | 2376.294 | — |
| review-2049/Ollama/sampledServerMB | 20 | 3529.863 | — |
| review-2049/Ollama/startupWarmMS | 20 | 728.482 | — |
| review-2049/Ollama/teardownMS | 20 | 11.059 | — |
| review-2049/Ollama/wallMS | 20 | 3140.829 | — |
| review-2049/llama.cpp/cpuMJ | 20 | 9556.000 | — |
| review-2049/llama.cpp/decodeTPS | 20 | 83.870 | — |
| review-2049/llama.cpp/dramMJ | 20 | 8460.500 | — |
| review-2049/llama.cpp/energyMJ | 20 | 43697.734 | — |
| review-2049/llama.cpp/firstMS | 20 | 801.598 | — |
| review-2049/llama.cpp/footprintMB | 20 | 577.645 | — |
| review-2049/llama.cpp/gpuMJ | 20 | 25749.589 | — |
| review-2049/llama.cpp/mjPerToken | 20 | 341.389 | — |
| review-2049/llama.cpp/p95GapMS | 20 | 12.093 | — |
| review-2049/llama.cpp/p95MB | 20 | 577.530 | — |
| review-2049/llama.cpp/rssMB | 20 | 1983.685 | — |
| review-2049/llama.cpp/sampledServerMB | 20 | 577.579 | — |
| review-2049/llama.cpp/startupWarmMS | 20 | 558.420 | — |
| review-2049/llama.cpp/teardownMS | 20 | 27.058 | — |
| review-2049/llama.cpp/wallMS | 20 | 2315.950 | — |
| review-256/MLX-Q8/cpuMJ | 20 | 4820.000 | — |
| review-256/MLX-Q8/decodeTPS | 20 | 114.533 | — |
| review-256/MLX-Q8/dramMJ | 20 | 5163.500 | — |
| review-256/MLX-Q8/energyMJ | 20 | 21382.908 | — |
| review-256/MLX-Q8/firstMS | 20 | 120.772 | — |
| review-256/MLX-Q8/footprintMB | 20 | 4321.766 | — |
| review-256/MLX-Q8/gpuMJ | 20 | 11397.709 | — |
| review-256/MLX-Q8/mjPerToken | 20 | 167.054 | — |
| review-256/MLX-Q8/p95GapMS | 20 | 8.839 | — |
| review-256/MLX-Q8/p95MB | 20 | 3217.575 | — |
| review-256/MLX-Q8/rssMB | 20 | 2693.595 | — |
| review-256/MLX-Q8/sampledServerMB | 20 | 3238.440 | — |
| review-256/MLX-Q8/startupWarmMS | 20 | 1290.309 | — |
| review-256/MLX-Q8/teardownMS | 20 | 62.660 | — |
| review-256/MLX-Q8/wallMS | 20 | 1230.326 | — |
| review-256/MLX-VLM/cpuMJ | 20 | 4669.000 | — |
| review-256/MLX-VLM/decodeTPS | 20 | 86.778 | — |
| review-256/MLX-VLM/dramMJ | 20 | 7025.000 | — |
| review-256/MLX-VLM/energyMJ | 20 | 22867.023 | — |
| review-256/MLX-VLM/firstMS | 20 | 122.971 | — |
| review-256/MLX-VLM/footprintMB | 20 | 3091.541 | — |
| review-256/MLX-VLM/gpuMJ | 20 | 11152.892 | — |
| review-256/MLX-VLM/mjPerToken | 20 | 178.649 | — |
| review-256/MLX-VLM/p95GapMS | 20 | 11.616 | — |
| review-256/MLX-VLM/p95MB | 20 | 3081.104 | — |
| review-256/MLX-VLM/rssMB | 20 | 2689.868 | — |
| review-256/MLX-VLM/sampledServerMB | 20 | 3101.167 | — |
| review-256/MLX-VLM/startupWarmMS | 20 | 1254.534 | — |
| review-256/MLX-VLM/teardownMS | 20 | 65.002 | — |
| review-256/MLX-VLM/wallMS | 20 | 1586.294 | — |
| review-256/MLX-cache/cpuMJ | 20 | 4890.000 | — |
| review-256/MLX-cache/decodeTPS | 20 | 86.606 | — |
| review-256/MLX-cache/dramMJ | 20 | 7010.000 | — |
| review-256/MLX-cache/energyMJ | 20 | 23130.063 | — |
| review-256/MLX-cache/firstMS | 20 | 123.707 | — |
| review-256/MLX-cache/footprintMB | 20 | 3077.901 | — |
| review-256/MLX-cache/gpuMJ | 20 | 11180.366 | — |
| review-256/MLX-cache/mjPerToken | 20 | 180.704 | — |
| review-256/MLX-cache/p95GapMS | 20 | 11.643 | — |
| review-256/MLX-cache/p95MB | 20 | 3064.147 | — |
| review-256/MLX-cache/rssMB | 20 | 2690.597 | — |
| review-256/MLX-cache/sampledServerMB | 20 | 3087.552 | — |
| review-256/MLX-cache/startupWarmMS | 20 | 1256.928 | — |
| review-256/MLX-cache/teardownMS | 20 | 65.365 | — |
| review-256/MLX-cache/wallMS | 20 | 1591.457 | — |
| review-256/MLX-head/cpuMJ | 20 | 4564.000 | — |
| review-256/MLX-head/decodeTPS | 20 | 114.883 | — |
| review-256/MLX-head/dramMJ | 20 | 5166.500 | — |
| review-256/MLX-head/energyMJ | 20 | 21066.247 | — |
| review-256/MLX-head/firstMS | 20 | 119.826 | — |
| review-256/MLX-head/footprintMB | 20 | 4322.331 | — |
| review-256/MLX-head/gpuMJ | 20 | 11321.488 | — |
| review-256/MLX-head/mjPerToken | 20 | 164.580 | — |
| review-256/MLX-head/p95GapMS | 20 | 8.793 | — |
| review-256/MLX-head/p95MB | 20 | 3232.607 | — |
| review-256/MLX-head/rssMB | 20 | 2691.613 | — |
| review-256/MLX-head/sampledServerMB | 20 | 3250.515 | — |
| review-256/MLX-head/startupWarmMS | 20 | 1292.085 | — |
| review-256/MLX-head/teardownMS | 20 | 63.973 | — |
| review-256/MLX-head/wallMS | 20 | 1225.791 | — |
| review-256/MetalEngine-BF16/cpuMJ | 20 | 741.000 | — |
| review-256/MetalEngine-BF16/decodeTPS | 20 | 90.980 | — |
| review-256/MetalEngine-BF16/dramMJ | 20 | 6595.500 | — |
| review-256/MetalEngine-BF16/energyMJ | 20 | 20229.669 | — |
| review-256/MetalEngine-BF16/firstMS | 20 | 84.307 | — |
| review-256/MetalEngine-BF16/footprintMB | 20 | 1227.098 | — |
| review-256/MetalEngine-BF16/gpuMJ | 20 | 12841.712 | — |
| review-256/MetalEngine-BF16/mjPerToken | 20 | 158.044 | — |
| review-256/MetalEngine-BF16/p95GapMS | 20 | 11.083 | — |
| review-256/MetalEngine-BF16/p95MB | 20 | 1227.065 | — |
| review-256/MetalEngine-BF16/rssMB | 20 | 937.378 | — |
| review-256/MetalEngine-BF16/sampledServerMB | 20 | 1227.098 | — |
| review-256/MetalEngine-BF16/startupWarmMS | 20 | 628.757 | — |
| review-256/MetalEngine-BF16/teardownMS | 20 | 14.414 | — |
| review-256/MetalEngine-BF16/wallMS | 20 | 1480.071 | — |
| review-256/MetalEngine/cpuMJ | 20 | 612.000 | — |
| review-256/MetalEngine/decodeTPS | 20 | 118.590 | — |
| review-256/MetalEngine/dramMJ | 20 | 4911.000 | — |
| review-256/MetalEngine/energyMJ | 20 | 17857.394 | — |
| review-256/MetalEngine/firstMS | 20 | 81.348 | — |
| review-256/MetalEngine/footprintMB | 20 | 1571.367 | — |
| review-256/MetalEngine/gpuMJ | 20 | 12285.636 | — |
| review-256/MetalEngine/mjPerToken | 20 | 139.511 | — |
| review-256/MetalEngine/p95GapMS | 20 | 8.507 | — |
| review-256/MetalEngine/p95MB | 20 | 1571.367 | — |
| review-256/MetalEngine/rssMB | 20 | 1281.458 | — |
| review-256/MetalEngine/sampledServerMB | 20 | 1571.367 | — |
| review-256/MetalEngine/startupWarmMS | 20 | 1717.042 | — |
| review-256/MetalEngine/teardownMS | 20 | 15.167 | — |
| review-256/MetalEngine/wallMS | 20 | 1152.097 | — |
| review-256/Ollama/cpuMJ | 20 | 3113.500 | — |
| review-256/Ollama/decodeTPS | 20 | 88.461 | — |
| review-256/Ollama/dramMJ | 20 | 6978.000 | — |
| review-256/Ollama/energyMJ | 20 | 22124.182 | — |
| review-256/Ollama/firstMS | 20 | 224.251 | — |
| review-256/Ollama/footprintMB | 20 | 2872.446 | — |
| review-256/Ollama/gpuMJ | 20 | 11970.442 | — |
| review-256/Ollama/mjPerToken | 20 | 172.845 | — |
| review-256/Ollama/p95GapMS | 20 | 11.331 | — |
| review-256/Ollama/p95MB | 20 | 2872.446 | — |
| review-256/Ollama/rssMB | 20 | 2373.911 | — |
| review-256/Ollama/sampledServerMB | 20 | 2884.603 | — |
| review-256/Ollama/startupWarmMS | 20 | 740.445 | — |
| review-256/Ollama/teardownMS | 20 | 11.153 | — |
| review-256/Ollama/wallMS | 20 | 1659.727 | — |
| review-256/llama.cpp/cpuMJ | 20 | 4126.000 | — |
| review-256/llama.cpp/decodeTPS | 20 | 85.104 | — |
| review-256/llama.cpp/dramMJ | 20 | 7002.500 | — |
| review-256/llama.cpp/energyMJ | 20 | 25199.961 | — |
| review-256/llama.cpp/firstMS | 20 | 112.879 | — |
| review-256/llama.cpp/footprintMB | 20 | 564.030 | — |
| review-256/llama.cpp/gpuMJ | 20 | 14152.741 | — |
| review-256/llama.cpp/mjPerToken | 20 | 196.875 | — |
| review-256/llama.cpp/p95GapMS | 20 | 11.919 | — |
| review-256/llama.cpp/p95MB | 20 | 564.005 | — |
| review-256/llama.cpp/rssMB | 20 | 1969.971 | — |
| review-256/llama.cpp/sampledServerMB | 20 | 564.005 | — |
| review-256/llama.cpp/startupWarmMS | 20 | 557.874 | — |
| review-256/llama.cpp/teardownMS | 20 | 24.663 | — |
| review-256/llama.cpp/wallMS | 20 | 1605.860 | — |
| review-32585/MLX-Q8/cpuMJ | 10 | 21521.000 | — |
| review-32585/MLX-Q8/decodeTPS | 10 | 69.366 | — |
| review-32585/MLX-Q8/dramMJ | 10 | 76510.000 | — |
| review-32585/MLX-Q8/energyMJ | 10 | 382946.711 | — |
| review-32585/MLX-Q8/firstMS | 10 | 20440.424 | — |
| review-32585/MLX-Q8/footprintMB | 10 | 6835.670 | — |
| review-32585/MLX-Q8/gpuMJ | 10 | 284562.925 | — |
| review-32585/MLX-Q8/mjPerToken | 10 | 2991.771 | — |
| review-32585/MLX-Q8/p95GapMS | 10 | 14.583 | — |
| review-32585/MLX-Q8/p95MB | 10 | 6663.343 | — |
| review-32585/MLX-Q8/rssMB | 10 | 2701.885 | — |
| review-32585/MLX-Q8/sampledServerMB | 10 | 6845.279 | — |
| review-32585/MLX-Q8/startupWarmMS | 10 | 1301.355 | — |
| review-32585/MLX-Q8/teardownMS | 10 | 66.474 | — |
| review-32585/MLX-Q8/wallMS | 10 | 22265.648 | — |
| review-32585/MLX-VLM/cpuMJ | 10 | 17533.000 | — |
| review-32585/MLX-VLM/decodeTPS | 10 | 68.243 | — |
| review-32585/MLX-VLM/dramMJ | 10 | 51093.500 | — |
| review-32585/MLX-VLM/energyMJ | 10 | 318730.483 | — |
| review-32585/MLX-VLM/firstMS | 10 | 15736.143 | — |
| review-32585/MLX-VLM/footprintMB | 10 | 5037.083 | — |
| review-32585/MLX-VLM/gpuMJ | 10 | 250465.597 | — |
| review-32585/MLX-VLM/mjPerToken | 10 | 2490.082 | — |
| review-32585/MLX-VLM/p95GapMS | 10 | 14.754 | — |
| review-32585/MLX-VLM/p95MB | 10 | 4688.456 | — |
| review-32585/MLX-VLM/rssMB | 10 | 2700.108 | — |
| review-32585/MLX-VLM/sampledServerMB | 10 | 5046.668 | — |
| review-32585/MLX-VLM/startupWarmMS | 10 | 1267.390 | — |
| review-32585/MLX-VLM/teardownMS | 10 | 66.173 | — |
| review-32585/MLX-VLM/wallMS | 10 | 17582.451 | — |
| review-32585/MLX-cache/cpuMJ | 10 | 21610.000 | — |
| review-32585/MLX-cache/decodeTPS | 10 | 58.164 | — |
| review-32585/MLX-cache/dramMJ | 10 | 78290.000 | — |
| review-32585/MLX-cache/energyMJ | 10 | 385455.026 | — |
| review-32585/MLX-cache/firstMS | 10 | 20443.368 | — |
| review-32585/MLX-cache/footprintMB | 10 | 6687.198 | — |
| review-32585/MLX-cache/gpuMJ | 10 | 285385.292 | — |
| review-32585/MLX-cache/mjPerToken | 10 | 3011.367 | — |
| review-32585/MLX-cache/p95GapMS | 10 | 17.284 | — |
| review-32585/MLX-cache/p95MB | 10 | 6514.871 | — |
| review-32585/MLX-cache/rssMB | 10 | 2700.485 | — |
| review-32585/MLX-cache/sampledServerMB | 10 | 6696.799 | — |
| review-32585/MLX-cache/startupWarmMS | 10 | 1269.936 | — |
| review-32585/MLX-cache/teardownMS | 10 | 67.321 | — |
| review-32585/MLX-cache/wallMS | 10 | 22626.326 | — |
| review-32585/MLX-head/cpuMJ | 10 | 16567.500 | — |
| review-32585/MLX-head/decodeTPS | 10 | 84.582 | — |
| review-32585/MLX-head/dramMJ | 10 | 49391.000 | — |
| review-32585/MLX-head/energyMJ | 10 | 316940.252 | — |
| review-32585/MLX-head/firstMS | 10 | 15787.478 | — |
| review-32585/MLX-head/footprintMB | 10 | 5184.335 | — |
| review-32585/MLX-head/gpuMJ | 10 | 250700.375 | — |
| review-32585/MLX-head/mjPerToken | 10 | 2476.096 | — |
| review-32585/MLX-head/p95GapMS | 10 | 11.891 | — |
| review-32585/MLX-head/p95MB | 10 | 4835.667 | — |
| review-32585/MLX-head/rssMB | 10 | 2700.190 | — |
| review-32585/MLX-head/sampledServerMB | 10 | 5193.993 | — |
| review-32585/MLX-head/startupWarmMS | 10 | 1315.873 | — |
| review-32585/MLX-head/teardownMS | 10 | 66.445 | — |
| review-32585/MLX-head/wallMS | 10 | 17282.673 | — |
| review-32585/MetalEngine-BF16/cpuMJ | 10 | 8175.500 | — |
| review-32585/MetalEngine-BF16/decodeTPS | 10 | 78.317 | — |
| review-32585/MetalEngine-BF16/dramMJ | 10 | 23633.500 | — |
| review-32585/MetalEngine-BF16/energyMJ | 10 | 286747.992 | — |
| review-32585/MetalEngine-BF16/firstMS | 10 | 14354.534 | — |
| review-32585/MetalEngine-BF16/footprintMB | 10 | 1282.090 | — |
| review-32585/MetalEngine-BF16/gpuMJ | 10 | 255558.835 | — |
| review-32585/MetalEngine-BF16/mjPerToken | 10 | 2240.219 | — |
| review-32585/MetalEngine-BF16/p95GapMS | 10 | 12.843 | — |
| review-32585/MetalEngine-BF16/p95MB | 10 | 1282.090 | — |
| review-32585/MetalEngine-BF16/rssMB | 10 | 939.762 | — |
| review-32585/MetalEngine-BF16/sampledServerMB | 10 | 1282.090 | — |
| review-32585/MetalEngine-BF16/startupWarmMS | 10 | 643.683 | — |
| review-32585/MetalEngine-BF16/teardownMS | 10 | 13.650 | — |
| review-32585/MetalEngine-BF16/wallMS | 10 | 15976.117 | — |
| review-32585/MetalEngine/cpuMJ | 10 | 7358.000 | — |
| review-32585/MetalEngine/decodeTPS | 10 | 98.030 | — |
| review-32585/MetalEngine/dramMJ | 10 | 20605.000 | — |
| review-32585/MetalEngine/energyMJ | 10 | 283498.959 | — |
| review-32585/MetalEngine/firstMS | 10 | 14162.096 | — |
| review-32585/MetalEngine/footprintMB | 10 | 1626.409 | — |
| review-32585/MetalEngine/gpuMJ | 10 | 255658.377 | — |
| review-32585/MetalEngine/mjPerToken | 10 | 2214.836 | — |
| review-32585/MetalEngine/p95GapMS | 10 | 10.295 | — |
| review-32585/MetalEngine/p95MB | 10 | 1626.409 | — |
| review-32585/MetalEngine/rssMB | 10 | 1283.891 | — |
| review-32585/MetalEngine/sampledServerMB | 10 | 1626.409 | — |
| review-32585/MetalEngine/startupWarmMS | 10 | 1730.836 | — |
| review-32585/MetalEngine/teardownMS | 10 | 14.431 | — |
| review-32585/MetalEngine/wallMS | 10 | 15448.200 | — |
| review-32585/Ollama/cpuMJ | 10 | 20686.500 | — |
| review-32585/Ollama/decodeTPS | 10 | 69.579 | — |
| review-32585/Ollama/dramMJ | 10 | 33318.000 | — |
| review-32585/Ollama/energyMJ | 10 | 623821.987 | — |
| review-32585/Ollama/firstMS | 10 | 33765.184 | — |
| review-32585/Ollama/footprintMB | 10 | 4045.745 | — |
| review-32585/Ollama/gpuMJ | 10 | 569972.987 | — |
| review-32585/Ollama/mjPerToken | 10 | 4873.609 | — |
| review-32585/Ollama/p95GapMS | 10 | 14.509 | — |
| review-32585/Ollama/p95MB | 10 | 3967.814 | — |
| review-32585/Ollama/rssMB | 10 | 2374.885 | — |
| review-32585/Ollama/sampledServerMB | 10 | 4058.451 | — |
| review-32585/Ollama/startupWarmMS | 10 | 816.936 | — |
| review-32585/Ollama/teardownMS | 10 | 11.389 | — |
| review-32585/Ollama/wallMS | 10 | 35584.668 | — |
| review-32585/llama.cpp/cpuMJ | 10 | 110121.500 | — |
| review-32585/llama.cpp/decodeTPS | 10 | 67.420 | — |
| review-32585/llama.cpp/dramMJ | 10 | 40048.500 | — |
| review-32585/llama.cpp/energyMJ | 10 | 442782.490 | — |
| review-32585/llama.cpp/firstMS | 10 | 18455.214 | — |
| review-32585/llama.cpp/footprintMB | 10 | 646.703 | — |
| review-32585/llama.cpp/gpuMJ | 10 | 292597.952 | — |
| review-32585/llama.cpp/mjPerToken | 10 | 3459.238 | — |
| review-32585/llama.cpp/p95GapMS | 10 | 14.917 | — |
| review-32585/llama.cpp/p95MB | 10 | 646.417 | — |
| review-32585/llama.cpp/rssMB | 10 | 2039.775 | — |
| review-32585/llama.cpp/sampledServerMB | 10 | 646.466 | — |
| review-32585/llama.cpp/startupWarmMS | 10 | 749.036 | — |
| review-32585/llama.cpp/teardownMS | 10 | 29.467 | — |
| review-32585/llama.cpp/wallMS | 10 | 20326.286 | — |
| review-4096/MLX-Q8/cpuMJ | 10 | 6296.500 | — |
| review-4096/MLX-Q8/decodeTPS | 10 | 111.024 | — |
| review-4096/MLX-Q8/dramMJ | 10 | 10555.000 | — |
| review-4096/MLX-Q8/energyMJ | 10 | 54743.904 | — |
| review-4096/MLX-Q8/firstMS | 10 | 1872.761 | — |
| review-4096/MLX-Q8/footprintMB | 10 | 4319.956 | — |
| review-4096/MLX-Q8/gpuMJ | 10 | 37633.184 | — |
| review-4096/MLX-Q8/mjPerToken | 10 | 427.687 | — |
| review-4096/MLX-Q8/p95GapMS | 10 | 9.066 | — |
| review-4096/MLX-Q8/p95MB | 10 | 4297.927 | — |
| review-4096/MLX-Q8/rssMB | 10 | 2691.301 | — |
| review-4096/MLX-Q8/sampledServerMB | 10 | 4308.061 | — |
| review-4096/MLX-Q8/startupWarmMS | 10 | 1301.373 | — |
| review-4096/MLX-Q8/teardownMS | 10 | 62.353 | — |
| review-4096/MLX-Q8/wallMS | 10 | 3018.971 | — |
| review-4096/MLX-VLM/cpuMJ | 10 | 5897.500 | — |
| review-4096/MLX-VLM/decodeTPS | 10 | 84.331 | — |
| review-4096/MLX-VLM/dramMJ | 10 | 11863.000 | — |
| review-4096/MLX-VLM/energyMJ | 10 | 52973.407 | — |
| review-4096/MLX-VLM/firstMS | 10 | 1731.316 | — |
| review-4096/MLX-VLM/footprintMB | 10 | 3927.198 | — |
| review-4096/MLX-VLM/gpuMJ | 10 | 35074.037 | — |
| review-4096/MLX-VLM/mjPerToken | 10 | 413.855 | — |
| review-4096/MLX-VLM/p95GapMS | 10 | 12.036 | — |
| review-4096/MLX-VLM/p95MB | 10 | 3918.621 | — |
| review-4096/MLX-VLM/rssMB | 10 | 2693.874 | — |
| review-4096/MLX-VLM/sampledServerMB | 10 | 3936.841 | — |
| review-4096/MLX-VLM/startupWarmMS | 10 | 1264.204 | — |
| review-4096/MLX-VLM/teardownMS | 10 | 64.244 | — |
| review-4096/MLX-VLM/wallMS | 10 | 3237.392 | — |
| review-4096/MLX-cache/cpuMJ | 10 | 6220.500 | — |
| review-4096/MLX-cache/decodeTPS | 10 | 84.506 | — |
| review-4096/MLX-cache/dramMJ | 10 | 12366.500 | — |
| review-4096/MLX-cache/energyMJ | 10 | 56112.976 | — |
| review-4096/MLX-cache/firstMS | 10 | 1872.293 | — |
| review-4096/MLX-cache/footprintMB | 10 | 4150.963 | — |
| review-4096/MLX-cache/gpuMJ | 10 | 37414.819 | — |
| review-4096/MLX-cache/mjPerToken | 10 | 438.383 | — |
| review-4096/MLX-cache/p95GapMS | 10 | 11.921 | — |
| review-4096/MLX-cache/p95MB | 10 | 4150.439 | — |
| review-4096/MLX-cache/rssMB | 10 | 2692.399 | — |
| review-4096/MLX-cache/sampledServerMB | 10 | 4160.638 | — |
| review-4096/MLX-cache/startupWarmMS | 10 | 1267.701 | — |
| review-4096/MLX-cache/teardownMS | 10 | 64.648 | — |
| review-4096/MLX-cache/wallMS | 10 | 3372.498 | — |
| review-4096/MLX-head/cpuMJ | 10 | 5682.500 | — |
| review-4096/MLX-head/decodeTPS | 10 | 110.450 | — |
| review-4096/MLX-head/dramMJ | 10 | 10000.500 | — |
| review-4096/MLX-head/energyMJ | 10 | 50893.165 | — |
| review-4096/MLX-head/firstMS | 10 | 1728.838 | — |
| review-4096/MLX-head/footprintMB | 10 | 4320.365 | — |
| review-4096/MLX-head/gpuMJ | 10 | 35143.126 | — |
| review-4096/MLX-head/mjPerToken | 10 | 397.603 | — |
| review-4096/MLX-head/p95GapMS | 10 | 9.113 | — |
| review-4096/MLX-head/p95MB | 10 | 4062.825 | — |
| review-4096/MLX-head/rssMB | 10 | 2690.310 | — |
| review-4096/MLX-head/sampledServerMB | 10 | 4080.848 | — |
| review-4096/MLX-head/startupWarmMS | 10 | 1294.316 | — |
| review-4096/MLX-head/teardownMS | 10 | 61.907 | — |
| review-4096/MLX-head/wallMS | 10 | 2879.093 | — |
| review-4096/MetalEngine-BF16/cpuMJ | 10 | 1495.500 | — |
| review-4096/MetalEngine-BF16/decodeTPS | 10 | 89.239 | — |
| review-4096/MetalEngine-BF16/dramMJ | 10 | 8175.000 | — |
| review-4096/MetalEngine-BF16/energyMJ | 10 | 42825.658 | — |
| review-4096/MetalEngine-BF16/firstMS | 10 | 1199.404 | — |
| review-4096/MetalEngine-BF16/footprintMB | 10 | 1277.020 | — |
| review-4096/MetalEngine-BF16/gpuMJ | 10 | 33474.152 | — |
| review-4096/MetalEngine-BF16/mjPerToken | 10 | 334.575 | — |
| review-4096/MetalEngine-BF16/p95GapMS | 10 | 11.304 | — |
| review-4096/MetalEngine-BF16/p95MB | 10 | 1275.938 | — |
| review-4096/MetalEngine-BF16/rssMB | 10 | 937.763 | — |
| review-4096/MetalEngine-BF16/sampledServerMB | 10 | 1275.938 | — |
| review-4096/MetalEngine-BF16/startupWarmMS | 10 | 625.547 | — |
| review-4096/MetalEngine-BF16/teardownMS | 10 | 14.620 | — |
| review-4096/MetalEngine-BF16/wallMS | 10 | 2621.736 | — |
| review-4096/MetalEngine/cpuMJ | 10 | 1045.000 | — |
| review-4096/MetalEngine/decodeTPS | 10 | 116.041 | — |
| review-4096/MetalEngine/dramMJ | 10 | 6328.000 | — |
| review-4096/MetalEngine/energyMJ | 10 | 40179.995 | — |
| review-4096/MetalEngine/firstMS | 10 | 1170.706 | — |
| review-4096/MetalEngine/footprintMB | 10 | 1621.330 | — |
| review-4096/MetalEngine/gpuMJ | 10 | 32443.426 | — |
| review-4096/MetalEngine/mjPerToken | 10 | 313.906 | — |
| review-4096/MetalEngine/p95GapMS | 10 | 8.684 | — |
| review-4096/MetalEngine/p95MB | 10 | 1620.265 | — |
| review-4096/MetalEngine/rssMB | 10 | 1281.884 | — |
| review-4096/MetalEngine/sampledServerMB | 10 | 1620.265 | — |
| review-4096/MetalEngine/startupWarmMS | 10 | 1721.380 | — |
| review-4096/MetalEngine/teardownMS | 10 | 15.044 | — |
| review-4096/MetalEngine/wallMS | 10 | 2264.047 | — |
| review-4096/Ollama/cpuMJ | 10 | 4947.500 | — |
| review-4096/Ollama/decodeTPS | 10 | 85.889 | — |
| review-4096/Ollama/dramMJ | 10 | 9526.000 | — |
| review-4096/Ollama/energyMJ | 10 | 77990.824 | — |
| review-4096/Ollama/firstMS | 10 | 3411.550 | — |
| review-4096/Ollama/footprintMB | 10 | 3524.111 | — |
| review-4096/Ollama/gpuMJ | 10 | 63802.517 | — |
| review-4096/Ollama/mjPerToken | 10 | 609.303 | — |
| review-4096/Ollama/p95GapMS | 10 | 11.663 | — |
| review-4096/Ollama/p95MB | 10 | 3524.087 | — |
| review-4096/Ollama/rssMB | 10 | 2372.690 | — |
| review-4096/Ollama/sampledServerMB | 10 | 3536.261 | — |
| review-4096/Ollama/startupWarmMS | 10 | 733.306 | — |
| review-4096/Ollama/teardownMS | 10 | 11.149 | — |
| review-4096/Ollama/wallMS | 10 | 4890.021 | — |
| review-4096/llama.cpp/cpuMJ | 10 | 17189.500 | — |
| review-4096/llama.cpp/decodeTPS | 10 | 82.917 | — |
| review-4096/llama.cpp/dramMJ | 10 | 10100.000 | — |
| review-4096/llama.cpp/energyMJ | 10 | 66652.943 | — |
| review-4096/llama.cpp/firstMS | 10 | 1617.119 | — |
| review-4096/llama.cpp/footprintMB | 10 | 582.281 | — |
| review-4096/llama.cpp/gpuMJ | 10 | 39345.407 | — |
| review-4096/llama.cpp/mjPerToken | 10 | 520.726 | — |
| review-4096/llama.cpp/p95GapMS | 10 | 12.278 | — |
| review-4096/llama.cpp/p95MB | 10 | 582.273 | — |
| review-4096/llama.cpp/rssMB | 10 | 1988.747 | — |
| review-4096/llama.cpp/sampledServerMB | 10 | 582.273 | — |
| review-4096/llama.cpp/startupWarmMS | 10 | 559.353 | — |
| review-4096/llama.cpp/teardownMS | 10 | 24.311 | — |
| review-4096/llama.cpp/wallMS | 10 | 3144.912 | — |
| review-512/MLX-Q8/cpuMJ | 20 | 4896.500 | — |
| review-512/MLX-Q8/decodeTPS | 20 | 114.036 | — |
| review-512/MLX-Q8/dramMJ | 20 | 5411.500 | — |
| review-512/MLX-Q8/energyMJ | 20 | 23373.627 | — |
| review-512/MLX-Q8/firstMS | 20 | 225.801 | — |
| review-512/MLX-Q8/footprintMB | 20 | 4318.424 | — |
| review-512/MLX-Q8/gpuMJ | 20 | 13037.966 | — |
| review-512/MLX-Q8/mjPerToken | 20 | 182.606 | — |
| review-512/MLX-Q8/p95GapMS | 20 | 8.839 | — |
| review-512/MLX-Q8/p95MB | 20 | 3543.674 | — |
| review-512/MLX-Q8/rssMB | 20 | 2690.761 | — |
| review-512/MLX-Q8/sampledServerMB | 20 | 3557.207 | — |
| review-512/MLX-Q8/startupWarmMS | 20 | 1292.168 | — |
| review-512/MLX-Q8/teardownMS | 20 | 63.266 | — |
| review-512/MLX-Q8/wallMS | 20 | 1339.420 | — |
| review-512/MLX-VLM/cpuMJ | 20 | 4741.000 | — |
| review-512/MLX-VLM/decodeTPS | 20 | 86.716 | — |
| review-512/MLX-VLM/dramMJ | 20 | 7247.500 | — |
| review-512/MLX-VLM/energyMJ | 20 | 24790.741 | — |
| review-512/MLX-VLM/firstMS | 20 | 224.274 | — |
| review-512/MLX-VLM/footprintMB | 20 | 3383.397 | — |
| review-512/MLX-VLM/gpuMJ | 20 | 12719.918 | — |
| review-512/MLX-VLM/mjPerToken | 20 | 193.678 | — |
| review-512/MLX-VLM/p95GapMS | 20 | 11.640 | — |
| review-512/MLX-VLM/p95MB | 20 | 3374.009 | — |
| review-512/MLX-VLM/rssMB | 20 | 2691.310 | — |
| review-512/MLX-VLM/sampledServerMB | 20 | 3393.007 | — |
| review-512/MLX-VLM/startupWarmMS | 20 | 1252.944 | — |
| review-512/MLX-VLM/teardownMS | 20 | 64.963 | — |
| review-512/MLX-VLM/wallMS | 20 | 1689.063 | — |
| review-512/MLX-cache/cpuMJ | 20 | 4972.000 | — |
| review-512/MLX-cache/decodeTPS | 20 | 86.513 | — |
| review-512/MLX-cache/dramMJ | 20 | 7231.500 | — |
| review-512/MLX-cache/energyMJ | 20 | 25065.089 | — |
| review-512/MLX-cache/firstMS | 20 | 228.442 | — |
| review-512/MLX-cache/footprintMB | 20 | 3399.986 | — |
| review-512/MLX-cache/gpuMJ | 20 | 12853.065 | — |
| review-512/MLX-cache/mjPerToken | 20 | 195.821 | — |
| review-512/MLX-cache/p95GapMS | 20 | 11.638 | — |
| review-512/MLX-cache/p95MB | 20 | 3392.089 | — |
| review-512/MLX-cache/rssMB | 20 | 2690.408 | — |
| review-512/MLX-cache/sampledServerMB | 20 | 3409.612 | — |
| review-512/MLX-cache/startupWarmMS | 20 | 1253.729 | — |
| review-512/MLX-cache/teardownMS | 20 | 65.151 | — |
| review-512/MLX-cache/wallMS | 20 | 1697.069 | — |
| review-512/MLX-head/cpuMJ | 20 | 4646.000 | — |
| review-512/MLX-head/decodeTPS | 20 | 114.376 | — |
| review-512/MLX-head/dramMJ | 20 | 5422.500 | — |
| review-512/MLX-head/energyMJ | 20 | 23040.058 | — |
| review-512/MLX-head/firstMS | 20 | 221.252 | — |
| review-512/MLX-head/footprintMB | 20 | 4320.406 | — |
| review-512/MLX-head/gpuMJ | 20 | 12926.109 | — |
| review-512/MLX-head/mjPerToken | 20 | 180.000 | — |
| review-512/MLX-head/p95GapMS | 20 | 8.860 | — |
| review-512/MLX-head/p95MB | 20 | 3522.981 | — |
| review-512/MLX-head/rssMB | 20 | 2690.294 | — |
| review-512/MLX-head/sampledServerMB | 20 | 3538.996 | — |
| review-512/MLX-head/startupWarmMS | 20 | 1289.787 | — |
| review-512/MLX-head/teardownMS | 20 | 64.117 | — |
| review-512/MLX-head/wallMS | 20 | 1332.304 | — |
| review-512/MetalEngine-BF16/cpuMJ | 20 | 756.500 | — |
| review-512/MetalEngine-BF16/decodeTPS | 20 | 90.847 | — |
| review-512/MetalEngine-BF16/dramMJ | 20 | 6679.500 | — |
| review-512/MetalEngine-BF16/energyMJ | 20 | 21508.042 | — |
| review-512/MetalEngine-BF16/firstMS | 20 | 141.892 | — |
| review-512/MetalEngine-BF16/footprintMB | 20 | 1275.676 | — |
| review-512/MetalEngine-BF16/gpuMJ | 20 | 14011.615 | — |
| review-512/MetalEngine-BF16/mjPerToken | 20 | 168.032 | — |
| review-512/MetalEngine-BF16/p95GapMS | 20 | 11.090 | — |
| review-512/MetalEngine-BF16/p95MB | 20 | 1275.676 | — |
| review-512/MetalEngine-BF16/rssMB | 20 | 937.443 | — |
| review-512/MetalEngine-BF16/sampledServerMB | 20 | 1275.676 | — |
| review-512/MetalEngine-BF16/startupWarmMS | 20 | 625.026 | — |
| review-512/MetalEngine-BF16/teardownMS | 20 | 14.847 | — |
| review-512/MetalEngine-BF16/wallMS | 20 | 1539.378 | — |
| review-512/MetalEngine/cpuMJ | 20 | 653.500 | — |
| review-512/MetalEngine/decodeTPS | 20 | 118.606 | — |
| review-512/MetalEngine/dramMJ | 20 | 4964.000 | — |
| review-512/MetalEngine/energyMJ | 20 | 19124.507 | — |
| review-512/MetalEngine/firstMS | 20 | 138.600 | — |
| review-512/MetalEngine/footprintMB | 20 | 1619.986 | — |
| review-512/MetalEngine/gpuMJ | 20 | 13433.681 | — |
| review-512/MetalEngine/mjPerToken | 20 | 149.410 | — |
| review-512/MetalEngine/p95GapMS | 20 | 8.518 | — |
| review-512/MetalEngine/p95MB | 20 | 1619.945 | — |
| review-512/MetalEngine/rssMB | 20 | 1281.573 | — |
| review-512/MetalEngine/sampledServerMB | 20 | 1619.986 | — |
| review-512/MetalEngine/startupWarmMS | 20 | 1720.014 | — |
| review-512/MetalEngine/teardownMS | 20 | 15.387 | — |
| review-512/MetalEngine/wallMS | 20 | 1209.238 | — |
| review-512/Ollama/cpuMJ | 20 | 3184.500 | — |
| review-512/Ollama/decodeTPS | 20 | 88.241 | — |
| review-512/Ollama/dramMJ | 20 | 7107.000 | — |
| review-512/Ollama/energyMJ | 20 | 25335.426 | — |
| review-512/Ollama/firstMS | 20 | 426.125 | — |
| review-512/Ollama/footprintMB | 20 | 3080.891 | — |
| review-512/Ollama/gpuMJ | 20 | 15001.359 | — |
| review-512/Ollama/mjPerToken | 20 | 197.933 | — |
| review-512/Ollama/p95GapMS | 20 | 11.346 | — |
| review-512/Ollama/p95MB | 20 | 3080.891 | — |
| review-512/Ollama/rssMB | 20 | 2374.164 | — |
| review-512/Ollama/sampledServerMB | 20 | 3093.360 | — |
| review-512/Ollama/startupWarmMS | 20 | 728.018 | — |
| review-512/Ollama/teardownMS | 20 | 11.147 | — |
| review-512/Ollama/wallMS | 20 | 1864.953 | — |
| review-512/llama.cpp/cpuMJ | 20 | 4629.500 | — |
| review-512/llama.cpp/decodeTPS | 20 | 84.937 | — |
| review-512/llama.cpp/dramMJ | 20 | 7222.000 | — |
| review-512/llama.cpp/energyMJ | 20 | 27447.131 | — |
| review-512/llama.cpp/firstMS | 20 | 209.488 | — |
| review-512/llama.cpp/footprintMB | 20 | 569.805 | — |
| review-512/llama.cpp/gpuMJ | 20 | 15727.285 | — |
| review-512/llama.cpp/mjPerToken | 20 | 214.431 | — |
| review-512/llama.cpp/p95GapMS | 20 | 11.943 | — |
| review-512/llama.cpp/p95MB | 20 | 569.805 | — |
| review-512/llama.cpp/rssMB | 20 | 1975.435 | — |
| review-512/llama.cpp/sampledServerMB | 20 | 569.805 | — |
| review-512/llama.cpp/startupWarmMS | 20 | 598.328 | — |
| review-512/llama.cpp/teardownMS | 20 | 26.815 | — |
| review-512/llama.cpp/wallMS | 20 | 1704.863 | — |
| review-8192/MLX-Q8/cpuMJ | 10 | 7839.500 | — |
| review-8192/MLX-Q8/decodeTPS | 10 | 105.452 | — |
| review-8192/MLX-Q8/dramMJ | 10 | 16975.500 | — |
| review-8192/MLX-Q8/energyMJ | 10 | 92439.403 | — |
| review-8192/MLX-Q8/firstMS | 10 | 3912.027 | — |
| review-8192/MLX-Q8/footprintMB | 10 | 4636.200 | — |
| review-8192/MLX-Q8/gpuMJ | 10 | 67390.692 | — |
| review-8192/MLX-Q8/mjPerToken | 10 | 722.183 | — |
| review-8192/MLX-Q8/p95GapMS | 10 | 9.542 | — |
| review-8192/MLX-Q8/p95MB | 10 | 4626.763 | — |
| review-8192/MLX-Q8/rssMB | 10 | 2692.481 | — |
| review-8192/MLX-Q8/sampledServerMB | 10 | 4645.858 | — |
| review-8192/MLX-Q8/startupWarmMS | 10 | 1301.657 | — |
| review-8192/MLX-Q8/teardownMS | 10 | 62.082 | — |
| review-8192/MLX-Q8/wallMS | 10 | 5116.343 | — |
| review-8192/MLX-VLM/cpuMJ | 10 | 7923.000 | — |
| review-8192/MLX-VLM/decodeTPS | 10 | 81.464 | — |
| review-8192/MLX-VLM/dramMJ | 10 | 16981.000 | — |
| review-8192/MLX-VLM/energyMJ | 10 | 86503.467 | — |
| review-8192/MLX-VLM/firstMS | 10 | 3515.389 | — |
| review-8192/MLX-VLM/footprintMB | 10 | 4027.116 | — |
| review-8192/MLX-VLM/gpuMJ | 10 | 61667.835 | — |
| review-8192/MLX-VLM/mjPerToken | 10 | 675.808 | — |
| review-8192/MLX-VLM/p95GapMS | 10 | 12.383 | — |
| review-8192/MLX-VLM/p95MB | 10 | 3995.069 | — |
| review-8192/MLX-VLM/rssMB | 10 | 2692.653 | — |
| review-8192/MLX-VLM/sampledServerMB | 10 | 4036.783 | — |
| review-8192/MLX-VLM/startupWarmMS | 10 | 1259.267 | — |
| review-8192/MLX-VLM/teardownMS | 10 | 64.849 | — |
| review-8192/MLX-VLM/wallMS | 10 | 5076.411 | — |
| review-8192/MLX-cache/cpuMJ | 10 | 7903.000 | — |
| review-8192/MLX-cache/decodeTPS | 10 | 81.361 | — |
| review-8192/MLX-cache/dramMJ | 10 | 18710.000 | — |
| review-8192/MLX-cache/energyMJ | 10 | 93712.903 | — |
| review-8192/MLX-cache/firstMS | 10 | 3905.778 | — |
| review-8192/MLX-cache/footprintMB | 10 | 4491.226 | — |
| review-8192/MLX-cache/gpuMJ | 10 | 67282.204 | — |
| review-8192/MLX-cache/mjPerToken | 10 | 732.132 | — |
| review-8192/MLX-cache/p95GapMS | 10 | 12.384 | — |
| review-8192/MLX-cache/p95MB | 10 | 4481.789 | — |
| review-8192/MLX-cache/rssMB | 10 | 2694.881 | — |
| review-8192/MLX-cache/sampledServerMB | 10 | 4500.852 | — |
| review-8192/MLX-cache/startupWarmMS | 10 | 1267.948 | — |
| review-8192/MLX-cache/teardownMS | 10 | 65.201 | — |
| review-8192/MLX-cache/wallMS | 10 | 5464.233 | — |
| review-8192/MLX-head/cpuMJ | 10 | 7650.000 | — |
| review-8192/MLX-head/decodeTPS | 10 | 105.775 | — |
| review-8192/MLX-head/dramMJ | 10 | 15201.000 | — |
| review-8192/MLX-head/energyMJ | 10 | 84553.988 | — |
| review-8192/MLX-head/firstMS | 10 | 3516.503 | — |
| review-8192/MLX-head/footprintMB | 10 | 4323.716 | — |
| review-8192/MLX-head/gpuMJ | 10 | 62000.816 | — |
| review-8192/MLX-head/mjPerToken | 10 | 660.578 | — |
| review-8192/MLX-head/p95GapMS | 10 | 9.526 | — |
| review-8192/MLX-head/p95MB | 10 | 4160.556 | — |
| review-8192/MLX-head/rssMB | 10 | 2695.832 | — |
| review-8192/MLX-head/sampledServerMB | 10 | 4187.008 | — |
| review-8192/MLX-head/startupWarmMS | 10 | 1298.674 | — |
| review-8192/MLX-head/teardownMS | 10 | 62.826 | — |
| review-8192/MLX-head/wallMS | 10 | 4717.865 | — |
| review-8192/MetalEngine-BF16/cpuMJ | 10 | 1750.000 | — |
| review-8192/MetalEngine-BF16/decodeTPS | 10 | 87.277 | — |
| review-8192/MetalEngine-BF16/dramMJ | 10 | 9873.000 | — |
| review-8192/MetalEngine-BF16/energyMJ | 10 | 69082.748 | — |
| review-8192/MetalEngine-BF16/firstMS | 10 | 2547.250 | — |
| review-8192/MetalEngine-BF16/footprintMB | 10 | 1280.362 | — |
| review-8192/MetalEngine-BF16/gpuMJ | 10 | 57452.867 | — |
| review-8192/MetalEngine-BF16/mjPerToken | 10 | 539.709 | — |
| review-8192/MetalEngine-BF16/p95GapMS | 10 | 11.532 | — |
| review-8192/MetalEngine-BF16/p95MB | 10 | 1280.362 | — |
| review-8192/MetalEngine-BF16/rssMB | 10 | 937.992 | — |
| review-8192/MetalEngine-BF16/sampledServerMB | 10 | 1280.362 | — |
| review-8192/MetalEngine-BF16/startupWarmMS | 10 | 622.715 | — |
| review-8192/MetalEngine-BF16/teardownMS | 10 | 14.482 | — |
| review-8192/MetalEngine-BF16/wallMS | 10 | 4005.929 | — |
| review-8192/MetalEngine/cpuMJ | 10 | 1519.500 | — |
| review-8192/MetalEngine/decodeTPS | 10 | 112.219 | — |
| review-8192/MetalEngine/dramMJ | 10 | 8025.500 | — |
| review-8192/MetalEngine/energyMJ | 10 | 66913.796 | — |
| review-8192/MetalEngine/firstMS | 10 | 2512.741 | — |
| review-8192/MetalEngine/footprintMB | 10 | 1624.688 | — |
| review-8192/MetalEngine/gpuMJ | 10 | 57163.679 | — |
| review-8192/MetalEngine/mjPerToken | 10 | 522.764 | — |
| review-8192/MetalEngine/p95GapMS | 10 | 8.994 | — |
| review-8192/MetalEngine/p95MB | 10 | 1624.688 | — |
| review-8192/MetalEngine/rssMB | 10 | 1282.146 | — |
| review-8192/MetalEngine/sampledServerMB | 10 | 1624.688 | — |
| review-8192/MetalEngine/startupWarmMS | 10 | 1720.312 | — |
| review-8192/MetalEngine/teardownMS | 10 | 14.566 | — |
| review-8192/MetalEngine/wallMS | 10 | 3646.574 | — |
| review-8192/Ollama/cpuMJ | 10 | 6948.000 | — |
| review-8192/Ollama/decodeTPS | 10 | 83.042 | — |
| review-8192/Ollama/dramMJ | 10 | 12365.000 | — |
| review-8192/Ollama/energyMJ | 10 | 142246.725 | — |
| review-8192/Ollama/firstMS | 10 | 7053.281 | — |
| review-8192/Ollama/footprintMB | 10 | 3641.421 | — |
| review-8192/Ollama/gpuMJ | 10 | 122933.725 | — |
| review-8192/Ollama/mjPerToken | 10 | 1111.303 | — |
| review-8192/Ollama/p95GapMS | 10 | 12.035 | — |
| review-8192/Ollama/p95MB | 10 | 3626.986 | — |
| review-8192/Ollama/rssMB | 10 | 2375.221 | — |
| review-8192/Ollama/sampledServerMB | 10 | 3654.045 | — |
| review-8192/Ollama/startupWarmMS | 10 | 743.670 | — |
| review-8192/Ollama/teardownMS | 10 | 10.849 | — |
| review-8192/Ollama/wallMS | 10 | 8582.247 | — |
| review-8192/llama.cpp/cpuMJ | 10 | 28433.500 | — |
| review-8192/llama.cpp/decodeTPS | 10 | 80.250 | — |
| review-8192/llama.cpp/dramMJ | 10 | 13681.000 | — |
| review-8192/llama.cpp/energyMJ | 10 | 109218.072 | — |
| review-8192/llama.cpp/firstMS | 10 | 3435.606 | — |
| review-8192/llama.cpp/footprintMB | 10 | 591.072 | — |
| review-8192/llama.cpp/gpuMJ | 10 | 67103.572 | — |
| review-8192/llama.cpp/mjPerToken | 10 | 853.266 | — |
| review-8192/llama.cpp/p95GapMS | 10 | 12.646 | — |
| review-8192/llama.cpp/p95MB | 10 | 590.998 | — |
| review-8192/llama.cpp/rssMB | 10 | 1996.603 | — |
| review-8192/llama.cpp/sampledServerMB | 10 | 591.055 | — |
| review-8192/llama.cpp/startupWarmMS | 10 | 554.510 | — |
| review-8192/llama.cpp/teardownMS | 10 | 25.167 | — |
| review-8192/llama.cpp/wallMS | 10 | 5016.116 | — |
| screen-highlight/MLX-Q8/cpuMJ | 10 | 1539.500 | — |
| screen-highlight/MLX-Q8/dramMJ | 10 | 3903.000 | — |
| screen-highlight/MLX-Q8/energyMJ | 10 | 25665.894 | — |
| screen-highlight/MLX-Q8/footprintMB | 10 | 5130.923 | — |
| screen-highlight/MLX-Q8/gpuMJ | 10 | 20241.894 | — |
| screen-highlight/MLX-Q8/p95MB | 10 | 5122.502 | — |
| screen-highlight/MLX-Q8/rssMB | 10 | 2926.936 | — |
| screen-highlight/MLX-Q8/sampledServerMB | 10 | 5140.606 | — |
| screen-highlight/MLX-Q8/startupWarmMS | 10 | 1292.346 | — |
| screen-highlight/MLX-Q8/successfulWallMS | 10 | 1418.945 | — |
| screen-highlight/MLX-Q8/teardownMS | 10 | 65.107 | — |
| screen-highlight/MLX-Q8/wallMS | 10 | 1418.945 | — |
| screen-highlight/MLX-VLM/cpuMJ | 10 | 1458.500 | — |
| screen-highlight/MLX-VLM/dramMJ | 10 | 3771.500 | — |
| screen-highlight/MLX-VLM/energyMJ | 10 | 24995.654 | — |
| screen-highlight/MLX-VLM/footprintMB | 10 | 4853.656 | — |
| screen-highlight/MLX-VLM/gpuMJ | 10 | 19777.205 | — |
| screen-highlight/MLX-VLM/p95MB | 10 | 4845.235 | — |
| screen-highlight/MLX-VLM/rssMB | 10 | 2924.487 | — |
| screen-highlight/MLX-VLM/sampledServerMB | 10 | 4863.332 | — |
| screen-highlight/MLX-VLM/startupWarmMS | 10 | 1252.729 | — |
| screen-highlight/MLX-VLM/successfulWallMS | 10 | 1389.472 | — |
| screen-highlight/MLX-VLM/teardownMS | 10 | 68.087 | — |
| screen-highlight/MLX-VLM/wallMS | 10 | 1389.472 | — |
| screen-highlight/MetalEngine/cpuMJ | 10 | 915.000 | — |
| screen-highlight/MetalEngine/dramMJ | 10 | 1802.500 | — |
| screen-highlight/MetalEngine/energyMJ | 10 | 22623.367 | — |
| screen-highlight/MetalEngine/footprintMB | 10 | 1603.831 | — |
| screen-highlight/MetalEngine/gpuMJ | 10 | 19891.375 | — |
| screen-highlight/MetalEngine/p95MB | 10 | 1553.688 | — |
| screen-highlight/MetalEngine/rssMB | 10 | 1133.978 | — |
| screen-highlight/MetalEngine/sampledServerMB | 10 | 1553.737 | — |
| screen-highlight/MetalEngine/startupWarmMS | 10 | 623.143 | — |
| screen-highlight/MetalEngine/successfulWallMS | 10 | 1196.088 | — |
| screen-highlight/MetalEngine/teardownMS | 10 | 11.979 | — |
| screen-highlight/MetalEngine/wallMS | 10 | 1196.088 | — |
| screen-highlight/Ollama/cpuMJ | 10 | 2321.000 | — |
| screen-highlight/Ollama/dramMJ | 10 | 3119.500 | — |
| screen-highlight/Ollama/energyMJ | 10 | 54824.480 | — |
| screen-highlight/Ollama/footprintMB | 10 | 4486.622 | — |
| screen-highlight/Ollama/gpuMJ | 10 | 49285.598 | — |
| screen-highlight/Ollama/p95MB | 10 | 4486.622 | — |
| screen-highlight/Ollama/rssMB | 10 | 2504.098 | — |
| screen-highlight/Ollama/sampledServerMB | 10 | 4499.214 | — |
| screen-highlight/Ollama/startupWarmMS | 10 | 794.607 | — |
| screen-highlight/Ollama/successfulWallMS | 10 | 3130.394 | — |
| screen-highlight/Ollama/teardownMS | 10 | 11.404 | — |
| screen-highlight/Ollama/wallMS | 10 | 3130.394 | — |
| screen-highlight/llama.cpp/cpuMJ | 10 | 8268.500 | — |
| screen-highlight/llama.cpp/dramMJ | 10 | 4013.500 | — |
| screen-highlight/llama.cpp/energyMJ | 10 | 47309.443 | — |
| screen-highlight/llama.cpp/footprintMB | 10 | 1396.100 | — |
| screen-highlight/llama.cpp/gpuMJ | 10 | 34988.943 | — |
| screen-highlight/llama.cpp/p95MB | 10 | 1395.592 | — |
| screen-highlight/llama.cpp/rssMB | 10 | 2802.950 | — |
| screen-highlight/llama.cpp/sampledServerMB | 10 | 1396.084 | — |
| screen-highlight/llama.cpp/startupWarmMS | 10 | 811.408 | — |
| screen-highlight/llama.cpp/successfulWallMS | 10 | 2023.863 | — |
| screen-highlight/llama.cpp/teardownMS | 10 | 30.601 | — |
| screen-highlight/llama.cpp/wallMS | 10 | 2023.863 | — |
| shapes1024/MLX-Q8/cpuMJ | 10 | 1215.000 | — |
| shapes1024/MLX-Q8/dramMJ | 10 | 2023.000 | — |
| shapes1024/MLX-Q8/energyMJ | 10 | 13740.063 | — |
| shapes1024/MLX-Q8/footprintMB | 10 | 4853.787 | — |
| shapes1024/MLX-Q8/gpuMJ | 10 | 10461.362 | — |
| shapes1024/MLX-Q8/p95MB | 10 | 4853.787 | — |
| shapes1024/MLX-Q8/rssMB | 10 | 2738.758 | — |
| shapes1024/MLX-Q8/sampledServerMB | 10 | 4863.397 | — |
| shapes1024/MLX-Q8/startupWarmMS | 10 | 1294.555 | — |
| shapes1024/MLX-Q8/successfulWallMS | 10 | 769.535 | — |
| shapes1024/MLX-Q8/teardownMS | 10 | 62.556 | — |
| shapes1024/MLX-Q8/wallMS | 10 | 769.535 | — |
| shapes1024/MLX-VLM/cpuMJ | 10 | 1182.000 | — |
| shapes1024/MLX-VLM/dramMJ | 10 | 2162.000 | — |
| shapes1024/MLX-VLM/energyMJ | 10 | 13571.166 | — |
| shapes1024/MLX-VLM/footprintMB | 10 | 4702.670 | — |
| shapes1024/MLX-VLM/gpuMJ | 10 | 10210.166 | — |
| shapes1024/MLX-VLM/p95MB | 10 | 4702.670 | — |
| shapes1024/MLX-VLM/rssMB | 10 | 2739.560 | — |
| shapes1024/MLX-VLM/sampledServerMB | 10 | 4712.296 | — |
| shapes1024/MLX-VLM/startupWarmMS | 10 | 1247.488 | — |
| shapes1024/MLX-VLM/successfulWallMS | 10 | 784.593 | — |
| shapes1024/MLX-VLM/teardownMS | 10 | 63.779 | — |
| shapes1024/MLX-VLM/wallMS | 10 | 784.593 | — |
| shapes1024/MetalEngine/cpuMJ | 10 | 551.000 | — |
| shapes1024/MetalEngine/dramMJ | 10 | 1415.500 | — |
| shapes1024/MetalEngine/energyMJ | 10 | 11987.478 | — |
| shapes1024/MetalEngine/footprintMB | 10 | 1360.095 | — |
| shapes1024/MetalEngine/gpuMJ | 10 | 10023.454 | — |
| shapes1024/MetalEngine/p95MB | 10 | 1354.852 | — |
| shapes1024/MetalEngine/rssMB | 10 | 1065.714 | — |
| shapes1024/MetalEngine/sampledServerMB | 10 | 1354.860 | — |
| shapes1024/MetalEngine/startupWarmMS | 10 | 622.657 | — |
| shapes1024/MetalEngine/successfulWallMS | 10 | 686.195 | — |
| shapes1024/MetalEngine/teardownMS | 10 | 11.800 | — |
| shapes1024/MetalEngine/wallMS | 10 | 686.195 | — |
| shapes1024/Ollama/cpuMJ | 10 | 1310.000 | — |
| shapes1024/Ollama/dramMJ | 10 | 1781.500 | — |
| shapes1024/Ollama/energyMJ | 10 | 29472.455 | — |
| shapes1024/Ollama/footprintMB | 10 | 4210.224 | — |
| shapes1024/Ollama/gpuMJ | 10 | 26392.937 | — |
| shapes1024/Ollama/p95MB | 10 | 4210.224 | — |
| shapes1024/Ollama/rssMB | 10 | 2421.572 | — |
| shapes1024/Ollama/sampledServerMB | 10 | 4222.693 | — |
| shapes1024/Ollama/startupWarmMS | 10 | 728.339 | — |
| shapes1024/Ollama/successfulWallMS | 10 | 1556.377 | — |
| shapes1024/Ollama/teardownMS | 10 | 10.970 | — |
| shapes1024/Ollama/wallMS | 10 | 1556.377 | — |
| shapes1024/llama.cpp/cpuMJ | 10 | 3606.000 | — |
| shapes1024/llama.cpp/dramMJ | 10 | 2187.000 | — |
| shapes1024/llama.cpp/energyMJ | 10 | 19337.535 | — |
| shapes1024/llama.cpp/footprintMB | 10 | 1350.708 | — |
| shapes1024/llama.cpp/gpuMJ | 10 | 13520.901 | — |
| shapes1024/llama.cpp/p95MB | 10 | 1350.692 | — |
| shapes1024/llama.cpp/rssMB | 10 | 2757.329 | — |
| shapes1024/llama.cpp/sampledServerMB | 10 | 1350.700 | — |
| shapes1024/llama.cpp/startupWarmMS | 10 | 708.890 | — |
| shapes1024/llama.cpp/successfulWallMS | 10 | 906.140 | — |
| shapes1024/llama.cpp/teardownMS | 10 | 30.559 | — |
| shapes1024/llama.cpp/wallMS | 10 | 906.140 | — |
| speech/native/1/firstMS | 10 | 35.324 | — |
| speech/native/1/gapMS | 10 | 0.000 | — |
| speech/native/1/realtime | 10 | 5.935 | — |
| speech/native/1/seconds | 10 | 0.619 | — |
| speech/native/10/firstMS | 10 | 45.659 | — |
| speech/native/10/gapMS | 10 | 0.000 | — |
| speech/native/10/realtime | 10 | 6.091 | — |
| speech/native/10/seconds | 10 | 2.365 | — |
| speech/native/11/firstMS | 10 | 45.469 | — |
| speech/native/11/gapMS | 10 | 0.000 | — |
| speech/native/11/realtime | 10 | 6.094 | — |
| speech/native/11/seconds | 10 | 2.680 | — |
| speech/native/12/firstMS | 10 | 53.047 | — |
| speech/native/12/gapMS | 10 | 0.000 | — |
| speech/native/12/realtime | 10 | 6.147 | — |
| speech/native/12/seconds | 10 | 3.571 | — |
| speech/native/2/firstMS | 10 | 35.523 | — |
| speech/native/2/gapMS | 10 | 0.000 | — |
| speech/native/2/realtime | 10 | 5.939 | — |
| speech/native/2/seconds | 10 | 0.617 | — |
| speech/native/3/firstMS | 10 | 35.555 | — |
| speech/native/3/gapMS | 10 | 0.000 | — |
| speech/native/3/realtime | 10 | 5.865 | — |
| speech/native/3/seconds | 10 | 0.503 | — |
| speech/native/4/firstMS | 10 | 35.373 | — |
| speech/native/4/gapMS | 10 | 0.000 | — |
| speech/native/4/realtime | 10 | 5.855 | — |
| speech/native/4/seconds | 10 | 0.468 | — |
| speech/native/5/firstMS | 10 | 35.280 | — |
| speech/native/5/gapMS | 10 | 0.000 | — |
| speech/native/5/realtime | 10 | 5.829 | — |
| speech/native/5/seconds | 10 | 0.446 | — |
| speech/native/6/firstMS | 10 | 35.485 | — |
| speech/native/6/gapMS | 10 | 0.000 | — |
| speech/native/6/realtime | 10 | 5.845 | — |
| speech/native/6/seconds | 10 | 0.492 | — |
| speech/native/7/firstMS | 10 | 35.294 | — |
| speech/native/7/gapMS | 10 | 0.000 | — |
| speech/native/7/realtime | 10 | 5.748 | — |
| speech/native/7/seconds | 10 | 0.388 | — |
| speech/native/8/firstMS | 10 | 35.952 | — |
| speech/native/8/gapMS | 10 | 0.000 | — |
| speech/native/8/realtime | 10 | 6.033 | — |
| speech/native/8/seconds | 10 | 0.917 | — |
| speech/native/9/firstMS | 10 | 36.366 | — |
| speech/native/9/gapMS | 10 | 0.000 | — |
| speech/native/9/realtime | 10 | 6.084 | — |
| speech/native/9/seconds | 10 | 1.233 | — |
| speech/ollama/1/firstMS | 10 | 70.957 | — |
| speech/ollama/1/gapMS | 10 | 0.000 | — |
| speech/ollama/1/realtime | 10 | 5.217 | — |
| speech/ollama/1/seconds | 10 | 0.682 | — |
| speech/ollama/10/firstMS | 10 | 96.900 | — |
| speech/ollama/10/gapMS | 10 | 0.000 | — |
| speech/ollama/10/realtime | 10 | 5.511 | — |
| speech/ollama/10/seconds | 10 | 2.623 | — |
| speech/ollama/11/firstMS | 10 | 97.789 | — |
| speech/ollama/11/gapMS | 10 | 0.000 | — |
| speech/ollama/11/realtime | 10 | 5.545 | — |
| speech/ollama/11/seconds | 10 | 2.975 | — |
| speech/ollama/12/firstMS | 10 | 122.907 | — |
| speech/ollama/12/gapMS | 10 | 0.000 | — |
| speech/ollama/12/realtime | 10 | 5.558 | — |
| speech/ollama/12/seconds | 10 | 4.023 | — |
| speech/ollama/2/firstMS | 10 | 70.869 | — |
| speech/ollama/2/gapMS | 10 | 0.000 | — |
| speech/ollama/2/realtime | 10 | 5.230 | — |
| speech/ollama/2/seconds | 10 | 0.699 | — |
| speech/ollama/3/firstMS | 10 | 70.474 | — |
| speech/ollama/3/gapMS | 10 | 0.000 | — |
| speech/ollama/3/realtime | 10 | 5.099 | — |
| speech/ollama/3/seconds | 10 | 0.590 | — |
| speech/ollama/4/firstMS | 10 | 70.520 | — |
| speech/ollama/4/gapMS | 10 | 0.000 | — |
| speech/ollama/4/realtime | 10 | 5.075 | — |
| speech/ollama/4/seconds | 10 | 0.538 | — |
| speech/ollama/5/firstMS | 10 | 70.222 | — |
| speech/ollama/5/gapMS | 10 | 0.000 | — |
| speech/ollama/5/realtime | 10 | 5.079 | — |
| speech/ollama/5/seconds | 10 | 0.532 | — |
| speech/ollama/6/firstMS | 10 | 70.658 | — |
| speech/ollama/6/gapMS | 10 | 0.000 | — |
| speech/ollama/6/realtime | 10 | 5.078 | — |
| speech/ollama/6/seconds | 10 | 0.537 | — |
| speech/ollama/7/firstMS | 10 | 70.544 | — |
| speech/ollama/7/gapMS | 10 | 0.000 | — |
| speech/ollama/7/realtime | 10 | 4.972 | — |
| speech/ollama/7/seconds | 10 | 0.482 | — |
| speech/ollama/8/firstMS | 10 | 71.089 | — |
| speech/ollama/8/gapMS | 10 | 0.000 | — |
| speech/ollama/8/realtime | 10 | 5.404 | — |
| speech/ollama/8/seconds | 10 | 1.102 | — |
| speech/ollama/9/firstMS | 10 | 71.599 | — |
| speech/ollama/9/gapMS | 10 | 0.000 | — |
| speech/ollama/9/realtime | 10 | 5.462 | — |
| speech/ollama/9/seconds | 10 | 1.354 | — |
| spoken-jpeg/MLX-Q8/cpuMJ | 10 | 1630.000 | — |
| spoken-jpeg/MLX-Q8/dramMJ | 10 | 3924.500 | — |
| spoken-jpeg/MLX-Q8/energyMJ | 10 | 26230.785 | — |
| spoken-jpeg/MLX-Q8/footprintMB | 10 | 5183.106 | — |
| spoken-jpeg/MLX-Q8/gpuMJ | 10 | 20702.881 | — |
| spoken-jpeg/MLX-Q8/p95MB | 10 | 5174.685 | — |
| spoken-jpeg/MLX-Q8/rssMB | 10 | 2934.972 | — |
| spoken-jpeg/MLX-Q8/sampledServerMB | 10 | 5192.724 | — |
| spoken-jpeg/MLX-Q8/startupWarmMS | 10 | 1279.842 | — |
| spoken-jpeg/MLX-Q8/successfulWallMS | 10 | 1462.769 | — |
| spoken-jpeg/MLX-Q8/teardownMS | 10 | 65.438 | — |
| spoken-jpeg/MLX-Q8/wallMS | 10 | 1462.769 | — |
| spoken-jpeg/MLX-VLM/cpuMJ | 10 | 1624.000 | — |
| spoken-jpeg/MLX-VLM/dramMJ | 10 | 3841.500 | — |
| spoken-jpeg/MLX-VLM/energyMJ | 10 | 25816.508 | — |
| spoken-jpeg/MLX-VLM/footprintMB | 10 | 4908.551 | — |
| spoken-jpeg/MLX-VLM/gpuMJ | 10 | 20306.316 | — |
| spoken-jpeg/MLX-VLM/p95MB | 10 | 4900.130 | — |
| spoken-jpeg/MLX-VLM/rssMB | 10 | 2935.521 | — |
| spoken-jpeg/MLX-VLM/sampledServerMB | 10 | 4918.169 | — |
| spoken-jpeg/MLX-VLM/startupWarmMS | 10 | 1257.456 | — |
| spoken-jpeg/MLX-VLM/successfulWallMS | 10 | 1434.772 | — |
| spoken-jpeg/MLX-VLM/teardownMS | 10 | 69.304 | — |
| spoken-jpeg/MLX-VLM/wallMS | 10 | 1434.772 | — |
| spoken-jpeg/MetalEngine/cpuMJ | 10 | 1451.500 | — |
| spoken-jpeg/MetalEngine/dramMJ | 10 | 1858.500 | — |
| spoken-jpeg/MetalEngine/energyMJ | 10 | 23830.917 | — |
| spoken-jpeg/MetalEngine/footprintMB | 10 | 1654.606 | — |
| spoken-jpeg/MetalEngine/gpuMJ | 10 | 20433.727 | — |
| spoken-jpeg/MetalEngine/p95MB | 10 | 1597.262 | — |
| spoken-jpeg/MetalEngine/rssMB | 10 | 1397.047 | — |
| spoken-jpeg/MetalEngine/sampledServerMB | 10 | 1597.295 | — |
| spoken-jpeg/MetalEngine/startupWarmMS | 10 | 622.174 | — |
| spoken-jpeg/MetalEngine/successfulWallMS | 10 | 1268.915 | — |
| spoken-jpeg/MetalEngine/teardownMS | 10 | 12.652 | — |
| spoken-jpeg/MetalEngine/wallMS | 10 | 1268.915 | — |
| spoken-jpeg/Ollama/cpuMJ | 10 | 2614.500 | — |
| spoken-jpeg/Ollama/dramMJ | 10 | 3206.000 | — |
| spoken-jpeg/Ollama/energyMJ | 10 | 56315.262 | — |
| spoken-jpeg/Ollama/footprintMB | 10 | 4477.087 | — |
| spoken-jpeg/Ollama/gpuMJ | 10 | 50614.445 | — |
| spoken-jpeg/Ollama/p95MB | 10 | 4477.087 | — |
| spoken-jpeg/Ollama/rssMB | 10 | 2512.527 | — |
| spoken-jpeg/Ollama/sampledServerMB | 10 | 4490.793 | — |
| spoken-jpeg/Ollama/startupWarmMS | 10 | 737.673 | — |
| spoken-jpeg/Ollama/successfulWallMS | 10 | 3191.226 | — |
| spoken-jpeg/Ollama/teardownMS | 10 | 11.122 | — |
| spoken-jpeg/Ollama/wallMS | 10 | 3191.226 | — |
| spoken-jpeg/llama.cpp/cpuMJ | 10 | 11119.000 | — |
| spoken-jpeg/llama.cpp/dramMJ | 10 | 4078.500 | — |
| spoken-jpeg/llama.cpp/energyMJ | 10 | 51084.040 | — |
| spoken-jpeg/llama.cpp/footprintMB | 10 | 1399.229 | — |
| spoken-jpeg/llama.cpp/gpuMJ | 10 | 35559.926 | — |
| spoken-jpeg/llama.cpp/p95MB | 10 | 1398.713 | — |
| spoken-jpeg/llama.cpp/rssMB | 10 | 2806.850 | — |
| spoken-jpeg/llama.cpp/sampledServerMB | 10 | 1399.205 | — |
| spoken-jpeg/llama.cpp/startupWarmMS | 10 | 744.380 | — |
| spoken-jpeg/llama.cpp/successfulWallMS | 10 | 2082.006 | — |
| spoken-jpeg/llama.cpp/teardownMS | 10 | 30.598 | — |
| spoken-jpeg/llama.cpp/wallMS | 10 | 2082.006 | — |
| text-code/MLX-Q8/cpuMJ | 20 | 4679.500 | — |
| text-code/MLX-Q8/decodeTPS | 20 | 115.106 | — |
| text-code/MLX-Q8/dramMJ | 20 | 4997.500 | — |
| text-code/MLX-Q8/energyMJ | 20 | 19710.123 | — |
| text-code/MLX-Q8/firstMS | 20 | 36.924 | — |
| text-code/MLX-Q8/footprintMB | 20 | 4320.111 | — |
| text-code/MLX-Q8/gpuMJ | 20 | 9998.959 | — |
| text-code/MLX-Q8/mjPerToken | 20 | 153.985 | — |
| text-code/MLX-Q8/p95GapMS | 20 | 8.765 | — |
| text-code/MLX-Q8/p95MB | 20 | 2724.146 | — |
| text-code/MLX-Q8/rssMB | 20 | 2691.957 | — |
| text-code/MLX-Q8/sampledServerMB | 20 | 2794.573 | — |
| text-code/MLX-Q8/startupWarmMS | 20 | 1289.468 | — |
| text-code/MLX-Q8/teardownMS | 20 | 66.915 | — |
| text-code/MLX-Q8/wallMS | 20 | 1140.949 | — |
| text-code/MLX-VLM/cpuMJ | 20 | 4605.000 | — |
| text-code/MLX-VLM/decodeTPS | 20 | 87.295 | — |
| text-code/MLX-VLM/dramMJ | 20 | 6828.000 | — |
| text-code/MLX-VLM/energyMJ | 20 | 21172.367 | — |
| text-code/MLX-VLM/firstMS | 20 | 40.326 | — |
| text-code/MLX-VLM/footprintMB | 20 | 2656.832 | — |
| text-code/MLX-VLM/gpuMJ | 20 | 9735.193 | — |
| text-code/MLX-VLM/mjPerToken | 20 | 165.409 | — |
| text-code/MLX-VLM/p95GapMS | 20 | 11.555 | — |
| text-code/MLX-VLM/p95MB | 20 | 2575.830 | — |
| text-code/MLX-VLM/rssMB | 20 | 2689.303 | — |
| text-code/MLX-VLM/sampledServerMB | 20 | 2648.911 | — |
| text-code/MLX-VLM/startupWarmMS | 20 | 1258.856 | — |
| text-code/MLX-VLM/teardownMS | 20 | 64.872 | — |
| text-code/MLX-VLM/wallMS | 20 | 1495.382 | — |
| text-code/MLX-cache/cpuMJ | 20 | 4819.500 | — |
| text-code/MLX-cache/decodeTPS | 20 | 86.947 | — |
| text-code/MLX-cache/dramMJ | 20 | 6832.500 | — |
| text-code/MLX-cache/energyMJ | 20 | 21520.225 | — |
| text-code/MLX-cache/firstMS | 20 | 40.581 | — |
| text-code/MLX-cache/footprintMB | 20 | 2656.758 | — |
| text-code/MLX-cache/gpuMJ | 20 | 9801.851 | — |
| text-code/MLX-cache/mjPerToken | 20 | 168.127 | — |
| text-code/MLX-cache/p95GapMS | 20 | 11.562 | — |
| text-code/MLX-cache/p95MB | 20 | 2578.279 | — |
| text-code/MLX-cache/rssMB | 20 | 2693.202 | — |
| text-code/MLX-cache/sampledServerMB | 20 | 2648.567 | — |
| text-code/MLX-cache/startupWarmMS | 20 | 1256.372 | — |
| text-code/MLX-cache/teardownMS | 20 | 65.108 | — |
| text-code/MLX-cache/wallMS | 20 | 1501.398 | — |
| text-code/MLX-head/cpuMJ | 20 | 4481.500 | — |
| text-code/MLX-head/decodeTPS | 20 | 115.649 | — |
| text-code/MLX-head/dramMJ | 20 | 4995.500 | — |
| text-code/MLX-head/energyMJ | 20 | 19404.348 | — |
| text-code/MLX-head/firstMS | 20 | 36.220 | — |
| text-code/MLX-head/footprintMB | 20 | 4320.349 | — |
| text-code/MLX-head/gpuMJ | 20 | 9911.572 | — |
| text-code/MLX-head/mjPerToken | 20 | 151.596 | — |
| text-code/MLX-head/p95GapMS | 20 | 8.693 | — |
| text-code/MLX-head/p95MB | 20 | 2723.409 | — |
| text-code/MLX-head/rssMB | 20 | 2689.819 | — |
| text-code/MLX-head/sampledServerMB | 20 | 2795.531 | — |
| text-code/MLX-head/startupWarmMS | 20 | 1292.923 | — |
| text-code/MLX-head/teardownMS | 20 | 63.282 | — |
| text-code/MLX-head/wallMS | 20 | 1134.621 | — |
| text-code/MetalEngine-BF16/cpuMJ | 20 | 717.000 | — |
| text-code/MetalEngine-BF16/decodeTPS | 20 | 90.494 | — |
| text-code/MetalEngine-BF16/dramMJ | 20 | 6547.000 | — |
| text-code/MetalEngine-BF16/energyMJ | 20 | 19481.754 | — |
| text-code/MetalEngine-BF16/firstMS | 20 | 39.870 | — |
| text-code/MetalEngine-BF16/footprintMB | 20 | 1183.549 | — |
| text-code/MetalEngine-BF16/gpuMJ | 20 | 12168.087 | — |
| text-code/MetalEngine-BF16/mjPerToken | 20 | 152.201 | — |
| text-code/MetalEngine-BF16/p95GapMS | 20 | 11.174 | — |
| text-code/MetalEngine-BF16/p95MB | 20 | 1182.762 | — |
| text-code/MetalEngine-BF16/rssMB | 20 | 936.919 | — |
| text-code/MetalEngine-BF16/sampledServerMB | 20 | 1182.762 | — |
| text-code/MetalEngine-BF16/startupWarmMS | 20 | 623.967 | — |
| text-code/MetalEngine-BF16/teardownMS | 20 | 14.601 | — |
| text-code/MetalEngine-BF16/wallMS | 20 | 1443.347 | — |
| text-code/MetalEngine/cpuMJ | 20 | 590.000 | — |
| text-code/MetalEngine/decodeTPS | 20 | 118.249 | — |
| text-code/MetalEngine/dramMJ | 20 | 4833.000 | — |
| text-code/MetalEngine/energyMJ | 20 | 17024.114 | — |
| text-code/MetalEngine/firstMS | 20 | 37.287 | — |
| text-code/MetalEngine/footprintMB | 20 | 1527.875 | — |
| text-code/MetalEngine/gpuMJ | 20 | 11576.287 | — |
| text-code/MetalEngine/mjPerToken | 20 | 133.001 | — |
| text-code/MetalEngine/p95GapMS | 20 | 8.549 | — |
| text-code/MetalEngine/p95MB | 20 | 1527.072 | — |
| text-code/MetalEngine/rssMB | 20 | 1281.032 | — |
| text-code/MetalEngine/sampledServerMB | 20 | 1527.072 | — |
| text-code/MetalEngine/startupWarmMS | 20 | 1714.503 | — |
| text-code/MetalEngine/teardownMS | 20 | 16.066 | — |
| text-code/MetalEngine/wallMS | 20 | 1111.313 | — |
| text-code/Ollama/cpuMJ | 20 | 2980.500 | — |
| text-code/Ollama/decodeTPS | 20 | 88.884 | — |
| text-code/Ollama/dramMJ | 20 | 6859.500 | — |
| text-code/Ollama/energyMJ | 20 | 18822.624 | — |
| text-code/Ollama/firstMS | 20 | 52.291 | — |
| text-code/Ollama/footprintMB | 20 | 2738.785 | — |
| text-code/Ollama/gpuMJ | 20 | 8962.056 | — |
| text-code/Ollama/mjPerToken | 20 | 147.052 | — |
| text-code/Ollama/p95GapMS | 20 | 11.281 | — |
| text-code/Ollama/p95MB | 20 | 2575.297 | — |
| text-code/Ollama/rssMB | 20 | 2374.001 | — |
| text-code/Ollama/sampledServerMB | 20 | 2688.921 | — |
| text-code/Ollama/startupWarmMS | 20 | 730.604 | — |
| text-code/Ollama/teardownMS | 20 | 11.021 | — |
| text-code/Ollama/wallMS | 20 | 1480.817 | — |
| text-code/llama.cpp/cpuMJ | 20 | 1620.500 | — |
| text-code/llama.cpp/decodeTPS | 20 | 85.471 | — |
| text-code/llama.cpp/dramMJ | 20 | 6879.000 | — |
| text-code/llama.cpp/energyMJ | 20 | 21606.004 | — |
| text-code/llama.cpp/firstMS | 20 | 59.289 | — |
| text-code/llama.cpp/footprintMB | 20 | 557.083 | — |
| text-code/llama.cpp/gpuMJ | 20 | 13195.265 | — |
| text-code/llama.cpp/mjPerToken | 20 | 168.797 | — |
| text-code/llama.cpp/p95GapMS | 20 | 11.802 | — |
| text-code/llama.cpp/p95MB | 20 | 557.083 | — |
| text-code/llama.cpp/rssMB | 20 | 1963.213 | — |
| text-code/llama.cpp/sampledServerMB | 20 | 557.083 | — |
| text-code/llama.cpp/startupWarmMS | 20 | 559.055 | — |
| text-code/llama.cpp/teardownMS | 20 | 24.561 | — |
| text-code/llama.cpp/wallMS | 20 | 1545.400 | — |
| text-control/MLX-Q8/cpuMJ | 20 | 164.000 | — |
| text-control/MLX-Q8/dramMJ | 20 | 164.000 | — |
| text-control/MLX-Q8/energyMJ | 20 | 792.730 | — |
| text-control/MLX-Q8/firstMS | 20 | 35.993 | — |
| text-control/MLX-Q8/footprintMB | 20 | 4318.448 | — |
| text-control/MLX-Q8/gpuMJ | 20 | 465.199 | — |
| text-control/MLX-Q8/p95MB | 20 | 2774.338 | — |
| text-control/MLX-Q8/rssMB | 20 | 2690.286 | — |
| text-control/MLX-Q8/sampledServerMB | 20 | 2783.989 | — |
| text-control/MLX-Q8/startupWarmMS | 20 | 1303.788 | — |
| text-control/MLX-Q8/successfulWallMS | 20 | 44.769 | — |
| text-control/MLX-Q8/teardownMS | 20 | 71.615 | — |
| text-control/MLX-Q8/wallMS | 20 | 44.769 | — |
| text-control/MLX-VLM/cpuMJ | 20 | 173.000 | — |
| text-control/MLX-VLM/dramMJ | 20 | 205.000 | — |
| text-control/MLX-VLM/energyMJ | 20 | 834.149 | — |
| text-control/MLX-VLM/firstMS | 20 | 39.290 | — |
| text-control/MLX-VLM/footprintMB | 20 | 2657.356 | — |
| text-control/MLX-VLM/gpuMJ | 20 | 455.617 | — |
| text-control/MLX-VLM/p95MB | 20 | 2630.012 | — |
| text-control/MLX-VLM/rssMB | 20 | 2689.499 | — |
| text-control/MLX-VLM/sampledServerMB | 20 | 2639.638 | — |
| text-control/MLX-VLM/startupWarmMS | 20 | 1263.560 | — |
| text-control/MLX-VLM/successfulWallMS | 20 | 50.788 | — |
| text-control/MLX-VLM/teardownMS | 20 | 66.719 | — |
| text-control/MLX-VLM/wallMS | 20 | 50.788 | — |
| text-control/MetalEngine/cpuMJ | 20 | 27.000 | — |
| text-control/MetalEngine/dramMJ | 20 | 99.000 | — |
| text-control/MetalEngine/energyMJ | 20 | 776.104 | — |
| text-control/MetalEngine/firstMS | 20 | 35.236 | — |
| text-control/MetalEngine/footprintMB | 20 | 1327.925 | — |
| text-control/MetalEngine/gpuMJ | 20 | 651.479 | — |
| text-control/MetalEngine/p95MB | 20 | 1327.810 | — |
| text-control/MetalEngine/rssMB | 20 | 1088.111 | — |
| text-control/MetalEngine/sampledServerMB | 20 | 1327.810 | — |
| text-control/MetalEngine/startupWarmMS | 20 | 498.672 | — |
| text-control/MetalEngine/successfulWallMS | 20 | 43.700 | — |
| text-control/MetalEngine/teardownMS | 20 | 12.408 | — |
| text-control/MetalEngine/wallMS | 20 | 43.700 | — |
| text-control/Ollama/cpuMJ | 20 | 157.000 | — |
| text-control/Ollama/dramMJ | 20 | 218.000 | — |
| text-control/Ollama/energyMJ | 20 | 1107.328 | — |
| text-control/Ollama/firstMS | 20 | 49.042 | — |
| text-control/Ollama/footprintMB | 20 | 2741.857 | — |
| text-control/Ollama/gpuMJ | 20 | 730.961 | — |
| text-control/Ollama/p95MB | 20 | 2663.886 | — |
| text-control/Ollama/rssMB | 20 | 2371.650 | — |
| text-control/Ollama/sampledServerMB | 20 | 2676.297 | — |
| text-control/Ollama/startupWarmMS | 20 | 728.211 | — |
| text-control/Ollama/successfulWallMS | 20 | 68.445 | — |
| text-control/Ollama/teardownMS | 20 | 12.258 | — |
| text-control/Ollama/wallMS | 20 | 68.445 | — |
| text-control/llama.cpp/cpuMJ | 20 | 54.000 | — |
| text-control/llama.cpp/dramMJ | 20 | 169.000 | — |
| text-control/llama.cpp/energyMJ | 20 | 1172.046 | — |
| text-control/llama.cpp/firstMS | 20 | 56.285 | — |
| text-control/llama.cpp/footprintMB | 20 | 556.935 | — |
| text-control/llama.cpp/gpuMJ | 20 | 947.875 | — |
| text-control/llama.cpp/p95MB | 20 | 556.935 | — |
| text-control/llama.cpp/rssMB | 20 | 1963.024 | — |
| text-control/llama.cpp/sampledServerMB | 20 | 556.935 | — |
| text-control/llama.cpp/startupWarmMS | 20 | 557.251 | — |
| text-control/llama.cpp/successfulWallMS | 20 | 68.802 | — |
| text-control/llama.cpp/teardownMS | 20 | 33.992 | — |
| text-control/llama.cpp/wallMS | 20 | 68.802 | — |
| text-explain/MLX-Q8/cpuMJ | 20 | 4744.000 | — |
| text-explain/MLX-Q8/decodeTPS | 20 | 115.109 | — |
| text-explain/MLX-Q8/dramMJ | 20 | 4982.500 | — |
| text-explain/MLX-Q8/energyMJ | 20 | 19845.156 | — |
| text-explain/MLX-Q8/firstMS | 20 | 42.072 | — |
| text-explain/MLX-Q8/footprintMB | 20 | 4321.578 | — |
| text-explain/MLX-Q8/gpuMJ | 20 | 10079.367 | — |
| text-explain/MLX-Q8/mjPerToken | 20 | 155.040 | — |
| text-explain/MLX-Q8/p95GapMS | 20 | 8.734 | — |
| text-explain/MLX-Q8/p95MB | 20 | 2725.833 | — |
| text-explain/MLX-Q8/rssMB | 20 | 2693.358 | — |
| text-explain/MLX-Q8/sampledServerMB | 20 | 2809.876 | — |
| text-explain/MLX-Q8/startupWarmMS | 20 | 1296.208 | — |
| text-explain/MLX-Q8/teardownMS | 20 | 63.003 | — |
| text-explain/MLX-Q8/wallMS | 20 | 1145.676 | — |
| text-explain/MLX-VLM/cpuMJ | 20 | 4595.000 | — |
| text-explain/MLX-VLM/decodeTPS | 20 | 87.323 | — |
| text-explain/MLX-VLM/dramMJ | 20 | 6824.500 | — |
| text-explain/MLX-VLM/energyMJ | 20 | 21201.291 | — |
| text-explain/MLX-VLM/firstMS | 20 | 45.488 | — |
| text-explain/MLX-VLM/footprintMB | 20 | 2657.160 | — |
| text-explain/MLX-VLM/gpuMJ | 20 | 9774.942 | — |
| text-explain/MLX-VLM/mjPerToken | 20 | 165.635 | — |
| text-explain/MLX-VLM/p95GapMS | 20 | 11.547 | — |
| text-explain/MLX-VLM/p95MB | 20 | 2575.969 | — |
| text-explain/MLX-VLM/rssMB | 20 | 2689.212 | — |
| text-explain/MLX-VLM/sampledServerMB | 20 | 2663.599 | — |
| text-explain/MLX-VLM/startupWarmMS | 20 | 1254.269 | — |
| text-explain/MLX-VLM/teardownMS | 20 | 65.260 | — |
| text-explain/MLX-VLM/wallMS | 20 | 1500.073 | — |
| text-explain/MLX-cache/cpuMJ | 20 | 4808.500 | — |
| text-explain/MLX-cache/decodeTPS | 20 | 86.832 | — |
| text-explain/MLX-cache/dramMJ | 20 | 6831.000 | — |
| text-explain/MLX-cache/energyMJ | 20 | 21512.854 | — |
| text-explain/MLX-cache/firstMS | 20 | 45.611 | — |
| text-explain/MLX-cache/footprintMB | 20 | 2656.955 | — |
| text-explain/MLX-cache/gpuMJ | 20 | 9827.019 | — |
| text-explain/MLX-cache/mjPerToken | 20 | 168.069 | — |
| text-explain/MLX-cache/p95GapMS | 20 | 11.586 | — |
| text-explain/MLX-cache/p95MB | 20 | 2574.961 | — |
| text-explain/MLX-cache/rssMB | 20 | 2690.245 | — |
| text-explain/MLX-cache/sampledServerMB | 20 | 2659.004 | — |
| text-explain/MLX-cache/startupWarmMS | 20 | 1260.934 | — |
| text-explain/MLX-cache/teardownMS | 20 | 64.752 | — |
| text-explain/MLX-cache/wallMS | 20 | 1508.535 | — |
| text-explain/MLX-head/cpuMJ | 20 | 4522.000 | — |
| text-explain/MLX-head/decodeTPS | 20 | 115.387 | — |
| text-explain/MLX-head/dramMJ | 20 | 5014.000 | — |
| text-explain/MLX-head/energyMJ | 20 | 19600.457 | — |
| text-explain/MLX-head/firstMS | 20 | 41.415 | — |
| text-explain/MLX-head/footprintMB | 20 | 4320.472 | — |
| text-explain/MLX-head/gpuMJ | 20 | 10004.401 | — |
| text-explain/MLX-head/mjPerToken | 20 | 153.129 | — |
| text-explain/MLX-head/p95GapMS | 20 | 8.727 | — |
| text-explain/MLX-head/p95MB | 20 | 2723.736 | — |
| text-explain/MLX-head/rssMB | 20 | 2690.023 | — |
| text-explain/MLX-head/sampledServerMB | 20 | 2811.211 | — |
| text-explain/MLX-head/startupWarmMS | 20 | 1288.937 | — |
| text-explain/MLX-head/teardownMS | 20 | 63.366 | — |
| text-explain/MLX-head/wallMS | 20 | 1143.979 | — |
| text-explain/MetalEngine-BF16/cpuMJ | 20 | 703.500 | — |
| text-explain/MetalEngine-BF16/decodeTPS | 20 | 90.710 | — |
| text-explain/MetalEngine-BF16/dramMJ | 20 | 6523.000 | — |
| text-explain/MetalEngine-BF16/energyMJ | 20 | 19140.120 | — |
| text-explain/MetalEngine-BF16/firstMS | 20 | 28.936 | — |
| text-explain/MetalEngine-BF16/footprintMB | 20 | 1199.015 | — |
| text-explain/MetalEngine-BF16/gpuMJ | 20 | 11922.027 | — |
| text-explain/MetalEngine-BF16/mjPerToken | 20 | 149.532 | — |
| text-explain/MetalEngine-BF16/p95GapMS | 20 | 11.125 | — |
| text-explain/MetalEngine-BF16/p95MB | 20 | 1199.015 | — |
| text-explain/MetalEngine-BF16/rssMB | 20 | 937.132 | — |
| text-explain/MetalEngine-BF16/sampledServerMB | 20 | 1199.015 | — |
| text-explain/MetalEngine-BF16/startupWarmMS | 20 | 624.040 | — |
| text-explain/MetalEngine-BF16/teardownMS | 20 | 14.501 | — |
| text-explain/MetalEngine-BF16/wallMS | 20 | 1428.948 | — |
| text-explain/MetalEngine/cpuMJ | 20 | 608.000 | — |
| text-explain/MetalEngine/decodeTPS | 20 | 118.445 | — |
| text-explain/MetalEngine/dramMJ | 20 | 4799.000 | — |
| text-explain/MetalEngine/energyMJ | 20 | 16840.997 | — |
| text-explain/MetalEngine/firstMS | 20 | 26.063 | — |
| text-explain/MetalEngine/footprintMB | 20 | 1543.342 | — |
| text-explain/MetalEngine/gpuMJ | 20 | 11311.951 | — |
| text-explain/MetalEngine/mjPerToken | 20 | 131.570 | — |
| text-explain/MetalEngine/p95GapMS | 20 | 8.587 | — |
| text-explain/MetalEngine/p95MB | 20 | 1543.342 | — |
| text-explain/MetalEngine/rssMB | 20 | 1281.245 | — |
| text-explain/MetalEngine/sampledServerMB | 20 | 1543.342 | — |
| text-explain/MetalEngine/startupWarmMS | 20 | 1716.684 | — |
| text-explain/MetalEngine/teardownMS | 20 | 15.933 | — |
| text-explain/MetalEngine/wallMS | 20 | 1098.339 | — |
| text-explain/Ollama/cpuMJ | 20 | 3014.000 | — |
| text-explain/Ollama/decodeTPS | 20 | 88.971 | — |
| text-explain/Ollama/dramMJ | 20 | 6850.000 | — |
| text-explain/Ollama/energyMJ | 20 | 19178.540 | — |
| text-explain/Ollama/firstMS | 20 | 71.892 | — |
| text-explain/Ollama/footprintMB | 20 | 2734.116 | — |
| text-explain/Ollama/gpuMJ | 20 | 9305.359 | — |
| text-explain/Ollama/mjPerToken | 20 | 149.832 | — |
| text-explain/Ollama/p95GapMS | 20 | 11.261 | — |
| text-explain/Ollama/p95MB | 20 | 2567.924 | — |
| text-explain/Ollama/rssMB | 20 | 2372.231 | — |
| text-explain/Ollama/sampledServerMB | 20 | 2656.833 | — |
| text-explain/Ollama/startupWarmMS | 20 | 731.968 | — |
| text-explain/Ollama/teardownMS | 20 | 10.959 | — |
| text-explain/Ollama/wallMS | 20 | 1500.749 | — |
| text-explain/llama.cpp/cpuMJ | 20 | 1642.000 | — |
| text-explain/llama.cpp/decodeTPS | 20 | 85.393 | — |
| text-explain/llama.cpp/dramMJ | 20 | 6882.000 | — |
| text-explain/llama.cpp/energyMJ | 20 | 21665.740 | — |
| text-explain/llama.cpp/firstMS | 20 | 57.892 | — |
| text-explain/llama.cpp/footprintMB | 20 | 557.001 | — |
| text-explain/llama.cpp/gpuMJ | 20 | 13175.158 | — |
| text-explain/llama.cpp/mjPerToken | 20 | 169.264 | — |
| text-explain/llama.cpp/p95GapMS | 20 | 11.842 | — |
| text-explain/llama.cpp/p95MB | 20 | 556.976 | — |
| text-explain/llama.cpp/rssMB | 20 | 1962.721 | — |
| text-explain/llama.cpp/sampledServerMB | 20 | 557.001 | — |
| text-explain/llama.cpp/startupWarmMS | 20 | 558.545 | — |
| text-explain/llama.cpp/teardownMS | 20 | 25.709 | — |
| text-explain/llama.cpp/wallMS | 20 | 1545.027 | — |
| video-0/MLX-VLM/cpuMJ | 10 | 437.500 | — |
| video-0/MLX-VLM/dramMJ | 10 | 490.500 | — |
| video-0/MLX-VLM/energyMJ | 10 | 3571.234 | — |
| video-0/MLX-VLM/footprintMB | 10 | 3464.056 | — |
| video-0/MLX-VLM/gpuMJ | 10 | 2645.852 | — |
| video-0/MLX-VLM/p95MB | 10 | 3464.056 | — |
| video-0/MLX-VLM/rssMB | 10 | 2732.302 | — |
| video-0/MLX-VLM/sampledServerMB | 10 | 3473.698 | — |
| video-0/MLX-VLM/startupWarmMS | 10 | 1265.283 | — |
| video-0/MLX-VLM/successfulWallMS | 10 | 210.308 | — |
| video-0/MLX-VLM/teardownMS | 10 | 65.296 | — |
| video-0/MLX-VLM/wallMS | 10 | 210.308 | — |
| video-0/MetalEngine/cpuMJ | 10 | 668.500 | — |
| video-0/MetalEngine/dramMJ | 10 | 336.500 | — |
| video-0/MetalEngine/energyMJ | 10 | 3958.543 | — |
| video-0/MetalEngine/footprintMB | 10 | 1068.509 | — |
| video-0/MetalEngine/gpuMJ | 10 | 2936.081 | — |
| video-0/MetalEngine/p95MB | 10 | 1068.452 | — |
| video-0/MetalEngine/rssMB | 10 | 1016.898 | — |
| video-0/MetalEngine/sampledServerMB | 10 | 1068.460 | — |
| video-0/MetalEngine/startupWarmMS | 10 | 512.185 | — |
| video-0/MetalEngine/successfulWallMS | 10 | 254.770 | — |
| video-0/MetalEngine/teardownMS | 10 | 13.934 | — |
| video-0/MetalEngine/wallMS | 10 | 254.770 | — |
| video-1/MLX-VLM/cpuMJ | 10 | 441.000 | — |
| video-1/MLX-VLM/dramMJ | 10 | 493.500 | — |
| video-1/MLX-VLM/energyMJ | 10 | 3591.660 | — |
| video-1/MLX-VLM/footprintMB | 10 | 3464.203 | — |
| video-1/MLX-VLM/gpuMJ | 10 | 2668.915 | — |
| video-1/MLX-VLM/p95MB | 10 | 3464.203 | — |
| video-1/MLX-VLM/rssMB | 10 | 2732.065 | — |
| video-1/MLX-VLM/sampledServerMB | 10 | 3473.886 | — |
| video-1/MLX-VLM/startupWarmMS | 10 | 1258.473 | — |
| video-1/MLX-VLM/successfulWallMS | 10 | 210.694 | — |
| video-1/MLX-VLM/teardownMS | 10 | 65.082 | — |
| video-1/MLX-VLM/wallMS | 10 | 210.694 | — |
| video-1/MetalEngine/cpuMJ | 10 | 687.500 | — |
| video-1/MetalEngine/dramMJ | 10 | 339.500 | — |
| video-1/MetalEngine/energyMJ | 10 | 3984.461 | — |
| video-1/MetalEngine/footprintMB | 10 | 1068.542 | — |
| video-1/MetalEngine/gpuMJ | 10 | 2957.738 | — |
| video-1/MetalEngine/p95MB | 10 | 1068.492 | — |
| video-1/MetalEngine/rssMB | 10 | 1016.906 | — |
| video-1/MetalEngine/sampledServerMB | 10 | 1068.492 | — |
| video-1/MetalEngine/startupWarmMS | 10 | 512.900 | — |
| video-1/MetalEngine/successfulWallMS | 10 | 256.912 | — |
| video-1/MetalEngine/teardownMS | 10 | 14.628 | — |
| video-1/MetalEngine/wallMS | 10 | 256.912 | — |
| video-2/MLX-VLM/cpuMJ | 10 | 422.000 | — |
| video-2/MLX-VLM/dramMJ | 10 | 493.000 | — |
| video-2/MLX-VLM/energyMJ | 10 | 3574.963 | — |
| video-2/MLX-VLM/footprintMB | 10 | 3462.491 | — |
| video-2/MLX-VLM/gpuMJ | 10 | 2671.388 | — |
| video-2/MLX-VLM/p95MB | 10 | 3462.491 | — |
| video-2/MLX-VLM/rssMB | 10 | 2730.410 | — |
| video-2/MLX-VLM/sampledServerMB | 10 | 3472.158 | — |
| video-2/MLX-VLM/startupWarmMS | 10 | 1260.907 | — |
| video-2/MLX-VLM/successfulWallMS | 10 | 210.241 | — |
| video-2/MLX-VLM/teardownMS | 10 | 64.835 | — |
| video-2/MLX-VLM/wallMS | 10 | 210.241 | — |
| video-2/MetalEngine/cpuMJ | 10 | 670.000 | — |
| video-2/MetalEngine/dramMJ | 10 | 337.000 | — |
| video-2/MetalEngine/energyMJ | 10 | 3965.230 | — |
| video-2/MetalEngine/footprintMB | 10 | 1068.517 | — |
| video-2/MetalEngine/gpuMJ | 10 | 2958.824 | — |
| video-2/MetalEngine/p95MB | 10 | 1068.468 | — |
| video-2/MetalEngine/rssMB | 10 | 1016.865 | — |
| video-2/MetalEngine/sampledServerMB | 10 | 1068.468 | — |
| video-2/MetalEngine/startupWarmMS | 10 | 512.696 | — |
| video-2/MetalEngine/successfulWallMS | 10 | 255.013 | — |
| video-2/MetalEngine/teardownMS | 10 | 14.342 | — |
| video-2/MetalEngine/wallMS | 10 | 255.013 | — |
| video-3/MLX-VLM/cpuMJ | 10 | 435.500 | — |
| video-3/MLX-VLM/dramMJ | 10 | 491.500 | — |
| video-3/MLX-VLM/energyMJ | 10 | 3559.833 | — |
| video-3/MLX-VLM/footprintMB | 10 | 3465.227 | — |
| video-3/MLX-VLM/gpuMJ | 10 | 2662.197 | — |
| video-3/MLX-VLM/p95MB | 10 | 3465.227 | — |
| video-3/MLX-VLM/rssMB | 10 | 2733.318 | — |
| video-3/MLX-VLM/sampledServerMB | 10 | 3474.902 | — |
| video-3/MLX-VLM/startupWarmMS | 10 | 1254.212 | — |
| video-3/MLX-VLM/successfulWallMS | 10 | 210.297 | — |
| video-3/MLX-VLM/teardownMS | 10 | 64.974 | — |
| video-3/MLX-VLM/wallMS | 10 | 210.297 | — |
| video-3/MetalEngine/cpuMJ | 10 | 683.500 | — |
| video-3/MetalEngine/dramMJ | 10 | 336.000 | — |
| video-3/MetalEngine/energyMJ | 10 | 3964.074 | — |
| video-3/MetalEngine/footprintMB | 10 | 1068.476 | — |
| video-3/MetalEngine/gpuMJ | 10 | 2952.298 | — |
| video-3/MetalEngine/p95MB | 10 | 1068.427 | — |
| video-3/MetalEngine/rssMB | 10 | 1016.848 | — |
| video-3/MetalEngine/sampledServerMB | 10 | 1068.427 | — |
| video-3/MetalEngine/startupWarmMS | 10 | 512.144 | — |
| video-3/MetalEngine/successfulWallMS | 10 | 255.544 | — |
| video-3/MetalEngine/teardownMS | 10 | 14.496 | — |
| video-3/MetalEngine/wallMS | 10 | 255.544 | — |
