# Release comparison clients

The [benchmark suite](../../benchmarks/) prepares the clients once per checkout and records the release and diagnostic library hashes. [measure.py](measure.py) links Swift clients to the current testable library and checks the prepared workspace before collection. Driver directory names identify the original workloads.

| Suites | Coverage |
|---|---|
| cli, decode, long | Startup, prepared decoding and long-context generation |
| batch, widths, concurrent | Four active requests, partially occupied batches and overlapping media |
| http, agent | Streamed HTTP and OpenCode tasks |
| media, speech, quality | Image and mixed requests, generated audio and scored answers |

[score.py](score.py) scores collected runs against [expected hashes](expected.json) for seven prepared token sequences and 48 generated WAVs. The [saved release comparison](../rerun-2026-12-14/#audit-trail) includes an example of rescoring preserved evidence. Raw inputs and recordings stay outside Git.
