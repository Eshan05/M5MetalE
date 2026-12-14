# OpenCode 2 with LFM3 Omni on Metal

Requires the local Ollama LFM3 Omni checkpoint, macOS with the supported Metal GPU, Swift 6, Python 3.10+ and OpenCode 2. Tested on an M5 Air with OpenCode 2.5.1. Python uses its standard library. The Ollama daemon can stay off.

Build from the engine root. Keep the absolute launcher path for use in other working directories.

```sh
swift build -c release --product lfm3-check
launcher="$PWD/agent/serve.py"
python3 -B "$launcher"
```

The launcher preserves your current working directory. Pass OpenCode arguments after `--` for a one-shot request.

```sh
python3 -B "$launcher" -- run "Read README.md and summarize the build instructions."
```

Use `/exit` to end the interactive session. If switching models within it, select **LFM3 Omni · Metal** under **MetalEngine**. Launch through the same command again to use this provider in another session.

## Scope

- A fresh loopback port and temporary bearer key belong to the launch. The child gets an inline provider and model setting via its environment. The launcher writes no OpenCode configuration and runs no service at login. OpenCode still manages its normal session history, plugins, permissions and other providers. Only requests to this local model are served by Metal. Treat the local session and tools you authorize as trusted.
- OpenAI-compatible subset of `GET /v1/models` and `POST /v1/chat/completions`, including SSE streaming, non-stream replies, usage, function calls and tool results. OpenCode decides which tools are allowed and executes them. The bridge validates call boundaries and basic argument types. Clients remain responsible for full schema validation and authorization.
- Text input and output only, greedy generation, one completion, 32,768 tokens total including system, tools and output. The provider advertises up to 2,048 output tokens. The worker limits output to remaining context, and rejects oversized prompts. Large tool catalogs and repository histories may exhaust this model's context. Forced tool selection, structured response schemas, custom stops, image input and audio input are unsupported in this adapter.
- One serialized worker per launch with the original BF16 output head and int8 full-attention KV. Each worker keeps a [bounded in-memory prefix cache](../docs/USAGE.md#conversation-reuse) for exact continuations and aligned system/tool checkpoints. Only callers with the same session key share a worker. Closing the client stream cancels at a token or prefill chunk boundary. Tool calls are released after complete generation so incomplete calls cannot run.
- The model uses dedicated control tokens for message boundaries, functions and parameters. Ordinary text goes through BPE even when it contains strings that look like delimiters. See the [Ollama 0.40.19 renderer](https://github.com/ollama/ollama/blob/v0.40.19/model/renderers/lfm3.go) and [OpenCode provider settings](https://opencode.ai/docs/providers/). No general tool-use reliability or byte-for-byte template parity is assumed.

## Local checks

Run from the engine root after the release build.

```sh
python3 -B evals/opencode/verify.py -v
python3 -B evals/opencode/prefix.py
python3 -B evals/opencode/compare.py "$HOME/Dump/Scratch/opencode-comparison-$(date +%s)"
```

The comparison needs the recorded Ollama checkpoint and launches temporary loopback Ollama servers. It uses a separate OpenCode home and a generated workspace. Permissions allow reads of four fixtures and edits only to flags.ini in the edit case. Each task starts a fresh standalone OpenCode process. Two runs per task reverse engine and task order. The timer includes OpenCode startup through process exit after a separate model warmup. The warmup reuses the lookup task. Engines may reuse different prefixes. Keep failures, raw tool events and wall time together. These are development and regression checks. They cannot establish independent generalization or kernel throughput.

### Prefix replay

[The worker replay](../evals/opencode/prefix.py) alternates the order of two serial workers with identical head and cache precision. Each receives a warm-up, a conversation, a different question, a follow-up to the first conversation and two independent requests under a common system message. The default reference disables inactive caching. Pass `--before /path/to/lfm3-check` to compare a saved worker with its adjacent shader bundle. Use `--head bf16` for the original output head. The active configuration uses 64 MiB for inactive state. Use `--budget-mib` to test a different limit.

```sh
# Alternate worker order and require peak overhead at or below 5% in each pair.
python3 -B evals/opencode/prefix.py --rows 4200 --rounds 2 --max-overhead-pct 5
# Replace the short interruption with another unrelated 32K prompt.
python3 -B evals/opencode/prefix.py --rows 4200 --rounds 1 --long-interruption miss --max-overhead-pct 5
# Check that a larger budget can retain the overwritten state.
python3 -B evals/opencode/prefix.py --rows 4200 --rounds 1 --long-interruption hit --budget-mib 256
```

Each row includes prompt length, tokens reused, elapsed time from writing the request to its first generated event, the worker's lifetime peak physical footprint so far in decimal MB, and a digest of generated events including the finish reason. The check rejects an unexpected hit, a missed reuse opportunity or a different output. Repeated synthetic logs exercise state restoration and timing. They do not test general answer quality.

[The state check](../evals/opencode/CheckPrefixes.swift) overwrites the sliding window, cancels the unrelated turn and compares every next-token logit after restoration to a fresh session. It also checks nested restores and writes past the prompt during generation. It uses the same prefill chunk sizes on both sides to isolate state fidelity. Run it from the checkout root after building the release worker.

```sh
out=$(mktemp -d "$HOME/Dump/Scratch/metal-prefix-check.XXXXXXXX")
b=.build/release
cp -R "$b/MetalEngine_MetalEngine.bundle" "$out/"
pkg=$(basename "$PWD" | tr '[:upper:]' '[:lower:]' | sed 's/[^a-z0-9_]/_/g')
swiftc -O -swift-version 6 -package-name "$pkg" -I "$b/Modules" \
  evals/opencode/CheckPrefixes.swift "$b"/MetalEngine.build/*.swift.o \
  -framework ImageIO -framework CoreGraphics -o "$out/check"
"$out/check"
```
