# Codex and OpenCode with LFM3 Omni on Metal

## Codex and T3 Code

Use Codex CLI with the local LFM3 Omni checkpoint. From a source checkout, first build the worker with `swift build -c release --product lfm3-check`. The packaged CLI already includes it.

```sh
./metal codex
./metal codex exec --sandbox read-only "Read the README and summarize the build steps."
```

The launcher uses a dedicated `CODEX_HOME` in `~/Library/Application Support/MetalEngine/Codex` if configured. Otherwise it starts a temporary loopback server and isolated Codex home for one session. That temporary history disappears when the command exits. The normal Codex home and model selection stay unchanged.

For a new persistent installation, use [shared local setup](#shared-local-service-on-macos). If your existing OpenCode service already supports Responses on port 18473, you can generate just the Codex profile from the engine root. This refuses to overwrite differing files.

```sh
PYTHONPATH=agent python3 -B - <<'PY'
import codex_local as local
key = local.BASE / 'OpenCode/key'
assert key.is_file()
local.setup(local.HOME, 'http://127.0.0.1:18473', key)
print(local.HOME)
PY
```

In T3 Code, add a **Codex** provider named **MetalEngine** and set its **CODEX_HOME path** to the absolute Codex home path printed during setup. Select **MetalEngine → LFM3 Omni · Metal**. With **Settings → Voice → Raw audio** on, the mic attaches a WAV. Dictation sends text. Codex and T3 can retain conversation history, including recordings, after the worker unloads.

The Codex adapter accepts stateless, streaming `POST /v1/responses` requests with a bearer key on the GenerateContent service. Codex owns file access, tool execution, sandboxing and approvals. The model receives the supplied messages, inline WAV and PNG/JPEG data, tool descriptions and results within its 32,768-token context. Large tool catalogs and outputs consume that budget. Use the OpenCode route for video. Hosted tools, server-side conversation IDs, structured output, adjustable reasoning and autonomous subagents are outside this profile. Keep approvals enabled and verify tool results.

After compaction, Codex may retain only a file reference and a summary of an earlier recording. MetalEngine marks those references as historical and passes each new WAV directly to the model. The model can still confuse earlier answers with later ones. Resend a clip if the exact wording matters.

Tested with Codex CLI 0.179.0. Run `python3 -B evals/codex_session.py` for a local app-server check with prerecorded audio, a randomized file lookup, image input, follow-up questions and consecutive voice turns across forced compaction. It uses macOS `say` (Samantha) and `afconvert` for the spoken questions. This uses its own temporary home and read-only sandbox. No microphone access is required.

## OpenCode 2

Requires the local Ollama LFM3 Omni checkpoint, macOS with the supported Metal GPU, Swift 6, Python 3.10+ and OpenCode 2. Tested on an M5 Air with OpenCode 2.6.1. Python uses its standard library. The Ollama daemon can stay off.

Build from the engine root. Keep the absolute launcher path for use in other working directories.

```sh
swift build -c release --product lfm3-check
launcher="$PWD/agent/serve.py"
python3 -B "$launcher"
```

The launcher preserves your current working directory. Pass OpenCode arguments after `--` for a one-shot request.

```sh
python3 -B "$launcher" -- run "Read README.md and summarize the build instructions."
python3 -B "$launcher" -- run -f screenshot.png -- "What does this screen show?"
python3 -B "$launcher" --text-only -- run "Explain this repository."
```

Use `/exit` to end the interactive session. If switching models within it, select **LFM3 Omni · Metal** under **MetalEngine**. Launch through the same command again to use this provider in another session.

## Attach audio and video

Start a standalone session with `python3 -B "$launcher" --generate-content`. For one-shot requests, pass the options before `-- run` and place each attachment before the prompt.

```sh
python3 -B "$launcher" --generate-content -- run -f recording.wav -- "Transcribe the recording."
python3 -B "$launcher" --generate-content -- run -f clip.mp4 -- "What changed by the end?"
python3 -B "$launcher" --generate-content -- run -f question.wav -f invoice.png -- "Answer the spoken question."
```

This uses OpenCode’s [GenerateContent transport](https://github.com/anomalyco/opencode/blob/v2.6.1/packages/core/src/session/model-request.ts#L158-L206) with a loopback URL and a temporary session key. LFM3 Omni runs locally. No Google account or cloud API key is required. The adapter accepts the streaming requests OpenCode sends, including declared functions and text tool results. It supports inline PNG, JPEG, WAV and MP4/MOV with soundtrack. MetalEngine decodes videos in private temporary files and removes them after each request. OpenCode manages its own session history.

OpenCode 2.6.1 limits each `run -f` file to 10 MiB. The worker accepts up to 32 MiB of JSON including base64 and history, with up to 20 seconds of audio per WAV. Keep sending full history. Media turns have independent KV state and the encoder stays warm until memory pressure or shutdown.

## Shared local service on macOS

For a fresh installation, run the following from a built checkout or an extracted CLI bundle. Use a stable Python 3.10+ installation because the job records its interpreter path.

```sh
./metal setup-agents
```

This prepares a private copy of the worker, Metal shaders and server, a new random key, a dedicated Codex home and an OpenCode provider fragment under `~/Library/Application Support/MetalEngine`. Setup refuses to overwrite an existing installation. It leaves your client settings and login jobs alone.

To enable the service now and at login, review the generated LaunchAgent and install it once. Keep port 18473 available. The copy command preserves an existing plist.

```sh
base="$HOME/Library/Application Support/MetalEngine/OpenCode"
job=local.metalengine.opencode.plist
plutil -p "$base/$job"
mkdir -p "$HOME/Library/LaunchAgents"
cp -n "$base/$job" "$HOME/Library/LaunchAgents/$job" &&
  cmp "$base/$job" "$HOME/Library/LaunchAgents/$job" &&
  launchctl bootstrap "gui/$(id -u)" "$HOME/Library/LaunchAgents/$job"
```

- **Codex CLI** uses the dedicated profile when you launch `./metal codex`.
- **T3 Code** uses the [Codex provider settings](#codex-and-t3-code) above. Set its home to the absolute Codex directory printed by setup.
- **OpenCode** can use `OPENCODE_CONFIG="$base/opencode.json" opencode` for one launch. For persistent selection, merge just the `providers.metalengine` entry into your OpenCode configuration. The fragment references the private key by path.

Both clients share one serialized worker. Requests can queue behind an active turn. The clients maintain separate conversation histories.

## Persistent OpenCode provider on macOS

With the login service installed, select **OpenCode → LFM3 Omni · Metal** in T3 Code or choose `metalengine/lfm3-omni` in OpenCode. This leaves the default model setting alone. Use the default effort. The local adapter does not accept selectable reasoning levels. If an older thread retained Low, Medium or High, reselect the model with Default effort.

```sh
opencode run --model metalengine/lfm3-omni -- "Explain the current project."
opencode run --model metalengine/lfm3-omni -f recording.wav -- "Transcribe this."
```

The service listens on loopback and loads the worker on the first valid turn. After ten minutes without a turn it releases the entire worker, including weights and cached prefixes. Active generation and cancellation cleanup hold the worker lock. The next request reloads the model and uses the history supplied by the client. OpenCode supports the media examples above. Other clients must forward inline media for the model to receive it.

The per-user LaunchAgent runs a copy of the packaged build, so rebuilding the checkout leaves the installed version unchanged. Its equivalent foreground command is below. Stop the login job before using the same port.

```sh
base="$HOME/Library/Application Support/MetalEngine/OpenCode"
python3 -EsB "$base/MetalEngine/agent/serve.py" --generate-content \
  --service-port 18473 --key-file "$base/key" --idle-seconds 600
```

The key file contains 32 random bytes encoded as 64 lowercase hex characters and must be private to its owner. The provider uses OpenCode’s `{file:…}` reference and a local GenerateContent URL. Keep the key out of command arguments and source control. Only trusted local clients should have access. To stop the job for this login or start it again, use the corresponding command below.

```sh
launchctl bootout "gui/$(id -u)/local.metalengine.opencode"
launchctl bootstrap "gui/$(id -u)" "$HOME/Library/LaunchAgents/local.metalengine.opencode.plist"
```

## Scope

- In per-session mode, a fresh loopback port and temporary session key belong to the launch. The child gets an inline provider and model setting via its environment. The launcher writes no OpenCode configuration and runs no service at login. OpenCode still manages its normal session history, plugins, permissions and other providers. Only requests to this local model are served by Metal. Treat the local session and tools you authorize as trusted.
- Default mode supports an OpenAI-compatible subset of `GET /v1/models` and `POST /v1/chat/completions`, including SSE streaming, non-stream replies, usage, function calls and tool results. OpenCode decides which tools are allowed and executes them. The bridge validates call boundaries and basic argument types. Clients remain responsible for full schema validation and authorization.
- Text and inline PNG/JPEG input with text output. Use `--text-only` to disable images. For WAV or video use `--generate-content` or [continuous HTTP chat](../docs/USAGE.md#local-text-api).
- Greedy generation, one completion, 32,768 tokens total including system, tools and output. The provider advertises up to 2,048 output tokens. The worker limits output to remaining context, and rejects oversized prompts. Large tool catalogs and repository histories may exhaust this model's context. Forced tool selection, structured response schemas, and custom stops are unsupported in this adapter.
- One serialized worker per launch with the original BF16 output head and int8 full-attention KV. Each worker keeps a [bounded in-memory prefix cache](../docs/USAGE.md#conversation-reuse) for exact text continuations, aligned system/tool checkpoints and the last complete block before the end of a fresh long prompt. Add `--no-tail-checkpoint` to disable the extra checkpoint. Codex and OpenCode can also reuse completed 512-token prefill blocks in media histories. The worker checks the conversation ID, exact token prefix and a SHA-256 digest of the positions and projected values of every media span touching that prefix. It prepares the supplied media again, so changing a recording invalidates affected blocks even if its duration stays the same. Send the complete history each turn. Missing or ambiguous IDs use a private session. Pass `--no-media-prefix` to the service to disable media prefix reuse. The image encoder stays warm until macOS signals memory pressure or the process exits. Only callers with the same session key share a worker. Closing the client stream cancels at a token or prefill chunk boundary. Tool calls are released after complete generation so incomplete calls cannot run.
- The model uses dedicated control tokens for message boundaries, functions and parameters. Ordinary text goes through BPE even when it contains strings that look like delimiters. See the [Ollama 0.40.19 renderer](https://github.com/ollama/ollama/blob/v0.40.19/model/renderers/lfm3.go) and [OpenCode provider settings](https://opencode.ai/docs/providers/). No general tool-use reliability or byte-for-byte template parity is assumed.

## Local checks

Run from the engine root after the release build.

```sh
python3 -B evals/opencode/verify.py -v
# Optional local OpenCode check with a disposable home and test fixtures
python3 -B evals/opencode/media.py
python3 -B evals/opencode/prefix.py
python3 -B evals/media_prefix.py
python3 -B evals/media_prefix.py --long
python3 -B evals/codex_session.py --voice-prefix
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
