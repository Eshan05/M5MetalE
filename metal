#!/usr/bin/env python3
"""Project-local MetalEngine runtime."""
import argparse
import contextlib
import json
import math
import os
import signal
from pathlib import Path
import statistics
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "agent"))
import embeddings
from batching import BatchWorker
from serve import MODEL, WORKER, EmbeddingWorker, Server, Worker
from protocol import Decoder, render


def stream(worker, messages, limit, output, live=False):
    request, tools = render(dict(messages=messages, max_tokens=limit))
    decoder = Decoder(tools)
    pieces = []
    times = []
    peak = None
    start = time.perf_counter()
    with worker.turn(request) as lines:
        for line in lines:
            if line == "error context":
                raise ValueError("Context full (32768 tokens). Shorten the input or use /reset.")
            if line.startswith("start "):
                _, count, cached = line.split()
            elif line.startswith("peak "):
                peak = float(line.split()[1]) if line.endswith(" MB") else None
                if live and len(times) > 1:
                    rate = (len(times) - 1) / (times[-1] - times[0])
                    sys.stderr.write(f"\x1b]2;MetalEngine · {rate:.1f} tok/s · {line}\x07")
                    sys.stderr.flush()
            elif line.startswith("done "):
                _, reason, generated = line.split()
                break
            else:
                times.append(time.perf_counter())
                part = decoder.push(line)
                pieces.append(part)
                if part and output:
                    print(part, end="", flush=True)
    elapsed = time.perf_counter() - start
    if output:
        print(flush=True)
    gaps = [b - a for a, b in zip(times, times[1:])]
    metrics = dict(prompt=int(count), cached=int(cached), predictions=int(generated),
                   finish=reason, streamed=len(times), peak_worker_mb=peak,
                   first_ms=round(1000 * (times[0] - start), 2) if times else None,
                   wall_ms=round(1000 * elapsed, 2),
                   tok_s=round(len(gaps) / sum(gaps), 2) if gaps else None,
                   p95_gap_ms=round(1000 * sorted(gaps)[math.ceil(.95 * len(gaps)) - 1], 2) if gaps else None)
    return "".join(pieces), metrics


def conversation(worker, args):
    chat = args.command == "chat"
    interactive = chat and sys.stdin.isatty()
    history = []
    if interactive:
        print("LFM3 Omni · /reset clears history · /exit quits", file=sys.stderr)
    while True:
        if chat:
            if interactive:
                print("> ", end="", file=sys.stderr, flush=True)
            line = sys.stdin.readline()
            if not line or line.strip() == "/exit":
                return
            if line.strip() == "/reset":
                history.clear()
                worker.close()
                continue
            if not line.strip():
                continue
            prompt = line.rstrip("\n")
        else:
            prompt = args.prompt if args.prompt is not None else sys.stdin.read()
            if not prompt.strip():
                raise ValueError("Provide a prompt or pipe text on stdin.")
        messages = history + [dict(role="user", content=prompt)]
        live = not args.no_stats and sys.stderr.isatty() and os.getenv("TERM", "dumb") != "dumb"
        try:
            if live:
                sys.stderr.write("\x1b[22;2t")
            answer, data = stream(worker, messages, args.max_tokens, True, live)
        except ValueError as error:
            if not interactive:
                raise
            print(error, file=sys.stderr)
            continue
        finally:
            if live:
                sys.stderr.write("\x1b[23;2t")
                sys.stderr.flush()
        history = messages + [dict(role="assistant", content=answer)]
        if not args.no_stats:
            print((args.head + " · {prompt} in ({cached} cached) · {streamed} out · "
                   "{tok_s} tok/s · first {first_ms} ms · peak worker {peak_worker_mb} MB · {finish}")
                  .format(**{k: v if v is not None else "n/a" for k, v in data.items()}), file=sys.stderr)
        if not chat:
            return


def benchmark(worker, args):
    messages = [dict(role="user", content=args.prompt)]
    def sample():
        return stream(worker, messages, args.max_tokens, False)
    reference, _ = sample()
    samples = []
    for _ in range(args.runs):
        text, data = sample()
        if data["cached"]:
            raise RuntimeError("Unexpected warm prefix in benchmark")
        data["matches_warmup"] = text == reference
        samples.append(data)
    rates = [s["tok_s"] for s in samples if s["tok_s"] is not None]
    print(json.dumps(dict(model=MODEL, head=args.head, full_kv="int8", sliding_kv="fp32",
                          paired_rows=args.paired_rows, four_rows=args.four_rows,
                          prompt=args.prompt, max_tokens=args.max_tokens, warmups=1,
                          median_tok_s=statistics.median(rates) if len(rates) == args.runs else None,
                          samples=samples), indent=2))


def main():
    if sys.argv[1:2] == ["codex"]:
        from codex_local import launch
        sys.exit(launch(sys.argv[2:]))
    if sys.argv[1:2] == ["benchmark"]:
        driver = Path(__file__).resolve().parent / "scripts/benchmark.py"
        if not driver.is_file():
            raise ValueError("The benchmark suite requires the source checkout. Use 'bench' for CLI timings.")
        os.execv(sys.executable, [sys.executable, "-B", str(driver), *sys.argv[2:]])
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    if (Path(__file__).resolve().parent / "scripts/benchmark.py").is_file():
        actions.add_parser("benchmark", help="run the M5 benchmark protocol (see benchmark --help)")
    actions.add_parser("setup-agents", help="prepare a fresh shared Codex and OpenCode service on macOS")
    actions.add_parser("codex", help="run Codex with a separate local LFM3 Omni profile")
    embed = actions.add_parser("embed", help="embed text, code or an image with EmbeddingGemma 2")
    embed.add_argument("text", nargs="?", help="text, or pipe UTF-8 text on stdin")
    embed.add_argument("--mode", choices=embeddings.MODES, default="raw",
                       help="use query for search, code-query to find code, document to index either (default: raw)")
    embed.add_argument("--title", help="optional title in document mode")
    embed.add_argument("--image", metavar="PATH", help="PNG or JPEG to embed alongside optional text")
    listen = actions.add_parser("listen", help="transcribe one utterance from raw PCM or the microphone",
                                description="Read up to 20 s of raw 16 kHz mono signed 16-bit little-endian PCM on stdin.")
    listen.add_argument("--mic", action="store_true", help="use the default mic, press Return to finish")
    listen.add_argument("--final-only", action="store_true", help="skip provisional transcripts on stderr")
    for name, description in [("run", "generate once from a prompt or stdin"),
                              ("chat", "keep an in-memory conversation"),
                              ("serve", "serve continuous chat and native media on loopback"),
                              ("bench", "measure warm, uncached text turns as JSON")]:
        cmd = actions.add_parser(name, help=description)
        cmd.add_argument("--head", choices=["nvfp4", "bf16"], default="nvfp4")
        layout = cmd.add_mutually_exclusive_group()
        layout.add_argument("--paired-rows", action="store_true",
                            help="Experimental M5 single-token layout for lower GPU energy per token")
        layout.add_argument("--four-rows", action="store_true",
                            help="Experimental M5 four-row NVFP4 down and vocabulary projections")
        if name == "serve":
            mode = cmd.add_mutually_exclusive_group()
            mode.add_argument("--embeddings", action="store_true", help="also serve /v1/embeddings")
            mode.add_argument("--embeddings-only", action="store_true", help="serve only EmbeddingGemma 2, without loading LFM3")
            cmd.add_argument("--port", type=int, default=8080)
            cmd.add_argument("--serial", action="store_true", help="single text worker with prefix reuse")
            cmd.add_argument("--media-cache-mib", type=int, default=0,
                             help="Shared RAM budget for session-scoped visual features (0–64 MiB, default 0)")
            cmd.add_argument("--no-tail-checkpoint", action="store_true",
                             help="Disable the extra long-prompt checkpoint in serial chat")
            cmd.add_argument("--prefix-cache-mib", type=int,
                             help="Serial inactive prefix budget in MiB (0–4096, default 64)")
            continue
        cmd.add_argument("--max-tokens", type=int, default=128 if name == "bench" else 2048)
        if name == "bench":
            cmd.add_argument("--runs", type=int, default=5)
            cmd.add_argument("--prompt", default="Describe how a compiler optimizes a loop. Give three worked examples.")
        else:
            cmd.add_argument("--no-stats", action="store_true")
            if name == "run":
                cmd.add_argument("prompt", nargs="?")
    args = parser.parse_args()
    if not WORKER.is_file():
        parser.error("Build first with swift build -c release --product lfm3-check")
    if args.command == "embed":
        text = args.text
        if text is None:
            text = "" if args.image or sys.stdin.isatty() else sys.stdin.read(embeddings.MAX_TEXT+1)
        body = embeddings.cli_input(text, args.image, args.mode, args.title)
        with contextlib.closing(EmbeddingWorker()) as worker:
            print(json.dumps(embeddings.embed(worker, body)))
        return
    if args.command == "setup-agents":
        import setup_local
        return setup_local.main()
    if args.command == "listen":
        if args.mic != sys.stdin.isatty():
            parser.error("Use --mic in a terminal, or pipe raw 16 kHz mono s16le PCM without --mic.")
        flags = ["--listen"]
        if args.mic:
            flags.append("--mic")
        if args.final_only:
            flags.append("--final-only")
        os.execv(WORKER, [str(WORKER), *flags])
    flags = ["--prepared"]
    if args.head == "nvfp4":
        flags.append("--fast-head")
    if args.paired_rows:
        flags.append("--paired-rows")
    if args.four_rows:
        flags.append("--four-rows")
    if args.command == "serve":
        if args.no_tail_checkpoint:
            if not args.serial:
                parser.error("--no-tail-checkpoint requires --serial")
            flags.append("--no-tail-checkpoint")
        if args.prefix_cache_mib is not None and not args.serial:
            parser.error("--prefix-cache-mib requires --serial")
        if args.prefix_cache_mib is None:
            args.prefix_cache_mib = 64
        if not 0 <= args.prefix_cache_mib <= 4096:
            parser.error("Use 0–4096 MiB for the prefix cache")
        if not 0 <= args.media_cache_mib <= 64 or (args.serial and args.media_cache_mib):
            parser.error("Use 0–64 MiB for the visual cache in continuous mode only")
        worker = (Worker(*flags, f"--prefix-cache-mib={args.prefix_cache_mib}") if args.serial
                  else BatchWorker(WORKER, *flags[1:], f"--media-cache-mib={args.media_cache_mib}"))
        key = os.environ.pop("METALENGINE_KEY", "")
        if len(key) < 32 or not key.isascii() or not key.isprintable() or " " in key:
            parser.error("Set METALENGINE_KEY to a random token of at least 32 printable ASCII characters")
        if not 0 <= args.port <= 65535:
            parser.error("Invalid port")
        def stop_server(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGINT, stop_server)
        signal.signal(signal.SIGTERM, stop_server)
        encoder = EmbeddingWorker() if args.embeddings or args.embeddings_only else None
        with Server(args.port, None if args.embeddings_only else worker,
                    embeddings=encoder, embeddings_only=args.embeddings_only) as server:
            server.key = key
            label = f"{MODEL} · {args.head}"
            if not args.embeddings_only:
                server.worker.start()
            if encoder:
                label = embeddings.MODEL if args.embeddings_only else label + " + " + embeddings.MODEL
            print(f"{label} · {server.url}/v1", file=sys.stderr, flush=True)
            server.serve_forever()
        return
    if not 1 <= args.max_tokens <= 32768 or getattr(args, "runs", 1) < 1:
        parser.error("Use 1–32768 tokens and a positive number of runs")
    if args.command == "run" and args.prompt is None and sys.stdin.isatty():
        parser.error("Provide a prompt or pipe text on stdin")
    # Chat is one linear history. Bench and run never park prompts.
    with contextlib.closing(Worker(*flags, "--stats", "--prefix-cache-mib=0")) as worker:
        worker.start()
        if args.command == "bench":
            benchmark(worker, args)
        else:
            conversation(worker, args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (ValueError, RuntimeError, OSError) as exc:
        sys.exit(f"metal: {exc}")
