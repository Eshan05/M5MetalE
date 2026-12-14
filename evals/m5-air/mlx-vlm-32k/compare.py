"""Fresh 32K review, isolated workers. Run with the prepared MLX-VLM environment."""
import contextlib
import ctypes
import gzip
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "repro"))
from collect import measure

METAL = "MetalEngine"
MLX = "MLX-VLM"
WARM = "Explain the difference between a linked list and a binary tree in detail."


def thermal():
    # NSProcessInfo.thermalState, without installing a Python bridge.
    ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    ptr = ctypes.c_void_p
    for func in (objc.objc_getClass, objc.sel_registerName):
        func.argtypes, func.restype = [ctypes.c_char_p], ptr
    send = objc.objc_msgSend
    send.argtypes, send.restype = [ptr, ptr], ptr
    info = send(objc.objc_getClass(b"NSProcessInfo"), objc.sel_registerName(b"processInfo"))
    send.restype = ctypes.c_long
    return ["nominal", "fair", "serious", "critical"][send(info, objc.sel_registerName(b"thermalState"))]


def prompt():
    with gzip.open(ROOT / "evals/long-context/cases.json.gz") as f:
        code = next(r["promptText"] for r in json.load(f) if r["name"] == "code-review")
    return ("Review the following code excerpt.\n" + code[184:126658] +
            "\nExplain the control flow, enumerate at least eight edge cases and give detailed "
            "regression tests. Use concrete examples and include test code.")


def metal(stream, worker, text, size):
    reply, m = stream(worker, [dict(role="user", content=text)], size, False)
    assert m["predictions"] == m["streamed"] == size and m["cached"] == 0, m
    return dict(reply=reply, inputs=m["prompt"], outputs=m["streamed"],
                first_ms=m["first_ms"], decode_s=(size - 1) / m["tok_s"])


def mlx(model, processor, text, size):
    from mlx_vlm import stream_generate
    start = time.perf_counter()
    template = processor.apply_chat_template([dict(role="user", content=text)],
                 tokenize=False, add_generation_prompt=True, enable_thinking=False)
    times, parts = [], []
    for event in stream_generate(model, processor, template, temperature=0.0, max_tokens=size):
        if event.generation_tokens > len(times):  # ignore the final detokenizer flush
            times.append(time.perf_counter())
        parts.append(event.text)
    assert event.generation_tokens == len(times) == size and not event.cached_tokens
    return dict(reply="".join(parts), inputs=event.prompt_tokens, outputs=len(times),
                first_ms=(times[0] - start) * 1000, decode_s=times[-1] - times[0])


def run(engine):
    text = prompt()
    with contextlib.ExitStack() as stack:
        if engine == METAL:
            cli = runpy.run_path(str(ROOT / "metal"))
            worker = stack.enter_context(contextlib.closing(cli["Worker"](
                "--prepared", "--fast-head", "--prefix-cache-mib=0", "--stats")))
            worker.start()
            pid = worker.proc.pid
            def predict(t, n):
                return metal(cli["stream"], worker, t, n)
        else:
            from mlx_vlm import load
            model, processor = load(os.environ["MLX_OMNI_PATH"])
            pid = os.getpid()
            def predict(t, n):
                return mlx(model, processor, t, n)
        predict(WARM, 12)
        before = thermal()
        result = measure(pid, lambda: predict(text, 128))
        assert result["inputs"] == 32585 and result["reply"].strip()
        result.pop("samples")
        return dict(engine=engine, thermal_start=before, thermal_end=thermal(),
                    prompt_sha256=hashlib.sha256(text.encode()).hexdigest(), **result)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] in (METAL, MLX):
        print(json.dumps(run(sys.argv[1])), flush=True)
    elif len(sys.argv) == 1:
        for pair in range(1, 7):
            order = (METAL, MLX) if pair % 2 else (MLX, METAL)
            for position, engine in enumerate(order, 1):
                raw = subprocess.check_output([sys.executable, "-B", __file__, engine], text=True)
                row = json.loads(raw)
                print(json.dumps(dict(pair=pair, position=position, **row)), flush=True)
    else:
        raise SystemExit("usage: compare.py [MetalEngine|MLX-VLM]")
