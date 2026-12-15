"""Run from the checkout root. Two resident processes, exactly one active request at a time."""
import csv
from hashlib import sha256
from itertools import permutations
import json
import os
from pathlib import Path
import sys

repro = Path("evals/m5-air/repro").resolve()
sys.path.insert(0, str(repro))
from collect import worker, measure

w = Path(sys.argv[1]).resolve()
movies, fixtures = w/"movies", repro/"fixtures"
base = [Path(os.environ.get("METAL_CACHE_WORKER", ".build/release/lfm3-check")).resolve(), "--media-batch"]
enabled = [*base, "--media-cache-mib=16"]
media = {r["name"]: r for r in json.loads((repro/"cases/media.json").read_text())}
end = "What color is the background at the end of this video? Answer with only the color."
start = end.replace("the end", "the beginning")

def item(file, prompt=end, wave=None, **options):
    is_clip = file.endswith((".mp4", ".mov"))
    path = (movies if (movies/file).exists() else fixtures)/file
    obj = {"video" if is_clip else "image": str(path), "prompt": prompt, "limit": 24, **options}
    if wave:
        obj["wave"] = str(fixtures/wave)
    return obj

def send(proc, payload):
    proc.stdin.write(json.dumps(payload).encode()+b"\n")
    proc.stdin.flush()
    return json.loads(proc.stdout.readline())

def clear(proc, name):
    if send(proc, {"clearMediaCache":name}) != {"cleared":True}:
        raise RuntimeError("Failed reset")

def digest(reply):
    fields = ["generated", "text", "inputLengths", "sampleTimes", "videoInfo", "maxActive"]
    data = [reply.get(k) for k in fields]
    return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()

def timing():
    cases = {
        "shapes": item("shapes-512.png", "What color is the square? Answer with only the color."),
        "invoice": item("invoice.png", "What is the total amount due? Return only the number."),
        "movie": item("full.mp4"), "odd": item("odd.mp4"),
    }
    for name in ("ocr768", "screen-highlight", "mixed-amount", "spoken-jpeg"):
        c = media[name]
        cases[name] = item(c["image"], c["prompt"], c["wave"])
    orders = list(permutations(("off","cold","repeat")))
    with worker(base) as control, worker(enabled) as cached, (w/"features.csv").open("x") as stream:
        out = csv.writer(stream, lineterminator="\n")
        out.writerow("case,round,arm,order,hits,misses,bytes,prepare_ms,first_ms,done_ms,wall_ms,p95_mb,peak_mb,digest,answer".split(","))
        for k, (name, req) in enumerate(cases.items()):
            expected = None
            clear(cached, "private")
            ready = False
            for r in range(-1,6):
                for order, arm in enumerate(orders[(r+k+1)%6]):
                    proc = control if arm == "off" else cached
                    request = dict(req)
                    if arm != "off":
                        request["cacheSession"] = "private"
                    if arm == "cold":
                        clear(cached, "private")
                    if arm == "repeat" and not ready:
                        send(cached, [dict(request, prompt="Describe this briefly.", limit=4)])
                    result = measure(proc.pid, lambda: send(proc, [request]))
                    stats = result.get("visualCache", {})
                    if arm == "off" and stats:
                        raise ValueError("Control used cache")
                    if arm != "off":
                        ready = True
                    h = digest(result)
                    if expected and h != expected:
                        raise ValueError((name, r, arm, "generation or metadata changed"))
                    expected = h
                    out.writerow([name,r,arm,order,stats.get("hits",0),stats.get("misses",0),stats.get("bytes",0),
                                  result["preparedMS"],result["firstTokenMS"][0],result["completedMS"][0],
                                  result["wall"]*1000,result["p95MB"],result["processPeakMB"],h,result["text"][0]])
                    stream.flush()
            print(name, result["text"][0], flush=True)

if __name__ == "__main__":
    timing()
