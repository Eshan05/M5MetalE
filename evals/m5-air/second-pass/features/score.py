"""Require complete coverage, output parity and bounded cache state before comparing."""
import csv
from itertools import permutations, product
from math import isfinite
from pathlib import Path
from statistics import median
import sys

here = Path(__file__).resolve().parent
path = Path(sys.argv[1]) if len(sys.argv) > 1 else here
def read(folder, name):
    with (folder/name).open() as f:
        return list(csv.DictReader(f))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def sha(value):
    return len(bytes.fromhex(value)) == 32

answers = {"shapes":"Blue", "invoice":"1024", "movie":"Blue", "odd":"Blue", "ocr768":"7352",
           "screen-highlight":"VA-5187", "mixed-amount":"$324.00", "spoken-jpeg":"$324.00"}
arms = ["off", "cold", "repeat"]
data = read(path,"features.csv")
trials = {(r["case"], int(r["round"]), r["arm"]): r for r in data}
require(len(trials) == len(data) and set(trials) == set(product(answers, range(-1,6), arms)), "Missing or duplicate trials")
archived = {r["case"]:r for r in read(here,"features.csv") if r["arm"]=="off" and r["round"]=="0"}
for name in answers:
    orders = []
    for i in range(-1,6):
        block = [trials[name,i,arm] for arm in arms]
        if i >= 0:
            orders.append(tuple(int(r["order"]) for r in block))
        for arm,r in zip(arms,block):
            k = 4 if name in ("movie","odd") else 1
            require((int(r["hits"]),int(r["misses"])) == {"off":(0,0),"cold":(0,k),"repeat":(k,0)}[arm],
                    f"Wrong cache path {name} {i} {arm}")
            require(0 <= int(r["bytes"]) <= 16*1024**2 and (int(r["bytes"])==0)==(arm=="off"),"Cache budget")
            require(sha(r["digest"]) and r["digest"] == archived[name]["digest"]
                    and r["answer"] == archived[name]["answer"], f"Output drift {name} {i} {arm}")
            nums = [float(r[f]) for f in ("prepare_ms","first_ms","done_ms","wall_ms","p95_mb","peak_mb")]
            require(all(isfinite(n) and n>0 for n in nums) and nums[:4]==sorted(nums[:4]) and nums[4]<=nums[5],
                    f"Invalid timings or footprint {name}")
    require(set(orders)==set(permutations(range(3))), "Unbalanced order")

checks = read(path, "checks.csv")
ref = read(here, "checks.csv")
require(len(checks)==len(ref)==36 and len({c["test"] for c in checks})==36, "Missing state checks")
for i,(r,original) in enumerate(zip(checks,ref)):
    name = r["test"]
    for field in ("test","hits","misses","entries","bytes","oversized","evictions"):
        require(r[field]==original[field], f"Unexpected {field} for {name}")
    require(0<=int(r["entries"])<=64 and 0<=int(r["bytes"]) <= (16 if i<28 else 4)*1024**2, "Retention bound")
    require(r["reference"]==r["candidate"]==original["reference"], f"Changed output for {name}")
    require(all(sha(r[k]) for k in ("reference","pcm_base","pcm_cache","sound_base","sound_cache")), "Invalid hash")
    require(len(r["inputs"].split())==(4 if name=="two-sessions" else 1) and all(map(sha,r["inputs"].split())), "Missing input hashes")
    if r["pcm_base"] == r["pcm_cache"]:
        require(r["sound_base"] == r["sound_cache"], f"Audio drift on identical PCM for {name}")
state = {r["test"]:r for r in checks}
for a,b in [("native","native-repeat-0"),("first","alias"),("first","other-session"),("first","own-reset")]:
    require(state[a]["inputs"]==state[b]["inputs"], "Unstable visual input")
for a,b in [("mute","same-frames-new-time"),("native","question"),("alias","same-size-same-path-same-time")]:
    require(state[a]["inputs"]!=state[b]["inputs"], "Missing changed input")
for a,b in [("image-and-wav","new-wav"),("native","same-frames-new-track"),("spoken","different-spoken")]:
    require(state[a]["sound_cache"]!=state[b]["sound_cache"], "Stale audio")
print("Checked", len(data), "timings and",len(checks),"transitions. PCM differences:",
      sum(r["pcm_base"]!=r["pcm_cache"] for r in checks))
for name,answer in answers.items():
    def metrics(arm, key):
        return [float(trials[name,i,arm][key]) for i in range(6)]
    timings = [metrics(a,"first_ms") for a in arms]
    print(name, "first ms", *[round(median(t),2) for t in timings],
          "cold %, repeat %", *[round((median(t)/median(timings[0])-1)*100,2) for t in timings[1:]],
          "wins",sum(hit<off for hit,off in zip(timings[2],timings[0])),
          "wall ms", *[round(median(metrics(a,"wall_ms")),1) for a in arms],
          "answer",archived[name]["answer"],"expected",answer)
