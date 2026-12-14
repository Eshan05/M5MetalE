"""Interleave current and queued generation for 15 minutes on the third prompt."""
import gzip
from pathlib import Path
import subprocess
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "repro"))
from counters import Channels, integer, string, unit

power = Channels(b"Energy Model")
def read():
    values = {key: integer(ref, 0) for key, ref in power.changes()
              if key in ("ECPU", "PCPU", "GPU", "DRAM") and string(unit(ref)) == "mJ"}
    return [values[key] for key in ("GPU", "ECPU", "PCPU", "DRAM")]

read()
with gzip.open("soak.csv.gz", "xt") as out, subprocess.Popen(
    ["./soak"], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
) as child:
    print("pair,arm,start,meter,gpu,ecpu,pcpu,dram,wall,thermal,mb,peak,ids,gaps", file=out)
    if child.stdout.readline().strip() != "ready":
        raise RuntimeError("Failed to prepare 32K fixture")
    pair = -1
    begin = time.monotonic()
    while pair <= 0 or time.monotonic() - begin < 900:
        if pair == 0:
            begin = time.monotonic()
        for arm in ([2, 0] if pair % 2 else [0, 2]):
            read()
            start = time.monotonic()
            print(arm, file=child.stdin, flush=True)
            data = child.stdout.readline().strip()
            elapsed = time.monotonic() - start
            energies = read()
            if not data:
                raise RuntimeError("Unexpected end of generation")
            print(pair, arm, start-begin, elapsed, *energies, data, sep=",", file=out)
            if pair % 20 == 0 or pair < 0:
                out.flush()
                print(pair, arm, round(start-begin,1), round(128/float(data.split(",")[0]),2),
                      energies[0]/128, data.split(",")[1:5], flush=True)
        pair += 1
    child.stdin.close()
    if child.wait():
        raise RuntimeError("Decode process failed")
