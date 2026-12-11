"""Optional device-wide IOReport sampler for the macOS endurance runner.

These private channel names and units were checked on the M5 Air. Refuse
unrecognized layouts so a missing counter cannot turn into zero energy.
"""
import ctypes as c
import json
from pathlib import Path
import subprocess
import sys
import time

cf = c.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
io = c.CDLL("/usr/lib/libIOReport.dylib")
P, N, S = c.c_void_p, c.c_int64, c.c_char_p


def bind(lib, name, result, *args):
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = result, args
    return fn


create = bind(cf, "CFStringCreateWithCString", P, P, S, c.c_uint)
convert = bind(cf, "CFStringGetCString", c.c_bool, P, S, N, c.c_uint)
get = bind(cf, "CFDictionaryGetValue", P, P, P)
release = bind(cf, "CFRelease", None, P)
size = bind(cf, "CFArrayGetCount", N, P)
nth = bind(cf, "CFArrayGetValueAtIndex", P, P, N)
group = bind(io, "IOReportCopyChannelsInGroup", P, P, P, N, N, N)
subscribe = bind(io, "IOReportCreateSubscription", P, P, P, P, N, P)
sample = bind(io, "IOReportCreateSamples", P, P, P, P)
delta = bind(io, "IOReportCreateSamplesDelta", P, P, P, P)
integer = bind(io, "IOReportSimpleGetIntegerValue", N, P, c.c_int)
label = bind(io, "IOReportChannelGetChannelName", P, P)
unit = bind(io, "IOReportChannelGetUnitLabel", P, P)
count = bind(io, "IOReportStateGetCount", c.c_int, P)
name = bind(io, "IOReportStateGetNameForIndex", P, P, c.c_int)
residency = bind(io, "IOReportStateGetResidency", N, P, c.c_int)
UTF8 = 0x8000100
KEY = create(None, b"IOReportChannels", UTF8)


def string(ref):
    data = c.create_string_buffer(512)
    return data.value.decode() if ref and convert(ref, data, len(data), UTF8) else ""


def required(ref):
    if not ref:
        raise RuntimeError("IOReport channels unavailable on this macOS build")
    return ref


class Channels:
    def __init__(self, title):
        key = create(None, title, UTF8)
        self.channels = required(group(key, None, 0, 0, 0))
        release(key)
        self.subscription = required(subscribe(None, self.channels, c.byref(P()), 0, None))
        self.last = required(sample(self.subscription, self.channels, None))

    def changes(self):
        now = required(sample(self.subscription, self.channels, None))
        diff = required(delta(self.last, now, None))
        release(self.last)
        self.last = now
        try:
            values = required(get(diff, KEY))
            for i in range(size(values)):
                ref = nth(values, i)
                yield string(label(ref)), ref
        finally:
            release(diff)


def main():
    states = Channels(b"GPU Stats")
    power = Channels(b"Energy Model")
    data = Path("soak.jsonl")

    def read():
        start = time.monotonic()
        ph = {}
        for title, ref in states.changes():
            if title == "GPUPH":
                ph = {string(name(ref, i)): residency(ref, i) for i in range(count(ref))}
        energy = {k + string(unit(v)): integer(v, 0) for k, v in power.changes()
                  if "GPU" in k or "DRAM" in k}
        if not ph or not {"GPUmJ", "GPU EnergynJ"} <= energy.keys():
            raise RuntimeError("Missing GPU counters or unexpected energy units")
        return dict(t=start, ph=ph, energy=energy, sampling=time.monotonic()-start,
                    size=data.stat().st_size if data.exists() else 0)

    read()
    if sys.argv[1:] == ["--check"]:
        time.sleep(1)
        print(read())
        return
    if sys.argv[1:] not in ([], ["--four-rows"]):
        raise SystemExit("expected --check or optional --four-rows")
    with Path("counters.jsonl").open("x") as stream:
        proc = subprocess.Popen(["./sustained", "900", str(data), *sys.argv[1:]])
        try:
            while proc.poll() is None:
                time.sleep(1)
                print(json.dumps(read()), file=stream, flush=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait()
        raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
