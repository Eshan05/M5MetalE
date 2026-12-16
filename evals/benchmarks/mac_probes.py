"""macOS observations for the M5 harness. Keep probes outside request timestamps."""
import ctypes as c
from contextlib import ExitStack
from functools import lru_cache
import os
from time import time

from counters import P, S, UTF8, bind, cf, create, get, nth, release, required, size, string

# sys/proc_info.h: PROC_PIDT_SHORTBSDINFO, first fields of proc_bsdshortinfo.
_libproc = c.CDLL("/usr/lib/libproc.dylib", use_errno=True)
_info = bind(_libproc, "proc_pidinfo", c.c_int, c.c_int, c.c_int, c.c_uint64, P, c.c_int)
_children = bind(_libproc, "proc_listchildpids", c.c_int, c.c_int, P, c.c_int)


def parent(pid):
    fields = (c.c_uint32 * 16)()
    if _info(pid, 13, 0, fields, c.sizeof(fields)) != c.sizeof(fields) or fields[0] != pid:
        raise ProcessLookupError(f"Cannot identify benchmark process {pid}")
    return fields[1]


def server_tree(pid, ollama):
    root = parent(pid) if ollama else pid
    if root <= 1 or parent(root) != os.getpid():
        raise ValueError("Unexpected server ancestry")
    group, pending = {root}, [root]
    while pending:
        owner = pending.pop()
        capacity = 16
        while True:
            buffer = (c.c_int * capacity)()
            count = _children(owner, buffer, c.sizeof(buffer))
            if count < 0:
                raise OSError(c.get_errno(), "Cannot enumerate benchmark processes")
            if count < capacity:
                break
            capacity *= 2
        for child in buffer[:count]:
            if child in group or parent(child) != owner:
                raise ValueError("Server process membership changed during inspection")
            group.add(child)
            pending.append(child)
    if pid not in group:
        raise ValueError("Missing benchmark worker")
    return group


@lru_cache(maxsize=1)
def power_reader():
    # IOPowerSources.h: use a fresh snapshot on every call, retain only API bindings.
    io = c.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
    snapshot = bind(io, "IOPSCopyPowerSourcesInfo", P)
    sources = bind(io, "IOPSCopyPowerSourcesList", P, P)
    details = bind(io, "IOPSGetPowerSourceDescription", P, P, P)
    supply = bind(io, "IOPSGetProvidingPowerSourceType", P, P)
    boolean = bind(cf, "CFBooleanGetValue", c.c_bool, P)
    kind = required(create(None, b"Type", UTF8))
    charging = required(create(None, b"Is Charging", UTF8))

    # NSProcessInfo is the same thermal source used by the Swift diagnostic.
    c.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
    objc = c.CDLL("/usr/lib/libobjc.A.dylib")
    selector = bind(objc, "sel_registerName", P, S)
    cls = bind(objc, "objc_getClass", P, S)
    def message(result):
        return c.CFUNCTYPE(result, P, P)(("objc_msgSend", objc))
    info = required(message(P)(cls(b"NSProcessInfo"), selector(b"processInfo")))
    thermal, low = message(c.c_long), message(c.c_bool)
    state, mode = selector(b"thermalState"), selector(b"isLowPowerModeEnabled")
    push = bind(objc, "objc_autoreleasePoolPush", P)
    pop = bind(objc, "objc_autoreleasePoolPop", None, P)

    def read():
        with ExitStack() as stack:
            stack.callback(pop, push())
            power = required(snapshot())
            stack.callback(release, power)
            ac = string(required(supply(power))) == "AC Power"
            devices = required(sources(power))
            stack.callback(release, devices)
            for i in range(size(devices)):
                row = required(details(power, nth(devices, i)))
                if string(get(row, kind)) == "InternalBattery":
                    return dict(ac=ac, charging=boolean(required(get(row, charging))),
                                thermal=thermal(info, state), lowPower=int(low(info, mode)), at=time())
            raise RuntimeError("Cannot identify M5 Air battery")
    return read
