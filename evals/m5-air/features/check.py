"""Compare each state transition with a separate worker with caching disabled."""
import csv
import os
from probe import w, fixtures, enabled, base, clear, worker, item, send, digest, start, end

with worker(base) as control, (w/"checks.csv").open("x") as stream:
    out = csv.writer(stream, lineterminator="\n")
    out.writerow("test,hits,misses,evictions,oversized,entries,bytes,inputs,pcm_base,pcm_cache,sound_base,sound_cache,reference,candidate".split(","))
    def check(name, reqs, hits, misses, session="a", *, evictions=0, oversized=0):
        if isinstance(reqs, dict):
            reqs = [reqs]
        plain = [{k:v for k,v in r.items() if k!="cacheSession"} for r in reqs]
        if session:
            reqs = [dict(r, cacheSession=session) for r in reqs]
        expected = send(control, plain)
        got = send(candidate, reqs)
        stats = got["visualCache"]
        actual = [stats[k] for k in ("hits","misses","evictions","oversized","entries","bytes")]
        if not expected["inputDigests"] or expected["inputDigests"] != got["inputDigests"]:
            raise ValueError((name,"FP32 inputs changed"))
        if expected["pcmDigest"] == got["pcmDigest"] and expected["audioDigest"] != got["audioDigest"]:
            raise ValueError((name,"audio changed for identical PCM"))
        a,b = digest(expected),digest(got)
        out.writerow([name,*actual," ".join(expected["inputDigests"]),
                      expected["pcmDigest"],got["pcmDigest"],expected["audioDigest"],got["audioDigest"],a,b])
        stream.flush()
        if a!=b or actual[:4]!=[hits,misses,evictions,oversized] or actual[-1] > budget*1024**2:
            raise ValueError((name, actual, hits, misses, evictions, oversized, a==b))
        return got

    with worker(enabled) as candidate:
        budget = 16
        x = item("shapes-512.png","What color is the square?")
        check("unscoped",x,0,0,None)
        check("first",x,0,1)
        check("unscoped-after-fill",x,0,0,None)
        check("other-session",x,0,1,"b")
        check("two-sessions",[dict(x,cacheSession="a"),dict(x,cacheSession="b"),
                              dict(x,cacheSession="c"),x],2,1,None)
        clear(candidate,"a")
        check("survives-other-reset",x,1,0,"b")
        check("own-reset",x,0,1)
        clear(candidate,"b")
        clear(candidate,"c")
        path = w/"alias.png"
        path.write_bytes((fixtures/"shapes-512.png").read_bytes())
        alias = dict(x,image=str(path))
        check("alias",alias,1,0)
        stamp = path.stat().st_mtime_ns
        code = (fixtures/"code768.png").read_bytes()
        path.write_bytes(code.ljust(path.stat().st_size, b"\0"))
        os.utime(path, ns=(stamp, stamp))
        check("same-size-same-path-same-time",alias,0,1)
        check("changed-prompt",dict(alias,prompt="Read the four digits shown."),1,0)
        clear(candidate,"a")
        full = item("full.mp4")
        fresh = check("native",full,0,4)
        for i in range(3):
            check(f"native-repeat-{i}",full,4,0)
        check("question",dict(full,prompt=start),4,0)
        muted = check("mute",dict(full,soundtrack=False),4,0)
        retimed = check("same-frames-new-time",item("retimed.mov"),4,0)
        replaced = check("same-frames-new-track",item("replaced.mov"),4,0)
        def info(reply): return reply["videoInfo"][0]
        if (info(retimed)["timestamps"]==info(muted)["timestamps"]
            or info(replaced)["soundtrackTokens"]==info(fresh)["soundtrackTokens"]
            or sum(info(muted)["soundtrackTokens"])):
            raise ValueError("Invalid timestamp or soundtrack controls")
        check("spoken",item("full.mp4","Answer the spoken question.", "ask-code.wav"),4,0)
        check("different-spoken",item("full.mp4","Answer the spoken question.", "ask-count.wav"),4,0)
        check("changed-frames",item("blue-red.mp4"),0,4)
        check("sampled-stills",dict(full,frames=2),0,2)
        check("sampled-repeat",dict(full,frames=2,prompt=start),2,0)
        clear(candidate,"a")
        check("odd-sample-count",item("odd.mp4"),0,4)
        check("odd-repeat",item("odd.mp4",start),4,0)
        check("wav-only",{"wave":str(fixtures/"fox396.wav"),"prompt":"Transcribe the audio."},0,0)
        check("image-and-wav",dict(x,wave=str(fixtures/"ask-count.wav")),0,1)
        check("new-wav",dict(x,wave=str(fixtures/"ask-code.wav")),1,0)
    with worker(enabled[:-1]+["--media-cache-mib=4"]) as candidate:
        budget = 4
        check("restart",x,0,1)
        check("fill",x,0,1,"b")
        check("touch",x,1,0)
        check("evict-oldest",x,0,1,"c",evictions=1)
        check("oversize",item("code768.png","Read the digits."),0,1,oversized=1)
        check("oversize-again",item("code768.png","Read the digits."),0,1,oversized=1)
        check("hot-survives",x,1,0)
        check("evicted",x,0,1,"b",evictions=1)
