from pathlib import Path
from urllib.error import HTTPError
import json
import os
import socket
import subprocess
import sys

work=Path(__file__).resolve().parent
previous=work.parent/"metal-engine-expanded-evals"
repo=work.parent/"metal-engine"
cases=json.loads((work/"cases.json").read_text())
sys.path.insert(0,str(previous))
import evals as common

def native():
    for case in cases:
        result=subprocess.run([str(work/"media-bench"),str(work/"cases.json"),case["name"]],
                              cwd=repo,text=True,capture_output=True,timeout=100)
        if result.returncode:
            print(json.dumps({"name":case["name"],"status":"error","error":result.stderr[:1200]}),flush=True)
            continue
        rows=[json.loads(line) for line in result.stdout.splitlines()]
        assert len(rows)==case["repeats"],(case["name"],result.stdout)
        for row in rows:
            print(json.dumps(row),flush=True)

def ollama():
    common.WORK=work
    with socket.socket() as listener:
        listener.bind(("127.0.0.1",0))
        common.BASE=f"http://127.0.0.1:{listener.getsockname()[1]}"
    warm={
        "text":common.case("warm","warm","Give one short word."),
        "asr":{**common.suite()[0]},
        "image":common.suite()[8],
        "mixed":common.suite()[11],
    }
    with common.server(1,"media-ollama.log") as (server,_):
        for case in cases:
            try:
                for trial in range(case["repeats"]):
                    try:
                        common.warmup(warm[case["mode"]])
                        row=common.chat(case)
                        row.update(name=case["name"],trial=trial,peakMB=common.memory(server.pid))
                        print(json.dumps(row),flush=True)
                    finally:
                        # Give each measured row an independent runner peak and
                        # a warm but unrelated image/audio/prompt cache.
                        common.unload()
            except (HTTPError, RuntimeError, TimeoutError) as exc:
                row={"name":case["name"],"status":"error","error":str(exc)}
                if isinstance(exc,HTTPError):
                    row["body"]=exc.read().decode(errors="replace")
                print(json.dumps(row),flush=True)

if __name__=="__main__":
    {"native":native,"ollama":ollama}[sys.argv[1]]()
