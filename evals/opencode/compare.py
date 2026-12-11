"""Local OpenCode 2 regression. Only generated files inside a new Scratch directory."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "agent"))
sys.path.insert(0, str(ROOT / "evals/long-context"))
import serve
import run as context

CASES = {
    "lookup": ("Read depot.txt. Return just the active depot code.", "REED-5718", ["depot.txt"]),
    "follow": ("Read route.txt, then read the file it points to. Return only the active zone code.",
               "PINE-4073", ["route.txt", "region.txt"]),
    "absent": ("Read depot.txt. What is the supervisor's email? If it isn't listed, reply only UNKNOWN.",
               "UNKNOWN", ["depot.txt"]),
    "edit": ("Read flags.ini and change only the value of retries to 8. Save it with the edit tool. "
             "Leave everything else unchanged.", None, ["flags.ini"]),
}
FILES = {"depot.txt": "Retired depot: WREN-8391\nActive depot: REED-5718\n",
         "route.txt": "The active zone record is in region.txt.\n",
         "region.txt": "Active zone: PINE-4073\n",
         "flags.ini": "timeout=120\nretries=3\nverbose=false\n"}


@contextmanager
def endpoint(arm, out):
    if arm == "ollama":
        with context.ollama_server(out / "ollama.log") as (base, _):
            yield base, "ollama"
    else:
        with serve.Server() as server:
            server.worker.start()
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                yield server.url, server.key
            finally:
                server.shutdown()


def execute(url, key, task, arm, out, work, home):
    for name, value in FILES.items():
        (work / name).write_text(value)
    text, expected, reads = CASES[task]
    provider = serve.provider(url)
    provider["body"] = dict(temperature=0, think=False)
    model = provider["models"]["omni"]
    model["limit"]["output"] = 512
    rules = [dict(action="*", resource="*", effect="deny")]
    rules.extend(dict(action="read", resource=name, effect="allow") for name in FILES)
    if task == "edit":
        rules.append(dict(action="edit", resource="flags.ini", effect="allow"))
    config = dict(model="local-metal/omni", providers={"local-metal": provider},
                  update="disable", share="disabled", snapshots=False, warming=False,
                  agents={"probe": dict(mode="primary", steps=5, system="You are a repository assistant. "
                        "Use the available tools for local files. Do not guess. Respond concisely.")},
                  permissions=rules)
    env = {k: os.environ[k] for k in ("PATH", "TMPDIR", "LANG", "USER", "SHELL") if k in os.environ}
    env.update(HOME=str(home), XDG_CONFIG_HOME=str(home / ".config"), XDG_CACHE_HOME=str(home / ".cache"),
               XDG_DATA_HOME=str(home / ".local/share"), XDG_STATE_HOME=str(home / ".local/state"),
               OPENCODE_CONFIG_CONTENT=json.dumps(config), METALENGINE_KEY=key, DO_NOT_TRACK="1",
               OPENCODE_DISABLE_MODELS_FETCH="1", OPENCODE_DISABLE_AUTOUPDATE="1")
    args = ["opencode", "run", "--standalone", "--agent", "probe", "--format", "json",
            "--title", "Local evaluation", "--model", "local-metal/omni", text]
    with (out / (task + ".jsonl")).open("x") as stdout, (out / (task + ".err")).open("x") as stderr:
        start = time.monotonic()
        try:
            result = subprocess.run(args, cwd=work, env=env, stdout=stdout, stderr=stderr, timeout=90)
            code = result.returncode
        except subprocess.TimeoutExpired:
            code = 124
        wall = time.monotonic() - start
    events = [json.loads(line) for line in (out / (task + ".jsonl")).read_text().splitlines()]
    tools = [e["part"] for e in events if e["type"] == "tool_use"]
    completed = [p for p in tools if p["state"]["status"] == "completed"]
    files = {Path(p["state"]["input"].get("path", "")).name for p in completed if p["tool"] == "read"}
    answer = "".join(e["part"]["text"] for e in events if e["type"] == "text").strip()
    hits = set(reads) <= files and code == 0 and len(completed) == len(tools)
    if task == "edit":
        (out / "flags-after.ini").write_bytes((work / "flags.ini").read_bytes())
        hits &= (work / "flags.ini").read_text() == FILES["flags.ini"].replace("retries=3", "retries=8")
        hits &= any(p["tool"] in ("edit", "patch", "write") for p in completed)
    else:
        hits &= answer == expected
    cached = [e["part"]["tokens"]["cache"]["read"] for e in events if e["type"] == "step_finish"]
    return dict(arm=arm, task=task, seconds=round(wall, 3), passed=hits, exit=code, answer=answer,
                tools=[p["tool"] for p in completed], cached=cached)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    context.checkpoint_tokenizer_path()
    root = args.output.resolve()
    root.mkdir(mode=0o700)
    work, home = root / "files", root / "home"
    work.mkdir()
    home.mkdir()
    os.environ["OLLAMA_CONTEXT_LENGTH"] = "32768"
    with (root / "runs.jsonl").open("x") as log:
        for i, arm in enumerate(["metal", "ollama", "ollama", "metal"]):
            out = root / f"{i}-{arm}"
            out.mkdir()
            with endpoint(arm, out) as (url, key):
                warm = out / "warmup"
                warm.mkdir()
                execute(url, key, "lookup", arm, warm, work, home)
                for task in (list(CASES) if i < 2 else list(reversed(CASES))):
                    row = execute(url, key, task, arm, out, work, home)
                    row["block"] = i
                    print(json.dumps(row), file=log, flush=True)
                    print(i, arm, task, row["passed"], row["seconds"], row["tools"], row["exit"], flush=True)


if __name__ == "__main__":
    main()
