set -eu
zsh payload.zsh > payload.txt
python3 -B wide-run.py confirm share,ollama 2 0 1 2 3 4 5 > confirm-console.log 2>&1
export CACHE=q8 REPLAYS=3 BENCH_PAUSE=0.25 NSUnbufferedIO=YES
share/long incident-handoff code-review fiction-analysis > share/long.jsonl
python3 -B ../metal-engine/evals/long-context/run.py score share/long.jsonl > share/score.txt
