"""One private fixture worker. Alternate cache or pipeline with baseline."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1]).resolve()
video = sys.argv[2] == "overlap"
fixtures = Path("evals/m5-air/repro/fixtures").resolve()
files = [fixtures / name for name in ("shapes-512.png", "code768.png", "invoice.png")]
clips = [root / "movies" / name for name in ("full.mp4", "odd.mp4")]
targets = clips if video else files + clips
if "--long" in sys.argv:
    targets = [root / "movies" / "long.mp4"]
with subprocess.Popen([root / ("overlap" if video else "mediaProbe")], text=True,
                      stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
    def run(path, candidate, prompt):
        key = 'video' if path.suffix == '.mp4' else 'image'
        item = {key: str(path), 'prompt': prompt, 'limit': 8}
        proc.stdin.write((' ' if candidate else '') + json.dumps([item]) + '\n')
        proc.stdin.flush()
        stats = list(map(int, proc.stdout.readline().split()))
        reply = json.loads(proc.stdout.readline())
        evidence = [reply.get(k) for k in ('generated', 'inputLengths', 'sampleTimes', 'videoInfo')]
        digest = hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()
        return [*stats, reply['preparedMS'], reply['firstTokenMS'][0], reply['completedMS'][0], digest]

    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(['file', 'round', 'candidate', 'hits', 'misses', 'bytes', 'prepare_ms', 'first_ms', 'wall_ms', 'digest'])
    for path in targets:
        for r in range(5):
            both = []
            for arm in ((0, 1) if r % 2 == 0 else (1, 0)):
                row = run(path, arm, 'Describe this briefly.' if r % 2 else 'What colors are visible?')
                both.append(row[-1])
                out.writerow([path.name, r, arm, *row])
                sys.stdout.flush()
            if both[0] != both[1]:
                raise ValueError((path, r, both))
    if not video:
        # Same pathname, different content. A hit on the old features must fail.
        alias = root / 'change.png'
        for i, path in enumerate(files[:2]):
            alias.write_bytes(path.read_bytes())
            control = run(alias, False, 'Describe this briefly.')
            candidate = run(alias, True, 'Describe this briefly.')
            if candidate[-1] != control[-1] or (i and candidate[0]):
                raise ValueError("Stale image hit")
