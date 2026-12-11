"""Build a throwaway M5 profiling copy and record prepared decode samples."""
import argparse
import json
from pathlib import Path
import shutil
from subprocess import run
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'evals/long-context'))
import run as archive


def inputs():
    archive.tokenizer()
    fixtures = {c['name']: c for c in archive.fixtures()}
    for i, name in enumerate(('incident-handoff', 'code-review', 'fiction-analysis')):
        case = fixtures[name]
        for n in ((32640, 4096) if i % 2 else (4096, 32640)):
            ids = (case['prefix'] + case['nextTurn'])[-n:]
            if len(ids) != n:
                raise ValueError(f'Short fixture {name}')
            yield dict(name=name, prefix=ids[:-1], nextTurn=ids[-1:], limit=128)


def build(tmp):
    shutil.copytree(ROOT / 'Sources/MetalEngine', tmp / 'Sources/MetalEngine')
    shutil.copy(ROOT / 'Package.swift', tmp)
    for name in ('lfm3-check', 'metal-engine'):
        stub = tmp / 'Sources' / name
        stub.mkdir()
        (stub / 'main.swift').write_text('// library-only diagnostic build\n')
    run(['patch', '-f', '-p0', '-F0', '-i', HERE / 'probe.patch'], cwd=tmp, check=True)
    run(['swift', 'build', '-c', 'release', '-j', '4', '-Xswiftc', '-enable-testing',
         '--target', 'MetalEngine'], cwd=tmp, check=True)
    release = tmp / '.build/release'
    bundle = 'MetalEngine_MetalEngine.bundle'
    shutil.copytree(release / bundle, tmp / bundle)
    run(['swiftc', '-swift-version', '6', '-O', '-I', release / 'Modules',
         HERE / 'Replay.swift', *sorted((release / 'MetalEngine.build').glob('*.swift.o')),
         '-framework', 'ImageIO', '-framework', 'CoreGraphics', '-o', tmp / 'profile'],
        cwd=tmp, check=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path, help='New directory for raw measurements')
    cli.add_argument('--smoke', action='store_true', help='One 4K case, one measured round')
    args = cli.parse_args()
    output = args.output.resolve()
    cases = list(inputs())
    output.mkdir()
    with tempfile.TemporaryDirectory(dir=output) as folder:
        tmp = Path(folder)
        build(tmp)
        (tmp / 'cases.json').write_text(json.dumps(cases))
        counts = ('1', '1') if args.smoke else ('4', '6')
        with (output / 'profile.jsonl').open('x') as raw:
            run([tmp / 'profile', 'cases.json', *counts], cwd=tmp, stdout=raw, check=True)
