set -eu
cp -R .build/release/MetalEngine_MetalEngine.bundle integrated/
for t in stop replay; do zsh link.zsh "integrated/$t" >integrated/$t.build 2>&1; done
./integrated/stop >integrated/stop.log 2>integrated/stop.err
./integrated/replay spec-cases.json 8 serial,both >integrated/check.jsonl 2>integrated/check.err
python3 -B grade.py integrated/check
