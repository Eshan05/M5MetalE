from pathlib import Path
import json,sys,statistics as st,math
ref={r["name"]:r["tokens"] for f in ["known","new"] for r in map(json.loads,open('../metal-engine-round21/'+f+'.jsonl'))}
def score(tag):
 data=list(map(json.loads,open(tag+'.jsonl')))
 report={}
 for name in dict.fromkeys(r['name'] for r in data):
  totals=[r for r in data if r['name']==name]
  assert all(r['generated']==ref[name] and len(r['gaps'])==128 for r in totals)
  modes=list(dict.fromkeys(r['mode'] for r in totals))
  if len(modes)<2:continue
  report[name]={}
  for mode in modes:
   runs=[r for r in totals if r['mode']==mode and r['round']>=0]
   if not runs:continue
   assert len({(r['attempted'],r['accepted']) for r in runs})==1
   attempts,hits=runs[0]['attempted'],runs[0]['accepted']
   rate=128*len(runs)/sum(r['time'] for r in runs)
   if mode=='serial':base=rate
   gaps=sorted(1e3*(b-a) for r in runs for a,b in zip(r['gaps'],r['gaps'][1:]))
   gpu=st.mean(r['gpu']*1e3/128 for r in runs)
   # Diagnostic approximation assuming a final unpaired token costs one mean serial step.
   last=128-hits-attempts
   brk=(128*base/rate-last)/attempts-1 if attempts else 0
   d=dict(n=len(runs),accepted=hits,attempted=attempts,acceptance=hits/max(attempts,1),rate=rate,delta=100*(rate/base-1),p95=gaps[math.ceil(.95*len(gaps))-1],gpuMS=gpu,breakEven=brk,peakMB=max(r['peak'] for r in runs))
   report[name][mode]=d
   print(name,mode,len(runs),f'{hits}/{attempts}',*(round(d[k],3) for k in ('rate','delta','p95','gpuMS','breakEven')))
 Path(tag+'-summary.json').write_text(json.dumps(report,indent=2)+'\n')
for f in sys.argv[1:]:score(f)
