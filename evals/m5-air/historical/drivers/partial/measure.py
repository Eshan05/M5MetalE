import sys,subprocess,time,json,os
from pathlib import Path
sys.path.insert(0,os.environ['root']+'/../metal-engine-round19')
from energy import Meter
m=Meter()
for name,opts in [('partial',[]),('partialQ',['q8'])]:
 with open('../'+name+'.jsonl','x') as f:
  b=subprocess.Popen(['./batch','../mixed.json','8','0,1',*opts],stdout=subprocess.PIPE,text=True)
  for line in b.stdout:
   e={k+u:v for k,u,v in m.read()}
   r=json.loads(line)
   print(json.dumps(dict(**r,deliveredGPUmJ=e['GPUmJ'])),file=f,flush=True)
  assert b.wait()==0
