import csv,sys,math,hashlib,json,statistics
from pathlib import Path
def digest(ids):
 return hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()
def read(name):
 data=[r for r in map(json.loads,Path(name+'.jsonl').read_text().splitlines()) if r['trial']>=0]
 a,b=[[r for r in data if r['mode']==k] for k in (0,1)]
 assert len(a)==len(b)==(12 if name.endswith('b') else 8) and all(r['trial']==c['trial'] and r['ids']==c['ids'] for r,c in zip(a,b))
 return data
def score(d):
 rates=[]
 for mode in [0,1]:
  g=[r for r in d if r['mode']==mode]
  tt=[t[-1] for r in g for t in r['timestamps']]
  nt=sum(len(q) for r in g for q in r['ids'])
  rates.append(nt/sum(r['total'] for r in g))
  print('rate %.2f  completion95 %.3f  GPU mJ/tok %.2f' % (rates[-1],sorted(tt)[math.ceil(.95*len(tt))-1],sum(r.get('deliveredGPUmJ',0) for r in g)/nt))
 print('delta %.2f%%' % (100*(rates[1]/rates[0]-1)))
with open('batch-summary.csv','w') as f:
 w=csv.writer(f,lineterminator='\n')
 w.writerow(['run','pair','candidate','tokens','elapsed_s','device_gpu_mj','thermal','finish_s','token_ids_sha256'])
 for name in ['burst','mixed','partial','partialQ','width3','width3b','width2','width2b']:
  if not Path(name+'.jsonl').exists(): continue
  print(name)
  records=read(name)
  score(records)
  for r in records:
   w.writerow([name,r['trial'],r['mode'],sum(map(len,r['ids'])),r['total'],r.get('deliveredGPUmJ',''),r['thermal'],' '.join(str(t[-1]) for t in r['timestamps']),digest(r['ids'])])
for name in ['width2','width3']:
 print('combined',name);score(read(name)+read(name+'b'))
