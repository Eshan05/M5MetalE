from pathlib import Path
import subprocess as sp, json, time, sys, socket, concurrent.futures, urllib.error, threading
from requests import cases,f
sys.path.insert(0,'../metal-engine-expanded-evals')
import evals as e
e.WORK=Path.cwd()
with socket.socket() as s:
 s.bind(('127.0.0.1',0)); e.BASE=f'http://127.0.0.1:{s.getsockname()[1]}'
cases['reordered']=[cases['four'][i] for i in (0,2,3,1)]
warm=[dict(image=str(f.parent.parent/'metal-engine-m5-bench/earth-512.png'),wave=str(f/'fox396.wav'),prompt='Describe this briefly.',limit=3)]
def as_api(req): return dict(req,image={'png':req['image']})
exe='../metal-engine/.build/release/lfm3-check'
def native(mode,req):
 with sp.Popen([exe,'--media-batch']+(['--serial'] if mode=='serial' else []),stdin=sp.PIPE,stdout=sp.PIPE,text=True) as p:
  for batch in (warm,req):
   start=time.monotonic()
   print(json.dumps(batch),file=p.stdin,flush=True)
   data=json.loads(p.stdout.readline())
   data.update(wall=time.monotonic()-start)
  p.stdin.close(); assert p.wait()==0
 return {**data,'count':sum(map(len,data['generated']))}
def ollama(req,i):
 with e.server(4,'media-ollama-'+str(i)+'.log') as (p,_):
  e.warmup(as_api(warm[0]))
  lock=threading.Barrier(len(req)+1)
  def chat(x):lock.wait();return e.chat(as_api(x))
  with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
   jobs=[ex.submit(chat,q) for q in req]
   start=time.monotonic();lock.wait(); rows=[j.result(timeout=100) for j in jobs]
   wall=time.monotonic()-start
  peak=e.memory(p.pid)
  e.unload()
 return dict(rows=rows,text=[r['text'] for r in rows],wall=wall,count=sum(r['generatedCount'] for r in rows),peakMB=peak,firstTokenMS=[r['ttft'] for r in rows],inputLengths=[r['promptTokens'] for r in rows])
with open('media.jsonl','x') as stream:
 for b,key in enumerate(['two','four','reordered','reordered','four','two','video','video']):
  req=cases[key]
  arms=['serial','native']+([] if key=='video' else ['ollama'])
  if b%2:arms.reverse()
  rows={}
  for arm in arms:
   r=ollama(req,b) if arm=='ollama' else native(arm,req)
   r.update(block=b,case=key,arm=arm,rate=r['count']/r['wall'])
   rows[arm]=r
   print(json.dumps(r),file=stream,flush=True)
   print(b,key,arm,round(r['wall'],3),round(r['rate'],1),r['count'],r.get('maxActive'),r['inputLengths'],round(r['peakMB']),flush=True)
  print('parity',rows['serial']['generated']==rows['native']['generated'],flush=True)
