from pathlib import Path
import sys,json,time,concurrent.futures,socket,subprocess as sp,threading,ctypes,math,statistics as st
sys.path.insert(0,'../metal-engine-expanded-evals')
import evals as e
e.WORK=Path.cwd()
with socket.socket() as s:
 s.bind(('127.0.0.1',0));e.BASE=f'http://127.0.0.1:{s.getsockname()[1]}'
lib=ctypes.CDLL('/usr/lib/libproc.dylib')
class Sample:
 def __init__(self,pid):
  self.pid=pid;self.stop=threading.Event();self.rows=[]
  self.t=threading.Thread(target=self.run);self.t.start()
 def run(self):
  r=(ctypes.c_uint64*48)()
  while not self.stop.is_set():
   if lib.proc_pid_rusage(self.pid,4,ctypes.byref(r))==0:self.rows.append(r[9]/1e6)
   self.stop.wait(.015)
 def done(self):
  self.stop.set();self.t.join()
  return sorted(self.rows)[math.ceil(.95*len(self.rows))-1]
def ollama(cases,tag):
 with e.server(4,'compare-'+tag+'.log') as (p,_):
  e.warmup({'prompt':'Hello','wave':None})
  sync=threading.Barrier(5)
  def req(c):
   sync.wait();return e.chat(c)
  with concurrent.futures.ThreadPoolExecutor(max_workers=4) as t:
   jobs=[t.submit(req,c) for c in cases]
   mon=Sample(int(sp.check_output(['pgrep','-P',str(p.pid)])))
   try:
    start=time.monotonic();sync.wait()
    results=[f.result() for f in jobs]
    wall=time.monotonic()-start
   finally:p95=mon.done()
  result=dict(total=wall,out=results,rate=sum(x['generatedCount'] for x in results)/wall,peakMB=e.memory(p.pid),p95=p95,last=max(x['ttft'] for x in results))
  e.unload()
  return result
def native(a,name,h):
 with sp.Popen([a+'/sync',name+'.json','1',h],stdin=sp.PIPE,stdout=sp.PIPE) as p:
  assert p.stdout.readline().strip()==b'ready'
  m=Sample(p.pid)
  try:
   p.stdin.write(b'1\n');p.stdin.flush()
   row=json.loads(p.stdout.readline())
  finally:row95=m.done()
  assert p.wait()==0
  row['p95']=row95;row['last']=max(t[0] for t in row['timestamps'])*1000
  return row
with open('compare.jsonl','x') as f:
 for i,(n,h) in enumerate([('burst','bf'),('burst','nv'),('mixed','bf'),('mixed','bf'),('burst','nv'),('burst','bf')]):
  cases=json.load(open(n+'.json'))
  rows={}
  for a in (['base','joined','ollama'] if i%2==0 else ['ollama','joined','base']):
   row=ollama(cases,str(i)) if a=='ollama' else native(a,n,h)
   row.update(arm=a,block=i,head=h,case=n)
   print(json.dumps(row),file=f,flush=True)
   print(i,n,h,a,round(row['rate'],1),round(row['last'],2),round(row['peakMB']),round(row['p95']),flush=True)
   rows[a]=row
  assert rows['base']['ids']==rows['joined']['ids']
  print('matching counts',all(x['promptTokens']==len(y['ids']) and x['generatedCount']==len(z) for x,y,z in zip(rows['ollama']['out'],cases,rows['joined']['ids'])),flush=True)
