from pathlib import Path
import subprocess as sp, time, sys, threading, ctypes, json, socket, random, math, statistics as st, os
sys.path.insert(0,'../metal-engine-expanded-evals')
import evals as e
w=e.WORK=Path.cwd()
cases=json.load(open('images.json'))
with socket.socket() as s:
 s.bind(('127.0.0.1',0));e.BASE=f'http://127.0.0.1:{s.getsockname()[1]}'
lib=ctypes.CDLL('/usr/lib/libproc.dylib')
def sample(pid):
 c=(ctypes.c_uint64*48)()
 assert lib.proc_pid_rusage(pid,4,ctypes.byref(c))==0
 return [c[9]/1e6,c[30]/1e6]
def measure(pid,call):
 done=threading.Event();raw=[]
 def poll():
  while not done.is_set():
   t=time.perf_counter()
   try: live,peak=sample(pid)
   except AssertionError:break
   raw.append([round((t-start)*1e3,3),live,peak,round((time.perf_counter()-t)*1e6,2)])
   done.wait(.01)
 start=time.perf_counter()
 t=threading.Thread(target=poll);t.start()
 try: row=call()
 finally:done.set();t.join()
 row['externalMS']=(time.perf_counter()-start)*1000
 row['samples']=raw
 row['p95MB']=sorted(i[1] for i in raw)[math.ceil(.95*len(raw))-1]
 row['probeCPUus']=sum(i[3] for i in raw)
 return row
def run(engine,c,srv):
 start=time.perf_counter()
 if engine=='ollama':
  try:
   e.warmup(cases[-1])
   pid=int(sp.check_output(['pgrep','-P',str(srv.pid)],text=True).strip())
   warmMS=(time.perf_counter()-start)*1000
   row=measure(pid,lambda:e.chat(c))
   row.update(peakMB=sample(pid)[1],input=row['promptTokens'],warmMS=warmMS)
  finally:e.unload()
 else:
  with sp.Popen(['./'+engine.split(':')[0]+'/media','images.json',c['name'],'sync',engine.split(':')[-1]],stdin=sp.PIPE, stdout=sp.PIPE,text=True) as p:
   warm=json.loads(p.stdout.readline())
   assert p.stdout.readline().strip()=='ready'
   warmMS=(time.perf_counter()-start)*1000
   def call():
    p.stdin.write('\n');p.stdin.flush()
    return json.loads(p.stdout.readline())
   row=measure(p.pid,call)
   row.update(text=e.decode(row['generated']),warmMS=warmMS,warm=warm)
   assert p.wait(timeout=10)==0
 assert row['peakMB']>=row['p95MB']-.1
 return row
def main():
 tag,engines,n=sys.argv[1:4]; engines=engines.split(',')
 ids=list(map(int,sys.argv[4:])) or list(range(6))
 rng=random.Random(20261212)
 with open(tag+'.jsonl','x') as out,e.server(1,tag+'.log') as (srv,_):
  for b in range(int(n)):
   rng.shuffle(ids)
   for i in ids:
    c=cases[i]
    order=engines[::(-1 if (i+b)%2 else 1)]
    counts=[]
    for engine in order:
     for wait in range(1):
      th=int(sp.check_output(['../metal-engine-jain/thermal']))
      if th==0:break
      pass
     row=run(engine,c,srv)
     row.update(beforeThermal=th,afterThermal=int(sp.check_output(['../metal-engine-jain/thermal'])),waited=wait*3)
     row.update(engine=engine,name=c['name'],block=b,order=order)
     print(json.dumps(row),file=out,flush=True)
     print(b,c['name'],engine,row['input'],round(row['ttft']),round(row['peakMB']),round(row['p95MB']),row['text'][:70],flush=True)
     counts.append(row['input'])
    assert len(set(counts))==1,counts
if __name__=='__main__':main()
