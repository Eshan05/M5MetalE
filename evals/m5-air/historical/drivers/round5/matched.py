from pathlib import Path
import array, contextlib, json, math, os, socket, struct, subprocess as sp, sys, time, wave
sys.path.insert(0,'../metal-engine-expanded-evals')
import evals as e
e.WORK=Path.cwd()
def port():
 with socket.socket() as s:
  s.bind(('127.0.0.1',0)); e.BASE=f'http://127.0.0.1:{s.getsockname()[1]}'
texts=json.load(open('prompts.json'))
design=json.load(open('design.json'))
clock=time.perf_counter
@contextlib.contextmanager
def workers(n):
 ps=[]
 try:
  for _ in range(n):
   ps.append(sp.Popen([sys.executable,'-c','import hashlib; b=bytes(131072)\nwhile True: hashlib.sha256(b).digest()']))
  yield
 finally:
  for p in ps:p.terminate()
  for p in ps:p.wait()
@contextlib.contextmanager
def native():
 with sp.Popen(['./matched'] + mode,stdin=sp.PIPE,stdout=sp.PIPE) as proc:
  try:
   assert proc.stdout.readline().strip()==b'ready'
   yield proc
  finally:
   proc.stdin.close()
   try:proc.wait(timeout=10)
   except sp.TimeoutExpired: proc.kill()
def attempt(engine,idx,b,proc,server,folder):
 prompt=texts[idx]
 seed=[12,42,17,33,44,55,66,77,88,99,111,307,413][idx]+b['offset']
 meta={}; chunks=[]; marks=[]; reason=''
 t0=time.time(); start=clock()
 if engine=='metal':
  proc.stdin.write(f'{seed}\t{prompt}\n'.encode());proc.stdin.flush()
  while True:
   n=struct.unpack('<I',proc.stdout.read(4))[0]
   if not n:break
   chunk=proc.stdout.read(n)
   assert len(chunk)==n
   marks.append(clock()-start);chunks.append(chunk)
  total=clock()-start
  meta=json.loads(proc.stdout.readline());reason=meta['failure']
 else:
  try:
   with e.post('/v1/audio/speech',dict(model=e.MODEL,input=prompt,voice='default',response_format='pcm')) as r:
    while True:
     chunk=r.read(2880 if not chunks else 3840)
     if not chunk:break
     marks.append(clock()-start);chunks.append(chunk)
    total=clock()-start
  except Exception as ex:
   total=clock()-start;reason=str(ex)
 raw=b''.join(chunks)
 if not raw or len(raw)%2 or len(chunks[0])!=2880:reason=reason or 'invalid PCM'
 samples=array.array('h',raw)
 if not any(samples):reason=reason or 'silent'
 if engine=='metal' and not reason:
  assert meta['samples']==len(samples) and total>=meta['total']
 name=f'{engine}-{idx:02d}.wav'
 with wave.open(str(folder/name),'wb') as w:
  w.setparams((1,2,24000,0,'NONE','PCM'));w.writeframes(raw)
 ready=0; deficit=0
 for mark,c in zip(marks,chunks):
  deficit=max(deficit,mark-marks[0]-ready);ready+=len(c)/48000
 return dict(block=b['block'],load=b['load'],idx=idx,arm=engine,start=t0,total=total,pcm=len(samples),duration=len(samples)/24000,first=marks[0] if marks else None,rate=len(samples)/24000/total,deficit=deficit,marks=marks,sizes=[len(x)//2 for x in chunks],reason=reason,meta=meta,seed=seed if engine=='metal' else None,filename=str(folder/name),peak=max(map(abs,samples),default=0),clip=sum(abs(x)>=32767 for x in samples))
def run(b):
 port()
 folder=Path(f"b{b['block']}");folder.mkdir()
 (folder/'power').write_text(sp.check_output(['pmset','-g','batt'],text=True)+''.join(x for x in sp.check_output(['pmset','-g'],text=True).splitlines() if 'powermode' in x))
 with (folder/'results.jsonl').open('x') as out,workers(b['load']),e.server(1,folder/'server.log') as (server,_),native() as proc:
  for i in b['order']:
   order=['metal','ollama'] if i in b['metalFirst'] else ['ollama','metal']
   for arm in order:
    r=attempt(arm,i,b,proc,server,folder)
    print(json.dumps(r),file=out,flush=True)
    print(b['block'],i,arm,round(r['rate'],2),round((r['first'] or 0)*1000),r['reason'],flush=True)
  e.unload()

mode=['budgetOnly']
port()
folder=Path('replay')
folder.mkdir()
with native() as proc, (folder/'results.jsonl').open('x') as out:
 for i in [0,12]:
  r=attempt('metal',i,design[0],proc,None,folder)
  print(json.dumps(r),file=out,flush=True)
  print(i,r['duration'],r['reason'],r['meta'],flush=True)
mode=[]
for i in range(2):
 b=dict(design[i],block=8+i,load=0)
 run(b)
