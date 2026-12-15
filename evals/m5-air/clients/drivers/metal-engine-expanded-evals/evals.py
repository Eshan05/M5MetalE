from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import base64
import ctypes
import json
import os
import re
import signal
import statistics
import subprocess as sp
import sys
import time
from urllib.request import Request, urlopen

from fixtures import WORK, ROOT, F, IMG, REPO, REFERENCE, RARE, LONG, ASK, ASR, image

MODEL='lfm3-omni:latest'
BASE='http://127.0.0.1:11509'
OPT={'num_ctx':4096,'temperature':0,'seed':42}
BIN=WORK/'engine/.build/release/lfm3-check'
CODE={'raw':str(F/'code768.rgb'),'png':str(F/'code768.png'),'width':768,'height':768}
U=lambda name: str(F/(name+'.wav'))
root=Path(os.environ.get('OLLAMA_MODELS') or Path.home()/'.ollama/models')
manifest=json.loads((root/'manifests/registry.ollama.ai/library/lfm3-omni/latest').read_bytes())
tok_layer=next(x for x in manifest['layers'] if x.get('name')=='tokenizer.json')
tok=json.loads((root/'blobs'/tok_layer['digest'].replace(':','-')).read_bytes())['model']
vocab=tok['vocab']
inverse={v:k for k,v in vocab.items()}
merges={tuple(item.split() if isinstance(item,str) else item):i for i,item in enumerate(tok['merges'])}
visible=set(range(33,127))|set(range(161,173))|set(range(174,256))
byte_chars={b:chr(b) for b in visible}
byte_chars.update({b:chr(256+i) for i,b in enumerate(sorted(set(range(256))-visible))})
char_bytes={c:b for b,c in byte_chars.items()}
pattern=re.compile(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\nA-Za-z0-9]?[A-Za-z]+|[0-9]{1,3}| ?[^\sA-Za-z0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")

@lru_cache(maxsize=8192)
def piece(txt):
    parts=list(''.join(byte_chars[b] for b in txt.encode()))
    while len(parts)>1:
        ranked=[(merges.get(pair,10**9),i) for i,pair in enumerate(zip(parts,parts[1:]))]
        priority, index=min(ranked)
        if priority==10**9: break
        parts[index:index+2]=[parts[index]+parts[index+1]]
    return [vocab[p] for p in parts]

def encode(text):
    assert text.isascii()
    parts=pattern.findall(text)
    assert ''.join(parts)==text
    return [i for segment in parts for i in piece(segment)]

def decode(ids):
    special={124901,124902}
    return bytes(char_bytes[c] for i in ids if i not in special for c in inverse[i]).decode(errors='replace')

def case(name, mode, prompt, expect='', wave=None, img=None, limit=24, repeats=3):
    ids=[124894,124899,5922,207] + ([125031] if wave else []) + ([125030] if img else [])
    ids += encode(prompt)+[124900,207,124899,63514,207,124901,124902]
    return dict(name=name,mode=mode,prompt=prompt,expect=expect,wave=wave,image=img,limit=limit,repeats=repeats,ids=ids)

def suite():
    filler=('The depot keeps a log of ordinary paperwork, filing dates, supply movements, equipment numbers, and weekly cleaning records. '
            'Nothing in this log changes the identifier in the first line. ')
    def retrieval(n):
        return 'The release code is KITE-7391. '+filler*n+'What is the release code from the first line? Return only the code.'
    return [
        case('fox396','asr',ASR,'The quick brown fox jumps over the lazy dog.',U('fox396'),limit=64),
        case('librispeech','asr',ASR,REFERENCE,U('public16'),limit=96),
        case('noise5db','asr',ASR,REFERENCE,U('noisy'),limit=96),
        case('stereo44k','asr',ASR,REFERENCE,U('stereo'),limit=96),
        case('proper_names','asr',ASR,RARE,U('names'),limit=96),
        case('long_speech','asr',ASR,' '.join(LONG),U('long'),limit=160,repeats=2),
        case('silence','asr',ASR,'',U('silent'),limit=32),
        case('shapes','image','How many shapes are there and what color is the square? Answer briefly.','2; blue',img=image('shapes')),
        case('continent','image','Which continent is near the center of the globe? Answer with only its name.','North America',img=image('earth')),
        case('ocr768','image','Read the four digits shown. Return only the digits.','7352',img=CODE),
        case('spoken_count','mixed',ASK,'2; blue',U('ask-count'),image('shapes')),
        case('spoken_continent','mixed',ASK,'North America',U('ask-earth'),image('earth')),
        case('spoken_ocr768','mixed',ASK,'7352',U('ask-code'),CODE),
        case('math','text','What is 239 times 47? Reply with just the integer.','11233'),
        case('story128','text','Write at least 700 words about an engineer discovering a hidden garden. Start directly with the story and do not summarize.',limit=128),
        case('retrieve1k','text',retrieval(28),'KITE-7391',limit=24,repeats=2),
        case('retrieve3k','text',retrieval(92),'KITE-7391',limit=24,repeats=2),
    ]

@lru_cache(maxsize=None)
def b64(path):
    return base64.b64encode(Path(path).read_bytes()).decode()

def post(path, obj, timeout=90):
    return urlopen(Request(BASE+path,json.dumps(obj).encode(),{'Content-Type':'application/json'}),timeout=timeout)

@contextmanager
def server(parallel, logname):
    path=WORK/logname
    with path.open('w') as log:
        child=sp.Popen(['ollama','serve'],stdout=log,stderr=log,start_new_session=True,
            env={**os.environ,'OLLAMA_HOST':BASE.split('//')[1],'OLLAMA_DEBUG':'1','OLLAMA_NO_CLOUD':'1','OLLAMA_NUM_PARALLEL':str(parallel)})
        try:
            for i in range(100):
                try:
                    with urlopen(BASE+'/api/version',timeout=1) as h:
                        print('Ollama',json.load(h), 'parallel',parallel,flush=True)
                    break
                except OSError: time.sleep(.1)
            else: raise RuntimeError("Server failed to start")
            yield child,path
        finally:
            os.killpg(child.pid,signal.SIGTERM)
            try: child.wait(timeout=5)
            except sp.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL)
                child.wait()

def attachments(c):
    return ([b64(c['wave'])] if c.get('wave') else [])+([b64(c['image']['png'])] if c.get('image') else [])

def warmup(c):
    media=attachments(c)
    req=dict(model=MODEL,raw=True,stream=False,prompt=''.join(f'[img-{i}]' for i in range(len(media)))+'Inspect the attachments.',
             options={**OPT,'num_predict':1})
    if media: req['images']=media
    with post('/api/generate',req) as response: json.load(response)

def unload():
    with post('/api/generate',{'model':MODEL,'keep_alive':0}) as response: json.load(response)
    for i in range(100):
        with urlopen(BASE+'/api/ps',timeout=2) as h:
            if not json.load(h)['models']: return
        time.sleep(.02)
    raise RuntimeError('runner did not unload')

def memory(pid):
    counters=(ctypes.c_uint64*48)()
    lib=ctypes.CDLL('/usr/lib/libproc.dylib')
    peaks=[]
    for value in sp.run(['pgrep','-P',str(pid)],capture_output=True,text=True).stdout.split():
        if lib.proc_pid_rusage(int(value),4,ctypes.byref(counters))==0:
            peaks.append(counters[30]/1e6)
    return max(peaks,default=None)

def chat(c):
    images=attachments(c)
    msg={'role':'user','content':c['prompt']}
    if images: msg['images']=images
    start=time.monotonic()
    first=None
    stats={}
    output=[]
    with post('/api/chat',dict(model=MODEL,messages=[msg],stream=True,options={**OPT,'num_predict':c['limit']})) as response:
        for line in response:
            event=json.loads(line)
            if event.get('error'): raise RuntimeError(event['error'])
            fragment=event.get('message',{}).get('content','')
            if fragment:
                if first is None: first=(time.monotonic()-start)*1000
                output.append(fragment)
            if event.get('done'): stats=event
    count=stats.get('eval_count',0)
    elapsed=stats.get('eval_duration',0)
    return {'ttft':first,'completion':(time.monotonic()-start)*1000,'text':''.join(output),
            'decode':count*1e9/elapsed if elapsed else 0,'generatedCount':count,
            'promptTokens':stats.get('prompt_eval_count'),'eos':stats.get('done_reason')=='stop'}

def warm_for(c):
    return case('warm','warm','Inspect the attachments.',
                wave=(U('ask-count') if c['wave'] else None),
                img=(image('earth' if c['image']==image('shapes') else 'shapes') if c['image'] else None),limit=1)

def engine(c, warm):
    spec=WORK/'engine-input.json'
    spec.write_text(json.dumps(dict(run=c,warm=warm,repeats=c['repeats'],fastHead=c.get('fastHead',False))))
    proc=sp.run([BIN,spec],capture_output=True,text=True,timeout=180)
    if proc.returncode!=0:
        raise RuntimeError(proc.stderr[-2200:])
    rows=json.loads(proc.stdout.splitlines()[-1])
    for row in rows:
        row['text']=decode(row['generated'])
        row['generatedCount']=len(row.pop('generated'))
    return rows

def word_errors(ref, out):
    words=lambda s:re.findall(r"[a-z0-9]+(?:'[a-z]+)?", s.lower().replace('’',"'"))
    a,b=map(words,(ref,out))
    if not a:
        return (0 if ('no speech' in out.lower() or not b) else len(b)),0
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nxt=[i]
        for j,y in enumerate(b,1):
            nxt.append(min(row[j]+1,nxt[-1]+1,row[j-1]+(x!=y)))
        row=nxt
    return row[-1],len(a)

def run_serial(selected, tag=""):
    with server(1,tag+'ollama-serial.log') as (srv,logs), (WORK/(tag+'serial.jsonl')).open('w') as out:
        for c in selected:
            w=warm_for(c)
            rows={}
            try:
                rows['custom']=engine(c,w)
            except Exception as exc: print(c['name'],'custom ERROR',str(exc)[:600],flush=True)
            native=[]
            for i in range(c['repeats']):
                try:
                    warmup(w)
                    row=chat(c)
                    row['peakMB']=memory(srv.pid)
                    native.append(row)
                except Exception as exc: print(c['name'],'Ollama ERROR',str(exc)[:350],flush=True)
                finally: unload()
            if native: rows['ollama']=native
            for version,result in rows.items():
                for row in result:
                    row.update(engine=version,name=c['name'],mode=c['mode'],expect=c['expect'])
                    if c['mode']=='asr': row['wordErrors'],row['refWords']=word_errors(c['expect'],row['text'])
                    print(json.dumps(row),file=out,flush=True)
                def med(k): return round(statistics.median([x[k] for x in result if x[k] is not None]),1) if any(x[k] is not None for x in result) else None
                print(c['name'],version,med('ttft'),med('completion'),result[0]['promptTokens'],str(result[0]['text'])[:165],flush=True)

if __name__=='__main__':
    run_serial([c for c in suite() if not sys.argv[1:] or c['mode'] in sys.argv[1:]])
