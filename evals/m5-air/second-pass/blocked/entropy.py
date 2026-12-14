from pathlib import Path
import json, math, os
p=Path(os.environ.get('OLLAMA_MODELS', Path.home()/'.ollama/models'))
ls=json.loads((p/'manifests/registry.ollama.ai/library/lfm3-omni/latest').read_text())['layers']
def H(b,n):
 a=[b.count(i) for i in range(n)]
 return -sum(v*math.log2(v/len(b)) for v in a if v)/len(b)
low=bytes(i&15 for i in range(256))
high=bytes(i>>4 for i in range(256))
out=[]
for a in ls:
 name=a.get('name','')
 if not (name.startswith("model.language_model.layers.") and name.endswith(".weight") and a["size"]>128): continue
 with (p/'blobs'/a['digest'].replace(':','-')).open('rb') as f:
  size=int.from_bytes(f.read(8),'little')
  head=json.loads(f.read(size))
  if head.get('__metadata__',{}).get('quant_type')!='nvfp4':continue
  b=f.read()
  w=b[slice(*head[name]['data_offsets'])]
  s=b[slice(*head[name+'.scale']['data_offsets'])]
  assert len(w)==8*len(s)
  bits=H(w.translate(low)+w.translate(high),16)
  scales=H(s,256)
  out.append([name,len(w),len(s),bits,scales])
Path('per-matrix.json').write_text(json.dumps(out))
for label,rows in [('FFN',[x for x in out if '.feed_forward.' in x[0]]),('all',out)]:
 w=sum(r[1] for r in rows)
 s=sum(r[2] for r in rows)
 wc=sum(r[1]*r[3]/4 for r in rows)
 sc=sum(r[2]*r[4]/8 for r in rows)
 print(label,len(rows),w,s,'mean bits',wc*4/w,sc*8/s,'MB saved codes/scales/combined',(w-wc)/1e6,(s-sc)/1e6,(w+s-wc-sc)/1e6)
