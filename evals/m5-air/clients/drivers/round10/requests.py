from pathlib import Path
import json
p=Path.cwd().parent
f=p/'metal-engine-expanded-evals/fixtures'
i=p/'metal-engine-m5-bench'
mixed=[dict(prompt='Answer the spoken question about the image.' if j<3 else 'Answer the spoken question and do not add commentary.',wave=str(f/f'ask-{wav}.wav'),image=str(f/'code768.png' if wav=='code' else i/f'{img}-512.png'),limit=24) for j,(wav,img) in enumerate([('count','shapes'),('earth','earth'),('code','code'),('count','shapes')])]
def video(file):
 return [dict(prompt=f'What color is the background at the {when} of the video? Answer with only the color.',video=str(file),limit=12) for when in ('beginning','end')]
cases={'two':mixed[:2],'four':mixed,'video':video(f/'red-blue.mp4')+video(Path.cwd()/'blue-red.mp4')}
if __name__=='__main__':
 for k,v in cases.items():
  with open(k+'.jsonl','x') as out: print(json.dumps(v),file=out)
