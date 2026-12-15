from pathlib import Path
from array import array
import math
import random
import struct
import subprocess as sp
import wave
import zlib

WORK = Path(__file__).resolve().parent
F = WORK / 'fixtures'
ROOT = WORK.parent
IMG = ROOT / 'metal-engine-m5-bench'
REPO = ROOT / 'metal-engine'

def wave_out(path, values, rate=16000):
    with wave.open(str(path), 'wb') as out:
        out.setparams((1, 2, rate, 0, 'NONE', 'not compressed'))
        out.writeframes(array('h', values).tobytes())

def wave_in(path):
    with wave.open(str(path), 'rb') as source:
        assert source.getnchannels() == 1 and source.getsampwidth() == 2
        return array('h', source.readframes(source.getnframes()))

def say(name, text, voice='Samantha', rate=180, hz=16000):
    aiff = F / (name + '.aiff')
    path = F / (name + '.wav')
    sp.run(['say','-v',voice,'-r',str(rate),'-o',str(aiff),text],check=True)
    sp.run(['afconvert','-f','WAVE','-d',f'LEI16@{hz}','-c','1',str(aiff),str(path)],check=True)
    return path

def png(name, width, height, pix):
    target = F / name
    rows = [bytes(channel for x in range(width) for channel in pix(x,y)) for y in range(height)]
    def chunk(kind, value):
        return struct.pack('>I',len(value)) + kind + value + struct.pack('>I',zlib.crc32(kind+value))
    raw = b''.join(rows)
    (target.with_suffix('.rgb')).write_bytes(raw)
    (target.with_suffix('.png')).write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR',struct.pack('>IIBBBBB',width,height,8,2,0,0,0)) + chunk(b'IDAT',zlib.compress(b''.join(b'\0'+r for r in rows))) + chunk(b'IEND',b''))
    return {'raw':str(target.with_suffix('.rgb')),'png':str(target.with_suffix('.png')),'width':width,'height':height}

def image(name):
    return {'raw':str(IMG/f'{name}-512.rgb'),'png':str(IMG/f'{name}-512.png'),'width':512,'height':512}

REFERENCE = 'I really was very much afraid of showing him how much shocked I was at some parts of what he said.'
RARE = 'Maya Chen met Nisha Rao near the old railway station before sunrise.'
LONG = ['The first train left the station before sunrise and crossed the river as the city began to wake.',
        'A woman in a green coat opened a notebook and wrote down the names of three villages we passed.',
        'Farther north the sky cleared, and the hills looked blue in the distance.',
        'The conductor reminded everyone to take their luggage before leaving the train at the last stop.']
ASK = 'Answer the spoken question about the image.'
ASR = 'Transcribe the audio. Output only the transcript.'

def make():
    fox = wave_in(REPO/'evals/reference/speech.wav')
    pad = 63360 - len(fox)
    assert pad >= 0
    wave_out(F/'fox396.wav', [0]*(pad//2)+list(fox)+[0]*(pad-pad//2))
    wave_out(F/'silent.wav', [0]*63360)
    sp.run(['afconvert','-f','WAVE','-d','LEI16@16000','-c','1',str(F/'librispeech.wav'),str(F/'public16.wav')],check=True)
    raw = wave_in(F/'public16.wav')
    rng = random.Random(71)
    rms = math.sqrt(sum(x*x for x in raw)/len(raw))
    sigma = rms / (10**(5/20))
    wave_out(F/'noisy.wav', [max(-32768,min(32767,round(x + rng.gauss(0,sigma)))) for x in raw])
    sp.run(['afconvert','-f','WAVE','-d','LEI16@44100','-c','2',str(F/'public16.wav'),str(F/'stereo.wav')],check=True)
    say('names',RARE,'Daniel')
    output=[]
    for i, sentence in enumerate(LONG):
        output += list(wave_in(say(f'long{i}',sentence,'Daniel' if i%2 else 'Samantha')))
        output += [0]*3200
    wave_out(F/'long.wav', output)
    say('ask-count','How many shapes are there, and what color is the square?')
    say('ask-earth','Which continent is near the center of the image? Answer with its name.')
    say('ask-code','Read aloud the four digits in the image from left to right.')
    digits={'7':['11111','00001','00010','00100','01000','01000','01000'],
            '3':['11110','00001','00001','01110','00001','00001','11110'],
            '5':['11111','10000','10000','11110','00001','00001','11110'],
            '2':['11110','00001','00001','00010','00100','01000','11111']}
    def code(x,y):
        dx=x-110
        dy=y-240
        if not (0<=dx<4*6*26 and 0<=dy<7*26): return (248,248,241)
        col=(dx//26)%6
        which=dx//(6*26)
        return (13,16,25) if col<5 and digits['7352'[which]][dy//26][col]=='1' else (248,248,241)
    return png('code768',768,768,code)

if __name__=='__main__':
    make()
