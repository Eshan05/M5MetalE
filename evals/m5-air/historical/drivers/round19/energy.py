import ctypes as c,time,json
cf=c.CDLL('/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation')
io=c.CDLL('/usr/lib/libIOReport.dylib')
P,N,S=c.c_void_p,c.c_int64,c.c_char_p
def fn(lib,name,ret,*args):
 f=getattr(lib,name);f.restype=ret;f.argtypes=args;return f
def sym(x):return fn(cf,'CFStringCreateWithCString',P,P,S,c.c_uint)(None,x.encode(),0x8000100)
toStr=fn(cf,'CFStringGetCString',c.c_bool,P,S,N,c.c_uint)
def string(p):
 a=c.create_string_buffer(512)
 return a.value.decode() if p and toStr(p,a,len(a),0x8000100) else ''
get=fn(cf,'CFDictionaryGetValue',P,P,P)
release=fn(cf,'CFRelease',None,P)
size=fn(cf,'CFArrayGetCount',N,P)
nth=fn(cf,'CFArrayGetValueAtIndex',P,P,N)
group=fn(io,'IOReportCopyChannelsInGroup',P,P,P,N,N,N)
sub=fn(io,'IOReportCreateSubscription',P,P,P,P,N,P)
sample=fn(io,'IOReportCreateSamples',P,P,P,P)
delta=fn(io,'IOReportCreateSamplesDelta',P,P,P,P)
integer=fn(io,'IOReportSimpleGetIntegerValue',N,P,c.c_int)
label=fn(io,'IOReportChannelGetChannelName',P,P)
unit=fn(io,'IOReportChannelGetUnitLabel',P,P)
key=sym('IOReportChannels')
class Meter:
 def __init__(self):
  self.channels=group(sym('Energy Model'),None,0,0,0)
  assert self.channels
  x=P()
  self.h=sub(None,self.channels,c.byref(x),0,None)
  assert self.h
  self.last=sample(self.h,self.channels,None)
  assert self.last
 def read(self):
  now=sample(self.h,self.channels,None)
  assert now
  d=delta(self.last,now,None)
  assert d
  release(self.last); self.last=now
  a=get(d,key); assert a
  out=[]
  for i in range(size(a)):
   v=nth(a,i);name=string(label(v))
   if 'GPU' in name or 'DRAM' in name:out.append((name,string(unit(v)),integer(v,0)))
  release(d)
  return out
if __name__=='__main__':
 m=Meter()
 for i in range(2):
  time.sleep(.5);print(m.read()[:24])
