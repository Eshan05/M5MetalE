from energy import *
count=fn(io,'IOReportStateGetCount',c.c_int,P)
name=fn(io,'IOReportStateGetNameForIndex',P,P,c.c_int)
res=fn(io,'IOReportStateGetResidency',N,P,c.c_int)
class States:
 def __init__(self):
  self.ch=group(sym('GPU Stats'),None,0,0,0)
  assert self.ch
  x=P()
  self.h=sub(None,self.ch,c.byref(x),0,None)
  assert self.h
  self.old=sample(self.h,self.ch,None)
 def read(self):
  new=sample(self.h,self.ch,None)
  d=delta(self.old,new,None)
  release(self.old);self.old=new
  a=get(d,key); out={}
  for i in range(size(a)):
   v=nth(a,i)
   k=string(label(v))
   if 'GPU' in k:
    out[k]={string(name(v,j)):res(v,j) for j in range(count(v))}
  release(d)
  return out
if __name__=='__main__':
 m=States()
 time.sleep(.35)
 print(m.read())
