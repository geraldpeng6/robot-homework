from numpy import *
H=pi/2
def D(i,p):return p+220-440*i+260j
def Z(a):return exp(1j*a)
def C(i,p,z,d,g,t=0):
 w=D(i,p)
 a=angle(-1j*w)-1.416/abs(w)
 r=abs(w)+1j*(z-123)+219j*Z(t)
 e=arccos((abs(r)**2-144604)/143494)
 q=pi-.101-angle(r*(285+251.72*Z(e)))
 e-=2.866
 return ([a,q,e,0,1.658-q-e-t,angle(-Z(a-d))*(d!=9),g*.001])
def S(F,n=2,d=1):return angle(d*((F-F.mean())**n).sum())/n
def e(F,r):
 u=1j*Z(S(F,2,-1))
 p=F.mean()
 return p+u*(((F-p)/u).real.max()-r),u
def j(r,g,b):
 return b-g>.29,(g-b>.21)&(g-r>.26),r-g>.43,(r-b>.39)&(g-r>-.27)
def policy():
 K=array([[s*.55,.28,-.5,0,.35,0,.035] for s in (1,-1)])
 O=K.copy()
 def T(n):
  for _ in range(n):
   yield O.ravel()
 def o(i,q,e=0):
  d=q-O[i]
  n=int(100+abs(d).max()*240+e)
  for u in linspace(0,1,n):
   v=O.copy()
   v[i]+=u*u*(3-2*u)*d
   yield v.ravel()
  O[i]=q
  yield from T(40)
 def I(i,g):
  yield from o(i,[*O[i,:6],g*.001])
 def l(i,p,z,a,g,h=0,u=60,t=0):
  for y,k in (u,g),(z,g),(z,h),(u,h):yield from o(i,C(i,p,y,a,k,t*(y==u)),85)
 def n(N):return (N/median(N,(0,1))).T
 x,y=indices((320,240))
 L=(y>65)&(abs(x-160)<140)
 X=x-159.5; Y=119.5-y
 def M(z):
  return (650-z)*(1.414214*X+1j*(304.64+Y))/(304.64-Y)-420j
 def v(i,p,z):
  t=Z(angle(-1j*D(i,p)))
  yield from o(i,C(i,p-52.68j*t,87,9,35,pi/15))
  return p+(-12j+(X+1j*Y)*(194-z)/246)*t,(yield i+1).T
 r,g,b=n((yield 0))
 J,_,_,A=j(r,g,b)
 if (r>3).any():
  p=M(7)[L&(r>3)&(X<0)].mean()
  q=M(32)[L&(r>3)&(X>0)].mean()
  w,(R,G,B)=yield from v(1,q,30)
  h=w[(abs(w-q)<33)&(R<45)&(B<52)]
  d=h[abs(h-h.mean())<10].mean()
  t=w[(y<170)&(R>50)&(B<R*1.6)]
  a=S(t)
  Q=1j*Z(a)
  yield from o(1,K[1])
  w,(R,G,B)=yield from v(0,p,6)
  c,u=e(w[R>120],7)
  yield from l(0,c-u*24,7.9,angle(u)+H,10)
  yield from o(0,[-.172,1.812,-.427,1.238,-1.185,-.269,0],150)
  yield from o(1,C(1,26-21j,128,.25+pi,14))
  yield from o(1,[.598,1.6624,-1.2224,.122,1.1796,.3035,.014])
  yield from I(1,4)
  yield from I(0,14)
  yield from o(0,K[0])
  yield from l(1,d,50,a+pi,4,12,108)
  for f,z in (45,83),(40,62),(6,62),(-6,54):
   yield from o(1,C(1,d+Q*f,z,a+H,0))
  yield from o(1,K[1])
 elif (L&A).any() and not (L&J).any():
  p=M(57.9)[L&A].mean()
  i=int(p.real>0)
  w,(R,G,B)=yield from v(i,p+14j,57.9)
  F=w[(G>116)&(B<60)&(R>130)]
  p=F.mean()
  a=S(F,4,-1)
  yield from o(i,K[i])
  c=p-14j*Z(a)
  yield from l(0,c,30,a+pi,35,21,60,.1)
  yield from o(0,[-.111,1.66,-1.049,-.383,1.161,1.976,.021],230)
  for r in range(6):
   yield from o(1,[*([.37,1.551,-.424,-1.113,-.911,.507-H*(r>2)] if r in (0,5) else [.574,1.756,-.551,-.839,-.874,.355-H*(r>2)]),.021 if r in (2,3) else .035],140)
  yield from o(1,K[1])
  yield from l(0,c,30,a+pi,21,35,60,.1)
  yield from o(0,K[0])
 elif not (L&J).any():
  m=M(88)[L&(r<.75)&(g-r>.16)&(Y>4)]
  c=m.real.mean()+1j*(m.imag.max()-34)
  for i in 0,1:
   s=1-2*i
   F=M(9)[L&(-X*s>32)&(y>135)&(g<.55)]
   p,u=e(F,65)
   yield from l(i,p,8,angle(u)+H,16)
   yield from o(i,C(i,c-s*70-50j,220,9,0,H),180)
   yield from o(i,C(i,c-s*11,176,9,0,H),120)
   yield from I(i,19)
   yield from o(i,K[i],100)
 else:
  for i in 0,1:
   yield from o(i,C(i,(2*i-1)*140+45j,96,pi,35))
   yield from o(i,K[i])
  yield from T(400)
  for _ in range(6):
   m=j(*n((yield 0)))
   for k in 1,0,2,3:
    W=M(6)[L&m[k]]
    if W.mean().imag>0:break
   else:break
   p=W.mean();i=int(p.real>0)
   w,N=yield from v(i,p,12)
   F=w[j(*n(N.T))[k]]
   a=S(F)-[.947,H,.916,H][k]
   a=(a+H)%pi-H
   d=[25+13j,3,-25-26j,22.7-29j][k]
   c=F.mean()-[9.45-10.3j,-6.8,-6.7+10.2j,.14j][k]*Z(a)
   b=[0,H*(2*i-1),0,.245][k]+pi
   c=c+d*Z(a)
   U=90*k-135-75j+d
   yield from l(i,c,9,a+b,9,0,60,.15)
   yield from l(i,U,9,b,0,9)
   yield from o(i,K[i])
   yield from T(400)
 yield from T(400)