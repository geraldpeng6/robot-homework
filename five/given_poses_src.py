from numpy import *
class Policy:
 phase='approach';i=0
 def __init__(s,t,b,g):
  s.g=g
  L,P,C=[t[0]==x for x in'jmr']
  def f():
   nonlocal C
   E=r_[-1,1]
   B,D,A,N=array(b).T
   Q=array([[1.5*k*L,1.3,-.8,0,1,0,.035]for k in E])
   H=+Q
   e=lambda a:exp(1j*a)
   q,_,p,M=yield H[:,:6]
   x=0
   for i in[*range(len(g))]*3:
    s.i=i
    X,Y,Z,*a=g[i]
    G=X+1j*Y
    u,v,t=a if L else(.01*P,0,0)
    o=u+1j*v
    t%=-pi
    for h,d,w in(0,.06,1),(0,.07,1),(0,0,1),(0,0,0),(0,.065,0),(1,.12,0),(1,.04,0),(1,0,0),(1,0,1),(1,.09,1),(-1,.1,1):
     if w>h>-1:
      c=p[i]@[1,1j,0]
      if abs(c-G)<.01>C:break
      if(d>.06)*abs(c-x)>.01:s.phase='recover'
      x=c
      R=C or M[i,::3]@[1,1j,0]
      z=p[i,2]
      j=...if C else int(x.real>0)
     if C*h:s.phase='turn'
     r=[x+o*R,G+o*L+C*(x-G)/2][h]-B-1j*D+C*(E*(.0185+d*w)+.0025)
     T=[.214j,-.224][C|(h>L)]
     k=abs(r)+1j*([z,Z+.0005+.0065*P][h]+(.009+d)*(1-C)-A-.123)+T
     l=arccos(6.969*abs(k)**2-1.00774)
     n=3.0406-angle(k*(1.1324+e(l)))
     l-=2.866
     y=c_[angle(r*e(-N))-.0014/abs(r),n,l,0*n,3.229-n-l-angle(T),angle(r**(T.imag>0)/[R*e(t),e(t+C*.82*(E+1)*(d<.1))][h]),0*n+w*(.011+.024*C)]
     if h<0:y=H
     Q[j,6]=y[j,6];S=+Q[j]
     for r in linspace(1,0,int(150+290*abs(y[j]-S).max())):
      Q[j]=y[j]+(S-y[j])*r**3*(10-15*r+6*r*r)
      yield(U:=(14*Q-13*q[:16].reshape(2,8)[:,:7]).ravel())
    C=0
   s.phase='done'
   while 1:yield U
  c=f()
  s.home=next(c)
  s.step=lambda*o:c.send(o)
