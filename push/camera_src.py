import numpy as n,mujoco as m
from scipy.spatial.transform import Rotation as R

def rot(a,axis='z'):return R.from_euler(axis,a).as_matrix()
def mat(b):return b.xmat.reshape(3,3)
up=n.array([0.,0.,1.])
flip=n.diag([1,-1,-1])

import cv2
def floor(pixels,h):
 x,y=pixels.T;u=(x-79.5)*n.tan(n.pi*24/180)/60;v=(59.5-y)*n.tan(n.pi*24/180)/60
 scale=(.554-h)/(.871-.491*v)
 return n.c_[u*scale,(.491+.871*v)*scale-.259]

def cube(img):
 r,g,b=img.astype(float).transpose(2,0,1)
 mask=((b>188)&(b>1.55*g)&(b>2*r))|((g>185)&(g>1.45*b)&(g>2*r))
 pts=floor(n.argwhere(mask)[:,::-1],.06365)
 ctr,_,angle=cv2.minAreaRect(pts.astype('f4'))
 return n.array([*ctr,.0315]),rot(n.radians((angle+45)%90-45))

def wrist(pixels,h,s):
 x,y=pixels.T;u=(x-79.5)/78.19;v=(59.5-y)/78.19
 k=(.229107-h)/(.995-.09964*v)
 return n.c_[u*k+.225*s,(.09964+.995*v)*k-.010868]
def letter(images,i,turn):
 top=i or turn;img=images[int(bool(top))]
 r,g,b=img.astype(float).transpose(2,0,1)
 mask=[(b>165)&(b>1.11*g)&(g>1.35*r),(g>168)&(g>1.28*b)&(g>1.6*r),(r>205)&(r>1.7*g)&(r>1.65*b),(g>1.55*b)&(r>201)&(r>.95*g)&(r<1.65*g)][i]
 pts=n.argwhere(mask)[:,::-1];pts=(floor(pts,.024) if top else wrist(pts,.024,-1))*1000
 if len(pts)<10:return
 # Match hand-drawn strokes with the projected paint in millimetres
 path=[[[19,37,19,-22,10,-32,-10,-32,-19,-23,-19,-13]], [[-19,-35,-19,36],[-18,34,23,34],[-18,0,19,0],[-18,-34,23,-34]], [[-18,-36,-18,35,11,35,19,27,19,8,12,2,-16,2]], [[-23,-36,0,35,23,-36],[-15,-9,15,-9]]][i]
 ink=n.vstack([n.linspace(p,q,int(n.linalg.norm(q-p)/2)+1) for row in path for z in [n.reshape(row,(-1,2))] for p,q in zip(z,z[1:])])
 best=-1
 center=pts.mean(0)
 canvas=n.zeros((150,150),'f');x,y=n.clip(n.rint(pts-center+75).astype(int),0,149).T;canvas[y,x]=1
 canvas=cv2.GaussianBlur(canvas,(23,23),4)
 for a in n.arange(-.66,.68,.04):
  O=rot(a)[:2,:2];q=ink@O.T;q-=q.mean(0)
  x,y=n.rint(q+60).astype(int).T;ref=n.zeros((121,121),'f');ref[y,x]=1
  _,score,_,(u,v)=cv2.minMaxLoc(cv2.matchTemplate(canvas,ref,cv2.TM_CCORR))
  if score>best:best=score;found=(n.r_[(center+[u-15,v-15]-O@ink.mean(0))*.001,.012],a)
 return found
def markers(img):
 r,g,b=img.astype(float).transpose(2,0,1)
 pts=floor(n.argwhere((g>190)&(g>1.23*r)&(g>1.08*b))[:,::-1],.086)
 cup=n.r_[(pts.max(0)+pts.min(0))*.5,0]
 output=[]
 for s,mask in enumerate([(r<90)&(b<100),(r>1.7*g)&(r>1.65*b)]):
  pts=floor(n.argwhere(mask)[:,::-1],.010)
  pts=pts[(pts[:,0]*(2*s-1)>.023)&(abs(pts[:,0])<.235)&(pts[:,1]>-.158)&(pts[:,1]<.047)]
  if not s:pts=pts[(pts[:,0]>-.153)&(pts[:,1]<-.02)]
  if len(pts)<4:return
  axis=n.linalg.eigh(n.cov(pts.T))[1][:,-1]
  if (axis[0]<0)!=s:axis=-axis
  u=pts@axis;cap=pts[u>u.max()-.031].mean(0)
  output.append((n.r_[cap-.015*axis,.0108],axis))
 return cup,output

def earloc(img):
 r,g,b=img.astype(float).transpose(2,0,1)
 pix=n.argwhere((r>140)&(g<1.35*r))[:,::-1]
 pts=floor(pix,.011);a=pts[(pts[:,0]>.072)&(pts[:,0]<.213)&(abs(pts[:,1]+.042)<.071)]
 base=floor(pix,.025);c=base[(abs(base[:,0])<.056)&(abs(base[:,1]+.02)<.046)]
 if len(a)<5 or len(c)<20:return
 axis=n.linalg.eigh(n.cov(a.T))[1][:,-1]
 return n.r_[c[:,0].mean(),(c[:,1].min()+.0275+floor(pix,.097)[(abs(base[:,0])<.056)&(base[:,1]<.11),1].max()-.026)/2,0],n.r_[a.mean(0)-[.003,.0015],.0103],n.arctan2(*axis[::-1])%n.pi

def play(t,M,read):
 images,q=read();j=q.reshape(2,7);home=n.c_[j[:,:6],j[:,6:]*n.ones((1,2))*.5].ravel();state=home.copy()
 work=m.MjData(M);J=n.zeros((6,M.nv))
 def ik(s,p,O,seed=None):
  k=8*s;sl=slice(k,k+6);b=work.body('LR'[s]+'tool');q=work.qpos[sl];q[:]=home[sl] if seed is None else seed
  for _ in range(28):
   m.mj_kinematics(M,work);A=mat(b);tip=b.xpos+.13*A[:,2];e=n.concatenate((p-tip,R.from_matrix(O@A.T).as_rotvec()))
   if e@e<1e-14:break
   m.mj_comPos(M,work);m.mj_jac(M,work,J[:3],J[3:],tip,b.id);j=J[:,sl]
   u=n.linalg.solve(j.T@j+1e-5*n.eye(6),j.T@e);q[:]=n.clip(q+u/max(1,max(abs(u))*2.5),*M.jnt_range[sl].T)
  return q.copy()
 def move(s,q,w,N=1,rest=0):
  v=state[s*8:s*8+8];start=v.copy();delta=[*q,w,w]-start
  for x in n.arange(1,N+1)/N:
   v[:]=start+delta*x*x*(3-2*x);yield state.copy()
  for _ in range(rest):yield state.copy()
 if t=='jepa':
  for turn in range(10):
   if turn:
    for _ in range(35):yield state.copy()
    images,_=read()
   for i in range(4):
    pair=letter(images,i,turn)
    if not pair:continue
    p,a=pair;goal=n.array([.089*(i-1.5),-.092,.012]);s=i//2
    if n.linalg.norm(p-goal)<.018 and abs(a)<.29:continue
    offset=n.array([(19,6,0),(-19,17,0),(-18,-18,0),(-20,-25,0)][i])*.001
    point=p+rot(a)@offset;end=goal+offset;B=rot(-n.pi/2-.318*(i==3))@flip;O=rot(a)@B;w=.011 if i==3 else .013
    above=ik(s,point+.057*up,O);below=ik(s,point,O);dest=ik(s,end+.057*up,B);put=ik(s,end+.002*up,B)
    yield from move(s,above,w,21,4)
    yield from move(s,below,w,11,3);yield from move(s,below,.002,6,3);yield from move(s,above,.002,13,3)
    yield from move(s,dest,.002,25,3);yield from move(s,put,.002,12,3);yield from move(s,put,w,6,4);yield from move(s,dest,w,12,3)
    yield from move(s,home[8*s:8*s+6],.026,21,3)
 if t=='pen':
  result=markers(images[1])
  if not result:
   while True:yield state.copy()
  cup,pens=result
  def hand(s):
   sign=1-2*s
   def aim(v,a):return rot(n.arctan2(v[1],v[0]))@rot(a,'y')@n.diag([-1,1,-1])
   if s:yield from move(s,home[8:14],.034,110)
   while True:
    p,axis=pens[s];A=aim(axis,.28)
    q=ik(s,p,A);hi=ik(s,p+.05*up,A)
    yield from move(s,hi,.027,11,3);yield from move(s,q,.027,7,3);yield from move(s,q,.001,7,3)
    actual=read()[1][s*7:s*7+6];work.qpos[s*8:s*8+6]=actual;m.mj_forward(M,work)
    dz=max(0,work.site('LR'[s]).xpos[2]-.011)
    yield from move(s,hi,.001,22)
    break
   base=n.array([-.246*sign,-.254,.012]);mid=n.array([-.114*sign,0,.18]);q=ik(s,mid,aim(mid-base,-.42));yield from move(s,q,.001,48,332)
   if s:yield from move(s,q,.001,45)
   goal=cup+[-.014*sign,.004*sign,.24];ray=goal-base;B=aim(ray,.28-n.pi/2)
   goal[:2]-=(1.6*dz+.006*s)*ray[:2]/n.linalg.norm(ray[:2])
   z=ik(s,goal,B,[-.68*sign,1.3,-.5,0,-.6,0]);yield from move(s,z,.001,65,3)
   for h in n.linspace(.24,.135,50):
    goal[2]=h;z=ik(s,goal,B,z);yield from move(s,z,.001)
   yield from move(s,z,.018,12)
   ray[2]=0;yield from move(s,ik(s,goal-.04*ray/n.linalg.norm(ray)+.03*up,B,z),.019,20)
   yield from move(s,q,.024,30);yield from move(s,home[8*s:8*s+6],.034,25)
  l=hand(0);r=hand(1)
  while True:
   a=next(l,None);b=next(r,None)
   if a is None and b is None:break
   yield state.copy()
 if t=='airpods':
  result=earloc(images[1])
  if result is None:
   while True:yield state.copy()
  C,P,yaw=result;holder=rot(-.72,'y')@flip
  def reach(s,p,B,w,N):
   q=ik(s,p,B);yield from move(s,q,w,max(N,int(max(abs(q-state[8*s:8*s+6]))*8)+1))
  for y in [.006,.017]:yield from reach(0,C+[-.038,y,.088],holder,.0005,19)
  while True:
   gap=P[0]-C[0];stage=gap<.147
   B=rot(yaw+n.pi*stage)@flip@rot(.2*(gap<.11) if stage else .46,'y')
   hi=ik(1,P+.07*up,B);lo=ik(1,P,B,hi)
   yield from reach(1,P+.07*up,B,.017,26)
   yield from move(1,lo,.017,18);yield from move(1,lo,.005,8);yield from move(1,hi,.005,21)
   if not stage:break
   for h,w in [(.048,.005),(.011,.005),(.011,.017),(.073,.017)]:yield from reach(1,[.169,-.057,h],B,w,18)
   P=n.array([.169,-.057,.0103])
  F=rot(2.38)@rot(n.pi/2+.46,'y');A=F@B.T;D=A@rot(yaw+n.pi)
  P=C+[-.0155,0,.0347]+.004*D[:,2]+.014*D[:,0]*[1,1,0]-A@(-.005*rot(yaw+n.pi)[:,0]-.0023*up)
  q=ik(1,P+.08*up,F,[.8,1.7,-.45,0,-.4,0]);yield from move(1,(hi+q)/2-[0,.37,0,0,0,0],.005,30);yield from move(1,q,.005,30)
  for dz,N in [(.023,18),(.007,7),(0,7)]:
   lo=ik(1,P+dz*up,F,q);yield from move(1,lo,.005,N)
  yield from move(1,lo,.005,4);yield from move(1,lo,.011,9);yield from move(1,q,.011,26);yield from move(1,home[8:14],.025,28)
  yield from reach(0,C+[-.038,.01,.142],holder,.0005,14);yield from move(0,home[:6],.02,20)
  while True:
   yield state.copy()
   pixels=n.argwhere(read()[0][1,:,:,0]>120)[:,::-1]
   u,v=(floor(pixels,.05)-C[:2]).T
   if n.sum((abs(u)<.029)&(v>.035)&(v<.06))<6:
    for _ in range(32):yield state.copy()
   else:
    for y,h,N in [(.065,.14,24),(.052,.082,16),(-.002,.082,18),(-.009,.057,10),(-.01,.13,20)]:yield from reach(0,C+[.005,y,h],rot(.34,'x')@rot(-n.pi/2)@flip,.001,N)
    yield from move(0,home[:6],.03,23)
 if t=='cube':
  P,A=cube(images[1]);P-=.013*A[:,0];O=A@flip
  hi=ik(0,P+.06*up,O);lo=ik(0,P,O)
  yield from move(0,hi,.045,1,8)
  yield from move(0,lo,.045,3,1)
  yield from move(0,lo,.021,2,6)
  yield from move(0,hi,.021,28)
  L=rot(-.72,'y')@flip;B=rot(.881,'y')@flip
  center=n.array([-.018,.012,.118]);q=ik(0,center-.013*L[:,0],L,[-.25,1.6,-.9,-.9,.94,-1.25]);yield from move(0,q,.021,68,5)
  target=center+.021*L[:,0]
  a=ik(1,target-.045*B[:,2],B,[.15,1.6,-.95,1,1.1,-1.95]);z=ik(1,target,B,a)
  yield from move(1,a,.045,48,5);yield from move(1,z,.045,18,4);yield from move(1,z,.021,10,4)
  z[5]+=n.pi/2;yield from move(1,z,.021,345,8)
  yield from move(1,z,.045,10,4);a[5]+=n.pi/2;yield from move(1,a,.045,24);yield from move(1,home[8:14],.045,38)
  yield from move(0,hi,.021,65,5);yield from move(0,lo,.021,25,6);yield from move(0,lo,.045,10,6);yield from move(0,hi,.045,20);yield from move(0,home[:6],.034,45)
 while True:yield state.copy()
