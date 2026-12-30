import numpy as n,mujoco as m
from scipy.spatial.transform import Rotation as R

def rot(a,axis='z'):return R.from_euler(axis,a).as_matrix()
def mat(b):return b.xmat.reshape(3,3)
up=n.array([0.,0.,1.])
flip=n.diag([1,-1,-1])

def play(t,M,d):
 home=d.ctrl.copy();state=home.copy();body=d.body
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
 if t=='airpods':
  C=body('case').xpos.copy();b=body('ear');holder=rot(-.72,'y')@flip
  def reach(s,p,B,w,N):
   q=ik(s,p,B);yield from move(s,q,w,max(N,int(max(abs(q-state[8*s:8*s+6]))*8)+1))
  for y in [.006,.017]:yield from reach(0,C+[-.038,y,.088],holder,.0005,19)
  while True:
   P=b.xpos+.005*mat(b)[:,0];P[2]=.0103;yaw=n.arctan2(-b.xmat[3],-b.xmat[0]);gap=P[0]-C[0];stage=gap<.147
   B=rot(yaw+n.pi*stage)@flip@rot(.2*(gap<.11) if stage else .46,'y')
   hi=ik(1,P+.07*up,B);lo=ik(1,P,B,hi)
   yield from reach(1,P+.07*up,B,.017,26)
   if n.linalg.norm(b.xpos-P)>.01:continue
   yield from move(1,lo,.017,18);yield from move(1,lo,.005,8);yield from move(1,hi,.005,21)
   if b.xpos[2]<.035:continue
   if not stage:break
   for h,w in [(.048,.005),(.011,.005),(.011,.017),(.073,.017)]:yield from reach(1,[.169,-.057,h],B,w,18)
  site=d.site('R');F=rot(2.38)@rot(n.pi/2+.46,'y');A=F@mat(site).T;D=A@mat(b)
  P=C+[-.0155,0,.0347]+.004*D[:,2]+.014*D[:,0]*[1,1,0]-A@(b.xpos-site.xpos)
  q=ik(1,P+.08*up,F,[.8,1.7,-.45,0,-.4,0]);yield from move(1,(hi+q)/2-[0,.37,0,0,0,0],.005,30);yield from move(1,q,.005,30)
  for dz,N in [(.023,18),(.007,7),(0,7)]:
   lo=ik(1,P+dz*up,F,q);yield from move(1,lo,.005,N)
  yield from move(1,lo,.005,4);yield from move(1,lo,.011,9);yield from move(1,q,.011,26);yield from move(1,home[8:14],.025,28)
  yield from reach(0,C+[-.038,.01,.142],holder,.0005,14);yield from move(0,home[:6],.02,20)
  while True:
   yield state.copy()
   if body('lid').xmat[8]>.09:
    for y,h,N in [(.065,.14,24),(.052,.082,16),(-.002,.082,18),(-.009,.057,10),(-.01,.13,20)]:yield from reach(0,C+[.005,y,h],rot(.34,'x')@rot(-n.pi/2)@flip,.001,N)
    yield from move(0,home[:6],.03,23)
 if t=='jepa':
  while True:
   yield state.copy()
   for i,name in enumerate('JEPA'):
    b=body(name);s=i//2;goal=n.array([.089*(i-1.5),-.092,.012]);angle=n.arctan2(b.xmat[3],b.xmat[0]);offset=n.array([(19,6,0),(-19,17,0),(-18,-18,0),(-20,-25,0)][i])*.001
    if n.linalg.norm(b.xpos-goal)<.016 and abs(angle)<.27:continue
    for _ in range(3):
     a=n.arctan2(b.xmat[3],b.xmat[0]);p=b.xpos.copy();p[2]=.012;point=p+rot(a)@offset;end=goal+offset;B=rot(-n.pi/2-.318*(i==3))@flip;O=rot(a)@B;w=.011 if i==3 else .013
     above=ik(s,point+.057*up,O);below=ik(s,point,O);dest=ik(s,end+.057*up,B);put=ik(s,end+.002*up,B)
     yield from move(s,above,w,max(18,int(max(abs(above-state[8*s:8*s+6]))*10)),4)
     if n.linalg.norm(p-b.xpos)>.004:continue
     yield from move(s,below,w,11,3);yield from move(s,below,.002,6,3);yield from move(s,above,.002,13,3)
     if b.xpos[2]<.035:continue
     yield from move(s,dest,.002,25,3);yield from move(s,put,.002,12,3);yield from move(s,put,w,6,4);yield from move(s,dest,w,12,3)
     if n.linalg.norm(b.xpos-goal)<.016:break
    if i==1:yield from move(s,home[:6],.026,22,3)
 if t=='pen':
  def hand(s):
   b=body(['pen','red'][s]);sign=1-2*s
   def aim(v,a):return rot(n.arctan2(v[1],v[0]))@rot(a,'y')@n.diag([-1,1,-1])
   if s:yield from move(s,home[8:14],.034,110)
   while True:
    axis=mat(b)[:,0];p=b.xpos+.049*axis;p[2]=.0108;A=aim(axis,.28)
    q=ik(s,p,A);hi=ik(s,p+.05*up,A)
    yield from move(s,hi,.027,11,3);yield from move(s,q,.027,7,3);yield from move(s,q,.001,7,3)
    yield from move(s,hi,.001,22)
    if b.xpos[2]>.03:break
   base=body('LR'[s]+'base').xpos;mid=n.array([-.114*sign,0,.18]);q=ik(s,mid,aim(mid-base,-.42));yield from move(s,q,.001,48,332)
   if s:yield from move(s,q,.001,45)
   goal=body('cup').xpos+[-.014*sign,.004*sign,.24];ray=goal-base;B=aim(ray,.28-n.pi/2)
   z=ik(s,goal,B,[-.68*sign,1.3,-.5,0,-.6,0]);yield from move(s,z,.001,65,3)
   xy=goal[:2].copy()
   for h in n.linspace(.24,.135,50):
    foot=b.xpos-.077*mat(b)[:,0]
    if foot[2]>.086:goal[:2]+=n.clip(.3*(xy-foot[:2]),-.001,.001)
    goal[2]=h;z=ik(s,goal,B,z);yield from move(s,z,.001)
   yield from move(s,z,.018,12)
   ray[2]=0;yield from move(s,ik(s,goal-.04*ray/n.linalg.norm(ray)+.03*up,B,z),.019,20)
   yield from move(s,q,.024,30);yield from move(s,home[8*s:8*s+6],.034,25)
  l=hand(0);r=hand(1)
  while True:
   a=next(l,None);b=next(r,None)
   if a is None and b is None:break
   yield state.copy()
 if t=='cube':
  b=body(t);P=b.xpos.copy();A=mat(b);P-=.013*A[:,0];O=A@flip
  hi=ik(0,P+.06*up,O);lo=ik(0,P,O)
  yield from move(0,hi,.045,1,8)
  yield from move(0,lo,.045,3,1)
  yield from move(0,lo,.021,2,6)
  yield from move(0,hi,.021,28)
  L=rot(-.72,'y')@flip;B=rot(.881,'y')@flip
  center=n.array([-.018,.012,.118]);q=ik(0,center-.013*L[:,0],L,[-.25,1.6,-.9,-.9,.94,-1.25]);yield from move(0,q,.021,68,5)
  target=body('face').xpos+.021*mat(b)[:,0]
  a=ik(1,target-.045*B[:,2],B,[.15,1.6,-.95,1,1.1,-1.95]);z=ik(1,target,B,a)
  yield from move(1,a,.045,48,5);yield from move(1,z,.045,18,4);yield from move(1,z,.021,10,4)
  z[5]+=n.pi/2;yield from move(1,z,.021,345,8)
  yield from move(1,z,.045,10,4);a[5]+=n.pi/2;yield from move(1,a,.045,24);yield from move(1,home[8:14],.045,38)
  yield from move(0,hi,.021,65,5);yield from move(0,lo,.021,25,6);yield from move(0,lo,.045,10,6);yield from move(0,hi,.045,20);yield from move(0,home[:6],.034,45)
 while True:yield state.copy()
