import numpy as np
from numpy import array, sin, cos, exp, pi, angle, arccos, cross, dot

H = pi/2
Z = array([0.,0,1])

def V(p,z=0):
    return array([p.real,p.imag,z])


def ik(i,p,z,d,g,t=-Z):
    # d: world axis of pinch; t: finger direction. Distances in mm.
    if np.ndim(d)==0:
        d = V(exp(1j*d))
    target = V(p + (1-2*i)*220 + 260j,z-123) - t*219
    w=target
    for _ in range(3):
        a = angle(w[1]-1j*w[0])
        b = V(exp(1j*a))
        f = cross(Z,b)
        r = dot(w,f)+1j*w[2]
        l = abs(r)
        q = pi - .10095 - angle(r) - arccos(np.clip((l*l +285.031**2 -251.716**2)/(570.062*l),-1,1))
        e = arccos(np.clip((l*l -285.031**2 -251.716**2)/(570.062*251.716),-1,1))-pi+.27567
        h = q+e-.08726
        k = f*cos(h)-Z*sin(h)
        x = f*sin(h)+Z*cos(h)
        u = angle(-dot(t,x)-1j*dot(t,b))
        u = (u+H)%pi-H
        y = cos(u)*b - sin(u)*x
        v = np.arctan2(-dot(t,cos(u)*x+sin(u)*b),dot(t,k))
        w=target + y*1.4165
    j = angle(-dot(d,y)+1j*dot(d,cross(y,t)))
    return array([a,q,e,u,v,j,g*.001])


def axis(points, n=2):
    return angle(((points-points.mean())**n).sum())/n


def end(pts,r):
    u=exp(1j*axis(pts))
    p=pts.mean()
    q=((pts-p)/u).real
    if q.min()+q.max()>0:u=-u
    return p+u*(((pts-p)/u).real.max()-r),u


Y,X=np.indices((240,320))
view=(Y>65)&(abs(X-160)<140)
X=X-159.5; Y=119.5-Y


def see(im):
    # The table is whatever colour fills most of the picture; everything else is an object.
    im=im/1.
    m=abs(im-np.median(im[view],axis=0)).max(2)>.1*im.max()
    r,g,b=(im/(im.max(2)[...,None]+1)).transpose(2,0,1)
    # Blue, green, red, yellow, the visitor's sleeve. Hue only, so brightness does not matter.
    # Whiteness, relative to the whitest object.
    q=im[:,:,1:].min(2)
    c=array([b-g>.3,(g-b>.33)&(g-r>.33),r-g>.43,(r-b>.5)&(g-r>-.3),b-r>.35])
    # Outlines mix the colours of object and table. Shrink and regrow each mask to lose anything that thin.
    return m, m&~shrink(~shrink(m&c)), q/q[m].max(), r, g, b


def shrink(m):
    for a in 1,2:m=m&np.roll(m,1,a)&np.roll(m,-1,a)
    return m


def policy():
    park=array([[s*.55,.28,-.5,0,.35,0,.035] for s in (1,-1)])
    ctrl=park.copy()
    def wait(n):
        for _ in range(n):
            yield ctrl.ravel()
    def move(i,q,extra=0):
        delta=q-ctrl[i]
        # Joint-wise time floor in ticks per radian, plus a trapezoidal speed ramp.
        n=int(42+max(abs(delta)*[180,160,170,132,132,132,2100])+extra*.65)
        j=np.arange(n)
        w=np.minimum(j+1,n-j).clip(0,40).cumsum()
        for u in w/w[-1]:
            v=ctrl.copy()
            v[i]+=u*delta
            yield v.ravel()
        ctrl[i]=q
        yield from wait(42)
    def grip(i,g):
        q=ctrl[i].copy();q[6]=g/1000
        yield from move(i,q)
    def down(i,p,z,a,g):
        q=ik(i,p,z,a,g)
        q[5]=(q[5]+H)%pi-H
        return q
    def pick(i,p,z,a,g):
        yield from move(i,ik(i,p,60,a,g))
        yield from move(i,ik(i,p,z,a,g),85)
        yield from grip(i,0)
        yield from move(i,ik(i,p,60,a,0),85)
    def head():
        m,c,*rest=see((yield 0))
        c&=view
        return m&view,c[:4],c[4,:90].any(),*rest
    # The open fingers fill both lower corners of a wrist photo. Ignore them there, whatever their colour.
    clear=(Y>-59.5)|(abs(X)<70)
    def table(z):
        return (650-z)*(1.414214*X+1j*(304.64+Y))/(304.64-Y)-420j
    def wrist(i,p,z):
        yield from move(i,ik(i,p-62j,91,pi,35))
        im=yield i+1
        D=Y/246.04
        w=p+(187-z)*(X/246.04+1j*(.978148*D-.207912))/(.978148+.207912*D)
        return w, see(im)
    yield from wait(60)
    m,(J,E,P,A),_,white,r,g,b=yield from head()
    if not (J|E|P|A).any():
        # Earbud
        m&=white>.55
        left=table(7)[m&(X<0)].mean()
        case=table(32)[m&(X>0)].mean()
        w,(m,_,white,*_)=yield from wrist(1,case,30)
        holes=w[m&(abs(w-case)<33)&(white<.25)]
        hole=holes[abs(holes-holes.mean())<10].mean()
        dock=w[(Y>-50)&m]
        yaw=axis(dock)
        lid=1j*exp(1j*yaw)
        if ((w[(Y>-50)&m&(white>.7)].mean()-hole)/lid).real<0:lid=-lid
        yield from move(1,park[1])
        w,(m,_,white,*_)=yield from wrist(0,left,6)
        center,u=end(w[clear&m&(white>.6)],7)
        yield from pick(0,center-u*24,7.9,angle(u)+H,10)
        yield from move(0,ik(0,-125-35j,97,3,0))
        t=exp(.25j);p=15-25j
        yield from move(0,ik(0,p,95,V(1j*t),0,V(t*cos(.284),-sin(.284))),150)
        yield from move(1,down(1,p+(12+.8j)*t,128,.25,14))
        yield from move(1,ik(1,p+(11.5+.8j)*t,119.5,V(-t*cos(.12),sin(.12)),14,V(-t*sin(.12),-cos(.12))))
        yield from grip(1,4)
        yield from grip(0,14)
        yield from move(0,ik(0,p-26*t,95,V(1j*t),14,V(t*cos(.284),-sin(.284))))
        yield from move(0,park[0])
        yield from move(1,down(1,hole,108,yaw,4),120)
        yield from move(1,down(1,hole,50,yaw,4),150)
        yield from grip(1,12)
        yield from move(1,down(1,hole,94,yaw,12))
        for f,z in [(45,83),(40,62),(6,62),(-6,54)]:
            yield from move(1,ik(1,hole+lid*f,z,angle(lid)+pi*(lid.imag<0),0))
        yield from move(1,park[1])
    elif A.any() and not ((abs(X)>55)&(J|P|A|E)).any():
        # Cube. Pick the fixed layers, then hold the axle inclined towards the right arm.
        p=table(57.9)[A].mean()
        i=int(p.real>0)
        w,(_,c,*_)=yield from wrist(i,p+14j,57.9)
        pts=w[clear&c[3]]
        p=pts.mean()
        a=axis(pts,4)+pi/4
        yield from move(i,park[i])
        face=[P&(g<.24),J,P&(g>.24),E]
        k=np.argmax([m.sum() for m in face])
        a+=H*round((angle(table(28)[face[k]].mean()-p)-a)/H-k)
        c=p-14j*exp(1j*a)
        # Transfer distant cubes with the right gripper, within the left arm's upright reach.
        original=c
        def transfer(x,y):
            b=a+pi*(abs(ik(1,0,30,a,35)[5])>H)
            for p,close,opened in [(x,35,21),(y,21,35)]:
                q=ik(1,p,67,b,close,V(.07j,-.997547))
                yield from move(1,q,150)
                yield from move(1,ik(1,p,30,b,close),110)
                yield from grip(1,opened)
                q[6]=opened*.001
                yield from move(1,q,110)
            yield from move(1,park[1])
        if c.real>0 and ik(0,c,73,a,35)[4]>1.21:
            c=0j
            yield from transfer(original,c)
        q=ik(0,c,30,a,35)
        s=q[5]<0
        q[5]+=s*pi
        # choose the wrist branch that can also reach the twist fixture pose
        d=2.8; t=exp(1j*d); h=.36; m=-105-10j
        hold=ik(0,m+14*t*cos(h),96-14*sin(h),d+H,21,V(-t*sin(h),-cos(h)))
        hold[5]+=s*pi
        yield from move(0,ik(0,c,67,a+s*pi,35,V(.07j,-.997547)))
        yield from move(0,q,90)
        yield from grip(0,21)
        lift=ik(0,c,55,a+s*pi,21)
        yield from move(0,lift,140)
        yield from move(0,hold,230)
        def touch(D):
            return ik(1,m-D*t*cos(h),96+D*sin(h),V(1j*t),35,V(t*cos(h),-sin(h)))
        yield from move(1,touch(80))
        yield from move(1,touch(20),140)
        yield from grip(1,21)
        turn=ctrl[1].copy();turn[5]-=H
        yield from move(1,turn,150)
        yield from grip(1,35)
        retreat=touch(80);retreat[5]-=H
        yield from move(1,retreat,120)
        yield from move(1,park[1])
        yield from move(0,lift,220)
        q[6]=.021
        yield from move(0,q,130)
        yield from grip(0,35)
        lift=ik(0,c,67,a+s*pi,35,V(.07j,-.997547))
        yield from move(0,lift)
        yield from move(0,park[0])
        if original!=c:yield from transfer(c,original)
    elif not J.any():
        # Markers
        rim=table(88)[m&(g-r>.16)&(g>b)&(Y>4)]
        cup=rim.real.mean()+1j*(rim.imag.max()-34)
        for i in range(2):
            side=1-2*i
            pts=table(9)[m&(-X*side>32)&(Y<-15.5)&(white<.2)]
            p,u=end(pts,65)
            yield from pick(i,p,8,angle(u)+H,16)
            t=exp(1j*(H-side*.54))
            q=ik(i,cup-side*11,176,V(1j*t),0,V(t))

            yield from move(i,ik(i,cup-side*70-50j,220,V(1j*t),0,V(t)),180)
            yield from move(i,q,120)
            yield from grip(i,19)
            yield from move(i,park[i],100)
    else:
        # Letters. Trigger first disturbance and let the hand leave before close-ups.
        for i in range(2):
            yield from move(i,ik(i,(2*i-1)*140+45j,96,pi,35))
        for i in range(2):yield from move(i,park[i])
        for _ in range(10):
            _,masks,hand,*_=yield from head()
            if hand:
                yield from wait(450)
                continue
            for k in 1,0,2,3:
                points=table(6)[masks[k]]
                if points.mean().imag>0:break
            else:break
            p=points.mean();i=int(p.real>0)
            yield from move(i,ik(i,p-52.68j,87,pi,35,V(.207912j,-.978148)))
            yield from wait(23)
            im=yield i+1
            w=p-12j+(X+1j*Y)*181.8/246.04
            pts=w[clear&see(im)[1][k]]
            a=axis(pts)-[.947,H,.916,H][k]
            if cos(3*(axis(pts,3)-a)-[-2.546,pi,.329,-H][k])<0:a+=pi
            offset=[25+13j,3,-25-26j,22.7-29j][k]
            center=pts.mean()-[9.45-10.3j,-6.8,-6.7+10.2j,.14j][k]*exp(1j*a)
            b=[0,H,0,.245][k]
            c=center+offset*exp(1j*a)
            target=90*k-135-75j+offset
            q=ik(i,c,8.6,a+b,9)
            h=max(0,(q[4]-1.17)*.65)
            t=V(1j*sin(h),-cos(h))
            q=ik(i,c,8.6,a+b,9,t)
            f=ik(i,target,9,b,0)
            if abs(f[5]-q[5])>pi:
                q[5]-=np.sign(q[5])*pi; f[5]-=np.sign(f[5])*pi
            high=ik(i,c,min(60,max(18,8+280*(1.21-q[4]))),a+b,9,t);high[5]=q[5]
            yield from move(i,high)
            yield from move(i,q,75)
            yield from grip(i,0)
            high[6]=0
            yield from move(i,high,90)
            above=ik(i,target,70,b,0);above[5]=f[5]
            yield from move(i,above,125)
            yield from move(i,f,115)
            yield from grip(i,9)
            above[6]=.009
            yield from move(i,above)
            yield from move(i,park[i])
    yield from wait(800)
