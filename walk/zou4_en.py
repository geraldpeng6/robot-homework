"""Go2 on flat ground: starts lying down, stands up, walks, stops, goes limp if it loses control. No neural network, NumPy only.
THIS FILE IS zou4.py WITH ENGLISH COMMENTS. The code is identical (check.py compares the syntax trees).
Use: p = P(); every 1/P.HZ s call u = p.step(obs, v). u is 12 joint targets, tracked by the motors with the fixed gains P.KP, P.KD. When p.ruan is true the motors must switch to Kp=0, Kd=P.KDR (damping mode); it never leaves that mode, make a new P() to restart.
obs: q, dq (12; front-left, front-right, rear-left, rear-right, each hip-roll, thigh, calf), gyro (3, rad/s), acc (3, m/s^2), body frame; age = how many seconds old this sensor frame is.
v is the forward speed: positive = walk (it starts only once it stands steadily), 0 = stop. p.mo is the state: 起 getting up, 站 standing, 走 walking, 收 stopping, 软 limp (damping).
Method: trot + inverse kinematics. Gyro bias is measured lying down; weight and centre of mass are measured standing. While walking, body velocity comes from joint speeds and the accelerometer, and feet are placed further towards the drift; the low side pushes harder when tilted; leg lag is identified online and compensated in swing.
Placing the feet according to speed is Marc Raibert's idea, "Legged Robots That Balance" (1986). [U] = go2_description.urdf in unitree_ros@aba18f4."""
import numpy as np
# ---- robot parameters: change these for another robot ----
HIPX, HIPY, L1, L2, L3 = .1934, .0465, .0955, .213, .213             # [U] hip mount fore-aft / lateral, hip offset, thigh, calf, m
TAU = np.tile([23.7, 23.7, 45.43], 4)                                # [U] peak torque, N*m
VEL = np.tile([30.1, 30.1, 15.70], 4)                                # [U] max joint speed, rad/s
LEGI = np.array([.034, .030, .016])   # inertia of the swinging leg about hip-roll, thigh, calf, kg*m^2 (from the menagerie model in stance, includes .01 reflected rotor inertia)
B0 = .5                                # joint damping, N*m*s/rad: initial guess only, identified while walking (Unitree's model says .1, menagerie says 2)
# ---- walking ----
S = np.array([1, -1, 1, -1.]); X = np.array([1, 1, -1, -1])*HIPX; Y = S*(HIPY+L1)      # left +1, right -1; X, Y: foot position relative to body centre in stance
G = 9.81
def ik(p):
    """foot relative to hip mount (4,3) -> 12 joint angles"""
    x, y, z = p.T; y = y*S; r = np.sqrt(np.maximum(y*y+z*z-L1*L1, 1e-4))
    a = np.arctan2(y, -z) - np.arctan2(L1, r); k = -np.arccos(np.clip((x*x+r*r-L2*L2-L3*L3)/(2*L2*L3), -1, 1))
    return np.c_[a*S, np.arctan2(-x, r) - np.arctan2(L3*np.sin(k), L2+L3*np.cos(k)), k].ravel()
def fk(q):
    a, t, k = q.reshape(4, 3).T; r = L2*np.cos(t)+L3*np.cos(t+k)
    return np.c_[-L2*np.sin(t)-L3*np.sin(t+k), S*L1*np.cos(a)+r*np.sin(a), S*L1*np.sin(a)-r*np.cos(a)]
def jac(q):
    """derivative of fk (4,3,3)"""
    a, t, k = q.reshape(4, 3).T; c, s, ca, sa = np.cos, np.sin, np.cos(a), np.sin(a)
    x, r = -L2*s(t)-L3*s(t+k), L2*c(t)+L3*c(t+k); xk, rk = -L3*c(t+k), -L3*s(t+k); o = 0*a
    return np.array([[o, -r, xk], [r*ca-S*L1*sa, sa*x, sa*rk], [r*sa+S*L1*ca, -ca*x, -ca*rk]]).transpose(2, 0, 1)
class P:
    HZ, KP, KD = 250, 60., 2
    H, T, DUTY, LIFT, OFF = .30, .28, .5, .05, np.array([0, .5, .5, 0])
    W = 15.2*G                                    # nominal weight; the robot weighs itself before it starts walking
    KYAW, WMAX = 2., .8                           # yaw: 1 rad of error is turned back at 2 rad/s
    KA, KW = .5, .06                              # stance-leg attitude feedback, per rad and per rad/s
    KV = .12                                      # foot placement: 0.12 m further for each 1 m/s of velocity error
    HUA, HK = .15, 3.                             # trust the leg-odometry velocity by at most this much away from the integrated one, m/s (feet may be slipping); if the joint-speed readings are noisy, widen it to HK times the noise measured while standing, otherwise normal readings get cut off too and sideways drift is not corrected
    DAN = .1                                      # time over which the jump in joint targets at the first step is bled off, s
    TA = .5                                       # keep stepping in place this long after the command drops to 0: the braking step lands ahead of the centre of mass, freezing there leaves the robot leaning
    KI, IMAX = 1., .3                             # velocity integral: fraction of the error added per second, and its cap in m/s
    TMAX = .85                                    # never ask for more than this fraction of peak torque (margin for delay and noise; 0.7 keeps heavily damped legs from reaching their target)
    TF = 1.5                                      # time constant with which the accelerometer pulls the attitude estimate back, s
    REACH = .75                                   # the foot is in place after this fraction of the swing
    KY, VY = .5, .15                              # 1 m of sideways drift is walked back at 0.5 m/s, capped at 0.15
    LR = .06                                      # weight compensation fades in and out over this fraction of a cycle, no jump at touchdown
    RAMP = .6                                     # time to speed up and to slow down, s
    QI, NZ = 1.2, 250                             # time to push up from lying, s; frames to collect (1 s) after standing still before walking
    PA = 500                                      # frames (2 s) used to measure gyro bias while still lying down (1 s does not average the noise out); measured when standing, slow yaw from slipping feet is mistaken for bias
    KDR, WAI, DUAN = TAU/VEL, .8, .05             # safety: damping-mode Kd = torque limit / speed limit, so even at top speed it stays within torque; tilt over 0.8 rad (46 deg) or sensors silent for 0.05 s -> go limp and stay down
    def __init__(s):
        s.t = s.k = 0; s.q0 = s.u = s.qa = s.qb = None; s.mo, s.ruan = "起", False; s.xy = np.c_[0*X, S*L1]; s.v0 = 0; s.qizou(); s.hun = 0; s.num, s.den = B0*200., 200.                 # trust B0 until swing data has accumulated
        s.bias, s.rp, s.v, s.c, s.f, s.w = np.zeros(3), np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(4), s.W; s.n = s.np = s.zy = 0; s.ta = s.sv = 0.
    def qizou(s):
        """reset at the start of walking: phase, heading, sideways drift, integral, foot placement"""
        s.hun, s.dq0 = 1., None; s.ph = s.yaw = s.y = s.tv = 0; s.iv = np.zeros(2); s.d = np.zeros((4, 2)); s.d0 = np.zeros((4, 2))
    def plan(s, ph, v, wz, aim, cg):
        """positions of the four feet (relative to the hip mounts) at phase ph; aim is the foot-placement correction of this step"""
        f = (ph + s.OFF) % 1; st = f < s.DUTY; w = np.where(st, 0, (f-s.DUTY)/(1-s.DUTY)); u = np.minimum(w/s.REACH, 1); e = u*u*(3-2*u)
        L = np.c_[v[0]-wz*Y, v[1]+wz*X]*s.T; d = np.where(st[:, None], s.d, s.d0+(aim-s.d0)*e[:, None])
        h = s.DUTY/2; A, B, n = -h, h+(1-s.DUTY)*(1-s.REACH), (1-s.DUTY)*s.REACH      # lift-off point, arrival point (in units of the distance swept per cycle), and the share of the cycle spent swinging
        xy = L*np.where(st, h-f, np.where(u < 1, A+(B-A)*e-n*u*(1-u)*(1-2*u), h+1-f))[:, None] + d + cg   # in stance, and after arrival, the foot moves back at ground speed
        return np.c_[xy[:, 0], xy[:, 1]+S*L1, -s.H+s.LIFT*16*(w*(1-w))**2], f, st, d
    def step(s, o, v):
        q, dt = o["q"], 1/s.HZ
        if s.ruan or o["age"] > s.DUAN or np.abs(s.rp).max() > s.WAI: s.ruan, s.mo = True, "软"; return q    # safety: once in, never out; needs a restart
        s.t += dt; s.q0 = q if s.q0 is None else s.q0; gy = o["gyro"]-s.bias; ac = o["acc"]; zou = s.mo in "走收"
        # attitude: integrate gyro, accelerometer pulls back slowly; impacts cancel over a step, so everything is used
        s.rp = s.rp + gy[:2]*dt; s.rp += (1/s.n if s.n and not zou else min(1, max(1/s.t, 1/s.TF)*dt))*(np.array([ac[1], -ac[0]])/G-s.rp)
        ti = np.array([s.rp[1], -s.rp[0]])                                                # how far it leans forward and left
        s.qa = q if s.qa is None else s.qa+(q-s.qa)*dt/.04; s.qb = q if s.qb is None else s.qb+(q-s.qb)*dt/.15
        if s.mo == "起":
            if s.np < s.PA: s.np += 1; s.bias = s.bias + (o["gyro"]-s.bias)/s.np
            else: s.k = min(s.k+dt/s.QI, 1)
            if s.k == 1: s.mo = "站"
        elif s.mo == "站" and abs(s.qa-s.qb).max() < .01:                                  # standing still: weigh the robot
            s.n = min(s.n+1, 2*s.HZ)
            f = -np.linalg.solve(jac(q).transpose(0, 2, 1), (s.KP*(s.u-q)).reshape(4, 3, 1))[:, 2, 0]; p = fk(q)
            s.f = s.f + (f-s.f)/s.n; s.w = s.f.sum(); s.c = np.array([s.f@(X+p[:, 0]), s.f@(S*HIPY+p[:, 1])])/s.w - s.H*ti
            if v and s.n >= s.NZ: s.mo = "走"; s.qizou()
        if s.mo in "走收":
            s.mo = "走" if v else "收"; s.ph += dt/s.T; s.tv = np.clip(s.tv+(dt if v else -dt), 0, s.RAMP); r = s.tv/s.RAMP; v = v or s.v0; s.v0 = v
            s.yaw += gy[2]*dt
            wz = np.clip(-s.KYAW*s.yaw, -s.WMAX, s.WMAX)
            s.y += (s.v[1]*np.cos(s.yaw)+s.v[0]*np.sin(s.yaw))*dt; go = np.array([v*r, np.clip(-s.KY*s.y, -s.VY, s.VY)])
            s.iv = np.clip(s.iv + s.KI*(go-s.v)*dt, -s.IMAX, s.IMAX)
            aim = np.clip(s.KV*(s.v-go) + s.H*ti, -.12, .12); a = (go+s.iv, wz, aim, max(r, s.mo == "收")*s.c)
            p, f, st, d = s.plan(s.ph, *a); s.d = d; h = dt/s.T; p2, p0 = s.plan(s.ph+dt/s.T, *a)[0], s.plan(s.ph-dt/s.T, *a)[0]; s.d0 = np.where(st[:, None], d, s.d0)
            sw = np.repeat((f > s.DUTY+.05) & (f < s.DUTY+.6*(1-s.DUTY)), 3)*np.tile([0, 1, 1], 4)               # first 60% of the swing, foot still in the air
            s.num += (sw*(s.KP*(s.u-q)-s.KD*o["dq"])*o["dq"]).sum(); s.den += (sw*o["dq"]**2).sum(); B = np.clip(s.num/s.den, 0, 3)
            q0, q1, q2 = ik(p0), ik(p), ik(p2); dq = (q2-q1)/dt; ff = ((s.KD+B)*dq + np.repeat((f > s.DUTY+h) & (f < 1-h), 3)*np.tile(LEGI, 4)*(q2-2*q1+q0)/dt**2)/s.KP; load = np.clip(np.minimum(f, s.DUTY-f)/s.LR, 0, 1)*st; load = load/max(load.sum(), 2)
            hi = s.rp[0]*Y - s.rp[1]*X; hd = gy[0]*Y - gy[1]*X                            # how much the body is raised above each foot, and how fast it rises
            b = np.clip(np.minimum(f, s.DUTY-f)/.08, 0, 1); p[:, 2] += b*(s.KA*hi+s.KW*hd) - (1-b)*hi
            s.ta = s.ta+dt if r == 0 else 0.
            if s.mo == "收" and s.ta > s.TA and (2*s.ph) % 1 < 2*h and abs(s.v).max() < .15: s.mo = "站"; s.n = s.zy = 0; s.q0 = s.u; s.k = .5; s.xy = p[:, :2]   # slowed down and all four feet on the ground: freeze here
        else:
            if s.mo == "站": s.k = min(s.k+dt/.6, 1); s.zy = np.clip(s.zy+gy[2]*dt, -.2, .2)
            a, x, y = s.zy, s.xy[:, 0]+X, s.xy[:, 1]+S*HIPY; p = np.c_[x*np.cos(a)-y*np.sin(a)-X, x*np.sin(a)+y*np.cos(a)-S*HIPY, 0*X-s.H]; ff = 0; load = np.full(4, .25); f = np.full(4, .2)      # while standing: twist all four feet by however much the body has turned, to turn it back
        # body velocity: integrate the accelerometer, pulled back by the joint speeds of the stance legs
        vf = -(np.einsum("ijk,ik->ij", jac(q), o["dq"].reshape(4, 3)) + np.cross(gy, fk(q)+np.c_[X, S*HIPY, 0*X]))[:, :2]
        s.v = s.v + (ac[:2]+G*ti)*dt; ok = (f > .06) & (f < s.DUTY-.03)
        if s.mo == "站" and s.n: s.sv += ((vf[ok].mean(0)**2).mean()*ok.sum()/2-s.sv)/s.n      # standing still, any velocity read here is noise; scaled to two stance legs as in walking
        if ok.any(): e = vf[ok].mean(0)-s.v; b = max(s.HUA, s.HK*s.sv**.5); s.v += np.clip(e, -b, b)*dt/.1             # when a foot slips the leg-odometry velocity jumps; only trust it a little if it is far off
        g = ik(p); g = g + ff - (jac(g)[:, 2]*(load*s.w)[:, None]).ravel()/s.KP  # swing feed-forward + weight compensation
        if s.hun > 0: s.dq0 = s.u-g if s.dq0 is None else s.dq0; g = g + s.dq0*s.hun; s.hun -= dt/s.DAN    # the joint targets jump on the first walking tick (weight goes from four legs to two); bleed the jump off
        c = q + o["dq"]*s.KD/s.KP; s.u = np.clip(s.q0 + (1 if s.mo in "走收" else s.k*s.k*(3-2*s.k))*(g-s.q0), c-s.TMAX*TAU/s.KP, c+s.TMAX*TAU/s.KP); return s.u
