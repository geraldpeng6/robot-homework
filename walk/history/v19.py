"""v19：v18 + 摆腿前馈补全：前脚指令抬 8 厘米实际只抬 2～3 厘米（腿自己有惯量、关节有阻尼，没人替它出力），所以总提前碰地。按计划的加速度和关节阻尼中间值把目标角再提前一点；体重补偿改成渐入渐出（一步跳上去，加上前馈，髋侧摆在落地瞬间会要超限的力）。"""
import numpy as np
from go2 import LEGI, B0, TAU, HIPX, HIPY, L1, L2, L3
S = np.array([1, -1, 1, -1.]); X = np.array([1, 1, -1, -1])*HIPX; Y = S*(HIPY+L1)      # 左 +1 右 -1；站姿时脚相对机身中心
G = 9.81
def ik(p):
    """足端相对髋座 (4,3) -> 12 个关节角"""
    x, y, z = p.T; y = y*S; r = np.sqrt(np.maximum(y*y+z*z-L1*L1, 1e-4))
    a = np.arctan2(y, -z) - np.arctan2(L1, r); k = -np.arccos(np.clip((x*x+r*r-L2*L2-L3*L3)/(2*L2*L3), -1, 1))
    return np.c_[a*S, np.arctan2(-x, r) - np.arctan2(L3*np.sin(k), L2+L3*np.cos(k)), k].ravel()
def fk(q):
    a, t, k = q.reshape(4, 3).T; r = L2*np.cos(t)+L3*np.cos(t+k)
    return np.c_[-L2*np.sin(t)-L3*np.sin(t+k), S*L1*np.cos(a)+r*np.sin(a), S*L1*np.sin(a)-r*np.cos(a)]
def jac(q):
    """fk 的导数 (4,3,3)"""
    a, t, k = q.reshape(4, 3).T; c, s, ca, sa = np.cos, np.sin, np.cos(a), np.sin(a)
    x, r = -L2*s(t)-L3*s(t+k), L2*c(t)+L3*c(t+k); xk, rk = -L3*c(t+k), -L3*s(t+k); o = 0*a
    return np.array([[o, -r, xk], [r*ca-S*L1*sa, sa*x, sa*rk], [r*sa+S*L1*ca, -ca*x, -ca*rk]]).transpose(2, 0, 1)
class P:
    HZ, KP, KD = 250, 60., 3.
    H, T, DUTY, LIFT, OFF = .30, .5, .5, .08, np.array([0, .5, .5, 0])
    W = 15.2*G                                    # 出厂重量，开走前会自己称
    KYAW, WMAX = 2., .8                           # 偏航每偏 1 弧度，以 2 弧度/秒转回
    KA, KW = 1.5, .06                             # 着地腿姿态反馈：每弧度、每弧度/秒
    KV = .12                                      # 速度每偏 1 米/秒，落脚多偏 0.12 米
    KI, IMAX = 1., .3                             # 速度积分：每秒补差值的几成，最多补多少 米/秒
    TMAX = .7                                     # 最多要上限的几成力矩（留的是延迟、噪声的余量）
    TF = 1.5                                      # 加速度计把姿态拉回来的时间，秒
    REACH = .75                                   # 摆动走到几成时脚就到位
    KY, VY = .5, .15                              # 每漂 1 米以 0.5 米/秒横移回来，封顶 0.15
    LR = .06                                      # 体重补偿用这么多周期渐入渐出，不在落地那一下跳上去
    RAMP, TA = .6, 0                              # 加速用时；TA=1 起步前原地踏一轮
    def __init__(s):
        s.t = s.ph = s.yaw = s.n = s.tv = s.y = 0; s.iv = np.zeros(2); s.q0 = s.u = None; s.go = False
        s.bias, s.rp, s.v, s.c, s.f, s.w = np.zeros(3), np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(4), s.W; s.d = np.zeros((4, 2)); s.d0 = np.zeros((4, 2))
    def plan(s, ph, v, wz, aim, cg):
        """相位 ph 时四只脚的位置（相对髋座）；aim 是这一步的落脚修正"""
        f = (ph + s.OFF) % 1; st = f < s.DUTY; w = np.where(st, 0, (f-s.DUTY)/(1-s.DUTY)); u = np.minimum(w/s.REACH, 1); e = u*u*(3-2*u)
        L = np.c_[v[0]-wz*Y, v[1]+wz*X]*s.T; d = np.where(st[:, None], s.d, s.d0+(aim-s.d0)*e[:, None])
        h = s.DUTY/2; A, B, n = -h, h+(1-s.DUTY)*(1-s.REACH), (1-s.DUTY)*s.REACH      # 离地点、到位点（按一个周期扫过的距离算）、摆动占的周期
        xy = L*np.where(st, h-f, np.where(u < 1, A+(B-A)*e-n*u*(1-u)*(1-2*u), h+1-f))[:, None] + d + cg   # 着地段和到位后都以地面速度往后
        return np.c_[xy[:, 0], xy[:, 1]+S*L1, -s.H+s.LIFT*16*(w*(1-w))**2], f, st, d
    def step(s, o, v):
        q, dt = o["q"], 1/s.HZ; s.t += dt; s.q0 = q if s.q0 is None else s.q0; gy = o["gyro"]-s.bias; ac = o["acc"]
        # 姿态：陀螺积分，加速度计慢慢拉回；悬空、磕碰时不信加速度计
        s.rp = s.rp + gy[:2]*dt
        if abs(np.linalg.norm(ac)-G) < 3: s.rp += (1/s.n if s.n and not v else min(1, max(1/s.t, 1/s.TF)*dt))*(np.array([np.arctan2(ac[1], ac[2]), np.arctan2(-ac[0], ac[2])])-s.rp)
        ti = np.array([s.rp[1], -s.rp[0]])                                                # 往前、往左歪多少
        k = min(s.t/.8, 1); k = k*k*(3-2*k); ta = s.TA and not v and .9 <= s.t < .9+s.T
        if not v and s.t > 1.4+.2*s.TA:                                                   # 站着：量陀螺零偏，称重
            s.n += 1; s.bias = s.bias + (o["gyro"]-s.bias)/s.n
            f = -np.linalg.solve(jac(q).transpose(0, 2, 1), (s.KP*(s.u-q)).reshape(4, 3, 1))[:, 2, 0]
            s.f = s.f + (f-s.f)/s.n; s.w = s.f.sum(); s.c = np.array([s.f@X, s.f@Y])/s.w - s.H*ti
        if v and not s.go: s.go = True; s.ph = 0
        if v or ta:
            s.ph += dt/s.T; s.tv += dt*bool(v); r = 1. if ta else min(s.tv/s.RAMP, 1); s.yaw += gy[2]*dt*bool(v)
            wz = np.clip(-s.KYAW*s.yaw, -s.WMAX, s.WMAX)
            s.y += (s.v[1]*np.cos(s.yaw)+s.v[0]*np.sin(s.yaw))*dt*bool(v); go = np.array([v*r, np.clip(-s.KY*s.y, -s.VY, s.VY)])
            if v: s.iv = np.clip(s.iv + s.KI*(go-s.v)*dt, -s.IMAX, s.IMAX)
            aim = np.clip(s.KV*(s.v-go) + s.H*ti, -.12, .12); a = (go+s.iv, wz, aim, (0 if ta else r)*s.c)
            p, f, st, d = s.plan(s.ph, *a); s.d = d; h = dt/s.T; p2, p0 = s.plan(s.ph+dt/s.T, *a)[0], s.plan(s.ph-dt/s.T, *a)[0]; s.d0 = np.where(st[:, None], d, s.d0)
            q0, q1, q2 = ik(p0), ik(p), ik(p2); dq = (q2-q1)/dt; ff = ((s.KD+B0)*dq + np.repeat((f > s.DUTY+h) & (f < 1-h), 3)*np.tile(LEGI, 4)*(q2-2*q1+q0)/dt**2)/s.KP; load = np.clip(np.minimum(f, s.DUTY-f)/s.LR, 0, 1)*st/2
            hi = s.rp[0]*Y - s.rp[1]*X; hd = gy[0]*Y - gy[1]*X                            # 每只脚上方的机身高出多少、升多快
            b = np.clip(np.minimum(f, s.DUTY-f)/.08, 0, 1); p[:, 2] += b*(s.KA*hi+s.KW*hd) - (1-b)*hi
        else: p = np.c_[0*X, S*L1, 0*X-s.H]; ff = 0; load = np.full(4, .25); f = np.full(4, .2)
        # 机身速度：加速度计积分，着地腿的关节转速拉回
        vf = -(np.einsum("ijk,ik->ij", jac(q), o["dq"].reshape(4, 3)) + np.cross(gy, fk(q)+np.c_[X, S*HIPY, 0*X]))[:, :2]
        s.v = s.v + (ac[:2]+G*ti)*dt; ok = (f > .06) & (f < s.DUTY-.03)
        if ok.any(): s.v += (vf[ok].mean(0)-s.v)*dt/.1
        g = ik(p); g = g + ff - (jac(g)[:, 2]*(load*s.w)[:, None]).ravel()/s.KP  # 摆腿前馈 + 体重补偿
        c = q + o["dq"]*s.KD/s.KP; s.u = np.clip(s.q0 + k*(g-s.q0), c-s.TMAX*TAU/s.KP, c+s.TMAX*TAU/s.KP); return s.u
