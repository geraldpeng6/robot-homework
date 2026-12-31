"""v6：v5 + 站着称重：从关节被压弯了多少反推四只脚各撑多重，得出整机重和重心位置；走起来把四只脚整体挪到重心底下。"""
import numpy as np
from go2 import HIPX, HIPY, L1, L2, L3
S = np.array([1, -1, 1, -1.])                                # 左 +1，右 -1
X = np.array([1, 1, -1, -1])*HIPX; Y = S*(HIPY+L1)             # 站姿时脚相对机身中心
def ik(p):
    """足端相对髋座的位置 (4,3) -> 12 个关节角。"""
    x, y, z = p.T; y = y*S; r = np.sqrt(np.maximum(y*y+z*z-L1*L1, 1e-4))
    a = np.arctan2(y, -z) - np.arctan2(L1, r)                 # 侧摆（向外为正）
    d = np.clip((x*x+r*r-L2*L2-L3*L3)/(2*L2*L3), -1, 1); k = -np.arccos(d)
    t = np.arctan2(-x, r) - np.arctan2(L3*np.sin(k), L2+L3*np.cos(k))
    return np.c_[a*S, t, k].ravel()
def jac(q):
    """足端相对髋座的雅可比 (4,3,3)，行 x,y,z，列 侧摆、大腿、小腿。"""
    a, t, k = q.reshape(4, 3).T; c, s, ca, sa = np.cos, np.sin, np.cos(a), np.sin(a)
    x, r = -L2*s(t)-L3*s(t+k), L2*c(t)+L3*c(t+k); xk, rk = -L3*c(t+k), -L3*s(t+k); xt, rt = -r, x; o = 0*a   # r：腿平面里向下的长度
    return np.array([[o, xt, xk], [r*ca-S*L1*sa, sa*rt, sa*rk], [r*sa+S*L1*ca, -ca*rt, -ca*rk]]).transpose(2, 0, 1)
class P:
    W = 15.2*9.81                                             # 整机重，牛（模型各部分质量之和）
    HZ, KP, KD = 250, 60., 3.
    H, T, DUTY, LIFT = .30, .5, .5, .06                       # 机身高、步态周期、着地占比、抬脚高
    OFF = np.array([0, .5, .5, 0])                            # 对角两腿同相
    KYAW, WMAX = 2., .8                                       # 偏 1 弧度就以 2 弧度/秒转回，封顶 0.8
    def __init__(s): s.t = 0; s.q0 = None; s.ph = 0; s.qp = None; s.bias = np.zeros(3); s.yaw = 0; s.n = 0; s.c = np.zeros(2); s.w = s.W; s.f = np.zeros(4); s.u = None
    def step(s, o, v):
        if s.q0 is None: s.q0 = o["q"]
        s.t += 1/s.HZ; p = np.c_[np.zeros(4), S*L1, -np.full(4, s.H)]; load = np.full(4, .25)
        if not v and s.t > 1.4:
            s.n += 1; s.bias += (o["gyro"]-s.bias)/s.n
            tau = (s.KP*(s.u-o["q"])).reshape(4, 3); f = -np.linalg.solve(jac(o["q"]).transpose(0, 2, 1), tau[:, :, None])[:, 2, 0]
            s.f += (f-s.f)/s.n; s.w = s.f.sum(); s.c = np.array([s.f@X, s.f@Y])/s.w      # 四脚受力的平均位置就是重心
        if v:
            s.yaw += (o["gyro"][2]-s.bias[2])/s.HZ; wz = np.clip(-s.KYAW*s.yaw, -s.WMAX, s.WMAX)
            s.ph += 1/s.HZ/s.T; f = (s.ph + s.OFF) % 1; st = f < s.DUTY; L = np.c_[v-wz*Y, wz*X]*s.T*s.DUTY            # 每只脚一步要扫过的前后、左右距离
            w = np.where(st, 0, (f-s.DUTY)/(1-s.DUTY)); g = min(s.ph, 1)                # 头一拍逐渐放大
            p[:, :2] += g*s.c + g*L*np.where(st, .5-f/s.DUTY, -.5+w*w*(3-2*w)-(1/s.DUTY-1)*w*(1-w)*(1-2*w))[:, None]; p[:, 2] += g*s.LIFT*16*(w*(1-w))**2; load = (1-g)*.25 + g*st/st.sum()
        k = min(s.t/1.2, 1); k = k*k*(3-2*k)
        q = ik(p); dq = 0 if s.qp is None else (q-s.qp)*s.HZ; s.qp = q
        q = q + dq*s.KD/s.KP - (jac(q)[:, 2]*(load*s.w)[:, None]).ravel()/s.KP      # 力矩 = Jᵀ·(0,0,-分到的体重)
        s.u = s.q0 + k*(q - s.q0); return s.u
