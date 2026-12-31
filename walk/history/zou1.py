"""Go2 平地走路，不用神经网络，只依赖 NumPy。用法：p = P(); 每 1/P.HZ 秒 u = p.step(obs, v)，u 是 12 个目标角，配固定的 P.KP、P.KD。
obs：q、dq（12，左前 右前 左后 右后，各为 侧摆 大腿 小腿）、gyro（3，弧度/秒）、acc（3，米/秒²），机身系；v 是指令前进速度，先给 0 站稳至少 2 秒再给速度。
做法：对角小跑 + 逆运动学；站着时量陀螺零偏、称体重和重心；走时从关节转速和加速度计估机身速度，往哪漂往哪迈；歪了低的一边多撑；现场量腿的滞后来补摆腿。
落脚随速度调整的想法来自 Marc Raibert《Legged Robots That Balance》（1986）。[U] 是 unitree_ros@aba18f4 的 go2_description.urdf。"""
import numpy as np
# ---- 机型参数，换机型改这里 ----
HIPX, HIPY, L1, L2, L3 = .1934, .0465, .0955, .213, .213             # [U] 髋座前后/左右、髋偏、大腿、小腿，米
TAU = np.tile([23.7, 23.7, 45.43], 4)                                # [U] 峰值力矩，牛·米
LEGI = np.array([.034, .030, .016])   # 摆腿时髋侧、大腿、小腿各自的转动惯量，kg·m²（menagerie 模型在站姿算的，含转子折算 .01）
B0 = .5                                # 关节阻尼，牛·米·秒/弧度：只当初值，走起来现场量（宇树写 .1，menagerie 写 2，差 20 倍）
# ---- 走路 ----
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
    H, T, DUTY, LIFT, OFF = .30, .4, .5, .07, np.array([0, .5, .5, 0])
    W = 15.2*G                                    # 出厂重量，开走前会自己称
    KYAW, WMAX = 2., .8                           # 偏航每偏 1 弧度，以 2 弧度/秒转回
    KA, KW = 1.5, .06                             # 着地腿姿态反馈：每弧度、每弧度/秒
    KV = .12                                      # 速度每偏 1 米/秒，落脚多偏 0.12 米
    KI, IMAX = 1., .3                             # 速度积分：每秒补差值的几成，最多补多少 米/秒
    TMAX = .85                                    # 最多要上限的几成力矩（留的是延迟、噪声的余量；0.7 会让阻尼大的腿甩不到位）
    TF = 1.5                                      # 加速度计把姿态拉回来的时间，秒
    REACH = .75                                   # 摆动走到几成时脚就到位
    KY, VY = .5, .15                              # 每漂 1 米以 0.5 米/秒横移回来，封顶 0.15
    LR = .06                                      # 体重补偿用这么多周期渐入渐出，不在落地那一下跳上去
    RAMP = .6                                     # 加速用时，秒
    def __init__(s):
        s.t = s.ph = s.yaw = s.n = s.tv = s.y = 0; s.iv = np.zeros(2); s.q0 = s.u = None; s.go = False; s.qa = s.qb = None; s.num, s.den = B0*200., 200.                 # 先信 B0，攒到摆腿数据再改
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
        # 姿态：陀螺积分，加速度计慢慢拉回；站起来那段悬空、磕碰时不信加速度计；走起来全收，冲击在一步里会抵消
        s.rp = s.rp + gy[:2]*dt
        if s.go or abs(np.linalg.norm(ac)-G) < 3: s.rp += (1/s.n if s.n and not v else min(1, max(1/s.t, 1/s.TF)*dt))*(np.array([ac[1], -ac[0]])/G-s.rp)
        ti = np.array([s.rp[1], -s.rp[0]])                                                # 往前、往左歪多少
        k = min(s.t/.8, 1); k = k*k*(3-2*k)
        s.qa = q if s.qa is None else s.qa+(q-s.qa)*dt/.04; s.qb = q if s.qb is None else s.qb+(q-s.qb)*dt/.15
        if not v and s.t > .9 and abs(s.qa-s.qb).max() < .01:                                                   # 站着：量陀螺零偏，称重
            s.n = min(s.n+1, 2*s.HZ); s.bias = s.bias + (o["gyro"]-s.bias)/s.n
            f = -np.linalg.solve(jac(q).transpose(0, 2, 1), (s.KP*(s.u-q)).reshape(4, 3, 1))[:, 2, 0]
            s.f = s.f + (f-s.f)/s.n; s.w = s.f.sum(); s.c = np.array([s.f@X, s.f@Y])/s.w - s.H*ti
        if v and not s.go: s.go = True; s.ph = 0
        if v:
            s.ph += dt/s.T; s.tv += dt; r = min(s.tv/s.RAMP, 1); s.yaw += gy[2]*dt
            wz = np.clip(-s.KYAW*s.yaw, -s.WMAX, s.WMAX)
            s.y += (s.v[1]*np.cos(s.yaw)+s.v[0]*np.sin(s.yaw))*dt; go = np.array([v*r, np.clip(-s.KY*s.y, -s.VY, s.VY)])
            s.iv = np.clip(s.iv + s.KI*(go-s.v)*dt, -s.IMAX, s.IMAX)
            aim = np.clip(s.KV*(s.v-go) + s.H*ti, -.12, .12); a = (go+s.iv, wz, aim, r*s.c)
            p, f, st, d = s.plan(s.ph, *a); s.d = d; h = dt/s.T; p2, p0 = s.plan(s.ph+dt/s.T, *a)[0], s.plan(s.ph-dt/s.T, *a)[0]; s.d0 = np.where(st[:, None], d, s.d0)
            sw = np.repeat((f > s.DUTY+.05) & (f < s.DUTY+.3), 3)*np.tile([0, 1, 1], 4)               # 摆动前六成，还没碰地
            s.num += (sw*(s.KP*(s.u-q)-s.KD*o["dq"])*o["dq"]).sum(); s.den += (sw*o["dq"]**2).sum(); B = np.clip(s.num/s.den, 0, 3)
            q0, q1, q2 = ik(p0), ik(p), ik(p2); dq = (q2-q1)/dt; ff = ((s.KD+B)*dq + np.repeat((f > s.DUTY+h) & (f < 1-h), 3)*np.tile(LEGI, 4)*(q2-2*q1+q0)/dt**2)/s.KP; load = np.clip(np.minimum(f, s.DUTY-f)/s.LR, 0, 1)*st/2
            hi = s.rp[0]*Y - s.rp[1]*X; hd = gy[0]*Y - gy[1]*X                            # 每只脚上方的机身高出多少、升多快
            b = np.clip(np.minimum(f, s.DUTY-f)/.08, 0, 1); p[:, 2] += b*(s.KA*hi+s.KW*hd) - (1-b)*hi
        else: p = np.c_[0*X, S*L1, 0*X-s.H]; ff = 0; load = np.full(4, .25); f = np.full(4, .2)
        # 机身速度：加速度计积分，着地腿的关节转速拉回
        vf = -(np.einsum("ijk,ik->ij", jac(q), o["dq"].reshape(4, 3)) + np.cross(gy, fk(q)+np.c_[X, S*HIPY, 0*X]))[:, :2]
        s.v = s.v + (ac[:2]+G*ti)*dt; ok = (f > .06) & (f < s.DUTY-.03)
        if ok.any(): s.v += (vf[ok].mean(0)-s.v)*dt/.1
        g = ik(p); g = g + ff - (jac(g)[:, 2]*(load*s.w)[:, None]).ravel()/s.KP  # 摆腿前馈 + 体重补偿
        c = q + o["dq"]*s.KD/s.KP; s.u = np.clip(s.q0 + k*(g-s.q0), c-s.TMAX*TAU/s.KP, c+s.TMAX*TAU/s.KP); return s.u
