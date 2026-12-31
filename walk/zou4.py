"""Go2 平地走路：趴着起、自己站稳、走、停、失控趴下。不用神经网络，只依赖 NumPy。
用法：p = P(); 每 1/P.HZ 秒 u = p.step(obs, v)。u 是 12 个目标角，电机用固定的 P.KP、P.KD；p.ruan 为真时电机改用 Kp=0、Kd=P.KDR（阻尼模式），进了就不会出来，要重新 P()。
obs：q、dq（12，左前 右前 左后 右后，各为 侧摆 大腿 小腿）、gyro（3，弧度/秒）、acc（3，米/秒²），机身系；age 是这帧数据多少秒前的。v 是前进速度：给正数就是要走（站稳了才会真走），给 0 就停。p.mo 是现在的状态：起 站 走 收 软。
做法：对角小跑 + 逆运动学；趴着时量陀螺零偏，站着时称体重和重心；走时从关节转速和加速度计估机身速度，往哪漂往哪迈；歪了低的一边多撑；现场量腿的滞后来补摆腿。
落脚随速度调整的想法来自 Marc Raibert《Legged Robots That Balance》（1986）。[U] 是 unitree_ros@aba18f4 的 go2_description.urdf。"""
import numpy as np
# ---- 机型参数，换机型改这里 ----
HIPX, HIPY, L1, L2, L3 = .1934, .0465, .0955, .213, .213             # [U] 髋座前后/左右、髋偏、大腿、小腿，米
TAU = np.tile([23.7, 23.7, 45.43], 4)                                # [U] 峰值力矩，牛·米
VEL = np.tile([30.1, 30.1, 15.70], 4)                                # [U] 最高转速，弧度/秒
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
    HZ, KP, KD = 250, 60., 2
    H, T, DUTY, LIFT, OFF = .30, .28, .5, .05, np.array([0, .5, .5, 0])
    W = 15.2*G                                    # 出厂重量，开走前会自己称
    KYAW, WMAX = 2., .8                           # 偏航每偏 1 弧度，以 2 弧度/秒转回
    KA, KW = .5, .06                              # 着地腿姿态反馈：每弧度、每弧度/秒
    KV = .12                                      # 速度每偏 1 米/秒，落脚多偏 0.12 米
    HUA, HK = .15, 3.                             # 关节算的机身速度和积分的差，最多信到这么多，米/秒；转速读数噪声大时放宽到站着时量到的噪声的 HK 倍，不然正常读数也被压掉，横漂拉不回来
    DAN = .1                                      # 开走时目标角的跳变用这么久放掉，秒
    TA = .5                                       # 指令减到 0 以后再原地踏这么久才收住：刹车那一步脚落在重心前面，直接收住会站歪
    KI, IMAX = 1., .3                             # 速度积分：每秒补差值的几成，最多补多少 米/秒
    TMAX = .85                                    # 最多要上限的几成力矩（留的是延迟、噪声的余量；0.7 会让阻尼大的腿甩不到位）
    TF = 1.5                                      # 加速度计把姿态拉回来的时间，秒
    REACH = .75                                   # 摆动走到几成时脚就到位
    KY, VY = .5, .15                              # 每漂 1 米以 0.5 米/秒横移回来，封顶 0.15
    LR = .06                                      # 体重补偿用这么多周期渐入渐出，不在落地那一下跳上去
    RAMP = .6                                     # 加速、减速各用多少秒
    QI, NZ = 1.2, 250                             # 从趴着撑起来用时，秒；站稳后至少攒这么多帧（1 秒）才开走
    PA = 500                                      # 趴着不动先量这么多帧陀螺零偏（2 秒，1 秒平均不掉噪声），再撑起来；站着量会把脚打滑带来的慢慢转当成零偏
    KDR, WAI, DUAN = TAU/VEL, .8, .05             # 保护：阻尼模式的 Kd = 力矩上限/转速上限，被甩到最高转速也不超力矩；歪过 0.8 弧度（46 度）或传感器断了 0.05 秒就趴下，不再起来
    def __init__(s):
        s.t = s.k = 0; s.q0 = s.u = s.qa = s.qb = None; s.mo, s.ruan = "起", False; s.xy = np.c_[0*X, S*L1]; s.v0 = 0; s.qizou(); s.hun = 0; s.num, s.den = B0*200., 200.                 # 先信 B0，攒到摆腿数据再改
        s.bias, s.rp, s.v, s.c, s.f, s.w = np.zeros(3), np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(4), s.W; s.n = s.np = s.zy = 0; s.ta = s.sv = 0.
    def qizou(s):
        """起步清零：相位、航向、横漂、积分、落脚修正"""
        s.hun, s.dq0 = 1., None; s.ph = s.yaw = s.y = s.tv = 0; s.iv = np.zeros(2); s.d = np.zeros((4, 2)); s.d0 = np.zeros((4, 2))
    def plan(s, ph, v, wz, aim, cg):
        """相位 ph 时四只脚的位置（相对髋座）；aim 是这一步的落脚修正"""
        f = (ph + s.OFF) % 1; st = f < s.DUTY; w = np.where(st, 0, (f-s.DUTY)/(1-s.DUTY)); u = np.minimum(w/s.REACH, 1); e = u*u*(3-2*u)
        L = np.c_[v[0]-wz*Y, v[1]+wz*X]*s.T; d = np.where(st[:, None], s.d, s.d0+(aim-s.d0)*e[:, None])
        h = s.DUTY/2; A, B, n = -h, h+(1-s.DUTY)*(1-s.REACH), (1-s.DUTY)*s.REACH      # 离地点、到位点（按一个周期扫过的距离算）、摆动占的周期
        xy = L*np.where(st, h-f, np.where(u < 1, A+(B-A)*e-n*u*(1-u)*(1-2*u), h+1-f))[:, None] + d + cg   # 着地段和到位后都以地面速度往后
        return np.c_[xy[:, 0], xy[:, 1]+S*L1, -s.H+s.LIFT*16*(w*(1-w))**2], f, st, d
    def step(s, o, v):
        q, dt = o["q"], 1/s.HZ
        if s.ruan or o["age"] > s.DUAN or np.abs(s.rp).max() > s.WAI: s.ruan, s.mo = True, "软"; return q    # 失控保护：进了就不出来，要重启
        s.t += dt; s.q0 = q if s.q0 is None else s.q0; gy = o["gyro"]-s.bias; ac = o["acc"]; zou = s.mo in "走收"
        # 姿态：陀螺积分，加速度计慢慢拉回；冲击在一步里会抵消，全收
        s.rp = s.rp + gy[:2]*dt; s.rp += (1/s.n if s.n and not zou else min(1, max(1/s.t, 1/s.TF)*dt))*(np.array([ac[1], -ac[0]])/G-s.rp)
        ti = np.array([s.rp[1], -s.rp[0]])                                                # 往前、往左歪多少
        s.qa = q if s.qa is None else s.qa+(q-s.qa)*dt/.04; s.qb = q if s.qb is None else s.qb+(q-s.qb)*dt/.15
        if s.mo == "起":
            if s.np < s.PA: s.np += 1; s.bias = s.bias + (o["gyro"]-s.bias)/s.np
            else: s.k = min(s.k+dt/s.QI, 1)
            if s.k == 1: s.mo = "站"
        elif s.mo == "站" and abs(s.qa-s.qb).max() < .01:                                  # 站稳了：称重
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
            sw = np.repeat((f > s.DUTY+.05) & (f < s.DUTY+.6*(1-s.DUTY)), 3)*np.tile([0, 1, 1], 4)               # 摆动前六成，还没碰地
            s.num += (sw*(s.KP*(s.u-q)-s.KD*o["dq"])*o["dq"]).sum(); s.den += (sw*o["dq"]**2).sum(); B = np.clip(s.num/s.den, 0, 3)
            q0, q1, q2 = ik(p0), ik(p), ik(p2); dq = (q2-q1)/dt; ff = ((s.KD+B)*dq + np.repeat((f > s.DUTY+h) & (f < 1-h), 3)*np.tile(LEGI, 4)*(q2-2*q1+q0)/dt**2)/s.KP; load = np.clip(np.minimum(f, s.DUTY-f)/s.LR, 0, 1)*st; load = load/max(load.sum(), 2)
            hi = s.rp[0]*Y - s.rp[1]*X; hd = gy[0]*Y - gy[1]*X                            # 每只脚上方的机身高出多少、升多快
            b = np.clip(np.minimum(f, s.DUTY-f)/.08, 0, 1); p[:, 2] += b*(s.KA*hi+s.KW*hd) - (1-b)*hi
            s.ta = s.ta+dt if r == 0 else 0.
            if s.mo == "收" and s.ta > s.TA and (2*s.ph) % 1 < 2*h and abs(s.v).max() < .15: s.mo = "站"; s.n = s.zy = 0; s.q0 = s.u; s.k = .5; s.xy = p[:, :2]   # 慢下来、四脚都在地上的那一拍收住
        else:
            if s.mo == "站": s.k = min(s.k+dt/.6, 1); s.zy = np.clip(s.zy+gy[2]*dt, -.2, .2)
            a, x, y = s.zy, s.xy[:, 0]+X, s.xy[:, 1]+S*HIPY; p = np.c_[x*np.cos(a)-y*np.sin(a)-X, x*np.sin(a)+y*np.cos(a)-S*HIPY, 0*X-s.H]; ff = 0; load = np.full(4, .25); f = np.full(4, .2)      # 站着时机身自己转了多少，四脚就一起拧多少，把它拧回来
        # 机身速度：加速度计积分，着地腿的关节转速拉回
        vf = -(np.einsum("ijk,ik->ij", jac(q), o["dq"].reshape(4, 3)) + np.cross(gy, fk(q)+np.c_[X, S*HIPY, 0*X]))[:, :2]
        s.v = s.v + (ac[:2]+G*ti)*dt; ok = (f > .06) & (f < s.DUTY-.03)
        if s.mo == "站" and s.n: s.sv += ((vf[ok].mean(0)**2).mean()*ok.sum()/2-s.sv)/s.n      # 站着不动时读到的速度全是噪声；换算成走路时两条腿着地的大小
        if ok.any(): e = vf[ok].mean(0)-s.v; b = max(s.HUA, s.HK*s.sv**.5); s.v += np.clip(e, -b, b)*dt/.1             # 脚打滑时关节算的速度会乱跳，差太多的只信一点
        g = ik(p); g = g + ff - (jac(g)[:, 2]*(load*s.w)[:, None]).ravel()/s.KP  # 摆腿前馈 + 体重补偿
        if s.hun > 0: s.dq0 = s.u-g if s.dq0 is None else s.dq0; g = g + s.dq0*s.hun; s.hun -= dt/s.DAN    # 开走那一拍目标角会跳（体重从四条腿换到两条腿），把跳变慢慢放掉
        c = q + o["dq"]*s.KD/s.KP; s.u = np.clip(s.q0 + (1 if s.mo in "走收" else s.k*s.k*(3-2*s.k))*(g-s.q0), c-s.TMAX*TAU/s.KP, c+s.TMAX*TAU/s.KP); return s.u
