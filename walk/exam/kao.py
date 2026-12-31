"""考场：Go2 走路。python kao.py 程序.py --seed 1000000 --n 100 --j 2 [--push] [--off mocha,yanchi] [--biaozhun] [--out 文件]
policy 文件要有：类 P（无参构造），P.HZ（≤500，且能整除 500），P.KP、P.KD（12 维或标量，固定），P.step(obs, v)->12 个目标角。
obs 只有真机有的：q、dq（12，带噪声和零位误差）、gyro（3）、acc（3）；v 是指令前进速度。局号、真值、随机参数都不给。"""
import sys, os, json, argparse, importlib.util, numpy as np, mujoco, go2
from multiprocessing import Pool
DT, T0, T1 = .002, 2.0, 10.0           # 物理步长；前 T0 秒指令 0（站稳），后 T1 秒指令 VCMD
VCMD = .5
# ---- 成功标准（写第一版 policy 之前定死）----
STD = dict(fwd=(4., 6.), side=1., yaw=20.)   # 前进 4～6 米；全程最大侧偏、最大偏航；走的 10 秒里除脚底外不触地（站起来那 2 秒不算，真机本来就从趴着起）；力矩、转速全程不超
# ---- 随机项：名字 -> (下限, 上限)。依据里 [L]=宇树 unitree_rl_lab@4960b84 的 Go2 训练配置，[W]=walk-these-ways@0e7236b（Go1 真机验证过）----
R = dict(
  mocha=(.3, 1.2),      # 足底滑动摩擦。[L] static/dynamic_friction_range 0.3～1.2
  zhiliang=(-1., 3.),   # 机身加减质量 kg。[L] add_base_mass -1～3
  zhongxin=(-.05, .05), # 机身重心前后、左右偏移 m（上下取 1/5）。没查到宇树的数；[W] 用过 ±0.1，电池和背包量级取一半
  dianji=(.8, 1.1),     # 每个电机实际出力/指令。[W] 0.9～1.1，下限放宽到 0.8 防低电量、发热
  zuni=(.05, 2.),       # 关节阻尼，对数均匀。宇树 unitree_mujoco@1eb6642 写 0.1，menagerie 写 2，两家差 20 倍，全盖住
  ganmoca=(0., .7),     # 关节干摩擦 N·m。[W] joint_friction_range 0～0.7；menagerie、宇树都写 0.2
  lingwei=(-.02, .02),  # 关节零位误差 rad，每关节一个。[W] 为 ±0.05（训练用，偏大）；自定约 ±1.1 度，相当于足端约 5～8 毫米
  yanchi=(0., .02),     # 指令到电机的延迟 s，每局固定。目标文件第 3 条；没查到官方实测，[W] 为 6 步×2.5ms=15ms
  zaosheng=(0., 1.),    # 噪声档位，乘下面 NOISE
  gpian=(-.02, .02),    # 陀螺零偏 rad/s，每轴。没查到 Go2 数据；消费级 MEMS 常见 ±1 度/秒
  apian=(-.3, .3),      # 加速度计零偏 m/s²，每轴。没查到 Go2 数据；约合 ±1.8 度姿态误差（含安装误差）
  podu=(0., 2.),        # 地面坡度 度，朝向随机（用倾斜重力实现，等价）。自定：室内地面、室外排水坡 1～2%
  qifu=(0., .01),       # 地面起伏峰谷差 m，10 厘米网格。自定：砖缝、地毯量级；大起伏在第 5 步
  gaodu=(.18, .32),     # 开局机身高度 m，从半蹲到站直
  kaiju=(-.15, .15),    # 开局每关节再加偏差 rad
  chaoxiang=(-np.pi, np.pi))  # 开局朝向（坡向也因此随机）
NOISE = dict(q=.01, dq=1.5, gyro=.2, acc=.5)  # 均匀 ±。[L] joint_pos .01、joint_vel 1.5、ang_vel .2、重力方向 .05（×9.8≈.5）
PUSH = .5   # 推一把：0.1 秒内给整机 0.5 m/s 的速度增量，方向随机，走起来 2～8 秒时。[L] push_by_setting_velocity 每轴 ±0.5
MID = {k: (0. if k not in ("mocha","dianji","zuni","ganmoca","gaodu") else dict(mocha=.8, dianji=1., zuni=.5, ganmoca=.2, gaodu=.3)[k]) for k in R}

def build():
    s = mujoco.MjSpec.from_file(os.path.expanduser(go2.XML)); s.option.timestep = DT
    for g in list(s.geoms):
        if g.classname.name == "visual" and not SEE: s.delete(g)
    n = 161; s.add_hfield(name="di", size=[8, 8, .01, .1], nrow=n, ncol=n, userdata=np.zeros(n*n))
    s.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="di", rgba=[.35, .45, .5, 1])
    s.worldbody.add_light(pos=[0, 0, 5], dir=[0, 0, -1])
    for nm, t in (("gyro", mujoco.mjtSensor.mjSENS_GYRO), ("acc", mujoco.mjtSensor.mjSENS_ACCELEROMETER)):
        s.add_sensor(name=nm, type=t, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
    return s.compile()
SEE = False; M = None; BASE = None

def fan(k, m):
    """把随机项 k 的范围放大 m 倍：摩擦、阻尼按倍数放（对数），电机出力围绕 1 放，开局高度围绕中点放，其余围绕 0 放。"""
    a, b = R[k]
    if k in ("mocha", "zuni"): c, h = np.log(a*b)/2, np.log(b/a)/2; return float(np.exp(c-m*h)), float(np.exp(c+m*h))
    c = dict(dianji=1., gaodu=(a+b)/2).get(k, 0.); return c+(a-c)*m, c+(b-c)*m
def draw(seed, off=(), biaozhun=False, da=()):
    """一局的全部随机数，先抽完再用，关掉某项不影响别的项。"""
    g = np.random.default_rng(seed); p = {}
    for k, (a, b) in R.items():
        if k in dict(da): a, b = fan(k, dict(da)[k])
        n = dict(zhongxin=3, dianji=12, lingwei=12, gpian=3, apian=3, kaiju=12).get(k, 1)
        x = np.exp(g.uniform(np.log(a), np.log(b), n)) if k == "zuni" else g.uniform(a, b, n)
        p[k] = np.full(n, MID[k]) if biaozhun or k in off else x
        if n == 1: p[k] = float(p[k][0])
    p["zhongxin"] = p["zhongxin"]*[1, 1, .2]
    p["tui"] = (g.uniform(2, 8), g.uniform(-np.pi, np.pi)); p["poxiang"] = g.uniform(-np.pi, np.pi)
    return p, g

def ju(P, seed, push=False, off=(), biaozhun=False, hook=None, da=()):
    global M, BASE
    if M is None:
        M = build(); BASE = {k: getattr(M, k).copy() for k in ("body_mass","body_inertia","body_ipos","geom_friction","dof_damping","dof_frictionloss")}
    m = M
    for k, v in BASE.items(): getattr(m, k)[:] = v
    p, g = draw(seed, off, biaozhun, da); b = m.body("base").id
    k = 1 + p["zhiliang"]/m.body_mass[b]; m.body_mass[b] *= k; m.body_inertia[b] *= k; m.body_ipos[b] += p["zhongxin"]
    feet = np.array([m.geom(n).id for n in ("FL", "FR", "RL", "RR")]); fl = m.geom("floor").id
    m.geom_friction[feet, 0] = p["mocha"]; m.geom_friction[fl, 0] = p["mocha"]
    m.dof_damping[6:] = p["zuni"]; m.dof_frictionloss[6:] = p["ganmoca"]
    s = np.radians(p["podu"]); m.opt.gravity[:] = 9.81*np.array([np.sin(s)*np.cos(p["poxiang"]), np.sin(s)*np.sin(p["poxiang"]), -np.cos(s)])
    m.hfield_size[0, 2] = max(p["qifu"], 1e-5); m.hfield_data[:] = g.random(m.nhfielddata) if p["qifu"] else 0
    d = mujoco.MjData(m); h = p["gaodu"]; a = np.arccos(h/(2*go2.L2))
    q = np.clip(np.tile([0, a, -2*a], 4) + p["kaiju"], go2.QLO + .02, go2.QHI - .02)
    y = p["chaoxiang"]; d.qpos[:] = np.r_[0, 0, 1, np.cos(y/2), 0, 0, np.sin(y/2), q]; mujoco.mj_forward(m, d)
    d.qpos[2] += p["qifu"] + .024 - d.geom_xpos[feet, 2].min(); mujoco.mj_forward(m, d)
    pol = P(); hz = pol.HZ; assert hz <= 500 and 500 % hz == 0; every = 500//hz
    kp, kd = np.zeros(12)+pol.KP, np.zeros(12)+pol.KD
    nd = round(p["yanchi"]/DT); N = round((T0+T1)/DT); n0 = round(T0/DT); z = p["zaosheng"]
    buf = []; tgt = q + p["lingwei"]                                   # 第一条指令到之前，电机保持开局姿势
    X = np.zeros((N, 3)); TR = np.zeros((N, 12)); VR = np.zeros((N, 12)); TOUCH = np.zeros(N, bool); LIM = 0; sat = 0
    mass = m.body_mass.sum(); ip, idir = p["tui"]; ip = n0 + round(ip/DT)
    U = lambda n, k: NOISE[k]*z*g.uniform(-1, 1, n)
    for i in range(N):
        if i % every == 0:
            obs = dict(q=d.qpos[7:]+p["lingwei"]+U(12, "q"), dq=d.qvel[6:]+U(12, "dq"),
                       gyro=d.sensordata[:3]+p["gpian"]+U(3, "gyro"), acc=d.sensordata[3:6]+p["apian"]+U(3, "acc"))
            u = np.array(pol.step(obs, VCMD if i >= n0 else 0.), float)
            assert u.shape == (12,) and np.isfinite(u).all(); buf.append((i+nd, u))
        while buf and buf[0][0] <= i: tgt = buf.pop(0)[1]
        dq = d.qvel[6:]; tau = kp*(tgt - d.qpos[7:] - p["lingwei"]) - kd*dq
        TR[i] = np.abs(tau)/go2.TAU; VR[i] = np.abs(dq)/go2.VEL
        lim = np.where(tau*dq > 0, go2.Y1, go2.Y2)*np.clip((go2.X2-np.abs(dq))/(go2.X2-go2.X1), 0, 1)   # 真电机给不出更多
        sat += (np.abs(tau) > lim).any(); d.ctrl[:] = np.clip(tau, -lim, lim)*p["dianji"]
        d.xfrc_applied[b, :3] = mass*PUSH/.1*np.array([np.cos(idir), np.sin(idir), 0]) if push and ip <= i < ip+50 else 0
        mujoco.mj_step(m, d)
        w = d.qpos[3:7]; X[i] = d.qpos[0], d.qpos[1], np.arctan2(2*(w[0]*w[3]+w[1]*w[2]), 1-2*(w[2]**2+w[3]**2))
        if d.ncon:
            c = d.contact.geom[:d.ncon]; fc = (c == fl).any(1); TOUCH[i] = (~np.isin(np.where(c[fc, 0] == fl, c[fc, 1], c[fc, 0]), feet)).any()
        LIM += ((d.qpos[7:] < go2.QLO) | (d.qpos[7:] > go2.QHI)).any()
        if hook: hook(m, d, i, pol)
        if TOUCH[i] and i >= n0 and not hook: N = i+1; break                 # 已经判负，不浪费时间
    r = judge(X[:N], TR[:N], VR[:N], TOUCH[:N], n0, round((T0+T1)/DT))
    r.update(seed=seed, mo=round(float(sat/N), 4), xianwei=int(LIM), push=push, p={k: (np.round(v, 4).tolist() if not isinstance(v, float) else round(v, 4)) for k, v in p.items()})
    return r

def judge(X, TR, VR, TOUCH, n0, Nfull):
    """只看记录下来的轨迹判分。X=[x,y,偏航]，TR/VR=指令力矩、转速占官方上限的比例。返回 ok、第一死因 si、各项数字。"""
    ev = []; first = lambda mask: int(np.argmax(mask)) if mask.any() else None
    x0, y0, a0 = X[min(n0, len(X)-1)]; dx, dy = X[:, 0]-x0, X[:, 1]-y0; f = dx*np.cos(a0)+dy*np.sin(a0); s = -dx*np.sin(a0)+dy*np.cos(a0)
    yaw = np.degrees(np.unwrap(X[:, 2])-np.unwrap(X[:, 2])[min(n0, len(X)-1)]); w = np.arange(len(X)) >= n0
    for name, mask in (("触地", w & TOUCH), ("超力矩", TR.max(1) > 1), ("超转速", VR.max(1) > 1), ("侧偏", w & (np.abs(s) > STD["side"])), ("偏航", w & (np.abs(yaw) > STD["yaw"]))):
        i = first(mask)
        if i is not None: ev.append((i, name))
    if len(X) == Nfull:
        if f[-1] < STD["fwd"][0]: ev.append((Nfull, "太短"))
        if f[-1] > STD["fwd"][1]: ev.append((Nfull, "太远"))
    ev.sort()
    return dict(ok=not ev and len(X) == Nfull, si=ev[0][1] if ev else "", all=[e[1] for e in ev], t=round(ev[0][0]*DT, 2) if ev else None,
        fwd=round(float(f[-1]), 3), side=round(float(s[w][np.abs(s[w]).argmax()]) if w.any() else 0, 3), yaw=round(float(yaw[w][np.abs(yaw[w]).argmax()]) if w.any() else 0, 2),
        ljg=int(TR.max(0).argmax()), ljt=round(float(TR.max(1).argmax()*DT), 3),        # 最大力矩比出在哪个关节（0～11）、哪一刻
        liju=round(float(TR.max()), 3), zhuansu=round(float(VR.max()), 3))

def load(f):
    sys.path.insert(0, os.path.dirname(os.path.abspath(f))); sp = importlib.util.spec_from_file_location("pol", f); mo = importlib.util.module_from_spec(sp); sp.loader.exec_module(mo); return mo.P
def lower(k, n):
    from scipy.stats import beta
    return 0. if k == 0 else float(beta.ppf(.05, k, n-k+1))          # 单侧 95% 下界（Clopper-Pearson），与其他几条线同口径
def _init(f, st=""):                                                  # --set 只给开发时扫数字用，冻结的版本不带
    global POL; POL = load(f)
    for kv in filter(None, st.split(",")): k, v = kv.split("="); assert hasattr(POL, k); setattr(POL, k, float(v))
def _one(a): return ju(POL, *a)
def tong(rs):
    from collections import Counter
    n = len(rs); k = sum(r["ok"] for r in rs); med = lambda x: np.percentile([r[x] if x == "fwd" else abs(r[x]) for r in rs], [5, 50] if x == "fwd" else [50, 95]).round(2).tolist()
    return f"{k}/{n} = {100*k/n:.1f}%，95% 下界 {100*lower(k, n):.2f}% | 第一死因 {dict(Counter(r['si'] for r in rs if not r['ok']).most_common())} | 前进[5分位,中位] {med('fwd')} | [中位,95分位] 侧偏 {med('side')} 偏航 {med('yaw')} 力矩比 {med('liju')} 转速比 {med('zhuansu')}"
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("f"); a.add_argument("--seed", type=int, default=1000000); a.add_argument("--n", type=int, default=100); a.add_argument("--j", type=int, default=2)
    a.add_argument("--push", action="store_true"); a.add_argument("--off", default=""); a.add_argument("--biaozhun", action="store_true"); a.add_argument("--out"); a.add_argument("--set", default=""); a = a.parse_args()
    off = tuple(filter(None, a.off.split(","))); assert all(o in R for o in off)
    with Pool(a.j, _init, (a.f, a.set)) as pool: rs = list(pool.imap(_one, [(s, a.push, off, a.biaozhun) for s in range(a.seed, a.seed+a.n)], chunksize=2))
    import hashlib; sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:12]
    head = f"{a.f} sha {sha(a.f)} 考场 {sha(__file__)} 种子 {a.seed}+{a.n} 推 {a.push} 关掉 {off} 标准工况 {a.biaozhun}" + (f" 改数 {a.set}" if a.set else "")
    if a.out:
        with open(a.out, "w") as w: w.write(json.dumps(dict(cmd=" ".join(sys.argv), head=head, tong=tong(rs)), ensure_ascii=False)+"\n"); [w.write(json.dumps(r, ensure_ascii=False)+"\n") for r in rs]
    print(head); print(tong(rs))
