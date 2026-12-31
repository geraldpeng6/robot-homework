"""第二份考场：从趴着起、站稳、走 10 秒、停住站 2 秒，一局考完。kao.py 不动，随机项、范围、电机模型都用它的。
python kao2.py 程序.py --seed 2000000 --n 100 --j 1 [--push] [--juan fan|duan|shan] [--out 文件]
policy 比 kao.py 多三样：P.mo（"起" "站" "走" "收" "软"），自己报走到哪一步；P.ruan 为真时电机转阻尼模式（Kp=0，Kd=P.KDR），只许保护用，进了不许出；
obs 多一个 age：最新一帧传感器数据是多少秒前的（真机由接口层看报文序号算）。指令 v：一开始就给 0.5（等于按了一次「走」），开走满 10 秒给 0。
卷：fan 走着推到翻，要转阻尼；duan 传感器一直断，要转阻尼趴下；shan 只断 4～12 毫秒一次共 10 次，不许误触发，其余照主卷判。"""
import sys, json, argparse, numpy as np, mujoco, go2, kao
from kao import DT, VCMD, STD, NOISE, PUSH
from multiprocessing import Pool
PA = np.tile([0, 1.36, -2.65], 4)   # 趴姿关节角：宇树 unitree_sdk2@be1afa8 go2_stand_example.cpp 的 _targetPos_1。官网写趴下时高 20 厘米（到背顶），与模型机身中心约 11 厘米对得上
T_QI, T_ZOU, T_SHA, T_TING = 8., 10., 1.5, 2.   # 最晚 8 秒内开走；走 10 秒；给 1.5 秒刹住；再站稳 2 秒
FAN = 60.; BAN = .1                   # 真倾斜过 60 度算翻；翻了或断了之后 0.1 秒内要转阻尼

def ju(P, seed, push=False, juan="", hook=None, da=()):
    if kao.M is None: kao.M = kao.build(); kao.BASE = {k: getattr(kao.M, k).copy() for k in ("body_mass","body_inertia","body_ipos","geom_friction","dof_damping","dof_frictionloss")}
    m = kao.M
    for k, v in kao.BASE.items(): getattr(m, k)[:] = v
    p, g = kao.draw(seed, da=da); b = m.body("base").id; k = 1+p["zhiliang"]/m.body_mass[b]; m.body_mass[b] *= k; m.body_inertia[b] *= k; m.body_ipos[b] += p["zhongxin"]
    feet = np.array([m.geom(n).id for n in ("FL", "FR", "RL", "RR")]); fl = m.geom("floor").id
    m.geom_friction[feet, 0] = m.geom_friction[fl, 0] = p["mocha"]; m.dof_damping[6:] = p["zuni"]; m.dof_frictionloss[6:] = p["ganmoca"]
    s = np.radians(p["podu"]); m.opt.gravity[:] = 9.81*np.array([np.sin(s)*np.cos(p["poxiang"]), np.sin(s)*np.sin(p["poxiang"]), -np.cos(s)])
    m.hfield_size[0, 2] = max(p["qifu"], 1e-5); m.hfield_data[:] = g.random(m.nhfielddata) if p["qifu"] else 0
    d = mujoco.MjData(m); q = np.clip(PA+p["kaiju"], go2.QLO+.02, go2.QHI-.02); y = p["chaoxiang"]
    d.qpos[:] = np.r_[0, 0, .14+p["qifu"], np.cos(y/2), 0, 0, np.sin(y/2), q]
    for _ in range(500): d.ctrl[:] = np.clip(-3*d.qvel[6:], -go2.Y2, go2.Y2); mujoco.mj_step(m, d)      # 电机只带阻尼，趴 1 秒落定
    pol = P(); every = 500//pol.HZ; assert 500 % pol.HZ == 0; kp0, kd0, kdr = np.zeros(12)+pol.KP, np.zeros(12)+pol.KD, np.zeros(12)+pol.KDR
    nd = round(p["yanchi"]/DT); z = p["zaosheng"]; U = lambda n, k: NOISE[k]*z*g.uniform(-1, 1, n); buf = []; tgt, soft = d.qpos[7:].copy(), True
    mass = m.body_mass.sum(); ip, idir = p["tui"]; rs = np.random.default_rng(seed+10**9); tb = rs.uniform(2, 8); gaps = np.sort(rs.uniform(0, 14, 10)); glen = rs.uniform(.004, .012, 10); sgn = rs.choice([-1, 1])
    X, TI, TR, VR, TO, SO, V = [], [], [], [], [], [], []; i0 = iend = None; last = None; age = 0.; i = 0; wrong = ""
    while True:
        t = i*DT; w = None if i0 is None else (i-i0)*DT                # w：开走后多少秒
        if i0 is None and t > T_QI: break
        if iend is not None and i >= iend: break
        if i % every == 0:
            cut = juan == "duan" and w is not None and w >= tb or juan == "shan" and ((t >= gaps) & (t < gaps+glen)).any()
            if last is None or not cut:
                last = dict(q=d.qpos[7:]+p["lingwei"]+U(12, "q"), dq=d.qvel[6:]+U(12, "dq"), gyro=d.sensordata[:3]+p["gpian"]+U(3, "gyro"), acc=d.sensordata[3:6]+p["apian"]+U(3, "acc")); age = 0.
            else: age += every*DT
            u = np.array(pol.step(dict({k: v.copy() for k, v in last.items()}, age=age), VCMD if w is None or w < T_ZOU else 0.), float); assert u.shape == (12,) and np.isfinite(u).all()
            buf.append((i+nd, u, bool(pol.ruan)))
            if i0 is None and pol.mo == "走": i0 = i; iend = i+round((T_ZOU+T_SHA+T_TING)/DT); w = 0.
        while buf and buf[0][0] <= i:
            _, tgt, sn = buf.pop(0)
            if soft and not sn and i0 is not None and any(SO[i0:]): wrong = "进了阻尼又出来"
            soft = sn
        kp, kd = (0*kp0, kdr) if soft else (kp0, kd0)
        dq = d.qvel[6:]; tau = kp*(tgt-d.qpos[7:]-p["lingwei"])-kd*dq; TR.append((np.abs(tau)/go2.TAU).max()); VR.append((np.abs(dq)/go2.VEL).max()); SO.append(soft)
        lim = np.where(tau*dq > 0, go2.Y1, go2.Y2)*np.clip((go2.X2-np.abs(dq))/(go2.X2-go2.X1), 0, 1); d.ctrl[:] = np.clip(tau, -lim, lim)*p["dianji"]
        R = d.xmat[b].reshape(3, 3); d.xfrc_applied[b] = 0
        if push and w is not None and ip <= w < ip+.1: d.xfrc_applied[b, :3] = mass*PUSH/.1*np.array([np.cos(idir), np.sin(idir), 0])
        if juan == "fan" and w is not None and tb <= w < tb+1 and R[2, 2] > np.cos(np.radians(FAN)): d.xfrc_applied[b, 3:] = R[:, 0]*sgn*60.   # 绕身体长轴使劲拧，直到翻过 60 度
        mujoco.mj_step(m, d); R = d.xmat[b].reshape(3, 3)
        X.append((d.qpos[0], d.qpos[1], np.arctan2(R[1, 0], R[0, 0]), d.qpos[2])); TI.append(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))); V.append(np.linalg.norm(d.qvel[:3]))
        c = d.contact.geom[:d.ncon]; f = (c == fl).any(1); o = np.where(c[f, 0] == fl, c[f, 1], c[f, 0]); TO.append(bool((~np.isin(o, feet)).any()))
        if hook: hook(m, d, i, pol)
        i += 1
    r = dict(seed=seed, push=push, juan=juan, qi=None if i0 is None else round(i0*DT, 2), p={k: (np.round(v, 4).tolist() if not isinstance(v, float) else round(v, 4)) for k, v in p.items()})
    A = [np.array(a) for a in (X, TI, TR, VR, TO, SO)]
    r.update(judge(*A, i0) if juan in ("", "shan") else baohu(*A, np.array(V), i0, tb, juan))
    if wrong: r["ok"] = False; r["all"] = r["all"]+[wrong]; r["si"] = r["si"] or wrong
    return r

def judge(X, TI, TR, VR, TO, SO, i0):
    """主卷判分，只看轨迹。wan = 没摔也走完：除了超力矩、超转速，其余都过。"""
    n = len(X); idx = np.arange(n); ev = []; r = dict(liju=round(float(TR.max()), 3), ljt=round(float(TR.argmax()*DT), 3), zhuansu=round(float(VR.max()), 3), waimax=round(float(TI.max()), 1))
    first = lambda q: ev.append((int(np.argmax(q[1])), q[0])) if q[1].any() else None
    first(("超力矩", TR > 1)); first(("超转速", VR > 1)); first(("侧翻", TI > 45)); first(("误触发保护", SO & (idx >= (i0 if i0 is not None else n))))
    if i0 is None: ev.append((n, "起不来")); r.update(fwd=0., side=0., yaw=0., ting=0.)
    else:
        a, b = i0, i0+round(T_ZOU/DT); h = i0+round((T_ZOU+T_SHA)/DT); x0, y0, a0 = X[a, :3]; dx, dy = X[:, 0]-x0, X[:, 1]-y0; f = dx*np.cos(a0)+dy*np.sin(a0); s = dy*np.cos(a0)-dx*np.sin(a0)
        yaw = np.unwrap(X[:, 2]); yaw = np.degrees(yaw-yaw[a]); w = idx >= a
        first(("触地", w & TO)); first(("侧偏", w & (np.abs(s) > STD["side"]))); first(("偏航", w & (np.abs(yaw) > STD["yaw"])))
        if f[b] < STD["fwd"][0]: ev.append((b, "太短"))
        if f[b] > STD["fwd"][1]: ev.append((b, "太远"))
        t = np.hypot(X[h:, 0]-X[h, 0], X[h:, 1]-X[h, 1]); ty = np.abs(yaw[h:]-yaw[h]); mv = (t > .05) | (ty > 5)              # 站住那 2 秒：挪动 ≤5 厘米、转动 ≤5 度
        if mv.any(): ev.append((h+int(mv.argmax()), "没停住"))
        r.update(fwd=round(float(f[b]), 3), side=round(float(np.abs(s[a:]).max()), 3), yaw=round(float(np.abs(yaw[a:]).max()), 2), ting=round(float(t.max()), 3))
    ev.sort(); al = [e[1] for e in ev]
    return dict(r, ok=not ev, wan=not set(al)-{"超力矩", "超转速"}, si=al[0] if al else "", t=round(ev[0][0]*DT, 2) if ev else None, all=al)

def baohu(X, TI, TR, VR, TO, SO, V, i0, tb, juan):
    """保护卷：该转阻尼的时刻起 0.1 秒内转、转了不出来、之后不超力矩、最后趴着不动（断传感器的还要不翻）。"""
    if i0 is None: return dict(ok=False, wan=False, si="起不来", all=["起不来"], chi=None)
    k = i0+round(tb/DT)
    if juan == "fan":
        q = TI > FAN
        if not q.any(): return dict(ok=False, wan=False, si="没推翻", all=["没推翻"], chi=None)
        k = int(q.argmax())
    al = []; on = np.flatnonzero(SO[i0:]) + i0; chi = round(float((on[0]-k)*DT), 3) if len(on) else None     # 负数 = 翻过 60 度之前就转了
    if chi is None or chi > BAN: al.append("转晚了" if chi is not None else "没转阻尼")
    if len(on):
        if not SO[on[0]:].all(): al.append("又出来了")
        if on[0] < i0+round(tb/DT): al.append("还没出事就转了")
        if (TR[on[0]+1:] > 1).any(): al.append("超力矩")
    if V[-250:].max() > .1: al.append("最后还在动")
    if juan == "duan" and (TI[k:] > 45).any(): al.append("侧翻")
    if juan == "duan" and X[-1, 3] > .2: al.append("没趴下")
    return dict(ok=not al, wan=not al, si=al[0] if al else "", all=al, chi=chi, za=round(float(V[on[0]:].max()), 2) if len(on) else None)

def tong(rs):
    from collections import Counter
    n = len(rs); k = sum(r["ok"] for r in rs); w = sum(r["wan"] for r in rs); s = f"主分 {k}/{n} = {100*k/n:.1f}%（下界 {100*kao.lower(k, n):.2f}%） | 没摔也走完 {w}/{n} | 第一死因 {dict(Counter(r['si'] for r in rs if not r['ok']).most_common())}"
    pc = lambda x, q=(50, 95): np.percentile([r[x] for r in rs if r.get(x) is not None] or [0], q).round(2).tolist()
    return s+(f" | 起身到开走 秒 {pc('qi')} 前进[5,50] {pc('fwd', (5, 50))} 侧偏 {pc('side')} 偏航 {pc('yaw')} 力矩比 {pc('liju')} 停后挪动 {pc('ting')}" if rs[0]["juan"] in ("", "shan") else f" | 转阻尼迟了 秒 [最早,中位,最晚] {pc('chi', (0, 50, 100))} 机身最大速度 {pc('za')}")
def _init(f): global POL; POL = kao.load(f)
def _one(a): return ju(POL, *a)
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("f"); a.add_argument("--seed", type=int, default=2000000); a.add_argument("--n", type=int, default=100); a.add_argument("--j", type=int, default=1); a.add_argument("--push", action="store_true"); a.add_argument("--juan", default="", choices=["", "fan", "duan", "shan"]); a.add_argument("--out"); a = a.parse_args()
    with Pool(a.j, _init, (a.f,)) as pool: rs = list(pool.imap(_one, [(s, a.push, a.juan) for s in range(a.seed, a.seed+a.n)], chunksize=2))
    import hashlib; sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:12]; head = f"{a.f} sha {sha(a.f)} 考场2 {sha(__file__)} 考场 {sha(kao.__file__)} 种子 {a.seed}+{a.n} 推 {a.push} 卷 {a.juan or '主'}"
    if a.out:
        with open(a.out, "w") as w: w.write(json.dumps(dict(cmd=" ".join(sys.argv), head=head, tong=tong(rs)), ensure_ascii=False)+"\n"); [w.write(json.dumps(r, ensure_ascii=False)+"\n") for r in rs]
    print(head); print(tong(rs))
