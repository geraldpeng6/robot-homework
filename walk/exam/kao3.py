"""换物理：kao2 的全部随机项、噪声、延迟、判分照旧，只换机器人模型和物理参数，看 zou2.py 掉多少分。同一批局号，和 kao2 配对。
python kao3.py 程序 局号 局数 进程数 输出前缀 变体…
变体：yuan 原考场；guan 宇树官方 unitree_mujoco 的 go2.xml（接触参数不同），电机没有转速-力矩曲线，只截到峰值；
      jifen 换积分器 implicitfast；ying 接触变硬；ruan 接触变软；zhui 摩擦锥换成金字塔形；hua 摩擦变软（impratio 100 → 1，踩着地也会慢慢蠕动打滑，MuJoCo 的默认值）；moren 锥和 impratio 都用 MuJoCo 默认；bu1 物理步长 2 → 1 毫秒，xi 步长 0.5 毫秒（policy 频率和力矩更新节拍不变）；
      bao4/bao6 力矩算一次顶 4/6 毫秒（官方报文桥那种毛病），物理步长 0.5 毫秒；kuai 电机自己每 0.5 毫秒重算一次力矩；
      jiu2/jiu4/jiu6 电机算力矩用的角度、转速旧 2/4/6 毫秒，再顶 2/4/6 毫秒（官方报文桥就是这样，步长 5 毫秒时旧 5 顶 5）"""
import sys, os, json, numpy as np, mujoco, kao, kao2, go2
from multiprocessing import Pool
GUAN = os.path.join(os.environ.get("HL_OTHERS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../third_party")), "unitree_mujoco/unitree_robots/go2/go2.xml"); B0 = kao.build; XML = go2.XML
def build(bian):
    go2.XML = GUAN if bian.startswith("guan") else XML
    if bian.startswith("guan"):
        s = mujoco.MjSpec.from_file(go2.XML); s.body("base_link").name = "base"
        for x in list(s.sensors): s.delete(x)
        for a, j in zip(list(s.actuators), [f"{l}_{k}_joint" for l in ("FL", "FR", "RL", "RR") for k in ("hip", "thigh", "calf")]): a.target = j; a.ctrlrange = [-45.43, 45.43] if "calf" in j else [-23.7, 23.7]   # 官方电机是右前在先，换成我们的顺序
        f = mujoco.MjSpec.from_file; mujoco.MjSpec.from_file = staticmethod(lambda _: s)
        try: m = B0()
        finally: mujoco.MjSpec.from_file = f
        go2.Y1 = go2.Y2 = go2.TAU; go2.X1, go2.X2 = np.full(12, 1e6), np.full(12, 2e6)
    else: m = B0()
    if bian == "jifen": m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    if bian == "zhui": m.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL; m.opt.impratio = 100
    if bian in ("hua", "moren"): m.opt.impratio = 1
    if bian == "moren": m.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    feet = [m.geom(k).id for k in ("FL", "FR", "RL", "RR")]
    if bian == "ying": m.geom_solimp[feet, :3] = .9, .95, .001; m.geom_solref[feet, 0] = .01
    if bian == "ruan": m.geom_solref[feet, 0] = .04
    m.opt.timestep = kao.DT/K.get(bian, 1); return m
K = dict(bu1=2, xi=4, bao4=4, bao6=4, kuai=4, jiu2=4, jiu4=4, jiu6=4)
class Mj:                                                       # 只替 kao2 里的 mj_step：一拍走 k 个小步
    def __init__(s, k, bian=""): s.k = k; s.h = dict(bao4=2, bao6=3).get(bian, 1); s.kuai = bian == "kuai"; s.c = 0; s.jiu = dict(jiu2=1, jiu4=2, jiu6=3).get(bian, 0); s.H = []
    def __getattr__(s, n): return getattr(mujoco, n)
    def mj_step(s, m, d):
        if s.h > 1:
            if d.time < .0021: s.c = 0
            if s.c % s.h == 0: s.u = d.ctrl.copy()
            s.c += 1; d.ctrl[:] = s.u
        L = sys._getframe(1).f_locals
        if s.jiu and "tau" in L:                                # 电机算力矩用 jiu 拍（每拍 2 毫秒）前的角度和转速，算一次顶 jiu 拍；判分看电机真正要的力矩
            if not L["TR"][1:]: s.c = 0; s.H = []
            s.H.append((d.qpos[7:].copy(), d.qvel[6:].copy())); s.H = s.H[-s.jiu-1:]
            if s.c % s.jiu == 0: s.u = L["kp"]*(L["tgt"]-s.H[0][0]-L["p"]["lingwei"])-L["kd"]*s.H[0][1]
            s.c += 1; dq = d.qvel[6:]; L["TR"][-1] = (np.abs(s.u)/go2.TAU).max(); lim = np.where(s.u*dq > 0, go2.Y1, go2.Y2)*np.clip((go2.X2-np.abs(dq))/(go2.X2-go2.X1), 0, 1); d.ctrl[:] = np.clip(s.u, -lim, lim)*L["p"]["dianji"]
        if not s.kuai or "tau" not in L: return mujoco.mj_step(m, d, s.k)
        for _ in range(s.k):                                    # 读 kao2 那一拍的目标角和增益，按最新的关节角、转速重算，式子和 kao2 一样
            dq = d.qvel[6:]; tau = L["kp"]*(L["tgt"]-d.qpos[7:]-L["p"]["lingwei"])-L["kd"]*dq; lim = np.where(tau*dq > 0, go2.Y1, go2.Y2)*np.clip((go2.X2-np.abs(dq))/(go2.X2-go2.X1), 0, 1)
            d.ctrl[:] = np.clip(tau, -lim, lim)*L["p"]["dianji"]; mujoco.mj_step(m, d)
def _init(f, bian):
    kao2.mujoco = Mj(K.get(bian, 1), bian)
    kao._init(f); kao.build = lambda: build(bian); kao.M = None
def go(s): return kao2.ju(kao.POL, s)
if __name__ == "__main__":
    f, s0, n, j, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]; Y = None; print("mujoco", mujoco.__version__)
    for b in sys.argv[6:]:
        with Pool(j, _init, (f, b)) as p: r = p.map(go, range(s0, s0+n), chunksize=4)
        with open(f"{out}-{b}.jsonl", "w") as w: w.write(json.dumps(dict(head=f"{f} {b} mujoco {mujoco.__version__}"), ensure_ascii=False)+"\n"); [w.write(json.dumps(x, ensure_ascii=False)+"\n") for x in r]
        print(f"{b:6}", kao2.tong(r), flush=True); Y = Y or r
        if r is not Y: print("       和第一个变体配对：它过这里败", sum(a["ok"] and not c["ok"] for a, c in zip(Y, r)), "，反过来", sum(c["ok"] and not a["ok"] for a, c in zip(Y, r)), flush=True)
