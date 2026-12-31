"""官方仿真器的离线快速版：同一个 go2.xml、同样的时序，不走 DDS、不按真实时间，几秒一局。只用来试改法，正式成绩还是跑 jiekou/fang2.py。
时序照 fang2：物理每 dt 一步；传感器值是 mj_step 里步前算的，所以总旧一步；报文每 dt 发一次；指令每 2 毫秒到一次，到的那一刻用传感器值算力矩，顶到下一条；policy 每 4 毫秒算一次。各循环的相位每局随机。
python fang3.py 程序 局号 局数 进程数 步长 [阻尼 干摩擦]"""
import sys, os, numpy as np, mujoco, kao, kao2, go2
from multiprocessing import Pool
O = os.environ.get("HL_OTHERS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../third_party")); G_ = O+"/unitree_mujoco/unitree_robots/go2/"; X_ = np.array([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]); M = None; TK = 5e-4
def ziz(p, msg, iq):
    """官方报文里带 IMU 姿态，神经网络直接用它；我们的程序不用"""
    if hasattr(p, "g"): R = np.zeros(9); mujoco.mju_quat2Mat(R, msg[iq:iq+4]); p.g = -R.reshape(3, 3)[2]
def one(a):
    global M
    f, s, dt, zu, gm = a; P = kao.load(f)
    if M is None: M = mujoco.MjModel.from_xml_string('<mujoco><include file="go2.xml"/><worldbody><geom name="floor" size="0 0 .05" type="plane"/></worldbody></mujoco>', {"go2.xml": open(G_+"go2.xml", "rb").read(), **{"assets/"+x: open(G_+"assets/"+x, "rb").read() for x in os.listdir(G_+"assets")}})
    m = M; m.opt.timestep = dt; d = mujoco.MjData(m); kao2.DT = dt; g = np.random.default_rng(s); y = g.uniform(-np.pi, np.pi); mujoco.mj_resetData(m, d)
    if zu is not None: m.dof_damping[6:] = zu; m.dof_frictionloss[6:] = gm
    d.qpos[:7] = 0, 0, .14, np.cos(y/2), 0, 0, np.sin(y/2); d.qpos[7:] = np.clip(kao2.PA+g.uniform(-.15, .15, 12), go2.QLO+.02, go2.QHI-.02); b = m.body("base_link").id; fl = m.geom("floor").id; feet = [m.geom(k).id for k in ("FL", "FR", "RL", "RR")]
    ig, ia, iq = m.sensor("imu_gyro").adr[0], m.sensor("imu_acc").adr[0], m.sensor("imu_quat").adr[0]
    for _ in range(round(1/dt)): mujoco.mj_step(m, d)
    p = P(); kp, kd = np.zeros(12)+p.KP, np.zeros(12)+p.KD; u = None; n = round(dt/TK); r1, r2, r3 = g.integers(n), g.integers(4), g.integers(n); msg = None; A = [[] for _ in range(6)]; i0 = iz = None; k = 0; i = 0
    while True:
        if k % n == r3: msg = d.sensordata.copy()                                            # 报文
        if k % 4 == r2:                                                                      # 指令每 2 毫秒一条，每两条之间算一次 policy
            if (k//4) % 2 == 0 and msg is not None: t = k*TK; jt = ziz(p, msg, iq); u = np.array(p.step(dict(q=msg[:12][X_], dq=msg[12:24][X_], gyro=msg[ig:ig+3].copy(), acc=msg[ia:ia+3].copy(), age=0.), .5 if iz is None or t-iz < 10 else 0.), float); iz = t if iz is None and p.mo == "走" else iz
            if u is not None: q, dq = d.sensordata[:12][X_], d.sensordata[12:24][X_]; d.ctrl[X_] = -p.KDR*dq if p.ruan else kp*(u-q)-kd*dq
        if k % n == r1:
            c0 = d.ctrl[X_].copy(); mujoco.mj_step(m, d); R = d.xmat[b].reshape(3, 3); c = d.contact.geom[:d.ncon]; fc = (c == fl).any(1); o = np.where(c[fc, 0] == fl, c[fc, 1], c[fc, 0])
            for z, v in zip(A, ((d.qpos[0], d.qpos[1], np.arctan2(R[1, 0], R[0, 0]), d.qpos[2]), np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))), (abs(c0)/go2.TAU).max(), (abs(d.qvel[6:])/go2.VEL).max(), bool((~np.isin(o, feet)).any()), bool(p.ruan))): z.append(v)
            if i0 is None and p.mo == "走": i0 = i
            i += 1
            if i0 is None and i*dt > 8 or i0 is not None and i >= i0+round(13.5/dt)+1: break
        k += 1
    r = dict(seed=s, push=False, juan="", qi=None if i0 is None else round(i0*dt, 2), **kao2.judge(*map(np.array, A), i0)); return r
if __name__ == "__main__":
    f, s, n, j, dt = sys.argv[1], *map(int, sys.argv[2:5]), float(sys.argv[5]); zg = [float(x) for x in sys.argv[6:8]] or [None, None]
    with Pool(j) as p: r = p.map(one, [(f, x, dt, *zg) for x in range(s, s+n)], chunksize=1)
    print(os.path.basename(f), sys.argv[5:], kao2.tong(r), flush=True)
