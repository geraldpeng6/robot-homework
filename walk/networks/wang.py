"""Public Go2 walking networks behind the same interface as zou4.py, so they can take the same exam. Weights are from rl_sar@376d42c (Apache-2.0), policy/go2/; convert.py converts them to npz unchanged, no training.
Inputs follow rl_sar's rl_sdk.cpp, fsm_go2.hpp and the two config.yaml: 50 Hz; angular velocity x.25, gravity direction, command, joint offsets, joint speeds x.05, last action. himloco is rl_sar's default for Go2 and sees 6 frames of history (newest first, zeros at the start).
On a real robot the attitude comes from the IMU. Our exam only gives gyro and accelerometer, so attitude is estimated the same way as in zou4.py (if s.g is set, the given attitude is used instead)."""
import os, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); G = 9.81
C = dict(himloco=dict(kp=40., kd=1., cs=np.array([2, 2, .25]), q0=np.array([.1, .8, -1.5, -.1, .8, -1.5, .1, 1, -1.5, -.1, 1, -1.5]), nh=6, xu="cgr", map=np.arange(12)),        # joint order FL FR RL RR, same as ours
         robot_lab=dict(kp=20., kd=.5, cs=np.ones(3), q0=np.tile([0, .8, -1.5], 4), nh=1, xu="grc", map=np.array([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8])))                         # joint order FR FL RR RL
SC = np.tile([.125, .25, .25], 4)
elu = lambda x: np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
def mlp(w, n, x, L):
    for i in L: x = w[f"{n}.{i}.weight"]@x+w[f"{n}.{i}.bias"]; x = elu(x) if i != L[-1] else x
    return x
class Wang:
    def __init__(s, n): s.w = dict(np.load(f"{H}/{n}.npz")); s.him = n == "himloco"
    def __call__(s, h):
        if not s.him: return mlp(s.w, "actor", h, (0, 2, 4, 6))
        e = mlp(s.w, "estimator", h, (0, 2, 4)); z = e[3:]; return mlp(s.w, "actor", np.r_[h[:45], e[:3], z/max(np.linalg.norm(z), 1e-12)], (0, 2, 4, 6))
PRE = np.tile([0, 1.36, -2.65], 4)                                     # first stage of rl_sar's stand-up: fold into the lying pose for 1 s, then 2 s up to stance
def zuo(n, hang=True, bei=1., hk=.5, ting=False, pa=1):                                    # pa: seconds of lying still to measure gyro bias. bei: command multiplier. The network walks slower than commanded
    c = C[n]; M_ = c["map"]; net = Wang(n)
    class P:
        HZ, KP, KD, KDR = 250, c["kp"], c["kd"], np.tile([.79, .79, 2.9], 4)
        def __init__(s): s.i = 0; s.t = 0.; s.mo, s.ruan = "起", False; s.rp = np.zeros(2); s.bias = np.zeros(3); s.nb = 0; s.yaw = 0.; s.a = np.zeros(12); s.h = np.zeros((c["nh"], 45)); s.qs = None; s.u = None; s.g = None; s.zhan = None; s.zou = False
        def gu(s, o):                                                 # attitude: same as zou4.py, gyro integration + slow accelerometer correction
            dt = 1/s.HZ; s.t += dt; gy = o["gyro"]-s.bias; ac = o["acc"]
            s.rp = s.rp + gy[:2]*dt; s.rp += min(1, max(1/s.t, 1/1.5)*dt)*(np.array([ac[1], -ac[0]])/G-s.rp); return gy
        def wang(s, o, gy, v):
            if s.i % 5 == 0:
                cm = np.array([v*bei, 0, np.clip(-hk*s.yaw, -1, 1) if hang and (v or ting and s.mo == "站") else 0.])    # ting: keep heading control on after the stop; hk: yaw-rate command per rad of heading error (.5 in training, legged_gym's heading_command); hang=False: always 0
                r, p = s.rp; g = s.g if s.g is not None else np.array([np.sin(p), -np.sin(r)*np.cos(p), -np.cos(r)*np.cos(p)]); q = o["q"][M_]; b = dict(c=cm*c["cs"], g=gy*.25, r=g)
                x = np.clip(np.r_[b[c["xu"][0]], b[c["xu"][1]], b[c["xu"][2]], q-c["q0"], o["dq"][M_]*.05, s.a], -100, 100); s.h = np.r_[x[None], s.h[:-1]]; s.a = np.clip(net(s.h.ravel()), -100, 100)
                u = np.zeros(12); u[M_] = s.a*SC+c["q0"]; s.u = u
            s.i += 1; return s.u
        def step(s, o, v):
            gy = s.gu(o); q = o["q"]; s.qs = q if s.qs is None else s.qs; Q0 = np.zeros(12); Q0[M_] = c["q0"]
            if "age" not in o:                                        # kao.py: starts in a crouch, straight to the network, command 0 for 2 s
                if v and not s.zou: s.zou = True; s.yaw = 0.; s.bias = s.sb/max(s.nb, 1) if s.nb else s.bias
                if not v and s.t > 1: s.sb = getattr(s, "sb", 0)+o["gyro"]; s.nb += 1
                s.yaw += gy[2]/s.HZ; return s.wang(o, gy, v)
            if s.mo == "起":
                if s.t <= pa:                                         # measure gyro bias while still lying down, as zou4 does. Measuring while the network stands is wrong: it turns slowly and that turn is taken for bias
                    if s.t > .2: s.sb = getattr(s, "sb", 0)+o["gyro"]; s.nb += 1
                    return s.qs
                if s.nb and not s.bias.any(): s.bias = s.sb/s.nb; gy = o["gyro"]-s.bias
                if s.t <= pa+3:
                    qd = s.qs+(PRE-s.qs)*(s.t-pa) if s.t < pa+1 else PRE+(Q0-PRE)*(s.t-pa-1)/2
                    return qd                                         # stand up with the network's own Kp, Kd. (rl_sar uses 60/5 here; emulating those through the target angles self-excites once there is delay)
                if s.t > pa+4.5: s.mo = "走"; s.yaw = 0.                     # hand over to the network with command 0, stand 1.5 s, then walk
                return s.wang(o, gy, 0.)
            if not v: s.mo = "站"
            s.yaw += gy[2]/s.HZ; return s.wang(o, gy, v)
    return P
if __name__ == "__main__":
    for n in C: w = Wang(n); print(n, "largest difference from torch", max(abs(w(x)-y).max() for x, y in zip(w.w["_x"], w.w["_y"])))
