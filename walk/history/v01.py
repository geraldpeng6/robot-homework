"""v1：开环对角小跑。站好后，足端走固定轨迹，逆运动学换成关节角。不看任何传感器（只在开局读一次关节角）。"""
import numpy as np
from go2 import HIPY, L1, L2, L3
S = np.array([1, -1, 1, -1.])                                # 左 +1，右 -1
def ik(p):
    """足端相对髋座的位置 (4,3) -> 12 个关节角。"""
    x, y, z = p.T; y = y*S; r = np.sqrt(np.maximum(y*y+z*z-L1*L1, 1e-4))
    a = np.arctan2(y, -z) - np.arctan2(L1, r)                 # 侧摆（向外为正）
    d = np.clip((x*x+r*r-L2*L2-L3*L3)/(2*L2*L3), -1, 1); k = -np.arccos(d)
    t = np.arctan2(-x, r) - np.arctan2(L3*np.sin(k), L2+L3*np.cos(k))
    return np.c_[a*S, t, k].ravel()
class P:
    HZ, KP, KD = 250, 60., 3.
    H, T, DUTY, LIFT = .30, .5, .5, .06                       # 机身高、步态周期、着地占比、抬脚高
    OFF = np.array([0, .5, .5, 0])                            # 对角两腿同相
    def __init__(s): s.t = 0; s.q0 = None; s.ph = 0
    def step(s, o, v):
        if s.q0 is None: s.q0 = o["q"]
        s.t += 1/s.HZ; p = np.c_[np.zeros(4), S*L1, -np.full(4, s.H)]
        if v:
            s.ph += 1/s.HZ/s.T; f = (s.ph + s.OFF) % 1; st = f < s.DUTY; L = v*s.T*s.DUTY
            w = np.where(st, 0, (f-s.DUTY)/(1-s.DUTY)); g = min(s.ph, 1)                # 头一拍逐渐放大
            p[:, 0] = g*np.where(st, L*(.5-f/s.DUTY), -L/2*np.cos(np.pi*w)); p[:, 2] += g*s.LIFT*np.sin(np.pi*w)
        k = min(s.t/1.2, 1); k = k*k*(3-2*k)
        return s.q0 + k*(ik(p) - s.q0)
