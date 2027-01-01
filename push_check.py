"""Run our pushed-objects policies on the public 11M-ACT cases (4 tasks x clean/mild/strong x 80).

    python push_check.py pose            # reads object poses
    python push_check.py camera -n 10    # reads three 160x120 images and the joint angles

Two repositories are downloaded at fixed commits: github.com/rippuzzle/11M-ACT (scenes, pushes, pass test) and
github.com/koriyoshi2041/heuristic-learning-experiments (MIT, runs those cases on a CPU). Nothing in them is changed.
Here the camera policy sees MuJoCo's software render. Our published camera scores used the original CUDA renderer,
so single episodes can differ. Needs numpy, scipy, opencv-python-headless and mujoco 4.2.
"""
import argparse, json, os, runpy, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS', '1')
if sys.platform == 'linux': os.environ.setdefault('MUJOCO_GL', 'egl')   # MuJoCo refuses to start with egl elsewhere
HERE = Path(__file__).resolve().parent; SIM = HERE/'_sim'
REPOS = {'11mact': ('https://github.com/rippuzzle/11M-ACT', '8533bf30343477ed0408229fa8af19685395bbd8'),
         'shuai': ('https://github.com/koriyoshi2041/heuristic-learning-experiments', '1eee18e784b768a96a762386da5f245502f4fa72')}

def fetch():
    for name, (url, commit) in REPOS.items():
        d = SIM/name
        if d.exists(): continue
        tmp = SIM/f'{name}.{os.getpid()}'; subprocess.run(['git', 'clone', '-q', url, str(tmp)], check=True)
        subprocess.run(['git', '-C', str(tmp), 'checkout', '-q', commit], check=True); tmp.rename(d)

@lru_cache
def simulate():
    os.environ['ACT_ROOT'] = str(SIM/'11mact'); sys.path.insert(0, str(SIM/'shuai/five')); import simulate as s; return s

@lru_cache
def geometry(task): return simulate().sim.load(task)      # a separate fixed arm model for inverse kinematics

@lru_cache(2)
def renderer(m): import mujoco; return mujoco.Renderer(m, height=240, width=320)

def sensors(m, d):
    import cv2, numpy as np
    r = renderer(m); out = []
    for cam in ('Lwrist', 'head', 'Rwrist'):
        r.update_scene(d, camera=cam); out.append(cv2.resize(r.render(), (160, 120), interpolation=cv2.INTER_AREA))
    q = d.qpos[:16].reshape(2, 8); return np.array(out), np.c_[q[:, :6], q[:, 6:].sum(1)].astype('f4').ravel()

@lru_cache
def load(who):
    play = runpy.run_path(str(HERE/'push'/(who+'.py')))['play']
    return play if who == 'pose' else lambda t, m, d: play(t, geometry(t), partial(sensors, m, d))

def one(job):
    who, *case = job; r = simulate().test(tuple(case), load(who)); return *case, bool(r['success'])

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('who', choices=['pose', 'camera']); p.add_argument('-n', type=int, default=80, help='cases per cell, up to 80'); p.add_argument('-j', type=int, default=2, help='processes')
    a = p.parse_args(); fetch(); T = {}
    jobs = [(a.who, t, g, i) for t in ('jepa', 'cube', 'pen', 'airpods') for g in ('clean', 'mild', 'strong') for i in range(a.n)]
    with ProcessPoolExecutor(a.j) as pool:
        for t, g, i, ok in pool.map(one, jobs): T.setdefault((t, g), []).append(ok)
    for (t, g), v in T.items(): print(f'{t:8s} {g:6s} {sum(v)}/{len(v)}')
