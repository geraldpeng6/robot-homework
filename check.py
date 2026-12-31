"""Run our five-task policies in Brian Muen's simulator.

    python check.py small              # 1,827-byte file, start angles up to ±37°
    python check.py robust --angle 180 # 2,880-byte file, any start angle
    python check.py robust --angle 180 --extra 5 -n 500 -j 8
    python check.py robust --arm .95,.95,.95   # white arms
    python check.py robust --table .8,.66,.48  # light wood table

The simulator is downloaded from https://github.com/brian-muen/2265 at a fixed commit (it has no licence, so it
is not copied here) and patches/brian-wider-range.patch is applied, which only widens the start positions.
Needs numpy, mujoco 4.2 and git. A random master seed is drawn unless you pass --seed.
"""
import argparse, hashlib, math, os, random, re, runpy, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
os.environ.setdefault('MUJOCO_GL', 'egl'); os.environ.setdefault('OMP_NUM_THREADS', '1')
HERE = Path(__file__).resolve().parent; SIM = HERE/'_sim/brian'; COMMIT = 'b1e4271737ced929d0bee74a064f362596ab4372'

def fetch():
    if SIM.exists(): return
    git = lambda *a: subprocess.run(['git', *a], check=True); tmp = HERE/f'_sim/brian.{os.getpid()}'
    git('clone', '-q', 'https://github.com/brian-muen/2265', str(tmp)); git('-C', str(tmp), 'checkout', '-q', COMMIT)
    git('-C', str(tmp), 'apply', '--unidiff-zero', str(HERE/'patches/brian-wider-range.patch')); tmp.rename(SIM)

def paint(rig, scene, table):
    if table and 'xml' not in CACHE:            # each worker process draws one table colour only
        CACHE['xml'] = rig.xml
        def xml(*a):
            old = CACHE['xml'](*a); new = re.sub(r'(<material name="table_mat"[^>]*rgba=")[^"]*', lambda m: m[1]+table.replace(',', ' ')+' 1', old)
            assert new != old; return new
        scene.xml = xml

def one(job):
    path, angle, extra, arm, table, row = job
    from benchmark import rig, scene
    paint(rig, scene, table)
    if arm: rig.ARM_COLORS.update(dict.fromkeys(rig.ARM_COLORS, arm.replace(',', ' ')+' 1'))
    scene.ANGLE, scene.EXTRA = angle, extra
    if path not in CACHE: CACHE[path] = runpy.run_path(path)['policy']
    try: r = scene.run(row, CACHE[path])
    except (ValueError, IndexError): r = dict(success=False, steps=0)   # the policy found nothing to aim at and stopped
    return row['task'], row['seed'], bool(r['success']), r['steps']*.002
CACHE = {}

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('who', help='robust, small, or a path to any policy file with the same interface')
    p.add_argument('-n', type=int, default=20, help='episodes per task'); p.add_argument('-j', type=int, default=2, help='processes')
    p.add_argument('--angle', type=float, default=None, help='largest start angle in degrees (default: the original 0.65 rad)')
    p.add_argument('--extra', type=float, default=0, help='extra start offset in mm'); p.add_argument('--seed', type=int, default=None)
    p.add_argument('--arm', default='', help='paint both arms this colour, as r,g,b from 0 to 1')
    p.add_argument('--table', default='', help='paint the table this colour, as r,g,b from 0 to 1')
    a = p.parse_args(); fetch(); sys.path.insert(0, str(SIM)); os.environ['PYTHONPATH'] = str(SIM)
    from benchmark.generate import generate
    f = str(HERE/'five'/(a.who+'.py')) if a.who in ('robust', 'small') else os.path.abspath(a.who)
    seed = a.seed if a.seed is not None else random.SystemRandom().getrandbits(63); raw = Path(f).read_bytes()
    print(f'{f}: {len(raw)} bytes, sha256 {hashlib.sha256(raw).hexdigest()[:16]}, master seed {seed}')
    angle = .65 if a.angle is None else math.radians(a.angle); rows = generate(seed, 0, a.n)['test']; T = {}
    with ProcessPoolExecutor(a.j) as pool:
        for t, s, ok, sec in pool.map(one, [(f, angle, a.extra, a.arm, a.table, r) for r in rows], chunksize=1):
            T.setdefault(t, []).append((ok, sec, s))
    for t, g in sorted(T.items()):
        print(f'{t:20s} {sum(x[0] for x in g)}/{len(g)}  mean {sum(x[1] for x in g)/len(g):.1f} s, longest {max(x[1] for x in g):.1f} s', *(f'failed seed {x[2]}' for x in g if not x[0]))
