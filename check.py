"""Run our five-task policies in Brian Muen's simulator.

    python check.py small              # 1,827-byte file, start angles up to ±37°
    python check.py robust --angle 180 # 2,974-byte file, any start angle
    python check.py robust --angle 180 --extra 5 -n 500 -j 8
    python check.py robust --arm .95,.95,.95   # white arms
    python check.py robust --table .8,.66,.48  # light wood table
    python check.py robust --angle 180 --looks all             # random table, walls, arms and lamp in every episode
    python check.py robust --plan results/looks/all.plan -j 8  # replay a recorded exam

The simulator is downloaded from https://github.com/brian-muen/2265 at a fixed commit (it has no licence, so it
is not copied here) and patches/brian-wider-range.patch is applied, which only widens the start positions.
Needs numpy, mujoco 4.2 and git. A random master seed is drawn unless you pass --seed.
"""
import argparse, hashlib, json, math, os, random, re, runpy, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS', '1')
if sys.platform == 'linux': os.environ.setdefault('MUJOCO_GL', 'egl')   # MuJoCo refuses to start with egl elsewhere
HERE = Path(__file__).resolve().parent; SIM = HERE/'_sim/brian'; COMMIT = 'b1e4271737ced929d0bee74a064f362596ab4372'

def fetch():
    if SIM.exists(): return
    git = lambda *a: subprocess.run(['git', *a], check=True); tmp = HERE/f'_sim/brian.{os.getpid()}'
    git('clone', '-q', 'https://github.com/brian-muen/2265', str(tmp)); git('-C', str(tmp), 'checkout', '-q', COMMIT)
    git('-C', str(tmp), 'apply', '--unidiff-zero', str(HERE/'patches/brian-wider-range.patch')); tmp.rename(SIM)

# Colours that a table must differ from, by at least 0.15 in one channel, or the object cannot be seen on it.
LETTERS = [(.18,.45,.88), (.20,.72,.36), (.86,.13,.17), (.95,.80,.15)]
OBJECTS = dict(jepa=LETTERS, jepa_perturbation=LETTERS+[(.86,.64,.52), (.20,.42,.50)], cube_turn=[(.98,.83,.05)],
    marker_insertion=[(.06,.065,.075), (.86,.07,.11), (.96,.96,.95), (.45,.72,.58)],
    airpods_insertion=[(.97,.97,.98), (.90,.91,.93), (.33,.33,.35), (.10,.10,.12)])
def look(task, kind, rng):
    """Random table colour; with kind 'all' also random walls, arms and lamp brightness."""
    colour = lambda lo, hi, n: [round(rng.uniform(lo, hi), n) for _ in range(3)]
    while True:
        t = colour(.05, .95, 3)
        if min(max(abs(a-b) for a, b in zip(c, t)) for c in OBJECTS[task]) >= .15: break
    return dict(t=t) if kind == 'table' else dict(t=t, arm=colour(0, 1, 2), m=round(rng.uniform(.5, 1.4), 2), q=colour(.05, .95, 2))

def paint(w):
    """Apply one look: t table, q walls, arm both arms, m lamp brightness."""
    from benchmark import rig, scene
    import mujoco as mj
    if 'xml' not in CACHE: CACHE.update(xml=rig.xml, arms=dict(rig.ARM_COLORS), render=mj.Renderer.render)
    text = lambda c: ' '.join(f'{x:g}' for x in c)+' 1'
    def xml(*a):
        s = CACHE['xml'](*a)
        if w.get('t'): s, n = re.subn(r'(<material name="table_mat"[^>]*rgba=")[^"]*', lambda k: k[1]+text(w['t']), s); assert n == 1
        if w.get('q'): assert s.count('.50 .52 .49 1') == 3; s = s.replace('.50 .52 .49 1', text(w['q']))
        return s
    def render(self, *a, **k):
        if w.get('m', 1) != 1:
            for l in list(self.scene.lights)[:2]: l.ambient[:] = l.ambient*w['m']; l.diffuse[:] = l.diffuse*w['m']
        return CACHE['render'](self, *a, **k)
    scene.xml = xml; mj.Renderer.render = render; scene._MODEL_CACHE.clear()
    rig.ARM_COLORS.update(dict.fromkeys(CACHE['arms'], text(w['arm'])) if w.get('arm') else CACHE['arms'])

def one(job):
    path, row, w = job
    from benchmark import scene
    paint(w); scene.ANGLE, scene.EXTRA = w['angle'], w['extra']
    if path not in CACHE: CACHE[path] = runpy.run_path(path)['policy']
    try: r = scene.run(row, CACHE[path])
    except (ValueError, IndexError, TypeError): r = dict(success=False, steps=0)   # it found nothing to aim at and stopped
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
    p.add_argument('--looks', choices=('table', 'all'), help='draw a new look for every episode'); p.add_argument('--plan', help='replay the cases of a recorded plan')
    a = p.parse_args(); fetch(); sys.path.insert(0, str(SIM)); os.environ['PYTHONPATH'] = str(SIM)
    from benchmark.generate import generate
    f = str(HERE/'five'/(a.who+'.py')) if a.who in ('robust', 'small') else os.path.abspath(a.who)
    seed = a.seed if a.seed is not None else random.SystemRandom().getrandbits(63); raw = Path(f).read_bytes()
    print(f'{f}: {len(raw)} bytes, sha256 {hashlib.sha256(raw).hexdigest()[:16]}, master seed {seed}')
    angle = .65 if a.angle is None else math.radians(a.angle); T = {}; rgb = lambda c: [float(x) for x in c.split(',')] if c else None
    if a.plan: jobs = [(f, r, w) for r, w in json.load(open(a.plan))['rows']]
    else:
        rng = random.Random(seed ^ 0xC0104)
        jobs = [(f, r, dict(angle=angle, extra=a.extra, **(look(r['task'], a.looks, rng) if a.looks else dict(t=rgb(a.table), arm=rgb(a.arm))))) for r in generate(seed, 0, a.n)['test']]
    with ProcessPoolExecutor(a.j) as pool:
        for t, s, ok, sec in pool.map(one, jobs, chunksize=1): T.setdefault(t, []).append((ok, sec, s))
    for t, g in sorted(T.items()):
        print(f'{t:20s} {sum(x[0] for x in g)}/{len(g)}  mean {sum(x[1] for x in g)/len(g):.1f} s, longest {max(x[1] for x in g):.1f} s', *(f'failed seed {x[2]}' for x in g if not x[0]))
