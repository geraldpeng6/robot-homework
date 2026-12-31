"""Quick self-check, about a minute: python check.py
1. zou4.py is the frozen file. 2. zou4_en.py has the same code. 3. An empty controller fails. 4. A few episodes give the recorded numbers."""
import ast, hashlib, json, os, sys, tempfile
import run
H = run.H; J = int(os.environ.get("JOBS", 2)); F = H+"/zou4.py"; SHA = "5b45d134b80f85218161f65b754f5ffc9dbc1ddf83b71757e8754b20298bcad0"
def code(f):
    t = ast.parse(open(f, encoding="utf8").read())
    for n in ast.walk(t):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(n) is not None: n.body = n.body[1:]
    return ast.dump(t)
def show(n, ok): print("ok  " if ok else "FAIL", n); return ok
if __name__ == "__main__":
    good = [show("zou4.py is the frozen file", hashlib.sha256(open(F, "rb").read()).hexdigest() == SHA), show("zou4_en.py has the same code", code(F) == code(H+"/zou4_en.py"))]
    with tempfile.TemporaryDirectory() as d:
        f = d+"/idle.py"; open(f, "w").write("import numpy as np\nclass P:\n    HZ, KP, KD, KDR = 250, 60., 2, 1.; mo, ruan = '起', False\n    def step(s, o, v): return o['q']\n")
        good.append(show("a controller that does nothing fails", not any(x["passed"] for x in run.go("main", f, 5000000, 2, J))))
    now = {t: [[x["passed"], x.get("forward_m"), x.get("torque_ratio"), x.get("safety_delay_s")] for x in run.go(t, F, 5000000, 2, J)] for t in ("main", "push", "topple", "sensor_dead", "sensor_blink", "slip", "official2", "official5")}
    e = H+"/expected.json"
    if "--record" in sys.argv: json.dump(now, open(e, "w"), indent=1)
    old = json.load(open(e)); near = lambda a, b: a == b or None not in (a, b) and abs(a-b) < .02
    for t in now: good.append(show(f"{t}: {now[t]}", all(p[0] == q[0] and all(map(near, p[1:], q[1:])) for p, q in zip(now[t], old[t]))))
    print("Numbers may differ slightly on another CPU or MuJoCo version." if not all(good) else "all good"); sys.exit(not all(good))
