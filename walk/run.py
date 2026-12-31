"""Run an exam and report in English.
  python run.py TEST CONTROLLER.py [--seed 5000000] [--n 100] [--jobs 4] [--out file.jsonl]
TEST: main push topple sensor_dead sensor_blink slip official2 official5, and first, first_push for the versions in history/ that cannot get up from lying   (see EXAM.md)
CONTROLLER: zou4.py, or networks/him.py etc. after NETWORKS.md. Same seed = same episode for every controller."""
import sys, os, json, argparse; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H+"/exam")
import numpy as np, kao, kao2
from collections import Counter
from multiprocessing import Pool
WHY = {"触地": "body_contact", "超力矩": "torque_limit", "超转速": "speed_limit", "侧翻": "tipped_over", "误触发保护": "false_safety_trip", "起不来": "never_started", "侧偏": "sideways", "偏航": "yaw", "太短": "too_short", "太远": "too_far",
       "没停住": "did_not_stay_stopped", "没推翻": "was_not_toppled", "转晚了": "safety_too_late", "没转阻尼": "no_safety", "又出来了": "left_damping", "进了阻尼又出来": "left_damping", "还没出事就转了": "safety_too_early", "最后还在动": "still_moving", "没趴下": "not_down"}
KEY = dict(seed="seed", qi="start_time_s", fwd="forward_m", side="max_sideways_m", yaw="max_yaw_deg", ting="moved_after_stop_m", liju="torque_ratio", zhuansu="speed_ratio", waimax="max_tilt_deg", chi="safety_delay_s", ok="passed", wan="walked")
JUAN = dict(main="", push="", topple="fan", sensor_dead="duan", sensor_blink="shan")
def init(f, t):
    global POL
    if t == "slip": import kao3; kao3._init(f, "moren")
    POL = kao.load(f)
def one(a):
    f, t, s = a
    if t[:8] == "official": import fang3; r = fang3.one((f, s, int(t[8:])/1000, None, None))
    elif t[:5] == "first": r = kao.ju(POL, s, push=t == "first_push"); r["wan"] = not set(r["all"])-{"超力矩", "超转速"}
    else: r = kao2.ju(POL, s, push=t == "push", juan=JUAN.get(t, ""))
    return dict({KEY[k]: v for k, v in r.items() if k in KEY}, reasons=[WHY[x] for x in r["all"]])
def go(t, f, seed, n, jobs):
    with Pool(jobs, init, (f, t)) as p: return p.map(one, [(f, t, s) for s in range(seed, seed+n)], chunksize=1)
if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("test", choices=[*JUAN, "first", "first_push", "slip", "official2", "official5"]); a.add_argument("controller")
    a.add_argument("--seed", type=int, default=5000000); a.add_argument("--n", type=int, default=100); a.add_argument("--jobs", type=int, default=4); a.add_argument("--out"); a = a.parse_args()
    r = go(a.test, os.path.abspath(a.controller), a.seed, a.n, a.jobs); k = sum(x["passed"] for x in r); w = sum(x["walked"] for x in r); lo = lambda k: f"{100*kao.lower(k, a.n):.1f}%"
    print(f"{a.test}  {os.path.basename(a.controller)}  seeds {a.seed}..{a.seed+a.n-1}\n  passed {k}/{a.n} (95% lower bound {lo(k)})" + ("" if a.test in ("topple", "sensor_dead") else f"\n  walked, ignoring torque and speed limits {w}/{a.n} (95% lower bound {lo(w)})"))
    print("  reasons in failed episodes:", dict(Counter(y for x in r for y in x["reasons"]).most_common()) or "none")
    for q in ("forward_m", "max_sideways_m", "max_yaw_deg", "torque_ratio", "speed_ratio"):
        v = [x[q] for x in r if q in x]
        if v: print(f"  {q}: median {np.median(v):.2f}, 95th percentile {np.percentile(v, 95):.2f}")
    if a.out: open(a.out, "w").writelines(json.dumps(x)+"\n" for x in r)
