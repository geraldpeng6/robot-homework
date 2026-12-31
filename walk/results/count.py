"""Counts every file in this folder: python results/count.py"""
import glob, json, os
H = os.path.dirname(os.path.abspath(__file__)); SOFT = {"body_contact", "torque_limit", "speed_limit"}
print(f"{'file':28} episodes  first seed  passed  walked  walked, brushes allowed  tipped over  sideways: 99%, max (m)")
for f in sorted(glob.glob(H+"/*/*.jsonl")):
    r = [json.loads(l) for l in open(f)]; w = "walked" in r[0]; s = sorted(x["max_sideways_m"] for x in r) if w else []
    print(f"{os.path.relpath(f, H)[:-6]:28} {len(r):8}  {r[0]['seed']:10}  {sum(x['passed'] for x in r):6}  " + (f"{sum(x['walked'] for x in r):6}  {sum(not set(x['reasons'])-SOFT for x in r):23}  " if w else f"{'-':>6}  {'-':>23}  ") + f"{sum('tipped_over' in x['reasons'] for x in r):11}  " + (f"{s[int(.99*len(s))]:.3f}, {s[-1]:.3f}" if w else "-"))
