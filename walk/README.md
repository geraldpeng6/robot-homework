# Go2 walking without a neural network

`zou4.py` makes a Unitree Go2 stand up from lying, walk at a commanded speed, stop, and go limp if it loses control. One file, NumPy only, no neural network, no training. Claude Opus 5.6 wrote and improved it in a loop: run a batch in simulation, look at why episodes fail, change one thing, run again. [HISTORY.md](HISTORY.md) shows the steps from 0 of 100, with scores before and after.

## Read this first

1. **Simulation only. It has never run on a real robot.** Nothing here shows that it will work on yours.
2. **The exam is our own.** `zou4.py` was developed against it. The neural networks we compare with had never seen it. A higher score here does not mean "better than a network".
3. **One of our own targets was missed.** With MuJoCo's default friction settings (feet creep even when standing) it passes 229 of 300; our target was 270. The usual failure: after stopping on a slight slope all four feet slide together, and we found no reliable way to see that with the sensors used.

## Try it

```bash
pip install -r requirements.txt      # tested with Python 3.12
./fetch.sh                           # robot models from their original repositories, fixed commits
python check.py                      # about a minute; compares a few episodes with recorded numbers
python run.py main zou4.py --n 100 --jobs 4
```

An episode takes a few seconds of CPU. No GPU.

## Results

Sensors: joint angles, joint speeds, gyro, accelerometer. No true position, velocity or attitude is given to the controller. Every episode draws new friction, mass, motor strength, delay, noise and so on; the ranges and pass rules are in [EXAM.md](EXAM.md).

| Test | `run.py` name | Passed |
|---|---|---|
| Lie, stand, walk 10 s, stop | `main` | **1000 / 1000** |
| Same, shoved once by 0.5 m/s | `push` | 491 / 500 |
| Toppled: goes limp in time, within torque limits | `topple` | 188 / 200 |
| Sensors die: lies down | `sensor_dead` | 198 / 200 |
| Sensors blink: must keep walking | `sensor_blink` | 200 / 200 |
| Feet creep (MuJoCo's default friction settings) | `slip` | **229 / 300, target was 270** |
| Unitree's own model, 2 ms and 5 ms steps | `official2`, `official5` | 100 / 100 each |

`zou4.py` was frozen first. Then another agent drew the seeds, and each test was run once. 1000 of 1000 means at least 99.70% with 95% confidence, on this exam. Every episode, failures included, is in [`results/`](results/README.md).

"Passed" also requires that no motor is ever asked for more than Unitree's published peak torque or speed.

Comparison with two public neural networks: [NETWORKS.md](NETWORKS.md).

## Files

| File | What |
|---|---|
| `zou4.py` | the controller, exactly as examined (comments in Chinese) |
| `zou4_en.py` | the same code with English comments; `check.py` verifies that the code is identical |
| `run.py` | runs any test, reports in English |
| `EXAM.md` | tests, pass rules, random ranges and where they come from |
| `MEASURE_FIRST.md` | **what to measure on a real Go2 before letting it walk** |
| `NETWORKS.md` | how to repeat the comparison with neural networks |
| `HISTORY.md`, `history/` | what each change did, with the old versions to run yourself |
| `results/` | every episode of the exams |
| `exam/` | the simulator side (comments in Chinese; everything needed to judge it is in `EXAM.md`) |
| `THIRD_PARTY.md` | what comes from others, and their licenses |

## Using the controller

```python
p = P()                       # one object per start
u = p.step(obs, v)            # every 4 ms (P.HZ = 250); v: forward speed in m/s, 0 = stop
```

- `obs["q"]`, `obs["dq"]`: 12 joints, front-left, front-right, rear-left, rear-right, each hip-roll, thigh, calf. **Unitree's SDK puts the right legs first**; `SDK_ORDER` in `exam/go2.py` is the mapping.
- `obs["gyro"]` rad/s, `obs["acc"]` m/s², body frame (x forward, y left, z up; `acc` reads +9.81 on z at rest). `obs["age"]`: age of this sensor frame in seconds.
- `u`: 12 joint targets for the motors' own PD loop with the fixed gains `P.KP = 60`, `P.KD = 2`.
- When `p.ruan` is true, switch the motors to Kp = 0, Kd = `P.KDR`. It stays that way until you create a new `P()`.
- Start lying down and still: the first two seconds measure the gyro bias.
- Only tested at 0.5 m/s, straight ahead, on nearly flat ground. No turning, stairs or rough ground.

There is no hardware interface in this folder: the one we wrote has never touched a robot. If you write one, go through `MEASURE_FIRST.md` first, with the robot hanging or on a safety line and an emergency stop in hand.

## License

MIT, see `LICENSE`. Third-party parts keep their own licenses, see `THIRD_PARTY.md`.
