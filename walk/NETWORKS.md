# Comparison with public neural networks

At the commits we checked, Unitree's own training repositories (unitree_rl_lab `4960b84`, unitree_rl_gym `276801e`, unitree_rl_mjlab `9a8e131`) contain no Go2 walking weights. We used the two Go2 networks in [rl_sar](https://github.com/fan-ziqi/rl_sar) at commit `376d42c9b128f963ab08579762d5a216a976ce39` (Apache-2.0): **himloco** and **robot_lab**. The weights are not included here.

## Repeat it

```bash
./fetch.sh --networks
pip install torch==2.7.1        # only for the conversion
python networks/convert.py third_party/rl_sar/policy/go2/himloco/himloco.pt networks/himloco.npz
python networks/convert.py third_party/rl_sar/policy/go2/robot_lab/policy.pt networks/robot_lab.npz
python networks/wang.py         # NumPy version against torch: differences of 2e-6 and 2e-5
for c in zou4.py networks/him.py networks/him_tuned.py networks/him_tuned2.py networks/lab_tuned.py networks/lab_tuned2.py; do
  python run.py main $c --seed 832435965 --n 300 --jobs 4
  python run.py push $c --seed 287266712 --n 300 --jobs 4
  python run.py official2 $c --seed 493949926 --n 100 --jobs 4
  python run.py official5 $c --seed 493949926 --n 100 --jobs 4
done
```

## What we got

The same 300 episodes for everyone, `main` and `push`. Seeds were drawn after `zou4.py` was frozen. Every episode is in `results/exam4/`.

| Controller | `main`: walked | passed | walked, brushes allowed | tipped over | `push`: walked | passed | walked, brushes allowed | tipped over |
|---|---|---|---|---|---|---|---|---|
| zou4 | 300 | 300 | 300 | 0 | 298 | 294 | 298 | 0 |
| himloco, not tuned (same command) | 179 | 143 | 201 | 0 | 163 | 116 | 189 | 0 |
| himloco, tuned outer loop | 241 | 172 | 274 | 1 | 221 | 146 | 264 | 0 |
| himloco, tuned, 2 s bias | 238 | 166 | 272 | 1 | 226 | 152 | 271 | 1 |
| robot_lab, tuned outer loop | 190 | 148 | 202 | 12 | 188 | 149 | 197 | 13 |
| robot_lab, tuned, 2 s bias | 192 | 154 | 209 | 10 | 193 | 155 | 203 | 9 |

- **walked**: all rules except the torque and speed limits. **passed**: all rules. **Brushes allowed**: as "walked", but touching the ground with something other than a foot is forgiven too.
- *Tuned outer loop*: speed command ×1.1 because the networks walk slower than told, stiffer heading correction, heading correction kept on after the stop. Chosen on other seeds. The networks themselves are untouched.
- *2 s bias*: `zou4.py` measures the gyro bias for 2 s while lying down, the first network setup for 1 s. The networks were run both ways; both are listed.
- The rows without tuning were added after the exam, on the same seeds.

On Unitree's model (`official2` / `official5`, 100 episodes each):

| Controller | walked | passed |
|---|---|---|
| zou4 | 100 / 100 | 100 / 100 |
| himloco, not tuned | 100 / 100 | 100 / 100 |
| himloco, tuned | 100 / 100 | 100 / 100 |
| robot_lab, tuned | 100 / 99 | 0 / 0 (joint speed) |

## How to read it

- **This is our home ground.** `zou4.py` was developed on this exam; the networks had never seen it. On Unitree's model it is level with himloco.
- **himloco rarely falls.** Most of its broken "only feet touch the ground" rules are brushes: forgiving them lifts tuned himloco from 241 to 274 of 300 in `main`. It tipped over once.
- It loses most points on the torque limit. We do not know whether its training punished asking for more than peak torque. Added mass makes it worse: of the 100 lightest episodes tuned himloco passed 75, of the 100 heaviest 38.
- We got the wiring wrong three times, each time to the networks' disadvantage: emulating other gains during stand-up, measuring gyro bias while the network was slowly turning, and dropping heading control after the stop. The numbers above are from after the fixes. If you find a fourth, they are wrong again.
- A useful check: switch all randomness off. If a published network still fails, suspect your wiring first.
- robot_lab's individual episodes differ between computers (distance changes by tens of centimetres), so expect its counts to move a little.
