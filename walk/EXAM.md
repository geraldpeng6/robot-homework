# The exam

## Tests

| `run.py` name | What happens | Passes if |
|---|---|---|
| `main` | starts lying down, decides itself when it stands steadily, walks 10 s at 0.5 m/s, gets 1.5 s to brake, stands 2 s | all rules below |
| `push` | `main` plus one shove while walking: 0.5 m/s of velocity in 0.1 s, random direction | all rules below |
| `topple` | twisted over until it tips past 60° | goes to damping within 0.1 s and stays there, torque within limits afterwards, ends up still |
| `sensor_dead` | sensors freeze while walking | the same, and it lies down without tipping past 45° |
| `sensor_blink` | sensors drop out 10 times for 4–12 ms | `main` rules; the safety must not trip |
| `slip` | `main` with MuJoCo's default friction settings (pyramidal cone, `impratio` 1), where feet creep below the friction limit | `main` rules |
| `official2`, `official5` | Unitree's own model from `unitree_mujoco`, 2 ms and 5 ms physics step (5 ms is its default) | `main` rules |
| `first`, `first_push` | the first exam, for the versions in `history/` that cannot get up: starts in a crouch, 2 s to stand, walks 10 s | the `main` rules that apply |

Rules for `main`:

- starts walking within 8 s; moves 4 to 6 m forward in the 10 s
- never more than 1 m sideways or 20° off its starting heading
- from the first step, nothing but the feet touches the ground
- after braking: moves at most 5 cm and turns at most 5° in 2 s
- never tilts past 45°; safety never trips
- **torque asked of any motor never above the published peak** (23.7 N·m hip and thigh, 45.43 N·m calf), joint speed never above 30.1 and 15.7 rad/s

"Walked" in the output means everything except the torque and speed limits. `body_contact` includes a calf brushing the ground: it is not necessarily a fall (see `max_tilt_deg`).

The `official` tests are an offline copy of the timing of Unitree's simulator (sensor values one step old, torque held until the next command), without its DDS messages. They have no noise, delay or random mass, so all episodes are nearly alike. A perfect score there means the controller also works with that model, not a success rate.

## What is randomised (uniform unless noted, drawn once per episode)

[L] = Go2 training configuration in unitree_rl_lab@4960b84. [W] = walk-these-ways@0e7236b, used on a real Go1. **"Our guess" means we found no published measurement.**

| Item | Range | Source |
|---|---|---|
| foot friction | 0.3 to 1.2 | [L] |
| added body mass | −1 to +3 kg | [L] |
| centre of mass shift | ±5 cm fore-aft and sideways, ±1 cm vertical | our guess; [W] uses ±10 cm |
| motor strength, per motor | 0.8 to 1.1 | [W] 0.9 to 1.1, lowered for low battery and heat |
| joint damping | 0.05 to 2 N·m·s/rad, log-uniform | Unitree's model says 0.1, menagerie says 2 |
| joint dry friction | 0 to 0.7 N·m | [W] |
| joint zero error, per joint | ±0.02 rad | our guess |
| command delay | 0 to 20 ms | our guess; [W] uses 15 ms |
| sensor noise level | 0 to 1 times: angle ±0.01 rad, speed ±1.5 rad/s, gyro ±0.2 rad/s, accelerometer ±0.5 m/s² | [L]; the accelerometer value is converted from its gravity-direction noise |
| gyro bias | ±0.02 rad/s | our guess |
| accelerometer bias | ±0.3 m/s² | our guess |
| ground slope | 0 to 2°, any direction | our choice |
| ground bumps | 0 to 1 cm, 10 cm grid | our choice |
| lying pose | ±0.15 rad per joint | our choice |
| heading | any | |

Motor model: torque drops with speed following Unitree's training code. That curve is published for one joint type only; for the calf we scaled it by the gear ratio.

## Notes

- The same seed gives the same episode to every controller, so results can be compared pair by pair.
- To judge a controller you have been tuning, use seeds you have never run. We used 900000–2800000 and 2900000–3300000 during development, and the seeds in `results/` for the exams.
- Lower bounds are one-sided 95% Clopper-Pearson.
- Results can differ slightly between CPUs and MuJoCo versions.

## Words in the raw code

State `p.mo`: 起 getting up, 站 standing, 走 walking, 收 stopping, 软 limp. The Chinese failure names are translated in `WHY` in `run.py`.
