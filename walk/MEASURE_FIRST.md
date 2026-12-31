# Measure this on a real Go2 before it walks

**These are plans. None of them has been tried on a real robot.** Do them in order; 1 to 4 need no walking, only a robot that hangs or lies still. If a measured value lies outside the exam's range, widen the range in `exam/kao.py`, run the exam again, and only then go to the floor.

Simulation numbers marked † come from earlier versions of the controller; they show which way the danger lies, not how `zou4.py` scores.

| # | Measure | Why | How | Then change |
|---|---|---|---|---|
| 1 | Joint order, signs, zero positions | One mix-up and a leg swings hard. **We swapped left and right once in simulation: 8 of 8 episodes failed.** | Hang it, motors passive. Move each joint by hand; see which reading changes and in which direction. Then hold known angles to check the zeros | `SDK_ORDER` in `exam/go2.py`; if zeros are off by more than 0.02 rad, `lingwei` in `exam/kao.py` |
| 2 | **Joint damping and dry friction** | Unitree's model says 0.1, menagerie says 2: a factor of 20, and we found no measurement. Most torque failures came with high damping† | Hang it. Turn one joint back and forth at constant speed, 3 or 4 speeds, record torque. Subtract the two directions to remove gravity, fit a line against speed: slope = damping, intercept = dry friction. Do hip-roll, thigh and calf | `B0` in `zou4.py`; `zuni`, `ganmoca` in `exam/kao.py` |
| 3 | Delay from command to motion | No published value; the exam assumes 0 to 20 ms. In the data it looks like damping: the leg lags | Hang it. Small step (0.05 rad), record time sent and time of first motion, 50 times, take median and maximum | `yanchi` in `exam/kao.py` |
| 4 | **How old is the speed used by the motor's own damping loop** | In Unitree's simulator an earlier version (Kd 3) passed 100 of 100 with readings 2 ms old and broke the torque limit in 30 of 30 with 5 ms†. `zou4.py` uses Kd 2 and passes both, but the real value is unknown | Hang it, Kp 60, Kd 2. Step one joint by 0.2 rad and see whether it rings before settling. Raise Kd to 3, 4, 5 to find where ringing starts | if it rings at Kd 2, lower `KD` and repeat the exam |
| 5 | Gyro and accelerometer bias and noise | Ranges are guesses, and the 1.5 s attitude time constant was chosen for them | Flat and still for 10 minutes; mean and standard deviation; once cold, once warm. Repeat turned by 180° to separate a tilted floor from accelerometer bias | `gpian`, `apian`, `NOISE` in `exam/kao.py`; `TF` in `zou4.py` |
| 6 | Weight and centre of mass | The controller weighs itself; check that it is right | A scale under each foot, standing; compare with `p.w` (newtons) and `p.c` (metres) | if they disagree, go back to 1 |
| 7 | Real motor strength | The exam assumes 0.8 to 1.1; it changes with battery and heat | Standing, add a known weight on the back and see whether `p.w` rises by that much (create a new `P()` each time). Full and low battery | `dianji` in `exam/kao.py` |
| 8 | Floor friction | The exam covers 0.3 to 1.2 | Lock the stance, pull the robot slowly sideways with a spring scale; force at which it moves, divided by weight. On the floor you will use | `mocha` in `exam/kao.py` |
| 9 | **Do planted feet creep** | This is the test we missed (`slip`, 229 of 300). Mostly it slides slowly after stopping on a slope | Lock the stance, mark the four feet with tape, wait a minute, measure how far they moved. Later, slow-motion video of planted feet while walking | if they creep, change the floor or the feet first |
| 10 | Standing up from lying | The most violent motion before walking | On a safety line, several times; compare joint angles with targets, watch the rear legs | `QI` (time to stand up) in `zou4.py` |

## Most dangerous when out of range (simulation, one item at a time)†

Weak motors, then centre of mass and delay, then added mass and noise. Before the first walk, make sure that:

- the battery is full
- it carries nothing (the exam stops at +3 kg)
- delay is below 20 ms
- the floor is not slippery (below 0.3 is outside the exam)

## Still unknown, ask the manufacturer

- the torque-speed curve of the calf joint: ours is scaled from another joint by gear ratio (`Y1`, `Y2`, `X1`, `X2` in `exam/go2.py`)
- how the motor filters the speed it uses for damping
