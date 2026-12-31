# How it got from 0 to 1000

All code was written and revised by Claude Opus 5.6, working as a coding agent. People set the task and the rules. A second agent drew the seeds for the final exams and checked the counts. The loop was always the same: run a batch, look at what the failed episodes have in common, form a guess, change one thing, run the same episodes again. The language model is not used while the robot walks.

Every number below can be recounted from `results/` or run again with the files in `history/`, unless marked "log": those come from the development log and have no episode file here.

```bash
python run.py first history/v14.py --seed 1000000 --n 100     # before
python run.py first history/v15.py --seed 1000000 --n 100     # after
```

## Part 1: learning to walk (same 100 episodes for all, test `first`)

| Step | What the failures showed | What we changed | Before | After |
|---|---|---|---|---|
| 1. `v01` | nothing yet | trot along a fixed path, sensors ignored | | 0 / 100, walks backwards |
| 2. `v02`, `v03` | feet commanded 6 cm up rose 1.3 cm (log): the joints sag like springs under the body, and damping drags the swinging leg | add the weight and the planned joint speed to the targets | 0 | 0, but without disturbances it now walks 3.6 m forward (log) |
| 3. `v04` | most runs turn off course | integrate the gyro to a heading and steer back | 0 | 1 |
| 4. `v06` | turning on one random item at a time: an off-centre mass hurts most (log) | weigh the robot while it stands, move the feet under its real centre of mass | 1 | 7 |
| 5. `v11` | 92 of 100 too short | compare the speed estimated from the stance legs with the command and integrate the error | 5 | 38 |
| 6. `v13`, `v14` | the attitude estimate is pulled off by impacts, and a leaning stance is mistaken for an off-centre mass | trust the gyro more; subtract the lean when weighing | 38 | 66 |
| 7. `v15` | over-torque: a front foot hits the ground while still swinging forward | the foot arrives early and comes down moving with the ground | 66 | 85 |
| 8. `v20` | the robot walks nose-down and believes it is level: we threw away the accelerometer during impacts, and what was left was biased | use every accelerometer sample | 92 (`v18`), 80 (`v19`) | 96 |
| 9. `zou1` | stiff, heavily damped legs still fail | step faster (cycle 0.5 → 0.4 s), measure leg lag while walking, weigh only once it stands still | 96 | 97 |

Step 9 was chosen on other episodes: on 100 hard ones (high damping), a 0.5 s cycle passed 87 and a 0.4 s cycle 95; on 100 ordinary ones 95 and 99 (log).

`v19` added swing feed-forward and made things worse; the bias found in step 8 was already there and showed up more. The feed-forward stayed: on 300 new episodes `v20` passed 289 with it and 277 without (log).

These 100 episodes were used over and over during this part, so the last scores are a little flattering. That is why the exams below use new seeds.

Some steps look small because several faults hide behind each other: `v02` to `v10` hardly score, yet the median distance grows from −0.5 m to 3.3 m.

**First sealed exam**, `zou1`: 973 of 1000, and 442 of 500 with a shove.

## Part 2: a complete run, and other simulators

10. **Lie, stand, walk, stop, go limp (`zou2`).** `zou1` started from a crouch the simulator put it in. A real robot starts lying down. New exam, with safety tests. Sealed exam: 996 of 1000; shove 460 of 500.

11. **A different simulator (`zou3`).** We ran `zou2` unchanged in other physics and found two weak spots:
    - *Unitree's own simulator at its default 5 ms step*: it failed all 100 episodes, 91 of them only on the torque or speed limit. Our first guess, torque held too long, was wrong. Refreshing only the motor loop's readings fixed it, refreshing only the controller's did not (3 episodes each, log): the motor's own damping was working on old speeds.
    - *MuJoCo's default friction*, where standing feet creep.

    What helped: lower motor damping (Kd 3 → 2), which only became stable after faster steps (cycle 0.4 → 0.28 s); measuring the gyro bias while lying down, because creeping feet turn the body slowly and that turn was taken for bias; not trusting leg speeds that jump; keeping up the steps for half a second after the stop command.

    | Same episodes | `zou2` | `zou3` |
    |---|---|---|
    | Unitree's simulator, 5 ms | 0 / 100 | 100 / 100 |
    | feet creep (`slip`) | 136 / 300 | 230 / 300 |
    | shove (`push`) | 452 / 500 | 491 / 500 |
    | plain walk (`main`) | 995 / 1000 | 990 / 1000 |
    | plain walk, more than 0.8 m sideways | 2 | **14** |

12. **It walked straight no longer (`zou4`).** The last two rows come from the sealed exam. Our own 300 episodes had not shown it: a tail of about 1% is invisible there. The method that found the cause:
    - The worst 16 episodes all had noisy sensors.
    - Undoing one change at a time on seven of the worst episodes pointed to the wrong culprit. Any new draw of the noise makes a hand-picked bad episode look better.
    - On 140 noisy episodes nobody had picked, the count above 0.5 m sideways was 8 for `zou2`, 21 for `zou3`, and 10 with one change undone (log): the limit on "leg speeds that jump". With noisy sensors it also cut off normal readings, so drift went uncorrected.
    - Fix: measure the noise while standing and widen the limit to match; measure gyro bias for 2 s instead of 1.

    | Same episodes, new sealed exam | `zou2` | `zou4` |
    |---|---|---|
    | plain walk | 991 / 1000 | **1000 / 1000** |
    | more than 0.8 m sideways | 1 | 0 |
    | shove | 458 / 500 | 491 / 500 |
    | feet creep (target was 270) | 117 / 300 | 229 / 300 |

## What did not work

All from the log.

- **Stepping in place before walking off.** It rescued 2 of 8 known failures, so it looked like progress. On 300 new episodes it dropped the score from 289 to 154. Since then every small check also includes episodes that used to pass.
- **Limiting torque from the controller.** Three versions, tested on 150 shoves each: 137, 139 and 97 passed, against 138 without. The force that breaks the limit is made inside the motor by its damping, after our command.
- **Estimating the slope and leaning against it**, to stop the slow slide after stopping. It got worse with every attempt: 74 of 98 fell to 72, 65 and 49. Pushing uphill changes the very forces the slope is estimated from. This is why `slip` stays below its target.
- **Wrong guesses about causes**: the friction cone (it was mostly another setting changed at the same time), torque held too long (it was old readings), and sensor noise eating the torque margin (no effect).
- **Wiring the neural networks wrong, three times**, always to their disadvantage. We noticed when a published network failed all 42 episodes with every disturbance switched off. See [NETWORKS.md](NETWORKS.md).

## Not solved

- After stopping on a slope with creeping feet, all four slide together, and we found no way to tell that from the sensors used.
- With a command delay near 20 ms the robot sometimes walks too slowly and covers less than 4 m.
- Nothing has been tried on a real robot.
