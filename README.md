# Robot tasks without neural nets

One 2,974-byte Python file looks through three cameras and does five jobs with two robot arms: spell JEPA, turn a cube layer, put two markers in a cup, put an earbud in its case and close the lid, and spell JEPA again after a hand moves the letters. It needs only NumPy. At run time there is no neural network, gradient or demonstration data.

![Twelve simulated episodes side by side on differently coloured tables, with differently coloured arms, all ending in "pass"](media/first-12.gif)

The first 12 of the 1,000 episodes in the [random colours and light exam](#colours-and-light), in order, at 2× speed. The program is not told which job it is doing. It passed 998 of the 1,000. All of this is simulation; nothing here has run on a real arm. Drawn with [Brian Muen's replay viewer](https://github.com/brian-muen/2265), which leaves out the walls and has its own lights and camera angles. These are not the pictures the program sees.

```bash
git clone https://github.com/geraldpeng6/robot-homework && cd robot-homework
pip install numpy mujoco==4.2.0
python check.py robust --angle 180 --extra 5 -n 4 -j 4   # 20 new episodes, under a minute, tested on Linux
```

This is homework for [Jiayi Weng's challenge](https://x.com/Trinkle23897/status/2137792253796175998). AI wrote and revised the code.

| Also here | |
| --- | --- |
| [A 1,827-byte version](#five-tasks-from-camera-images) | Slower, original start range only |
| [Objects pushed while it works](#the-same-tasks-while-objects-are-pushed) | Against an 11-million-parameter network on the same 2,400 cases |
| [A spinning pen](#spinning-a-pen) | 355 bytes |
| [A walking robot dog](#a-quadruped-that-walks-in-simulation-only) | A simulated Unitree Go2, in [`walk/`](walk/README.md) |

中文：五个双臂任务，单个 Python 文件，只看画面，不告诉它是哪个任务。另有一只会走的机器狗（只在仿真里，真机没试过），在 `walk/`。下面有成绩、没做好的地方和复考命令。

## Five tasks from camera images

Each program is one file. It sees three 320×240 images on request and is not told which task is running.

| File | Bytes | Unpacked | Start range | Passed | Mean seconds per task |
| --- | ---: | ---: | --- | ---: | --- |
| `five/robust.py` | 2,974 | 6,696 | original, ±37° | 2,500 / 2,500 | 27.0, 21.8, 13.3, 11.0, 9.5 |
| | | | any angle, ±180° | 2,500 / 2,500 | 27.2, 21.9, 12.6, 11.9, 9.8 |
| | | | ±180° and 5 mm wider | 2,500 / 2,500 | 27.2, 21.9, 12.6, 11.9, 9.8 |
| | | | ±180°, [random colours and light](#colours-and-light) | 998 / 1,000 | 27.2, 21.6, 13.0, 11.9, 9.9 |
| `five/small.py` | 1,827 | 3,711 | original, ±37° | 2,500 / 2,500 | 42.7, 35.1, 17.4, 15.2, 13.6 |
| [Brian Muen's](https://github.com/brian-muen/2265), same episodes | 2,265 | 4,050 | original, ±37° | 2,499 / 2,500 | 33.3, 26.1, 14.6, 14.0, 12.7 |

The last column lists disturbed letters, letters, cube, earbud, markers. Rows out of 2,500 have 500 episodes per task, the last `robust.py` row has 200. 500/500 means at least 99.40% with 95% confidence, and 499/500 means at least 99.05%. The files were frozen before the seeds were drawn, except that this version of `robust.py` came after the ±37° seeds, which it reruns to share episodes with the other two programs. On 2,500 new ±37° episodes it also passed all. Every episode is in [`results/five`](results/five) and [`results/looks`](results/looks).

Read the comparison with these in mind:

- **Reliability on the original range is a tie.** One failure in 2,500 separates nothing.
- **Size depends on the wrapper.** Our files store compressed bytes directly in Latin-1 source. Brian's file in the same wrapper is 2,009 bytes, so `small.py` is 182 bytes smaller, not 438.
- **999 bytes is smaller still.** [@cheng_zhenglin's program](https://x.com/cheng_zhenglin/status/2137841881212150237) uses helper functions outside the file for inverse kinematics, point clouds and motion. Ours are inside, so the two counts measure different things. Our own 981-byte file, below, is told the task and the object poses.
- **Speed.** `robust.py` has the lower mean on all five tasks, and 18% less total time. About one cube start in six needs a hand-over first and takes 18 to 21 seconds, longer than Brian's. `small.py` is slower than Brian's on every task.
- **Joint speed.** The simulator does not limit it. We kept commanded speed under the PiPER manual's limits (180, 195, 180, 225, 225, 225 °/s). Brian's peaks at 194 °/s on joints 1 and 3.

The simulator is Brian's reconstruction, not the original robot setup, and nothing here has run on hardware.

```bash
pip install numpy mujoco==4.2.0
python check.py robust --angle 180 --extra 5 -n 20 -j 4
python check.py small -n 20 -j 4
```

`check.py` downloads his repository at a fixed commit and draws new seeds. For wider starts it applies [a patch that only changes the start ranges](patches/brian-wider-range.patch).

### Colours and light

Two people on X found the weak side of this program, one colour at a time.

1. [Brian asked](https://x.com/brianmuen/status/2138530462100308079) about other arm colours. The first version (2,862 bytes) took white fingertips for the earbud and red ones for letters. We told it to ignore the corners of the photo that the fingers fill.
2. [Michael Hu](https://x.com/Michael_AI_Hu/status/2138638496617336880) said that a program which breaks when a colour changes is tracking colour, not shape. That was right. The second version (2,880 bytes) used the table as its white reference. On light wood, dark grey and dark green tables it passed 8 of 75.

The current version no longer assumes what colour the table is. The colour that fills most of the picture is the table, and whatever differs from it is an object. It tells objects apart by hue alone, measures brightness against the whitest object in view, and drops thin outlines where two colours blend. It also stopped looking for the visitor's sleeve on the wall. Before that, some wall colours made it wait for a hand that was not there.

| New look in every episode, any start angle | 2,880 bytes | 2,974 bytes |
| --- | ---: | ---: |
| Random table colour | 219 / 1,000 | 1,000 / 1,000 |
| Random table, walls and arms, lamp at 50% to 140% | not run | 998 / 1,000 |
| The same 75 episodes on wood, grey and green tables | 8 / 75 | 75 / 75 |
| White arms; six other arm colours (±37°) | 500 / 500; 600 / 600 | 500 / 500; 600 / 600 |

What it still cannot do:

- **It still knows objects by colour.** A yellow A on a yellow table is the one thing that failed, twice in 1,000. We drew only table colours that differ from every object in the task by at least 0.15 in one RGB channel (0 to 1). In a quick trial with the table painted almost the same colour as one of the objects it passed 14 of 40. Michael Hu suggests adding texture or edges for this; we have not tried it.
- **The table has to be close to one plain colour**, because the program takes the most common colour as the table. In quick trials on a checkerboard of 4 cm squares it passed 40 of 40 when the two shades differ by 10%, 28 of 40 at 20% and 13 of 40 at 40%. Real wood grain and clutter are untested. These quick trials are not in `results/`.
- **The objects keep their own colours.** We did not repaint the letters, cube, markers or earbud.

`small.py` is unchanged. It fails the earbud task with white arms (6/100), and so does Brian's program (0/100). Neither was tested on other tables. Our first exam of this version was void: the packing step gave two variables one name, so markers failed every time. We fixed the packer, made it compare packed and readable code, and drew new seeds.

```bash
python check.py robust --angle 180 --looks all -n 20 -j 4    # a new look every episode
python check.py robust --plan results/looks/all.plan -j 4    # replay the recorded 1,000
python check.py robust --table .8,.66,.48 --angle 180 -n 5 -j 2 --seed 20261231   # light wood, 25 of the 75
```

Episodes are in `results/looks/`, except the 75 on wood, grey and green tables. The last command reruns the wood ones; for grey and green, set `--table` to `.25,.26,.28` and `.12,.35,.22`. `results/arm-colour/` and `results/five/robust-*` hold the runs of the two older versions.

## 981 bytes when the poses are given

`five/given_poses.py` is 981 bytes (1,480 unpacked) with inverse kinematics inside. It does not look at images. [Copula Lab's simulator](https://github.com/copula-lab/intact-zero-hl) gives it the task name, object poses and goals. It passed 500/500 in all ten cells: five tasks, each from standard starts and with every loose item moved another 5 mm. Commanded joint speed stays under the PiPER limits.

- That simulator's earbud task ends when the earbud is seated. The lid does not have to close.
- It is tuned for the word JEPA. ROBOT and HELLO passed 10/10 each, PYTHON 5/10 and BANANA 4/10.
- In development one shifted cube start in 400 failed, and we did not fix it.

```bash
git clone https://github.com/copula-lab/intact-zero-hl && cd intact-zero-hl && git checkout 220c9d7
cp ../five/given_poses.py sim/policy.py
python eval/shifted.py --out ../shifted --trials 40 --mm 5   # --mm 0 for standard starts
```

## The same tasks while objects are pushed

[11M-ACT](https://github.com/rippuzzle/11M-ACT) trained an 11-million-parameter network for four tasks and tests it while objects are pushed. We ran its published single-task weights and `push/camera.py` (3,958 bytes) on the same 2,400 new cases, with its original renderer.

| 200 cases per cell | No push, ours : network | Light push | Hard push |
| --- | ---: | ---: | ---: |
| Letters | 199 : 149 | 151 : 87 | 118 : 17 |
| Cube | 200 : 199 | 199 : 73 | 118 : 6 |
| Markers | 198 : 97 | 176 : 60 | 178 : 33 |
| Earbud | 198 : 110 | 111 : 76 | 198 : 91 |
| **All, out of 800** | **795 : 555** | **637 : 296** | **612 : 147** |

- **The inputs are not equal.** Both see three 160×120 images and the joint angles. Ours is also told the task and the robot's dimensions.
- **Weak spots:** hard pushes on letters and the cube (59%) and light pushes on the earbud (56%).
- On the 960 public cases `camera.py` passed 824. It beat the best published or rerun network score in 11 of 12 cells and tied the other.
- The new cases recombine the published pushes with new directions, strengths and times. They are not a new kind of push.
- The authors' multi-task network scores higher on the public cases than the single-task ones. We did not fully reproduce it, so it is not in this table.

`push/pose.py` (2,545 bytes) reads object poses instead of images. It passed 880/960 public cases and 2,206/2,400 new ones. [shuai's pose program](https://github.com/koriyoshi2041/heuristic-learning-experiments) passed 1,791 of the same 2,400.

```bash
pip install numpy scipy opencv-python-headless mujoco==4.2.0
python push_check.py pose
python push_check.py camera
```

This check uses MuJoCo's renderer, so single camera episodes can differ from ours.

## Spinning a pen

`pen/play.py` (355 bytes) catches a falling pen and spins it for a minute in [Jiayi Weng's simulator](https://github.com/Trinkle23897/beating-neural-nets/tree/main/unitree). On 4,096 new drops it kept the pen up for 3,890, or **95.0%**. His 365-byte program kept 3,585 of the same drops, or 87.5%. His README reports 89.2% on a different 1,024 drops.

- **It spins more slowly:** 26 effective turns a minute instead of 31. The pass mark is 10.
- **It starts from his work.** We tuned his eight hand poses by automatic search. We did not find new ones from scratch.
- **What changed:** when the pen lands at about 139° to 180°, his program catches it only about 70% of the time. Ours holds one pose still for 31 ticks there, then starts spinning.
- With a 10% thicker pen, ours kept 968 of 1,024 (94.5%). His thick-pen version kept 898 of the same drops.

Put `play.py` in his repository, fetch the scene with `git lfs pull -I unitree/scene.npz`, and run `python unitree/eval.py play.py --seed 0 --trials 128`.

## A quadruped that walks, in simulation only

[`walk/zou4.py`](walk/README.md) gets a Unitree Go2 up from lying, walks it for 10 seconds at 0.5 m/s and stops it. It reads only joint angles, joint speeds, gyro and accelerometer. **It has never run on a real robot.** If you have a Go2, start with [what to measure first](walk/MEASURE_FIRST.md).

| New episodes, drawn after the program was frozen | Passed |
| --- | ---: |
| Stand up, walk, stop | 1,000 / 1,000 |
| Shoved once while walking | 491 / 500 |
| Feet that slowly creep | 229 / 300 (our target was 270) |

On our own test it finished more walks than [two public neural networks](walk/NETWORKS.md): 300 of 300 against 241 for the better one. They had never seen that test, so this favours us. In Unitree's simulator the better of the two was just as good. [HISTORY.md](walk/HISTORY.md) shows how the AI got from 0 to 1,000, including what did not work.

## Fixes for three other entries

| Entry | What went wrong | Before | After |
| --- | --- | ---: | ---: |
| [zhao](https://github.com/HaochenZhao/myjepa) `e95d4ab` | A 1.4 mm wrist offset was missing from the angle limit check, an arm could cross the other to reach a far letter, and the wrist unwound fully before each second look | 0 / 20 known failures | 20 / 20 |
| [zhiyao](https://github.com/ZhiyaoWen999/intact-zero-5kb) `0df5431` | The gripper brushed the letter E while backing away (letter-order test) | 378 / 384 | 384 / 384, then 7,200 / 7,200 in 300 new batches |
| [gao](https://github.com/gaoypeng/gaoypeng.github.io/tree/main/code-solve-jepa) | MuJoCo 3.3.7 sometimes reports a false 48 mm contact between the closed lid and the case, which throws the lid open | 3,936 / 4,000 earbud episodes | 4,000 / 4,000 with MuJoCo 4.2.0 |

The gao fix changes the simulator version, not the program, so it shows the entry was scored too low rather than improved.

On 2,500 new episodes zhao's program went from 2,497 to 2,500, which is too close to call. One repaired episode finishes 0.08 s before the time limit. Apply `zhao-wrist`, `zhao-near`, then `zhao-park` with `git apply`.

## Files

- `five/*_src.py`, `push/*_src.py`: the unpacked programs. `robust_src.py` has longer names and comments.
- `results/`: every exam episode, including failures, and the sealed seed lists. Not there: quick trials, the voided exam, the 75 episodes on wood, grey and green tables, and our runs of the three repaired entries.

Thanks to Jiayi Weng for the challenge, Brian Muen for the simulator and the cube and camera geometry ideas, [Yipeng Gao](https://github.com/gaoypeng/gaoypeng.github.io/tree/main/code-solve-jepa) for letter-shape ideas, Copula Lab and [PzMNo1](https://github.com/PzMNo1/solved-jepa-4plus1-hl) for the pose-input interface and arm constants ([MIT notices](five/THIRD_PARTY.txt)), shuai for the CPU runner and grasp ideas ([MIT notice](push/LICENSE.shuai)), and rippuzzle for 11M-ACT. Their code is not copied here. MIT licence.
