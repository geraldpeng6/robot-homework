# Every episode, failures included

One line per episode. `python results/count.py` counts all files.

| Folder | What |
|---|---|
| `exam4/` | the exam of `zou4.py`, with `zou2.py` and the neural networks on the same seeds |
| `exam3/`, `exam2/`, `exam1/` | the same for the earlier frozen versions |
| `steps/` | the versions of `HISTORY.md`, part 1, all on seeds 1000000 to 1000099, run again with the final exam code |

In `exam1` to `exam4` the program was frozen first, then another agent drew the seeds, and each exam was run once. Three sets in `exam4` were added afterwards on the same seeds: `him_*` (himloco without tuning), `zou2_official*` and `zou3_official*`.

File names: controller, then test (`run.py` name). `him_tuned2`, `lab_tuned2`: the networks with gyro bias measured for 2 s instead of 1.

| Field | Meaning |
|---|---|
| `seed` | episode number; the same number is the same episode for every controller |
| `passed` | all rules in `EXAM.md` met |
| `walked` | all rules met except the torque and speed limits (not used in `topple`, `sensor_dead`) |
| `reasons` | every rule broken; names as in `run.py` |
| `start_time_s` | when it started walking |
| `forward_m` | distance forward in the 10 s |
| `max_sideways_m`, `max_yaw_deg`, `max_tilt_deg` | largest values reached; in `first` tests the first two keep their sign |
| `moved_after_stop_m` | drift in the last 2 s |
| `torque_ratio`, `speed_ratio` | largest motor torque asked for, largest joint speed, divided by the published limits |
| `torque_peak_time_s` | when the torque peak happened |
| `first_failure_time_s` | when the first rule was broken |
| `safety_delay_s` | time from the fault to damping mode |
| `max_body_speed_after_mps` | fastest body speed after going limp |
| `drawn` | the random values of this episode (`exam4` only, frozen-version runs; the seed gives them back for any other file) |
