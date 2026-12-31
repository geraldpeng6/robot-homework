# Third-party material

Nothing below is copied into this folder. `fetch.sh` downloads it at the commit given.

| What | Where from | License | Used for |
|---|---|---|---|
| Go2 model | google-deepmind/mujoco_menagerie `3b78155`, `unitree_go2/` | BSD-3-Clause (in its folder) | most tests |
| Go2 model | unitreerobotics/unitree_mujoco `1eb6642` | BSD-3-Clause | `official2`, `official5` |
| two network weights | fan-ziqi/rl_sar `376d42c`, `policy/go2/` | Apache-2.0 | `NETWORKS.md` only |

Numbers and ideas, no code copied:

- joint limits, peak torque, peak speed: unitreerobotics/unitree_ros `aba18f4`, `go2_description.urdf`
- lying pose: unitreerobotics/unitree_sdk2 `be1afa8`, `go2_stand_example.cpp`
- random ranges and torque-speed curve: unitreerobotics/unitree_rl_lab `4960b84`; Improbable-AI/walk-these-ways `0e7236b`
- how to feed the networks: rl_sar `376d42c`
- placing the feet according to speed: M. Raibert, *Legged Robots That Balance*, 1986
