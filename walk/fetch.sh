#!/bin/bash
# Downloads the robot models (and, with --networks, the public network weights) at fixed commits. Nothing third-party is shipped in this folder.
set -e; cd "$(dirname "$0")"; mkdir -p third_party; cd third_party
get() { # name url commit paths...
  [ -d "$1/.git" ] || git clone -q --filter=blob:none --no-checkout "$2" "$1"
  local n=$1 c=$3; shift 3; git -C "$n" sparse-checkout set --no-cone "$@"; git -C "$n" checkout -q "$c"; echo "$n $c"; }
get mujoco_menagerie https://github.com/google-deepmind/mujoco_menagerie 3b78155 /unitree_go2/
get unitree_mujoco https://github.com/unitreerobotics/unitree_mujoco 1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d /unitree_robots/go2/ /LICENSE
rm -rf ../exam/moxing; cp -r mujoco_menagerie/unitree_go2 ../exam/moxing
if [ "$1" = --networks ]; then get rl_sar https://github.com/fan-ziqi/rl_sar 376d42c9b128f963ab08579762d5a216a976ce39 /policy/go2/ /LICENSE; fi
