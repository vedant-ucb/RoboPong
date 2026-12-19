#!/usr/bin/env bash
# Terminal 1: find the ArUco tag and publish its position for the throw (lab21, hand-off mode).
#
#   scripts/perception.sh --tag 3            scan, centre on tag 3, publish /throw_target/pose, stop
#   scripts/perception.sh --manual           same, but answer the node's prompts here (pick the tag by hand)
#   scripts/perception.sh --tag 3 --dry      no robot motion (the node's preview mode)
#   options: --no-rviz   --config FILE (lab21 alignment.yaml)
#
# THE ROBOT MOVES (it scans the base range and turns to the tag) unless --dry. Start in tuck
# (scripts/tuck.sh). Leave this running until scripts/throw.sh has printed the target.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_throwbot_env.sh"
enter_ros "${BASH_SOURCE[0]}" "$@"

usage() { sed -n '2,11p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
tag=-1 manual=false dry=false rviz=true config=""
while [ $# -gt 0 ]; do
  case "$1" in
    --tag) [ $# -ge 2 ] && [[ "$2" =~ ^[0-9]+$ ]] || die "--tag needs a marker ID"; tag="$2"; shift 2 ;;
    --manual) manual=true; shift ;;
    --dry) dry=true; shift ;;
    --no-rviz) rviz=false; shift ;;
    --config) [ $# -ge 2 ] || die "--config needs a file"; config="$(realpath "$2")"; shift 2 ;;
    -h|--help) usage 0 ;;
    *) echo "Unknown option: $1" >&2; usage 2 ;;
  esac
done
[ "$manual" = true ] || [ "$tag" -ge 0 ] || die "Give --tag N (under ros2 launch the node cannot ask), or use --manual."
need_built
execute=$([ "$dry" = true ] && echo false || echo true)
[ "$dry" = true ] || need_robot

args=(handoff:=true "execute:=$execute" "launch_rviz:=$rviz")
[ -n "$config" ] && args+=("config:=$config")

if [ "$manual" = true ]; then
  # The launch file starts the camera, MoveIt and RViz; the node runs here so its prompts work.
  note "starting camera, MoveIt and RViz (align:=false) in the background"
  ros2 launch aruco_throw_alignment lab21.launch.py align:=false "${args[@]}" > "/tmp/throwbot_lab21_launch_$$.log" 2>&1 &
  launch_pid=$!
  trap 'note "stopping the camera/MoveIt launch"; kill -INT $launch_pid 2>/dev/null; wait $launch_pid 2>/dev/null' EXIT
  note "launch log: /tmp/throwbot_lab21_launch_$$.log; waiting 15 s for the camera and MoveIt"
  sleep 15
  node_args=(--handoff)
  [ "$execute" = true ] && node_args+=(--execute)
  [ "$tag" -ge 0 ] && node_args+=(--target-id "$tag")
  [ -n "$config" ] && node_args+=(--config "$config")
  # System OpenCV, as the launch file does for this node (see lab21.launch.py).
  PYTHONNOUSERSITE=1 ros2 run aruco_throw_alignment align "${node_args[@]}"
else
  note "scan -> centre on tag $tag -> publish /throw_target/pose -> HANDOFF (keep this running)"
  [ "$execute" = true ] && note "THE ROBOT WILL MOVE. Keep the e-stop in hand."
  exec ros2 launch aruco_throw_alignment lab21.launch.py yes:=true "target_id:=$tag" "${args[@]}"
fi
