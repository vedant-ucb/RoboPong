#!/usr/bin/env bash
# Hex-board calibration: photograph the board from every planned view, then calibrate the camera
# mount and report the perception error to expect.
#
#   scripts/calibrate.sh                     move through the views, record, analyse
#   scripts/calibrate.sh --apply             ... and write the calibrated camera_mount into alignment.yaml
#   scripts/calibrate.sh --eval RUN [--apply]   analyse a recorded run only (no robot)
#   options: --no-rviz
#
# Before running: lay the board flat on the floor in the throwing region (hex_board.yaml
# `placement`: centre 1.10 m out, top vertex pointing away from the robot), and keep the cup-holder
# tags (also IDs 1-5) out of view. THE ROBOT MOVES through 26 views at the 20 % speed slider.
# Start in tuck (scripts/tuck.sh). Runs are saved to calibration_runs/<date_time>/.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_throwbot_env.sh"
enter_ros "${BASH_SOURCE[0]}" "$@"

usage() { sed -n '2,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
apply=false rviz=true eval_only=""
while [ $# -gt 0 ]; do
  case "$1" in
    --apply) apply=true; shift ;;
    --eval) [ $# -ge 2 ] || die "--eval needs a run folder"; eval_only="$(realpath "$2")"; shift 2 ;;
    --no-rviz) rviz=false; shift ;;
    -h|--help) usage 0 ;;
    *) echo "Unknown option: $1" >&2; usage 2 ;;
  esac
done
need_built
export PYTHONNOUSERSITE=1   # system OpenCV, as lab21.launch.py does for the node
alignment="$LAB21/src/aruco_throw_alignment/config/alignment.yaml"

evaluate() {
  local eval_args=("$1")
  [ "$apply" = true ] && eval_args+=(--write-alignment "$alignment")
  ros2 run aruco_throw_alignment calibration_eval "${eval_args[@]}"
}

if [ -n "$eval_only" ]; then
  evaluate "$eval_only"
  exit 0
fi

need_robot
run_dir="$REPO/calibration_runs/$(date +%Y%m%d_%H%M%S)"
note "starting camera, MoveIt and RViz in the background"
log="/tmp/throwbot_calibrate_$$.log"
ros2 launch aruco_throw_alignment lab21.launch.py align:=false "launch_rviz:=$rviz" > "$log" 2>&1 &
launch_pid=$!
trap 'note "stopping the camera/MoveIt launch"; kill -INT $launch_pid 2>/dev/null; wait $launch_pid 2>/dev/null' EXIT
note "launch log: $log; waiting 15 s for the camera and MoveIt"
sleep 15
note "THE ROBOT WILL MOVE through the calibration views. Keep the e-stop in hand."
ros2 run aruco_throw_alignment calibration_capture --execute --out "$run_dir"
evaluate "$run_dir"
note "run saved in $run_dir (report in $run_dir/calibration)"
[ "$apply" = true ] && note "camera_mount updated in $alignment: relaunch perception to use it"
