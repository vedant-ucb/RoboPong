#!/usr/bin/env bash
# Perception error survey: map how far the deployed multi-view tag estimate is off, over the floor.
#
#   scripts/perception_survey.sh --board                              one placement of the hex board
#   scripts/perception_survey.sh --board --extra-tags 20 21 22        ... with test tags taped on the board
#   scripts/perception_survey.sh --report                             heatmaps, bias model, next placement (no robot)
#   scripts/perception_survey.sh --touch --tags 20 21 22 --tip 0.205  alternative: touched ground truth
#   options: --extra-size M (default 0.0484)  --repeats N (default 2)  --floor-z Z (default -0.93)
#
# Each placement: the robot scans, photographs the board from ~29 truth views, then estimates
# every tag with the deployed pipeline. Move the board and repeat 6-8 times. Results accumulate
# in perception_survey/. THE ROBOT MOVES (20 % slider). Start in tuck.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_throwbot_env.sh"
enter_ros "${BASH_SOURCE[0]}" "$@"

usage() { sed -n '2,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
mode="" extra=() size=0.0484 tags=() tip="" repeats=2 floor=-0.93
while [ $# -gt 0 ]; do
  case "$1" in
    --board) mode=board; shift ;;
    --touch) mode=touch; shift ;;
    --report) mode=report; shift ;;
    --extra-tags) shift; while [ $# -gt 0 ] && [[ "$1" =~ ^[0-9]+$ ]]; do extra+=("$1"); shift; done ;;
    --extra-size|--size) [ $# -ge 2 ] || die "$1 needs metres"; size="$2"; shift 2 ;;
    --tags) shift; while [ $# -gt 0 ] && [[ "$1" =~ ^[0-9]+$ ]]; do tags+=("$1"); shift; done ;;
    --tip) [ $# -ge 2 ] || die "--tip needs metres"; tip="$2"; shift 2 ;;
    --repeats) [ $# -ge 2 ] || die "--repeats needs a count"; repeats="$2"; shift 2 ;;
    --floor-z) [ $# -ge 2 ] || die "--floor-z needs metres"; floor="$2"; shift 2 ;;
    -h|--help) usage 0 ;;
    *) echo "Unknown option: $1" >&2; usage 2 ;;
  esac
done
[ -n "$mode" ] || usage 2
need_built
export PYTHONNOUSERSITE=1
out="$REPO/perception_survey"
if [ "$mode" = report ]; then
  exec ros2 run aruco_throw_alignment characterize_eval "$out"
fi
args=(--repeats "$repeats" --floor-z "$floor" --out "$out")
if [ "$mode" = board ]; then
  args+=(--board)
  [ ${#extra[@]} -gt 0 ] && args+=(--extra-tags "${extra[@]}" --extra-size "$size")
else
  [ ${#tags[@]} -gt 0 ] && [ -n "$tip" ] || die "--touch needs --tags and --tip"
  args+=(--touch --tags "${tags[@]}" --size "$size" --tip "$tip")
fi
need_robot
log="/tmp/throwbot_survey_$$.log"
note "starting camera, MoveIt and RViz in the background (log: $log); waiting 15 s"
ros2 launch aruco_throw_alignment lab21.launch.py align:=false > "$log" 2>&1 &
launch_pid=$!
trap 'note "stopping the camera/MoveIt launch"; kill -INT $launch_pid 2>/dev/null; wait $launch_pid 2>/dev/null' EXIT
sleep 15
note "THE ROBOT WILL MOVE. Keep the e-stop in hand."
ros2 run aruco_throw_alignment characterize_capture "${args[@]}"
note "placement recorded; run scripts/perception_survey.sh --report for the map so far"
