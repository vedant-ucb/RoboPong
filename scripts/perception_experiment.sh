#!/usr/bin/env bash
# Perception experiment: record every ArUco tag in the search sector, then compare estimators.
#
#   scripts/perception_experiment.sh                       sweep the search sector, record, evaluate
#   scripts/perception_experiment.sh --truth FILE          also score against tape-measured pairs
#   scripts/perception_experiment.sh --still               record at the current pose (no motion)
#   scripts/perception_experiment.sh --eval RUN [--truth FILE]   re-evaluate a recorded run only
#   options: --passes N (sweeps, default 2)  --frames N (per stop, default 5)  --step RAD
#            --no-depth  --no-rviz  --config FILE (lab21 alignment.yaml)
#
# THE ROBOT MOVES (search pose, then a shoulder-pan sweep over search.shoulder_pan_min/max) unless
# --still. Start in tuck (scripts/tuck.sh). Runs are saved to perception_runs/<date_time>/.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_throwbot_env.sh"
enter_ros "${BASH_SOURCE[0]}" "$@"

usage() { sed -n '2,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
truth="" still=false depth=true rviz=true config="" eval_only="" passes=2 frames=5 step=""
while [ $# -gt 0 ]; do
  case "$1" in
    --truth) [ $# -ge 2 ] || die "--truth needs a file"; truth="$(realpath "$2")"; shift 2 ;;
    --still) still=true; shift ;;
    --eval) [ $# -ge 2 ] || die "--eval needs a run folder"; eval_only="$(realpath "$2")"; shift 2 ;;
    --passes) [ $# -ge 2 ] && [[ "$2" =~ ^[0-9]+$ ]] || die "--passes needs a count"; passes="$2"; shift 2 ;;
    --frames) [ $# -ge 2 ] && [[ "$2" =~ ^[0-9]+$ ]] || die "--frames needs a count"; frames="$2"; shift 2 ;;
    --step) [ $# -ge 2 ] && is_number "$2" || die "--step needs radians"; step="$2"; shift 2 ;;
    --no-depth) depth=false; shift ;;
    --no-rviz) rviz=false; shift ;;
    --config) [ $# -ge 2 ] || die "--config needs a file"; config="$(realpath "$2")"; shift 2 ;;
    -h|--help) usage 0 ;;
    *) echo "Unknown option: $1" >&2; usage 2 ;;
  esac
done
need_built
export PYTHONNOUSERSITE=1   # system OpenCV, as lab21.launch.py does for the node

evaluate() {
  local eval_args=("$1")
  [ -n "$truth" ] && eval_args+=(--truth "$truth")
  ros2 run aruco_throw_alignment perception_eval "${eval_args[@]}"
}

if [ -n "$eval_only" ]; then
  evaluate "$eval_only"
  exit 0
fi

[ "$still" = true ] || need_robot
run_dir="$REPO/perception_runs/$(date +%Y%m%d_%H%M%S)"
launch_args=(align:=false "launch_rviz:=$rviz" "align_depth:=$depth")
[ -n "$config" ] && launch_args+=("config:=$config")
note "starting camera$([ "$depth" = true ] && echo ' (with aligned depth)'), MoveIt and RViz in the background"
log="/tmp/throwbot_perception_experiment_$$.log"
ros2 launch aruco_throw_alignment lab21.launch.py "${launch_args[@]}" > "$log" 2>&1 &
launch_pid=$!
trap 'note "stopping the camera/MoveIt launch"; kill -INT $launch_pid 2>/dev/null; wait $launch_pid 2>/dev/null' EXIT
note "launch log: $log; waiting 15 s for the camera and MoveIt"
sleep 15

capture_args=(--out "$run_dir" --frames "$frames" --passes "$passes")
[ "$still" = true ] || capture_args+=(--execute)
[ "$depth" = true ] || capture_args+=(--depth-topic "")
[ -n "$step" ] && capture_args+=(--step "$step")
[ -n "$config" ] && capture_args+=(--config "$config")
[ "$still" = true ] || note "THE ROBOT WILL MOVE. Keep the e-stop in hand."
ros2 run aruco_throw_alignment perception_capture "${capture_args[@]}"
evaluate "$run_dir"
note "run saved in $run_dir (report in $run_dir/report)"
