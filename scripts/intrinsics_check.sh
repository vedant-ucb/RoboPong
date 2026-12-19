#!/usr/bin/env bash
# Which colour-camera intrinsics are right? Camera-to-board distance vs a tape measure.
#
#   scripts/intrinsics_check.sh                      one distance (asks for the tape reading)
#   scripts/intrinsics_check.sh --tag 12 0.0484      also report single tag 12 (48.4 mm)
#   options: --ost FILE (candidate intrinsics, default the 2026-12-16 checkerboard calibration)
#
# No robot motion: only the camera runs. Aim the camera square-on at the hex board 0.8-1.5 m
# away (freedrive or the pendant), then run this; tape from the camera's front glass to the
# board centre. Repeat at a second distance 15+ cm different: the scale fit needs two.
# Results accumulate in intrinsics_check/results.csv.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_throwbot_env.sh"
enter_ros "${BASH_SOURCE[0]}" "$@"

usage() { sed -n '2,11p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
ost="$LAB21/src/aruco_throw_alignment/config/intrinsics_checkerboard_20261216.yaml"
extra=()
while [ $# -gt 0 ]; do
  case "$1" in
    --ost) [ $# -ge 2 ] || die "--ost needs a file"; ost="$(realpath "$2")"; shift 2 ;;
    --tag) [ $# -ge 3 ] || die "--tag needs an ID and a size in metres"; extra+=(--tag-id "$2" --tag-size "$3"); shift 3 ;;
    -h|--help) usage 0 ;;
    *) echo "Unknown option: $1" >&2; usage 2 ;;
  esac
done
need_built
export PYTHONNOUSERSITE=1   # system OpenCV, as lab21.launch.py does
log="/tmp/throwbot_intrinsics_$$.log"
note "starting the camera only (launch log: $log)"
ros2 launch realsense2_camera rs_launch.py publish_tf:=false > "$log" 2>&1 &
camera_pid=$!
trap 'note "stopping the camera"; kill -INT $camera_pid 2>/dev/null; wait $camera_pid 2>/dev/null' EXIT
sleep 6
ros2 run aruco_throw_alignment intrinsics_check --ost "$ost" --out "$REPO/intrinsics_check" "${extra[@]}"
