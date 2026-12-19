# shellcheck shell=bash
# Shared setup for the throwbot scripts (sourced, not run).
#
# enter_ros "$0" "$@"   re-runs the calling script inside the ros2 distrobox when ROS is not here,
#                       then sources ROS 2 Humble, lab20 and lab21.
# need_robot            stops unless the UR driver publishes /joint_states and the Hand-E address is set.

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LAB20="$REPO/lab20"
LAB21="$REPO/lab21"
DEFAULT_CONFIG="src/ur7e_throw/config/Nov24/throw_range_v6_0p8_to_1p7m.yaml"   # relative to lab20
CONTAINER="${THROWBOT_CONTAINER:-ros2}"

die() { echo "ERROR: $*" >&2; exit 1; }
note() { echo "[throwbot] $*"; }

enter_ros() {
  local script="$1"; shift
  if [ ! -f /opt/ros/humble/setup.bash ]; then
    command -v distrobox >/dev/null 2>&1 \
      || die "ROS 2 Humble is not here and distrobox is missing: run this inside the '$CONTAINER' container."
    note "entering the '$CONTAINER' distrobox"
    exec distrobox enter "$CONTAINER" -- bash "$script" "$@"
  fi
  set +u
  # shellcheck disable=SC1091
  source /opt/ros/humble/setup.bash
  # local_setup: add each workspace on top of the other without re-sourcing their underlays.
  # shellcheck disable=SC1091
  [ -f "$LAB20/install/local_setup.bash" ] && source "$LAB20/install/local_setup.bash"
  # shellcheck disable=SC1091
  [ -f "$LAB21/install/local_setup.bash" ] && source "$LAB21/install/local_setup.bash"
  set -u
}

need_built() {
  ros2 pkg prefix ur7e_throw >/dev/null 2>&1 || die "lab20 is not built: run scripts/build.sh"
  ros2 pkg prefix aruco_throw_alignment >/dev/null 2>&1 || die "lab21 is not built: run scripts/build.sh"
}

need_robot() {
  note "checking the robot driver (/joint_states) ..."
  timeout 8 ros2 topic echo --once /joint_states >/dev/null 2>&1 \
    || die "No /joint_states: start the course robot bringup (UR driver) first."
  [ -n "${EE106_UR_ROBOT_IP:-}" ] \
    || die "EE106_UR_ROBOT_IP is not set: export EE106_UR_ROBOT_IP=<robot ip> (needed for the Hand-E)."
  note "robot driver is up; Hand-E at $EE106_UR_ROBOT_IP"
}

is_percent() { [[ "$1" =~ ^[0-9]+([.][0-9]+)?$ ]] && awk -v v="$1" 'BEGIN { exit !(v > 0 && v <= 100) }'; }
is_number() { [[ "$1" =~ ^[-+]?[0-9]+([.][0-9]+)?$ ]]; }

# rl_python: sets RL_PYTHON to the interpreter for the RL policy (lab20/src/ur7e_sim/rl): the sim's
# .venv unless THROWBOT_RL_PYTHON says otherwise. It needs mujoco and numpy; on the robot it also
# needs rclpy, so it must be the same Python version as ROS (3.10 for Humble) and run after enter_ros.
rl_python() {
  RL_PYTHON="${THROWBOT_RL_PYTHON:-$LAB20/src/ur7e_sim/.venv/bin/python}"
  [ -x "$RL_PYTHON" ] || command -v "$RL_PYTHON" >/dev/null 2>&1 \
    || die "No RL Python at $RL_PYTHON: create lab20/src/ur7e_sim/.venv (see ur7e_sim/README.md) or set THROWBOT_RL_PYTHON"
  "$RL_PYTHON" -c "import mujoco, numpy, yaml" 2>/dev/null \
    || die "$RL_PYTHON cannot import mujoco/numpy/yaml (pip install mujoco numpy scipy pyyaml)"
}
