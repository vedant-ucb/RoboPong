#!/usr/bin/env bash
# Move the arm to the course tuck pose (start every robot run from here).
#   scripts/tuck.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_throwbot_env.sh"
enter_ros "${BASH_SOURCE[0]}" "$@"
need_robot
note "moving to tuck: keep the e-stop in hand"
ros2 run ur7e_utils tuck
