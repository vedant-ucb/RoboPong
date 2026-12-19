#!/usr/bin/env bash
# Build lab20 (ur7e_throw) and lab21 (aruco_throw_alignment) in the ros2 container.
#   scripts/build.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_throwbot_env.sh"
enter_ros "${BASH_SOURCE[0]}" "$@"

note "building lab20"
(cd "$LAB20" && colcon build --symlink-install)
note "building lab21"
(cd "$LAB21" && colcon build --symlink-install)
note "done. The other scripts source both workspaces themselves."
