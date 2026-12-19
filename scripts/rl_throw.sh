#!/usr/bin/env bash
# Terminal 2 (RL): read the ArUco target, aim the RL policy at it, pick the ball and throw (lab20 rl.robot).
# The RL counterpart of scripts/throw.sh: same hand-off from scripts/perception.sh, but the swing is
# Lakshya's NP-Throw policy (ur7e_sim/outputs/rl/policy.npz) instead of the fitted family.
#
#   scripts/rl_throw.sh                                 preview only (no robot motion): prints the aim and checks
#   scripts/rl_throw.sh --show                          play tuck, pick and the policy throw in the MuJoCo window
#   scripts/rl_throw.sh --execute                       run it with EMPTY jaws (swing at 100 %, route at 20 %)
#   scripts/rl_throw.sh --execute --ball                pick and throw a real ball (asks to confirm)
#   scripts/rl_throw.sh --target 1.20 0.05 -0.88        a typed target (base_link, m) instead of the camera
#   scripts/rl_throw.sh --direct --execute ...          FAST: pick first, one straight checked move per leg,
#                                                       one ENTER per phase (route slider defaults to 100)
#   options: --speed PCT (swing, default 100: the trained throw; lower lands short)  --transit-speed PCT (default 20)
#            --direct-speed RAD_S (default 0.6, max 1.0)  --policy FILE  --config FILE  --wait S (default 60)
#            -- ARGS (passed to rl.robot)
#
# Start after scripts/perception.sh prints HANDOFF (or give --target). Test offline first: scripts/rl_sim.sh.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_throwbot_env.sh"
enter_ros "${BASH_SOURCE[0]}" "$@"

usage() { sed -n '2,17p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
execute=false ball=false show=false direct=false speed=100 transit= wait=60 target=() opts=() extra=()
while [ $# -gt 0 ]; do
  case "$1" in
    --execute) execute=true; shift ;;
    --ball) ball=true; shift ;;
    --show) show=true; shift ;;
    --direct) direct=true; shift ;;
    --direct-speed) [ $# -ge 2 ] && is_number "$2" || die "--direct-speed needs rad/s"; opts+=(--direct-speed "$2"); shift 2 ;;
    # rl.robot's own hint says "--pick --execute ..."; this script always picks, so accept and ignore it.
    --pick) note "--pick is always on in this script"; shift ;;
    --speed) [ $# -ge 2 ] && is_percent "$2" || die "--speed needs 1-100"; speed="$2"; shift 2 ;;
    --transit-speed) [ $# -ge 2 ] && is_percent "$2" || die "--transit-speed needs 1-100"; transit="$2"; shift 2 ;;
    --policy|--config) [ $# -ge 2 ] || die "$1 needs a file"; opts+=("$1" "$(realpath "$2")"); shift 2 ;;
    --wait) [ $# -ge 2 ] && [[ "$2" =~ ^[0-9]+$ ]] || die "--wait needs seconds"; wait="$2"; shift 2 ;;
    --target) [ $# -ge 4 ] && is_number "$2" && is_number "$3" && is_number "$4" || die "--target needs X Y Z (m)"
              target=(--target "$2" "$3" "$4"); shift 4 ;;
    --) shift; extra=("$@"); break ;;
    -h|--help) usage 0 ;;
    *) echo "Unknown option: $1" >&2; usage 2 ;;
  esac
done
[ "$ball" = false ] || [ "$execute" = true ] || die "--ball needs --execute"
# The straight moves are already timed at --direct-speed, so the route slider defaults to 100 with --direct.
if [ -z "$transit" ]; then
  if [ "$direct" = true ]; then transit=100; else transit=20; fi
fi
[ "$direct" = false ] || opts+=(--direct)
[ "$show" = false ] || [ "$execute" = false ] || die "--show is the simulator; it does not take --execute"
need_built
rl_python
# rclpy is needed to read the tag or drive the robot; a typed target in preview/--show does without.
if [ ${#target[@]} -eq 0 ] || [ "$execute" = true ]; then
  "$RL_PYTHON" -c "import rclpy" 2>/dev/null \
    || die "$RL_PYTHON cannot import rclpy: the RL venv must be Python 3.10 (ROS Humble's) to read the tag or drive the robot"
fi

# Which runner: rl.robot for rl/ jerk-residual policies (policy.npz), rl_trajectory.robot for
# rl_trajectory checkpoints (best.npz / latest.npz: full-trajectory, XYZ-conditioned).
module=rl.robot
for i in "${!opts[@]}"; do
  if [ "${opts[$i]}" = --policy ] && "$RL_PYTHON" -c \
      "import sys, numpy; sys.exit(0 if 'features' in numpy.load(sys.argv[1]).files else 1)" "${opts[$((i + 1))]}" 2>/dev/null; then
    module=rl_trajectory.robot
    note "rl_trajectory checkpoint: running it with rl_trajectory.robot (full-trajectory policy)"
  fi
done
if [ ${#target[@]} -gt 0 ]; then
  cmd=("$RL_PYTHON" -m "$module" "${target[@]}" --pick "${opts[@]}")
else
  cmd=("$RL_PYTHON" -m "$module" --aruco --target-timeout "$wait" --pick "${opts[@]}")
fi
if [ "$show" = true ]; then
  cmd+=(--show)
  note "SIM: tuck, pick and the policy throw in the MuJoCo window; no robot motion."
elif [ "$execute" = true ]; then
  need_robot
  cmd+=(--execute --speed "$speed" --transit-speed "$transit")
  if [ "$ball" = true ]; then
    echo
    echo "  REAL BALL: the arm picks the ball and throws the RL policy swing at ${speed} % speed."
    echo "  Clear the throw area and the landing spot, keep the e-stop in hand."
    read -r -p "  Type 'throw' to continue: " answer
    [ "$answer" = throw ] || die "not confirmed"
  else
    cmd+=(--no-ball)
  fi
  [ "$speed" = 100 ] || note "swing at $speed %: the policy was trained at 100 %, so the ball will land short."
  if [ "$direct" = true ]; then
    note "swing at $speed %, route at $transit % (direct: straight checked moves, one ENTER per phase)."
  else
    note "swing at $speed %, route at $transit %. Every move waits for ENTER (add --direct for the fast route)."
  fi
else
  note "PREVIEW: no robot motion. Add --show for the sim or --execute to run it."
fi
cmd+=("${extra[@]}")
cd "$LAB20/src/ur7e_sim"
export PYTHONPATH="$LAB20/src/ur7e_throw:$LAB20/src/ur7e_sim${PYTHONPATH:+:$PYTHONPATH}"
note "${cmd[*]}"
exec "${cmd[@]}"
