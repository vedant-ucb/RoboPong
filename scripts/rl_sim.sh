#!/usr/bin/env bash
# Test the perception -> RL policy throw offline in the MuJoCo contact sim (no robot, no ROS, no camera).
#
#   scripts/rl_sim.sh 1.20 0.05 -0.88                 one target (base_link, m, as lab21 publishes the tag)
#   scripts/rl_sim.sh 1.20 0.05 -0.88 --view          watch it in the MuJoCo window
#   scripts/rl_sim.sh --sweep 30                      30 random floor targets in the trained range
#   scripts/rl_sim.sh --sweep 20 --z -0.70            raised targets (tag on a table)
#   options: --policy FILE (default ur7e_sim/outputs/rl/policy.npz)  --json FILE  --seed N
#
# Each target: aim (rl/aim_target.py picks the policy bin) -> the lab limit checks -> contact throw
# -> miss at the target height. Exits 0 only if every target lands within 5 cm (the 10 cm bin).
# Python: ur7e_sim/.venv (mujoco, numpy, scipy, pyyaml), or set THROWBOT_RL_PYTHON.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_throwbot_env.sh"

usage() { sed -n '2,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
args=()
if [ $# -ge 3 ] && is_number "$1" && is_number "$2" && is_number "$3"; then
  args+=(--target "$1" "$2" "$3"); shift 3
fi
while [ $# -gt 0 ]; do
  case "$1" in
    --view) args+=(--view); shift ;;
    --sweep|--z|--seed) [ $# -ge 2 ] || die "$1 needs a value"; args+=("$1" "$2"); shift 2 ;;
    # Paths are resolved here because the run happens from lab20/src/ur7e_sim.
    --policy) [ $# -ge 2 ] && [ -f "$2" ] || die "--policy needs an existing .npz"; args+=("$1" "$(realpath "$2")"); shift 2 ;;
    --json) [ $# -ge 2 ] || die "--json needs a file"; args+=("$1" "$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"); shift 2 ;;
    --target) [ $# -ge 4 ] && is_number "$2" && is_number "$3" && is_number "$4" || die "--target needs X Y Z (m)"
              args+=(--target "$2" "$3" "$4"); shift 4 ;;
    -h|--help) usage 0 ;;
    *) echo "Unknown option: $1" >&2; usage 2 ;;
  esac
done
[ ${#args[@]} -gt 0 ] || usage 2
rl_python
cd "$LAB20/src/ur7e_sim"
PYTHONPATH="$LAB20/src/ur7e_throw:$LAB20/src/ur7e_sim${PYTHONPATH:+:$PYTHONPATH}" exec "$RL_PYTHON" -m rl.test_pipeline "${args[@]}"
