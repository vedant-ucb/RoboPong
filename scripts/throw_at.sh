#!/usr/bin/env bash
# Throw the ball at an absolute position you type (no camera, no tag).
#
#   scripts/throw_at.sh 1.20 0.05 -0.88                  PREVIEW: aim and checks, no robot motion
#   scripts/throw_at.sh 1.20 0.05 -0.88 --show           play it in the MuJoCo window (RL policy only)
#   scripts/throw_at.sh 1.20 0.05 -0.88 --execute        run it on the robot with EMPTY jaws
#   scripts/throw_at.sh 1.20 0.05 -0.88 --execute --ball pick and throw a real ball (asks to confirm)
#   scripts/throw_at.sh --polar 1.25 5 [-0.88] ...       distance from the base (m), angle from +x (deg, + toward +y)
#   scripts/throw_at.sh 1.20 0.05 -0.88 --fitted ...     the fitted-range throw (throw.sh) instead of the RL policy
#   scripts/throw_at.sh 1.20 0.05 -0.88 --direct --execute --ball   FAST route: pick first, straight moves
#   other options are passed on: --direct  --direct-speed RAD_S  --speed PCT  --transit-speed PCT  --policy FILE  --config FILE
#
# X Y Z are metres in base_link: x forward, y left, z up from the base. The floor is z = -0.88 (where a
# ball on the floor sits), so a bin on the floor is z -0.88 and a table at 0.75 m is about z -0.13.
# Start from tuck (scripts/tuck.sh). Out-of-reach targets are refused with the reachable span.
# After the RL throw, `p` at the prompt asks for the next distance and angle and throws again.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_throwbot_env.sh"

usage() { sed -n '2,16p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
FLOOR_Z=-0.88
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
x="" y="" z="" fitted=false pass=()

# The target: three numbers, or --polar DIST ANGLE [Z].
if [ $# -ge 3 ] && is_number "$1" && is_number "$2" && is_number "$3"; then
  x="$1" y="$2" z="$3"; shift 3
elif [ "${1:-}" = "--polar" ]; then
  [ $# -ge 3 ] && is_number "$2" && is_number "$3" || die "--polar needs DISTANCE (m) and ANGLE (deg)"
  dist="$2" angle="$3"; shift 3
  z="$FLOOR_Z"
  if [ $# -ge 1 ] && is_number "$1"; then z="$1"; shift; fi
  read -r x y < <(awk -v d="$dist" -v a="$angle" 'BEGIN { r = a * atan2(0, -1) / 180; printf "%.4f %.4f\n", d * cos(r), d * sin(r) }')
elif [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
  usage 0
else
  echo "Give the target as X Y Z (m) or --polar DIST ANGLE [Z]" >&2; usage 2
fi

while [ $# -gt 0 ]; do
  case "$1" in
    --fitted) fitted=true; shift ;;
    -h|--help) usage 0 ;;
    *) pass+=("$1"); shift ;;
  esac
done

# Catch unit slips (cm or mm typed instead of metres) before anything runs.
for v in "$x" "$y" "$z"; do
  awk -v v="$v" 'BEGIN { exit !(v > -10 && v < 10) }' || die "'$v' is not a plausible position in metres (give metres, not cm or mm)"
done
awk -v x="$x" -v y="$y" 'BEGIN { exit !(sqrt(x*x + y*y) > 0.3) }' \
  || die "the target is within 30 cm of the base axis; the throw is aimed at targets about 0.7-1.7 m out"

dist_out="$(awk -v x="$x" -v y="$y" 'BEGIN { printf "%.3f m from the base axis, bearing %+.1f deg", sqrt(x*x + y*y), atan2(y, x) * 180 / atan2(0, -1) }')"
note "target (base_link): x $x  y $y  z $z   ($dist_out)"

if [ "$fitted" = true ]; then
  exec "$here/throw.sh" --target "$x" "$y" "$z" "${pass[@]}"
fi
exec "$here/rl_throw.sh" --target "$x" "$y" "$z" "${pass[@]}"
