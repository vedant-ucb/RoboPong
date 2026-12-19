#!/usr/bin/env bash
# Pick and throw at a target in the MuJoCo contact sim (no robot, no ROS): aim, then route, pick, carry, throw.
#
#   scripts/sim.sh 1.189 -0.221 -0.861            numbers only (headless)
#   scripts/sim.sh 1.189 -0.221 -0.861 --view     open the MuJoCo window
#   options: --config FILE (throw_ranges config, default Nov24 v6)
#
# X Y Z: target in base_link, metres (as lab21 publishes it). Prints the --range and --base-angle,
# then where the ball comes down at the target's height and how far that is from the target.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_throwbot_env.sh"

usage() { sed -n '2,9p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
[ $# -ge 3 ] || usage 2
is_number "$1" && is_number "$2" && is_number "$3" || die "give the target as X Y Z (m)"
x="$1" y="$2" z="$3"; shift 3
view=false config="$LAB20/$DEFAULT_CONFIG"
while [ $# -gt 0 ]; do
  case "$1" in
    --view) view=true; shift ;;
    --config) [ $# -ge 2 ] || die "--config needs a file"; config="$(realpath "$2")"; shift 2 ;;
    -h|--help) usage 0 ;;
    *) echo "Unknown option: $1" >&2; usage 2 ;;
  esac
done
python3 -c "import mujoco" 2>/dev/null || die "MuJoCo is not installed for python3 (pip install --user mujoco)"

cd "$LAB20/src/ur7e_sim"
VIEW="$view" CONFIG="$config" X="$x" Y="$y" Z="$z" PYTHONPATH="$LAB20/src/ur7e_throw:$LAB20/src/ur7e_sim" python3 - <<'EOF'
import contextlib, io, math, os
import numpy as np
import play_pick
from ball_aero import aero_wrench, MASS_KG, SHELL_INERTIA
from ur7e_throw.aim import aim

config, target = os.environ['CONFIG'], tuple(float(os.environ[k]) for k in 'XYZ')
range_m, angle, info = aim(config, target)
print(f'Target (base_link): x {target[0]:+.3f} y {target[1]:+.3f} z {target[2]:+.3f} m, '
      f"{info['target_distance_m']:.3f} m from the base axis, bearing {info['target_bearing_deg']:+.1f} deg")
print(f'Aim: --range {range_m:.4f} --base-angle {angle:+.2f}  (throw plane {info["plane_offset_m"] * 100:+.1f} cm off '
      f'the base axis, passes {abs(info["target_off_plane_m"]) * 1000:.1f} mm from the target)')
print('Simulating: route from tuck, pick, carry, throw ...', flush=True)
quiet = contextlib.redirect_stdout(io.StringIO())
with quiet:
    steps, result, _ = play_pick.play(config, range_m, base_angle_deg=angle, show=os.environ['VIEW'] == 'true')
if result is None:
    raise SystemExit('The sim stopped before the throw (see play_pick.py for the step that failed).')
report, samples = result
pick = report['pick']
print(f"Pick: gripped {pick['gripped']}, held along the route {pick['held_along_route']}, "
      f"held until the release {report['held_until_open_command']}")

# Where the sim ball comes down through the target height (sim world = base_link + 0.9 m).
z_world = target[2] + 0.9
flight = [s for s in samples if s['event'] in ('separation', 'trace', 'landing')]
start = next(i for i, s in enumerate(flight) if s['event'] == 'separation')
above = [s for s in flight[start:] if s['ball_position_m'][2] > z_world]
if not above:
    raise SystemExit('The ball never came down through the target height.')
p, v, w = (np.array(above[-1][k], float) for k in ('ball_position_m', 'ball_velocity_m_s', 'ball_spin_rad_s'))
dt = 0.0002
while True:
    f, tq = aero_wrench(v, w)
    a = f / MASS_KG - np.array([0, 0, 9.81])
    pn, vn = p + v * dt + 0.5 * a * dt * dt, v + a * dt
    w = w + tq / SHELL_INERTIA * dt
    if vn[2] < 0 and pn[2] <= z_world <= p[2]:
        hit = p[:2] + (p[2] - z_world) / (p[2] - pn[2]) * (pn[:2] - p[:2])
        break
    p, v = pn, vn
miss = np.linalg.norm(hit - np.array(target[:2]))
print(f'Ball comes down through z {target[2]:+.3f} m at x {hit[0]:+.3f} y {hit[1]:+.3f}: {miss * 100:.2f} cm from the target')
EOF
