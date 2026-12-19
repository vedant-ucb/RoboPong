"""Test the perception -> RL throw pipeline offline: no robot, no ROS, no camera.

For each target (x, y, z) in base_link, the way lab21 publishes an ArUco tag:

  1. aim      rl.aim_target picks the policy bin (distance, angle) for that point
  2. check    the policy swing goes through the checks rl.robot runs before it sends anything:
              joint limits (fitted_trajectory.validate), the flange speed cap, the checked route
              from tuck and back (wall, floor, self clearance) and the ball pick pose
  3. throw    the swing is played in the MuJoCo contact cell (Hand-E grasp, jaws open on the
              policy's schedule, drag and Magnus on the ball) until the ball comes down through z
  4. score    miss = horizontal distance from the target where it does; a hit is inside the
              policy's 10 cm bin (5 cm)

    cd src/ur7e_sim
    PYTHONPATH=../ur7e_throw .venv/bin/python -m rl.test_pipeline --target 1.189 -0.221 -0.861
    PYTHONPATH=../ur7e_throw .venv/bin/python -m rl.test_pipeline --sweep 20               # random floor targets
    PYTHONPATH=../ur7e_throw .venv/bin/python -m rl.test_pipeline --sweep 20 --z -0.70     # raised targets
    PYTHONPATH=../ur7e_throw .venv/bin/python -m rl.test_pipeline --sweep 20 --z -1.00     # under the sim floor
    DISPLAY=:1 PYTHONPATH=../ur7e_throw .venv/bin/python -m rl.test_pipeline --target 1.2 0.1 -0.88 --view

Exit status is 0 only if every target was aimed, passed the checks and landed in the bin, so it
can gate a robot session. --json FILE writes every row.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from rl import aim_target, nominal as nom
from rl.robot import DEFAULT_CONFIG, DEFAULT_PICK, DEFAULT_POLICY, _load_policy, _settings, policy_plan
from ur7e_throw.aim import SIM_FLOOR_Z
from ur7e_throw.fitted_trajectory import ConfigError

HIT_M = nom.CUP_RADIUS_M


def sweep_targets(count, z, seed):
    """Random targets whose policy bin is inside the trained range (floor bins stay inside by construction)."""
    rng = np.random.default_rng(seed)
    out = []
    margin = 0.05
    for _ in range(count):
        d = rng.uniform(nom.DISTANCE_MIN_M + margin, nom.DISTANCE_MAX_M - margin)
        a = rng.uniform(nom.THETA_MIN_RAD + math.radians(1), nom.THETA_MAX_RAD - math.radians(1))
        out.append((d * math.cos(a), d * math.sin(a), z))
    return out


def check_limits(swing, settings, pick):
    """Same checks rl.robot runs before sending: '' if fine, else why not."""
    from ur7e_throw.fitted_trajectory import validate
    from ur7e_throw.fitted_transit import transit_report
    from ur7e_throw.pick_route import pick_report
    from ur7e_throw.robot_limits import peak_tool_speed
    plan, settings = policy_plan(swing, settings)
    for label, check in (('limits', lambda: validate(plan, settings)),
                         ('route', lambda: settings.get('transit') and transit_report(plan, settings)),
                         ('pick', lambda: pick is not None and pick_report(plan, settings, pick))):
        try:
            check()
        except ConfigError as exc:
            return f'{label}: {exc}'
    cap = (settings.get('robot_limits') or {}).get('tool_speed_m_s', 1.35)
    flange = peak_tool_speed(plan, 0.0, step=0.02)
    if flange > cap + 1e-3:
        return f'flange peak {flange:.2f} m/s above the {cap:.2f} m/s cap (the robot would slow it)'
    return ''


def floor_under(targets):
    """Sim-world floor height for these targets: 0, or 1 cm under the ball at the lowest target.

    The real floor can sit lower than the sim's (its mount is 0.9 m). The ball is scored where it
    comes down through each target's own height, so one floor under the lowest target serves all.
    """
    drop = SIM_FLOOR_Z - min(float(t[2]) for t in targets)
    return -(drop + 0.01) if drop > 0 else 0.0


def run(targets, policy_path, config_path, view=False, pick_path=DEFAULT_PICK):
    from play_fitted import grip_command
    from rl.watch import frame, load_scene, place_bin, play_swing

    policy, family = _load_policy(policy_path)
    settings = _settings(config_path)
    from ur7e_throw.pick_route import load_pick
    pick = load_pick(pick_path) if pick_path else None
    template = nom._STATE['template']
    grip, jaw_speed = grip_command(template)
    model, data, ids = load_scene(floor_under(targets))
    print('Policy: ' + ('zero residual (the family swing)' if family else 'learned jerk residual') + f'  ({policy_path})')
    print(f'{len(targets)} target(s). Hit = ball centre within {HIT_M * 100:.0f} cm of the target at its height.\n')
    print(f"{'#':>3} {'target x':>8} {'y':>7} {'z':>7}  {'dist':>6} {'angle':>6}  {'shift':>5}  "
          f"{'land x':>7} {'y':>7}  {'miss':>6}  result")
    print(f"{'':>3} {'m':>8} {'m':>7} {'m':>7}  {'m':>6} {'deg':>6}  {'cm':>5}  {'m':>7} {'m':>7}  {'cm':>6}")

    viewer = None
    if view:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(model, data)
        frame(viewer, template.get('camera'))
    rows = []
    try:
        for index, target in enumerate(targets, start=1):
            x, y, z = target
            row = {'target_m': [x, y, z], 'ok': False}
            head = f'{index:>3} {x:>8.3f} {y:>7.3f} {z:>7.3f}'
            try:
                distance, angle, info = aim_target.aim_policy(policy, target)
            except ConfigError as exc:
                row['error'] = f'aim: {exc}'
                print(f'{head}  not aimed: {exc}')
                rows.append(row)
                continue
            shift = math.hypot(*info['height_shift_m']) * 100
            row.update(distance_m=distance, angle_deg=angle, height_shift_cm=shift)
            head += f'  {distance:>6.3f} {angle:>+6.2f}  {shift:>5.1f}'
            problem = check_limits(info['swing'], settings, pick)
            if problem:
                row['error'] = problem
                print(f'{head}  REJECTED {problem}')
                rows.append(row)
                continue
            place_bin(model, data, info['cup']['xy_m'], info['cup'].get('z_m', 0.0))
            landing = play_swing(model, data, ids, viewer, info['swing'], grip, jaw_speed,
                                 hold_s=0.8 if viewer else 0.0, land_z=z + aim_target.SIM_MOUNT_Z)
            if landing == 'closed':
                print('Viewer closed.')
                break
            if not isinstance(landing, dict):
                row['error'] = 'the ball never came down through the target height'
                print(f'{head}  no landing')
                rows.append(row)
                continue
            land = np.asarray(landing['position_m'], float)
            miss = float(np.linalg.norm(land[:2] - np.array([x, y])))
            hit = miss <= HIT_M
            row.update(ok=hit, landing_m=land[:2].tolist(), miss_cm=miss * 100,
                       separation_s=float(landing['separation_s']),
                       peak_joint_rad_s=np.asarray(landing['peak_joint_rad_s']).tolist())
            print(f'{head}  {land[0]:>7.3f} {land[1]:>7.3f}  {miss * 100:>6.2f}  {"hit" if hit else "MISS"}')
            rows.append(row)
    finally:
        if viewer is not None:
            viewer.close()
    return rows


def summary(rows):
    thrown = [r for r in rows if 'miss_cm' in r]
    misses = np.array([r['miss_cm'] for r in thrown]) if thrown else np.array([])
    hits = sum(1 for r in rows if r['ok'])
    print(f'\n{hits}/{len(rows)} in the bin. Not aimed or rejected: {len(rows) - len(thrown)}.')
    if thrown:
        print(f'Miss over {len(thrown)} thrown: median {np.median(misses):.2f} cm, '
              f'90th pct {np.percentile(misses, 90):.2f} cm, max {misses.max():.2f} cm.')
    return hits == len(rows) and len(rows) > 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--target', type=float, nargs=3, action='append', metavar=('X', 'Y', 'Z'),
                        help='Target in base_link, metres (repeatable)')
    parser.add_argument('--sweep', type=int, metavar='N', help='N random targets inside the trained range')
    parser.add_argument('--z', type=float, default=SIM_FLOOR_Z,
                        help=f'Height of the --sweep targets in base_link (default {SIM_FLOOR_Z:+.2f}: the sim floor)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--policy', type=Path, default=DEFAULT_POLICY)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG,
                        help='Lab config for the limit checks (the one rl.robot uses)')
    parser.add_argument('--pick-file', type=Path, default=DEFAULT_PICK,
                        help='Ball pick pose to check the throw start against (rl.robot --pick uses it)')
    parser.add_argument('--view', action='store_true', help='Play the throws in the MuJoCo window')
    parser.add_argument('--json', type=Path, help='Write every row to this file')
    args = parser.parse_args(argv)
    targets = [tuple(t) for t in (args.target or [])]
    if args.sweep:
        targets += sweep_targets(args.sweep, args.z, args.seed)
    if not targets:
        parser.error('give --target X Y Z and/or --sweep N')
    try:
        rows = run(targets, args.policy, args.config, args.view, args.pick_file)
    except (ConfigError, OSError, ValueError) as exc:
        print(f'Pipeline error: {exc}')
        raise SystemExit(2)
    passed = summary(rows)
    if args.json:
        args.json.write_text(json.dumps({'policy': str(args.policy), 'config': str(args.config), 'rows': rows},
                                        indent=2))
        print(f'Rows written to {args.json}')
    sys.exit(0 if passed else 1)


if __name__ == '__main__':
    main()
