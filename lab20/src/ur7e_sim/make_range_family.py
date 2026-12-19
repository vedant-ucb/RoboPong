"""Write a family of throws that land at chosen distances, set by two numbers each.

Every file is the v6 swing (Nov21/throw_within_cap_v6_elev32.yaml) with a throw_level: block:

    throw_level:
      reach_m: 0.70          # where the ball leaves, out from the base (release.point_m[0])
      speed_fraction: 0.55   # share of the fastest swing the robot plays unslowed (same path, slower)

The loader fits the release speed to the robot's flange cap at that reach, then slows the whole
swing uniformly by speed_fraction (ur7e_throw/robot_limits.py). Landing grows with both knobs:
the reach shifts the throw out, the speed fraction sets how far it flies. A speed-only family
cannot go under ~0.9 m because the ball already leaves 0.87 m out, so the reach runs from
--reach-min (shortest throw) to the v6 reach (longest), linearly in the target distance, and the
speed fraction is solved so the MuJoCo contact sim lands on the target.

    python3 src/ur7e_sim/make_range_family.py                     # 0.8 ... 1.7 m in 10 levels -> config/range_v6/
    python3 src/ur7e_sim/make_range_family.py --targets 0.9 1.2 1.5 --out-dir config/range_try
"""
import argparse
import copy
import datetime
import math
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import playground as pg  # noqa: E402
from ur7e_throw.fitted_trajectory import ConfigError  # noqa: E402

PACKAGE = ROOT.parent / 'ur7e_throw'
BASE = PACKAGE / 'config' / 'Nov21' / 'throw_within_cap_v6_elev32.yaml'
TOLERANCE_M = 0.01


def with_level(base_raw, reach, fraction):
    raw = copy.deepcopy(base_raw)
    raw['throw_level'] = {'reach_m': round(float(reach), 4), 'speed_fraction': round(float(fraction), 4)}
    return raw


def estimate(base_raw, reach, fraction):
    raw = with_level(base_raw, reach, fraction)
    r = pg.evaluate(raw, pg.parameters_of(raw), pg.SCENE)
    if not r['ok']:
        raise ConfigError(' '.join(r['errors']))
    return r['estimate']['distance_m'], r


def simulate(base_raw, reach, fraction):
    raw = with_level(base_raw, reach, fraction)
    return pg.simulate(raw, pg.parameters_of(raw))


def solve(base_raw, reach, target, log):
    """speed_fraction whose contact-sim landing is target (1 cm), at this reach."""
    lo, hi = 0.05, 1.0
    d_lo, d_hi = estimate(base_raw, reach, lo)[0], estimate(base_raw, reach, hi)[0]
    if not d_lo <= target <= d_hi + 0.02:
        raise ConfigError(f'{target:.2f} m is outside {d_lo:.2f}-{d_hi:.2f} m at reach {reach:.3f} m')
    for _ in range(14):  # bisection on the drag-only estimate
        mid = 0.5 * (lo + hi)
        if estimate(base_raw, reach, mid)[0] < target:
            lo = mid
        else:
            hi = mid
    f = min(0.5 * (lo + hi), 1.0)
    for _ in range(4):  # correct against the contact sim, using the estimate's local slope
        sim = simulate(base_raw, reach, f)
        err = sim['distance_m'] - target
        if log:
            print(f'    fraction {f:.4f}: sim {sim["distance_m"]:.3f} m ({err * 100:+.1f} cm)', flush=True)
        if abs(err) <= TOLERANCE_M:
            return f, sim
        h = 0.01
        slope = (estimate(base_raw, reach, min(f + h, 1.0))[0] - estimate(base_raw, reach, max(f - h, 0.05))[0]) / (
            min(f + h, 1.0) - max(f - h, 0.05))
        f = float(np.clip(f - err / slope, 0.05, 1.0))
    return f, simulate(base_raw, reach, f)


def write(path, base_path, base_raw, reach, fraction, target, sim, check, rel):
    raw = with_level(base_raw, reach, fraction)
    lvl, rb = check['robot'] or {}, check['robot']
    j = check['jaw_release']
    from ur7e_throw.whip import load_whip_raw
    plan, settings = load_whip_raw(raw)
    level = settings['throw_level']
    lines = [
        f'# Range family level: lands {target:.2f} m out (MuJoCo contact sim {sim["distance_m"]:.3f} m). '
        f'Generated {datetime.date.today().isoformat()} by ur7e_sim/make_range_family.py from {base_path.name}.',
        '#   The two knobs are throw_level.reach_m and throw_level.speed_fraction (bottom of this file); they set',
        '#   release.point_m[0], release.speed_m_s and the swing timing, so editing those below has no effect.',
        f'#   Resolved: release {level["speed_m_s"]:.3f} m/s (speed fraction {fraction:.4f} of {level["speed_m_s_at_full_fraction"]:.3f} m/s, '
        f'the fastest unslowed swing at {reach:.3f} m reach), acceleration {level["max_joint_acceleration_rad_s2"]:.3f} rad/s^2, '
        f'swing {plan.duration:.2f} s.',
        f'#   Ball at the jaw release {j["speed_m_s"]:.2f} m/s at {j["elevation_deg"]:.1f} deg; drag-only estimate '
        f'{check["estimate"]["distance_m"]:.2f} m; flange peak {rb["planned_peak_tool_speed_m_s"]:.2f} m/s, '
        + ('NOT slowed by the robot.' if not rb['limited'] else f'slowed to {rb["min_speed_scaling"] * 100:.0f} % by the robot.'),
        f'#   Hand stops ' + ', '.join(f"{p['name']} {p['radius_m'] * 100:.1f} cm" for p in check['rest_poses'])
        + f'; ball held until the jaws open: {"yes" if sim["held_until_open"] else "NO"}; peak torque '
        f'{max(sim["torque_fraction"]) * 100:.0f} % of the limit.',
        f'#   Check: ros2 run ur7e_throw fitted_throw --config {rel}',
        f'#   Arm:   ros2 run ur7e_throw fitted_throw --config {rel} --execute --no-ball --speed 20 --transit-speed 20',
        f'#   Sim:   python3 src/ur7e_sim/play_fitted.py --config {rel}',
    ]
    body = copy.deepcopy(raw)
    level_block = body.pop('throw_level')
    text = '\n'.join(lines) + '\n' + yaml.safe_dump(body, sort_keys=False, default_flow_style=None)
    text += ('\n# The two knobs of this family. Landing grows with both: reach_m shifts the throw out, '
             'speed_fraction\n# (0-1] sets how fast the same path is played; 1.0 = the fastest swing the robot '
             'plays unslowed.\n') + yaml.safe_dump({'throw_level': level_block}, sort_keys=False)
    path.write_text(text)


def write_single(path, base_path, base_raw, rows, default_m):
    """All levels in one config: a throw_ranges: table; pick a distance with --range."""
    try:
        rel = path.relative_to(PACKAGE.parent.parent)
    except ValueError:
        rel = path
    lo, hi = rows[0]['range_m'], rows[-1]['range_m']
    head = [
        f'# One throw, every landing distance from {lo:.2f} to {hi:.2f} m. Generated {datetime.date.today().isoformat()} by',
        f'# ur7e_sim/make_range_family.py from {base_path.name}.',
        '#',
        '# Pick the distance when you run it (default: throw_ranges.default_m):',
        f'#   Check: ros2 run ur7e_throw fitted_throw --config {rel} --range 1.25',
        f'#   Arm:   ros2 run ur7e_throw fitted_throw --config {rel} --range 1.25 --execute --no-ball --speed 20 --transit-speed 20',
        f'#   Sim:   python3 src/ur7e_sim/play_fitted.py --config {rel} --range 1.25',
        f'#   All:   python3 src/ur7e_sim/view_family.py --config {rel}',
        '#',
        '# How it is parameterized. Each distance is the release: swing below with two knobs (throw_level):',
        '#   reach_m         where the ball leaves, out from the base (sets release.point_m[0]).',
        '#   speed_fraction  how fast the swing is played, 0-1. The release speed is first fitted so the',
        '#                   flange peaks at 97 % of the robot\'s 1.35 m/s cap at this reach; the whole swing',
        '#                   (joint speeds x f, acceleration x f^2, coasts / f) is then slowed by this fraction.',
        '#                   Same start pose and path, slower clock.',
        '# The table holds both knobs for each distance, solved so the MuJoCo contact sim lands there.',
        '# Between rows both knobs are interpolated linearly. Every row passes the fitted_throw checks',
        '# and fits under the cap, so the robot plays it as planned.',
        '# release.point_m[0], release.speed_m_s and the swing: values below are overridden by the table.',
    ]
    body = copy.deepcopy(base_raw)
    body.pop('throw_level', None)
    body.pop('throw_ranges', None)
    table = {'throw_ranges': {'default_m': float(default_m), 'table': [
        {'range_m': r['range_m'], 'reach_m': r['reach_m'], 'speed_fraction': r['speed_fraction'],
         'sim_landing_m': r['sim_landing_m'], **({'sim_heading_deg': r['sim_heading_deg']} if 'sim_heading_deg' in r else {})}
        for r in rows]}}
    text = '\n'.join(head) + '\n' + yaml.safe_dump(body, sort_keys=False, default_flow_style=None)
    text += ('\n# Landing distance (m) -> the two knobs. sim_landing_m: MuJoCo contact sim landing of that row.\n'
             + yaml.safe_dump(table, sort_keys=False, default_flow_style=None))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', type=Path, default=BASE)
    ap.add_argument('--targets', type=float, nargs='+', default=[round(0.8 + 0.1 * i, 2) for i in range(10)])
    ap.add_argument('--reach-min', type=float, default=0.60, help='reach for the shortest target')
    ap.add_argument('--reach-max', type=float, help='reach for the longest target (default: the base reach)')
    ap.add_argument('--out-dir', type=Path, default=PACKAGE / 'config' / 'range_v6')
    ap.add_argument('--single', type=Path, help='also write every level into this one config (throw_ranges: table)')
    ap.add_argument('--default', type=float, help='default_m of the single config (default: the middle target)')
    args = ap.parse_args()
    pg.SCENE = pg.Scene()
    base_raw = yaml.safe_load(args.base.read_text())
    base_raw.pop('throw_level', None)
    reach_max = args.reach_max if args.reach_max is not None else float(base_raw['release']['point_m'][0])
    targets = sorted(args.targets)
    out = args.out_dir if args.out_dir.is_absolute() else Path.cwd() / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    print(f'{len(targets)} levels {targets[0]:.2f}-{targets[-1]:.2f} m from {args.base.name}; reach '
          f'{args.reach_min:.3f}-{reach_max:.3f} m -> {out}')
    rows = []
    for target in targets:
        share = 0.0 if len(targets) == 1 else (target - targets[0]) / (targets[-1] - targets[0])
        reach = args.reach_min + share * (reach_max - args.reach_min)
        print(f'  {target:.2f} m: reach {reach:.4f} m', flush=True)
        fraction, sim = solve(base_raw, reach, target, log=True)
        _, check = estimate(base_raw, reach, fraction)
        name = f'throw_range_{target:.2f}m'.replace('.', 'p') + '.yaml'
        path = out / name
        try:
            rel = path.relative_to(PACKAGE.parent.parent)
        except ValueError:
            rel = path
        write(path, args.base, base_raw, reach, fraction, target, sim, check, rel)
        rows.append((target, reach, fraction, sim, check, name))
    if args.single:
        single = args.single if args.single.is_absolute() else Path.cwd() / args.single
        write_single(single, args.base, base_raw,
                     [{'range_m': round(t, 4), 'reach_m': round(r, 4), 'speed_fraction': round(f, 4),
                       'sim_landing_m': round(s['distance_m'], 3),
                       'sim_heading_deg': round(math.degrees(math.atan2(s['landing_m'][1], s['landing_m'][0])), 2)}
                      for t, r, f, s, _, _ in rows],
                     args.default if args.default is not None else targets[len(targets) // 2])
        print(f'Single config: {single}')
    print('\n target  reach    speed_fraction  sim landing  ball            swing   file')
    for target, reach, fraction, sim, check, name in rows:
        j = check['jaw_release']
        from ur7e_throw.whip import load_whip_raw
        plan, _ = load_whip_raw(with_level(base_raw, reach, fraction))
        print(f' {target:5.2f}  {reach:.4f}  {fraction:.4f}          {sim["distance_m"]:.3f} m    '
              f'{j["speed_m_s"]:.2f} m/s {j["elevation_deg"]:4.1f} deg  {plan.duration:.2f} s  {name}')


if __name__ == '__main__':
    main()
