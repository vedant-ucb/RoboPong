"""Find the longest throw the real robot can play without its safety system slowing it.

The UR7e caps the tool flange at about 1.35 m/s (robot_limits.py). Under that cap the ball can
only go faster than the flange through the wrist: the ball sits 20 cm out on the tool, so a
fast wrist 1 swings it around the flange. This searches the release shape for the longest
landing with the release speed fitted so the planned flange peaks at 97 % of the cap:

    point_m (x, z), elevation_deg, gripper_pitch_rad, wrist1_to_elbow_speed_ratio
    (azimuth, the seed pose, the swing timing and the gripper stay as in the base config)

Every candidate goes through the playground's evaluate(): the same solver and checks as
fitted_throw (joint limits, the 30 cm hand rule, the route clearances), scored by the drag-only
landing of the robot-limited swing. The best few are then run in the MuJoCo contact sim.

    python3 src/ur7e_sim/plan_within_limits.py                       # search from v4, print the best
    python3 src/ur7e_sim/plan_within_limits.py --save throw_limited  # also save the best as Nov21 configs
"""
import argparse
import copy
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import playground as pg  # noqa: E402
from ur7e_throw.fitted_trajectory import ConfigError  # noqa: E402
from ur7e_throw.robot_limits import fit_speed_to_limit, parse_robot_limits  # noqa: E402

# name: (low, high) searched; point_m entries index into release.point_m.
SPACE = {
    'x': (0.55, 1.10),
    'z': (-0.25, 0.45),
    'elevation_deg': (15.0, 75.0),
    'gripper_pitch_rad': (-3.0, -0.6),
    'wrist1_to_elbow_speed_ratio': (0.0, 3.0),
}


def params_for(base_params, v):
    p = copy.deepcopy(base_params)
    p['point_m'] = [v['x'], base_params['point_m'][1], v['z']]
    for key in ('elevation_deg', 'gripper_pitch_rad', 'wrist1_to_elbow_speed_ratio'):
        p[key] = v[key]
    p['release_offset_s'] = 0.0
    return p


def score(base_raw, base_params, v, cache):
    key = tuple(round(v[k], 4) for k in SPACE)
    if key in cache:
        return cache[key]
    params = params_for(base_params, v)
    result = (-1.0, None, None)
    try:
        raw = pg.apply_parameters(base_raw, params)
        limits = parse_robot_limits(raw.get('robot_limits'))
        speed, _ = fit_speed_to_limit(raw, limits)
        params['speed_m_s'] = speed
        r = pg.evaluate(base_raw, params, pg.SCENE)
        if r['ok'] and not (r.get('robot') or {}).get('limited'):
            result = (r['estimate']['distance_m'], params, r)
    except (ConfigError, ValueError, np.linalg.LinAlgError, KeyError):
        pass
    cache[key] = result
    return result


def search(base_raw, base_params, samples, rng, log):
    cache = {}
    start = {'x': base_params['point_m'][0], 'z': base_params['point_m'][2],
             **{k: float(base_params[k]) for k in ('elevation_deg', 'gripper_pitch_rad', 'wrist1_to_elbow_speed_ratio')}}
    found = [(score(base_raw, base_params, start, cache)[0], start)]
    for i in range(samples):
        v = {k: float(rng.uniform(*SPACE[k])) for k in SPACE}
        d = score(base_raw, base_params, v, cache)[0]
        found.append((d, v))
        if log and (i + 1) % 25 == 0:
            best = max(found, key=lambda f: f[0])[0]
            print(f'  {i + 1}/{samples} random samples, {sum(f[0] > 0 for f in found)} pass, best {best:.2f} m', flush=True)
    found.sort(key=lambda f: -f[0])
    # Pattern search from the best few distinct starts.
    refined = []
    for d, v in found[:4]:
        if d <= 0:
            continue
        steps = {k: 0.15 * (hi - lo) for k, (lo, hi) in SPACE.items()}
        while max(steps[k] / (SPACE[k][1] - SPACE[k][0]) for k in SPACE) > 0.004:
            improved = False
            for k in SPACE:
                for sign in (1, -1):
                    trial = dict(v)
                    trial[k] = float(np.clip(v[k] + sign * steps[k], *SPACE[k]))
                    td = score(base_raw, base_params, trial, cache)[0]
                    if td > d + 1e-4:
                        d, v, improved = td, trial, True
                        break
            if not improved:
                steps = {k: s * 0.5 for k, s in steps.items()}
        refined.append((d, v))
        if log:
            print(f'  refined to {d:.2f} m: ' + ', '.join(f'{k} {v[k]:.3f}' for k in SPACE), flush=True)
    refined.sort(key=lambda f: -f[0])
    out = []
    for d, v in refined:
        if all(max(abs(v[k] - w[k]) / (SPACE[k][1] - SPACE[k][0]) for k in SPACE) > 0.03 for _, w, *_ in out):
            _, params, r = score(base_raw, base_params, v, cache)
            out.append((d, v, params, r))
    return out, score(base_raw, base_params, start, cache)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', type=Path, default=pg.DEFAULT_CONFIG)
    ap.add_argument('--samples', type=int, default=200, help='random starts before the local search')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--keep', type=int, default=3, help='how many distinct throws to sim and report')
    ap.add_argument('--save', metavar='NAME', help='save the best throws as <NAME>_1.yaml ... in today\'s config folder')
    args = ap.parse_args()
    pg.SCENE = pg.Scene()
    base_raw = pg.load_base(args.config)
    base_params = pg.parameters_of(base_raw)
    if not base_params['robot_tool_speed_m_s']:
        raise SystemExit('The base config has robot_limits switched off; nothing to plan within.')
    print(f"Planning within a {base_params['robot_tool_speed_m_s']:.2f} m/s flange cap, from {args.config.name}")
    best, start = search(base_raw, base_params, args.samples, np.random.default_rng(args.seed), log=True)
    if start[0] > 0:
        print(f"\nBase shape with its speed fitted to the cap: {start[1]['speed_m_s']:.2f} m/s -> {start[0]:.2f} m drag-only")
    print('\n rank  drag-only  MuJoCo   speed  elev   x      z      pitch   w1/elbow  flange peak')
    for i, (d, v, params, r) in enumerate(best[:args.keep], 1):
        sim = pg.simulate(base_raw, params)
        r['sim'] = sim
        rb = r['robot']
        print(f" {i:4d}  {d:6.2f} m  {sim['distance_m'] or float('nan'):5.2f} m  {params['speed_m_s']:5.2f}  "
              f"{v['elevation_deg']:5.1f}  {v['x']:.3f}  {v['z']:+.3f}  {v['gripper_pitch_rad']:+.3f}  "
              f"{v['wrist1_to_elbow_speed_ratio']:6.2f}    {rb['planned_peak_tool_speed_m_s']:.2f} m/s"
              + ('' if sim['held_until_open'] else '  (ball slipped before the jaws opened)'))
        if args.save:
            saved = pg.save(args.config, base_raw, params, f'{args.save}_{i}', {'distance_m': sim['distance_m']})
            print(f'       saved {saved}')


if __name__ == '__main__':
    main()
