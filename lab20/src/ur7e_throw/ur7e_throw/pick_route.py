"""Checked route between the throw's start pose and a ball pick pose. No ROS imports.

    throw start -> upright -> turn the base -> turn the wrists -> lower to above the pick
                -> straight down onto the ball (grip) -> straight up
                -> upright -> base -> wrists -> lower (via the config's via pose) -> throw start

It reuses the transit route of fitted_transit (the base and wrists only turn while the arm is
upright, and the elbow changes sign there), so the arm never sweeps out sideways near the table.
The last stretch comes down from approach_height_m straight above the pick pose (a joint move
over that short distance drifts only a few mm sideways), and nothing on the route except that
descent goes lower than approach_min_m above the grasp while it is within zone_radius_m
(horizontally) of the pick spot. Every sampled pose passes the same
wall, floor, arm and joint-limit checks as the throw route. The table and the ball are not
modelled: keep the area around the pick spot clear and use the descent check below.
"""
from dataclasses import replace
import math
from pathlib import Path

import numpy as np
import yaml

from .fitted_trajectory import ConfigError, JOINT_NAMES, finite, forward
from .fitted_transit import (CHECKS, SAMPLES_PER_MOVE, Move, _move, _tightest, approach_moves,
                             back_to_start, hand_radius)

PICK_KEYS = {'pose_rad', 'joint_names', 'approach_height_m', 'approach_min_m', 'zone_radius_m',
             'descend_speed_rad_s', 'note'}
DEFAULTS = {'approach_height_m': 0.10, 'approach_min_m': 0.03, 'zone_radius_m': 0.25, 'descend_speed_rad_s': 0.08}
MAX_PRE_PICK_CHANGE_RAD = 0.8


def parse_pick(raw):
    """pick: block (or a pick file) -> {'pose': (6,) in JOINT_NAMES order, ...}.

    pose_rad may be pasted straight from /joint_states together with its joint_names (any order).
    """
    if not isinstance(raw, dict) or set(raw) - PICK_KEYS or 'pose_rad' not in raw:
        raise ConfigError(f"pick: needs pose_rad and may contain {', '.join(sorted(PICK_KEYS - {'pose_rad'}))}")
    values = raw['pose_rad']
    if not isinstance(values, (list, tuple)) or len(values) != 6:
        raise ConfigError('pick.pose_rad needs six joint positions')
    values = [finite(v, 'pick.pose_rad') for v in values]
    names = raw.get('joint_names', list(JOINT_NAMES))
    if sorted(names) != sorted(JOINT_NAMES) or len(names) != 6:
        raise ConfigError('pick.joint_names must name the six UR joints once each')
    by_name = dict(zip(names, values))
    out = {'pose': np.array([by_name[n] for n in JOINT_NAMES])}
    for key, default in DEFAULTS.items():
        out[key] = finite(raw.get(key, default), f'pick.{key}')
    if not 0.03 <= out['approach_height_m'] <= 0.30:
        raise ConfigError('pick.approach_height_m must be between 0.03 and 0.30 m')
    if not 0.0 <= out['approach_min_m'] < out['approach_height_m']:
        raise ConfigError('pick.approach_min_m must be at least 0 and below approach_height_m')
    if not 0.05 <= out['zone_radius_m'] <= 1.0:
        raise ConfigError('pick.zone_radius_m must be between 0.05 and 1.0 m')
    if not 0.01 <= out['descend_speed_rad_s'] <= 0.5:
        raise ConfigError('pick.descend_speed_rad_s must be between 0.01 and 0.5')
    return out


def load_pick(path):
    try:
        raw = yaml.safe_load(Path(path).read_text())
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f'Pick file: {exc}') from exc
    return parse_pick(raw.get('pick', raw) if isinstance(raw, dict) else raw)


def pre_pick_pose(pick, height, tcp):
    """Joint pose with the ball centre `height` m straight above the pick pose, same gripper orientation."""
    ball0, _, tool0, _ = forward(pick, tcp)
    target, r0 = ball0 + np.array([0.0, 0.0, height]), tool0[:3, :3]
    q = np.array(pick, dtype=float)
    for _ in range(100):
        ball, jac, tool, _ = forward(q, tcp)
        d = r0 @ tool[:3, :3].T
        error = np.r_[target - ball, 0.5 * np.array([d[2, 1] - d[1, 2], d[0, 2] - d[2, 0], d[1, 0] - d[0, 1]])]
        if np.linalg.norm(error) < 1e-10:
            break
        q = q + np.linalg.lstsq(jac, error, rcond=None)[0]
    if np.linalg.norm(error) > 1e-6:
        raise ConfigError('No joint pose found straight above the pick pose; lower pick.approach_height_m')
    if np.max(np.abs(q - pick)) > MAX_PRE_PICK_CHANGE_RAD:
        raise ConfigError('The pose above the pick needs a large joint change (near a singularity); '
                          'lower pick.approach_height_m or re-teach the pick pose')
    return q


def _slow(name, start, end, speed):
    biggest = float(np.max(np.abs(np.array(end) - np.array(start))))
    return Move(name, tuple(map(float, start)), tuple(map(float, end)), max(1.5 * biggest / speed, 3.0))


def pick_moves(start, pick, settings):
    """(moves from the throw start to the pick pose, moves from the pick pose back to the start)."""
    transit = settings.get('transit')
    if not transit:
        raise ConfigError('Picking needs the config\'s transit: section (it plans the route with it)')
    tcp = settings['tcp_offset_m']
    pose = pick['pose']
    above = pre_pick_pose(pose, pick['approach_height_m'], tcp)
    direct = {k: v for k, v in transit.items() if k != 'via_pose_rad'}
    down = [replace(m, name=m.name.replace('the path start', 'above the pick')) if m.name.startswith('Lower') else m
            for m in approach_moves(above, direct, first=start)]
    down.append(_slow('Descend onto the ball (straight down)', above, pose, pick['descend_speed_rad_s']))
    up = [_slow('Lift the ball (straight up)', pose, above, pick['descend_speed_rad_s'])]
    up += approach_moves(start, transit, first=above)
    return down, up


def _samples(move):
    return [move.pose(k / (SAMPLES_PER_MOVE - 1)) for k in range(SAMPLES_PER_MOVE)]


def pick_report(plan, settings, pick):
    """Check every pick move. Returns rows for the preview; raises ConfigError if one fails."""
    tcp, transit = settings['tcp_offset_m'], settings['transit']
    start = plan.state(0.0)[0]
    down, up = pick_moves(start, pick, settings)
    grasp = forward(pick['pose'], tcp)[0]
    grasp_z = float(grasp[2])
    floor_z = grasp_z + pick['approach_min_m']

    def low_near_pick(q):
        # Lowest of the ball centre and the flange while either is over the pick zone (else +inf).
        ball, _, tool, _ = forward(q, tcp)
        points = [p for p in (ball, tool[:3, 3]) if np.linalg.norm(p[:2] - grasp[:2]) <= pick['zone_radius_m']]
        return min((float(p[2]) for p in points), default=math.inf)
    back, back_problems, _ = back_to_start(plan, settings)
    rows, errors = [], []
    for phase, moves in (('to pick', down), ('from pick', up)):
        for m in moves:
            poses = _samples(m)
            worst = _tightest(poses, settings)
            straight = m.name.startswith(('Descend', 'Lift'))
            lowest = min(low_near_pick(q) for q in poses)
            above = lowest - floor_z
            rows.append({'phase': phase, 'name': m.name, 'seconds': m.seconds, **worst,
                         'gripper_above_grasp_m': lowest - grasp_z if math.isfinite(lowest) else None})
            for key, label in CHECKS:
                if worst.get(key, 0.0) < 0:
                    errors.append(f'{m.name}: {-worst[key] * 100:.1f} cm inside the {label} margin')
            if not straight and above < -1e-3:
                errors.append(f'{m.name}: over the pick spot the gripper goes {-above * 100:.1f} cm lower than '
                              f'{pick["approach_min_m"] * 100:.0f} cm above the grasp height outside the straight descent')
            if any(np.any(q < settings['position_min_rad']) or np.any(q > settings['position_max_rad']) for q in poses):
                errors.append(f'{m.name}: outside the joint position limits')
    for name, q in (('pick pose', pick['pose']), ('above the pick', np.array(down[-1].start))):
        radius = hand_radius(q, tcp)
        if radius < transit['min_hand_radius_m']:
            errors.append(f"{name}: hand {radius * 100:.1f} cm from the base axis, under the "
                          f"{transit['min_hand_radius_m'] * 100:.0f} cm minimum")
    drift = max(float(np.linalg.norm((forward(down[-1].pose(s), tcp)[0] - forward(pick['pose'], tcp)[0])[:2]))
                for s in np.linspace(0, 1, 41))
    if drift > 0.01:
        errors.append(f'The descent drifts {drift * 100:.1f} cm sideways; lower pick.approach_height_m')
    if errors:
        raise ConfigError('Pick route check failed: ' + '; '.join(errors))
    return {'rows': rows, 'grasp_m': forward(pick['pose'], tcp)[0].tolist(), 'descent_drift_m': drift,
            'hand_radius_m': hand_radius(pick['pose'], tcp), 'repeat_available': not back_problems,
            'repeat_problems': back_problems}
