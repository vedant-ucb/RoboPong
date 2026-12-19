"""Aim a throw_ranges config at a target point: which --range and --base-angle hit it. No ROS imports.

The target is a point in base_link (x forward, y left, z up, metres): for example the ArUco tag
centre that lab21's aruco_throw_alignment publishes on /throw_target/pose. The ball should come
down through it.

How a target becomes a throw
----------------------------
1. Release. For a throw of the family (one --range, base angle 0) the ball leaves the jaws where
   the robot really lets go of it: the Hand-E grasp centre, 0.1425 m out along the tool axis, at
   the release time of the swing as the robot plays it (robot_limits: the flange speed cap slows
   the swing down). Its velocity is the grasp centre's velocity there, its spin the hand's angular
   velocity.
2. Flight. The ball is flown with the same air model as the MuJoCo contact sim (ur7e_sim/ball_aero:
   quadratic drag, Magnus lift, spin damping) until it comes down through the target's height z.
   This matches the contact sim's landings to 0.2-0.5 cm without any correction, so it holds at
   any target height, not only at the floor where the table rows were measured.
3. Throw plane. The ball moves in the vertical plane through the release point (the tool TCP)
   along its horizontal release velocity. That plane does not pass through the base axis: the
   UR's shoulder and wrist offsets put it e metres to the side. Turning the base by an angle turns
   the plane about the base axis, so its sideways offset e stays the same.
4. Range (height interpolation). Along the plane, a longer --range carries the ball further before
   it reaches height z. The range is the one whose ball comes down through z at the target's
   distance r = hypot(x, y) from the base axis: first interpolated between the table rows, then
   refined on the real swing at that range (a few load_whip calls), to within 1 mm.
5. Base angle. The base angle is the turn that brings that landing point onto the target. The
   landing point lies in the throw plane, so this is the turn that puts the tool TCP's throw plane
   through the target: base_angle = bearing(target) - bearing(landing point at base angle 0)
   = bearing(target) + asin(e / r) - heading(plane). Turning the whole throw rigidly about the
   base axis does not change the range.
If a table row carries its contact-sim landing (sim_landing_m, sim_heading_deg), the small rest
the model does not explain (at most ~0.5 cm at the floor) is added, along and across the plane,
scaled by the flight time to the target height.
"""
import math
import os

import numpy as np

from .fitted_trajectory import ConfigError, forward
from .robot_limits import playback
from .whip import load_whip

# Copied from ur7e_sim/ball_aero.py and hande_model.py (test_aruco_throw checks they still agree).
RADIUS_M = 0.02
MASS_KG = 0.0027
SHELL_INERTIA = (2.0 / 3.0) * MASS_KG * RADIUS_M ** 2
AIR_DENSITY = 1.225
DRAG_COEFFICIENT = 0.47
MAGNUS_COEFFICIENT = 1.0
SPIN_COEFFICIENT = 0.5
DYNAMIC = 0.5 * AIR_DENSITY * math.pi * RADIUS_M ** 2
DRAG_PER_MASS = DYNAMIC * DRAG_COEFFICIENT / MASS_KG
GRAVITY = 9.81
# Hand-E grasp centre (ball centre while held): along the tool z axis from forward()'s tool frame.
GRASP_OFFSET_M = 0.1425
# The contact sim's floor, in base_link: robot_mount at 0.9 m, landing when the ball centre is
# 0.02 m above the floor (ur7e_sim/hande_model.py and play_fitted.py).
SIM_FLOOR_Z = 0.02 - 0.9
RANGE_TOLERANCE_M = 0.001


def release_state(plan, settings):
    """(position, velocity, spin) of the ball centre when it leaves the jaws, base_link.

    Uses the swing as the robot plays it (robot_limits slowdown) and the Hand-E grasp centre.
    """
    played = playback(plan, settings)
    q, qd, _ = played.state(played.release_time)
    ball, jac, _, _ = forward(q, GRASP_OFFSET_M)
    return ball, jac[:3] @ qd, jac[3:] @ qd


def fly(position, velocity, spin, z, dt=0.0005):
    """Fly the ball until it comes down through height z: ((x, y) there, flight time), or (None, None)."""
    p, v, w = (np.array(a, dtype=float) for a in (position, velocity, spin))
    t = 0.0
    for _ in range(int(10.0 / dt)):
        speed = float(np.linalg.norm(v))
        force = (-DYNAMIC * DRAG_COEFFICIENT * speed * v
                 + DYNAMIC * MAGNUS_COEFFICIENT * RADIUS_M * np.cross(w, v))
        a = force / MASS_KG - np.array([0.0, 0.0, GRAVITY])
        p_next, v_next = p + v * dt + 0.5 * a * dt * dt, v + a * dt
        w = w - DYNAMIC * SPIN_COEFFICIENT * RADIUS_M ** 3 * float(np.linalg.norm(w)) * w / SHELL_INERTIA * dt
        if v_next[2] < 0 and p_next[2] <= z <= p[2]:
            f = (p[2] - z) / max(p[2] - p_next[2], 1e-12)
            return p[:2] + f * (p_next[:2] - p[:2]), t + f * dt
        p, v, t = p_next, v_next, t + dt
        if p[2] < z and v[2] < 0:
            return None, None  # released below the target height and already falling
    return None, None


def throw_plane(position, velocity):
    """The release's vertical throw plane: (u, n, along, offset).

    u: unit horizontal direction of the release velocity; n: its left normal (u turned +90 deg).
    A horizontal point X has coordinates (X.u, X.n); every point of the plane has X.n = offset,
    the plane's signed sideways distance from the base axis. along = release point . u.
    """
    h = np.array(velocity[:2], dtype=float)
    if np.linalg.norm(h) < 1e-6:
        raise ConfigError('The release velocity is vertical: the throw has no plane to aim with')
    u = h / np.linalg.norm(h)
    n = np.array([-u[1], u[0]])
    p = np.array(position[:2], dtype=float)
    return u, n, float(p @ u), float(p @ n)


def _bearing(xy):
    return math.degrees(math.atan2(xy[1], xy[0]))


def _wrap(angle_deg):
    return (angle_deg + 180.0) % 360.0 - 180.0


# ---------------------------------------------------------------- the family at base angle 0

def _rows(config_path):
    import yaml
    with open(config_path) as f:
        raw = yaml.safe_load(f)
    table = (raw.get('throw_ranges') or {}).get('table') if isinstance(raw, dict) else None
    if not table:
        raise ConfigError('Aiming needs a config with a throw_ranges: table')
    return sorted(table, key=lambda r: r['range_m'])


_CACHE = {}


def _key(config_path):
    return os.path.abspath(config_path), os.path.getmtime(config_path)


def _release(config_path, range_m):
    """Release state of one throw of the family (base angle 0), cached per file version and range."""
    key = (*_key(config_path), round(float(range_m), 6))
    if key not in _CACHE:
        plan, settings = load_whip(config_path, float(range_m), 0.0)
        _CACHE[key] = release_state(plan, settings)
    return _CACHE[key]


def _residuals(config_path):
    """[(range_m, along_m, across_m, flight_s)]: contact-sim landing minus model at the sim floor, per row."""
    key = ('residuals', *_key(config_path))
    if key not in _CACHE:
        out = []
        for row in _rows(config_path):
            if 'sim_landing_m' not in row or 'sim_heading_deg' not in row:
                continue
            p, v, w = _release(config_path, row['range_m'])
            model, tof = fly(p, v, w, SIM_FLOOR_Z)
            if model is None:
                continue
            u, n, _, _ = throw_plane(p, v)
            h = math.radians(row['sim_heading_deg'])
            sim = row['sim_landing_m'] * np.array([math.cos(h), math.sin(h)])
            gap = sim - model
            out.append((float(row['range_m']), float(gap @ u), float(gap @ n), tof))
        _CACHE[key] = out
    return _CACHE[key]


def landing(config_path, range_m, z):
    """Where the throw of this range (base angle 0) comes down through height z, and its plane.

    Returns dict(point=(x, y), flight_s, plane=(u, n, along, offset), release=(p, v, w)), or None
    if the ball never comes down through z (z above its peak, or released below z).
    """
    p, v, w = _release(config_path, range_m)
    point, tof = fly(p, v, w, z)
    if point is None:
        return None
    u, n, along, offset = throw_plane(p, v)
    res = _residuals(config_path)
    if res:
        ranges = [r[0] for r in res]
        floor_tof = float(np.interp(range_m, ranges, [r[3] for r in res]))
        scale = tof / floor_tof if floor_tof > 0 else 1.0
        point = (point + scale * float(np.interp(range_m, ranges, [r[1] for r in res])) * u
                 + scale * float(np.interp(range_m, ranges, [r[2] for r in res])) * n)
    return {'point': np.asarray(point, dtype=float), 'flight_s': tof,
            'plane': (u, n, along, offset), 'release': (p, v, w)}


def landing_table(config_path, target_z):
    """[(range_m, landing distance from the base axis, landing bearing deg)] at height target_z, base angle 0."""
    out = []
    for row in _rows(config_path):
        hit = landing(config_path, row['range_m'], target_z)
        out.append((row['range_m'], None, None) if hit is None else
                   (row['range_m'], float(np.hypot(*hit['point'])), _bearing(hit['point'])))
    return out


# ---------------------------------------------------------------- aiming

def aim(config_path, target):
    """(range_m, base_angle_deg, info) that put the throw plane through target = (x, y, z) in base_link
    and bring the ball down through it."""
    x, y, z = (float(c) for c in target)
    if not all(math.isfinite(c) for c in (x, y, z)):
        raise ConfigError('The target position must be finite')
    want = math.hypot(x, y)
    rows = [r for r in landing_table(config_path, z) if r[1] is not None]
    if len(rows) < 2:
        raise ConfigError(f'No throw in this config comes down through z {z:+.2f} m (too high)')
    ranges, dists = (np.array(c) for c in list(zip(*rows))[:2])
    if np.any(np.diff(dists) <= 0):
        raise ConfigError('Landing distance does not grow with range at this height; cannot aim')
    if not dists[0] - 1e-9 <= want <= dists[-1] + 1e-9:
        raise ConfigError(f'Target {want:.2f} m from the base axis is out of reach at height z {z:+.2f} m: '
                          f'this config lands {dists[0]:.2f}-{dists[-1]:.2f} m there')
    # Interpolate between the rows, then refine on the real swing at that range (secant on distance).
    range_m = float(np.interp(want, dists, ranges))
    low, high = float(ranges[0]), float(ranges[-1])
    hit = landing(config_path, range_m, z)
    prev = None
    for _ in range(4):
        dist = float(np.hypot(*hit['point']))
        if abs(dist - want) < RANGE_TOLERANCE_M / 2:
            break
        if prev is None:
            slope = float(np.interp(range_m, ranges[1:], np.diff(dists) / np.diff(ranges)))
        else:
            slope = (dist - prev[1]) / (range_m - prev[0]) if range_m != prev[0] else 1.0
        prev = (range_m, dist)
        range_m = float(np.clip(range_m + (want - dist) / max(slope, 1e-6), low, high))
        hit = landing(config_path, range_m, z)
    u, n, along, offset = hit['plane']
    point = hit['point']
    bearing = _bearing((x, y))
    base_angle = _wrap(bearing - _bearing(point))
    # The plane after the turn, and how far the target is from it (only curvature from spin remains).
    c, s = math.cos(math.radians(base_angle)), math.sin(math.radians(base_angle))
    turn = np.array([[c, -s], [s, c]])
    p_release = turn @ hit['release'][0][:2]
    u_turned, n_turned = turn @ u, turn @ n
    target_xy = np.array([x, y])
    return round(range_m, 4), round(base_angle, 2), {
        'target_m': [x, y, z], 'target_distance_m': want, 'target_bearing_deg': bearing,
        'landing_heading_at_base_0_deg': _bearing(point),
        'landing_distance_m': float(np.hypot(*point)),
        'plane_offset_m': offset,
        'plane_heading_at_base_0_deg': _bearing(u),
        'release_point_m': [*p_release.tolist(), float(hit['release'][0][2])],
        'release_speed_m_s': float(np.linalg.norm(hit['release'][1])),
        'distance_along_plane_m': float((target_xy - p_release) @ u_turned),
        'target_off_plane_m': float((target_xy - p_release) @ n_turned),
        'flight_s': hit['flight_s'],
        'table_at_height': rows}
