"""The v6 swing used as the initial joint trajectory.

NP-Throw plans a trajectory from the target with no hand-written shape. On this robot the
flange is capped at 1.35 m/s, and the Nov21 range family is the set of swings that already
fit under that cap. The policy starts from that swing and changes it with joint jerk, which
is the paper's action.
"""
import copy
import math
import re
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import playground as pg  # noqa: E402
from ur7e_throw.fitted_trajectory import ConfigError  # noqa: E402
from ur7e_throw.robot_limits import MEASURED, peak_tool_speed  # noqa: E402
from ur7e_throw.whip import load_whip_raw  # noqa: E402

PACKAGE = ROOT.parent / 'ur7e_throw'
TEMPLATE_PATH = PACKAGE / 'config' / 'Nov21' / 'throw_within_cap_v6_elev32.yaml'
FAMILY_DIR = PACKAGE / 'config' / 'range_v6'

TOOL_SPEED_M_S = MEASURED['tool_speed_m_s']
JOINT_SPEED_RAD_S = math.pi
JOINT_ACCEL_RAD_S2 = 14.8

DISTANCE_MIN_M = 0.80
DISTANCE_MAX_M = 1.70
THETA_MIN_RAD = math.radians(-8.0)
THETA_MAX_RAD = math.radians(12.0)


def policy_theta(theta_rad):
    """The bin angle the policy is shown: the target angle, clipped to the trained band.

    The throw is planar: the policy only shapes lift, elbow and wrist 1, and the base is held
    at one pan for the whole swing, which mdp.commanded_swing sets from the *actual* target
    angle. Turning the base turns the landing point about the base axis by the same angle at
    the same distance (gravity is vertical), so a swing learned at an angle inside the band
    throws to any other angle once the plane is turned. Showing the network an angle it never
    saw would only extrapolate it (its output moves up to 0.2 of its range at 90 deg, against
    0.03 across the whole band), so outside the band it sees the nearest band edge.
    """
    return min(max(float(theta_rad), THETA_MIN_RAD), THETA_MAX_RAD)
# Bin centre above the floor. The capped swing's apex is about 1.5 m, so a target
# between there and Z_MAX_M is drawn anyway and the prior aims at the highest reachable arc.
Z_MIN_M = 0.0
Z_MAX_M = 2.0
HEIGHT_BLEND_M = 1.5
FRACTION_MIN = 0.20
FRACTION_MAX = 1.0
# 10 cm bin. The paper counts a hit inside half the basket width, so the ball centre
# must land within 5 cm of the bin centre.
BIN_RADIUS_M = 0.05
CUP_RADIUS_M = BIN_RADIUS_M

_STATE = {}


def _family_table():
    rows = []
    for path in FAMILY_DIR.glob('throw_range_*.yaml'):
        match = re.search(r'throw_range_(\d)p(\d{2})m', path.name)
        text = path.read_text()
        speed = re.search(r'of ([0-9.]+) m/s, the fastest', text)
        if match is None or speed is None:
            raise ConfigError(f'{path.name} is not a range_v6 level')
        raw = yaml.safe_load(text)
        rows.append((
            float(match.group(1) + '.' + match.group(2)),
            float(raw['throw_level']['reach_m']),
            float(raw['throw_level']['speed_fraction']),
            float(speed.group(1)),
        ))
    rows.sort()
    table = np.array(rows, dtype=float)
    return table[:, 0], table[:, 1], table[:, 2], table[:, 3]


DISTANCES, REACHES, FRACTIONS, FULL_SPEEDS = _family_table()


def prior_reach(distance):
    return float(np.interp(distance, DISTANCES, REACHES))


def prior_fraction(distance):
    return float(np.interp(distance, DISTANCES, FRACTIONS))


def full_speed(reach):
    return float(np.interp(reach, REACHES, FULL_SPEEDS))


def wrap_pi(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _template():
    raw = yaml.safe_load(TEMPLATE_PATH.read_text())
    raw.pop('throw_level', None)
    return raw


def build_raw(template, reach, fraction, yaw, z_m=0.0):
    """Family swing aimed along yaw, at `fraction` of the capped release speed.

    `z_m` raises the release and its elevation toward the highest pose this seed can
    still solve. Zero leaves the floor throw unchanged.
    """
    fraction = float(np.clip(fraction, FRACTION_MIN, FRACTION_MAX))
    raw = copy.deepcopy(template)
    release = raw['release']
    y0, z0 = release['point_m'][1], release['point_m'][2]
    cosine, sine = math.cos(yaw), math.sin(yaw)
    release['point_m'] = [cosine * reach - sine * y0, sine * reach + cosine * y0, z0]
    z_m = float(z_m or 0.0)
    if z_m > 1e-6:
        blend = min(1.0, z_m / HEIGHT_BLEND_M)
        release['point_m'][2] = z0 + blend * (0.45 - z0)
        elev = float(release['elevation_deg'])
        release['elevation_deg'] = elev + blend * (70.0 - elev)
    release['azimuth_deg'] = float(release['azimuth_deg']) + math.degrees(yaw)
    seed = list(release['seed_rad'])
    seed[0] = wrap_pi(template['release']['seed_rad'][0] + yaw)
    release['seed_rad'] = seed
    via = list(raw['transit']['via_pose_rad'])
    via[0] = wrap_pi(template['transit']['via_pose_rad'][0] + yaw)
    raw['transit']['via_pose_rad'] = via
    release['speed_m_s'] = round(full_speed(reach) * fraction, 6)
    swing = dict(raw['swing'])
    accel = min(float(template['swing']['max_joint_acceleration_rad_s2']), JOINT_ACCEL_RAD_S2)
    swing['max_joint_acceleration_rad_s2'] = round(accel * fraction * fraction, 6)
    swing['coast_before_s'] = round(float(template['swing']['coast_before_s']) / fraction, 6)
    swing['coast_after_s'] = round(float(template['swing']['coast_after_s']) / fraction, 6)
    raw['swing'] = swing
    return raw


def sample_cup(rng, height=False):
    distance = float(rng.uniform(DISTANCE_MIN_M, DISTANCE_MAX_M))
    theta = float(rng.uniform(THETA_MIN_RAD, THETA_MAX_RAD))
    cup = {
        'distance_m': distance,
        'theta_rad': theta,
        'xy_m': np.array([distance * math.cos(theta), distance * math.sin(theta)]),
    }
    if height:
        cup['z_m'] = float(rng.uniform(Z_MIN_M, Z_MAX_M))
    return cup


def init_worker():
    _STATE['scene'] = pg.Scene()
    _STATE['template'] = _template()


def load_nominal(reach, fraction, yaw, z_m=0.0):
    """Solve one capped swing. Returns the plan, or an error string."""
    z_m = float(z_m or 0.0)
    fraction = float(np.clip(fraction, FRACTION_MIN, FRACTION_MAX))
    if z_m > 1e-6:
        blend = min(1.0, z_m / HEIGHT_BLEND_M)
        fraction = float(np.clip(fraction * (1.0 + blend), FRACTION_MIN, FRACTION_MAX))
    try:
        raw = build_raw(_STATE['template'], reach, fraction, yaw, z_m)
        plan, _ = load_whip_raw(raw)
        peak = peak_tool_speed(plan, 0.0, step=0.02)
        qd_peak = float(np.max(np.abs(plan.qd_release)))
        if peak > TOOL_SPEED_M_S or qd_peak > JOINT_SPEED_RAD_S:
            scale = min(TOOL_SPEED_M_S / max(peak, 1e-9), JOINT_SPEED_RAD_S / max(qd_peak, 1e-9))
            fraction = float(np.clip(fraction * scale * 0.97, FRACTION_MIN, FRACTION_MAX))
            raw = build_raw(_STATE['template'], reach, fraction, yaw, z_m)
            plan, _ = load_whip_raw(raw)
            peak = peak_tool_speed(plan, 0.0, step=0.02)
    except ConfigError as exc:
        return None, str(exc)
    plan.flange_peak_m_s = float(peak)
    plan.commanded_fraction = fraction
    plan.yaml = raw
    return plan, None


def landing_of(plan):
    q, qd, _ = plan.state(plan.release_time)
    position, velocity = _STATE['scene'].release_state(q, qd)
    landing, path = pg.drag_flight(position, velocity)
    return np.asarray(landing, dtype=float), np.asarray(position, dtype=float), np.asarray(velocity, dtype=float), path


def bias_rad(distance, calib):
    return float(np.interp(distance, calib['distance_m'], calib['bias_rad']))


def aim_yaw(distance, theta, calib):
    """Base yaw that puts the family's landing ray on the cup."""
    return theta - bias_rad(distance, calib)


def measure_bias(distance):
    plan, error = load_nominal(prior_reach(distance), prior_fraction(distance), 0.0)
    if plan is None:
        raise ConfigError(error)
    landing, _, _, _ = landing_of(plan)
    return math.atan2(landing[1], landing[0])
