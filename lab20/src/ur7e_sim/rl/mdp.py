"""NP-Throw's dynamical system, on this robot's swing.

The paper (Mustafa et al., arXiv:2609.00771, Sec. IV-A) plans offline. The policy emits joint
jerk at 20 Hz. The joint state is integrated with their discrete double-integrator (Eq. 4)
and clipped to the velocity and acceleration limits. The reward is their weighted sum.

Two adaptations, both forced by this lab setup:

* The paper throws from a tray on a UR5e with the safety limits off (5 m/s at the tool).
  This arm grasps the ball and is capped at 1.35 m/s flange speed, pi rad/s joint speed
  and 14.8 rad/s^2 joint acceleration. The initial trajectory is the v6 family swing aimed
  at the cup. The base is turned to that aim and then held, so a left or right bin is a
  rotation of one planar throw. The action is a jerk residual on lift, elbow, and wrist 1.
  Wrist 2 and wrist 3 stay at the seed, which keeps the release in that plane.
* Their basket counts a hit inside 0.25 m, half the basket width. The target here is a
  10 cm bin, so a hit is a landing inside 5 cm. The reward weights are unchanged.
"""
import math

import numpy as np

from rl.nominal import (
    CUP_RADIUS_M, JOINT_ACCEL_RAD_S2, JOINT_SPEED_RAD_S, load_nominal, prior_fraction,
    prior_reach)
from rl import nominal as nom

POLICY_HZ = 20.0
DT = 1.0 / POLICY_HZ
# Lift, elbow, wrist 1. Pan aims the plane; wrists 2 and 3 stay put, as in the v6 swing.
ACTIVE = np.array([1, 2, 3])
N_MODES = 4
# Residual jerk coefficients, rad/s^3. Small next to the swing's own jerk so the search
# stays inside the clipped limits.
JERK_SCALE = 25.0

# Sec. IV-A4. The kernel steepness `a` is not printed. 20 1/m makes their bump fall off
# across the 5 cm half-width of the 10 cm bin.
W_LIVE = 10.0
W_POSITION = -1.0
W_VELOCITY = 10.0
W_SUCCESS = 100.0
# The paper prints w_qdot = -100 and then says the penalties are scaled to the success
# term so they do not swamp the throw. Unscaled, that weight is about -300 per step on
# this swing and hides the bin. The factor 0.01 is that scaling.
W_SPEED = -1.0
W_ACCEL = -0.1
W_JERK = -0.01
KERNEL_A = 20.0


def n_coeffs():
    return len(ACTIVE) * N_MODES


def residual_jerk(coeffs, n_steps):
    """Sine series on the three active joints. `coeffs` is (3, n_modes), rad/s^3."""
    t = np.arange(n_steps) * DT
    duration = max(n_steps * DT, DT)
    jerk = np.zeros((n_steps, 3))
    for mode in range(N_MODES):
        shape = np.sin((mode + 1) * math.pi * t / duration)
        jerk += coeffs[:, mode] * shape[:, None]
    return jerk


def integrate(nominal, jerk):
    """Eq. 4 applied to the residual, added to the family swing, then clipped.

    A zero residual reproduces the family swing. The residual is integrated from the start
    of the swing, so the pose at step 0 is unchanged. Velocity and acceleration clips are
    the paper's; the numbers are this robot's.
    """
    q = np.array([row[0] for row in nominal])
    qd = np.array([row[1] for row in nominal])
    qdd = np.array([row[2] for row in nominal])
    out_q, out_qd, out_qdd = q.copy(), qd.copy(), qdd.copy()
    delta_q = np.zeros(3)
    delta_qd = np.zeros(3)
    delta_qdd = np.zeros(3)
    for i, step in enumerate(jerk[:-1]):
        delta_q = delta_q + delta_qd * DT + 0.5 * delta_qdd * DT ** 2 + (1.0 / 6.0) * step * DT ** 3
        delta_qd = delta_qd + delta_qdd * DT + 0.5 * step * DT ** 2
        delta_qdd = delta_qdd + step * DT
        nxt = i + 1
        out_q[nxt, ACTIVE] = q[nxt, ACTIVE] + delta_q
        out_qd[nxt, ACTIVE] = np.clip(qd[nxt, ACTIVE] + delta_qd, -JOINT_SPEED_RAD_S, JOINT_SPEED_RAD_S)
        out_qdd[nxt, ACTIVE] = np.clip(qdd[nxt, ACTIVE] + delta_qdd, -JOINT_ACCEL_RAD_S2, JOINT_ACCEL_RAD_S2)
        delta_qd = out_qd[nxt, ACTIVE] - qd[nxt, ACTIVE]
        delta_qdd = out_qdd[nxt, ACTIVE] - qdd[nxt, ACTIVE]
    return out_q, out_qd, out_qdd


def _kernel(distance):
    return 1.0 / (math.exp(KERNEL_A * distance) + math.exp(-KERNEL_A * distance))


def _reward(position, velocity, target, thrown, qdd, jerk, joint_qd):
    """Paper reward. The speed penalty is on the joints after release, not on the ball."""
    error = float(np.linalg.norm(position - target))
    speed = float(np.linalg.norm(velocity))
    towards = 0.0
    if speed > 1e-6 and error > 1e-6:
        towards = float(np.dot(velocity, target - position) / (speed * error))
    success = 1.0 if thrown and error <= CUP_RADIUS_M else 0.0
    live = 1.0 if position[2] > 0.0 else 0.0
    return (
        W_LIVE * live * thrown
        + W_POSITION * error
        + W_VELOCITY * towards
        + W_SUCCESS * success * _kernel(error)
        + W_SPEED * float(np.linalg.norm(joint_qd)) * thrown
        + W_ACCEL * float(np.linalg.norm(qdd))
        + W_JERK * float(np.linalg.norm(jerk))
    )


PAN = 0
WRIST_HOLD = np.array([4, 5])


def hold_plane(q, qd, qdd, pan):
    """Hold the base at one angle and freeze wrists 2 and 3 at the seed."""
    q = np.array(q, dtype=float, copy=True)
    qd = np.array(qd, dtype=float, copy=True)
    qdd = np.array(qdd, dtype=float, copy=True)
    q[:, PAN] = float(pan)
    qd[:, PAN] = 0.0
    qdd[:, PAN] = 0.0
    q[:, WRIST_HOLD] = q[0, WRIST_HOLD]
    qd[:, WRIST_HOLD] = 0.0
    qdd[:, WRIST_HOLD] = 0.0
    return q, qd, qdd


_PLANE = {}


def plane_basis(distance, z_m=0.0):
    """One planar family swing for this distance, solved straight ahead.

    A different bin angle reuses these lift, elbow, and wrist 1 knots and only changes
    the base angle. The cached azimuth is where that straight throw lands. `z_m` raises
    the release toward a bin above the floor; zero is the floor swing.
    """
    reach, fraction = prior_reach(distance), prior_fraction(distance)
    z_key = round(float(z_m or 0.0), 2)
    key = (round(reach, 6), round(fraction, 6), z_key)
    cached = _PLANE.get(key)
    if cached is not None:
        return cached, None
    plan, error = load_nominal(reach, fraction, 0.0, z_key)
    if plan is None:
        return None, error
    times = np.arange(0.0, plan.duration, DT)
    if times.size < 2:
        return None, 'swing shorter than one policy step'
    whip = [plan.state(float(t)) for t in times]
    q = np.array([row[0] for row in whip])
    qd = np.array([row[1] for row in whip])
    qdd = np.array([row[2] for row in whip])
    pan = float(plan.q_release[0])
    q, qd, qdd = hold_plane(q, qd, qdd, pan)
    release_at = int(np.argmin(np.abs(times - plan.release_time)))
    position, velocity = nom._STATE['scene'].release_state(q[release_at], qd[release_at])
    from playground import drag_flight
    landing, _ = drag_flight(position, velocity)
    from ur7e_throw.robot_limits import tool_point_velocity
    flange = max(float(np.linalg.norm(tool_point_velocity(q[i], qd[i], 0.0))) for i in range(len(times)))
    cached = {
        'plan': plan,
        'times': times,
        'q': q,
        'qd': qd,
        'qdd': qdd,
        'whip_q': np.array([row[0] for row in whip]),
        'whip_qd': np.array([row[1] for row in whip]),
        'whip_qdd': np.array([row[2] for row in whip]),
        'release_index': release_at,
        'pan': pan,
        'azimuth': math.atan2(landing[1], landing[0]),
        'flange_peak_m_s': flange,
    }
    _PLANE[key] = cached
    return cached, None


def commanded_swing(cup, coeffs, calib):
    """Family throw in one vertical plane, plus the jerk residual.

    The base is `plane_pan` for the whole swing. Left and right bins use the same
    lift, elbow, and wrist 1 motion. `calib` is unused; the aim comes from where the
    straight planar throw lands. Adding `delta_*` onto `plan.state(t)` matches `q` at
    the 20 Hz knots, and the plane joints are held exactly at every sample.
    """
    del calib
    basis, error = plane_basis(cup['distance_m'], cup.get('z_m', 0.0))
    if basis is None:
        return None, error
    nominal = list(zip(basis['q'], basis['qd'], basis['qdd']))
    coeffs = np.asarray(coeffs, dtype=float).reshape(len(ACTIVE), N_MODES) * JERK_SCALE
    jerk = residual_jerk(coeffs, basis['times'].size)
    q, qd, qdd = integrate(nominal, jerk)
    pan = basis['pan'] + (float(cup['theta_rad']) - basis['azimuth'])
    q, qd, qdd = hold_plane(q, qd, qdd, pan)
    return {
        'plan': basis['plan'],
        'times': basis['times'],
        'q': q,
        'qd': qd,
        'qdd': qdd,
        'jerk': jerk,
        'delta_q': q - basis['whip_q'],
        'delta_qd': qd - basis['whip_qd'],
        'delta_qdd': qdd - basis['whip_qdd'],
        'release_index': basis['release_index'],
        'flange_peak_m_s': basis['flange_peak_m_s'],
        'plane_pan': pan,
        'plane_wrist': q[0, WRIST_HOLD].copy(),
    }, None


def episode(cup, coeffs, calib):
    """One offline plan: family swing plus the jerk residual, then the ball's drag flight."""
    swing, error = commanded_swing(cup, coeffs, calib)
    if swing is None:
        return {'ok': False, 'error': error, 'cup': cup}
    target = np.array([cup['xy_m'][0], cup['xy_m'][1], max(float(cup.get('z_m', 0.0) or 0.0), 0.02)])
    times = swing['times']
    q, qd, qdd, jerk = swing['q'], swing['qd'], swing['qdd'], swing['jerk']
    release_at = swing['release_index']
    scene = nom._STATE['scene']
    total = 0.0
    for i in range(len(times)):
        position, velocity = scene.release_state(q[i], qd[i])
        # The ball is still in the hand on the release step. The speed penalty starts
        # on the follow-through, which is what the paper damps after the object leaves.
        thrown = 1.0 if i > release_at else 0.0
        total += _reward(position, velocity, target, thrown, qdd[i], jerk[i], qd[i])
    landing, release_position, _, path = _flight_from(q[release_at], qd[release_at])
    previous = release_position
    for point in path:
        velocity = (point - previous) / 0.02
        total += _reward(point, velocity, target, 1.0, np.zeros(6), np.zeros(3), np.zeros(6))
        previous = point
    if cup.get('z_m'):
        miss = float(np.min(np.linalg.norm(path - target, axis=1)))
    else:
        miss = float(np.linalg.norm(landing[:2] - target[:2]))
    total += W_SUCCESS * _kernel(miss)
    return {
        'ok': True,
        'cup': cup,
        'miss_m': miss,
        'in_cup': miss <= CUP_RADIUS_M,
        'return': float(total),
        'landing_m': landing,
        'flange_peak_m_s': swing['flange_peak_m_s'],
        'joint_peak_rad_s': float(np.max(np.abs(qd))),
        'accel_peak_rad_s2': float(np.max(np.abs(qdd))),
        'release_index': release_at,
    }


def _flight_from(q, qd):
    position, velocity = nom._STATE['scene'].release_state(q, qd)
    from playground import drag_flight
    landing, path = drag_flight(position, velocity)
    return np.asarray(landing, dtype=float), np.asarray(position, dtype=float), np.asarray(velocity, dtype=float), path


def worker_episode(spec):
    return episode(spec['cup'], spec['coeffs'], spec['calib'])
