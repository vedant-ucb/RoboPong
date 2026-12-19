"""Aim the RL policy at a point in base_link, such as the ArUco tag lab21 publishes.

The policy takes a bin as (distance from the base axis, angle from +x) and was trained to land
the ball there on the sim floor: the ball centre 0.02 m above the floor, which is
z = 0.02 - 0.9 = -0.88 m in base_link (the sim mounts the robot 0.9 m up). The sim's x and y
are base_link's, the same frames ur7e_throw.aim uses for the family throws.

A tag on that floor is the bin itself: distance = hypot(x, y), angle = atan2(y, x).
Any angle: the throw is planar, so the swing learned in the trained band (-8 to +12 deg) is
turned about the base axis to the target's angle (nominal.policy_theta). Only the distance is
limited to the trained range; the route checks still refuse unsafe directions.

A tag at another height is not. The policy's ball would come down through the tag's height
before or after it reaches the floor bin. The difference is taken from the ball flight model
of ur7e_throw.aim (drag, Magnus, spin damping; it matches the contact sim to 0.2-0.5 cm):

    crossing(bin) ~= bin + fly(release, z_tag) - fly(release, z_floor)

and the bin is moved until that crossing is the tag (a few fixed-point steps). The first term
is what the policy was trained to hit, so the model only supplies the height correction.

A tag below the sim floor (the real floor can sit lower than the sim's 0.9 m mount) works the
same way: the policy swing is unchanged and the model carries the ball on down its falling arc
from the trained floor crossing to the tag height, so the bin comes in toward the robot. Down to
MAX_BELOW_FLOOR_M under the trained floor is accepted; lower is treated as a bad tag estimate.

A height policy (rl.train --height: three inputs, distance, angle and bin height) was trained on
raised bins itself. It gets the tag's height directly (sim world z = base_link z + 0.9) and no
model correction.

No ROS imports. Needs the sim's Python (mujoco, numpy) like the rest of rl/.
"""
import math

import numpy as np

from rl import mdp, nominal as nom
from ur7e_throw.aim import GRASP_OFFSET_M, SIM_FLOOR_Z, fly
from ur7e_throw.fitted_trajectory import ConfigError, forward

SIM_MOUNT_Z = 0.9
# The policy's own floor accuracy is ~0.6 cm median; aim to well inside that.
TOLERANCE_M = 0.001
MAX_STEPS = 8
# How far under the trained floor a tag may sit. The extra fall is pure ball flight (drag, Magnus),
# which the model matches to well under a centimetre; past this a tag estimate is more likely wrong.
MAX_BELOW_FLOOR_M = 0.25


def polar(xy):
    """(distance m, angle deg) of a base_link (x, y)."""
    return float(math.hypot(xy[0], xy[1])), float(math.degrees(math.atan2(xy[1], xy[0])))


def cup_at(distance, angle_deg, z_m=None):
    theta = math.radians(float(angle_deg))
    cup = {'distance_m': float(distance), 'theta_rad': theta,
           'xy_m': np.array([distance * math.cos(theta), distance * math.sin(theta)])}
    if z_m is not None:
        cup['z_m'] = float(z_m)
    return cup


def is_height_policy(policy):
    """True for a policy trained with rl.train --height (inputs: distance, angle, bin height)."""
    return policy.w1.shape[0] == 3


def in_trained_range(distance, angle_deg):
    """'' if the policy can throw to this bin, else why not. Only the distance is limited: any
    base angle works, the swing's plane is turned to it (nominal.policy_theta)."""
    del angle_deg
    if not nom.DISTANCE_MIN_M <= distance <= nom.DISTANCE_MAX_M:
        return (f'distance {distance:.3f} m is outside the trained range '
                f'{nom.DISTANCE_MIN_M:.2f} to {nom.DISTANCE_MAX_M:.2f} m')
    return ''


def policy_swing(policy, distance, angle_deg, z_m=None):
    """The policy's mean swing for this bin (the commanded joint tape the robot would play)."""
    cup = cup_at(distance, angle_deg, z_m)
    action, _ = policy.mean(cup)
    swing, error = mdp.commanded_swing(cup, action, None)
    if swing is None:
        raise ConfigError(error)
    return swing, cup, np.asarray(action, dtype=float)


def release_of(swing):
    """(position, velocity, spin) of the ball centre at the swing's release, base_link."""
    from rl.watch import commanded_state
    q, qd, _ = commanded_state(swing, float(swing['plan'].release_time))
    ball, jac, _, _ = forward(q, GRASP_OFFSET_M)
    return np.asarray(ball, float), jac[:3] @ qd, jac[3:] @ qd


def height_shift(swing, z):
    """Model crossing at z minus model crossing at the sim floor, (dx, dy). None if it never gets to z."""
    p, v, w = release_of(swing)
    at_z, tof_z = fly(p, v, w, z)
    at_floor, _ = fly(p, v, w, SIM_FLOOR_Z)
    if at_z is None or at_floor is None:
        return None, None
    return np.asarray(at_z) - np.asarray(at_floor), tof_z


def aim_policy(policy, target):
    """(distance, angle_deg, info) of the bin to give the policy so the ball comes down through target.

    target: (x, y, z) in base_link, metres. Raises ConfigError if the bin it needs is outside the
    range the policy was trained on, or the ball never comes down through z.
    """
    x, y, z = (float(c) for c in target)
    if not all(math.isfinite(c) for c in (x, y, z)):
        raise ConfigError('The target position must be finite')
    if z < SIM_FLOOR_Z - MAX_BELOW_FLOOR_M:
        raise ConfigError(f'Target z {z:+.3f} m is more than {MAX_BELOW_FLOOR_M * 100:.0f} cm below the floor the '
                          f'policy was trained on ({SIM_FLOOR_Z:+.2f} m): check the tag estimate')
    goal = np.array([x, y])
    if is_height_policy(policy) and z >= SIM_FLOOR_Z:
        return _aim_height_policy(policy, goal, z)
    # Below the floor a height policy throws its floor bin (z_m = 0) and the model does the rest.
    floor_z_m = 0.0 if is_height_policy(policy) else None
    bin_xy = goal.copy()
    shift = np.zeros(2)
    flight = None
    for step in range(MAX_STEPS):
        distance, angle = polar(bin_xy)
        why = in_trained_range(distance, angle)
        if why:
            raise ConfigError(f'The bin needed for this target is not one the policy was trained on: {why}')
        swing, cup, action = policy_swing(policy, distance, angle, floor_z_m)
        shift, flight = height_shift(swing, z)
        if shift is None:
            raise ConfigError(f'The policy throw for {distance:.2f} m never comes down through z {z:+.3f} m')
        predicted = bin_xy + shift
        error = goal - predicted
        if float(np.linalg.norm(error)) < TOLERANCE_M:
            break
        bin_xy = bin_xy + error
    else:
        raise ConfigError(f'Aiming did not settle in {MAX_STEPS} steps (last error '
                          f'{float(np.linalg.norm(error)) * 100:.1f} cm)')
    distance, angle = polar(bin_xy)
    p, v, _ = release_of(swing)
    return distance, angle, {
        'target_m': [x, y, z],
        'target_distance_m': polar(goal)[0],
        'target_bearing_deg': polar(goal)[1],
        'bin_m': bin_xy.tolist(),
        'height_shift_m': shift.tolist(),
        'steps': step + 1,
        'flight_s': flight,
        'release_point_m': p.tolist(),
        'release_speed_m_s': float(np.linalg.norm(v)),
        'release_elevation_deg': float(math.degrees(math.atan2(v[2], math.hypot(v[0], v[1])))),
        'swing': swing,
        'cup': cup,
        'action': action,
        'z_m': floor_z_m,
    }


def _aim_height_policy(policy, goal, z):
    """A height policy aims at the tag itself: bin = tag, bin height = tag z in the sim world."""
    z_m = max(z + SIM_MOUNT_Z, 0.0)
    if not nom.Z_MIN_M <= z_m <= nom.Z_MAX_M:
        raise ConfigError(f'Tag height {z_m:.2f} m above the floor is outside the height policy\'s '
                          f'{nom.Z_MIN_M:.1f} to {nom.Z_MAX_M:.1f} m')
    distance, angle = polar(goal)
    why = in_trained_range(distance, angle)
    if why:
        raise ConfigError(f'The tag is not a bin the policy was trained on: {why}')
    swing, cup, action = policy_swing(policy, distance, angle, z_m)
    p, v, _ = release_of(swing)
    _, flight = fly(p, v, np.zeros(3), z)
    return distance, angle, {
        'target_m': [goal[0], goal[1], z],
        'target_distance_m': distance,
        'target_bearing_deg': angle,
        'bin_m': goal.tolist(),
        'height_shift_m': [0.0, 0.0],
        'steps': 1,
        'flight_s': flight if flight is not None else float('nan'),
        'release_point_m': p.tolist(),
        'release_speed_m_s': float(np.linalg.norm(v)),
        'release_elevation_deg': float(math.degrees(math.atan2(v[2], math.hypot(v[0], v[1])))),
        'swing': swing,
        'cup': cup,
        'action': action,
        'z_m': z_m,
    }


def describe(info):
    """Printable lines for an aim_policy result."""
    x, y, z = info['target_m']
    dx, dy = info['height_shift_m']
    lines = [
        f'Target (base_link): x {x:+.3f}  y {y:+.3f}  z {z:+.3f} m, {info["target_distance_m"]:.3f} m from the '
        f'base axis at {info["target_bearing_deg"]:+.1f} deg',
        f'Policy bin: --distance {info["cup"]["distance_m"]:.4f} --angle {math.degrees(info["cup"]["theta_rad"]):+.2f}',
    ]
    if info.get('z_m') is not None and z >= SIM_FLOOR_Z:
        lines.append(f'  Height policy: bin height {info["z_m"]:.3f} m above the floor (no model correction).')
    elif math.hypot(dx, dy) > 0.0005:
        lines.append(f'  The tag is {(z - SIM_FLOOR_Z) * 100:+.1f} cm from the trained floor height, so the bin is '
                     f'moved {math.hypot(dx, dy) * 100:.1f} cm (the ball crosses the tag height '
                     f'{"before" if dx * x + dy * y < 0 else "after"} the floor bin).')
    if z < SIM_FLOOR_Z - 0.005:
        lines.append(f'  Below the trained floor: the last {(SIM_FLOOR_Z - z) * 100:.1f} cm of fall is extrapolated '
                     f'with the ball flight model.')
    lines.append(f'  Ball centre leaves at {info["release_speed_m_s"]:.2f} m/s, {info["release_elevation_deg"]:.1f} deg up, '
                 f'{info["flight_s"]:.2f} s to the tag height.')
    return lines
