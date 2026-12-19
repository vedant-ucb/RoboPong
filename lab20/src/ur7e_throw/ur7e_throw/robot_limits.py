"""What the real UR7e does to a planned swing: its safety system caps the tool flange speed.

Measured on 2026-11-21 (data/run1.csv and run_heavy.csv, Nov21/throw_2p5m_release_params_v4.yaml,
speed slider at 100 %, compared with tools/compare_throw.py):

* The robot's speed scaling fell from 1.0 to 0.30 during the swing although the slider read 100 %.
* The arm followed the controller exactly (measured speed = reference x scaling, ratio 1.02;
  within 0.001 rad of the planned joint path), so torque and acceleration were not the limit.
* While scaled, the speed of the tool flange (tool0) stayed at 1.35 m/s (spread 1.1 %). The
  speed of any point further out along the tool, the 20 cm ball point included, kept changing.
  This is how UR's "tool speed" safety limit behaves (1.5 m/s is the pendant default; the robot
  keeps a margin under it).
* Ball weight changed nothing (run1 and run_heavy within 0.5 %).

Model, used by the preview, the simulator and the playground: the scaled trajectory controller
plays the planned path at a clock rate

    rate(tau) = min(slider, tool_speed_m_s / |planned flange speed at plan time tau|)

so the arm follows the planned joint path exactly but more slowly wherever the flange would be
faster than the limit. The jaws are fired by path position (fitted_ros' trigger), so they open at
the same place on the path, and the ball comes free opening_delay_seconds of real time later.
"""
import math

import numpy as np

from .fitted_trajectory import ConfigError, forward

MEASURED = {
    'tool_speed_m_s': 1.35,
    'tool_point_m': 0.0,   # distance along the tool z axis from the flange of the speed-limited point
    'slider': 1.0,
}
LIMIT_KEYS = {'enabled', 'tool_speed_m_s', 'tool_point_m', 'slider', 'note'}
STEP_S = 0.001  # plan-time grid for the clock rate


def parse_robot_limits(raw):
    """robot_limits: section of a config -> dict, or None when switched off.

    Missing section: the measured limits apply. `enabled: false` plays the plan as written
    (for a robot whose safety configuration has been raised).
    """
    if raw is None:
        return dict(MEASURED)
    if not isinstance(raw, dict) or set(raw) - LIMIT_KEYS:
        raise ConfigError(f"robot_limits: may only contain {', '.join(sorted(LIMIT_KEYS))}")
    if raw.get('enabled', True) is False:
        return None
    out = dict(MEASURED)
    for key in ('tool_speed_m_s', 'tool_point_m', 'slider'):
        if key in raw:
            try:
                value = float(raw[key])
            except (TypeError, ValueError) as exc:
                raise ConfigError(f'robot_limits.{key} must be a number') from exc
            if not math.isfinite(value):
                raise ConfigError(f'robot_limits.{key} must be finite')
            out[key] = value
    if out['tool_speed_m_s'] <= 0:
        raise ConfigError('robot_limits.tool_speed_m_s must be positive')
    if not 0 < out['slider'] <= 1:
        raise ConfigError('robot_limits.slider must be in (0, 1]')
    return out


def tool_point_velocity(q, qd, point_m=0.0):
    """Velocity (m/s, base frame) of the point point_m along the tool z axis from the flange."""
    _, jac, _, _ = forward(q, max(float(point_m), 1e-9))
    return jac[:3] @ qd


class LimitedPlayback:
    """A plan as the robot plays it under robot_limits. Same interface the sim and checks use.

    Real time t maps to plan time tau(t); positions are the plan's, velocities are scaled by the
    clock rate. command_time is when the arm reaches the plan's jaw-command pose; release_time is
    opening_delay later in real seconds.
    """

    def __init__(self, plan, limits, opening_delay):
        self.plan = plan
        self.limits = dict(limits)
        cap, point, slider = limits['tool_speed_m_s'], limits['tool_point_m'], limits['slider']
        # The clock rate depends only on where the arm is on the plan, so tabulate it over plan
        # time tau and integrate real time t(tau) = integral of dtau / rate(tau) (rate > 0 always).
        taus = np.linspace(0.0, plan.duration, max(int(plan.duration / STEP_S) + 1, 2))
        speeds = np.array([float(np.linalg.norm(tool_point_velocity(*plan.state(x)[:2], point))) for x in taus])
        rates = np.minimum(slider, cap / np.maximum(speeds, 1e-12))
        times = np.concatenate([[0.0], np.cumsum(np.diff(taus) * 0.5 * (1.0 / rates[1:] + 1.0 / rates[:-1]))])
        planned_peak = float(speeds.max())
        self._t = times
        self._tau = taus
        self._rate = rates
        self._rate_dot = np.gradient(self._rate, self._t)
        self.duration = float(self._t[-1])
        self.planned_peak_tool_speed_m_s = planned_peak
        self.min_rate = float(self._rate.min())
        self.limited = self.min_rate < slider - 1e-6
        self.command_time = self.real_time(plan.command_time)
        self.release_time = self.command_time + float(opening_delay)
        self.path_release_time = self.real_time(plan.path_release_time)
        self.sample_period = getattr(plan, 'sample_period', 0.008)

    def __getattr__(self, name):
        # tcp, q_release, qd_release, camera, solved_release, release_offset_range, ...
        return getattr(self.plan, name)

    def plan_time(self, t):
        return float(np.interp(t, self._t, self._tau))

    def real_time(self, tau):
        return float(np.interp(tau, self._tau, self._t))

    def rate(self, t):
        return float(np.interp(t, self._t, self._rate))

    def state(self, t):
        t = float(np.clip(t, 0.0, self.duration))
        tau = self.plan_time(t)
        r = self.rate(t)
        r_dot = float(np.interp(t, self._t, self._rate_dot))
        q, qd, qdd = self.plan.state(tau)
        return q, r * qd, r * r * qdd + r_dot * qd

    @property
    def q(self):
        return self.plan.q

    def ball_velocity(self, t):
        q, qd, _ = self.state(t)
        _, jac, _, _ = forward(q, self.plan.tcp)
        return jac[:3] @ qd

    def sample_times(self, period=None):
        period = self.sample_period if period is None else float(period)
        grid = np.arange(0.0, self.duration, period)
        extra = (0.0, self.command_time, self.release_time, self.duration)
        return np.unique(np.round(np.concatenate([grid, extra]), 6))

    def extrema(self):
        low, high, rates = self.plan.extrema()
        return low, high, rates

    def summary(self):
        q, qd, _ = self.state(self.release_time)
        v = self.ball_velocity(self.release_time)
        planned = self.plan.ball_velocity(self.plan.release_time)
        return {
            'tool_speed_limit_m_s': self.limits['tool_speed_m_s'],
            'slider': self.limits['slider'],
            'planned_peak_tool_speed_m_s': self.planned_peak_tool_speed_m_s,
            'limited': self.limited,
            'min_speed_scaling': self.min_rate,
            'real_duration_s': self.duration,
            'planned_duration_s': float(self.plan.duration),
            'rate_at_release': self.rate(self.release_time),
            'ball_speed_m_s': float(np.linalg.norm(v)),
            'ball_elevation_deg': math.degrees(math.atan2(v[2], math.hypot(v[0], v[1]))),
            'planned_ball_speed_m_s': float(np.linalg.norm(planned)),
            'planned_ball_elevation_deg': math.degrees(math.atan2(planned[2], math.hypot(planned[0], planned[1]))),
        }


def peak_tool_speed(plan, point_m=0.0, step=0.002):
    """Highest planned speed of the limited tool point over the whole swing."""
    best = 0.0
    for t in np.arange(0.0, plan.duration + 1e-12, step):
        q, qd, _ = plan.state(t)
        best = max(best, float(np.linalg.norm(tool_point_velocity(q, qd, point_m))))
    return best


def playback(plan, settings):
    """The plan as the robot will play it, or the plan itself when robot_limits is switched off."""
    limits = settings.get('robot_limits')
    if not limits:
        return plan
    return LimitedPlayback(plan, limits, settings['opening_delay_seconds'])


# Plan to this fraction of the cap so the robot never has to scale (the measured flange speed
# overshot the 1.35 m/s plateau to 1.44 m/s for a moment when scaling first kicked in).
PLAN_MARGIN = 0.97


def fit_speed_to_limit(raw, limits=None, margin=PLAN_MARGIN, iterations=8, joint_margin=0.99):
    """release.speed_m_s at which this release's planned flange speed peaks at margin * the cap.

    Every joint speed scales with release.speed_m_s; the speed-up length does too, which moves the
    start pose a little, so this iterates. It starts slow and also stays under joint_margin * the
    joint speed limit, so a shape whose joints run out first gets the fastest speed they allow.
    Returns (speed_m_s, planned peak flange speed).
    """
    import copy
    from .whip import load_whip_raw
    raw = copy.deepcopy(raw)
    limits = limits or parse_robot_limits(raw.get('robot_limits')) or dict(MEASURED)
    target = margin * limits['tool_speed_m_s']
    joint_limit = float(raw.get('max_joint_speed_rad_s', math.pi)) * joint_margin
    speed = float(raw['release']['speed_m_s'])
    try:
        load_whip_raw(raw)
    except ConfigError:
        speed = 1.0  # e.g. the starting speed is over a joint limit for this shape
    peak = None
    for _ in range(iterations):
        raw['release']['speed_m_s'] = speed
        plan, _ = load_whip_raw(raw)
        peak = peak_tool_speed(plan, limits['tool_point_m'])
        new = min(speed * target / peak, speed * joint_limit / float(np.max(np.abs(plan.qd_release))))
        if abs(new - speed) < 1e-5:
            break
        speed = new
    return round(speed, 6), peak


def scale_swing(raw, k, settings):
    """Slow (k < 1) the swing in raw uniformly: same start pose, path and jaw place, slower clock.

    Joint speeds scale by k (release.speed_m_s * k), acceleration by k^2, and the coasts and
    release_offset_s by 1/k. opening_delay_seconds is the gripper's real delay and stays.
    """
    swing = dict(raw.get('swing') or {})
    accel = float(swing.get('max_joint_acceleration_rad_s2', min(14.8, settings['max_joint_acceleration_rad_s2'])))
    raw['release']['speed_m_s'] = round(float(raw['release']['speed_m_s']) * k, 6)
    swing['max_joint_acceleration_rad_s2'] = round(accel * k * k, 6)
    swing['coast_before_s'] = round(float(swing.get('coast_before_s', 0.005)) / k, 6)
    swing['coast_after_s'] = round(float(swing.get('coast_after_s', 0.03)) / k, 6)
    if swing.get('release_offset_s'):
        swing['release_offset_s'] = round(float(swing['release_offset_s']) / k, 6)
    raw['swing'] = swing
    return accel


def retime_to_limit(raw, limits=None, margin=PLAN_MARGIN):
    """The same swing, slowed uniformly (scale_swing) so its planned flange speed peaks at margin * the cap.

    Flange speed scales exactly with k, so this is one step.
    Returns (new raw config, k, planned peak flange speed after).
    """
    import copy
    from .whip import load_whip_raw
    raw = copy.deepcopy(raw)
    limits = limits or parse_robot_limits(raw.get('robot_limits')) or dict(MEASURED)
    plan, settings = load_whip_raw(raw)
    k = margin * limits['tool_speed_m_s'] / peak_tool_speed(plan, limits['tool_point_m'])
    accel = float((raw.get('swing') or {}).get('max_joint_acceleration_rad_s2',
                                               min(14.8, settings['max_joint_acceleration_rad_s2'])))
    k = min(k, math.sqrt(settings['max_joint_acceleration_rad_s2'] / accel),
            settings['max_joint_speed_rad_s'] / float(np.max(np.abs(plan.qd_release))))
    scale_swing(raw, k, settings)
    new_plan, _ = load_whip_raw(raw)
    return raw, k, peak_tool_speed(new_plan, limits['tool_point_m'])


THROW_LEVEL_KEYS = {'reach_m', 'speed_fraction'}


def resolve_throw_level(raw):
    """A config with a throw_level: block -> the same config with release/swing written out.

    throw_level:
      reach_m: 0.70          # release point distance out from the base (sets release.point_m[0])
      speed_fraction: 0.55   # share of the fastest swing the robot plays unslowed, 0 < f <= 1

    The release speed is first fitted so the planned flange peaks at 97 % of the robot's cap at
    this reach (fit_speed_to_limit, keeping the swing's acceleration), then the whole swing is
    slowed uniformly by speed_fraction (scale_swing). Returns (resolved raw, info dict).
    """
    import copy
    from .whip import load_whip_raw
    raw = copy.deepcopy(raw)
    level = raw.pop('throw_level')
    if not isinstance(level, dict) or set(level) - THROW_LEVEL_KEYS or 'speed_fraction' not in level:
        raise ConfigError('throw_level: needs speed_fraction and may set reach_m')
    try:
        fraction = float(level['speed_fraction'])
        reach = float(level['reach_m']) if 'reach_m' in level else None
    except (TypeError, ValueError) as exc:
        raise ConfigError('throw_level values must be numbers') from exc
    if not (math.isfinite(fraction) and 0.0 < fraction <= 1.0):
        raise ConfigError('throw_level.speed_fraction must be in (0, 1]')
    if 'release' not in raw:
        raise ConfigError('throw_level: needs a release: block to act on')
    if reach is not None:
        if not math.isfinite(reach):
            raise ConfigError('throw_level.reach_m must be finite')
        raw['release']['point_m'] = [reach, *list(raw['release']['point_m'])[1:]]
    limits = parse_robot_limits(raw.get('robot_limits')) or dict(MEASURED)
    speed, _ = fit_speed_to_limit(raw, limits)
    raw['release']['speed_m_s'] = speed
    _, settings = load_whip_raw(raw)
    scale_swing(raw, fraction, settings)
    return raw, {'reach_m': float(raw['release']['point_m'][0]), 'speed_fraction': fraction,
                 'speed_m_s_at_full_fraction': speed, 'speed_m_s': raw['release']['speed_m_s'],
                 'max_joint_acceleration_rad_s2': raw['swing']['max_joint_acceleration_rad_s2']}
