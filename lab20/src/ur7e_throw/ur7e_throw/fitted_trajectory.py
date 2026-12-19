"""Offline V4 motion port. No ROS imports or hardware side effects."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import yaml

from .trajectory import ConfigError, JOINT_NAMES

SOURCE_COMMIT = "80fcac15ffbd04618dca27f216635d8a72bb4ea5"
RELEASE_PHASE = 13.5  # source-frame bracket 61--62, offset from frame 48
FIRST_FRAME, LAST_START_FRAME = 48, 61  # a plan may start at any frame up to the release


def finite(value, label, positive=False):
    if isinstance(value, bool):
        raise ConfigError(f"{label} must be a finite number")
    try:
        x = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{label} must be a finite number") from exc
    if not math.isfinite(x) or (positive and x <= 0):
        raise ConfigError(f"Invalid {label}: {value}")
    return x


def vector(value, label):
    if not isinstance(value, list) or len(value) != 6:
        raise ConfigError(f"{label} needs six values")
    return np.array([finite(x, label) for x in value])


def transform(p, rpy):
    x, y, z = rpy
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = rz @ ry @ rx, p
    return m


PI = math.pi
ORIGINS = [transform(p, r) for p, r in [
    ([0, 0, .1625], [0, 0, 0]), ([0, 0, 0], [PI/2, 0, 0]),
    ([-.425, 0, 0], [0, 0, 0]), ([-.3922, 0, .1333], [0, 0, 0]),
    ([0, -.0997, 0], [PI/2, 0, 0]), ([0, .0996, 0], [PI/2, PI, PI])]]
TOOL = transform([0, 0, 0], [0, -PI/2, -PI/2]) @ transform([0, 0, 0], [PI/2, 0, PI/2])


def forward(q, tcp=.2):
    """Site's nominal base convention (Rz(pi)); geometric [v;omega] Jacobian at ball center."""
    q = np.asarray(q, dtype=float)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ConfigError("FK requires six finite joint positions")
    tcp = finite(tcp, "tcp", True)
    m = transform([0, 0, 0], [0, 0, PI])
    points, axes, links = [], [], [m.copy()]
    for origin, angle in zip(ORIGINS, q):
        m = m @ origin
        points.append(m[:3, 3].copy())
        axes.append(m[:3, 2].copy())
        m = m @ transform([0, 0, 0], [0, 0, angle])
        links.append(m.copy())
    tool = m @ TOOL
    ball = (tool @ np.array([0, 0, tcp, 1]))[:3]
    jacobian = np.column_stack([np.r_[np.cross(z, ball-o), z] for z, o in zip(axes, points)])
    return ball, jacobian, tool, links


class FittedTrajectory:
    def __init__(self, profile_path, duration=13.8, tcp=.2, yaw=0.0, start_frame=FIRST_FRAME, wrist_3_turns=0):
        self.profile_path = Path(profile_path)
        try:
            content = self.profile_path.read_bytes()
            self.profile = json.loads(content)
            raw = self.profile['q']
            if not isinstance(raw, list) or any(not isinstance(row, list) or len(row) != 6 or any(isinstance(v, bool) for v in row) for row in raw):
                raise ValueError('Expected numeric six-joint arrays')
            self.q = np.array(raw, dtype=float)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ConfigError(f"Invalid fitted profile: {exc}") from exc
        if self.q.shape != (24, 6) or not np.isfinite(self.q).all():
            raise ConfigError("Profile needs 24 finite six-joint poses")
        if self.profile.get('frames') != list(range(48, 72)):
            raise ConfigError("Expected source frames 48 through 71")
        self.profile_sha256 = hashlib.sha256(content).hexdigest()
        # start_frame > 48 drops the leading frames (e.g. 56 = skip lift/fold and start at
        # the unfold). The first kept pose becomes a start from rest (zero v/a), exactly
        # like frame 48 is in the full path; every later pose is unchanged.
        if isinstance(start_frame, bool) or start_frame != int(start_frame) or \
                not FIRST_FRAME <= int(start_frame) <= LAST_START_FRAME:
            raise ConfigError(f"start_frame must be an integer from {FIRST_FRAME} to {LAST_START_FRAME}")
        self.start_frame = int(start_frame)
        self.q = self.q[self.start_frame - FIRST_FRAME:]
        self.segments = len(self.q) - 1
        self.duration = finite(duration, "duration", True)
        self.dt = self.duration / self.segments
        self.tcp = finite(tcp, "tcp", True)
        self.yaw = finite(yaw, "yaw")
        self.q[:, 0] += self.yaw
        # Whole turns of wrist_3 are the same physical pose; choosing the branch avoids
        # winding the gripper cable on the way to the start pose.
        if isinstance(wrist_3_turns, bool) or wrist_3_turns not in (-1, 0, 1):
            raise ConfigError("wrist_3_turns must be -1, 0 or 1")
        self.wrist_3_turns = int(wrist_3_turns)
        self.q[:, 5] += 2*PI*self.wrist_3_turns
        v, a = np.zeros_like(self.q), np.zeros_like(self.q)
        v[1:-1] = (self.q[2:]-self.q[:-2])/2
        a[1:-1] = self.q[2:]-2*self.q[1:-1]+self.q[:-2]
        c = []
        for i in range(self.segments):
            p0, p1, v0, v1, a0, a1 = self.q[i], self.q[i+1], v[i], v[i+1], a[i], a[i+1]
            d = p1-p0
            c.append(np.array([p0, v0, a0/2,
                10*d-6*v0-4*v1-1.5*a0+.5*a1,
                -15*d+8*v0+7*v1+1.5*a0-a1,
                6*d-3*v0-3*v1-.5*a0+.5*a1]))
        self.coefficients = np.array(c)

    @property
    def release_time(self):
        return (RELEASE_PHASE - (self.start_frame - FIRST_FRAME))*self.dt

    def state(self, t):
        t = finite(t, "time")
        u = np.clip(t/self.dt, 0, self.segments)
        i = min(self.segments - 1, int(u))
        x = u-i
        c = self.coefficients[i]
        values = [np.polynomial.polynomial.polyval(x, np.polynomial.polynomial.polyder(c, n, axis=0))/self.dt**n for n in range(3)]
        if t < 0 or t > self.duration:
            values[1:] = [np.zeros(6), np.zeros(6)]
        return tuple(values)

    def sample_times(self, period=.004):
        period = finite(period, "sample period", True)
        if self.duration/period > 250000:
            raise ConfigError("Export would exceed 250000 samples")
        return np.unique(np.r_[np.arange(0, self.duration, period), np.arange(self.segments + 1)*self.dt, self.release_time, self.duration])

    def extrema(self):
        """Find polynomial stationary points; do not miss peaks between sampling instants."""
        lo, hi = np.full(6, np.inf), np.full(6, -np.inf)
        peaks = np.zeros((3, 6))
        for c in self.coefficients:
            for j in range(6):
                for order in range(4):
                    poly = np.polynomial.polynomial.polyder(c[:, j], order)
                    derivative = np.polynomial.polynomial.polyder(poly)
                    roots = np.polynomial.polynomial.polyroots(derivative)
                    xs = [0., 1.] + [r.real for r in roots if abs(r.imag)<1e-8 and 0<r.real<1]
                    vals = np.polynomial.polynomial.polyval(xs, poly)/self.dt**order
                    if order == 0:
                        lo[j], hi[j] = min(lo[j], min(vals)), max(hi[j], max(vals))
                    else:
                        peaks[order-1, j] = max(peaks[order-1, j], max(abs(vals)))
        return lo, hi, peaks


def load_settings(path):
    try:
        d = yaml.safe_load(Path(path).read_text())
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(str(exc)) from exc
    if not isinstance(d, dict) or d.get('joint_names') != JOINT_NAMES:
        raise ConfigError("Config joint_names must match UR joint order")
    try:
        for name in ['duration_seconds', 'sample_period_seconds', 'tcp_offset_m', 'mount_height_m', 'max_joint_speed_rad_s', 'max_joint_acceleration_rad_s2', 'start_tolerance_rad', 'tracking_tolerance_rad']:
            d[name] = finite(d[name], name, True)
        d['yaw_rad'] = finite(d['yaw_rad'], 'yaw_rad')
        d['start_frame'] = d.get('start_frame', FIRST_FRAME)
        d['wrist_3_turns'] = d.get('wrist_3_turns', 0)
        d['opening_delay_seconds'] = finite(d['opening_delay_seconds'], 'opening_delay_seconds')
        if d['opening_delay_seconds'] < 0:
            raise ConfigError("Opening delay cannot be negative")
        d['position_min_rad'] = vector(d['position_min_rad'], 'position_min_rad')
        d['position_max_rad'] = vector(d['position_max_rad'], 'position_max_rad')
    except (KeyError, TypeError) as exc:
        raise ConfigError(f"Missing/malformed setting: {exc}") from exc
    if 'gripper' in d:
        from dataclasses import asdict
        from .grip import parse_gripper_config
        try:
            d['gripper'] = asdict(parse_gripper_config(d['gripper']))
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
    if 'transit' in d:
        from .fitted_transit import parse_transit
        d['transit'] = parse_transit(d['transit'])
    if np.any(d['position_min_rad'] >= d['position_max_rad']):
        raise ConfigError("Position limits must be ordered")
    if d['max_joint_speed_rad_s'] > PI:
        raise ConfigError("Speed limit exceeds nominal 180 deg/s UR7e ceiling")
    return d


# Rounding allowance on the speed and acceleration limits. The RL policy clips joints to exactly
# the limit (pi rad/s), and float rounding or the spline between clipped knots then lands up to
# ~7e-4 rad/s over it, which failed real throws at random distances (2026-12-09). A real excess
# (e.g. 0.02 rad/s at a 1.70 m bin) is far above this.
LIMIT_TOLERANCE = 1e-3


def validate(plan, settings):
    lo, hi, peaks = plan.extrema()
    errors = []
    for j, name in enumerate(JOINT_NAMES):
        if lo[j] < settings['position_min_rad'][j] or hi[j] > settings['position_max_rad'][j]:
            errors.append(f"{name}: polynomial position exceeds bounds")
        if peaks[0, j] > settings['max_joint_speed_rad_s'] + LIMIT_TOLERANCE:
            errors.append(f"{name}: peak speed {peaks[0,j]:.3f} exceeds configured limit")
        if peaks[1, j] > settings['max_joint_acceleration_rad_s2'] + LIMIT_TOLERANCE:
            errors.append(f"{name}: peak acceleration {peaks[1,j]:.3f} exceeds configured limit")
    min_z = min(forward(plan.state(t)[0], plan.tcp)[0][2] for t in np.linspace(0, plan.duration, 1001)) + settings['mount_height_m']
    if min_z <= .02:
        errors.append("Sampled TCP reaches world floor")
    if plan.release_time < settings['opening_delay_seconds']:
        errors.append("Opening command would precede trajectory start")
    if errors:
        raise ConfigError('; '.join(errors))
    return {'position_min_rad': lo.tolist(), 'position_max_rad': hi.tolist(), 'peak_speed_rad_s': peaks[0].tolist(), 'peak_acceleration_rad_s2': peaks[1].tolist(), 'peak_jerk_rad_s3': peaks[2].tolist(), 'sampled_min_tcp_world_z_m': min_z}


def execution_fingerprint(plan, settings):
    fields = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in settings.items()
              if k not in ('hardware_review', 'start_frame', 'wrist_3_turns', 'robot_limits')}
    fields = {'settings': fields, 'plan': {'profile_sha256': plan.profile_sha256, 'duration_seconds': plan.duration, 'tcp_offset_m': plan.tcp, 'yaw_rad': plan.yaw}}
    if plan.start_frame != FIRST_FRAME:  # full-path hashes stay as they were
        fields['plan']['start_frame'] = plan.start_frame
    if plan.wrist_3_turns:
        fields['plan']['wrist_3_turns'] = plan.wrist_3_turns
    return hashlib.sha256(json.dumps(fields, sort_keys=True, allow_nan=False).encode()).hexdigest()


def check_start(positions, velocities, target, tolerance):
    p, v = np.asarray(positions, dtype=float), np.asarray(velocities, dtype=float)
    if p.shape != (6,) or v.shape != (6,) or not np.isfinite(p).all() or not np.isfinite(v).all():
        raise ConfigError("Need six finite live positions and velocities")
    # No modulo-2pi wrapping: preserve cable winding / controller coordinate branch.
    if np.max(abs(p-target)) > tolerance:
        raise ConfigError("Robot is not at the reviewed start pose")
    if np.max(abs(v)) > .05:
        raise ConfigError("Robot must be stationary before starting")


def release_summary(plan, settings):
    q, qd, _ = plan.state(plan.release_time)
    ball, jac, _, _ = forward(q, plan.tcp)
    velocity = jac[:3] @ qd
    return {'nominal_separation_seconds': plan.release_time,
            'planned_open_command_seconds': plan.release_time-settings['opening_delay_seconds'],
            'delay_seconds_assumed': settings['opening_delay_seconds'],
            'position_reference_base_m': ball.tolist(), 'velocity_reference_base_m_s': velocity.tolist(),
            'speed_m_s': float(np.linalg.norm(velocity)),
            'elevation_deg': math.degrees(math.atan2(velocity[2], math.hypot(*velocity[:2]))),
            'joint_velocity_rad_s': qd.tolist(),
            'event_is_diagnostic_only': True}
