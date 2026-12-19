"""Generated swing played by fitted_throw on the robot and by the MuJoCo player.

The file stores one release pose and the joint velocity through it. Speed rises
and falls with a half-cosine, so the arm starts and ends at rest and coasts
through the release.
"""
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from .fitted_trajectory import FIRST_FRAME, JOINT_NAMES, ConfigError, forward
from .fitted_transit import parse_transit
from .grip import parse_gripper_config
from .robot_limits import parse_robot_limits

# Same position bounds the reviewed candle configs use. Elbow is the physical
# half-turn limit; the other joints are one full turn either way.
POSITION_MIN = np.array([-2 * math.pi, -2 * math.pi, -2.792527, -2 * math.pi, -2 * math.pi, -2 * math.pi])
# Ball direction allowed at the jaw release: forward, between these angles above horizontal.
RELEASE_ELEVATION_DEG = (0.0, 75.0)
POSITION_MAX = np.array([2 * math.pi, 2 * math.pi, 2.792527, 2 * math.pi, 2 * math.pi, 2 * math.pi])


class WhipThrow:
    """Straight line in joint space through a chosen release velocity."""

    dense_samples = True
    position_release = True

    def __init__(self, q_release, qd_release, accel_time, coast_before, coast_after, decel_time, opening_delay, tcp=0.2,
                 release_offset=0.0):
        self.q_release = np.asarray(q_release, dtype=float)
        self.qd_release = np.asarray(qd_release, dtype=float)
        if self.q_release.shape != (6,) or self.qd_release.shape != (6,) or not np.isfinite(self.q_release).all() or not np.isfinite(self.qd_release).all():
            raise ConfigError('A whip needs six finite release positions and velocities')
        self.accel_time = float(accel_time)
        self.coast_before = float(coast_before)
        self.coast_after = float(coast_after)
        self.decel_time = float(decel_time)
        # The arm path is fixed by q_release/qd_release and the timing: path_release_time is where it
        # passes q_release. The jaws may let go elsewhere on that same path: release_offset seconds
        # later (or earlier), inside the release region where every moving joint is above half of
        # its release speed (the coast plus the faster half of the speed-up and slow-down).
        self.path_release_time = self.accel_time + self.coast_before
        self.duration = self.path_release_time + self.coast_after + self.decel_time
        self.release_offset = float(release_offset)
        self.speed_region = (0.5 * self.accel_time, self.path_release_time + self.coast_after + 0.5 * self.decel_time)
        self.release_time = self.path_release_time + self.release_offset
        self.command_time = self.release_time - float(opening_delay)
        self.tcp = float(tcp)
        self.yaw = 0.0
        self.start_frame = FIRST_FRAME
        self.wrist_3_turns = 0
        self.sample_period = 0.008
        if min(self.accel_time, self.coast_before, self.coast_after, self.decel_time) <= 0 or self.command_time < 0:
            raise ConfigError('Whip timing must be positive and the jaw command must fall after the start')
        if not math.isfinite(self.release_offset):
            raise ConfigError('release_offset_s must be a finite number')
        self._finish()

    def _finish(self):
        """Everything derived from q_release/qd_release and the timing."""
        self.release_pose = self.state(self.command_time)[0]
        self.trigger_pre = self.state(max(0.0, self.command_time - 0.08))[0]
        digest = json.dumps({
            'q': np.round(self.q_release, 8).tolist(), 'qd': np.round(self.qd_release, 8).tolist(),
            'accel': self.accel_time, 'before': self.coast_before, 'after': self.coast_after, 'decel': self.decel_time,
            **({'release_offset': round(self.release_offset, 6)} if self.release_offset else {}),
        }, sort_keys=True)
        self.profile_sha256 = hashlib.sha256(digest.encode()).hexdigest()

    def turn_base(self, delta):
        """The same swing with the whole arm turned delta rad about the base axis (shoulder_pan + delta)."""
        import copy
        turned = copy.copy(self)
        turned.q_release = self.q_release.copy()
        turned.q_release[0] += float(delta)
        turned._finish()
        return turned

    def ball_velocity(self, t):
        q, qd, _ = self.state(t)
        _, jac, _, _ = forward(q, self.tcp)
        return jac[:3] @ qd

    def release_region(self, step=0.001):
        """(earliest, latest) jaw-release times on this path, in plan seconds.

        The contiguous stretch around the path's release point where every moving joint is above
        half its release speed, and the ball would leave moving forward (horizontal velocity within
        90 deg of the release point's) at RELEASE_ELEVATION_DEG above horizontal. Later on the swing
        the ball goes up and back over the robot, so that part is excluded.
        """
        ahead = self.ball_velocity(self.path_release_time)[:2]
        ahead = ahead / max(float(np.linalg.norm(ahead)), 1e-9)

        def usable(t):
            v = self.ball_velocity(t)
            elevation = math.degrees(math.atan2(v[2], math.hypot(v[0], v[1])))
            return float(v[:2] @ ahead) > 0 and RELEASE_ELEVATION_DEG[0] <= elevation <= RELEASE_ELEVATION_DEG[1]
        low, high = self.speed_region
        if not usable(self.path_release_time):
            raise ConfigError('At the release point the ball would not leave forward at '
                              f'{RELEASE_ELEVATION_DEG[0]}-{RELEASE_ELEVATION_DEG[1]} deg; change the release')
        first = last = self.path_release_time
        while first - step >= low and usable(first - step):
            first -= step
        while last + step <= high and usable(last + step):
            last += step
        return first, last

    def check_release_offset(self):
        first, last = self.release_region()
        low, high = first - self.path_release_time, last - self.path_release_time
        if not low - 1e-9 <= self.release_offset <= high + 1e-9:
            raise ConfigError(f'release_offset_s {self.release_offset:+.3f} s is outside the release region '
                              f'[{low:+.3f}, {high:+.3f}] s: there the joints are under half speed, or the '
                              f'ball would not leave forward at {RELEASE_ELEVATION_DEG[0]}-'
                              f'{RELEASE_ELEVATION_DEG[1]} deg')
        return low, high

    @property
    def q(self):
        """Start pose, so the runner's plan.q[0] check works for this swing too."""
        return np.array([self.state(0.0)[0]])

    def _sigma(self, t):
        """Seconds of release-rate motion. Zero at release, rate 1 on the coast."""
        t = float(t)
        accel, before, after, decel = self.accel_time, self.coast_before, self.coast_after, self.decel_time
        coast_end = self.path_release_time + after
        if t <= 0.0:
            return -(before + 0.5 * accel), 0.0, 0.0
        if t < accel:
            phase = t / accel
            rate = 0.5 * (1.0 - math.cos(math.pi * phase))
            position = -(before + 0.5 * accel) + 0.5 * (t - (accel / math.pi) * math.sin(math.pi * phase))
            accel_rate = 0.5 * (math.pi / accel) * math.sin(math.pi * phase)
            return position, rate, accel_rate
        if t < coast_end:
            return -before + (t - accel), 1.0, 0.0
        if t < self.duration:
            tau = t - coast_end
            phase = tau / decel
            rate = 0.5 * (1.0 + math.cos(math.pi * phase))
            position = after + 0.5 * (tau + (decel / math.pi) * math.sin(math.pi * phase))
            accel_rate = -0.5 * (math.pi / decel) * math.sin(math.pi * phase)
            return position, rate, accel_rate
        return after + 0.5 * decel, 0.0, 0.0

    def state(self, t):
        position, rate, accel_rate = self._sigma(float(np.clip(t, 0.0, self.duration)))
        return (
            self.q_release + position * self.qd_release,
            rate * self.qd_release,
            accel_rate * self.qd_release,
        )

    def sample_times(self, period=None):
        period = self.sample_period if period is None else float(period)
        grid = np.arange(0.0, self.duration, period)
        extra = (0.0, self.command_time, self.release_time, self.duration)
        return np.unique(np.round(np.concatenate([grid, extra]), 6))

    def extrema(self):
        """Sigma only increases, so each joint's travel is from its start to its end."""
        start, end = self.state(0.0)[0], self.state(self.duration)[0]
        speed = np.abs(self.qd_release)
        accel_scale = 0.5 * math.pi * max(1.0 / self.accel_time, 1.0 / self.decel_time)
        jerk_scale = 0.5 * (math.pi ** 2) * max(1.0 / self.accel_time ** 2, 1.0 / self.decel_time ** 2)
        return np.minimum(start, end), np.maximum(start, end), np.vstack([speed, speed * accel_scale, speed * jerk_scale])


def _number(raw, key, default, positive=False):
    value = raw.get(key, default)
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f'{key} must be a number') from exc
    if not math.isfinite(value) or (positive and value <= 0):
        raise ConfigError(f'Invalid {key}: {raw.get(key, default)}')
    return value


def _obstacles(raw):
    """Boxes in base_link that the checked route and the swing must stay clear of."""
    if not isinstance(raw, dict) or not raw.get('boxes'):
        raise ConfigError('obstacles needs margin_m and a list of boxes')
    margin = _number(raw, 'margin_m', None)
    boxes = []
    for box in raw['boxes']:
        try:
            size, center = [float(v) for v in box['size']], [float(v) for v in box['center']]
            name = str(box['id'])
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigError('Each obstacle needs id, size and center') from exc
        if len(size) != 3 or len(center) != 3 or min(size) <= 0 or not np.isfinite(size+center).all():
            raise ConfigError(f'Obstacle {name} needs three positive sizes and a three-value center')
        boxes.append({'id': name, 'size': size, 'center': center})
    if margin < 0:
        raise ConfigError('obstacles margin_m cannot be negative')
    return {'margin_m': margin, 'boxes': boxes}


RELEASE_KEYS = {'point_m', 'speed_m_s', 'elevation_deg', 'azimuth_deg',
                'gripper_pitch_rad', 'wrist1_to_elbow_speed_ratio', 'seed_rad'}
SWING_KEYS = {'max_joint_acceleration_rad_s2', 'coast_before_s', 'coast_after_s', 'release_offset_s'}
SOLVED = [0, 1, 2, 3]  # pan, lift, elbow, wrist 1 are solved; wrist 2 and wrist 3 stay at the seed


def is_whip(raw):
    """True for a generated swing: joint-space release, or a release: block solved from task space."""
    return isinstance(raw, dict) and ('release_velocity_rad_s' in raw or 'release' in raw)


def _vector(raw, key, size):
    try:
        values = np.array([float(v) for v in raw[key]])
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f'release.{key} needs {size} numbers') from exc
    if values.shape != (size,) or not np.isfinite(values).all():
        raise ConfigError(f'release.{key} needs {size} finite numbers')
    return values


def _release_matrix(q, tcp):
    ball, jac, _, _ = forward(q, tcp)
    return ball, np.vstack([jac[:3, SOLVED], [0.0, 1.0, 1.0, 1.0]])


def solve_release(release, tcp):
    """Joint release pose and joint velocity from a task-space release.

    Four joints (pan, lift, elbow, wrist 1) meet four conditions: the ball centre at
    release.point_m, and the gripper pitch (lift + elbow + wrist 1) at gripper_pitch_rad.
    The joint velocity then gives the ball velocity from speed/elevation/azimuth, with
    wrist 1 turning at wrist1_to_elbow_speed_ratio times the elbow speed. With only the speed
    changed, every joint speed scales with it. Wrist 2 and wrist 3 keep the seed's values and
    do not move, and the seed also picks the arm branch.
    """
    if not isinstance(release, dict):
        raise ConfigError('release: must be a mapping')
    unknown = set(release) - RELEASE_KEYS
    missing = RELEASE_KEYS - set(release)
    if unknown or missing:
        raise ConfigError(f"release: needs exactly {', '.join(sorted(RELEASE_KEYS))}"
                          + (f"; unknown: {', '.join(sorted(unknown))}" if unknown else '')
                          + (f"; missing: {', '.join(sorted(missing))}" if missing else ''))
    point = _vector(release, 'point_m', 3)
    seed = _vector(release, 'seed_rad', 6)
    speed = _number(release, 'speed_m_s', None, True)
    elevation = math.radians(_number(release, 'elevation_deg', None))
    azimuth = math.radians(_number(release, 'azimuth_deg', None))
    pitch = _number(release, 'gripper_pitch_rad', None)
    ratio = _number(release, 'wrist1_to_elbow_speed_ratio', None)
    q = seed.copy()
    for _ in range(60):
        ball, matrix = _release_matrix(q, tcp)
        residual = np.r_[ball - point, q[1] + q[2] + q[3] - pitch]
        if np.linalg.norm(residual) < 1e-10:
            break
        step = np.linalg.solve(matrix, residual)
        biggest = float(np.max(np.abs(step)))
        q[SOLVED] -= step * min(1.0, 0.3 / biggest) if biggest > 0 else step
    ball, matrix = _release_matrix(q, tcp)
    miss = float(np.linalg.norm(ball - point))
    if miss > 1e-6 or abs(q[1] + q[2] + q[3] - pitch) > 1e-6:
        raise ConfigError(f'release.point_m is out of reach with this gripper pitch '
                          f'(closest {miss*100:.1f} cm away); move the point or change gripper_pitch_rad')
    if np.sign(q[2]) != np.sign(seed[2]) or np.max(np.abs(q - seed)) > math.pi / 2:
        raise ConfigError('The release solution left the seed\'s arm branch (elbow sign or a joint more '
                          'than 90 deg from release.seed_rad); move the point less or update seed_rad')
    if np.linalg.cond(matrix) > 1e3:
        raise ConfigError('The release pose is near a singularity; move release.point_m')
    velocity = speed * np.array([math.cos(elevation) * math.cos(azimuth),
                                 math.cos(elevation) * math.sin(azimuth), math.sin(elevation)])
    rates = np.vstack([matrix[:3], [0.0, 0.0, -ratio, 1.0]])
    if np.linalg.cond(rates) > 1e3:
        raise ConfigError('release.wrist1_to_elbow_speed_ratio leaves no unique joint velocity; change it')
    qd = np.zeros(6)
    qd[SOLVED] = np.linalg.solve(rates, np.r_[velocity, 0.0])
    low, high = POSITION_MIN[SOLVED], POSITION_MAX[SOLVED]
    if np.any(q[SOLVED] < low) or np.any(q[SOLVED] > high):
        raise ConfigError('The release pose is outside the joint position limits (shoulder_pan stays within '
                          '+-2*pi): change release.azimuth_deg or point_m less')
    return q, qd, velocity


def swing_timing(qd, raw_swing, acceleration_limit):
    """Speed-up and slow-down long enough to stay under the acceleration limit, plus the coasts."""
    swing = raw_swing or {}
    if not isinstance(swing, dict) or set(swing) - SWING_KEYS:
        raise ConfigError(f"swing: may only contain {', '.join(sorted(SWING_KEYS))}")
    peak_accel = _number(swing, 'max_joint_acceleration_rad_s2', min(14.8, acceleration_limit), True)
    if peak_accel > acceleration_limit:
        raise ConfigError(f'swing.max_joint_acceleration_rad_s2 {peak_accel} exceeds the limit {acceleration_limit}')
    ramp = math.pi * float(np.max(np.abs(qd))) / (2.0 * peak_accel)
    return (round(ramp, 6), _number(swing, 'coast_before_s', 0.005, True),
            _number(swing, 'coast_after_s', 0.03, True), round(ramp, 6))


def load_whip(config_path, range_m=None, base_angle_deg=None):
    """Return the swing and the settings dict fitted_throw already validates and fingerprints.

    range_m picks a landing distance from the config's throw_ranges: table (default: its default_m).
    base_angle_deg turns the whole throw about the base axis (default: the config's base_angle_deg, 0).
    """
    path = Path(config_path)
    try:
        raw = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(str(exc)) from exc
    return load_whip_raw(raw, range_m, base_angle_deg)


RANGE_KEYS = {'default_m', 'table'}
RANGE_ROW_KEYS = {'range_m', 'reach_m', 'speed_fraction', 'sim_landing_m', 'sim_heading_deg'}


def select_range(raw, range_m=None):
    """A config with a throw_ranges: table -> the same config with a throw_level: for one distance.

    throw_ranges:
      default_m: 1.20                 # used when no range is asked for
      table:                          # landing distance -> the two throw_level knobs
        - {range_m: 0.80, reach_m: 0.600, speed_fraction: 0.3061}
        - ...
    Between rows both knobs are interpolated linearly. Returns (raw, info).
    """
    import copy
    raw = copy.deepcopy(raw)
    block = raw.pop('throw_ranges')
    if not isinstance(block, dict) or set(block) - RANGE_KEYS or not isinstance(block.get('table'), list):
        raise ConfigError('throw_ranges: needs a table: list and may set default_m')
    rows = []
    for row in block['table']:
        if not isinstance(row, dict) or set(row) - RANGE_ROW_KEYS or not {'range_m', 'reach_m', 'speed_fraction'} <= set(row):
            raise ConfigError('each throw_ranges.table row needs range_m, reach_m and speed_fraction')
        rows.append((float(row['range_m']), float(row['reach_m']), float(row['speed_fraction'])))
    rows.sort()
    if len(rows) < 1 or any(b[0] - a[0] <= 0 for a, b in zip(rows, rows[1:])):
        raise ConfigError('throw_ranges.table needs distinct range_m values')
    if range_m is None:
        if 'default_m' not in block:
            raise ConfigError('This config has a throw_ranges: table: choose a distance with --range '
                              f'({rows[0][0]:.2f}-{rows[-1][0]:.2f} m) or set throw_ranges.default_m')
        range_m = block['default_m']
    range_m = float(range_m)
    low, high = rows[0][0], rows[-1][0]
    if not low - 1e-9 <= range_m <= high + 1e-9:
        raise ConfigError(f'--range {range_m:.3f} m is outside this config\'s table ({low:.2f}-{high:.2f} m)')
    ranges = np.array([r[0] for r in rows])
    reach = float(np.interp(range_m, ranges, [r[1] for r in rows]))
    fraction = float(np.interp(range_m, ranges, [r[2] for r in rows]))
    exact = bool(np.any(np.abs(ranges - range_m) < 1e-9))
    raw['throw_level'] = {'reach_m': round(reach, 6), 'speed_fraction': round(fraction, 6)}
    return raw, {'range_m': range_m, 'table_row': exact, 'table_m': [low, high]}


def turn_throw(plan, settings, angle_deg):
    """Turn the whole throw angle_deg about the base axis (positive = counter-clockwise from above).

    Adding the same angle to shoulder_pan at every pose turns the arm rigidly, so the swing, the
    release speed and angle, the landing distance and the flange speed are unchanged; only the
    direction turns. The route's via pose turns with it; the back wall, the listed obstacles and the
    floor stay where they are, and the usual checks then decide whether the turned throw is allowed.
    shoulder_pan may go one full turn either way (+-2*pi), so among angle and angle -+ 360 deg the
    one that keeps the swing inside the limits and starts closest to tuck (least base turning) is used.
    """
    from .fitted_transit import TUCK
    delta = math.radians(float(angle_deg))
    lo, hi = settings['position_min_rad'][0], settings['position_max_rad'][0]
    pans = [plan.state(0.0)[0][0], plan.state(plan.duration)[0][0]]
    via = (settings.get('transit') or {}).get('via_pose_rad')
    if via is not None:
        pans.append(via[0])
    options = [delta + 2 * math.pi * k for k in (-1, 0, 1)
               if all(lo <= p + delta + 2 * math.pi * k <= hi for p in pans)]
    if not options:
        raise ConfigError(f'A {angle_deg:+.1f} deg base angle puts shoulder_pan outside its +-2*pi limits')
    turn = min(options, key=lambda d: abs(pans[0] + d - TUCK[0]))
    turned = plan.turn_base(turn)
    if getattr(plan, 'solved_release', None):
        c, s = math.cos(delta), math.sin(delta)
        v = plan.solved_release['ball_velocity_m_s']
        turned.solved_release = {**plan.solved_release,
                                 'release_position_rad': turned.q_release.tolist(),
                                 'ball_velocity_m_s': [c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]]}
    if isinstance(getattr(plan, 'camera', None), dict) and 'azimuth' in plan.camera:
        turned.camera = {**plan.camera, 'azimuth': plan.camera['azimuth'] + float(angle_deg)}
    settings = dict(settings)
    if via is not None:
        settings['transit'] = {**settings['transit'], 'via_pose_rad': (via[0] + turn, *via[1:])}
    settings['base_angle_deg'] = float(angle_deg)
    turned.base_angle_deg, turned.base_turn_rad = float(angle_deg), turn
    return turned, settings


def load_whip_raw(raw, range_m=None, base_angle_deg=None):
    """load_whip for a config already read into a dict."""
    level = chosen = None
    if isinstance(raw, dict) and 'throw_ranges' in raw:
        if 'throw_level' in raw:
            raise ConfigError('Use throw_ranges: or throw_level:, not both')
        raw, chosen = select_range(raw, range_m)
    elif range_m is not None:
        raise ConfigError('--range needs a config with a throw_ranges: table')
    if isinstance(raw, dict) and 'throw_level' in raw:
        # Two-knob family (reach_m, speed_fraction): write release/swing out, then load as usual.
        from .robot_limits import resolve_throw_level
        raw, level = resolve_throw_level(raw)
    plan, settings = _load_whip_resolved(raw)
    if level is not None and chosen is not None:
        level = {**level, **chosen}
    plan.throw_level = level
    if level is not None:
        settings['throw_level'] = level
    angle = base_angle_deg if base_angle_deg is not None else (raw.get('base_angle_deg', 0.0) if isinstance(raw, dict) else 0.0)
    try:
        angle = float(angle)
    except (TypeError, ValueError) as exc:
        raise ConfigError('base_angle_deg must be a number') from exc
    if not math.isfinite(angle):
        raise ConfigError('base_angle_deg must be finite')
    plan.base_angle_deg, plan.base_turn_rad = 0.0, 0.0
    if angle != 0.0:
        plan, settings = turn_throw(plan, settings, angle)
    return plan, settings


def _load_whip_resolved(raw):
    if not isinstance(raw, dict) or raw.get('joint_names') != list(JOINT_NAMES):
        raise ConfigError('Config joint_names must match UR joint order')
    opening = _number(raw, 'opening_delay_seconds', None)
    if opening < 0:
        raise ConfigError('Opening delay cannot be negative')
    tcp = _number(raw, 'tcp_offset_m', 0.2, True)
    speed_limit = _number(raw, 'max_joint_speed_rad_s', math.pi, True)
    if speed_limit > math.pi:
        raise ConfigError('Speed limit exceeds nominal 180 deg/s UR7e ceiling')
    accel_limit = _number(raw, 'max_joint_acceleration_rad_s2', 15.0, True)
    solved = None
    if 'release' in raw:
        joint_keys = ('release_position_rad', 'release_velocity_rad_s', 'accel_time_s',
                      'coast_before_s', 'coast_after_s', 'decel_time_s')
        if any(k in raw for k in joint_keys):
            raise ConfigError(f"Use either release:/swing: or {', '.join(joint_keys)}, not both")
        q_release, qd_release, velocity = solve_release(raw['release'], tcp)
        fastest = int(np.argmax(np.abs(qd_release)))
        if abs(qd_release[fastest]) > speed_limit:
            raise ConfigError(f'This release needs {JOINT_NAMES[fastest]} at {abs(qd_release[fastest]):.3f} rad/s, '
                              f'over the {speed_limit:.3f} rad/s limit: lower release.speed_m_s or '
                              'change elevation_deg or wrist1_to_elbow_speed_ratio')
        timing = swing_timing(qd_release, raw.get('swing'), accel_limit)
        solved = {'release_position_rad': q_release.tolist(), 'release_velocity_rad_s': qd_release.tolist(),
                  'ball_velocity_m_s': velocity.tolist(), 'accel_time_s': timing[0],
                  'coast_before_s': timing[1], 'coast_after_s': timing[2], 'decel_time_s': timing[3]}
    else:
        if 'release_position_rad' not in raw or 'release_velocity_rad_s' not in raw:
            raise ConfigError('A generated swing needs release_position_rad and release_velocity_rad_s, '
                              'or a release: block')
        q_release, qd_release = raw['release_position_rad'], raw['release_velocity_rad_s']
        timing = (_number(raw, 'accel_time_s', None, True), _number(raw, 'coast_before_s', None, True),
                  _number(raw, 'coast_after_s', None, True), _number(raw, 'decel_time_s', None, True))
    swing = raw.get('swing') if 'release' in raw else raw
    offset = _number(swing or {}, 'release_offset_s', 0.0)
    plan = WhipThrow(q_release, qd_release, *timing, opening, tcp, offset)
    plan.release_offset_range = plan.check_release_offset()
    plan.solved_release = solved
    plan.sample_period = _number(raw, 'sample_period_seconds', 0.008, True)
    plan.camera = raw.get('camera')
    try:
        gripper = asdict(parse_gripper_config(raw.get('gripper'))) if raw.get('gripper') else None
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    settings = {
        'joint_names': list(JOINT_NAMES),
        'opening_delay_seconds': opening,
        'start_tolerance_rad': _number(raw, 'start_tolerance_rad', 0.05, True),
        'tracking_tolerance_rad': _number(raw, 'tracking_tolerance_rad', 0.35, True),
        'sample_period_seconds': plan.sample_period,
        'tcp_offset_m': plan.tcp,
        'mount_height_m': _number(raw, 'mount_height_m', 0.72, True),
        'max_joint_speed_rad_s': speed_limit,
        'max_joint_acceleration_rad_s2': accel_limit,
        'position_min_rad': np.array(raw.get('position_min_rad', POSITION_MIN), dtype=float),
        'position_max_rad': np.array(raw.get('position_max_rad', POSITION_MAX), dtype=float),
        'yaw_rad': 0.0,
    }
    if gripper is not None:
        settings['gripper'] = gripper
    if raw.get('transit') is not None:
        settings['transit'] = parse_transit(raw['transit'])
    if raw.get('obstacles') is not None:
        settings['obstacles'] = _obstacles(raw['obstacles'])
    # How the real robot plays the swing (safety tool-speed cap, measured 2026-11-21); see robot_limits.py.
    settings['robot_limits'] = parse_robot_limits(raw.get('robot_limits'))
    if isinstance(raw.get('hardware_review'), dict):
        settings['hardware_review'] = raw['hardware_review']
    return plan, settings
