"""Grip model for a Robotiq Hand-E holding a single 40 mm ball.

Pure functions only (no ROS, no sockets) so the preview and the tests can use them.

Hand-E facts used here (Robotiq spec; verify against your unit):
  * 50 mm total stroke. POS request 0 = fully open, 255 = fully closed, ~0.2 mm/count.
  * FOR request 0..255 maps to roughly 20..185 N of grip force. It only acts once the
    fingers stall on an object short of the requested position.
  * SPE request 0..255 maps to roughly 20..150 mm/s.

Strategy: request a width well *inside* the ball (squeeze_mm). A hollow ball flexes,
so the fingers keep pushing until the force reaches the FOR limit and then stall,
reporting "object detected" (OBJ 2) at some width a little under the diameter. Then:
  * stall between ball - accept_below_mm and ball + accept_above_mm -> accepted;
  * fingers reach the request (OBJ 3) -> no ball, ball too small, or ball crushed;
  * stall outside that window -> wrong object.
The request must sit below the window, so reaching it can never look like a ball.
"""

import math
from dataclasses import dataclass

HANDE_MIN_FORCE_N = 20.0
HANDE_MAX_FORCE_N = 185.0
HANDE_MIN_SPEED_MM_S = 20.0
HANDE_MAX_SPEED_MM_S = 150.0
GRAVITY = (0.0, 0.0, -9.81)

# UR7e uses the UR5e standard DH parameters.
_UR_D = (0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996)
_UR_A = (0.0, -0.425, -0.3922, 0.0, 0.0, 0.0)
_UR_ALPHA = (math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0)


@dataclass(frozen=True)
class GripperConfig:
    ball_diameter_mm: float = 40.0
    squeeze_mm: float = 4.0
    accept_below_mm: float = 3.0
    accept_above_mm: float = 1.5
    force: int = 0
    speed: int = 255
    stroke_mm: float = 50.0
    open_count: int = 0
    closed_count: int = 255
    ball_mass_kg: float = 0.0027
    friction: float = 0.3
    safety_factor: float = 2.0
    tool_length_m: float = 0.14
    release_open_mm: float = 3.0
    # Cradle release: jaw width to open to during the acceleration. Wider than the ball
    # so the fingers stop gripping, narrow enough that the side fingers still guide it.
    cradle_open_width_mm: float = 45.0
    # False = dry_throw sends NO gripper command at all (no connection, no open/close):
    # the jaws stay exactly as they are for the whole run.
    enabled: bool = True


def _number(raw, key, default, label):
    value = raw.get(key, default)
    if value is None or isinstance(value, bool):
        raise ValueError(f"{label}.{key} must be a number, not {value!r}")
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}.{key} must be a number, not {value!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{label}.{key} must be finite")
    return value


def _count(raw, key, default, label):
    value = _number(raw, key, default, label)
    if value != int(value) or not 0 <= value <= 255:
        raise ValueError(f"{label}.{key} must be an integer in 0..255")
    return int(value)


def parse_gripper_config(raw, label="gripper"):
    """Build a GripperConfig from the YAML `gripper:` mapping (missing keys use defaults)."""
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must be a YAML mapping")
    for removed in ("open_latency_s", "open_speed_mm_s"):
        if removed in raw:
            raise ValueError(f"{label}.{removed} was removed (no gripper delay "
                             "compensation any more). Delete that line.")
    d = GripperConfig()
    if "object_width_mm" in raw:
        # object_width_mm is the general name: the width of whatever the jaws hold, measured
        # across the jaws. ball_diameter_mm is the older name for the same value.
        width = _number(raw, "object_width_mm", None, label)
        if "ball_diameter_mm" in raw and _number(raw, "ball_diameter_mm", None, label) != width:
            raise ValueError(f"{label}: object_width_mm and ball_diameter_mm disagree; keep only object_width_mm")
        raw = {**{k: v for k, v in raw.items() if k != "object_width_mm"}, "ball_diameter_mm": width}
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError(f"{label}.enabled must be true or false, not {enabled!r}")
    config = GripperConfig(
        enabled=enabled,
        ball_diameter_mm=_number(raw, "ball_diameter_mm", d.ball_diameter_mm, label),
        squeeze_mm=_number(raw, "squeeze_mm", d.squeeze_mm, label),
        accept_below_mm=_number(raw, "accept_below_mm", d.accept_below_mm, label),
        accept_above_mm=_number(raw, "accept_above_mm", d.accept_above_mm, label),
        force=_count(raw, "force", d.force, label),
        speed=_count(raw, "speed", d.speed, label),
        stroke_mm=_number(raw, "stroke_mm", d.stroke_mm, label),
        open_count=_count(raw, "open_count", d.open_count, label),
        closed_count=_count(raw, "closed_count", d.closed_count, label),
        ball_mass_kg=_number(raw, "ball_mass_kg", d.ball_mass_kg, label),
        friction=_number(raw, "friction", d.friction, label),
        safety_factor=_number(raw, "safety_factor", d.safety_factor, label),
        tool_length_m=_number(raw, "tool_length_m", d.tool_length_m, label),
        release_open_mm=_number(raw, "release_open_mm", d.release_open_mm, label),
        # Default: 5 mm wider than the ball, capped at the stroke (only used in cradle mode).
        cradle_open_width_mm=_number(
            raw, "cradle_open_width_mm",
            min(_number(raw, "ball_diameter_mm", d.ball_diameter_mm, label) + 5.0,
                _number(raw, "stroke_mm", d.stroke_mm, label)),
            label),
    )
    for key in ("ball_diameter_mm", "stroke_mm", "ball_mass_kg", "friction",
                "safety_factor", "tool_length_m", "accept_below_mm", "accept_above_mm",
                "release_open_mm"):
        if getattr(config, key) <= 0.0:
            name = "object_width_mm" if key == "ball_diameter_mm" else key
            raise ValueError(f"{label}.{name} must be greater than zero")
    if config.closed_count <= config.open_count:
        raise ValueError(f"{label}.closed_count must be greater than open_count")
    if config.squeeze_mm <= config.accept_below_mm:
        # The request must lie below the accept window, so the fingers stall on a
        # real ball before reaching it, and reaching it always means "no good ball".
        raise ValueError(f"{label}.squeeze_mm must be greater than accept_below_mm")
    if config.squeeze_mm >= config.ball_diameter_mm:
        raise ValueError(f"{label}.squeeze_mm must be smaller than the object width")
    if config.ball_diameter_mm + config.accept_above_mm > config.stroke_mm:
        raise ValueError(
            f"A {config.ball_diameter_mm:g} mm object (+{config.accept_above_mm:g} mm accept window) "
            f"does not fit the {config.stroke_mm:g} mm Hand-E stroke"
        )
    if not config.ball_diameter_mm < config.cradle_open_width_mm <= config.stroke_mm:
        raise ValueError(f"{label}.cradle_open_width_mm must be wider than the object and at "
                         f"most the {config.stroke_mm:g} mm stroke")
    return config


# ---- width <-> POS count (linear between the calibrated open/closed counts) ----

def width_to_count(width_mm, gc):
    fraction = 1.0 - width_mm / gc.stroke_mm
    count = gc.open_count + fraction * (gc.closed_count - gc.open_count)
    return int(round(min(max(count, gc.open_count), gc.closed_count)))


def count_to_width(count, gc):
    fraction = (count - gc.open_count) / (gc.closed_count - gc.open_count)
    return gc.stroke_mm * (1.0 - fraction)


def cradle_open_count(gc):
    return width_to_count(gc.cradle_open_width_mm, gc)


def release_open_counts(gc):
    # POS counts the jaws must open from the hold position before the ball is free.
    return max(1, math.ceil(gc.release_open_mm * (gc.closed_count - gc.open_count) / gc.stroke_mm))


def grip_target_count(gc):
    return width_to_count(gc.ball_diameter_mm - gc.squeeze_mm, gc)


def grip_summary(gc):
    """One line for the preview: what the jaws will do with this gripper: block."""
    low, high = accept_width_range(gc)
    return (f"object {gc.ball_diameter_mm:g} mm wide; jaws open fully, then are told to close to "
            f"{gc.ball_diameter_mm - gc.squeeze_mm:g} mm (POS {grip_target_count(gc)}); grip accepted "
            f"if they stall between {low:g} and {high:g} mm; force request {gc.force} "
            f"(~{force_request_to_newtons(gc.force):.0f} N), speed {gc.speed} "
            f"(~{speed_request_to_mm_s(gc.speed):.0f} mm/s)")


def accept_width_range(gc):
    return (gc.ball_diameter_mm - gc.accept_below_mm,
            gc.ball_diameter_mm + gc.accept_above_mm)


def grip_accepted(obj_status, contact_count, gc):
    """Decide whether the jaws are holding the intended ball.

    obj_status is the Hand-E OBJ register: 2 = stalled on an object while closing.
    Returns (accepted, measured_width_mm, reason).
    """
    width = count_to_width(contact_count, gc)
    low, high = accept_width_range(gc)
    if obj_status == 3:
        return False, width, (
            f"jaws closed to {width:.1f} mm without stalling: no object, an object narrower "
            f"than {low:.1f} mm, or it gave way (crushed / too soft for FOR {gc.force})"
        )
    if obj_status != 2:
        return False, width, f"unexpected object status OBJ={obj_status}"
    if not low <= width <= high:
        return False, width, (
            f"contact at {width:.1f} mm is outside the accepted "
            f"{low:.1f}-{high:.1f} mm window for a {gc.ball_diameter_mm:g} mm object"
        )
    return True, width, f"holding a {width:.1f} mm object"


# ---- force model ----

def force_request_to_newtons(force_count):
    return HANDE_MIN_FORCE_N + force_count / 255.0 * (HANDE_MAX_FORCE_N - HANDE_MIN_FORCE_N)


def speed_request_to_mm_s(speed_count):
    return HANDE_MIN_SPEED_MM_S + speed_count / 255.0 * (
        HANDE_MAX_SPEED_MM_S - HANDE_MIN_SPEED_MM_S
    )


def arm_points(q, tool_length):
    """[(name, xyz)] for the elbow, wrists, flange and ball (UR DH base frame)."""
    # DH frame origins after joints 1..6: shoulder, elbow, wrist_1, wrist_2, wrist_3,
    # flange. The shoulder is fixed on the base, so it is not returned.
    names = ("shoulder", "elbow", "wrist_1", "wrist_2", "wrist_3", "flange")
    t = [[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]]
    points = []
    for i in range(6):
        ct, st = math.cos(q[i]), math.sin(q[i])
        ca, sa = math.cos(_UR_ALPHA[i]), math.sin(_UR_ALPHA[i])
        link = [
            [ct, -st * ca, st * sa, _UR_A[i] * ct],
            [st, ct * ca, -ct * sa, _UR_A[i] * st],
            [0.0, sa, ca, _UR_D[i]],
            [0.0, 0.0, 0.0, 1.0],
        ]
        t = [[sum(t[r][k] * link[k][c] for k in range(4)) for c in range(4)] for r in range(4)]
        if i >= 1:
            points.append((names[i], [t[r][3] for r in range(3)]))
    points.append(("ball", [t[r][3] + tool_length * t[r][2] for r in range(3)]))
    return points


def _fk_ball(q, tool_length):
    """Ball centre in the base frame: UR DH chain plus tool_length along flange z."""
    t = [[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]]
    for i in range(6):
        ct, st = math.cos(q[i]), math.sin(q[i])
        ca, sa = math.cos(_UR_ALPHA[i]), math.sin(_UR_ALPHA[i])
        link = [
            [ct, -st * ca, st * sa, _UR_A[i] * ct],
            [st, ct * ca, -ct * sa, _UR_A[i] * st],
            [0.0, sa, ca, _UR_D[i]],
            [0.0, 0.0, 0.0, 1.0],
        ]
        t = [[sum(t[r][k] * link[k][c] for k in range(4)) for c in range(4)] for r in range(4)]
    return [t[r][3] + tool_length * t[r][2] for r in range(3)]


def ball_kinematics(config, samples=201):
    """Sample the throw up to release. Returns (times, positions, velocities, accels)."""
    from ur7e_throw.trajectory import _sample_cubic, trajectory_waypoints

    gc = config.gripper
    t0, p0, v0 = trajectory_waypoints(config)[0]
    t1, p1, v1 = trajectory_waypoints(config)[1]
    duration = t1 - t0
    columns = [
        [s[0] for s in _sample_cubic(p0[j], v0[j], p1[j], v1[j], duration, samples)]
        for j in range(6)
    ]
    dt = duration / (samples - 1)
    positions = [_fk_ball([columns[j][k] for j in range(6)], gc.tool_length_m)
                 for k in range(samples)]

    def diff(series):
        out = []
        for k in range(len(series)):
            a, b = max(k - 1, 0), min(k + 1, len(series) - 1)
            out.append([(series[b][i] - series[a][i]) / ((b - a) * dt) for i in range(3)])
        return out

    velocities = diff(positions)
    return dt, positions, velocities, diff(velocities)


def grip_force_model(config):
    """Compare the squeeze the throw needs with the force the Hand-E will apply."""
    gc = config.gripper
    _, _, velocities, accelerations = ball_kinematics(config)
    # Fingers must supply m * (a - g); two friction contacts each give mu * squeeze.
    peak_load_accel = max(
        math.sqrt(sum((a[i] - GRAVITY[i]) ** 2 for i in range(3))) for a in accelerations
    )
    inertial_load_n = gc.ball_mass_kg * peak_load_accel
    required_n = gc.safety_factor * inertial_load_n / (2.0 * gc.friction)
    applied_n = force_request_to_newtons(gc.force)
    release_speed = math.sqrt(sum(v * v for v in velocities[-1]))
    return {
        "release_speed_m_s": release_speed,
        "peak_load_accel_m_s2": peak_load_accel,
        "inertial_load_n": inertial_load_n,
        "required_squeeze_n": required_n,
        "applied_force_n": applied_n,
        "margin": applied_n / required_n,
    }
