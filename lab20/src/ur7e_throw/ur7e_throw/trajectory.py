import math
from dataclasses import dataclass
from pathlib import Path

import yaml


JOINT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

POSE_NAMES = ["backswing", "release", "follow_through"]


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class ThrowConfig:
    poses: dict
    approach_seconds: float
    backswing_to_release_seconds: float
    release_to_follow_through_seconds: float
    max_joint_speed: float
    max_joint_acceleration: float
    start_tolerance: float
    position_min: list
    position_max: list


def _finite_float(value, label):
    if value is None or isinstance(value, bool):
        raise ConfigError(f"{label} must be a number, not {value!r}")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{label} must be a number, not {value!r}") from exc
    if not math.isfinite(result):
        raise ConfigError(f"{label} must be finite")
    return result


def _six_values(value, label):
    if not isinstance(value, list) or len(value) != len(JOINT_NAMES):
        raise ConfigError(f"{label} must contain exactly six values")
    return [_finite_float(item, f"{label}[{index}]") for index, item in enumerate(value)]


def load_config(path):
    config_path = Path(path)
    try:
        raw = yaml.safe_load(config_path.read_text())
    except OSError as exc:
        raise ConfigError(f"Could not read {config_path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {config_path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigError("Configuration must be a YAML mapping")
    if raw.get("joint_names") != JOINT_NAMES:
        raise ConfigError("joint_names must match the documented UR7e joint order")

    raw_poses = raw.get("poses")
    if not isinstance(raw_poses, dict):
        raise ConfigError("poses must be a YAML mapping")
    poses = {name: _six_values(raw_poses.get(name), f"poses.{name}") for name in POSE_NAMES}

    timing = raw.get("timing", {})
    limits = raw.get("limits", {})
    if not isinstance(timing, dict) or not isinstance(limits, dict):
        raise ConfigError("timing and limits must be YAML mappings")

    position_min = _six_values(limits.get("position_min"), "limits.position_min")
    position_max = _six_values(limits.get("position_max"), "limits.position_max")
    for index, name in enumerate(JOINT_NAMES):
        if position_min[index] >= position_max[index]:
            raise ConfigError(f"Invalid position limits for {name}")
        for pose_name in POSE_NAMES:
            value = poses[pose_name][index]
            if not position_min[index] <= value <= position_max[index]:
                raise ConfigError(
                    f"poses.{pose_name} places {name} at {value:.4f}, outside "
                    f"[{position_min[index]:.4f}, {position_max[index]:.4f}]"
                )

    config = ThrowConfig(
        poses=poses,
        approach_seconds=_finite_float(timing.get("approach_seconds"), "timing.approach_seconds"),
        backswing_to_release_seconds=_finite_float(
            timing.get("backswing_to_release_seconds"),
            "timing.backswing_to_release_seconds",
        ),
        release_to_follow_through_seconds=_finite_float(
            timing.get("release_to_follow_through_seconds"),
            "timing.release_to_follow_through_seconds",
        ),
        max_joint_speed=_finite_float(limits.get("max_joint_speed"), "limits.max_joint_speed"),
        max_joint_acceleration=_finite_float(
            limits.get("max_joint_acceleration"),
            "limits.max_joint_acceleration",
        ),
        start_tolerance=_finite_float(limits.get("start_tolerance"), "limits.start_tolerance"),
        position_min=position_min,
        position_max=position_max,
    )

    positive_values = {
        "timing.approach_seconds": config.approach_seconds,
        "timing.backswing_to_release_seconds": config.backswing_to_release_seconds,
        "timing.release_to_follow_through_seconds": config.release_to_follow_through_seconds,
        "limits.max_joint_speed": config.max_joint_speed,
        "limits.max_joint_acceleration": config.max_joint_acceleration,
        "limits.start_tolerance": config.start_tolerance,
    }
    for label, value in positive_values.items():
        if value <= 0.0:
            raise ConfigError(f"{label} must be greater than zero")

    validate_motion(config)
    return config


def release_velocity(config):
    total_time = config.backswing_to_release_seconds + config.release_to_follow_through_seconds
    return [
        (end - start) / total_time
        for start, end in zip(config.poses["backswing"], config.poses["follow_through"])
    ]


def trajectory_waypoints(config):
    start_time = 0.1
    release_time = start_time + config.backswing_to_release_seconds
    end_time = release_time + config.release_to_follow_through_seconds
    zero = [0.0] * len(JOINT_NAMES)
    return [
        (start_time, config.poses["backswing"], zero),
        (release_time, config.poses["release"], release_velocity(config)),
        (end_time, config.poses["follow_through"], zero),
    ]


def _sample_cubic(p0, v0, p1, v1, duration, samples=201):
    for sample in range(samples):
        time = duration * sample / (samples - 1)
        u = time / duration
        position = (
            (2.0 * u**3 - 3.0 * u**2 + 1.0) * p0
            + (u**3 - 2.0 * u**2 + u) * duration * v0
            + (-2.0 * u**3 + 3.0 * u**2) * p1
            + (u**3 - u**2) * duration * v1
        )
        velocity = (
            (6.0 * u * u - 6.0 * u) * p0 / duration
            + (3.0 * u * u - 4.0 * u + 1.0) * v0
            + (-6.0 * u * u + 6.0 * u) * p1 / duration
            + (3.0 * u * u - 2.0 * u) * v1
        )
        acceleration = (
            (12.0 * u - 6.0) * p0 / (duration * duration)
            + (6.0 * u - 4.0) * v0 / duration
            + (-12.0 * u + 6.0) * p1 / (duration * duration)
            + (6.0 * u - 2.0) * v1 / duration
        )
        yield position, velocity, acceleration


def motion_peaks(config):
    peak_speed = [0.0] * len(JOINT_NAMES)
    peak_acceleration = [0.0] * len(JOINT_NAMES)
    waypoints = trajectory_waypoints(config)
    for segment in range(len(waypoints) - 1):
        t0, positions0, velocities0 = waypoints[segment]
        t1, positions1, velocities1 = waypoints[segment + 1]
        duration = t1 - t0
        for joint in range(len(JOINT_NAMES)):
            for position, velocity, acceleration in _sample_cubic(
                positions0[joint],
                velocities0[joint],
                positions1[joint],
                velocities1[joint],
                duration,
            ):
                if not config.position_min[joint] <= position <= config.position_max[joint]:
                    raise ConfigError(
                        f"Cubic trajectory places {JOINT_NAMES[joint]} at {position:.4f}, outside "
                        f"[{config.position_min[joint]:.4f}, {config.position_max[joint]:.4f}]"
                    )
                peak_speed[joint] = max(peak_speed[joint], abs(velocity))
                peak_acceleration[joint] = max(peak_acceleration[joint], abs(acceleration))
    return peak_speed, peak_acceleration


def approach_peaks(current_positions, config):
    if len(current_positions) != len(JOINT_NAMES):
        raise ConfigError("Current robot state must contain exactly six joint positions")
    current = [
        _finite_float(value, f"current_positions[{index}]")
        for index, value in enumerate(current_positions)
    ]
    duration = config.approach_seconds
    # Rest-to-rest cubic interpolation has these analytical peaks.
    speeds = [
        1.5 * abs(target - start) / duration
        for start, target in zip(current, config.poses["backswing"])
    ]
    accelerations = [
        6.0 * abs(target - start) / (duration * duration)
        for start, target in zip(current, config.poses["backswing"])
    ]
    return speeds, accelerations


def validate_peaks(peak_speed, peak_acceleration, config, label):
    errors = []
    for index, name in enumerate(JOINT_NAMES):
        if peak_speed[index] > config.max_joint_speed:
            errors.append(
                f"{name} peak speed {peak_speed[index]:.3f} rad/s exceeds "
                f"{config.max_joint_speed:.3f} rad/s"
            )
        if peak_acceleration[index] > config.max_joint_acceleration:
            errors.append(
                f"{name} peak acceleration {peak_acceleration[index]:.3f} rad/s^2 exceeds "
                f"{config.max_joint_acceleration:.3f} rad/s^2"
            )
    if errors:
        raise ConfigError(f"Unsafe {label}:\n  " + "\n  ".join(errors))


def validate_motion(config):
    peak_speed, peak_acceleration = motion_peaks(config)
    validate_peaks(peak_speed, peak_acceleration, config, "configured trajectory")
