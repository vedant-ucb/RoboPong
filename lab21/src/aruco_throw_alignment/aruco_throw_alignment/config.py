import math
from dataclasses import dataclass

import yaml


JOINT_NAMES = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)


class ConfigError(ValueError):
    pass


def _mapping(value, label):
    if not isinstance(value, dict):
        raise ConfigError(f"{label} must be a YAML mapping")
    return value


def _number(value, label):
    if isinstance(value, bool):
        raise ConfigError(f"{label} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{label} must be a finite number") from exc
    if not math.isfinite(result):
        raise ConfigError(f"{label} must be a finite number")
    return result


def _vector(value, length, label):
    if not isinstance(value, list) or len(value) != length:
        raise ConfigError(f"{label} must contain exactly {length} values")
    return [_number(item, f"{label}[{index}]") for index, item in enumerate(value)]


@dataclass(frozen=True)
class AlignmentConfig:
    raw: dict
    joint_names: tuple
    search_pose: tuple
    backswing_pose: tuple

    @property
    def shoulder_index(self):
        return self.joint_names.index("shoulder_pan_joint")


def load_config(path):
    try:
        with open(path, "r", encoding="utf-8") as stream:
            raw = yaml.safe_load(stream)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Could not load {path}: {exc}") from exc

    raw = _mapping(raw, "configuration")
    names = raw.get("joint_names")
    if not isinstance(names, list) or tuple(names) != JOINT_NAMES:
        raise ConfigError(f"joint_names must be exactly {list(JOINT_NAMES)}")

    poses = _mapping(raw.get("poses"), "poses")
    search_pose = tuple(_vector(poses.get("search"), 6, "poses.search"))
    backswing_pose = tuple(_vector(poses.get("backswing"), 6, "poses.backswing"))

    markers = _mapping(raw.get("markers"), "markers")
    dictionary = markers.get("dictionary")
    if not isinstance(dictionary, str) or not dictionary:
        raise ConfigError("markers.dictionary must be a nonempty string")
    if markers.get("corner_refinement", "none") not in ("none", "subpix", "apriltag", "contour"):
        raise ConfigError("markers.corner_refinement must be none, subpix, apriltag or contour")
    targets = markers.get("targets")
    if not isinstance(targets, list) or not targets:
        raise ConfigError("markers.targets must be a nonempty list")
    marker_ids = set()
    for index, target in enumerate(targets):
        target = _mapping(target, f"markers.targets[{index}]")
        marker_id = target.get("id")
        if isinstance(marker_id, bool) or not isinstance(marker_id, int) or marker_id < 0:
            raise ConfigError(f"markers.targets[{index}].id must be a nonnegative integer")
        if marker_id in marker_ids:
            raise ConfigError(f"markers.targets contains duplicate id {marker_id}")
        marker_ids.add(marker_id)
        if _number(target.get("size_m"), f"markers.targets[{index}].size_m") <= 0.0:
            raise ConfigError(f"markers.targets[{index}].size_m must be positive")

    search = _mapping(raw.get("search"), "search")
    minimum = _number(search.get("shoulder_pan_min"), "search.shoulder_pan_min")
    maximum = _number(search.get("shoulder_pan_max"), "search.shoulder_pan_max")
    if minimum >= maximum:
        raise ConfigError("search shoulder minimum must be less than maximum")
    if search.get("initial_direction") not in ("ccw", "cw"):
        raise ConfigError("search.initial_direction must be 'ccw' or 'cw'")
    shoulder = search_pose[0]
    if not minimum <= shoulder <= maximum:
        raise ConfigError("poses.search shoulder_pan_joint is outside the search range")
    for key in ("step_rad", "move_seconds", "timeout_seconds"):
        if _number(search.get(key), f"search.{key}") <= 0.0:
            raise ConfigError(f"search.{key} must be positive")

    _vector(_mapping(raw.get("camera_mount"), "camera_mount").get("translation"), 3,
            "camera_mount.translation")
    _vector(raw["camera_mount"].get("quaternion_xyzw"), 4,
            "camera_mount.quaternion_xyzw")
    _vector(_mapping(raw.get("marker_to_goal"), "marker_to_goal").get("translation"), 3,
            "marker_to_goal.translation")
    _vector(raw["marker_to_goal"].get("quaternion_xyzw"), 4,
            "marker_to_goal.quaternion_xyzw")

    for section in (
        "topics",
        "frames",
        "centering",
        "estimation",
        "geometry",
        "motion",
    ):
        _mapping(raw.get(section), section)

    centering = raw["centering"]
    for key in (
        "gain",
        "max_step_rad",
        "tolerance_rad",
        "timeout_seconds",
        "detection_max_age_seconds",
        "stationary_velocity_rad_s",
    ):
        if _number(centering.get(key), f"centering.{key}") <= 0.0:
            raise ConfigError(f"centering.{key} must be positive")
    stable_frames = centering.get("stable_frames")
    if isinstance(stable_frames, bool) or not isinstance(stable_frames, int) or stable_frames < 1:
        raise ConfigError("centering.stable_frames must be a positive integer")

    estimation = raw["estimation"]
    requested = estimation.get("requested_samples")
    minimum_inliers = estimation.get("minimum_inliers")
    if isinstance(requested, bool) or not isinstance(requested, int) or requested < 2:
        raise ConfigError("estimation.requested_samples must be an integer of at least 2")
    if (
        isinstance(minimum_inliers, bool)
        or not isinstance(minimum_inliers, int)
        or not 2 <= minimum_inliers <= requested
    ):
        raise ConfigError(
            "estimation.minimum_inliers must be an integer between 2 and requested_samples"
        )
    for key in (
        "timeout_seconds",
        "max_reprojection_error_px",
        "outlier_radius_m",
        "max_position_stddev_m",
    ):
        if _number(estimation.get(key), f"estimation.{key}") <= 0.0:
            raise ConfigError(f"estimation.{key} must be positive")

    return AlignmentConfig(raw, tuple(names), search_pose, backswing_pose)
