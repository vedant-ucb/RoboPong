from pathlib import Path

import pytest
import yaml

from ur7e_throw.trajectory import (
    approach_peaks,
    ConfigError,
    JOINT_NAMES,
    load_config,
    motion_peaks,
    validate_peaks,
)


def valid_config():
    return {
        "joint_names": JOINT_NAMES,
        "poses": {
            "backswing": [0.0] * 6,
            "release": [0.1] * 6,
            "follow_through": [0.2] * 6,
        },
        "timing": {
            "approach_seconds": 8.0,
            "backswing_to_release_seconds": 3.0,
            "release_to_follow_through_seconds": 2.0,
        },
        "limits": {
            "max_joint_speed": 1.0,
            "max_joint_acceleration": 1.0,
            "start_tolerance": 0.1,
            "position_min": [-6.283185] * 6,
            "position_max": [6.283185] * 6,
        },
    }


def write_config(tmp_path, config):
    path = Path(tmp_path) / "throw.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def test_loads_and_samples_valid_config(tmp_path):
    config = load_config(write_config(tmp_path, valid_config()))
    speeds, accelerations = motion_peaks(config)
    assert len(speeds) == 6
    assert len(accelerations) == 6
    assert max(speeds) < config.max_joint_speed
    assert max(accelerations) < config.max_joint_acceleration


def test_rejects_uncaptured_pose(tmp_path):
    raw = valid_config()
    raw["poses"]["release"][2] = None
    with pytest.raises(ConfigError, match="must be a number"):
        load_config(write_config(tmp_path, raw))


def test_rejects_position_outside_limits(tmp_path):
    raw = valid_config()
    raw["poses"]["follow_through"][0] = 7.0
    with pytest.raises(ConfigError, match="outside"):
        load_config(write_config(tmp_path, raw))


def test_rejects_motion_over_configured_speed(tmp_path):
    raw = valid_config()
    raw["timing"]["backswing_to_release_seconds"] = 0.1
    raw["timing"]["release_to_follow_through_seconds"] = 0.1
    with pytest.raises(ConfigError, match="peak speed"):
        load_config(write_config(tmp_path, raw))


def test_rejects_approach_over_configured_speed(tmp_path):
    config = load_config(write_config(tmp_path, valid_config()))
    speeds, accelerations = approach_peaks([6.0] * 6, config)
    with pytest.raises(ConfigError, match="approach to backswing"):
        validate_peaks(speeds, accelerations, config, "approach to backswing")
