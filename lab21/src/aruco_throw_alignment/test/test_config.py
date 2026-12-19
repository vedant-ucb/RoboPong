from pathlib import Path

import pytest
import yaml

from aruco_throw_alignment.config import ConfigError, load_config


CONFIG_PATH = Path(__file__).parents[1] / "config" / "alignment.yaml"


def test_default_config_loads_with_requested_marker_defaults():
    config = load_config(CONFIG_PATH)
    assert [marker["id"] for marker in config.raw["markers"]["targets"]] == [5, 7]
    assert [marker["size_m"] for marker in config.raw["markers"]["targets"]] == pytest.approx(
        [0.05, 0.05]
    )
    assert config.raw["search"]["initial_direction"] == "cw"
    assert len(config.search_pose) == 6
    assert len(config.backswing_pose) == 6


def test_search_pose_must_be_inside_scan_range(tmp_path):
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    raw["poses"]["search"][0] = 6.2
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="outside the search range"):
        load_config(path)


def test_search_direction_must_be_clockwise_or_counterclockwise(tmp_path):
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    raw["search"]["initial_direction"] = "left"
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="initial_direction"):
        load_config(path)


def test_marker_ids_must_be_unique(tmp_path):
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    raw["markers"]["targets"].append({"id": 5, "size_m": 0.10})
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="duplicate id 5"):
        load_config(path)
