"""Calibration analysis on synthetic views with a known camera-mount error.

The robot's wrist poses are exact (as the UR's kinematics are); the camera is mounted with a
small error relative to what alignment.yaml says. The analysis must recover the real mount
from the board's corners alone, and say how far single tags were off under the wrong mount.
"""
from pathlib import Path

import numpy as np
import pytest

from aruco_throw_alignment.calibration_eval import (
    Observation,
    analyse,
    inv_T,
    make_T,
    write_alignment_mount,
)
from aruco_throw_alignment.hex_board import load_board

CONFIG = Path(__file__).resolve().parents[1] / "config" / "hex_board.yaml"
K = np.array([[921.681, 0, 641.578], [0, 922.081, 370.337], [0, 0, 1.0]])
D = np.zeros(5)


def _rot(axis, deg):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    a = np.radians(deg)
    Kx = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * Kx + (1 - np.cos(a)) * Kx @ Kx


def _look_at(camera, target):
    z = target - camera
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    return make_T(np.column_stack([x, np.cross(z, x), z]), camera)


def _scene(noise_px=0.15, seed=0, misplaced=None, board_pose=None, run=0):
    """misplaced: {id: (dx m, dy m, dtheta rad)} - how the real board differs from the spec."""
    from dataclasses import replace
    rng = np.random.default_rng(seed)
    board = replace(load_board(CONFIG), adjust={}, _cache={})  # the spec geometry
    real_board = replace(board, adjust=misplaced or {}, _cache={})
    # Board flat on the floor 1.1 m out, top vertex away from the robot.
    T_base_board = board_pose if board_pose is not None else \
        make_T(np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]]), [1.10, 0.0, -0.90])
    M_nominal = make_T(np.eye(3), [-0.025, 0.13, 0.0])                         # alignment.yaml
    M_true = make_T(_rot([0.3, 1.0, 0.2], 2.0), [-0.017, 0.137, 0.006])        # real mount
    observations = []
    view = 0
    for height in (0.30, 0.55, 0.75):                          # camera z in base_link
        for side in (-0.15, 0.0, 0.15):
            for roll in (-20.0, 0.0, 20.0):
                cam = _look_at(np.array([0.55, side, height]), T_base_board[:3, 3])
                cam[:3, :3] = cam[:3, :3] @ _rot([0, 0, 1], roll)  # roll about the optical axis
                T_base_wrist = cam @ inv_T(M_true)
                T_cam_board = inv_T(cam) @ T_base_board
                detections = {}
                for marker_id in board.markers:
                    pc = (T_cam_board[:3, :3] @ real_board.marker_corners(marker_id).T).T + T_cam_board[:3, 3]
                    px = (K @ pc.T).T
                    px = px[:, :2] / px[:, 2:]
                    if np.all((px > 5) & (px < [1275, 715])):
                        detections[marker_id] = px + rng.normal(0, noise_px, px.shape)
                for frame in range(3):
                    observations.append(Observation(f"r{run}v{view}_f{frame}", view, T_base_wrist, detections, run))
                view += 1
    return board, M_nominal, M_true, T_base_board, observations


@pytest.fixture(scope="module")
def analysed():
    board, M_nominal, M_true, T_base_board, observations = _scene()
    result, rows_cal, rows_current, M_cal, T_bb, _ = analyse(board, K, D, M_nominal, observations)
    return result, M_true, M_cal, T_base_board, T_bb


def test_recovers_the_real_camera_mount(analysed):
    result, M_true, M_cal, _, _ = analysed
    assert np.linalg.norm(M_cal[:3, 3] - M_true[:3, 3]) < 0.001        # within 1 mm
    cos = (np.trace(M_cal[:3, :3].T @ M_true[:3, :3]) - 1) / 2
    assert np.degrees(np.arccos(np.clip(cos, -1, 1))) < 0.1           # within 0.1 deg


def test_finds_where_the_board_lies(analysed):
    _, _, _, T_base_board, T_bb = analysed
    assert np.linalg.norm(T_bb[0][:3, 3] - T_base_board[:3, 3]) < 0.002


def test_wrong_mount_shows_as_a_board_that_moves_between_views(analysed):
    result = analysed[0]
    assert result["current_mount"]["board_spread_cm_max"] > 1.0
    assert result["calibrated_mount"]["board_spread_cm_max"] < 0.3


def test_reports_single_tag_errors_for_both_mounts(analysed):
    result = analysed[0]
    current = result["single_tag_error_current_mount"]["all"]
    calibrated = result["single_tag_error_calibrated_mount"]["all"]
    assert calibrated["median_cm"] < current["median_cm"]
    assert calibrated["median_cm"] < 0.5
    assert result["tag_pair_scale"]["ratio_mean"] == pytest.approx(1.0, abs=0.01)


def test_writes_the_mount_into_alignment_yaml_and_keeps_comments(tmp_path):
    path = tmp_path / "alignment.yaml"
    path.write_text(
        "frames:\n  base: base_link\n\n# Lab 7 values.\ncamera_mount:\n  publish: true\n"
        "  parent_frame: wrist_3_link\n  translation: [-0.025, 0.13, 0.0]  # old\n"
        "  quaternion_xyzw: [0.0, 0.0, 0.0, 1.0]\n\nsearch:\n  translation: [9, 9, 9]\n")
    write_alignment_mount(path, [-0.017, 0.137, 0.006], [0.01, 0.0, 0.0, 0.99995])
    text = path.read_text()
    assert "translation: [-0.01700, 0.13700, 0.00600]" in text
    assert "quaternion_xyzw: [0.010000, 0.000000, 0.000000, 0.999950]" in text
    assert "# Lab 7 values." in text and "search:\n  translation: [9, 9, 9]" in text


def test_finds_markers_that_were_placed_a_few_mm_off_the_spec():
    """Tags glued a few mm / a degree off: the analysis measures the placement from the views
    and still recovers the camera mount (marker 1 anchors the board frame)."""
    misplaced = {3: (0.003, -0.002, np.radians(1.0)), 5: (-0.002, 0.0025, np.radians(-0.7))}
    board, M_nominal, M_true, _, observations = _scene(misplaced=misplaced)
    result, _, _, M_cal, _, refined = analyse(board, K, D, M_nominal, observations)
    placement = result["marker_placement_vs_spec"]
    assert placement[3]["dx_mm"] == pytest.approx(3.0, abs=0.5)
    assert placement[3]["dy_mm"] == pytest.approx(-2.0, abs=0.5)
    assert placement[3]["rotation_deg"] == pytest.approx(1.0, abs=0.2)
    assert placement[5]["dx_mm"] == pytest.approx(-2.0, abs=0.5)
    assert np.linalg.norm(M_cal[:3, 3] - M_true[:3, 3]) < 0.0015
    assert result["calibrated_mount"]["converged"]
    # With the spec geometry alone the same data fits worse.
    assert result["bundle_adjustment_rms_px_spec_geometry"] > 2 * result["calibrated_mount"]["bundle_adjustment_rms_px"]


def test_two_board_placements_are_fitted_together():
    """Moving the board between captures: each capture keeps its own board pose, the camera
    mount is shared, and both placements come back."""
    first = make_T(np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]]), [1.10, 0.0, -0.90])
    second = make_T(_rot([0, 0, 1], 75.0) @ first[:3, :3], [1.30, -0.15, -0.91])
    board, M_nominal, M_true, _, obs_a = _scene(board_pose=first, run=0)
    _, _, _, _, obs_b = _scene(board_pose=second, run=1, seed=1)
    result, _, _, M_cal, T_bb, _ = analyse(board, K, D, M_nominal, obs_a + obs_b)
    assert np.linalg.norm(T_bb[0][:3, 3] - first[:3, 3]) < 0.002
    assert np.linalg.norm(T_bb[1][:3, 3] - second[:3, 3]) < 0.002
    assert np.linalg.norm(M_cal[:3, 3] - M_true[:3, 3]) < 0.001
    assert set(result["per_run_current_mount"]) == {0, 1}
    assert result["calibrated_mount"]["converged"]
