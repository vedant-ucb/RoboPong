"""intrinsics_check: the right intrinsics give the true camera-to-board distance; a focal
length 3 % too short gives distances 3 % too short, and the tape fit says so."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from aruco_throw_alignment.hex_board import load_board
from aruco_throw_alignment.intrinsics_check import fit, measure, tag_distance
from test_hex_board import K, _look_at, _render

CONFIG = Path(__file__).resolve().parents[1] / "config" / "hex_board.yaml"


@pytest.fixture(scope="module")
def board():
    return replace(load_board(CONFIG), adjust={}, _cache={})


def _square_on(board, distance):
    """Image of the board seen square-on from `distance` metres."""
    T_board_cam = _look_at(np.array([0.0, -0.01, distance]), np.zeros(3), up=(0, 1.0, 0))
    return _render(board, np.linalg.inv(T_board_cam))


def test_true_intrinsics_measure_the_true_distance_and_a_short_focal_reads_short(board):
    frames = [_square_on(board, 1.0)] * 3
    short = K.copy()
    short[0, 0] *= 0.97
    short[1, 1] *= 0.97
    result = measure(frames, board, {"A": (K, np.zeros(5)), "B": (short, np.zeros(5))})
    assert result["A"]["board_m"] == pytest.approx(1.0, abs=0.003)
    assert result["B"]["board_m"] == pytest.approx(0.97, abs=0.004)
    assert result["A"]["view_angle_deg"] < 2.0


def test_tape_fit_recovers_scale_and_glass_offset():
    # Optical centre 4 mm behind the glass; estimates 3 % short of the truth.
    rows = [{"tape_m": d - 0.004, "A_board_m": d, "B_board_m": d * 0.97} for d in (0.8, 1.1, 1.4)]
    k_a, c_a, _ = fit(rows, "A")
    k_b, _, _ = fit(rows, "B")
    assert k_a == pytest.approx(1.0, abs=1e-6) and c_a == pytest.approx(-0.004, abs=1e-6)
    assert k_b == pytest.approx(1 / 0.97, abs=1e-6)


def test_needs_two_distances_far_enough_apart():
    assert fit([{"tape_m": 1.0, "A_board_m": 1.0}], "A") is None
    assert isinstance(fit([{"tape_m": 1.0, "A_board_m": 1.0}, {"tape_m": 1.05, "A_board_m": 1.05}], "A"), str)


def test_single_tag_distance(board):
    corners = np.array([[600.0, 330.0], [680.0, 330.0], [680.0, 410.0], [600.0, 410.0]])
    d = tag_distance(corners, 0.0484, K, np.zeros(5))
    assert d == pytest.approx(921.681 * 0.0484 / 80.0, rel=0.01)  # ~0.56 m for an 80 px tag
