"""The hex calibration board: geometry from the spec, and pose estimation from an image."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from aruco_throw_alignment.hex_board import (
    board_detections,
    estimate_board_pose,
    load_board,
    make_detector,
)

CONFIG = Path(__file__).resolve().parents[1] / "config" / "hex_board.yaml"
K = np.array([[921.681, 0, 641.578], [0, 922.081, 370.337], [0, 0, 1.0]])
D = np.zeros(5)

# Corner B (mounting reference) of each marker, from the board spec's lookup table, mm.
SPEC_B_MM = {1: (120.57, -268.84), 2: (293.11, -25.00), 3: (163.87, 243.84),
             4: (-107.58, 276.34), 5: (-293.11, 40.00)}


@pytest.fixture(scope="module")
def board():
    """The board as specified (the config also holds the measured tag placements)."""
    from dataclasses import replace
    return replace(load_board(CONFIG), adjust={}, _cache={})


def test_configured_placements_move_tags_only_a_few_mm():
    """hex_board.yaml's adjust_mm_deg: the real board's tags sit within ~3 mm / 2 deg of the spec."""
    from dataclasses import replace
    configured = load_board(CONFIG)
    spec = replace(configured, adjust={}, _cache={})
    for marker_id in configured.markers:
        shift = np.linalg.norm(configured.marker_corners(marker_id) - spec.marker_corners(marker_id), axis=1)
        assert shift.max() < 0.004


def test_corner_b_of_every_marker_matches_the_spec_table(board):
    """The spec's table is for a 350 mm side; the configured side is the measured one."""
    from dataclasses import replace
    spec_board = replace(board, side_m=0.350, _cache={})
    for marker_id, (x, y) in SPEC_B_MM.items():
        b = spec_board.marker_corners(marker_id)[1] * 1000.0
        assert b[0] == pytest.approx(x, abs=0.01)
        assert b[1] == pytest.approx(y, abs=0.01)
        assert b[2] == 0.0


def test_markers_are_49_5_mm_squares(board):
    for marker_id in board.markers:
        corners = board.marker_corners(marker_id)
        sides = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
        assert sides == pytest.approx([0.0495] * 4, abs=1e-9)
        diagonals = [np.linalg.norm(corners[0] - corners[2]), np.linalg.norm(corners[1] - corners[3])]
        assert diagonals == pytest.approx([0.0495 * np.sqrt(2)] * 2, abs=1e-9)


def test_every_marker_lies_inside_the_hexagon(board):
    vertices = board.vertices()
    for marker_id in board.markers:
        for corner in board.marker_corners(marker_id):
            for k in range(6):
                start, end = vertices[k], vertices[(k + 1) % 6]
                edge = end - start
                inward = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
                assert (corner[:2] - start) @ inward >= 0.0099  # at least the 10 mm offset


def test_top_edge_a_b_runs_along_the_hexagon_edge_10_mm_inside(board):
    """A and B (the marker's top edge) sit 10 mm from their edge; C and D 10 + 49.5 mm."""
    vertices = board.vertices()
    for marker_id, (edge, parallel) in board.markers.items():
        start, end = vertices[edge], vertices[(edge + 1) % 6]
        u = (end - start) / np.linalg.norm(end - start)
        n = np.array([-u[1], u[0]])
        a, b, c, d = board.marker_corners(marker_id)[:, :2]
        assert [(p - start) @ n for p in (a, b, c, d)] == pytest.approx([0.010, 0.010, 0.0595, 0.0595])
        # B at the parallel offset, A one marker width further along the edge.
        assert (b - start) @ u == pytest.approx(parallel)
        assert (a - start) @ u == pytest.approx(parallel + 0.0495)


def _render(board, T_cam_board, size=(1280, 720)):
    """Grey image of the board's markers seen from T_cam_board (white board, grey floor)."""
    image = np.full((size[1], size[0]), 90, np.uint8)
    rvec = cv2.Rodrigues(T_cam_board[:3, :3])[0]
    tvec = T_cam_board[:3, 3]
    hexagon = np.c_[board.vertices(), np.zeros(6)]
    poly = cv2.projectPoints(hexagon, rvec, tvec, K, D)[0].reshape(-1, 2)
    cv2.fillConvexPoly(image, np.round(poly).astype(np.int32), 235)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_50)
    draw = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    for marker_id in board.markers:
        tile = draw(dictionary, marker_id, 210)
        src = np.float32([[0, 0], [210, 0], [210, 210], [0, 210]])  # TL, TR, BR, BL = A, B, C, D
        dst = cv2.projectPoints(board.marker_corners(marker_id), rvec, tvec, K, D)[0].reshape(-1, 2)
        H = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
        warped = cv2.warpPerspective(tile, H, size, flags=cv2.INTER_AREA, borderValue=0)
        mask = cv2.warpPerspective(np.full((210, 210), 255, np.uint8), H, size, flags=cv2.INTER_NEAREST)
        image[mask > 0] = warped[mask > 0]
    return cv2.GaussianBlur(image, (0, 0), 0.7)


def _look_at(camera, target, up=(0, 0, 1.0)):
    z = target - camera
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, y, z])
    T[:3, 3] = camera
    return T


def test_joint_pose_recovers_the_board_from_a_rendered_image(board):
    # Camera 1.2 m above the board centre, 0.45 m back, looking at it (the low search view).
    T_board_cam = _look_at(np.array([0.0, -0.45, 1.2]), np.zeros(3), up=(0, 1.0, 0))
    T_cam_board = np.linalg.inv(T_board_cam)
    image = _render(board, T_cam_board)
    corners, ids = make_detector(board)(image)
    detections = board_detections(board, corners, ids)
    assert sorted(detections) == [1, 2, 3, 4, 5]
    pose = estimate_board_pose(board, detections, K, D)
    assert pose["rms_px"] < 0.5
    assert np.linalg.norm(pose["t"] - T_cam_board[:3, 3]) < 0.003
    angle = np.degrees(np.arccos(np.clip((np.trace(pose["R"].T @ T_cam_board[:3, :3]) - 1) / 2, -1, 1)))
    assert angle < 0.3


def test_a_foreign_tag_with_a_board_id_is_dropped(board):
    """A cup-holder tag with ID 3 elsewhere in view must not bend the board pose."""
    T_cam_board = np.linalg.inv(_look_at(np.array([0.0, -0.45, 1.2]), np.zeros(3), up=(0, 1.0, 0)))
    rvec = cv2.Rodrigues(T_cam_board[:3, :3])[0]
    detections = {i: cv2.projectPoints(board.marker_corners(i), rvec, T_cam_board[:3, 3], K, D)[0].reshape(4, 2)
                  for i in board.markers}
    detections[3] = detections[3] + [80.0, -40.0]  # same ID, wrong place
    pose = estimate_board_pose(board, detections, K, D)
    assert 3 not in pose["ids"]
    assert np.linalg.norm(pose["t"] - T_cam_board[:3, 3]) < 1e-3
