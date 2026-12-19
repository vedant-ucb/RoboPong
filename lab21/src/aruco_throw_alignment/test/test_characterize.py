"""Perception error survey: a synthetic survey with a known error field must be measured back."""
import csv
import json
import math

import numpy as np
import pytest

from aruco_throw_alignment import characterize_eval as ce
from aruco_throw_alignment.characterize_capture import FIELDS, floor_footprint, survey_config
from aruco_throw_alignment.config import load_config
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "config" / "alignment.yaml"
SWEPT_FLOOR = [[[0.7, -0.5], [1.7, -0.5], [1.7, 0.5], [0.7, 0.5]]]  # one footprint polygon (x, y)


def _write_survey(folder, rounds=4, tags=(20, 21, 22), repeats=3, seed=0):
    """Estimates 1 % too far out (radial) and 1 cm counterclockwise, 3 mm noise."""
    rng = np.random.default_rng(seed)
    with open(folder / "samples.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for rnd in range(1, rounds + 1):
            for tag in tags:
                truth = np.array([rng.uniform(0.85, 1.55), rng.uniform(-0.4, 0.4), -0.93])
                u = truth[:2] / np.linalg.norm(truth[:2])
                t = np.array([-u[1], u[0]])
                bias = 0.01 * np.linalg.norm(truth[:2]) * u + 0.01 * t
                for rep in range(repeats):
                    views = [truth + np.r_[bias, -0.01] + rng.normal(0, 0.003, 3) for _ in range(3)]
                    est = np.median(views, axis=0)
                    writer.writerow({
                        "round": rnd, "time": "t", "tag": tag, "repeat": rep,
                        "est_x": est[0], "est_y": est[1], "est_z": est[2], "views": 3, "view_spread_cm": 0.3,
                        "view_positions": json.dumps([v.tolist() for v in views]),
                        "view_ranges_m": json.dumps([1.4, 1.4, 1.4]), "view_pixels": json.dumps([[640, 360]] * 3),
                        "truth_x": truth[0], "truth_y": truth[1], "truth_z": truth[2]})
    (folder / "footprints.json").write_text(json.dumps({"1": SWEPT_FLOOR}))


def test_survey_measures_the_planted_bias(tmp_path):
    _write_survey(tmp_path, rounds=10)  # 30 placements: enough to pin down a range slope
    rows, polygons = ce.load(tmp_path)
    summary, places = ce.analyse(rows, polygons)
    assert summary["placements"] == 30 and summary["rounds"] == 10
    assert summary["bias_cm"]["radial"] == pytest.approx(1.2, abs=0.3)      # 1 % of ~1.2 m
    assert summary["bias_cm"]["tangential"] == pytest.approx(1.0, abs=0.3)
    assert summary["bias_cm"]["height"] == pytest.approx(-1.0, abs=0.3)
    held = summary["bias_model"]["held_out_rms_cm"]
    assert held["corrected"] < 0.6 * held["raw"]                            # the model generalises
    radial = summary["bias_model"]["radial"]
    assert radial[1] == pytest.approx(0.01, abs=0.004)                     # 1 % per metre of range


def test_untouched_rounds_are_left_out(tmp_path):
    _write_survey(tmp_path, rounds=3)
    rows, polygons = ce.load(tmp_path)
    for r in rows:
        if r["round"] == "2":
            r["truth_x"] = r["truth_y"] = r["truth_z"] = ""
    summary, _ = ce.analyse(rows, polygons)
    assert summary["placements"] == 6


def test_next_spots_fill_the_gaps_inside_the_swept_floor(tmp_path):
    _write_survey(tmp_path, rounds=2)
    rows, polygons = ce.load(tmp_path)
    _, places = ce.analyse(rows, polygons)
    spots = ce.suggest(places, polygons, count=3)
    have = np.array([p["truth"][:2] for p in places])
    for x, y, gap in spots:
        assert 0.7 <= x <= 1.7 and -0.5 <= y <= 0.5
        assert gap == pytest.approx(np.min(np.linalg.norm(have - [x, y], axis=1)))
        assert gap > 0.15
    assert min(math.dist(a[:2], b[:2]) for i, a in enumerate(spots) for b in spots[i + 1:]) > 0.1


def test_report_with_heatmaps(tmp_path):
    _write_survey(tmp_path)
    ce.main([str(tmp_path)])
    assert (tmp_path / "report" / "error_heatmaps.png").stat().st_size > 10000
    assert (tmp_path / "report" / "placements.csv").exists()


def test_survey_config_measures_the_tag_centre_at_the_test_size():
    config = survey_config(load_config(CONFIG), [20, 21, 22], 0.0484)
    assert config.raw["marker_to_goal"]["translation"] == [0.0, 0.0, 0.0]
    sizes = {int(t["id"]): t["size_m"] for t in config.raw["markers"]["targets"]}
    assert sizes[20] == sizes[21] == sizes[22] == 0.0484


def test_floor_footprint_of_a_camera_looking_straight_down():
    K = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])   # optical axis pointing down
    T[:3, 3] = [1.0, 0.0, 0.0]
    poly = np.array(floor_footprint(T, K, 1280, 720, -0.9))
    assert poly[:, 0].min() == pytest.approx(1.0 - 640 / 900 * 0.9, abs=1e-6)
    assert poly[:, 1].max() == pytest.approx(360 / 900 * 0.9, abs=1e-6)


# ---------------------------------------------------------------- board-based ground truth

def _render_with_extra(board, T_cam_board, extra):
    """Board image plus extra tags {id: (x, y, theta, size)} taped flat on it."""
    import cv2
    from test_hex_board import K as KK, _render
    image = _render(board, T_cam_board)
    rvec = cv2.Rodrigues(T_cam_board[:3, :3])[0]
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250)
    draw = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    for tag, (x, y, theta, size) in extra.items():
        h = size / 2
        rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        corners = np.c_[np.array([[-h, h], [h, h], [h, -h], [-h, -h]]) @ rot.T + [x, y], np.zeros(4)]
        dst = cv2.projectPoints(corners, rvec, T_cam_board[:3, 3], KK, np.zeros(5))[0].reshape(-1, 2)
        tile = draw(dictionary, tag, 210)
        src = np.float32([[0, 0], [210, 0], [210, 210], [0, 210]])
        Hm = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
        warped = cv2.warpPerspective(tile, Hm, (1280, 720), flags=cv2.INTER_AREA)
        mask = cv2.warpPerspective(np.full((210, 210), 255, np.uint8), Hm, (1280, 720), flags=cv2.INTER_NEAREST)
        image[mask > 0] = warped[mask > 0]
    return image


def test_board_survey_gives_ground_truth_for_board_and_taped_tags(tmp_path):
    """Two board placements photographed from varied poses with a small camera-mount error, a
    48.4 mm tag taped on the board, and deployed estimates that are all 1 cm too far in +x:
    the analysis must locate the taped tag on the board and measure the 1 cm."""
    import cv2
    from dataclasses import replace as dc_replace
    from scipy.spatial.transform import Rotation
    from aruco_throw_alignment.calibration_eval import inv_T, make_T
    from aruco_throw_alignment.hex_board import load_board
    from test_hex_board import K as KK
    from test_calibration_eval import _look_at, _rot
    import yaml as _yaml
    board_yaml = Path(__file__).resolve().parents[1] / "config" / "hex_board.yaml"
    calibration = _yaml.safe_load(board_yaml.read_text())
    board = load_board(board_yaml)
    M_nominal = make_T(np.eye(3), [-0.025, 0.13, 0.0])
    M_true = make_T(_rot([0.3, 1.0, 0.2], 0.8), [-0.022, 0.133, 0.004])
    extra = {20: (0.02, 0.06, np.radians(10.0), 0.0484)}
    placements = {1: make_T(np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]]), [1.10, 0.0, -0.93]),
                  2: make_T(_rot([0, 0, 1], 40) @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]]), [1.30, -0.20, -0.93])}
    rows = []
    for run, T_bb in placements.items():
        d = tmp_path / f"placement_{run:03d}"
        (d / "frames").mkdir(parents=True)
        with open(d / "frames.jsonl", "w") as meta:
            view = 0
            for height in (0.30, 0.55, 0.75):
                for side in (-0.15, 0.0, 0.15):
                    for roll in (-20.0, 0.0, 20.0):
                        cam = _look_at(np.array([0.55, side, height]), T_bb[:3, 3])
                        cam[:3, :3] = cam[:3, :3] @ _rot([0, 0, 1], roll)
                        T_bw = cam @ inv_T(M_true)
                        image = _render_with_extra(board, inv_T(cam) @ T_bb, extra)
                        name = f"frames/s{view:03d}_f0.png"
                        cv2.imwrite(str(d / name), image)
                        T_rec = T_bw @ M_nominal
                        meta.write(json.dumps({"frame": name, "stop": view, "joints": None, "T_base_camera": {
                            "translation": T_rec[:3, 3].tolist(),
                            "quaternion_xyzw": Rotation.from_matrix(T_rec[:3, :3]).as_quat().tolist()}}) + "\n")
                        view += 1
        (d / "session.json").write_text(json.dumps({
            "camera_info": {"K": KK.ravel().tolist(), "D": [0.0] * 5, "width": 1280, "height": 720},
            "camera_mount": {"translation": [-0.025, 0.13, 0.0], "quaternion_xyzw": [0, 0, 0, 1.0]},
            "calibration": calibration, "survey": {"round": run, "extra_tags": [20], "extra_size_m": 0.0484}}))
        truth = {t: (T_bb @ np.r_[board.marker_center(t), 1.0])[:3] for t in board.markers}
        x, y, _, _ = extra[20]
        truth[20] = (T_bb @ np.array([x, y, 0.0, 1.0]))[:3]
        for tag, p in truth.items():
            est = p + [0.01, 0.0, 0.0]
            rows.append({"round": run, "time": "t", "tag": tag, "repeat": 0, "est_x": est[0], "est_y": est[1],
                         "est_z": est[2], "views": 3, "view_spread_cm": 0.2,
                         "view_positions": json.dumps([est.tolist()] * 3), "view_ranges_m": json.dumps([1.4] * 3),
                         "view_pixels": json.dumps([[640, 360]] * 3), "truth_x": "", "truth_y": "", "truth_z": ""})
    with open(tmp_path / "samples.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (tmp_path / "footprints.json").write_text(json.dumps({"1": SWEPT_FLOOR}))

    truths, fit = ce.board_truths(tmp_path)
    assert fit["fit"]["calibrated_mount"]["converged"]
    for run, T_bb in placements.items():
        x, y, _, _ = extra[20]
        assert np.linalg.norm(truths[(run, 20)] - (T_bb @ np.array([x, y, 0.0, 1.0]))[:3]) < 0.002
        for tag in board.markers:
            assert np.linalg.norm(truths[(run, tag)] - (T_bb @ np.r_[board.marker_center(tag), 1.0])[:3]) < 0.002
    ce.main([str(tmp_path)])
    summary = _yaml.safe_load((tmp_path / "report" / "summary.yaml").read_text())
    assert summary["placements"] == 12
    assert summary["multi_view_horizontal_cm"]["median"] == pytest.approx(1.0, abs=0.2)
