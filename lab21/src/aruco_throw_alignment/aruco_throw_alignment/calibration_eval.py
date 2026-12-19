"""Hex-board calibration analysis: camera mount, floor, and the perception error to expect.

Input: a run folder from calibration_capture (frames, the camera pose per frame, and the
calibration file). No ROS. Steps:

 1. Board pose per frame: joint PnP over every detected board corner (hex_board.py).
 2. Camera mount (wrist_3_link -> camera): OpenCV hand-eye (several methods) as a start, then a
    bundle adjustment that refines the mount and the board's pose in base_link together by
    minimising the reprojection error of every corner in every frame. The robot's kinematics
    are the ruler: a correct mount makes the board land in the same place from every view.
 3. Expected perception error: every tag is also estimated on its own, exactly as the
    alignment node does (IPPE square, corner refinement), and compared with where the board's
    exact geometry puts it. Reported for the current mount and for the calibrated one, by
    camera range and image position, together with the scale (tag-to-tag distances) and the
    tag yaw that sets the direction of marker_to_goal offsets.

    ros2 run aruco_throw_alignment calibration_eval calibration_runs/RUN
    ros2 run aruco_throw_alignment calibration_eval RUN --write-alignment <alignment.yaml>

Writes RUN/calibration/: result.yaml (suggested camera_mount, board pose, floor height, error
table), detections.csv, and plots when matplotlib is installed.
"""
import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from dataclasses import replace

from aruco_throw_alignment.hex_board import (
    HexBoard,
    _adjustments,
    board_detections,
    estimate_board_pose,
    make_detector,
)

HANDEYE_METHODS = ("TSAI", "PARK", "HORAUD", "ANDREFF", "DANIILIDIS")
CONVERGED_SPREAD_M = 0.005   # board within 5 mm of itself across views
CONVERGED_RMS_PX = 0.6
RANGE_BINS = (0.0, 1.35, 1.6, math.inf)
RADIUS_BINS = (0.0, 200.0, 400.0, math.inf)


# ------------------------------------------------------------------ transforms

def make_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=float).reshape(3)
    return T


def inv_T(T):
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def quat_to_R(q):
    x, y, z, w = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def R_to_quat(R):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_quat()  # x, y, z, w


def rotvec_T(params):
    from scipy.spatial.transform import Rotation
    return make_T(Rotation.from_rotvec(params[:3]).as_matrix(), params[3:6])


def T_rotvec(T):
    from scipy.spatial.transform import Rotation
    return np.r_[Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]


def rotation_deg(Ra, Rb):
    return math.degrees(math.acos(np.clip((np.trace(Ra.T @ Rb) - 1.0) / 2.0, -1.0, 1.0)))


def mount_T(mount):
    return make_T(quat_to_R(mount["quaternion_xyzw"]), mount["translation"])


# ------------------------------------------------------------------ data

@dataclass
class Observation:
    """One frame: which view, the wrist pose from the robot, the board corners seen."""
    name: str
    view: int
    T_base_wrist: np.ndarray
    detections: dict  # marker id -> (4, 2) image corners
    run: int = 0      # which capture (board placement) the frame belongs to


def board_from_config(raw):
    board = raw["board"]
    return HexBoard(
        side_m=float(board["side_m"]),
        inward_offset_m=float(board["inward_offset_m"]),
        marker_size_m=float(board["marker_size_m"]),
        markers={int(k): (int(v["edge"]), float(v["parallel_m"])) for k, v in board["markers"].items()},
        dictionary=str(board.get("dictionary", "DICT_5X5_50")),
        corner_refinement=str(board.get("corner_refinement", "apriltag")),
        adjust=_adjustments(board),
    )


def load_run(run, board_path=None, index=0):
    """(board, K, D, recorded mount T, [Observation]) from a calibration_capture folder.
    board_path: use this calibration file's board instead of the copy saved with the run."""
    import cv2
    run = Path(run)
    session = json.loads((run / "session.json").read_text())
    board = board_from_config(yaml.safe_load(Path(board_path).read_text()) if board_path
                              else session["calibration"])
    info = session["camera_info"]
    K = np.asarray(info["K"], dtype=float).reshape(3, 3)
    D = np.asarray(info["D"], dtype=float)
    M0 = mount_T(session["camera_mount"])
    detect = make_detector(board)
    observations = []
    with open(run / "frames.jsonl", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            entry = json.loads(line)
            image = cv2.imread(str(run / entry["frame"]), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            corners, ids = detect(image)
            T = entry["T_base_camera"]
            T_base_cam = make_T(quat_to_R(T["quaternion_xyzw"]), T["translation"])
            observations.append(Observation(f"{run.name}/{entry['frame']}", int(entry["stop"]),
                                            T_base_cam @ inv_T(M0),
                                            board_detections(board, corners, ids), index))
    return board, K, D, M0, observations, session


# ------------------------------------------------------------------ calibration

def board_poses(board, observations, K, D, min_markers=3):
    """Joint board pose per observation: list of (observation, pose dict)."""
    out = []
    for obs in observations:
        pose = estimate_board_pose(board, obs.detections, K, D, min_markers=min_markers)
        if pose is not None:
            out.append((obs, pose))
    return out


def per_view(poses):
    """One (T_base_wrist, T_cam_board) per view, board pose averaged over the view's frames."""
    grouped = {}
    for obs, pose in poses:
        grouped.setdefault((obs.run, obs.view), []).append((obs, pose))
    views = []
    for view, items in sorted(grouped.items()):
        from scipy.spatial.transform import Rotation
        R = Rotation.from_matrix([p["R"] for _, p in items]).mean().as_matrix()
        t = np.mean([p["t"] for _, p in items], axis=0)
        views.append((view, items[0][0].T_base_wrist, make_T(R, t)))
    return views


def handeye(views):
    """{method: wrist->camera T} from OpenCV's calibrateHandEye (eye-in-hand), solved per
    capture: the board must not move between the views of one solve."""
    runs = sorted({key[0] for key, _, _ in views})
    out = {}
    for run in runs:
        for name, T in _handeye_one([v for v in views if v[0][0] == run]).items():
            out[name if len(runs) == 1 else f"{name}@run{run}"] = T
    return out


def _handeye_one(views):
    import cv2
    if len(views) < 3:
        return {}
    R_g2b = [v[1][:3, :3] for v in views]
    t_g2b = [v[1][:3, 3] for v in views]
    R_t2c = [v[2][:3, :3] for v in views]
    t_t2c = [v[2][:3, 3] for v in views]
    results = {}
    for name in HANDEYE_METHODS:
        method = getattr(cv2, f"CALIB_HAND_EYE_{name}", None)
        if method is None:
            continue
        try:
            R, t = cv2.calibrateHandEye(R_g2b, t_g2b, R_t2c, t_t2c, method=method)
        except cv2.error:
            continue
        if np.all(np.isfinite(R)) and np.all(np.isfinite(t)):
            results[name] = make_T(R, t.reshape(3))
    return results


def board_in_base(views, M):
    """Board pose in base_link from each view under camera mount M."""
    return [(view, T_bw @ M @ T_cb) for view, T_bw, T_cb in views]


def consistency(views, M):
    """Spread of the board pose in base across the views of each capture:
    ({run: median board pose T}, position devs m, rotation devs deg)."""
    from scipy.spatial.transform import Rotation
    by_run = {}
    for key, T in board_in_base(views, M):
        by_run.setdefault(key[0], []).append(T)
    refs, dpos, drot = {}, [], []
    for run, poses in sorted(by_run.items()):
        t = np.median([T[:3, 3] for T in poses], axis=0)
        R = Rotation.from_matrix([T[:3, :3] for T in poses]).mean().as_matrix()
        refs[run] = make_T(R, t)
        dpos += [np.linalg.norm(T[:3, 3] - t) for T in poses]
        drot += [rotation_deg(T[:3, :3], R) for T in poses]
    return refs, np.array(dpos), np.array(drot)


def spread_hv(views, M):
    """Max horizontal and vertical deviation (m) of the board centre across views."""
    refs, _, _ = consistency(views, M)
    dev = np.array([T[:3, 3] - refs[key[0]][:3, 3] for key, T in board_in_base(views, M)])
    return float(np.max(np.linalg.norm(dev[:, :2], axis=1))), float(np.max(np.abs(dev[:, 2])))


def bundle_adjust(board, observations, K, D, M_init, T_base_board_init, refine_markers=False):
    """Refine mount and board-in-base by minimising every corner's reprojection error.

    refine_markers: also estimate each marker's placement on the board (dx, dy, dtheta in the
    board plane) except the lowest ID, which anchors the board frame; the known marker size
    sets the scale. A weak prior (3 mm, 1 deg) keeps the solution well posed.
    T_base_board_init: {run: board pose}; each capture has its own board pose, the mount and
    the marker placements are shared.
    Returns (mount T, {run: board-in-base T}, RMS px, {id: (dx, dy, dtheta)}, scipy result).
    """
    import cv2
    from scipy.optimize import least_squares
    present = sorted({i for obs in observations for i in obs.detections})
    refine = present[1:] if refine_markers else []
    base = replace(board, adjust={}, _cache={})
    base_corners = {i: base.marker_corners(i)[:, :2] for i in present}
    start = {i: board.adjust.get(i, (0.0, 0.0, 0.0)) for i in refine}
    obs_data = []
    for obs in observations:
        ids = sorted(obs.detections)
        if len(ids) < 2:
            continue
        obs_data.append((inv_T(obs.T_base_wrist), ids, np.vstack([obs.detections[i] for i in ids]), obs.run))
    runs = sorted(T_base_board_init)
    first = 6 + 6 * len(runs)

    def corners(adj):
        """Board-frame corners per marker: refined markers from `adj`, the rest as configured."""
        out = {}
        for i in present:
            if i in adj:
                dx, dy, dt = adj[i]
                centre = base_corners[i].mean(axis=0)
                rot = np.array([[np.cos(dt), -np.sin(dt)], [np.sin(dt), np.cos(dt)]])
                c = (base_corners[i] - centre) @ rot.T + centre + [dx, dy]
            else:
                c = board.marker_corners(i)[:, :2]
            out[i] = np.column_stack([c, np.zeros(4)])
        return out

    def unpack(x):
        boards = {run: rotvec_T(x[6 + 6 * k:12 + 6 * k]) for k, run in enumerate(runs)}
        adj = {i: tuple(x[first + 3 * k:first + 3 + 3 * k]) for k, i in enumerate(refine)}
        return rotvec_T(x[:6]), boards, adj

    def residuals(x):
        M, boards, adj = unpack(x)
        obj_by_id = corners(adj)
        out = []
        for T_wb, ids, img, run in obs_data:
            T_cam_board = inv_T(M) @ T_wb @ boards[run]
            rvec = cv2.Rodrigues(T_cam_board[:3, :3])[0]
            obj = np.vstack([obj_by_id[i] for i in ids])
            proj = cv2.projectPoints(obj, rvec, T_cam_board[:3, 3], K, D)[0].reshape(-1, 2)
            out.append((proj - img).ravel())
        for i in refine:  # weak prior toward the spec placement
            dx, dy, dt = adj[i]
            out.append(0.2 * np.array([dx / 0.003, dy / 0.003, dt / np.radians(1.0)]))
        return np.concatenate(out)

    x0 = np.r_[T_rotvec(M_init), np.ravel([T_rotvec(T_base_board_init[run]) for run in runs]),
               np.ravel([start[i] for i in refine])]
    sol = least_squares(residuals, x0, loss="huber", f_scale=1.0, x_scale="jac")
    M, T_bb, adj = unpack(sol.x)
    res = sol.fun[: sum(2 * len(o[2]) for o in obs_data)].reshape(-1, 2)
    return M, T_bb, float(np.sqrt(np.mean(np.sum(res ** 2, axis=1)))), adj, sol


# ------------------------------------------------------------------ single-tag errors

def single_tag_errors(board, observations, K, D, M, T_base_board):
    """Each tag estimated alone (the alignment node's method) vs the board's geometry.
    T_base_board: {run: board pose}."""
    import cv2
    s = board.marker_size_m / 2.0
    obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], dtype=np.float64)
    rows = []
    for obs in observations:
        T_base_cam = obs.T_base_wrist @ M
        for marker_id, img in obs.detections.items():
            ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, img, K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                continue
            best = None
            for rvec, tvec in zip(rvecs, tvecs):
                proj = cv2.projectPoints(obj, rvec, tvec, K, D)[0].reshape(-1, 2)
                err = float(np.sqrt(np.mean(np.sum((proj - img) ** 2, axis=1))))
                if best is None or err < best[0]:
                    best = (err, cv2.Rodrigues(rvec)[0], np.asarray(tvec).reshape(3))
            err, Rc, tc = best
            est = T_base_cam @ make_T(Rc, tc)
            R_mb, t_mb = board.marker_frame(marker_id)
            truth = T_base_board[obs.run] @ make_T(R_mb, t_mb)
            d = est[:3, 3] - truth[:3, 3]
            yaw = lambda T: math.degrees(math.atan2(T[1, 0], T[0, 0]))
            centre = img.mean(axis=0)
            rows.append({
                "run": obs.run, "frame": obs.name, "view": obs.view, "tag": marker_id,
                "est_x": est[0, 3], "est_y": est[1, 3], "est_z": est[2, 3],
                "dx": d[0], "dy": d[1], "dz": d[2],
                "horizontal_m": float(np.hypot(d[0], d[1])), "total_m": float(np.linalg.norm(d)),
                "yaw_err_deg": (yaw(est) - yaw(truth) + 180.0) % 360.0 - 180.0,
                "range_m": float(np.linalg.norm(tc)),
                "radius_px": float(np.hypot(centre[0] - K[0, 2], centre[1] - K[1, 2])),
                "reprojection_px": err,
            })
    return rows


def pair_scale(rows, board):
    """Tag-to-tag distances within a frame vs the board geometry: (ratio list, abs err list m)."""
    by_frame = {}
    for r in rows:
        by_frame.setdefault(r["frame"], {})[r["tag"]] = np.array([r["est_x"], r["est_y"], r["est_z"]])
    ratios, errs = [], []
    for tags in by_frame.values():
        ids = sorted(tags)
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                true = np.linalg.norm(board.marker_center(a) - board.marker_center(b))
                est = np.linalg.norm(tags[a] - tags[b])
                ratios.append(est / true)
                errs.append(est - true)
    return ratios, errs


def summarize(rows):
    def stats(values):
        v = np.asarray(values) * 100.0
        return {"n": int(v.size), "median_cm": round(float(np.median(v)), 2),
                "p90_cm": round(float(np.percentile(v, 90)), 2), "max_cm": round(float(np.max(v)), 2)} \
            if v.size else {"n": 0}
    out = {"all": stats([r["horizontal_m"] for r in rows])}
    for lo, hi in zip(RANGE_BINS[:-1], RANGE_BINS[1:]):
        out[f"range_{lo:g}-{hi:g}m"] = stats([r["horizontal_m"] for r in rows if lo <= r["range_m"] < hi])
    for lo, hi in zip(RADIUS_BINS[:-1], RADIUS_BINS[1:]):
        out[f"image_radius_{lo:g}-{hi:g}px"] = stats([r["horizontal_m"] for r in rows if lo <= r["radius_px"] < hi])
    bias = np.mean([[r["dx"], r["dy"], r["dz"]] for r in rows], axis=0) * 100.0 if rows else np.zeros(3)
    out["bias_cm_xyz"] = [round(float(b), 2) for b in bias]
    yaw = np.abs([r["yaw_err_deg"] for r in rows])
    out["yaw_err_deg_p90"] = round(float(np.percentile(yaw, 90)), 2) if yaw.size else None
    return out


# ------------------------------------------------------------------ main

def write_alignment_mount(path, translation, quaternion):
    """Replace camera_mount translation/quaternion in alignment.yaml, keeping its comments."""
    path = Path(path)
    text = path.read_text()
    block = re.search(r"^camera_mount:\n((?:[ \t]+.*\n|\s*\n)+)", text, flags=re.M)
    if block is None:
        raise SystemExit(f"No camera_mount block in {path}")
    body = block.group(1)
    t = "[" + ", ".join(f"{v:.5f}" for v in translation) + "]"
    q = "[" + ", ".join(f"{v:.6f}" for v in quaternion) + "]"
    body, n1 = re.subn(r"(^[ \t]+translation:)[^\n]*", rf"\g<1> {t}", body, count=1, flags=re.M)
    body, n2 = re.subn(r"(^[ \t]+quaternion_xyzw:)[^\n]*", rf"\g<1> {q}", body, count=1, flags=re.M)
    if n1 != 1 or n2 != 1:
        raise SystemExit(f"camera_mount in {path} has no translation/quaternion_xyzw lines")
    path.write_text(text[:block.start(1)] + body + text[block.end(1):])


def analyse(board, K, D, M0, observations, min_markers=3, refine_markers=True):
    """Everything numeric, as a dict (also used by the tests)."""
    poses = board_poses(board, observations, K, D, min_markers)
    if len(poses) < 3:
        raise SystemExit(f"Only {len(poses)} frames with a board pose; need at least 3 views")
    views = per_view(poses)
    used = [obs for obs, _ in poses]
    result = {"frames": len(observations), "frames_with_board": len(poses), "views": len(views),
              "board_pnp_rms_px": round(float(np.median([p["rms_px"] for _, p in poses])), 3)}

    ref0, dpos0, drot0 = consistency(views, M0)
    candidates = {"current": M0, **handeye(views)}
    scored = {name: consistency(views, M) for name, M in candidates.items()}
    start = min(scored, key=lambda k: np.median(scored[k][1]))
    _, _, rms_fixed, _, _ = bundle_adjust(board, used, K, D, candidates[start], scored[start][0])
    M_ba, T_bb, rms, adjust, _ = bundle_adjust(board, used, K, D, candidates[start], scored[start][0],
                                               refine_markers=refine_markers)
    if refine_markers:
        # From here on use the board as it was actually built.
        board = replace(board, adjust={**board.adjust, **adjust}, _cache={})
        poses = board_poses(board, observations, K, D, min_markers)
        views = per_view(poses)
        used = [obs for obs, _ in poses]
        result["board_pnp_rms_px_refined_geometry"] = round(float(np.median([p["rms_px"] for _, p in poses])), 3)
        result["marker_placement_vs_spec"] = {
            int(i): {"dx_mm": round(float(a[0]) * 1000, 2), "dy_mm": round(float(a[1]) * 1000, 2),
                     "rotation_deg": round(math.degrees(float(a[2])), 2)} for i, a in sorted(adjust.items())}
        ref0, dpos0, drot0 = consistency(views, M0)
    result["bundle_adjustment_rms_px_spec_geometry"] = round(rms_fixed, 3)
    ref1, dpos1, drot1 = consistency(views, M_ba)

    result["mount_candidates"] = {
        name: {"board_spread_cm_median": round(float(np.median(s[1])) * 100, 2),
               "board_spread_cm_max": round(float(np.max(s[1])) * 100, 2)}
        for name, s in scored.items()}
    h0, v0 = spread_hv(views, M0)
    h1, v1 = spread_hv(views, M_ba)
    result["current_mount"] = {"board_spread_cm_max": round(float(dpos0.max()) * 100, 2),
                               "board_spread_horizontal_cm_max": round(h0 * 100, 2),
                               "board_spread_vertical_cm_max": round(v0 * 100, 2),
                               "board_rot_spread_deg_max": round(float(drot0.max()), 2)}
    result["calibrated_mount"] = {
        "translation": [round(float(v), 5) for v in M_ba[:3, 3]],
        "quaternion_xyzw": [round(float(v), 6) for v in R_to_quat(M_ba[:3, :3])],
        "change_vs_current_mm": round(float(np.linalg.norm(M_ba[:3, 3] - M0[:3, 3])) * 1000, 1),
        "change_vs_current_deg": round(rotation_deg(M_ba[:3, :3], M0[:3, :3]), 2),
        "bundle_adjustment_rms_px": round(rms, 3),
        "board_spread_cm_max": round(float(dpos1.max()) * 100, 2),
        "board_spread_horizontal_cm_max": round(h1 * 100, 2),
        "board_spread_vertical_cm_max": round(v1 * 100, 2),
        "board_rot_spread_deg_max": round(float(drot1.max()), 2),
        "started_from": start,
        # A correct mount makes the board land in one place from every view (synthetic: 0.06 cm).
        "converged": bool(dpos1.max() < CONVERGED_SPREAD_M and rms < CONVERGED_RMS_PX),
    }
    result["board_in_base"] = {
        int(run): {"centre_m": [round(float(v), 4) for v in T[:3, 3]],
                   "tilt_from_level_deg": round(rotation_deg(np.eye(3), _level(T[:3, :3])), 2),
                   "yaw_deg": round(math.degrees(math.atan2(T[1, 0], T[0, 0])), 2)}
        for run, T in sorted(T_bb.items())}
    rows_current = single_tag_errors(board, used, K, D, M0, ref0)  # vs the board seen with this mount
    rows_cal = single_tag_errors(board, used, K, D, M_ba, T_bb)
    result["single_tag_error_current_mount"] = summarize(rows_current)
    result["single_tag_error_calibrated_mount"] = summarize(rows_cal)
    if len(T_bb) > 1:
        result["per_run_current_mount"] = {}
        for run in sorted(T_bb):
            sub = [v for v in views if v[0][0] == run]
            h, vv = spread_hv(sub, M0)
            rs = [r for r in rows_current if r["run"] == run]
            result["per_run_current_mount"][int(run)] = {
                "board_spread_horizontal_cm_max": round(h * 100, 2),
                "board_spread_vertical_cm_max": round(vv * 100, 2),
                "single_tag": {"median_cm": summarize(rs)["all"].get("median_cm"),
                               "p90_cm": summarize(rs)["all"].get("p90_cm"),
                               "bias_cm_xyz": summarize(rs)["bias_cm_xyz"]}}
    ratios, errs = pair_scale(rows_cal, board)
    if ratios:
        result["tag_pair_scale"] = {"ratio_mean": round(float(np.mean(ratios)), 4),
                                    "abs_err_cm_p90": round(float(np.percentile(np.abs(errs), 90)) * 100, 2)}
    return result, rows_cal, rows_current, M_ba, T_bb, board


def _level(R):
    """Rotation taking base +z to the board normal (tilt only)."""
    z = R[:, 2]
    axis = np.cross([0, 0, 1.0], z)
    s, c = np.linalg.norm(axis), float(z[2])
    if s < 1e-12:
        return np.eye(3)
    axis /= s
    Kx = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    angle = math.atan2(s, c)
    return np.eye(3) + math.sin(angle) * Kx + (1 - math.cos(angle)) * Kx @ Kx


def _print(result):
    cm, cal = result["current_mount"], result["calibrated_mount"]
    print(f"{result['frames_with_board']}/{result['frames']} frames with a board pose, "
          f"{result['views']} views, board PnP {result['board_pnp_rms_px']} px RMS")
    print("\nCamera mount (wrist_3_link -> camera):")
    print(f"  current    : board lands within {cm['board_spread_horizontal_cm_max']} cm horizontally, "
          f"{cm['board_spread_vertical_cm_max']} cm vertically, {cm['board_rot_spread_deg_max']} deg across views")
    print(f"  calibrated : within {cal['board_spread_horizontal_cm_max']} cm horizontally, "
          f"{cal['board_spread_vertical_cm_max']} cm vertically, {cal['board_rot_spread_deg_max']} deg "
          f"(bundle adjustment {cal['bundle_adjustment_rms_px']} px RMS)")
    if not cal["converged"]:
        print("  NOT CONVERGED: the views still disagree after calibration, so the suggested mount is not\n"
              "  reliable (and --write-alignment is refused). Measure the board (vertex to vertex, a marker's\n"
              "  black square, flatness), fix hex_board.yaml and re-run with --eval; if it still does not\n"
              "  converge, capture again with the board in a second position and rotated.")
    print(f"  change     : {cal['change_vs_current_mm']} mm, {cal['change_vs_current_deg']} deg")
    print(f"  camera_mount: translation {cal['translation']}  quaternion_xyzw {cal['quaternion_xyzw']}")
    print("  hand-eye starts (board spread, cm median/max): " + ", ".join(
        f"{k} {v['board_spread_cm_median']}/{v['board_spread_cm_max']}"
        for k, v in result["mount_candidates"].items()))
    if "marker_placement_vs_spec" in result:
        print(f"\nMarker placement estimated from the data (vs the spec; the lowest ID anchors the board): "
              f"reprojection {result['bundle_adjustment_rms_px_spec_geometry']} px with the spec geometry -> "
              f"{result['calibrated_mount']['bundle_adjustment_rms_px']} px; board PnP "
              f"{result['board_pnp_rms_px']} -> {result.get('board_pnp_rms_px_refined_geometry')} px")
        for i, a in result["marker_placement_vs_spec"].items():
            print(f"  marker {i}: dx {a['dx_mm']:+.1f} mm  dy {a['dy_mm']:+.1f} mm  rotation {a['rotation_deg']:+.2f} deg")
    for run, b in result["board_in_base"].items():
        print(f"\nBoard in base_link{'' if len(result['board_in_base']) == 1 else f' (capture {run})'}: "
              f"centre {b['centre_m']} m, tilt {b['tilt_from_level_deg']} deg, yaw {b['yaw_deg']} deg")
    for run, r in (result.get("per_run_current_mount") or {}).items():
        t = r["single_tag"]
        print(f"  capture {run}, current mount: board within {r['board_spread_horizontal_cm_max']} cm horizontally, "
              f"{r['board_spread_vertical_cm_max']} cm vertically; single tags median {t['median_cm']} cm, "
              f"p90 {t['p90_cm']} cm, bias {t['bias_cm_xyz']} cm")
    print("\nExpected single-tag error (alignment method vs board geometry), horizontal, cm:")
    print(f"  {'':24s}{'current mount':>30s}{'calibrated mount':>30s}")
    for key in result["single_tag_error_calibrated_mount"]:
        a = result["single_tag_error_current_mount"][key]
        c = result["single_tag_error_calibrated_mount"][key]
        if isinstance(c, dict):
            fmt = lambda s: (f"med {s['median_cm']} p90 {s['p90_cm']} (n {s['n']})" if s.get("n") else "-")
            print(f"  {key:24s}{fmt(a):>30s}{fmt(c):>30s}")
        else:
            print(f"  {key:24s}{str(a):>30s}{str(c):>30s}")
    if "tag_pair_scale" in result:
        s = result["tag_pair_scale"]
        print(f"\nTag-pair distances: scale {s['ratio_mean']} (1.0 = exact), 90% within {s['abs_err_cm_p90']} cm")


def _write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plots(out, rows_current, rows_cal):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for rows, label in ((rows_current, "current mount"), (rows_cal, "calibrated mount")):
        axes[0].scatter([r["range_m"] for r in rows], [100 * r["horizontal_m"] for r in rows], s=6, label=label, alpha=0.6)
        axes[1].scatter([r["radius_px"] for r in rows], [100 * r["horizontal_m"] for r in rows], s=6, label=label, alpha=0.6)
    axes[0].set_xlabel("camera to tag (m)")
    axes[1].set_xlabel("tag distance from image centre (px)")
    for ax in axes:
        ax.set_ylabel("single-tag horizontal error (cm)")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "single_tag_error.png", dpi=120)
    plt.close(fig)


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", metavar="RUN",
                        help="Folder(s) from calibration_capture; several = several board placements")
    parser.add_argument("--min-markers", type=int, default=3, help="Board markers needed per frame (default 3)")
    parser.add_argument("--intrinsics", metavar="OST_YAML",
                        help="Camera intrinsics to use instead of the recorded CameraInfo "
                             "(ROS camera_calibration ost.yaml: camera_matrix, distortion_coefficients)")
    parser.add_argument("--board", metavar="HEX_BOARD_YAML",
                        help="Board definition to use instead of the one saved with the run")
    parser.add_argument("--spec-geometry", action="store_true",
                        help="Use the board exactly as configured (do not estimate marker placement)")
    parser.add_argument("--write-alignment", metavar="ALIGNMENT_YAML",
                        help="Write the calibrated camera_mount into this alignment.yaml")
    parsed = parser.parse_args(args)
    observations = []
    for index, run in enumerate(parsed.runs):
        board_i, K_i, D_i, M0_i, obs, _ = load_run(run, parsed.board, index)
        if index == 0:
            board, K, D, M0 = board_i, K_i, D_i, M0_i
        elif not (np.allclose(K_i, K) and np.allclose(M0_i, M0)):
            raise SystemExit(f"{run} was recorded with different intrinsics or camera_mount")
        observations += obs
    if parsed.intrinsics:
        ost = yaml.safe_load(Path(parsed.intrinsics).read_text())
        K = np.asarray(ost["camera_matrix"]["data"], dtype=float).reshape(3, 3)
        D = np.asarray(ost["distortion_coefficients"]["data"], dtype=float)
        print(f"Intrinsics from {parsed.intrinsics}: fx {K[0, 0]:.2f} fy {K[1, 1]:.2f} "
              f"cx {K[0, 2]:.2f} cy {K[1, 2]:.2f} distortion {D.round(5).tolist()}")
    result, rows_cal, rows_current, M_ba, T_bb, board = analyse(
        board, K, D, M0, observations, parsed.min_markers, refine_markers=not parsed.spec_geometry)
    _print(result)
    out = Path(parsed.runs[-1]) / ("calibration" if len(parsed.runs) == 1 else "calibration_joint")
    out.mkdir(exist_ok=True)
    (out / "result.yaml").write_text(yaml.safe_dump(result, sort_keys=False))
    _write_csv(out / "detections.csv", rows_cal)
    _plots(out, rows_current, rows_cal)
    print(f"\nWrote {out}/result.yaml, detections.csv")
    if parsed.write_alignment:
        cal = result["calibrated_mount"]
        if not cal["converged"]:
            raise SystemExit("Not writing camera_mount: the calibration did not converge (see above)")
        write_alignment_mount(parsed.write_alignment, cal["translation"], cal["quaternion_xyzw"])
        print(f"Updated camera_mount in {parsed.write_alignment}")


if __name__ == "__main__":
    main()
