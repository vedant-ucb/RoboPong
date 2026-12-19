"""Which camera intrinsics are right? Compare camera-to-board distance against a tape measure.

The two candidate calibrations disagree mainly on focal length, and a focal-length error scales
every distance the camera estimates. This tool needs no robot motion, kinematics or camera
mount: aim the camera square-on at the hex board (0.8 - 1.5 m away), and it

  1. records --frames frames and fits the board's pose with each set of intrinsics
     (A: the camera's CameraInfo, B: --ost, a ROS camera_calibration ost.yaml),
  2. prints the camera-to-board-centre distance under each, how square-on the view is, and
     the same for a single tag (--tag-id/--tag-size) if one is in view,
  3. asks for the tape-measured distance from the camera's front glass to the board centre,
  4. appends a row to results.csv, and once two or more distances are recorded fits
     measured = k * estimated + c per calibration: k = 1 means the focal length is right
     (k = 1.03 means distances read 3 % short); c is minus the distance from the glass back to
     the optical centre, a few mm.

    ros2 run aruco_throw_alignment intrinsics_check --ost config/intrinsics_checkerboard_20261216.yaml
"""
import argparse
import csv
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from aruco_throw_alignment.hex_board import (
    board_detections,
    estimate_board_pose,
    load_board,
    make_detector,
)


def load_ost(path):
    ost = yaml.safe_load(Path(path).read_text())
    return (np.asarray(ost["camera_matrix"]["data"], dtype=float).reshape(3, 3),
            np.asarray(ost["distortion_coefficients"]["data"], dtype=float))


def tag_distance(corners, size, K, D):
    """Single-tag IPPE distance (m) to the tag centre, lower-reprojection solution."""
    h = size / 2.0
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)
    ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, corners, K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return None
    best = None
    for rvec, tvec in zip(rvecs, tvecs):
        proj = cv2.projectPoints(obj, rvec, tvec, K, D)[0].reshape(-1, 2)
        err = float(np.sqrt(np.mean(np.sum((proj - corners) ** 2, axis=1))))
        if best is None or err < best[0]:
            best = (err, float(np.linalg.norm(tvec)))
    return best[1]


class Recorder(Node):
    def __init__(self, image_topic, info_topic):
        super().__init__("intrinsics_check")
        self.bridge = CvBridge()
        self.info = None
        self.frames = []
        self.want = 0
        self.create_subscription(CameraInfo, info_topic, self._on_info, qos_profile_sensor_data)
        self.create_subscription(Image, image_topic, self._on_image, qos_profile_sensor_data)

    def _on_info(self, msg):
        if self.info is None:
            self.info = msg

    def _on_image(self, msg):
        if self.info is not None and len(self.frames) < self.want:
            self.frames.append(self.bridge.imgmsg_to_cv2(msg, desired_encoding="mono8"))

    def record(self, count, timeout=20.0):
        self.frames, self.want = [], count
        deadline = time.monotonic() + timeout
        while rclpy.ok() and len(self.frames) < count and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
        return self.frames


def measure(frames, board, models, tag_id=None, tag_size=None):
    """{model: dict of median distances, spread, view angle, n} over the frames."""
    detect = make_detector(board)
    from aruco_throw_alignment.perception_eval import make_detector as tag_detector
    tags = tag_detector("DICT_5X5_250", "apriltag") if tag_id is not None else None
    out = {name: {"board": [], "angle": [], "rms": [], "tag": []} for name in models}
    for image in frames:
        corners, ids = detect(image)
        found = board_detections(board, corners, ids)
        tag_corners = None
        if tags is not None:
            tc, tids = tags(image)
            if tids is not None:
                for c, i in zip(tc, np.asarray(tids).reshape(-1)):
                    if int(i) == tag_id:
                        tag_corners = np.asarray(c, dtype=np.float64).reshape(4, 2)
        for name, (K, D) in models.items():
            pose = estimate_board_pose(board, found, K, D, min_markers=3)
            if pose is not None:
                out[name]["board"].append(float(np.linalg.norm(pose["t"])))
                # 0 deg = optical axis perpendicular to the board
                out[name]["angle"].append(math.degrees(math.acos(abs(pose["R"][2, 2]))))
                out[name]["rms"].append(pose["rms_px"])
            if tag_corners is not None:
                d = tag_distance(tag_corners, tag_size, K, D)
                if d is not None:
                    out[name]["tag"].append(d)
    summary = {}
    for name, v in out.items():
        summary[name] = {
            "n": len(v["board"]),
            "board_m": float(np.median(v["board"])) if v["board"] else None,
            "board_spread_mm": float(np.std(v["board"]) * 1000) if v["board"] else None,
            "view_angle_deg": float(np.median(v["angle"])) if v["angle"] else None,
            "board_rms_px": float(np.median(v["rms"])) if v["rms"] else None,
            "tag_m": float(np.median(v["tag"])) if v["tag"] else None,
        }
    return summary


def fit(rows, model):
    """measured = k * estimated + c over the recorded rows for one model (None below 2 rows)."""
    pts = [(float(r[f"{model}_board_m"]), float(r["tape_m"])) for r in rows
           if r.get(f"{model}_board_m") not in (None, "", "None")]
    if len(pts) < 2:
        return None
    est, tape = np.array(pts).T
    if np.ptp(est) < 0.15:
        return "need two distances at least 15 cm apart"
    k, c = np.polyfit(est, tape, 1)
    resid = tape - (k * est + c)
    return k, c, float(np.sqrt(np.mean(resid ** 2)))


def main(args=None):
    share = Path(get_package_share_directory("aruco_throw_alignment")) / "config"
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ost", required=True, help="Candidate intrinsics (ROS camera_calibration ost.yaml)")
    parser.add_argument("--board", default=str(share / "hex_board.yaml"))
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--tag-id", type=int, default=None, help="Also report this single tag (DICT_5X5_250)")
    parser.add_argument("--tag-size", type=float, default=None, help="Its black-square side, m (e.g. 0.0484)")
    parser.add_argument("--image", default="/camera/camera/color/image_raw")
    parser.add_argument("--camera-info", default="/camera/camera/color/camera_info")
    parser.add_argument("--out", default="intrinsics_check", help="Folder for results.csv and frames")
    parser.add_argument("--tape", type=float, default=None,
                        help="Tape distance (m) glass to board centre; asked interactively if omitted")
    parsed, ros_args = parser.parse_known_args(args)
    if (parsed.tag_id is None) != (parsed.tag_size is None):
        parser.error("--tag-id and --tag-size go together")
    board = load_board(parsed.board)
    out = Path(parsed.out).resolve()
    (out / "frames").mkdir(parents=True, exist_ok=True)

    rclpy.init(args=ros_args)
    node = Recorder(parsed.image, parsed.camera_info)
    try:
        frames = node.record(parsed.frames)
        info = node.info
    finally:
        node.destroy_node()
        rclpy.shutdown()
    if info is None or len(frames) < max(3, parsed.frames // 2):
        print(f"Only {len(frames)} frames (camera_info {'yes' if info else 'no'}): is the camera running?",
              file=sys.stderr)
        raise SystemExit(1)
    models = {
        "A": (np.asarray(info.k, dtype=float).reshape(3, 3), np.asarray(info.d, dtype=float)),
        "B": load_ost(parsed.ost),
    }
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for i, image in enumerate(frames[:3]):
        cv2.imwrite(str(out / "frames" / f"{stamp}_{i}.png"), image)
    summary = measure(frames, board, models, parsed.tag_id, parsed.tag_size)

    labels = {"A": "A current (CameraInfo)", "B": f"B {Path(parsed.ost).name}"}
    print(f"\n{len(frames)} frames")
    for name, s in summary.items():
        if not s["n"]:
            print(f"  {labels[name]:34s} board not found (need 3+ of its tags in view)")
            continue
        line = (f"  {labels[name]:34s} camera -> board centre {s['board_m']:.4f} m "
                f"(+-{s['board_spread_mm']:.1f} mm, {s['n']} frames, fit {s['board_rms_px']:.2f} px)")
        if s["tag_m"] is not None:
            line += f" | tag {parsed.tag_id}: {s['tag_m']:.4f} m"
        print(line)
    angle = summary["A"]["view_angle_deg"]
    if angle is not None:
        print(f"  view angle {angle:.1f} deg from square-on"
              + ("  (tilt the camera to under ~10 deg for the tape to match)" if angle > 10 else ""))

    tape = parsed.tape
    if tape is None:
        raw = input("\nTape distance, camera front glass -> board centre, in metres (ENTER to skip): ").strip()
        tape = float(raw) if raw else None
    if tape is None:
        return
    row = {"time": stamp, "tape_m": tape, "view_angle_deg": angle}
    for name, s in summary.items():
        row[f"{name}_board_m"] = s["board_m"]
        row[f"{name}_tag_m"] = s["tag_m"]
        if s["board_m"]:
            print(f"  {labels[name]:34s} tape / estimate = {tape / s['board_m']:.4f}")
    path = out / "results.csv"
    rows = list(csv.DictReader(open(path))) if path.exists() else []
    rows.append({k: ("" if v is None else v) for k, v in row.items()})
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n{len(rows)} distance(s) in {path}")
    for name in models:
        result = fit(rows, name)
        if result is None:
            print(f"  {labels[name]:34s} record another distance (15+ cm different) to fit the scale")
        elif isinstance(result, str):
            print(f"  {labels[name]:34s} {result}")
        else:
            k, c, rms = result
            print(f"  {labels[name]:34s} scale k = {k:.4f} ({(k - 1) * 100:+.1f} % focal error), "
                  f"glass offset c = {c * 1000:+.1f} mm, fit residual {rms * 1000:.1f} mm")
    print("  k close to 1.000 is the right calibration; c should be a few mm negative (the optical centre "
          "sits behind the glass).")


if __name__ == "__main__":
    main()
