#!/usr/bin/env python3
"""Plan the camera views for the hex-board calibration and write them into hex_board.yaml.

Uses lab20's UR7e forward kinematics (checked against the live TF to 1 mm) with the camera
mount from alignment.yaml. Starting from the alignment search pose (camera 1.20 m above the
floor) and the older high pose (1.63 m), it varies

  * shoulder pan  - the board left / centre / right in the image,
  * wrist 1       - camera pitch, the board higher / lower in the image,
  * wrist 3       - camera roll about its own axis,

because a camera-mount (hand-eye) solve needs rotations about more than one axis: base turns
alone are all about one vertical axis and leave the mount underdetermined. A view is kept
only if every board corner projects at least MARGIN_PX inside the image and every arm point,
including a 20 cm gripper/tool point, stays SAFE_Z_M above the robot base (MoveIt in the lab21
launch has no table or floor model). Offline; no robot motion.

    lab20/src/ur7e_sim/.venv/bin/python lab21/src/aruco_throw_alignment/tools/plan_calibration_views.py --write
"""
import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve()
PACKAGE = HERE.parents[1]
REPO = HERE.parents[4]
sys.path.insert(0, str(PACKAGE))
sys.path.insert(0, str(REPO / "lab20" / "src" / "ur7e_throw"))

from aruco_throw_alignment.hex_board import load_board  # noqa: E402
from ur7e_throw.fitted_trajectory import forward  # noqa: E402

K = np.array([[921.681, 0, 641.578], [0, 922.081, 370.337], [0, 0, 1.0]])
W, H = 1280, 720
MARGIN_PX = 40
SAFE_Z_M = 0.05
HIGH_POSE = [3.16223652, -1.53365798, -1.17617345, -1.68071904, 1.55585635, -3.14324838]


def camera_pose(q, mount):
    links = forward(q, 0.20)[3]
    return links[6] @ mount


def lowest_point(q):
    ball, _, tool, links = forward(q, 0.20)
    return min([ball[2], tool[2, 3]] + [link[2, 3] for link in links[2:]])


def project(cam, points):
    pc = (points - cam[:3, 3]) @ cam[:3, :3]
    if np.any(pc[:, 2] <= 0.1):
        return None
    return np.column_stack([K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2], K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]])


def board_points(board, placement):
    cx, cy = placement["centre_base_m"]
    z = placement["floor_z_m"]
    # yaw_deg = 0: board +Y (toward V3) points away from the robot (+x base), +Z up, so
    # board +X = base -y. yaw_deg turns the board counterclockwise seen from above.
    a = math.radians(float(placement.get("yaw_deg", 0.0)))
    turn = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
    R = turn @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]])
    corners = np.vstack([board.marker_corners(i) for i in sorted(board.markers)])
    return corners @ R.T + [cx, cy, z]


def centre_pan(q, mount, target):
    """Pan that puts `target` on the image's centre column (1-D search around q[0])."""
    best = None
    for pan in np.linspace(q[0] - 0.6, q[0] + 0.6, 241):
        qq = list(q)
        qq[0] = pan
        px = project(camera_pose(qq, mount), target[None])
        if px is not None and (best is None or abs(px[0, 0] - W / 2) < best[0]):
            best = (abs(px[0, 0] - W / 2), pan)
    return best[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibration", type=Path, default=PACKAGE / "config" / "hex_board.yaml")
    ap.add_argument("--alignment", type=Path, default=PACKAGE / "config" / "alignment.yaml")
    ap.add_argument("--write", action="store_true", help="Write the views into the calibration file")
    ap.add_argument("--centre", type=float, nargs=2, metavar=("X", "Y"),
                    help="Board centre in base_link (m) for this capture, e.g. after moving the board")
    ap.add_argument("--yaw", type=float, default=None,
                    help="Board yaw (deg): 0 = top vertex pointing away from the robot")
    args = ap.parse_args()

    calib = yaml.safe_load(args.calibration.read_text())
    alignment = yaml.safe_load(args.alignment.read_text())
    board = load_board(args.calibration)
    mount = np.eye(4)
    mount[:3, 3] = alignment["camera_mount"]["translation"]
    if any(abs(v) > 1e-9 for v in alignment["camera_mount"]["quaternion_xyzw"][:3]):
        raise SystemExit("This planner assumes the identity camera-mount rotation in alignment.yaml")
    if args.centre is not None:
        calib["placement"]["centre_base_m"] = [float(v) for v in args.centre]
    if args.yaw is not None:
        calib["placement"]["yaw_deg"] = float(args.yaw)
    points = board_points(board, calib["placement"])
    centre = points.mean(axis=0)
    low_pose = list(alignment["poses"]["search"])
    mid_pose = [(a + b) / 2.0 for a, b in zip(low_pose, HIGH_POSE)]  # halfway in joint space
    bases = {"low": low_pose, "mid": mid_pose, "high": HIGH_POSE}

    kept = []
    for base_name, base in bases.items():
        base = list(base)
        base[0] = centre_pan(base, mount, centre)
        for d_pan in (0.0, -0.12, 0.12):
            for d_wrist1 in (0.0, -0.10, 0.10):
                for d_wrist3 in (0.0, -0.35, 0.35):
                    # Keep the set small but varied: one axis changed at a time, plus 2 combos.
                    changed = sum(v != 0 for v in (d_pan, d_wrist1, d_wrist3))
                    if changed > 1 and not (d_wrist1 and d_wrist3 and not d_pan):
                        continue
                    q = list(base)
                    q[0] += d_pan
                    q[3] += d_wrist1
                    q[5] += d_wrist3
                    px = project(camera_pose(q, mount), points)
                    low = lowest_point(q)
                    inside = px is not None and bool(np.all(
                        (px[:, 0] >= MARGIN_PX) & (px[:, 0] <= W - MARGIN_PX)
                        & (px[:, 1] >= MARGIN_PX) & (px[:, 1] <= H - MARGIN_PX)))
                    cam = camera_pose(q, mount)
                    rng = float(np.linalg.norm(centre - cam[:3, 3]))
                    label = f"{base_name} pan{d_pan:+.2f} w1{d_wrist1:+.2f} w3{d_wrist3:+.2f}"
                    status = "keep" if inside and low >= SAFE_Z_M else (
                        "board not fully in view" if not inside else f"arm {low:+.3f} m vs base")
                    print(f"{label:34s} range {rng:.2f} m  lowest {low:+.3f} m  {status}")
                    if status == "keep":
                        kept.append((label, [round(float(v), 6) for v in q], rng))
    print(f"\n{len(kept)} views kept")
    if not args.write:
        return
    lines = ["  views:"]
    for label, q, rng in kept:
        lines.append(f"    - {q}  # {label}, camera to board centre {rng:.2f} m")
    text = args.calibration.read_text()
    p = calib["placement"]
    text = re.sub(r"  centre_base_m: \[[^\]]*\]", f"  centre_base_m: [{p['centre_base_m'][0]:.2f}, {p['centre_base_m'][1]:.2f}]", text, count=1)
    if "yaw_deg" in p:
        if re.search(r"^  yaw_deg:", text, flags=re.M):
            text = re.sub(r"^  yaw_deg:.*$", f"  yaw_deg: {p['yaw_deg']:.1f}", text, count=1, flags=re.M)
        else:
            text = re.sub(r"^(  floor_z_m:.*)$", rf"\1\n  yaw_deg: {p['yaw_deg']:.1f}", text, count=1, flags=re.M)
    text, count = re.subn(r"  views:.*\Z", "\n".join(lines) + "\n", text, flags=re.S)
    if count != 1:
        raise SystemExit("Could not find the `views:` entry at the end of the calibration file")
    args.calibration.write_text(text)
    print(f"Wrote {len(kept)} views to {args.calibration}")


if __name__ == "__main__":
    main()
