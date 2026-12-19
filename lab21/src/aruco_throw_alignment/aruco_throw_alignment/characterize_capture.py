"""Perception error survey, one placement: deployed multi-view estimates + their ground truth.

Two ways to get the ground truth (no camera in the loop for either):

--board (default for surveys): the hex calibration board lies somewhere on the floor, with any
  extra test tags (--extra-tags, e.g. the 48.4 mm cup-size tags) taped flat on its interior.
  The robot photographs the board from ~30 truth views around it (three heights, pan, wrist-1
  tilt, wrist-3 roll; only pose sets checked to keep every arm point 5 cm above the base) and
  saves them; characterize_eval fits all placements together (one camera mount, factory
  intrinsics, a board pose per placement) so the robot's kinematics are the ruler.
--touch: the tool tip (--tip along tool0) is touched to each tag centre in freedrive.

Either way, every tag in view is then estimated by the alignment node's own pipeline,
unchanged (scan, rough bearing, search, 3-view median fusion) except that marker_to_goal is
zero (the estimate is the tag centre) and the test tags are added at their size. Results go
to OUT/samples.csv, the truth views to OUT/placement_NNN/, the swept floor to footprints.json.

    ros2 run aruco_throw_alignment characterize_capture --board --extra-tags 20 21 22 --extra-size 0.0484
"""
import argparse
import copy
import csv
import json
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from rclpy.duration import Duration
from rclpy.time import Time
from tf2_ros import TransformException

from aruco_throw_alignment.alignment_node import SAFE_SPEED, finish, init_ros
from aruco_throw_alignment.config import ConfigError, load_config
from aruco_throw_alignment.geometry import quaternion_matrix
from aruco_throw_alignment.perception_capture import PerceptionCapture

FIELDS = [
    "round", "time", "tag", "repeat", "est_x", "est_y", "est_z", "views", "view_spread_cm",
    "view_positions", "view_ranges_m", "view_pixels", "truth_x", "truth_y", "truth_z",
]
# Camera height families for the truth views (joints other than pan). "low" is the alignment
# search pose; "high" the earlier search pose; "mid" halfway in joint space. Offsets
# (pan, wrist 1, wrist 3) in rad: only combinations plan_calibration_views.py found keep every
# arm point >= 5 cm above the robot base (low with wrist 1 -0.1 does not, so it is left out).
HIGH_POSE = [3.16223652, -1.53365798, -1.17617345, -1.68071904, 1.55585635, -3.14324838]
VIEW_OFFSETS = {
    "low": [(0, 0, 0), (0, 0, -0.35), (0, 0, 0.35), (0, 0.10, 0), (0, 0.10, 0.35), (0, 0.10, -0.35),
            (-0.12, 0, 0), (0.12, 0, 0)],
    "mid": [(0, 0, 0), (0, 0, -0.35), (0, 0, 0.35), (0, -0.10, 0), (0, -0.10, -0.35), (0, -0.10, 0.35),
            (0, 0.10, 0), (0, 0.10, 0.35), (-0.12, 0, 0), (0.12, 0, 0)],
    "high": [(0, 0, 0), (0, 0, -0.35), (0, 0, 0.35), (0, -0.10, 0), (0, -0.10, -0.35), (0, -0.10, 0.35),
             (0, 0.10, 0), (0, 0.10, -0.35), (0, 0.10, 0.35), (-0.12, 0, 0), (0.12, 0, 0)],
}


def survey_config(config, tags, sizes):
    """The alignment config with the cup offset removed and `tags` at `sizes` (one or per tag)."""
    sizes = [sizes] * len(tags) if np.isscalar(sizes) else list(sizes)
    raw = copy.deepcopy(config.raw)
    raw["marker_to_goal"] = {"translation": [0.0, 0.0, 0.0], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0]}
    targets = [t for t in raw["markers"]["targets"] if int(t["id"]) not in tags]
    raw["markers"]["targets"] = targets + [{"id": int(t), "size_m": float(s)} for t, s in zip(tags, sizes)]
    return replace(config, raw=raw)


def truth_views(search_pose, centre_pan):
    """Joint poses for the board truth views, centred on `centre_pan`."""
    low = list(search_pose)
    families = {"low": low, "mid": [(a + b) / 2.0 for a, b in zip(low, HIGH_POSE)], "high": HIGH_POSE}
    views = []
    for name, base in families.items():
        for d_pan, d_wrist1, d_wrist3 in VIEW_OFFSETS[name]:
            q = list(base)
            q[0] = centre_pan + d_pan
            q[3] += d_wrist1
            q[5] += d_wrist3
            views.append((f"{name} pan{d_pan:+.2f} w1{d_wrist1:+.2f} w3{d_wrist3:+.2f}", q))
    return views


def floor_footprint(T_base_cam, K, width, height, floor_z):
    """Floor polygon (base x, y) seen by the camera at this pose, or None."""
    out = []
    for u, v in [(0, 0), (width, 0), (width, height), (0, height)]:
        d = T_base_cam[:3, :3] @ np.linalg.solve(K, [u, v, 1.0])
        if d[2] >= -1e-6:
            return None
        s = (floor_z - T_base_cam[2, 3]) / d[2]
        p = T_base_cam[:3, 3] + s * d
        out.append([round(float(p[0]), 4), round(float(p[1]), 4)])
    return out


class Characterize(PerceptionCapture):
    def __init__(self, config, tags, repeats, out_dir, floor_z, mode, tip=0.0, board_config=None,
                 extra_tags=(), extra_size=None, frames_per_view=3):
        super().__init__(config, True, Path(out_dir), frames_per_view, step_rad=0.15, passes=1,
                         depth_topic="", settle_seconds=0.5)
        self.tags = list(tags)
        self.repeats = repeats
        self.survey_dir = Path(out_dir)
        self.floor_z = floor_z
        self.mode = mode
        self.tip = tip
        self.board_config = board_config
        self.extra_tags = list(extra_tags)
        self.extra_size = extra_size
        self.view_log = []
        self.footprints = []
        self.recording_footprint = False

    def _lookup(self, child):
        try:
            t = self.tf_buffer.lookup_transform(self.raw["frames"]["base"], child, Time(),
                                                timeout=Duration(seconds=0.5))
        except TransformException as exc:
            self.get_logger().warn(f"No transform to {child}: {exc}")
            return None
        tr, ro = t.transform.translation, t.transform.rotation
        T = np.eye(4)
        T[:3, :3] = quaternion_matrix([ro.x, ro.y, ro.z, ro.w])
        T[:3, 3] = [tr.x, tr.y, tr.z]
        return T

    # Every view the multi-view pipeline takes goes through _estimate_goal: log it.
    def _estimate_goal(self, *args, **kwargs):
        result = super()._estimate_goal(*args, **kwargs)
        observation = self.latest_observations.get(self.selected_marker_id)
        if result is not None and observation is not None:
            self.view_log.append({
                "position": [round(float(v), 5) for v in result[0]],
                "range_m": round(float(np.linalg.norm(observation.detection.position_camera)), 4),
                "pixel": [round(float(v), 1) for v in observation.detection.center_px],
            })
        return result

    # The scan's pan steps go through _short_joint_move: record what the camera covers.
    def _short_joint_move(self, positions, seconds, label):
        ok = super()._short_joint_move(positions, seconds, label)
        if ok and self.recording_footprint and self.camera_info_message is not None:
            T = self._lookup(self.raw["frames"]["camera"])
            if T is not None:
                info = self.camera_info_message
                poly = floor_footprint(T, np.asarray(info.k, float).reshape(3, 3), info.width,
                                       info.height, self.floor_z)
                if poly:
                    self.footprints.append(poly)
        return ok

    def _touch(self, tag):
        """Ground truth for one tag: the tool tip in freedrive. None if skipped."""
        while rclpy.ok():
            try:
                answer = self._read_terminal(
                    f"  Touch the CENTRE of tag {tag} with the tool tip (freedrive), then ENTER "
                    f"(s = skip): ").strip().lower()
            except (EOFError, OSError):
                return None
            if answer == "s":
                return None
            end = time.monotonic() + 0.3
            while time.monotonic() < end:
                rclpy.spin_once(self, timeout_sec=0.05)
            T = self._lookup("tool0")
            if T is None:
                continue
            tip = T[:3, 3] + T[:3, 2] * self.tip
            if abs(tip[2] - self.floor_z) > 0.04:
                print(f"  Tip at z {tip[2]:+.3f} m, not at the floor ({self.floor_z:+.3f}): touch again")
                continue
            print(f"  tag {tag}: truth ({tip[0]:+.4f}, {tip[1]:+.4f}, {tip[2]:+.4f}) m")
            return tip
        return None

    def _board_truth_views(self, round_id, board_tags):
        """Photograph the board from the truth views; frames to placement_NNN/ (calibration format)."""
        candidates = [c for tag in board_tags for c in self.discovery_samples[tag]["shoulder_candidates"]]
        centre_pan = float(np.median(candidates))
        views = truth_views(self.config.search_pose, centre_pan)
        self.out_dir = self.survey_dir / f"placement_{round_id:03d}"
        (self.out_dir / "frames").mkdir(parents=True, exist_ok=True)
        self._write_session([q[0] for _, q in views])
        session_path = self.out_dir / "session.json"
        session = json.loads(session_path.read_text())
        session["calibration"] = yaml.safe_load(Path(self.board_config).read_text())
        session["views"] = [q for _, q in views]
        session["survey"] = {"round": round_id, "extra_tags": self.extra_tags, "extra_size_m": self.extra_size}
        session_path.write_text(json.dumps(session, indent=2))
        self.get_logger().info(f"TRUTH VIEWS: {len(views)} views centred on pan {centre_pan:.3f} rad")
        with open(self.out_dir / "frames.jsonl", "w", encoding="utf-8") as meta:
            for index, (label, q) in enumerate(views):
                if not self._move_with_moveit(q, f"truth view {index + 1}/{len(views)} ({label})"):
                    self.get_logger().warn(f"Truth view {index + 1} unreachable; skipped")
                    continue
                self._capture_stop(index, meta)
        self.out_dir = self.survey_dir

    def run(self):
        if not self._wait_for_startup():
            return False
        self.survey_dir.mkdir(parents=True, exist_ok=True)
        samples_path = self.survey_dir / "samples.csv"
        previous = list(csv.DictReader(open(samples_path))) if samples_path.exists() else []
        round_id = 1 + max((int(r["round"]) for r in previous), default=0)
        if not self.set_speed_slider(SAFE_SPEED):
            return False
        what = ("the hex board flat on the floor" + (f" with tags {self.extra_tags} taped on it" if self.extra_tags else "")
                if self.mode == "board" else f"tags {self.tags} flat on the floor")
        if not self._confirm(f"Placement {round_id}: {what}, no cup-holder tags in view, robot clear. Start?"):
            return False
        if not self._move_with_moveit(list(self.config.search_pose), "search pose"):
            return False
        self.recording_footprint = True
        scanned = self._scan_environment()
        self.recording_footprint = False
        if not scanned:
            return False
        found = [t for t in self.tags if t in self.discovery_samples]
        missing = sorted(set(self.tags) - set(found))
        if missing:
            self.get_logger().warn(f"Not seen in the scan, skipped this placement: {missing}")
        if self.mode == "board":
            board_tags = [t for t in found if t in (1, 2, 3, 4, 5)]
            if len(board_tags) < 3:
                self.get_logger().error(f"Only board tags {board_tags} seen: need 3+ to place the board")
                return False
            self._board_truth_views(round_id, board_tags)
        results = {}
        for tag in found:
            results[tag] = []
            for repeat in range(self.repeats):
                self.selected_marker_id = tag
                self.view_log = []
                if not self._move_to_selected_tag():
                    return False
                found_now = self._search_for_marker()
                if found_now is None:
                    return False
                estimate = self._estimate_multiview() if found_now else None
                if estimate is None:
                    self.get_logger().warn(f"Tag {tag} repeat {repeat + 1}: no estimate")
                    continue
                positions = np.array([v["position"] for v in self.view_log]) if self.view_log else None
                spread = (float(np.max(np.linalg.norm(positions[:, :2] - estimate[0][:2], axis=1))) * 100
                          if positions is not None else 0.0)
                results[tag].append((repeat, estimate[0], list(self.view_log), spread))
                self.get_logger().info(f"SURVEY tag {tag} repeat {repeat + 1}/{self.repeats}: "
                                       f"{np.round(estimate[0], 4).tolist()}")
        truths = {}
        if self.mode == "touch" and results:
            print("\nGROUND TRUTH: put the arm in freedrive and touch each tag centre.")
            for tag in results:
                truths[tag] = self._touch(tag)
            print("Take the arm out of freedrive before the next placement.")
        stamp = datetime.now().isoformat(timespec="seconds")
        with open(samples_path, "a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            if not previous:
                writer.writeheader()
            for tag, rows in results.items():
                truth = truths.get(tag)
                for repeat, position, views, spread in rows:
                    writer.writerow({
                        "round": round_id, "time": stamp, "tag": tag, "repeat": repeat,
                        "est_x": f"{position[0]:.5f}", "est_y": f"{position[1]:.5f}", "est_z": f"{position[2]:.5f}",
                        "views": len(views), "view_spread_cm": f"{spread:.2f}",
                        "view_positions": json.dumps([v["position"] for v in views]),
                        "view_ranges_m": json.dumps([v["range_m"] for v in views]),
                        "view_pixels": json.dumps([v["pixel"] for v in views]),
                        "truth_x": "" if truth is None else f"{truth[0]:.5f}",
                        "truth_y": "" if truth is None else f"{truth[1]:.5f}",
                        "truth_z": "" if truth is None else f"{truth[2]:.5f}",
                    })
        footprint_path = self.survey_dir / "footprints.json"
        stored = json.loads(footprint_path.read_text()) if footprint_path.exists() else {}
        stored[str(round_id)] = self.footprints
        footprint_path.write_text(json.dumps(stored))
        self.get_logger().info(
            f"PLACEMENT {round_id} DONE: {sum(len(r) for r in results.values())} estimates of "
            f"{len(results)} tags. Move the board and run again, or: "
            f"ros2 run aruco_throw_alignment characterize_eval {self.survey_dir}")
        return True


def main(args=None):
    share = Path(get_package_share_directory("aruco_throw_alignment")) / "config"
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(share / "alignment.yaml"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--board", action="store_true", help="Ground truth from the hex board (no measuring)")
    mode.add_argument("--touch", action="store_true", help="Ground truth by touching each tag with the tool tip")
    parser.add_argument("--board-config", default=str(share / "hex_board.yaml"))
    parser.add_argument("--extra-tags", type=int, nargs="*", default=[],
                        help="--board: test tags taped on the board (DICT_5X5_250 IDs, not 1-5)")
    parser.add_argument("--extra-size", type=float, default=None, help="Their black-square side, m")
    parser.add_argument("--tags", type=int, nargs="*", default=[], help="--touch: the test tag IDs")
    parser.add_argument("--size", type=float, default=None, help="--touch: their size, m")
    parser.add_argument("--tip", type=float, default=None, help="--touch: tool tip, m along tool0 z")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--frames-per-view", type=int, default=3)
    parser.add_argument("--floor-z", type=float, default=-0.93, help="Floor height in base_link, m")
    parser.add_argument("--out", default="perception_survey")
    parsed, ros_args = parser.parse_known_args(args)
    base_config = load_config(parsed.config)
    if parsed.board:
        if parsed.extra_tags and parsed.extra_size is None:
            parser.error("--extra-tags needs --extra-size")
        if set(parsed.extra_tags) & {1, 2, 3, 4, 5}:
            parser.error("extra tags must not use the board's IDs 1-5")
        board_size = float(yaml.safe_load(Path(parsed.board_config).read_text())["board"]["marker_size_m"])
        tags = [1, 2, 3, 4, 5] + list(parsed.extra_tags)
        sizes = [board_size] * 5 + [parsed.extra_size] * len(parsed.extra_tags)
    else:
        if not parsed.tags or parsed.size is None or parsed.tip is None:
            parser.error("--touch needs --tags, --size and --tip")
        tags, sizes = list(parsed.tags), parsed.size
    try:
        config = survey_config(base_config, tags, sizes)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        raise SystemExit(2)
    init_ros(ros_args)
    node = Characterize(config, tags, parsed.repeats, Path(parsed.out).resolve(), parsed.floor_z,
                        "board" if parsed.board else "touch", tip=parsed.tip or 0.0,
                        board_config=parsed.board_config, extra_tags=parsed.extra_tags,
                        extra_size=parsed.extra_size, frames_per_view=parsed.frames_per_view)
    success = False
    try:
        success = node.run()
    except KeyboardInterrupt:
        node.get_logger().warn("Interrupted by operator")
    finally:
        finish(node)
    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
