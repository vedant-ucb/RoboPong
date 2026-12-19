"""Photograph the hex calibration board from every planned view and record the camera pose.

Moves through `capture.views` in hex_board.yaml with collision-aware MoveIt at the 20 % speed
slider, waits for the arm to settle at each view, and saves the raw frames plus the
base_link -> camera transform at each frame's timestamp (the same recording format as
perception_capture). Nothing is estimated here: calibration_eval does all of it offline.

Lay the board first (see `placement` in hex_board.yaml), and keep any other tag with ID 1-5
(the cup holders) out of the camera's view: the board uses the same IDs.

    ros2 run aruco_throw_alignment calibration_capture --execute
    ros2 run aruco_throw_alignment calibration_capture        # no motion: frames at this pose
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory

from aruco_throw_alignment.alignment_node import SAFE_SPEED, finish, init_ros
from aruco_throw_alignment.config import ConfigError, load_config
from aruco_throw_alignment.perception_capture import PerceptionCapture


class CalibrationCapture(PerceptionCapture):
    def __init__(self, config, calibration_path, execute, out_dir, depth_topic):
        self.calibration_path = Path(calibration_path)
        self.calibration = yaml.safe_load(self.calibration_path.read_text())
        capture = self.calibration["capture"]
        super().__init__(config, execute, out_dir, int(capture.get("frames_per_view", 5)),
                         step_rad=0.15, passes=1, depth_topic=depth_topic,
                         settle_seconds=float(capture.get("settle_seconds", 0.5)))
        self.views = [[float(v) for v in view] for view in capture.get("views") or []]

    def run(self):
        if not self._wait_for_startup():
            return False
        if self.execute_enabled and not self.views:
            self.get_logger().error(
                "No views in the calibration file: run tools/plan_calibration_views.py --write")
            return False
        (self.out_dir / "frames").mkdir(parents=True, exist_ok=True)
        (self.out_dir / "depth").mkdir(exist_ok=True)
        views = self.views if self.execute_enabled else [list(self.positions)]
        self._write_session([view[self.config.shoulder_index] for view in views])
        session_path = self.out_dir / "session.json"
        session = json.loads(session_path.read_text())
        session["calibration"] = self.calibration
        session["views"] = views
        session_path.write_text(json.dumps(session, indent=2))
        (self.out_dir / "hex_board.yaml").write_text(self.calibration_path.read_text())
        placement = self.calibration.get("placement", {})
        self.get_logger().info(
            "CALIBRATION CAPTURE to %s: %d views x %d frames%s"
            % (self.out_dir, len(views), self.frames_per_stop,
               "" if self.execute_enabled else " (no motion: --execute not given)"))
        if self.execute_enabled:
            if not self.set_speed_slider(SAFE_SPEED):
                self.get_logger().error("Not moving: could not set the speed slider to 20 %")
                return False
            if not self._confirm(
                "Board flat on the floor, centre at base (%.2f, %.2f) m, top vertex pointing away "
                "from the robot, no other ID 1-5 tags in view. Move through %d views?"
                % (*placement.get("centre_base_m", [0.0, 0.0]), len(views))
            ):
                return False
        with open(self.out_dir / "frames.jsonl", "w", encoding="utf-8") as meta:
            for index, view in enumerate(views):
                if self.execute_enabled:
                    if not self._move_with_moveit(view, f"calibration view {index + 1}/{len(views)}"):
                        self.get_logger().warn(f"View {index + 1} unreachable; skipped")
                        continue
                self._capture_stop(index, meta)
        self.get_logger().info(
            f"CALIBRATION CAPTURE DONE: {self.frame_count} frames in {self.out_dir}.\n"
            f"  Analyse: ros2 run aruco_throw_alignment calibration_eval {self.out_dir}")
        return self.frame_count > 0


def main(args=None):
    share = Path(get_package_share_directory("aruco_throw_alignment")) / "config"
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(share / "alignment.yaml"))
    parser.add_argument("--calibration", default=str(share / "hex_board.yaml"))
    parser.add_argument("--execute", action="store_true",
                        help="Move through the views (otherwise record at the current pose)")
    parser.add_argument("--out", default=None,
                        help="Output folder (default calibration_runs/<date_time>)")
    parser.add_argument("--depth-topic", default="",
                        help="Aligned depth topic to record as well (default: none)")
    parsed, ros_args = parser.parse_known_args(args)
    try:
        config = load_config(parsed.config)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        raise SystemExit(2)
    out = Path(parsed.out or f"calibration_runs/{datetime.now():%Y%m%d_%H%M%S}").resolve()

    init_ros(ros_args)
    node = CalibrationCapture(config, parsed.calibration, parsed.execute, out, parsed.depth_topic)
    success = False
    try:
        success = node.run()
    except KeyboardInterrupt:
        node.get_logger().warn("Interrupted by operator")
    finally:
        finish(node)  # stops the arm and puts the speed slider back to 20 %
    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
