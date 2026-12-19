"""Record a perception dataset: raw camera frames plus the camera pose, at every stop of a sweep.

Sweeps shoulder_pan_joint over the same window as the alignment scan (search.shoulder_pan_min/max
in alignment.yaml, starting from poses.search) and, at each stop, waits for the arm to settle and
saves N grayscale frames (lossless PNG), the aligned depth frame if one is published, and the
base_link -> camera transform at each frame's timestamp. Every tag in view is recorded at once.

Nothing is estimated here: perception_eval runs every estimation method on the same frames
afterwards, so the methods are compared on identical data.

    ros2 run aruco_throw_alignment perception_capture --execute --out runs/exp1
    ros2 run aruco_throw_alignment perception_capture --out runs/still   # no motion: frames here
"""
import argparse
import collections
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.duration import Duration
from rclpy.time import Time
from sensor_msgs.msg import Image
from tf2_ros import TransformException

from aruco_throw_alignment.alignment_node import SAFE_SPEED, AlignmentNode, finish, init_ros
from aruco_throw_alignment.config import ConfigError, load_config


class PerceptionCapture(AlignmentNode):
    def __init__(self, config, execute, out_dir, frames_per_stop, step_rad, passes,
                 depth_topic, settle_seconds):
        super().__init__(config, execute=execute, assume_yes=False)
        self.out_dir = Path(out_dir)
        self.frames_per_stop = frames_per_stop
        self.step_rad = step_rad
        self.passes = passes
        self.settle_seconds = settle_seconds
        self.camera_info_message = None
        self.collect_after = None
        self.collected = []
        self.depth_messages = collections.deque(maxlen=15)
        self.depth_topic = depth_topic
        if depth_topic:
            self.create_subscription(Image, depth_topic, self.depth_messages.append, 10)
        self.frame_count = 0
        self.tags_seen = collections.Counter()

    # Keep the full CameraInfo and every image after the collection start time.
    def _on_camera_info(self, message):
        if self.camera_info_message is None:
            self.camera_info_message = message
        super()._on_camera_info(message)

    def _on_image(self, message):
        if self.collect_after is not None and _seconds(message.header.stamp) > self.collect_after:
            self.collected.append(message)
        super()._on_image(message)

    def _settle(self):
        """Wait until every joint is still for settle_seconds (at most 4 s)."""
        limit = float(self.raw["centering"]["stationary_velocity_rad_s"])
        deadline = time.monotonic() + 4.0
        still_since = None
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.02)
            moving = self.velocities is None or any(abs(v) > limit for v in self.velocities)
            if moving:
                still_since = None
            elif still_since is None:
                still_since = time.monotonic()
            elif time.monotonic() - still_since >= self.settle_seconds:
                return True
        self.get_logger().warn("Arm did not report still joints within 4 s; capturing anyway")
        return False

    def _camera_transform(self, stamp):
        frames = self.raw["frames"]
        for when, source in ((Time.from_msg(stamp), "stamp"), (Time(), "latest")):
            try:
                t = self.tf_buffer.lookup_transform(
                    frames["base"], frames["camera"], when, timeout=Duration(seconds=0.2)
                )
            except TransformException:
                continue
            tr, ro = t.transform.translation, t.transform.rotation
            return {"translation": [tr.x, tr.y, tr.z],
                    "quaternion_xyzw": [ro.x, ro.y, ro.z, ro.w]}, source
        return None, None

    def _matching_depth(self, stamp):
        if not self.depth_messages:
            return None
        target = _seconds(stamp)
        best = min(self.depth_messages, key=lambda m: abs(_seconds(m.header.stamp) - target))
        return best if abs(_seconds(best.header.stamp) - target) <= 0.05 else None

    def _capture_stop(self, stop, meta):
        self._settle()
        self.collected = []
        self.collect_after = _seconds(self.get_clock().now().to_msg())
        deadline = time.monotonic() + 5.0
        while (rclpy.ok() and len(self.collected) < self.frames_per_stop
               and time.monotonic() < deadline):
            rclpy.spin_once(self, timeout_sec=0.02)
        self.collect_after = None
        frames = self.collected[: self.frames_per_stop]
        if len(frames) < self.frames_per_stop:
            self.get_logger().warn(f"Stop {stop}: only {len(frames)} frames arrived in 5 s")
        stop_tags = set()
        for index, message in enumerate(frames):
            transform, source = self._camera_transform(message.header.stamp)
            if transform is None:
                self.get_logger().warn(f"Stop {stop} frame {index}: no base->camera TF, skipped")
                continue
            name = f"s{stop:03d}_f{index}"
            gray = self.bridge.imgmsg_to_cv2(message, desired_encoding="mono8")
            cv2.imwrite(str(self.out_dir / "frames" / f"{name}.png"), gray)
            depth_name = None
            depth = self._matching_depth(message.header.stamp)
            if depth is not None:
                depth_name = f"depth/{name}.png"
                image = self.bridge.imgmsg_to_cv2(depth, desired_encoding="passthrough")
                cv2.imwrite(str(self.out_dir / depth_name), image.astype(np.uint16))
            detections = self.detector.detect(gray)
            self.tags_seen.update(detections.keys())
            stop_tags.update(detections.keys())
            meta.write(json.dumps({
                "frame": f"frames/{name}.png",
                "depth": depth_name,
                "stop": stop,
                "stamp": _seconds(message.header.stamp),
                "joints": list(self.positions) if self.positions is not None else None,
                "T_base_camera": transform,
                "tf_source": source,
                "live_tags": sorted(int(k) for k in detections),
            }) + "\n")
            meta.flush()
            self.frame_count += 1
        self.get_logger().info(
            "STOP %d: pan=%.3f rad, %d frames, tags in view %s"
            % (stop, self.positions[self.config.shoulder_index], len(frames), sorted(stop_tags))
        )

    def _write_session(self, pans):
        info = self.camera_info_message
        session = {
            "created": datetime.now().isoformat(timespec="seconds"),
            "camera_info": {
                "K": list(info.k), "D": list(info.d), "width": info.width,
                "height": info.height, "distortion_model": info.distortion_model,
            },
            "markers": self.raw["markers"],
            "frames": self.raw["frames"],
            "camera_mount": self.raw["camera_mount"],
            "search_pose": list(self.config.search_pose),
            "pan_stops": pans,
            "frames_per_stop": self.frames_per_stop,
            "depth_topic": self.depth_topic,
            "depth_units_m": 0.001,
        }
        (self.out_dir / "session.json").write_text(json.dumps(session, indent=2))

    def run(self):
        if not self._wait_for_startup():
            return False
        (self.out_dir / "frames").mkdir(parents=True, exist_ok=True)
        (self.out_dir / "depth").mkdir(exist_ok=True)
        search = self.raw["search"]
        low, high = float(search["shoulder_pan_min"]), float(search["shoulder_pan_max"])
        if self.execute_enabled:
            count = max(2, int(round((high - low) / self.step_rad)) + 1)
            sweep = list(np.linspace(high, low, count))
            pans = []
            for k in range(self.passes):
                pans += sweep if k % 2 == 0 else sweep[::-1]
        else:
            pans = [float(self.positions[self.config.shoulder_index])]
        self._write_session([float(p) for p in pans])
        if not self.depth_topic:
            self.get_logger().info("No depth topic: recording color frames only")
        self.get_logger().info(
            "RECORDING to %s: %d stops x %d frames%s"
            % (self.out_dir, len(pans), self.frames_per_stop,
               "" if self.execute_enabled else " (no motion: --execute not given)")
        )
        if self.execute_enabled:
            if not self.set_speed_slider(SAFE_SPEED):
                self.get_logger().error("Not moving: could not set the speed slider to 20 %")
                return False
            if not self._confirm(
                "Move to the search pose and sweep shoulder_pan_joint %.3f -> %.3f rad?"
                % (high, low)
            ):
                return False
            start = list(self.config.search_pose)
            start[self.config.shoulder_index] = pans[0]
            if not self._move_with_moveit(start, "capture sweep start"):
                return False
        seconds = float(search["move_seconds"]) * max(1.0, self.step_rad / float(search["step_rad"]))
        with open(self.out_dir / "frames.jsonl", "w", encoding="utf-8") as meta:
            for stop, pan in enumerate(pans):
                if self.execute_enabled and stop > 0:
                    target = list(self.config.search_pose)
                    target[self.config.shoulder_index] = float(pan)
                    if not self._short_joint_move(target, seconds, "Capture sweep step"):
                        return False
                self._capture_stop(stop, meta)
        seen = ", ".join(f"{k}:{v}" for k, v in sorted(self.tags_seen.items()))
        self.get_logger().info(
            f"CAPTURE DONE: {self.frame_count} frames in {self.out_dir}; "
            f"detections per tag (live, baseline detector) {seen or 'none'}.\n"
            f"  Evaluate: ros2 run aruco_throw_alignment perception_eval {self.out_dir} "
            f"--truth <ground_truth.yaml>"
        )
        return self.frame_count > 0


def _seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def main(args=None):
    default_config = (
        get_package_share_directory("aruco_throw_alignment") + "/config/alignment.yaml"
    )
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=default_config)
    parser.add_argument("--execute", action="store_true",
                        help="Sweep the arm (otherwise record at the current pose, no motion)")
    parser.add_argument("--out", default=None,
                        help="Output folder (default perception_runs/<date_time>)")
    parser.add_argument("--frames", type=int, default=5, help="Frames per stop (default 5)")
    parser.add_argument("--step", type=float, default=None,
                        help="Pan step in rad (default search.step_rad)")
    parser.add_argument("--passes", type=int, default=1,
                        help="Sweeps; even passes go back the other way (default 1)")
    parser.add_argument("--depth-topic", default="/camera/camera/aligned_depth_to_color/image_raw",
                        help="Aligned depth topic; '' to skip (needs align_depth:=true at launch)")
    parser.add_argument("--settle", type=float, default=0.4,
                        help="Seconds the joints must be still before capturing (default 0.4)")
    parsed, ros_args = parser.parse_known_args(args)
    try:
        config = load_config(parsed.config)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        raise SystemExit(2)
    out = parsed.out or f"perception_runs/{datetime.now():%Y%m%d_%H%M%S}"
    step = parsed.step or float(config.raw["search"]["step_rad"])
    if parsed.frames < 1 or parsed.passes < 1 or step <= 0 or not math.isfinite(step):
        print("--frames, --passes and --step must be positive", file=sys.stderr)
        raise SystemExit(2)

    init_ros(ros_args)
    node = PerceptionCapture(config, parsed.execute, Path(out).resolve(), parsed.frames, step,
                             parsed.passes, parsed.depth_topic, parsed.settle)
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
