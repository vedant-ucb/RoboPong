import argparse
import math
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

from aruco_throw_alignment.config import JOINT_NAMES


class PoseCapture(Node):
    def __init__(self):
        super().__init__("aruco_alignment_pose_capture")
        self.positions = None
        self.create_subscription(JointState, "/joint_states", self._on_state, 10)

    def _on_state(self, message):
        by_name = dict(zip(message.name, message.position))
        if not all(name in by_name for name in JOINT_NAMES):
            return
        positions = [by_name[name] for name in JOINT_NAMES]
        if all(math.isfinite(value) for value in positions):
            self.positions = positions


def main(args=None):
    parser = argparse.ArgumentParser(description="Capture a UR7e alignment pose as YAML.")
    parser.add_argument("name", choices=("search", "backswing"))
    parsed, ros_args = parser.parse_known_args(args)

    rclpy.init(args=ros_args)
    node = PoseCapture()
    deadline = time.monotonic() + 5.0
    while rclpy.ok() and node.positions is None and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    if node.positions is None:
        node.get_logger().error("No complete /joint_states message received within 5 seconds")
        raise SystemExit(1)
    values = ", ".join(f"{value:.8f}" for value in node.positions)
    print(f"  {parsed.name}: [{values}]")
    node.destroy_node()
    rclpy.shutdown()
