import argparse
import math
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

from ur7e_throw.trajectory import JOINT_NAMES, POSE_NAMES


class PoseCapture(Node):
    def __init__(self):
        super().__init__("ur7e_pose_capture")
        self.positions = None
        self.received_at = None
        self.create_subscription(JointState, "/joint_states", self._on_joint_state, 10)

    def _on_joint_state(self, message):
        positions = dict(zip(message.name, message.position))
        if not all(name in positions for name in JOINT_NAMES):
            return
        ordered = [positions[name] for name in JOINT_NAMES]
        if not all(math.isfinite(value) for value in ordered):
            return
        self.positions = ordered
        self.received_at = time.monotonic()


def main(args=None):
    parser = argparse.ArgumentParser(
        description="Print one UR7e pose in the order expected by throw_poses.yaml."
    )
    parser.add_argument("pose", choices=POSE_NAMES)
    parsed, ros_args = parser.parse_known_args(args)

    rclpy.init(args=ros_args)
    node = PoseCapture()
    deadline = time.monotonic() + 5.0
    try:
        while rclpy.ok() and node.positions is None and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
        if node.positions is None or time.monotonic() - node.received_at > 0.5:
            node.get_logger().error("No complete, fresh /joint_states message received within 5 seconds")
            raise SystemExit(1)

        values = ", ".join(f"{value:.8f}" for value in node.positions)
        print("\nPaste this line under 'poses:' in config/throw_poses.yaml:")
        print(f"  {parsed.pose}: [{values}]\n")
    finally:
        node.destroy_node()
        rclpy.shutdown()
