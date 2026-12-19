import argparse
import math
import sys
import time

import rclpy
from ament_index_python.packages import get_package_share_directory
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from ur7e_throw.trajectory import (
    ConfigError,
    JOINT_NAMES,
    approach_peaks,
    load_config,
    motion_peaks,
    release_velocity,
    trajectory_waypoints,
    validate_peaks,
)


MAX_STATE_AGE_SECONDS = 0.5

ACTION_STATUS_NAMES = {
    0: "UNKNOWN",
    1: "ACCEPTED",
    2: "EXECUTING",
    3: "CANCELING",
    4: "SUCCEEDED",
    5: "CANCELED",
    6: "ABORTED",
}

TRAJECTORY_ERROR_NAMES = {
    0: "SUCCESSFUL",
    -1: "INVALID_GOAL",
    -2: "INVALID_JOINTS",
    -3: "OLD_HEADER_TIMESTAMP",
    -4: "PATH_TOLERANCE_VIOLATED",
    -5: "GOAL_TOLERANCE_VIOLATED",
}


def _set_duration(message, seconds):
    message.sec = int(seconds)
    message.nanosec = int((seconds - int(seconds)) * 1e9)


class DryThrow(Node):
    def __init__(self, config):
        super().__init__("ur7e_dry_throw")
        self.config = config
        self.positions = None
        self.velocities = None
        self.state_received_at = None
        self.active_goal = None
        self.feedback_snapshot = None
        self.max_position_errors = [0.0] * len(JOINT_NAMES)
        self.max_velocity_errors = [0.0] * len(JOINT_NAMES)
        self.create_subscription(JointState, "/joint_states", self._on_joint_state, 10)
        self.action_client = ActionClient(
            self,
            FollowJointTrajectory,
            "/scaled_joint_trajectory_controller/follow_joint_trajectory",
        )

    def _on_joint_state(self, message):
        positions = dict(zip(message.name, message.position))
        if not all(name in positions for name in JOINT_NAMES):
            return
        ordered = [positions[name] for name in JOINT_NAMES]
        if not all(math.isfinite(value) for value in ordered):
            return
        self.positions = ordered
        velocities = dict(zip(message.name, message.velocity))
        if all(name in velocities for name in JOINT_NAMES):
            ordered_velocities = [velocities[name] for name in JOINT_NAMES]
            self.velocities = (
                ordered_velocities
                if all(math.isfinite(value) for value in ordered_velocities)
                else None
            )
        else:
            self.velocities = None
        self.state_received_at = time.monotonic()

    def velocity_summary(self):
        if self.velocities is None:
            return "joint_velocities=unavailable"
        values = ", ".join(
            f"{name}={velocity:.4f}"
            for name, velocity in zip(JOINT_NAMES, self.velocities)
        )
        return f"joint_velocities_rad_s=[{values}]"

    @staticmethod
    def _ordered_feedback_values(joint_names, values):
        if len(values) != len(joint_names):
            return None
        by_name = dict(zip(joint_names, values))
        if not all(name in by_name for name in JOINT_NAMES):
            return None
        return [by_name[name] for name in JOINT_NAMES]

    def _on_trajectory_feedback(self, feedback_message):
        feedback = feedback_message.feedback
        snapshot = {}
        for label, point in (
            ("desired", feedback.desired),
            ("actual", feedback.actual),
            ("error", feedback.error),
        ):
            snapshot[f"{label}_positions"] = self._ordered_feedback_values(
                feedback.joint_names,
                point.positions,
            )
            snapshot[f"{label}_velocities"] = self._ordered_feedback_values(
                feedback.joint_names,
                point.velocities,
            )
        self.feedback_snapshot = snapshot

        if snapshot["error_positions"] is not None:
            self.max_position_errors = [
                max(previous, abs(current))
                for previous, current in zip(
                    self.max_position_errors,
                    snapshot["error_positions"],
                )
            ]
        if snapshot["error_velocities"] is not None:
            self.max_velocity_errors = [
                max(previous, abs(current))
                for previous, current in zip(
                    self.max_velocity_errors,
                    snapshot["error_velocities"],
                )
            ]

    @staticmethod
    def _format_values(values):
        if values is None:
            return "unavailable"
        return "[" + ", ".join(f"{value:.6f}" for value in values) + "]"

    def log_trajectory_feedback(self, label):
        self.get_logger().error(f"{label} feedback joint order: {JOINT_NAMES}")
        if self.feedback_snapshot is None:
            self.get_logger().error(f"{label} feedback: unavailable")
            return
        for field in (
            "desired_positions",
            "actual_positions",
            "error_positions",
            "desired_velocities",
            "actual_velocities",
            "error_velocities",
        ):
            self.get_logger().error(
                f"{label} latest {field}: "
                f"{self._format_values(self.feedback_snapshot[field])}"
            )
        self.get_logger().error(
            f"{label} max_abs_position_errors_rad: "
            f"{self._format_values(self.max_position_errors)}"
        )
        self.get_logger().error(
            f"{label} max_abs_velocity_errors_rad_s: "
            f"{self._format_values(self.max_velocity_errors)}"
        )

    def wait_for_state(self, timeout=5.0):
        deadline = time.monotonic() + timeout
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            if (
                self.positions is not None
                and time.monotonic() - self.state_received_at < MAX_STATE_AGE_SECONDS
            ):
                return True
        self.get_logger().error("No complete, live /joint_states received within 5 seconds")
        return False

    def make_trajectory(self, waypoints):
        trajectory = JointTrajectory()
        trajectory.joint_names = JOINT_NAMES
        for seconds, positions, velocities in waypoints:
            point = JointTrajectoryPoint()
            point.positions = list(positions)
            point.velocities = list(velocities)
            _set_duration(point.time_from_start, seconds)
            trajectory.points.append(point)
        return trajectory

    def execute(self, trajectory, label):
        if not self.action_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error(
                f"Scaled trajectory action server is unavailable; {self.velocity_summary()}"
            )
            return False

        goal = FollowJointTrajectory.Goal()
        goal.trajectory = trajectory
        self.feedback_snapshot = None
        self.max_position_errors = [0.0] * len(JOINT_NAMES)
        self.max_velocity_errors = [0.0] * len(JOINT_NAMES)
        send_future = self.action_client.send_goal_async(
            goal,
            feedback_callback=self._on_trajectory_feedback,
        )
        rclpy.spin_until_future_complete(self, send_future)
        self.active_goal = send_future.result()
        if self.active_goal is None or not self.active_goal.accepted:
            self.get_logger().error(
                "Trajectory was rejected. Is the scaled controller active? "
                f"{self.velocity_summary()}"
            )
            self.active_goal = None
            return False

        result_future = self.active_goal.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        self.active_goal = None
        wrapped_result = result_future.result()
        if wrapped_result is None:
            self.get_logger().error(
                f"{label} trajectory returned no result; {self.velocity_summary()}"
            )
            return False
        result = wrapped_result.result
        if (
            wrapped_result.status != 4
            or result.error_code != FollowJointTrajectory.Result.SUCCESSFUL
        ):
            status = ACTION_STATUS_NAMES.get(wrapped_result.status, str(wrapped_result.status))
            error = TRAJECTORY_ERROR_NAMES.get(result.error_code, str(result.error_code))
            details = result.error_string or "no controller details"
            self.get_logger().error(
                f"{label} trajectory failed: action_status={status}, "
                f"error_code={error}, details={details}; {self.velocity_summary()}"
            )
            self.log_trajectory_feedback(label)
            return False
        return True

    def cancel(self):
        if self.active_goal is not None:
            self.active_goal.cancel_goal_async()

    def run(self):
        if not self.wait_for_state():
            return False

        input("Press ENTER to move slowly to backswing, or Ctrl+C to cancel: ")
        if not self.wait_for_state():
            return False
        approach_speed, approach_acceleration = approach_peaks(self.positions, self.config)
        try:
            validate_peaks(
                approach_speed,
                approach_acceleration,
                self.config,
                "approach to backswing",
            )
        except ConfigError as exc:
            self.get_logger().error(str(exc))
            return False

        approach = self.make_trajectory(
            [
                (
                    self.config.approach_seconds,
                    self.config.poses["backswing"],
                    [0.0] * 6,
                )
            ]
        )
        if not self.execute(approach, "Approach") or not self.wait_for_state():
            return False

        error = max(
            abs(actual - target)
            for actual, target in zip(self.positions, self.config.poses["backswing"])
        )
        if error > self.config.start_tolerance:
            self.get_logger().error(
                f"Robot is not at backswing: {error:.4f} rad error exceeds "
                f"{self.config.start_tolerance:.4f} rad"
            )
            return False

        input("Press ENTER to run the EMPTY-GRIPPER dry swing, or Ctrl+C to cancel: ")
        if not self.wait_for_state():
            return False
        self.get_logger().info(
            "The second trajectory waypoint is the intended release pose; the gripper will not open."
        )
        return self.execute(
            self.make_trajectory(trajectory_waypoints(self.config)),
            "Swing",
        )


def print_preview(config, path):
    peak_speed, peak_acceleration = motion_peaks(config)
    print(f"Configuration valid: {path}")
    print("\nSampled trajectory peaks:")
    for index, name in enumerate(JOINT_NAMES):
        print(
            f"  {name:22s} speed={peak_speed[index]:.4f} rad/s  "
            f"accel={peak_acceleration[index]:.4f} rad/s^2"
        )
    velocity = release_velocity(config)
    print("\nCommanded joint velocity at the release waypoint:")
    print("  [" + ", ".join(f"{value:.4f}" for value in velocity) + "] rad/s")
    print("\nPREVIEW ONLY: no robot command was sent.")


def main(args=None):
    default_config = get_package_share_directory("ur7e_throw") + "/config/throw_poses.yaml"
    parser = argparse.ArgumentParser(description="Preview or run an empty-gripper UR7e dry swing.")
    parser.add_argument("--config", default=default_config)
    parser.add_argument("--execute", action="store_true")
    parsed, ros_args = parser.parse_known_args(args)

    try:
        config = load_config(parsed.config)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        raise SystemExit(2)

    print_preview(config, parsed.config)
    if not parsed.execute:
        return

    rclpy.init(args=ros_args)
    node = DryThrow(config)
    try:
        if not node.run():
            raise SystemExit(1)
    except (KeyboardInterrupt, EOFError):
        node.get_logger().warning("Cancelled by operator")
        node.cancel()
        raise SystemExit(130)
    finally:
        node.destroy_node()
        rclpy.shutdown()