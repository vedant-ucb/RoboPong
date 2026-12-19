import argparse
import math
import signal
import sys
import time
from dataclasses import dataclass

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Duration as DurationMessage
from control_msgs.action import FollowJointTrajectory
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped
from moveit_msgs.msg import Constraints, JointConstraint
from moveit_msgs.srv import GetMotionPlan
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import Bool, Float64
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformException, TransformListener
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from ur_msgs.srv import SetSpeedSliderFraction
from visualization_msgs.msg import Marker, MarkerArray

from aruco_throw_alignment.config import ConfigError, load_config
from aruco_throw_alignment.detector import ArucoPoseDetector
from aruco_throw_alignment.geometry import (
    compose_pose,
    mean_quaternion,
    nearest_equivalent,
    robust_pose_estimate,
    wrapped_distance,
)


# The perception motions are tuned for the pendant speed slider at 20 %. Every run sets it to 20 %
# before moving and puts it back to 20 % however it ends (Ctrl+C, SIGTERM, error), so a slider
# left at 100 % by a throw never carries into, or out of, a perception run.
SPEED_SERVICE = "/io_and_status_controller/set_speed_slider"
SAFE_SPEED = 0.20


@dataclass(frozen=True)
class Observation:
    sequence: int
    stamp: object
    received_at: float
    detection: object


def _duration_message(seconds):
    message = DurationMessage()
    message.sec = int(seconds)
    message.nanosec = int((seconds - int(seconds)) * 1e9)
    return message


def _as_bool(value):
    return str(value).lower() in ("1", "true", "yes", "on")


class AlignmentNode(Node):
    def __init__(self, config, execute=False, assume_yes=False, handoff=False, target_id=None):
        super().__init__("aruco_throw_alignment")
        self.config = config
        self.raw = config.raw
        self.execute_enabled = execute
        self.assume_yes = assume_yes
        # Hand-off to lab20's aruco_throw: stop after publishing the target (no backswing move)
        # and keep the transient-local outputs alive for it to read.
        self.handoff = handoff
        # Tag to use without asking (--target-id / target_id:=N); None asks in the terminal.
        self.target_id = target_id
        self.positions = None
        self.velocities = None
        self.state_received_at = None
        self.latest_observations = {}
        self.observation_sequence = 0
        self.selected_marker_id = None
        self.discovery_enabled = False
        self.discovery_samples = {}
        self.camera_info_received = False
        self.active_goal = None
        self.bridge = CvBridge()

        markers = self.raw["markers"]
        self.marker_sizes = {
            int(marker["id"]): float(marker["size_m"])
            for marker in markers["targets"]
        }
        self.detector = ArucoPoseDetector(
            self.marker_sizes,
            markers["dictionary"],
            markers.get("corner_refinement", "none"),
        )
        topics = self.raw["topics"]
        self.create_subscription(
            CameraInfo,
            topics["camera_info"],
            self._on_camera_info,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            Image,
            topics["image"],
            self._on_image,
            qos_profile_sensor_data,
        )
        self.create_subscription(JointState, topics["joint_states"], self._on_joint_state, 10)

        self.tf_buffer = Buffer()
        # TF on its own node and thread. In this node's executor /tf (up to 500 Hz) queued behind
        # image processing (64 ms/frame with AprilTag corner refinement) and the transforms lagged
        # the robot by seconds. spin_thread=True on this node is not enough: it spins the whole
        # node, images included, in the listener thread. A node with only the TF subscriptions is.
        # use_global_arguments=False: the launch's __node:=aruco_throw_alignment remap would
        # otherwise rename this node too (duplicate node name, "Publisher already registered").
        self.tf_node = rclpy.create_node("aruco_throw_alignment_tf", use_global_arguments=False)
        self.tf_listener = TransformListener(self.tf_buffer, self.tf_node, spin_thread=True)
        self.static_broadcaster = StaticTransformBroadcaster(self)
        self._publish_camera_mount()

        self.trajectory_client = ActionClient(
            self,
            FollowJointTrajectory,
            topics["trajectory_action"],
        )
        self.plan_client = self.create_client(GetMotionPlan, "/plan_kinematic_path")
        self.speed_client = self.create_client(SetSpeedSliderFraction, SPEED_SERVICE)

        output_qos = QoSProfile(depth=1)
        output_qos.reliability = ReliabilityPolicy.RELIABLE
        output_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self.pose_publisher = self.create_publisher(
            PoseWithCovarianceStamped,
            "/throw_target/pose",
            output_qos,
        )
        self.visual_angle_publisher = self.create_publisher(
            Float64, "/throw_target/visual_shoulder_pan", output_qos
        )
        self.geometric_angle_publisher = self.create_publisher(
            Float64, "/throw_target/geometric_shoulder_pan", output_qos
        )
        self.angle_difference_publisher = self.create_publisher(
            Float64, "/throw_target/angle_difference", output_qos
        )
        self.agreement_publisher = self.create_publisher(
            Bool, "/throw_target/angles_agree", output_qos
        )
        self.marker_publisher = self.create_publisher(
            MarkerArray, "/aruco_scan/markers", output_qos
        )

    def destroy_node(self):
        # Stop the TF thread before its node goes away (unregister() leaves it spinning).
        self.tf_listener.executor.shutdown(timeout_sec=1.0)
        self.tf_listener.dedicated_listener_thread.join(timeout=2.0)
        self.tf_node.destroy_node()
        return super().destroy_node()

    def _publish_camera_mount(self):
        mount = self.raw["camera_mount"]
        if not mount.get("publish", True):
            self.get_logger().info("Camera mount TF publication disabled by configuration")
            return
        transform = TransformStamped()
        transform.header.stamp = self.get_clock().now().to_msg()
        transform.header.frame_id = mount["parent_frame"]
        transform.child_frame_id = mount["child_frame"]
        translation = mount["translation"]
        quaternion = mount["quaternion_xyzw"]
        transform.transform.translation.x = float(translation[0])
        transform.transform.translation.y = float(translation[1])
        transform.transform.translation.z = float(translation[2])
        transform.transform.rotation.x = float(quaternion[0])
        transform.transform.rotation.y = float(quaternion[1])
        transform.transform.rotation.z = float(quaternion[2])
        transform.transform.rotation.w = float(quaternion[3])
        self.static_broadcaster.sendTransform(transform)
        self.get_logger().info(
            "Published camera mount TF %s -> %s: translation=%s m quaternion_xyzw=%s"
            % (
                transform.header.frame_id,
                transform.child_frame_id,
                translation,
                quaternion,
            )
        )

    def _on_camera_info(self, message):
        if self.camera_info_received:
            return
        matrix = np.asarray(message.k, dtype=float).reshape(3, 3)
        distortion = np.asarray(message.d, dtype=float)
        if not np.all(np.isfinite(matrix)) or matrix[0, 0] <= 0.0 or matrix[1, 1] <= 0.0:
            self.get_logger().error("Rejected invalid CameraInfo intrinsics")
            return
        self.detector.set_camera_info(matrix, distortion)
        self.camera_info_received = True
        self.get_logger().info(
            "Camera intrinsics received from CameraInfo: "
            "fx=%.3f fy=%.3f cx=%.3f cy=%.3f distortion=%s"
            % (matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2], distortion.tolist())
        )

    def _on_image(self, message):
        if not self.camera_info_received:
            return
        try:
            image = self.bridge.imgmsg_to_cv2(message, desired_encoding="mono8")
            detections = self.detector.detect(image)
        except (cv2.error, ValueError) as exc:
            self.get_logger().error(f"ArUco processing failed: {exc}")
            return
        if not detections:
            return

        for marker_id, detection in detections.items():
            was_visible = self._fresh_observation(marker_id)
            self.observation_sequence += 1
            observation = Observation(
                self.observation_sequence,
                message.header.stamp,
                time.monotonic(),
                detection,
            )
            self.latest_observations[marker_id] = observation
            if not was_visible:
                self.get_logger().info(
                    "TAG DETECTED: id=%d center_px=[%.1f, %.1f] "
                    "IPPE_camera_position_m=%s reprojection_error_px=%.3f"
                    % (
                        marker_id,
                        detection.center_px[0],
                        detection.center_px[1],
                        np.array2string(detection.position_camera, precision=4),
                        detection.reprojection_error_px,
                    )
                )
            if self.discovery_enabled:
                self._record_discovery(marker_id, observation)

    def _on_joint_state(self, message):
        positions = dict(zip(message.name, message.position))
        if not all(name in positions for name in self.config.joint_names):
            return
        ordered = [positions[name] for name in self.config.joint_names]
        if not all(math.isfinite(value) for value in ordered):
            return
        self.positions = ordered
        velocities = dict(zip(message.name, message.velocity))
        if all(name in velocities for name in self.config.joint_names):
            ordered_velocities = [velocities[name] for name in self.config.joint_names]
            self.velocities = (
                ordered_velocities
                if all(math.isfinite(value) for value in ordered_velocities)
                else None
            )
        else:
            self.velocities = None
        self.state_received_at = time.monotonic()

    def _fresh_state(self):
        return (
            self.positions is not None
            and self.state_received_at is not None
            and time.monotonic() - self.state_received_at
            <= float(self.raw["motion"]["state_max_age_seconds"])
        )

    def _fresh_observation(self, marker_id=None):
        marker_id = self.selected_marker_id if marker_id is None else marker_id
        observation = self.latest_observations.get(marker_id)
        maximum_age = float(self.raw["centering"]["detection_max_age_seconds"])
        return (
            observation is not None
            and time.monotonic() - observation.received_at <= maximum_age
        )

    def _record_discovery(self, marker_id, observation):
        if observation.detection.reprojection_error_px > float(
            self.raw["estimation"]["max_reprojection_error_px"]
        ):
            return
        pose = self._marker_pose_in_base(observation)
        if pose is None or self.positions is None:
            return
        position, quaternion = pose
        samples = self.discovery_samples.setdefault(
            marker_id,
            {"positions": [], "quaternions": [], "shoulder_candidates": []},
        )
        if len(samples["positions"]) >= 200:
            return
        samples["positions"].append(position)
        samples["quaternions"].append(quaternion)
        shoulder_index = self.config.shoulder_index
        centering = self.raw["centering"]
        search = self.raw["search"]
        candidate = (
            self.positions[shoulder_index]
            + float(centering["joint_delta_sign"])
            * observation.detection.horizontal_error_rad
        )
        samples["shoulder_candidates"].append(
            float(
                np.clip(
                    candidate,
                    float(search["shoulder_pan_min"]),
                    float(search["shoulder_pan_max"]),
                )
            )
        )
        if len(samples["positions"]) == 1:
            self.get_logger().info(
                "DISCOVERED TAG: id=%d rough_base_position_m=%s"
                % (marker_id, np.array2string(position, precision=4))
            )
        if len(samples["positions"]) == 1 or len(samples["positions"]) % 5 == 0:
            self._publish_discovered_markers()

    def _discovered_pose(self, marker_id):
        samples = self.discovery_samples[marker_id]
        position = np.median(np.asarray(samples["positions"]), axis=0)
        quaternion = mean_quaternion(samples["quaternions"])
        return position, quaternion

    def _publish_discovered_markers(self):
        marker_array = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        marker_array.markers.append(clear)
        stamp = self.get_clock().now().to_msg()
        frame = self.raw["frames"]["base"]
        for marker_id in sorted(self.discovery_samples):
            position, quaternion = self._discovered_pose(marker_id)
            size = self.marker_sizes[marker_id]
            square = Marker()
            square.header.stamp = stamp
            square.header.frame_id = frame
            square.ns = "discovered_aruco_tags"
            square.id = marker_id
            square.type = Marker.CUBE
            square.action = Marker.ADD
            square.pose.position.x = float(position[0])
            square.pose.position.y = float(position[1])
            square.pose.position.z = float(position[2])
            square.pose.orientation.x = float(quaternion[0])
            square.pose.orientation.y = float(quaternion[1])
            square.pose.orientation.z = float(quaternion[2])
            square.pose.orientation.w = float(quaternion[3])
            square.scale.x = size
            square.scale.y = size
            square.scale.z = 0.005
            if marker_id == self.selected_marker_id:
                square.color.r = 1.0
                square.color.g = 0.45
                square.color.b = 0.05
            else:
                square.color.r = 0.1
                square.color.g = 0.65
                square.color.b = 1.0
            square.color.a = 0.85
            marker_array.markers.append(square)

            label = Marker()
            label.header.stamp = stamp
            label.header.frame_id = frame
            label.ns = "discovered_aruco_labels"
            label.id = marker_id
            label.type = Marker.TEXT_VIEW_FACING
            label.action = Marker.ADD
            label.pose.position.x = float(position[0])
            label.pose.position.y = float(position[1])
            label.pose.position.z = float(position[2] + max(0.06, size))
            label.pose.orientation.w = 1.0
            label.scale.z = max(0.05, size)
            label.color.r = 1.0
            label.color.g = 1.0
            label.color.b = 1.0
            label.color.a = 1.0
            label.text = f"ArUco {marker_id} ({size:.3f} m)"
            marker_array.markers.append(label)
        self.marker_publisher.publish(marker_array)

    def _spin_for(self, seconds):
        deadline = time.monotonic() + seconds
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)

    def _scan_environment(self):
        search = self.raw["search"]
        shoulder_index = self.config.shoulder_index
        minimum = float(search["shoulder_pan_min"])
        maximum = float(search["shoulder_pan_max"])
        step = float(search["step_rad"])
        if search["initial_direction"] == "ccw":
            start, end, signed_step = minimum, maximum, step
        else:
            start, end, signed_step = maximum, minimum, -step

        start_pose = list(self.config.search_pose)
        start_pose[shoulder_index] = start
        if not self._move_with_moveit(start_pose, "environment scan start"):
            return None

        self.discovery_samples = {}
        self.selected_marker_id = None
        self._publish_discovered_markers()
        self.get_logger().info(
            "SCANNING ENVIRONMENT: shoulder_pan_joint %.3f -> %.3f rad in %.3f rad steps"
            % (start, end, step)
        )
        self.discovery_enabled = True
        try:
            self._spin_for(0.5)
            targets = list(np.arange(start + signed_step, end, signed_step)) + [end]
            for target_q1 in targets:
                target = list(self.config.search_pose)
                target[shoulder_index] = float(np.clip(target_q1, minimum, maximum))
                if not self._short_joint_move(
                    target,
                    float(search["move_seconds"]),
                    "Environment scan step",
                ):
                    return None
            self._spin_for(0.5)
        finally:
            self.discovery_enabled = False

        if not self.discovery_samples:
            self.get_logger().warn("Environment scan found no configured ArUco tags")
            return False
        self._publish_discovered_markers()
        summary = ", ".join(
            "id=%d samples=%d position=%s"
            % (
                marker_id,
                len(self.discovery_samples[marker_id]["positions"]),
                np.array2string(self._discovered_pose(marker_id)[0], precision=3),
            )
            for marker_id in sorted(self.discovery_samples)
        )
        self.get_logger().info(f"ENVIRONMENT SCAN COMPLETE: {summary}")
        return True

    def _select_target(self):
        discovered = sorted(self.discovery_samples)
        choices = ", ".join(str(marker_id) for marker_id in discovered)
        if self.target_id is not None:
            if self.target_id in self.discovery_samples:
                self.selected_marker_id = self.target_id
                self._publish_discovered_markers()
                self.get_logger().info(f"Selected ArUco tag {self.target_id} (--target-id)")
                return True
            self.get_logger().error(
                f"--target-id {self.target_id} was not seen in the scan (found: {choices or 'none'}). "
                "Check the tag is listed under markers.targets with its size."
            )
            return False
        while rclpy.ok():
            try:
                response = self._read_terminal(f"Select target ArUco ID [{choices}]: ")
            except (EOFError, OSError, KeyboardInterrupt):
                self.get_logger().error("Could not read target ArUco ID from the terminal")
                return False
            try:
                marker_id = int(response)
            except ValueError:
                marker_id = -1
            if marker_id in self.discovery_samples:
                self.selected_marker_id = marker_id
                self._publish_discovered_markers()
                self.get_logger().info(f"Selected ArUco tag {marker_id}")
                return True
            self.get_logger().warn(f"Select one of the discovered IDs: {choices}")
        return False

    def _move_to_selected_tag(self):
        samples = self.discovery_samples[self.selected_marker_id]
        rough_q1 = float(np.median(samples["shoulder_candidates"]))
        target = list(self.config.search_pose)
        target[self.config.shoulder_index] = rough_q1
        self.get_logger().info(
            "Moving to rough bearing for ArUco %d: shoulder_pan_joint=%.6f rad"
            % (self.selected_marker_id, rough_q1)
        )
        return self._move_with_moveit(target, f"rough ArUco {self.selected_marker_id} bearing")

    def _wait_for_startup(self, timeout=15.0):
        self.get_logger().info(
            "Waiting for CameraInfo, live joint states, TF, MoveIt, and controller..."
        )
        deadline = time.monotonic() + timeout
        frames = self.raw["frames"]
        transform_ready = False
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            transform_ready = self.tf_buffer.can_transform(
                frames["base"], frames["camera"], Time(), timeout=Duration(seconds=0.0)
            )
            if self.camera_info_received and self._fresh_state() and transform_ready:
                break
        else:
            self.get_logger().error(
                "Startup timed out: camera_info=%s joint_state=%s base_to_camera_tf=%s"
                % (self.camera_info_received, self._fresh_state(), transform_ready)
            )
            return False
        if not self.trajectory_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error("Scaled trajectory action server is unavailable")
            return False
        if not self.plan_client.wait_for_service(timeout_sec=5.0):
            self.get_logger().error("MoveIt /plan_kinematic_path service is unavailable")
            return False
        self.get_logger().info("All required runtime interfaces are ready")
        return True

    def set_speed_slider(self, fraction, timeout=3.0):
        """Set the pendant speed slider; True once the robot accepts it."""
        if not rclpy.ok() or not self.speed_client.wait_for_service(timeout_sec=timeout):
            self.get_logger().error(f"Speed slider service {SPEED_SERVICE} is unavailable")
            return False
        future = self.speed_client.call_async(
            SetSpeedSliderFraction.Request(speed_slider_fraction=float(fraction))
        )
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout)
        result = future.result() if future.done() else None
        if result is None or not result.success:
            self.get_logger().error(f"Robot did not accept speed slider {fraction * 100:.0f} %")
            return False
        self.get_logger().info(f"Speed slider set to {fraction * 100:.0f} %")
        return True

    def _confirm(self, prompt):
        if self.assume_yes:
            self.get_logger().warn(f"Auto-confirmed: {prompt}")
            return True
        try:
            return self._read_terminal(
                prompt + " Type 'yes' to continue: "
            ).lower() == "yes"
        except (EOFError, OSError, KeyboardInterrupt):
            return False

    @staticmethod
    def _read_terminal(prompt):
        try:
            with open("/dev/tty", "r+", encoding="utf-8") as terminal:
                terminal.write(prompt)
                terminal.flush()
                return terminal.readline().strip()
        except OSError:
            return input(prompt).strip()

    def _execute_trajectory(self, trajectory, label):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = trajectory
        send_future = self.trajectory_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_future)
        handle = send_future.result()
        if handle is None or not handle.accepted:
            self.get_logger().error(f"{label} trajectory was rejected")
            return False
        self.active_goal = handle
        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        wrapped = result_future.result()
        self.active_goal = None
        if wrapped is None or wrapped.status != 4:
            status = "no result" if wrapped is None else str(wrapped.status)
            self.get_logger().error(f"{label} trajectory failed with action status {status}")
            return False
        if wrapped.result.error_code != FollowJointTrajectory.Result.SUCCESSFUL:
            self.get_logger().error(
                f"{label} controller error {wrapped.result.error_code}: "
                f"{wrapped.result.error_string or 'no details'}"
            )
            return False
        return True

    def cancel_active_motion(self):
        if self.active_goal is None:
            return
        self.get_logger().warn("Canceling active robot trajectory")
        future = self.active_goal.cancel_goal_async()
        rclpy.spin_until_future_complete(self, future, timeout_sec=2.0)
        self.active_goal = None

    def _short_joint_move(self, positions, seconds, label):
        trajectory = JointTrajectory()
        trajectory.joint_names = list(self.config.joint_names)
        point = JointTrajectoryPoint()
        point.positions = [float(value) for value in positions]
        point.velocities = [0.0] * 6
        point.time_from_start = _duration_message(seconds)
        trajectory.points = [point]
        return self._execute_trajectory(trajectory, label)

    def _plan_to_joints(self, target, label):
        motion = self.raw["motion"]
        request = GetMotionPlan.Request()
        plan_request = request.motion_plan_request
        plan_request.group_name = motion["moveit_group"]
        plan_request.allowed_planning_time = float(motion["planning_time_seconds"])
        plan_request.planner_id = motion["planner_id"]
        constraints = Constraints()
        tolerance = float(motion["joint_tolerance_rad"])
        for name, position in zip(self.config.joint_names, target):
            constraint = JointConstraint()
            constraint.joint_name = name
            constraint.position = float(position)
            constraint.tolerance_above = tolerance
            constraint.tolerance_below = tolerance
            constraint.weight = 1.0
            constraints.joint_constraints.append(constraint)
        plan_request.goal_constraints.append(constraints)

        self.get_logger().info(f"Requesting collision-aware MoveIt plan for {label}: {target}")
        future = self.plan_client.call_async(request)
        rclpy.spin_until_future_complete(self, future)
        response = future.result()
        if response is None or response.motion_plan_response.error_code.val != 1:
            code = (
                "no response"
                if response is None
                else response.motion_plan_response.error_code.val
            )
            self.get_logger().error(f"MoveIt could not plan {label}: error={code}")
            return None
        trajectory = response.motion_plan_response.trajectory.joint_trajectory
        self.get_logger().info(
            f"MoveIt planned {label} with {len(trajectory.points)} trajectory points"
        )
        return trajectory

    def _move_with_moveit(self, target, label):
        trajectory = self._plan_to_joints(target, label)
        return trajectory is not None and self._execute_trajectory(trajectory, label)

    def _search_for_marker(self):
        search = self.raw["search"]
        shoulder_index = self.config.shoulder_index
        deadline = time.monotonic() + float(search["timeout_seconds"])
        if self._fresh_observation():
            self.get_logger().info("Configured marker is already visible at the search posture")
            return True

        current = self.positions[shoulder_index]
        step = float(search["step_rad"])
        maximum = float(search["shoulder_pan_max"])
        minimum = float(search["shoulder_pan_min"])
        direction = search["initial_direction"]
        if direction == "ccw":
            first_sweep = np.arange(current + step, maximum + step * 0.5, step)
            return_sweep = np.arange(maximum - step, minimum - step * 0.5, -step)
        else:
            first_sweep = np.arange(current - step, minimum - step * 0.5, -step)
            return_sweep = np.arange(minimum + step, maximum + step * 0.5, step)
        self.get_logger().info(
            "SEARCHING: sweeping shoulder_pan_joint %s first in [%.3f, %.3f] rad "
            "with %.3f rad steps"
            % (direction.upper(), minimum, maximum, step)
        )
        for target_q1 in list(first_sweep) + list(return_sweep):
            if time.monotonic() >= deadline or not rclpy.ok():
                break
            target = list(self.config.search_pose)
            target[shoulder_index] = float(np.clip(target_q1, minimum, maximum))
            if not self._short_joint_move(
                target,
                float(search["move_seconds"]),
                "Search step",
            ):
                return None
            rclpy.spin_once(self, timeout_sec=0.05)
            if self._fresh_observation():
                self.get_logger().info(
                    "Search stopped after detecting marker at shoulder_pan_joint=%.6f rad"
                    % self.positions[shoulder_index]
                )
                return True
        self.get_logger().warn("Search sweep ended without detecting the configured marker")
        return False

    def _marker_pose_in_base(self, observation):
        frames = self.raw["frames"]
        try:
            # The camera pose when this image was taken, not the latest one: a stale or mistimed
            # pose rotates every tag about the base (2026-12-08: 5 cm sideways at 1 m).
            transform = self.tf_buffer.lookup_transform(
                frames["base"],
                frames["camera"],
                Time.from_msg(observation.stamp),
                timeout=Duration(seconds=0.1),
            )
        except TransformException as exc:
            self.get_logger().warn(
                f"No camera transform at the image time; sample skipped: {exc}",
                throttle_duration_sec=2.0,
            )
            return None
        translation = transform.transform.translation
        rotation = transform.transform.rotation
        base_camera_position = [translation.x, translation.y, translation.z]
        base_camera_quaternion = [rotation.x, rotation.y, rotation.z, rotation.w]
        detection = observation.detection
        marker_position, marker_quaternion = compose_pose(
            base_camera_position,
            base_camera_quaternion,
            detection.position_camera,
            detection.quaternion_camera,
        )
        return marker_position, marker_quaternion

    def _observation_in_base(self, observation):
        marker_pose = self._marker_pose_in_base(observation)
        if marker_pose is None:
            return None
        marker_position, marker_quaternion = marker_pose
        goal = self.raw["marker_to_goal"]
        return compose_pose(
            marker_position,
            marker_quaternion,
            goal["translation"],
            goal["quaternion_xyzw"],
        )

    def _estimate_goal(self, requested=None, minimum_inliers=None, label="TARGET ESTIMATE"):
        estimation = self.raw["estimation"]
        centering = self.raw["centering"]
        requested = int(estimation["requested_samples"]) if requested is None else int(requested)
        minimum_inliers = (
            int(estimation["minimum_inliers"]) if minimum_inliers is None else int(minimum_inliers)
        )
        positions = []
        quaternions = []
        reprojection_errors = []
        last_sequence = -1
        deadline = time.monotonic() + float(estimation["timeout_seconds"])
        self.get_logger().info(
            f"ESTIMATING: collecting {requested} stationary IPPE-square pose samples"
        )
        while rclpy.ok() and len(positions) < requested and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            # A tag that flickers in and out is fine: keep collecting until the timeout, then
            # decide on the samples gathered (minimum_inliers) below.
            if not self._fresh_observation():
                continue
            observation = self.latest_observations[self.selected_marker_id]
            if observation.sequence == last_sequence:
                continue
            last_sequence = observation.sequence
            detection = observation.detection
            if detection.reprojection_error_px > float(
                estimation["max_reprojection_error_px"]
            ):
                continue
            if self.velocities is None or abs(
                self.velocities[self.config.shoulder_index]
            ) > float(centering["stationary_velocity_rad_s"]):
                continue
            pose = self._observation_in_base(observation)
            if pose is None:
                continue
            position, quaternion = pose
            positions.append(position)
            quaternions.append(quaternion)
            reprojection_errors.append(detection.reprojection_error_px)
            if len(positions) == 1 or len(positions) % 5 == 0:
                self.get_logger().info(
                    "IPPE sample %d/%d: camera_position_m=%s base_goal_position_m=%s "
                    "reprojection_error_px=%.3f"
                    % (
                        len(positions),
                        requested,
                        np.array2string(detection.position_camera, precision=4),
                        np.array2string(position, precision=4),
                        detection.reprojection_error_px,
                    )
                )

        if len(positions) < minimum_inliers:
            self.get_logger().error(
                f"Only collected {len(positions)} valid samples; need at least "
                f"{minimum_inliers}"
            )
            return None
        try:
            position, quaternion, covariance, inliers = robust_pose_estimate(
                positions,
                quaternions,
                float(estimation["outlier_radius_m"]),
                minimum_inliers,
            )
        except ValueError as exc:
            self.get_logger().error(f"Pose estimate rejected: {exc}")
            return None
        standard_deviation = np.sqrt(np.diag(covariance))
        if np.max(standard_deviation) > float(estimation["max_position_stddev_m"]):
            self.get_logger().error(
                "Pose estimate is too uncertain: stddev_m=%s limit=%.4f"
                % (
                    np.array2string(standard_deviation, precision=5),
                    float(estimation["max_position_stddev_m"]),
                )
            )
            return None
        accepted_errors = np.asarray(reprojection_errors)[inliers]
        self.get_logger().info(
            "%s: frame=%s position_m=%s quaternion_xyzw=%s stddev_m=%s "
            "accepted_samples=%d/%d mean_reprojection_error_px=%.3f"
            % (
                label,
                self.raw["frames"]["base"],
                np.array2string(position, precision=6),
                np.array2string(quaternion, precision=6),
                np.array2string(standard_deviation, precision=6),
                int(np.count_nonzero(inliers)),
                len(positions),
                float(np.mean(accepted_errors)),
            )
        )
        return position, quaternion, covariance

    def _estimate_multiview(self):
        """Estimate the goal from several shoulder-pan views and fuse them (median).

        Views are estimation.view_pan_offsets_rad around the pan that puts the tag at the image
        centre, so the tag is seen near the centre and to either side rather than wherever the
        search happened to stop. On the 2026-12-08 recording, fusing 3 views halved the worst-case
        tape-pair error (1.08 -> 0.53 cm). Views where the tag cannot be estimated are skipped.
        Returns (position, quaternion, covariance) like _estimate_goal, or None.
        """
        estimation = self.raw["estimation"]
        search = self.raw["search"]
        offsets = [float(v) for v in estimation.get("view_pan_offsets_rad") or []]
        if len(offsets) < 2:
            return self._estimate_goal()
        samples = int(estimation.get("view_samples", 15))
        minimum = max(2, min(int(estimation["minimum_inliers"]), samples // 2 + 1))
        shoulder = self.config.shoulder_index
        low, high = float(search["shoulder_pan_min"]), float(search["shoulder_pan_max"])
        # Centre on a sighting from an image taken after the arm stopped: the latest sighting can
        # be from before or during the last move (2026-12-17: that put tag 7's views 0.25 rad off).
        arrived = self.get_clock().now()
        deadline = time.monotonic() + 1.5
        observation = None
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            latest = self.latest_observations.get(self.selected_marker_id)
            if latest is not None and Time.from_msg(latest.stamp) > arrived:
                observation = latest
                break
        current = float(self.positions[shoulder])
        centre = current
        if observation is not None:
            centre = current + float(self.raw["centering"]["joint_delta_sign"]) * float(
                observation.detection.horizontal_error_rad
            )
        else:
            self.get_logger().warn("No new sighting of the tag after the move: views centred on the current pan")
        pans = [float(np.clip(centre + offset, low, high)) for offset in offsets]
        self.get_logger().info(
            "MULTI-VIEW: %d views at shoulder_pan_joint %s rad"
            % (len(pans), ", ".join("%.3f" % pan for pan in pans))
        )
        views = []
        for index, pan in enumerate(pans, 1):
            target = list(self.config.search_pose)
            target[shoulder] = pan
            seconds = float(search["move_seconds"]) * max(
                1.0, abs(pan - float(self.positions[shoulder])) / float(search["step_rad"])
            )
            if not self._short_joint_move(target, seconds, f"Multi-view move {index}"):
                return None
            view = self._estimate_goal(samples, minimum, label=f"VIEW {index}/{len(pans)} ESTIMATE")
            if view is None:
                self.get_logger().warn(f"View {index} at pan {pan:.3f} rad skipped")
                continue
            views.append(view)
        if not views:
            self.get_logger().error("No view produced an estimate")
            return None
        positions = np.array([view[0] for view in views])
        position = np.median(positions, axis=0)
        quaternion = mean_quaternion([view[1] for view in views])
        within = np.mean([np.diag(view[2]) for view in views], axis=0) / len(views)
        between = np.var(positions, axis=0) if len(views) > 1 else np.zeros(3)
        covariance = np.diag(within + between)
        spread = float(np.max(np.linalg.norm(positions[:, :2] - position[:2], axis=1)))
        limit = float(estimation.get("max_view_spread_m", 0.02))
        self.get_logger().info(
            "TARGET ESTIMATE (multi-view, %d/%d views): frame=%s position_m=%s quaternion_xyzw=%s "
            "stddev_m=%s view_spread_cm=%.2f"
            % (
                len(views),
                len(pans),
                self.raw["frames"]["base"],
                np.array2string(position, precision=6),
                np.array2string(quaternion, precision=6),
                np.array2string(np.sqrt(np.diag(covariance)), precision=6),
                100.0 * spread,
            )
        )
        if spread > limit:
            self.get_logger().warn(
                "Views disagree by %.1f cm (limit %.1f cm): check the tag is flat and unobstructed"
                % (100.0 * spread, 100.0 * limit)
            )
        return position, quaternion, covariance

    def _publish_outputs(self, estimate, visual_angle, geometric_angle, difference, agrees):
        position, quaternion, covariance = estimate
        message = PoseWithCovarianceStamped()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = self.raw["frames"]["base"]
        message.pose.pose.position.x = float(position[0])
        message.pose.pose.position.y = float(position[1])
        message.pose.pose.position.z = float(position[2])
        message.pose.pose.orientation.x = float(quaternion[0])
        message.pose.pose.orientation.y = float(quaternion[1])
        message.pose.pose.orientation.z = float(quaternion[2])
        message.pose.pose.orientation.w = float(quaternion[3])
        covariance_6d = np.zeros((6, 6), dtype=float)
        covariance_6d[:3, :3] = covariance
        covariance_6d[3, 3] = 1e3
        covariance_6d[4, 4] = 1e3
        covariance_6d[5, 5] = 1e3
        message.pose.covariance = covariance_6d.reshape(-1).tolist()
        self.pose_publisher.publish(message)
        self.visual_angle_publisher.publish(Float64(data=float(visual_angle)))
        self.geometric_angle_publisher.publish(Float64(data=float(geometric_angle)))
        self.angle_difference_publisher.publish(Float64(data=float(difference)))
        self.agreement_publisher.publish(Bool(data=bool(agrees)))
        self.get_logger().info("Published target estimate and both shoulder-pan candidates")

    def _angles(self, centered_q1, target_position):
        search = self.raw["search"]
        centering = self.raw["centering"]
        geometry = self.raw["geometry"]
        minimum = float(search["shoulder_pan_min"])
        maximum = float(search["shoulder_pan_max"])
        visual = nearest_equivalent(
            centered_q1 + float(centering["camera_to_throw_offset_rad"]),
            centered_q1,
            minimum,
            maximum,
        )
        shoulder_x, shoulder_y = geometry["shoulder_axis_xy"]
        bearing = math.atan2(
            target_position[1] - float(shoulder_y),
            target_position[0] - float(shoulder_x),
        )
        geometric = nearest_equivalent(
            bearing + float(geometry["bearing_to_joint_offset_rad"]),
            visual,
            minimum,
            maximum,
        )
        difference = wrapped_distance(visual, geometric)
        epsilon = float(geometry["agreement_epsilon_rad"])
        agrees = difference <= epsilon
        self.get_logger().info(
            "SHOULDER PAN COMPARISON:\n"
            "  centered_measured = %.6f rad (%.3f deg)\n"
            "  visual_candidate  = %.6f rad (%.3f deg)\n"
            "  geometric_bearing = %.6f rad (%.3f deg)\n"
            "  geometric_candidate = %.6f rad (%.3f deg)\n"
            "  wrapped_difference = %.6f rad (%.3f deg)\n"
            "  epsilon = %.6f rad (%.3f deg)\n"
            "  result = %s\n"
            "  selected = GEOMETRIC (no centering, so the search pan is not aimed at the tag; "
            "a DISAGREE here is expected)"
            % (
                centered_q1,
                math.degrees(centered_q1),
                visual,
                math.degrees(visual),
                bearing,
                math.degrees(bearing),
                geometric,
                math.degrees(geometric),
                difference,
                math.degrees(difference),
                epsilon,
                math.degrees(epsilon),
                "AGREE" if agrees else "DISAGREE",
            )
        )
        return visual, geometric, difference, agrees

    def _verify_arrival(self, target):
        deadline = time.monotonic() + 3.0
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self._fresh_state():
                errors = [abs(actual - desired) for actual, desired in zip(self.positions, target)]
                maximum = max(errors)
                tolerance = float(self.raw["motion"]["arrival_tolerance_rad"])
                self.get_logger().info(
                    "Final joint errors_rad=%s maximum=%.6f tolerance=%.6f"
                    % (np.array2string(np.asarray(errors), precision=6), maximum, tolerance)
                )
                return maximum <= tolerance
        return False

    def run(self):
        markers = self.raw["markers"]
        marker_summary = ", ".join(
            "%d (%.3f m)" % (marker["id"], float(marker["size_m"]))
            for marker in markers["targets"]
        )
        self.get_logger().info(
            "STARTUP CONFIGURATION:\n"
            "  markers: %s dictionary=%s\n"
            "  image: %s\n"
            "  camera_info: %s\n"
            "  camera_frame: %s\n"
            "  base_frame: %s\n"
            "  mode: %s"
            % (
                marker_summary,
                markers["dictionary"],
                self.raw["topics"]["image"],
                self.raw["topics"]["camera_info"],
                self.raw["frames"]["camera"],
                self.raw["frames"]["base"],
                "EXECUTE" if self.execute_enabled else "PREVIEW",
            )
        )
        if not self._wait_for_startup():
            return False
        if not self.execute_enabled:
            self.get_logger().warn(
                "PREVIEW ONLY: configuration and runtime interfaces are valid; "
                "no robot motion sent. "
                "Run with --execute true to search, estimate, and move."
            )
            return True
        if not self.set_speed_slider(SAFE_SPEED):
            self.get_logger().error("Not moving: could not set the speed slider to 20 %")
            return False
        if not self._confirm("Move to the configured search pose and scan the full environment?"):
            self.get_logger().warn("Operator declined search motion")
            return False
        if not self._move_with_moveit(list(self.config.search_pose), "search pose"):
            return False
        while rclpy.ok():
            scanned = self._scan_environment()
            if scanned is None:
                return False
            if scanned:
                break
            self.get_logger().warn("Restarting full environment scan; press Ctrl+C to stop")
        else:
            return False
        if not self._select_target():
            return False
        if not self._move_to_selected_tag():
            return False
        while rclpy.ok():
            found = self._search_for_marker()
            if found is None:
                return False
            if not found:
                self.get_logger().warn("Restarting bounded marker search; press Ctrl+C to stop")
                continue
            # No centering: estimate from wherever the search stopped with the tag in view.
            estimate = self._estimate_multiview()
            centered_q1 = float(self.positions[self.config.shoulder_index])
            if estimate is None:
                self.get_logger().warn("Restarting marker search after estimation failure")
                continue
            break
        else:
            return False
        try:
            visual, geometric, difference, agrees = self._angles(centered_q1, estimate[0])
        except ValueError as exc:
            self.get_logger().error(f"No safe shoulder-pan candidate: {exc}")
            return False
        self._publish_outputs(estimate, visual, geometric, difference, agrees)
        if self.handoff:
            self.get_logger().info(
                "HANDOFF: target published on /throw_target/pose; no backswing move. Now run\n"
                "  ros2 run ur7e_throw aruco_throw --config <throw_ranges config> [--execute ...]\n"
                "from lab20, and keep this node running until it has read the target."
            )
            return True

        backswing = list(self.config.backswing_pose)
        # Without centering the search pan is not aimed at the tag: use the angle from its position.
        backswing[self.config.shoulder_index] = geometric
        self.get_logger().info(f"Modified backswing joint target (rad): {backswing}")
        if not self._confirm(
            "Target estimated. Plan and execute the modified backswing with MoveIt?"
        ):
            self.get_logger().warn("Operator declined backswing motion")
            return False
        if not self._move_with_moveit(backswing, "modified backswing"):
            return False
        if not self._verify_arrival(backswing):
            self.get_logger().error("Robot did not reach the modified backswing within tolerance")
            return False
        self.get_logger().info("BACKSWING REACHED: alignment sequence completed successfully")
        return True


def _terminate(signum, frame):
    raise KeyboardInterrupt


def init_ros(ros_args):
    """rclpy without its own Ctrl+C handler: Ctrl+C (and SIGTERM, which ros2 launch sends when
    Ctrl+C is not enough) raise KeyboardInterrupt with ROS still up, so finish() can still stop
    the arm and reset the speed slider."""
    rclpy.init(args=ros_args, signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, _terminate)
    signal.signal(signal.SIGTERM, _terminate)


def finish(node):
    """However the run ended: stop any motion, put the speed slider back to 20 %, shut down.
    Further Ctrl+C presses are ignored until this is done."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        node.cancel_active_motion()
        if node.execute_enabled and not node.set_speed_slider(SAFE_SPEED):
            message = (
                "SPEED SLIDER NOT RESET. Set it to 20 %% now:\n  ros2 service call %s "
                "ur_msgs/srv/SetSpeedSliderFraction \"{speed_slider_fraction: %.2f}\""
                % (SPEED_SERVICE, SAFE_SPEED)
            )
            node.get_logger().error(message)
            print(message, file=sys.stderr)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main(args=None):
    default_config = (
        get_package_share_directory("aruco_throw_alignment") + "/config/alignment.yaml"
    )
    parser = argparse.ArgumentParser(description="Align a UR7e backswing to an ArUco target.")
    parser.add_argument("--config", default=default_config)
    parser.add_argument("--execute", nargs="?", const="true", default="false")
    parser.add_argument("--yes", nargs="?", const="true", default="false")
    parser.add_argument("--target-id", type=int, default=-1,
                        help="ArUco ID to use without asking (default -1: ask after the scan)")
    parser.add_argument("--handoff", nargs="?", const="true", default="false",
                        help="Stop after publishing the target (no backswing) for lab20's aruco_throw")
    parsed, ros_args = parser.parse_known_args(args)
    try:
        config = load_config(parsed.config)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        raise SystemExit(2)

    init_ros(ros_args)
    node = AlignmentNode(config, _as_bool(parsed.execute), _as_bool(parsed.yes), _as_bool(parsed.handoff),
                         parsed.target_id if parsed.target_id >= 0 else None)
    success = False
    try:
        success = node.run()
        if success and node.execute_enabled:
            node.get_logger().info(
                "Alignment outputs remain available with transient-local QoS; "
                "press Ctrl+C to stop the node"
            )
            rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().warn("Interrupted by operator")
    finally:
        finish(node)
    if not success:
        raise SystemExit(1)
