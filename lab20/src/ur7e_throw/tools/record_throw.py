#!/usr/bin/env python3
"""Record what the real arm did during a throw, to CSV, for compare_throw.py.

Run in a second terminal BEFORE starting fitted_throw --execute, stop with Ctrl+C after the swing:
    python3 src/ur7e_throw/tools/record_throw.py --out throw_run1.csv

Rows (all times are ROS time in seconds, from this PC's clock):
    js,     stamp, q0..q5, qd0..qd5          measured joint state (/joint_states)
    ref,    stamp, q0..q5, qd0..qd5          what the controller is commanding (controller_state)
    scale,  stamp, value                      speed scaling the robot reports (1.0 = full speed)
    log,    stamp, text                       fitted_throw log lines (gripper open time)
"""
import argparse
import csv

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rcl_interfaces.msg import Log
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64

try:
    from control_msgs.msg import JointTrajectoryControllerState
except ImportError:  # recorder still works without the reference stream
    JointTrajectoryControllerState = None

JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
          'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']


def stamp(header_stamp, node):
    s = header_stamp.sec + header_stamp.nanosec * 1e-9
    return s if s > 0 else node.get_clock().now().nanoseconds * 1e-9


class Recorder(Node):
    def __init__(self, path, controller):
        super().__init__('throw_recorder')
        self.file = open(path, 'w', newline='')
        self.out = csv.writer(self.file)
        self.rows = 0
        qos = QoSProfile(depth=500, reliability=ReliabilityPolicy.BEST_EFFORT)  # matches reliable publishers too
        self.create_subscription(JointState, '/joint_states', self.on_js, qos)
        self.create_subscription(Float64, '/speed_scaling_state_broadcaster/speed_scaling', self.on_scale, 50)
        self.create_subscription(Log, '/rosout', self.on_log, 100)
        if JointTrajectoryControllerState is not None:
            self.create_subscription(JointTrajectoryControllerState, f'/{controller}/controller_state',
                                     self.on_ref, 50)
        self.create_timer(2.0, self.status)

    def ordered(self, names, values):
        d = dict(zip(names, values))
        return [d.get(n, float('nan')) for n in JOINTS]

    def on_js(self, msg):
        t = stamp(msg.header.stamp, self)
        self.write(['js', f'{t:.6f}'] + self.ordered(msg.name, msg.position) + self.ordered(msg.name, msg.velocity))

    def on_ref(self, msg):
        ref = getattr(msg, 'reference', None) or getattr(msg, 'desired', None)  # Jazzy / Humble
        if ref is None or not ref.positions:
            return
        vel = list(ref.velocities) if ref.velocities else [float('nan')] * len(ref.positions)
        t = stamp(msg.header.stamp, self)
        self.write(['ref', f'{t:.6f}'] + self.ordered(msg.joint_names, ref.positions)
                   + self.ordered(msg.joint_names, vel))
        factor = getattr(msg, 'speed_scaling_factor', None)
        if factor is not None:
            self.write(['ctrlscale', f'{t:.6f}', factor])

    def on_scale(self, msg):
        t = self.get_clock().now().nanoseconds * 1e-9
        self.write(['scale', f'{t:.6f}', msg.data])

    def on_log(self, msg):
        if 'fitted' in msg.name or 'gripper' in msg.msg.lower() or 'speed' in msg.msg.lower():
            self.write(['log', f'{stamp(msg.stamp, self):.6f}', msg.msg.replace('\n', ' ')])

    def write(self, row):
        self.out.writerow(row)
        self.rows += 1

    def status(self):
        self.file.flush()
        self.get_logger().info(f'{self.rows} rows recorded')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', required=True)
    p.add_argument('--controller', default='scaled_joint_trajectory_controller')
    args = p.parse_args()
    rclpy.init()
    node = Recorder(args.out, args.controller)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.file.close()
        print(f'Saved {node.rows} rows to {args.out}')
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
