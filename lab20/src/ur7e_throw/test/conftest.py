"""Shared fixtures: ROS faked as in test_fitted_ros, so the runners import without a ROS install."""
import importlib
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest


@pytest.fixture
def ros(monkeypatch):
    modules = {name: ModuleType(name) for name in ['rclpy', 'rclpy.node', 'rclpy.action', 'rclpy.qos', 'sensor_msgs',
                                                   'sensor_msgs.msg', 'trajectory_msgs', 'trajectory_msgs.msg',
                                                   'control_msgs', 'control_msgs.action']}
    modules['rclpy.node'].Node = object
    modules['rclpy.action'].ActionClient = object
    modules['rclpy.qos'].QoSProfile = object
    modules['rclpy.qos'].DurabilityPolicy = NS(TRANSIENT_LOCAL=1)
    modules['sensor_msgs.msg'].JointState = object
    modules['trajectory_msgs.msg'].JointTrajectory = object
    modules['trajectory_msgs.msg'].JointTrajectoryPoint = object
    modules['control_msgs.action'].FollowJointTrajectory = object
    modules['rclpy'].init = lambda *a, **k: None
    modules['rclpy'].shutdown = lambda *a, **k: None
    for k, v in modules.items():
        monkeypatch.setitem(sys.modules, k, v)
    for name in ('ur7e_throw.fitted_ros', 'ur7e_throw.pick_ros'):
        sys.modules.pop(name, None)
    fitted_ros = importlib.import_module('ur7e_throw.fitted_ros')
    pick_ros = importlib.import_module('ur7e_throw.pick_ros')
    yield fitted_ros, pick_ros
    for name in ('ur7e_throw.fitted_ros', 'ur7e_throw.pick_ros'):
        sys.modules.pop(name, None)


