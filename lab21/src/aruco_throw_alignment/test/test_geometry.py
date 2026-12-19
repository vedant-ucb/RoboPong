import math

import numpy as np
import pytest

from aruco_throw_alignment.geometry import (
    compose_pose,
    nearest_equivalent,
    quaternion_angular_distance,
    robust_pose_estimate,
    wrap_to_pi,
    wrapped_distance,
)


def test_wrap_and_wrapped_distance_cross_branch_cut():
    assert wrap_to_pi(3.0 * math.pi) == pytest.approx(-math.pi)
    assert wrapped_distance(math.radians(179), math.radians(-179)) == pytest.approx(
        math.radians(2)
    )


def test_nearest_equivalent_uses_safe_revolution():
    result = nearest_equivalent(-1.55, 4.72, 3.5, 5.5)
    assert result == pytest.approx(-1.55 + 2.0 * math.pi)


def test_nearest_equivalent_rejects_angle_outside_all_turns():
    with pytest.raises(ValueError, match="No equivalent"):
        nearest_equivalent(0.0, 0.0, 1.0, 2.0)


def test_compose_pose_rotates_child_translation():
    half_turn_z = [0.0, 0.0, 1.0, 0.0]
    position, quaternion = compose_pose(
        [1.0, 0.0, 0.0],
        half_turn_z,
        [0.25, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    )
    assert position == pytest.approx([0.75, 0.0, 0.0])
    assert abs(np.dot(quaternion, half_turn_z)) == pytest.approx(1.0)


def test_quaternion_angular_distance_handles_sign_and_rotation():
    identity = [0.0, 0.0, 0.0, 1.0]
    same_rotation_opposite_sign = [0.0, 0.0, 0.0, -1.0]
    quarter_turn_z = [0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)]

    assert quaternion_angular_distance(identity, same_rotation_opposite_sign) == pytest.approx(
        0.0
    )
    assert quaternion_angular_distance(identity, quarter_turn_z) == pytest.approx(math.pi / 2)


def test_robust_pose_estimate_rejects_spatial_outlier():
    positions = [
        [1.000, 2.000, 3.000],
        [1.005, 1.997, 3.002],
        [0.996, 2.004, 2.999],
        [9.000, 9.000, 9.000],
    ]
    quaternions = [[0.0, 0.0, 0.0, 1.0]] * 4
    position, _, covariance, inliers = robust_pose_estimate(
        positions, quaternions, outlier_radius=0.03, minimum_inliers=3
    )
    assert position == pytest.approx(np.mean(positions[:3], axis=0))
    assert covariance.shape == (3, 3)
    assert inliers.tolist() == [True, True, True, False]
