"""Tests for the perception -> RL throw pipeline (rl/aim_target.py, rl/robot.py policy_plan).

    cd src/ur7e_sim && PYTHONPATH=../ur7e_throw:. .venv/bin/python -m pytest -q test_rl_pipeline.py
"""
import math

import numpy as np
import pytest

pytest.importorskip('mujoco')

from rl import aim_target, nominal as nom  # noqa: E402
from rl.robot import DEFAULT_CONFIG, DEFAULT_POLICY, _load_policy, _settings, policy_plan  # noqa: E402
from rl.test_pipeline import run  # noqa: E402
from ur7e_throw.aim import SIM_FLOOR_Z  # noqa: E402
from ur7e_throw.fitted_trajectory import ConfigError, validate  # noqa: E402


@pytest.fixture(scope='module')
def policy():
    return _load_policy(DEFAULT_POLICY)[0]


@pytest.fixture(scope='module')
def settings():
    return _settings(DEFAULT_CONFIG)


def test_floor_target_is_the_bin_itself(policy):
    distance, angle, info = aim_target.aim_policy(policy, (1.2, 0.05, SIM_FLOOR_Z))
    assert distance == pytest.approx(math.hypot(1.2, 0.05), abs=1e-6)
    assert angle == pytest.approx(math.degrees(math.atan2(0.05, 1.2)), abs=1e-6)
    assert np.allclose(info['height_shift_m'], 0.0, atol=1e-6)


def test_raised_target_moves_the_bin_out(policy):
    # The ball comes down through a raised tag before it reaches the floor bin, so the bin must be
    # further out than the tag, along roughly the same bearing.
    target = (1.1, 0.0, -0.70)
    distance, angle, info = aim_target.aim_policy(policy, target)
    assert distance > 1.1 + 0.01
    assert abs(angle) < 1.0
    # And the model crossing at the tag height is on the tag.
    predicted = np.array(info['bin_m']) + np.array(info['height_shift_m'])
    assert np.linalg.norm(predicted - np.array(target[:2])) < aim_target.TOLERANCE_M


def test_target_under_the_floor_pulls_the_bin_in(policy):
    # The real floor sat 12 cm under the sim's (ArUco tag at z -0.998). The ball crosses that height
    # after the floor bin, so the bin comes in toward the robot and the model crossing is the tag.
    target = (1.4589, -0.1014, -0.998)
    distance, angle, info = aim_target.aim_policy(policy, target)
    assert distance < math.hypot(*target[:2]) - 0.01
    predicted = np.array(info['bin_m']) + np.array(info['height_shift_m'])
    assert np.linalg.norm(predicted - np.array(target[:2])) < aim_target.TOLERANCE_M


@pytest.mark.parametrize('target', [(0.5, 0.0, SIM_FLOOR_Z),      # too close
                                    (2.0, 0.0, SIM_FLOOR_Z),      # too far
                                    (1.2, 0.0, -1.2)])            # 32 cm below the floor
def test_targets_outside_training_are_refused(policy, target):
    with pytest.raises(ConfigError):
        aim_target.aim_policy(policy, target)


@pytest.mark.parametrize('angle', [-60.0, -10.5, 30.0, 90.0, 175.0])
def test_any_base_angle_is_the_trained_planar_swing_turned(policy, angle):
    """Outside the trained band the policy sees the nearest band edge, and the whole swing is the
    swing at that edge turned about the base axis: same lift/elbow/wrists, pan shifted by the
    angle difference, so the landing turns with it at the same distance."""
    edge = math.degrees(nom.policy_theta(math.radians(angle)))
    assert math.degrees(nom.THETA_MIN_RAD) <= edge <= math.degrees(nom.THETA_MAX_RAD)
    far, _, _ = aim_target.policy_swing(policy, 1.3, angle)
    near, _, _ = aim_target.policy_swing(policy, 1.3, edge)
    assert np.allclose(far['q'][:, 1:], near['q'][:, 1:])
    assert np.allclose(far['q'][:, 0] - near['q'][:, 0], math.radians(angle - edge))


def test_target_outside_the_trained_band_is_aimed(policy):
    target = (1.189, -0.221, -0.861)  # -10.5 deg: refused before the base angle was freed
    distance, angle, info = aim_target.aim_policy(policy, target)
    assert angle == pytest.approx(math.degrees(math.atan2(info['bin_m'][1], info['bin_m'][0])))
    predicted = np.array(info['bin_m']) + np.array(info['height_shift_m'])
    assert np.linalg.norm(predicted - np.array(target[:2])) < aim_target.TOLERANCE_M


@pytest.mark.parametrize('angle', [-150.0, -45.0, 30.0, 90.0, 180.0])
def test_wide_angles_keep_shoulder_pan_inside_limits(policy, settings, angle):
    swing, _, _ = aim_target.policy_swing(policy, 1.3, angle)
    plan, turned = policy_plan(swing, settings)
    for t in plan.sample_times(0.02):
        assert abs(plan.state(t)[0][0]) <= 2.0 * math.pi
    validate(plan, turned)


@pytest.mark.parametrize('angle', [-7.0, 0.0, 5.0, 6.5, 10.0])
def test_policy_plan_keeps_shoulder_pan_inside_limits(policy, settings, angle):
    swing, _, _ = aim_target.policy_swing(policy, 1.3, angle)
    plan, turned = policy_plan(swing, settings)
    for t in plan.sample_times(0.02):
        assert abs(plan.state(t)[0][0]) <= 2.0 * math.pi
    validate(plan, turned)
    # The via pose turns with the swing, so the route ends next to the throw start.
    via = turned['transit']['via_pose_rad'][0]
    assert abs(via - plan.state(0.0)[0][0]) < math.radians(15.0)


def test_end_to_end_contact_throws_land_in_the_bin():
    targets = [(1.2, 0.05, SIM_FLOOR_Z), (1.32, 0.145, SIM_FLOOR_Z), (1.0, -0.12, -0.75),
               (1.4589, -0.1014, -0.998)]
    rows = run(targets, DEFAULT_POLICY, DEFAULT_CONFIG)
    assert all(r['ok'] for r in rows), rows
    assert max(r['miss_cm'] for r in rows) < nom.CUP_RADIUS_M * 100


def test_height_policy_gets_the_tag_height_directly():
    # A policy trained with rl.train --height has three inputs. With a zero last layer it is the
    # raised family swing; the pipeline must hand it the tag's height instead of a floor bin.
    from rl.train import Policy
    height_policy = Policy(np.random.default_rng(0), n_in=3)
    assert aim_target.is_height_policy(height_policy)
    distance, angle, info = aim_target.aim_policy(height_policy, (1.2, 0.0, -0.70))
    assert info['z_m'] == pytest.approx(0.20)
    assert info['cup']['z_m'] == pytest.approx(0.20)
    assert distance == pytest.approx(1.2)
    assert np.allclose(info['height_shift_m'], 0.0)
    with pytest.raises(ConfigError):
        aim_target.aim_policy(height_policy, (1.2, 0.0, 1.5))   # 2.4 m above the floor
