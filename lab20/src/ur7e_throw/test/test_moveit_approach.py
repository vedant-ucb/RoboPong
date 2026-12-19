import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ur7e_throw.fitted_trajectory import ConfigError
from ur7e_throw.fitted_transit import CANDLE_ARM, TUCK
from ur7e_throw.moveit_approach import check_plan, load_scene, ordered_positions, stages, tightest_gap

ROOT = Path(__file__).resolve().parents[1]
START = np.array([-.1745, -1.2, 1.2, -1.5, -1.5708, -3.1416])
SETTINGS = {'position_min_rad': np.full(6, -6.283185), 'position_max_rad': np.full(6, 6.283185), 'tcp_offset_m': .2}


def scene():
    return load_scene(ROOT/'config/moveit_scene.yaml')


def upright(pan):
    q = np.array(TUCK)
    q[0] = pan
    q[[1, 2, 3]] = CANDLE_ARM
    return q


def test_base_only_turns_while_the_arm_is_upright():
    moves = stages(START)
    assert [m.name for m in moves] == ['Raise the arm to upright', 'Turn the base (arm upright)',
                                       'Turn the wrists (arm upright)', 'Lower to the path start']
    np.testing.assert_allclose(moves[1].start[1:4], CANDLE_ARM)
    np.testing.assert_allclose(moves[1].end[1:4], CANDLE_ARM)
    np.testing.assert_allclose(moves[-1].end, START)


def test_gap_goes_negative_inside_an_obstacle():
    s = scene()
    table = {'id': 'block', 'size': [4.0, 4.0, 4.0], 'center': [0.0, 0.0, 0.0]}
    gap, name = tightest_gap(upright(0.0), .2, replace(s, world=(table,)))
    assert gap < 0 and name == 'block'


def test_a_clean_straight_plan_is_accepted():
    a, b = upright(1.0), upright(.5)
    gap, _ = check_plan('stage', np.linspace(a, b, 20), a, b, SETTINGS, scene())
    assert gap > scene().margin


@pytest.mark.parametrize('change, message', [
    (lambda p: p+np.array([.2, 0, 0, 0, 0, 0]), 'begin'),
    (lambda p: np.vstack([p[:-1], p[-1]+np.array([.2, 0, 0, 0, 0, 0])]), 'end at'),
    (lambda p: p+np.vstack([np.zeros((9, 6)), [[1.0, 0, 0, 0, 0, 0]], np.zeros((10, 6))]), 'joint range'),
])
def test_bad_plans_are_rejected(change, message):
    a, b = upright(1.0), upright(.5)
    with pytest.raises(ConfigError, match=message):
        check_plan('stage', change(np.linspace(a, b, 20)), a, b, SETTINGS, scene())


def test_a_plan_through_an_obstacle_is_rejected():
    a, b = upright(1.0), upright(.5)
    block = {'id': 'block', 'size': [4.0, 4.0, 4.0], 'center': [0.0, 0.0, 0.0]}
    with pytest.raises(ConfigError, match='block'):
        check_plan('stage', np.linspace(a, b, 20), a, b, SETTINGS, replace(scene(), world=(block,)))


def test_preview_runs_from_tuck_through_the_whole_swing():
    from ur7e_throw.moveit_approach import preview_path
    from ur7e_throw.whip import load_whip
    plan, _ = load_whip(ROOT/'config/throw_2p5m_base_m90.yaml')
    times, poses = preview_path(plan)
    assert np.all(np.diff(times) > 0)
    np.testing.assert_allclose(poses[0], TUCK)
    np.testing.assert_allclose(poses[-1], plan.state(plan.duration)[0])
    assert np.max(np.abs(np.diff(poses, axis=0))) < .35       # no jump between displayed poses


def test_plan_joints_are_put_in_arm_order():
    point = types.SimpleNamespace(positions=[3, 1, 2, 6, 5, 4])
    names = ['elbow_joint', 'shoulder_pan_joint', 'shoulder_lift_joint', 'wrist_3_joint', 'wrist_2_joint', 'wrist_1_joint']
    np.testing.assert_allclose(ordered_positions(names, [point])[0], [1, 2, 3, 4, 5, 6])


def test_a_plan_missing_a_joint_is_rejected():
    with pytest.raises(ConfigError, match='six arm joints'):
        ordered_positions(['shoulder_pan_joint'], [types.SimpleNamespace(positions=[0.0])])
