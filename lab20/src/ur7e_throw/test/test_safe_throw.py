from pathlib import Path

import numpy as np
import pytest
import yaml

from ur7e_throw.fitted_trajectory import ConfigError, validate
from ur7e_throw.fitted_transit import TUCK, approach_moves, return_moves, transit_report
from ur7e_throw.whip import load_whip

CONFIG = Path(__file__).resolve().parents[1]/'config'


def test_whole_run_from_tuck_clears_every_modelled_obstacle():
    plan, settings = load_whip(CONFIG/'throw_2p5m_safe.yaml')
    validate(plan, settings)
    report = transit_report(plan, settings)
    assert [m['phase'] for m in report].count('path') == 1
    assert all(min(m['wall'], m['floor'], m['self'], m['obstacle']) >= 0 for m in report)
    moves = approach_moves(plan.q[0], settings['transit'])
    np.testing.assert_allclose(moves[0].start, TUCK)
    np.testing.assert_allclose(moves[-1].end, plan.q[0])
    back = return_moves(plan.state(plan.duration)[0], settings['transit'])
    np.testing.assert_allclose(back[-1].end, TUCK)


def test_left_throw_is_refused_for_resting_with_the_hand_near_the_base():
    # throw_2p5m_left.yaml starts and stops with the gripper about 14 cm from the base axis.
    plan, settings = load_whip(CONFIG/'throw_2p5m_left.yaml')
    validate(plan, settings)
    with pytest.raises(ConfigError, match='from the base axis'):
        transit_report(plan, settings)
    assert plan.q[0][0] < TUCK[0]


def test_nov20_v3_starts_and_stops_at_least_30_cm_from_the_base():
    from ur7e_throw.fitted_transit import rest_pose_radii
    plan, settings = load_whip(CONFIG/'Nov20'/'throw_2p5m_from_candle_start_v3.yaml')
    validate(plan, settings)
    report = transit_report(plan, settings)
    assert all(min(m['wall'], m['floor'], m['self']) >= 0 for m in report)
    assert settings['transit']['self_clearance_m'] == 0.10
    radii = {name: r for name, _, r in rest_pose_radii(plan, settings)}
    assert set(radii) == {'via pose', 'path start', 'path end'}
    assert min(radii.values()) >= 0.30
    np.testing.assert_allclose(report[3]['name'] and approach_moves(plan.q[0], settings['transit'])[3].end,
                               settings['transit']['via_pose_rad'])   # route reaches the candle start


def test_a_higher_table_stops_the_run(tmp_path):
    raw = yaml.safe_load((CONFIG/'throw_2p5m_safe.yaml').read_text())
    raw['obstacles']['boxes'][0]['center'][2] = -0.2
    path = tmp_path/'high_table.yaml'
    path.write_text(yaml.safe_dump(raw))
    plan, settings = load_whip(path)
    with pytest.raises(ConfigError, match='listed obstacle'):
        transit_report(plan, settings)


def test_bad_obstacles_are_refused(tmp_path):
    raw = yaml.safe_load((CONFIG/'throw_2p5m_safe.yaml').read_text())
    raw['obstacles']['boxes'][0]['size'] = [1.0, 1.0]
    path = tmp_path/'bad.yaml'
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match='three positive sizes'):
        load_whip(path)



def _v4(tmp_path, **release):
    raw = yaml.safe_load((CONFIG/'Nov21'/'throw_2p5m_release_params_v4.yaml').read_text())
    raw['release'].update(release)
    path = tmp_path/'v4.yaml'
    path.write_text(yaml.safe_dump(raw))
    return load_whip(path)


def test_release_params_v4_reproduces_v3():
    v3, _ = load_whip(CONFIG/'Nov20'/'throw_2p5m_from_candle_start_v3.yaml')
    v4, settings = load_whip(CONFIG/'Nov21'/'throw_2p5m_release_params_v4.yaml')
    np.testing.assert_allclose(v4.q_release, v3.q_release, atol=1e-5)
    np.testing.assert_allclose(v4.qd_release, v3.qd_release, atol=1e-4)
    assert v4.accel_time == pytest.approx(v3.accel_time, abs=1e-4)
    validate(v4, settings)
    transit_report(v4, settings)


def test_a_slower_release_scales_every_joint_speed(tmp_path):
    from ur7e_throw.fitted_trajectory import forward
    base, _ = load_whip(CONFIG/'Nov21'/'throw_2p5m_release_params_v4.yaml')
    slow, settings = _v4(tmp_path, speed_m_s=4.6)
    np.testing.assert_allclose(slow.qd_release, base.qd_release*4.6/5.057024, rtol=1e-5)
    ball, jac, _, _ = forward(slow.q_release, slow.tcp)
    assert np.linalg.norm(jac[:3] @ slow.qd_release) == pytest.approx(4.6, rel=1e-6)
    transit_report(slow, settings)


def test_release_needing_a_joint_over_180_deg_per_s_is_refused(tmp_path):
    with pytest.raises(ConfigError, match='over the 3.142 rad/s limit'):
        _v4(tmp_path, elevation_deg=55.0)


def test_unreachable_release_point_is_refused(tmp_path):
    with pytest.raises(ConfigError, match='out of reach'):
        _v4(tmp_path, point_m=[2.0, 0.0, 0.0])


def test_release_block_and_joint_release_cannot_be_mixed(tmp_path):
    raw = yaml.safe_load((CONFIG/'Nov21'/'throw_2p5m_release_params_v4.yaml').read_text())
    raw['release_position_rad'] = [0, 0, 0, 0, 0, 0]
    path = tmp_path/'mixed.yaml'
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match='not both'):
        load_whip(path)


def test_release_offset_moves_the_jaw_release_but_not_the_arm_path(tmp_path):
    base, _ = load_whip(CONFIG/'Nov21'/'throw_2p5m_release_params_v4.yaml')
    raw = yaml.safe_load((CONFIG/'Nov21'/'throw_2p5m_release_params_v4.yaml').read_text())
    raw['swing']['release_offset_s'] = -0.04
    path = tmp_path/'early.yaml'
    path.write_text(yaml.safe_dump(raw))
    early, settings = load_whip(path)
    for t in np.linspace(0, base.duration, 25):
        np.testing.assert_allclose(early.state(t)[0], base.state(t)[0])          # same swing
    assert early.release_time == pytest.approx(base.release_time - 0.04)
    assert early.command_time == pytest.approx(base.command_time - 0.04)
    np.testing.assert_allclose(early.release_pose, base.state(base.command_time - 0.04)[0])  # trigger pose moves
    transit_report(early, settings)


def test_release_region_excludes_throwing_up_and_back_over_the_robot(tmp_path):
    plan, _ = load_whip(CONFIG/'Nov21'/'throw_2p5m_release_params_v4.yaml')
    low, high = plan.release_offset_range
    assert low == pytest.approx(-0.163, abs=0.002) and high == pytest.approx(0.029, abs=0.002)
    raw = yaml.safe_load((CONFIG/'Nov21'/'throw_2p5m_release_params_v4.yaml').read_text())
    raw['swing']['release_offset_s'] = 0.08   # ball would leave at ~85 deg and land beside the robot
    path = tmp_path/'late.yaml'
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match='outside the release region'):
        load_whip(path)


def test_v5_grip_config_is_v4_with_the_grip_named_by_object_width():
    v4, s4 = load_whip(CONFIG/'Nov21'/'throw_2p5m_release_params_v4.yaml')
    v5, s5 = load_whip(CONFIG/'Nov21'/'throw_2p5m_release_params_v5_grip.yaml')
    np.testing.assert_allclose(v5.qd_release, v4.qd_release)
    assert s5['gripper'] == s4['gripper']


def test_object_width_sets_the_jaw_target_and_accept_window():
    from ur7e_throw.grip import accept_width_range, count_to_width, grip_target_count, parse_gripper_config
    base = dict(object_width_mm=25.0, squeeze_mm=4.0, accept_below_mm=3.0, accept_above_mm=1.5,
                stroke_mm=50.0, open_count=3, closed_count=248)
    gc = parse_gripper_config(base)
    assert count_to_width(grip_target_count(gc), gc) == pytest.approx(21.0, abs=0.25)   # 25 - 4
    assert accept_width_range(gc) == (22.0, 26.5)
    with pytest.raises(ValueError, match='does not fit'):
        parse_gripper_config(dict(base, object_width_mm=49.5))
    with pytest.raises(ValueError, match='disagree'):
        parse_gripper_config(dict(base, ball_diameter_mm=40.0))
