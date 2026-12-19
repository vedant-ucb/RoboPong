"""aruco_throw: aiming a throw_ranges config at a target, and starting from where the ArUco scan left the arm."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from ur7e_throw import aim as aim_mod
from ur7e_throw.aim import SIM_FLOOR_Z, aim
from ur7e_throw.fitted_trajectory import ConfigError
from ur7e_throw.fitted_transit import route_from_pose
from ur7e_throw.whip import load_whip

ROOT = Path(__file__).resolve().parents[1]
RANGES = ROOT / 'config/Nov24/throw_range_v6_0p8_to_1p7m.yaml'
# lab21 alignment.yaml search pose (where the scan leaves the arm, with the base turned to the tag).
SEARCH = np.array([4.73303652, -1.53365798, -1.17617345, -1.68071904, 1.55585635, -3.14324838])


def test_drag_constants_match_the_sim():
    sim = ROOT.parent / 'ur7e_sim'
    sys.path.insert(0, str(sim))
    try:
        import ball_aero
    finally:
        sys.path.remove(str(sim))
    assert aim_mod.DRAG_PER_MASS == pytest.approx(ball_aero.DYNAMIC * ball_aero.DRAG_COEFFICIENT / ball_aero.MASS_KG)
    assert aim_mod.RADIUS_M == ball_aero.RADIUS_M and aim_mod.MASS_KG == ball_aero.MASS_KG
    assert aim_mod.DYNAMIC == pytest.approx(ball_aero.DYNAMIC)
    assert aim_mod.MAGNUS_COEFFICIENT == ball_aero.MAGNUS_COEFFICIENT
    assert aim_mod.SPIN_COEFFICIENT == ball_aero.SPIN_COEFFICIENT
    assert aim_mod.SHELL_INERTIA == pytest.approx(ball_aero.SHELL_INERTIA)


def test_grasp_offset_is_the_sims_grasp_centre():
    mujoco = pytest.importorskip('mujoco')
    from ur7e_throw.fitted_trajectory import forward
    sim = ROOT.parent / 'ur7e_sim'
    sys.path.insert(0, str(sim))
    try:
        import hande_model
        model, data = hande_model.load_scene()
    finally:
        sys.path.remove(str(sim))
    site = model.site('grasp_center').id
    adr = [model.jnt_qposadr[model.joint(n).id] for n in hande_model.JOINTS]
    for q in np.random.default_rng(3).uniform(-3, 3, (4, 6)):
        data.qpos[adr] = q
        mujoco.mj_kinematics(model, data)
        world = data.site_xpos[site] - np.array([0.0, 0.0, 0.9])     # sim world = base_link + mount
        np.testing.assert_allclose(forward(q, aim_mod.GRASP_OFFSET_M)[0], world, atol=2e-4)


def test_the_flight_model_alone_matches_every_rows_contact_sim_landing():
    # No correction: release at the grasp centre of the swing the robot plays, drag + Magnus + spin.
    rows = yaml.safe_load(RANGES.read_text())['throw_ranges']['table']
    for row in rows:
        plan, settings = load_whip(RANGES, row['range_m'], 0.0)
        point, _ = aim_mod.fly(*aim_mod.release_state(plan, settings), SIM_FLOOR_Z)
        h = math.radians(row['sim_heading_deg'])
        sim = row['sim_landing_m'] * np.array([math.cos(h), math.sin(h)])
        assert np.linalg.norm(point - sim) < 0.008, row['range_m']


def test_the_base_angle_puts_the_tcp_throw_plane_through_the_target():
    for target in ((1.189, -0.221, -0.861), (0.9, 0.6, -0.4), (-1.0, 0.5, -0.6)):
        range_m, angle, info = aim(RANGES, target)
        assert abs(info['plane_offset_m']) > 0.03             # the plane is off the base axis ...
        assert abs(info['target_off_plane_m']) < 0.004          # ... and still goes through the target
        assert info['distance_along_plane_m'] > 0               # the target is ahead of the release
        assert info['landing_distance_m'] == pytest.approx(info['target_distance_m'], abs=0.001)


def test_aiming_at_a_rows_own_sim_landing_gives_back_that_row():
    rows = yaml.safe_load(RANGES.read_text())['throw_ranges']['table']
    for row in (rows[2], rows[6]):
        h = math.radians(row['sim_heading_deg'])
        target = (row['sim_landing_m'] * math.cos(h), row['sim_landing_m'] * math.sin(h), SIM_FLOOR_Z)
        range_m, angle, _ = aim(RANGES, target)
        assert range_m == pytest.approx(row['range_m'], abs=2e-3)
        assert angle == pytest.approx(0.0, abs=0.05)


def test_the_target_bearing_turns_the_base_angle_one_for_one_and_height_changes_the_range():
    r0, a0, _ = aim(RANGES, (1.1, 0.0, -0.72))
    c, s = math.cos(math.radians(20)), math.sin(math.radians(20))
    r1, a1, _ = aim(RANGES, (1.1 * c, 1.1 * s, -0.72))
    assert r1 == pytest.approx(r0, abs=1e-6) and a1 - a0 == pytest.approx(20.0, abs=1e-6)
    # A higher target at the same distance needs a longer throw (the ball is still higher there).
    r_high, _, _ = aim(RANGES, (1.1, 0.0, -0.4))
    assert r_high > r0


def test_targets_out_of_reach_are_refused_with_the_reachable_span():
    with pytest.raises(ConfigError, match='out of reach'):
        aim(RANGES, (2.5, 0.0, -0.72))
    with pytest.raises(ConfigError, match='out of reach|comes down'):
        aim(RANGES, (1.4, 0.0, 0.3))


def test_route_from_the_scan_pose_passes_and_an_unsafe_start_is_refused():
    plan, settings = load_whip(RANGES, 1.15, 20.0)
    for pan in (3.5, SEARCH[0], 5.8):
        q = SEARCH.copy()
        q[0] = pan
        moves = route_from_pose(q, plan.q[0], settings)
        np.testing.assert_allclose(moves[0].start, q)
        np.testing.assert_allclose(moves[-1].end, plan.q[0])
    bad = SEARCH.copy()
    bad[[0, 1, 2]] = [4.71, -0.2, 0.3]   # arm stretched out sideways toward the back wall
    with pytest.raises(ConfigError, match='route from the current pose'):
        route_from_pose(bad, plan.q[0], settings)


def test_aruco_throw_refuses_range_and_base_angle_and_previews_a_typed_target(capsys):
    from ur7e_throw import aruco_throw
    with pytest.raises(SystemExit):
        aruco_throw.main(['--config', str(RANGES), '--target', '1', '0.5', '-0.72', '--range', '1.2'])
    aruco_throw.main(['--config', str(RANGES), '--target', '1.0', '0.5', '-0.72'])
    out = capsys.readouterr().out
    assert '--range 1.146' in out and '--base-angle +24.8' in out
    assert 'Throw plane' in out
    assert 'Pick route' in out and 'OFFLINE PREVIEW ONLY' in out
    assert 'ros2 run ur7e_throw aruco_throw --config' in out and '--target 1 0.5 -0.72' in out


def test_aimed_runner_falls_back_to_the_checked_route_from_the_scan_pose(ros, monkeypatch):
    _, pick_ros = ros
    plan, settings = load_whip(RANGES, 1.15, 20.0)
    node = object.__new__(pick_ros.AimedPickRunner)
    node.plan, node.settings, node.log = plan, settings, []
    node.positions = list(SEARCH)
    node.refresh_state = lambda timeout=1.0: None
    node.run_moves = lambda moves, title: node.log.append((title, [m.name for m in moves]))

    def not_near(self):
        raise ConfigError('The arm is not near the path start ... from the tuck pose')
    monkeypatch.setattr(pick_ros.FittedRunner, 'approach', not_near)
    node.approach()
    assert node.log[0][0].startswith('Checked route from the current pose')
    assert node.log[0][1][-1] == 'Move from the via pose to the path start'

    def refused(self):
        raise ConfigError('Direct move to the path start refused: it breaks the floor check')
    monkeypatch.setattr(pick_ros.FittedRunner, 'approach', refused)
    with pytest.raises(ConfigError, match='Direct move'):
        node.approach()          # other refusals are not papered over by the fallback
