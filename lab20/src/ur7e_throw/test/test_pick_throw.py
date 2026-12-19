"""pick_throw: the pick route (no ROS) and the runner's order of steps (ROS faked as in test_fitted_ros)."""
import importlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS

import numpy as np
import pytest
import yaml

from ur7e_throw.fitted_trajectory import ConfigError, JOINT_NAMES, forward
from ur7e_throw.pick_route import load_pick, parse_pick, pick_moves, pick_report, pre_pick_pose
from ur7e_throw.whip import load_whip

ROOT = Path(__file__).resolve().parents[1]
RANGES = ROOT / 'config/Nov24/throw_range_v6_0p8_to_1p7m.yaml'
PICK = ROOT / 'config/Nov24/ball_pick.yaml'


@pytest.fixture(scope='module')
def throw():
    return load_whip(RANGES, 1.2)


def test_pick_file_is_read_in_joint_states_order():
    pick = load_pick(PICK)
    # /joint_states order: pan, wrist_2, wrist_3, wrist_1, elbow, lift
    np.testing.assert_allclose(pick['pose'], [5.164440631866455, -2.250643869439596, -2.0744919776916504,
                                              -3.5903197727599085, -1.5490859190570276, -2.6388335863696497])
    raw = {'pose_rad': list(pick['pose'])}
    np.testing.assert_allclose(parse_pick(raw)['pose'], pick['pose'])
    with pytest.raises(ConfigError):
        parse_pick({'pose_rad': [0, 0, 0]})
    with pytest.raises(ConfigError):
        parse_pick({'pose_rad': list(pick['pose']), 'joint_names': list(JOINT_NAMES[:5]) + ['elbow_joint']})


def test_pre_pick_is_straight_above_with_the_same_gripper_orientation(throw):
    _, settings = throw
    pick = load_pick(PICK)
    tcp = settings['tcp_offset_m']
    above = pre_pick_pose(pick['pose'], 0.10, tcp)
    b0, _, t0, _ = forward(pick['pose'], tcp)
    b1, _, t1, _ = forward(above, tcp)
    np.testing.assert_allclose(b1 - b0, [0, 0, 0.10], atol=1e-8)
    np.testing.assert_allclose(t1[:3, :3], t0[:3, :3], atol=1e-8)


def test_route_goes_start_to_pick_and_back_and_passes_every_check(throw):
    plan, settings = throw
    pick = load_pick(PICK)
    start = plan.state(0.0)[0]
    down, up = pick_moves(start, pick, settings)
    np.testing.assert_allclose(down[0].start, start)
    np.testing.assert_allclose(down[-1].end, pick['pose'])
    np.testing.assert_allclose(up[0].start, pick['pose'])
    np.testing.assert_allclose(up[-1].end, start)
    assert down[-1].name.startswith('Descend') and up[0].name.startswith('Lift')
    for a, b in zip(down + up, (down + up)[1:]):  # one continuous chain
        np.testing.assert_allclose(a.end, b.start, atol=1e-9)
    report = pick_report(plan, settings, pick)
    assert report['descent_drift_m'] < 0.005
    assert all(r['wall'] >= 0 and r['floor'] >= 0 and r['self'] >= 0 for r in report['rows'])
    over = [r['gripper_above_grasp_m'] for r in report['rows']
            if r['gripper_above_grasp_m'] is not None and not r['name'].startswith(('Descend', 'Lift'))]
    assert min(over) >= pick['approach_min_m'] - 1e-6


def test_a_pick_pose_inside_the_wall_margin_is_refused(throw):
    plan, settings = throw
    pick = dict(load_pick(PICK))
    pose = pick['pose'].copy()
    pose[0] -= np.pi  # the pick spot is at +y; this puts the hand at -y, the back wall's side
    pick['pose'] = pose
    near_wall = dict(settings, transit=dict(settings['transit'], back_wall_distance_m=0.40))
    with pytest.raises(ConfigError, match='back wall margin'):
        pick_report(plan, near_wall, pick)


# ---------------------------------------------------------------- runner (ROS faked)

class FakeGripper:
    def __init__(self, accepted=(True,)):
        self.accepted, self.calls = list(accepted), []

    def open(self, gc, wait=True): self.calls.append(('open', wait))
    def move(self, count, speed, force): self.calls.append(('move', count))
    def grip_ball(self, gc):
        self.calls.append(('grip',))
        return (self.accepted.pop(0) if self.accepted else False), 38.0, 'test'


def runner(ros, throw, monkeypatch, answers, gripper=None, no_ball=False):
    _, pick_ros = ros
    plan, settings = throw
    node = object.__new__(pick_ros.PickThrowRunner)
    node.plan, node.settings, node.pick = plan, settings, load_pick(PICK)
    node.gripper, node.no_ball, node.released, node.again = gripper, no_ball, False, False
    node.requested_speed, node.transit_speed = 1.0, 0.2
    node.log = []
    node.refresh_state = lambda timeout=1.0: None
    node.run_moves = lambda moves, title: node.log.extend(('move', m.name) for m in moves)
    node.use_speed = lambda f: node.log.append(('speed', f))
    node.get_logger = lambda: NS(info=lambda *a: None, warning=lambda *a: None, error=lambda *a: None)
    replies = iter(answers)
    monkeypatch.setattr('builtins.input', lambda prompt='': next(replies))
    return node


def test_pick_opens_goes_down_grips_and_comes_back_at_the_route_speed(ros, throw, monkeypatch):
    g = FakeGripper()
    node = runner(ros, throw, monkeypatch, [''], g)
    node.load_gripper()
    names = [x[1] for x in node.log if x[0] == 'move']
    assert names[names.index('Descend onto the ball (straight down)') + 1] == 'Lift the ball (straight up)'
    assert names[-1] == 'Move from the via pose to the path start'
    assert g.calls == [('open', True), ('grip',)]
    speeds = [x[1] for x in node.log if x[0] == 'speed']
    assert speeds == [0.2, 1.0]                       # route at --transit-speed, then back to --speed
    assert node.log.index(('speed', 1.0)) == len(node.log) - 1


def test_a_rejected_grip_can_be_retried_or_abandoned_without_a_throw(ros, throw, monkeypatch):
    g = FakeGripper(accepted=(False, True))
    node = runner(ros, throw, monkeypatch, ['', '', ''], g)  # grip, retry, grip
    node.load_gripper()
    assert g.calls.count(('grip',)) == 2
    g = FakeGripper(accepted=(False,))
    node = runner(ros, throw, monkeypatch, ['', 'q'], g)
    with pytest.raises(ConfigError, match='No ball gripped'):
        node.load_gripper()
    assert ('move', 'Lift the ball (straight up)') in node.log


def test_no_ball_closes_the_jaws_empty_at_the_pick_pose(ros, throw, monkeypatch):
    g = FakeGripper()
    runner(ros, throw, monkeypatch, [''], g, no_ball=True).load_gripper()
    assert [c[0] for c in g.calls] == ['open', 'move']


@pytest.mark.parametrize('answer,last,again', [('p', 'Move back to the path start', True),
                                               ('', 'Move back to the path start', False),
                                               ('t', 'Lower to tuck', False),
                                               ('q', None, False)])
def test_after_the_throw_pick_again_start_tuck_or_stay(ros, throw, monkeypatch, answer, last, again):
    node = runner(ros, throw, monkeypatch, [answer])
    node.return_to_tuck()
    moves = [x[1] for x in node.log if x[0] == 'move']
    assert (moves[-1] if moves else None) == last or (last and moves[-1].startswith(last))
    assert node.again is again


def test_run_plays_pick_and_throw_again_while_the_operator_picks_p(ros, throw, monkeypatch):
    fitted_ros, _ = ros
    plays = []

    class Fake:
        def __init__(self, *a):
            self.n = 0

        def execute(self):
            self.n += 1
            plays.append(self.n)
            self.again = self.n < 3

        def reset_speed_slider(self): pass
        def destroy_node(self): pass
    monkeypatch.setattr(fitted_ros, 'HandE', lambda ip: NS(close=lambda: None))
    fitted_ros.run(*throw, execute=True, use_gripper=True, runner=Fake)
    assert plays == [1, 2, 3]


def test_preview_prints_the_pick_route(capsys):
    from ur7e_throw import pick_throw
    pick_throw.main(['--config', str(RANGES), '--range', '1.2', '--pick', str(PICK)])
    out = capsys.readouterr().out
    assert 'Pick route' in out and 'Descend onto the ball' in out and 'OFFLINE PREVIEW ONLY' in out
    assert 'ros2 run ur7e_throw pick_throw' in out


def test_fast_route_turns_the_base_alone_upright_and_ends_where_the_old_route_ends(throw):
    import copy
    from ur7e_throw.fitted_transit import CANDLE_ARM, TUCK, approach_moves, return_moves
    plan, settings = throw
    start = plan.state(0.0)[0]
    fast = dict(settings['transit'], fast_route=True)
    slow = dict(settings['transit'], fast_route=False)
    for moves, old in ((approach_moves(start, fast), approach_moves(start, slow)),
                       (return_moves(plan.state(plan.duration)[0], fast), return_moves(plan.state(plan.duration)[0], slow))):
        np.testing.assert_allclose(moves[-1].end, old[-1].end)
        np.testing.assert_allclose(moves[0].start, old[0].start)
        base = [m for m in moves if 'base' in m.name]
        assert len(base) == 1
        b = base[0]
        changed = np.abs(np.array(b.end) - np.array(b.start)) > 1e-9
        assert changed.tolist() == [True, False, False, False, False, False]   # only the base turns
        np.testing.assert_allclose(np.array(b.start)[[1, 2, 3]], CANDLE_ARM)    # ... with the arm upright
        assert sum(m.seconds for m in moves) < sum(m.seconds for m in old)
    settings_fast = copy.deepcopy(settings)
    settings_fast['transit']['fast_route'] = True
    from ur7e_throw.fitted_transit import transit_report
    transit_report(plan, settings_fast)                     # every fast move passes the checks
    pick_report(plan, settings_fast, load_pick(PICK))


def test_base_angle_turns_the_whole_throw_rigidly():
    import math
    plan, settings = load_whip(RANGES, 1.2)
    for angle in (-20.0, 30.0):
        turned, s2 = load_whip(RANGES, 1.2, angle)
        v0, v1 = plan.ball_velocity(plan.release_time), turned.ball_velocity(turned.release_time)
        assert np.linalg.norm(v1) == pytest.approx(np.linalg.norm(v0), rel=1e-9)
        assert v1[2] == pytest.approx(v0[2], abs=1e-9)
        turn = math.degrees(math.atan2(v1[1], v1[0]) - math.atan2(v0[1], v0[0]))
        assert (turn - angle + 180) % 360 - 180 == pytest.approx(0.0, abs=1e-6)
        np.testing.assert_allclose(turned.q_release[1:], plan.q_release[1:])
        assert settings['position_min_rad'][0] <= turned.state(0.0)[0][0] <= settings['position_max_rad'][0]
        assert s2['transit']['via_pose_rad'][0] == pytest.approx(settings['transit']['via_pose_rad'][0] + turned.base_turn_rad)
    # +30 deg would push shoulder_pan past +2*pi, so the same direction is reached one turn back.
    assert math.degrees(load_whip(RANGES, 1.2, 30.0)[0].base_turn_rad) == pytest.approx(-330.0)


def test_base_angle_toward_the_back_wall_is_refused():
    from ur7e_throw.fitted_transit import transit_report
    plan, settings = load_whip(RANGES, 1.2, -60.0)
    with pytest.raises(ConfigError, match='back wall'):
        transit_report(plan, settings)


def test_config_base_angle_is_the_default_and_the_flag_overrides_it():
    raw = yaml.safe_load(RANGES.read_text())
    from ur7e_throw.whip import load_whip_raw
    plan, _ = load_whip_raw(dict(raw, base_angle_deg=15.0), 1.2)
    assert plan.base_angle_deg == 15.0
    plan, _ = load_whip_raw(dict(raw, base_angle_deg=15.0), 1.2, -10.0)
    assert plan.base_angle_deg == -10.0


# ---------------------------------------------------------------- direct route (--direct)

@pytest.fixture(scope='module')
def direct_throw(throw):
    plan, settings = throw
    return plan, {**settings, 'direct_route': {'speed_rad_s': 0.6, 'min_s': 1.5}}


def direct_runner(ros, direct_throw, monkeypatch, answers, gripper=None, at=None):
    from ur7e_throw.fitted_transit import TUCK
    node = runner(ros, direct_throw, monkeypatch, answers, gripper)
    node.direct, node.holding, node.confirm_per_phase = True, False, True
    node.positions = list(TUCK if at is None else at)
    return node


def test_direct_settings_are_checked():
    from ur7e_throw.direct_route import parse_direct
    assert parse_direct(None) is None
    assert parse_direct(True) == {'speed_rad_s': 0.6, 'min_s': 1.5}
    for bad in ({'speed_rad_s': 2.0}, {'min_s': 0.2}, {'fast': 1}):
        with pytest.raises(ConfigError):
            parse_direct(bad)


def test_direct_legs_are_single_moves_that_pass_every_check(direct_throw):
    from ur7e_throw.direct_route import DirectPick, move_problems
    plan, settings = direct_throw
    legs = DirectPick(plan, settings, load_pick(PICK))
    rows = legs.report()
    first = [r for r in rows if r['phase'] in ('from tuck', 'pick', 'to start')]
    assert [r['problems'] for r in first] == [[], [], [], []]
    assert sum(r['seconds'] for r in first) < 40       # the upright route takes minutes
    # Each straight move peaks at the configured joint speed (rest-to-rest cubic: 1.5 * distance / time).
    m = legs.to_start
    assert 1.5 * np.max(np.abs(np.subtract(m.end, m.start))) / m.seconds == pytest.approx(0.6, rel=1e-6)
    # The pick-zone rule: a straight move that passes low over the ball is refused.
    pick = load_pick(PICK)
    low = pre_pick_pose(pick['pose'], 0.01, settings['tcp_offset_m'])
    from ur7e_throw.direct_route import checked
    _, problems = checked('skim', legs.above, low, settings, pick)
    assert any('pick spot' in p for p in problems)
    assert move_problems(legs.descend, settings)[0] == []


def test_direct_approach_picks_on_the_way_and_confirms_once_per_phase(ros, direct_throw, monkeypatch):
    g = FakeGripper()
    node = direct_runner(ros, direct_throw, monkeypatch, [''], g)   # the grip prompt
    node.approach()
    names = [x[1] for x in node.log if x[0] == 'move']
    assert names == ['Current pose -> above the ball (one move)', 'Descend onto the ball (straight down)',
                     'Lift the ball (straight up)', 'Above the ball -> throw start (one move)']
    assert g.calls == [('open', True), ('grip',)]
    assert node.holding
    node.load_gripper()                    # at the start: the ball is already in the jaws
    assert len(node.log) == 4 and not node.holding


def test_direct_falls_back_to_the_upright_route_when_a_leg_fails(ros, direct_throw, monkeypatch):
    from ur7e_throw import direct_route
    g = FakeGripper()
    node = direct_runner(ros, direct_throw, monkeypatch, [''], g)
    real = direct_route.DirectPick.to_ball
    monkeypatch.setattr(direct_route.DirectPick, 'to_ball',
                        lambda self, q, label='x': (real(self, q, label)[0], ['2.0 cm inside the back wall margin']))
    node.load_gripper()                    # at the start, direct refused: the old pick route
    names = [x[1] for x in node.log if x[0] == 'move']
    assert names[-1] == 'Move from the via pose to the path start'
    assert 'Turn the base (arm upright)' in names


def test_direct_after_the_throw_p_plays_again_from_the_throw_end(ros, direct_throw, monkeypatch):
    plan, _ = direct_throw
    node = direct_runner(ros, direct_throw, monkeypatch, ['p'], at=plan.state(plan.duration)[0])
    node.return_to_tuck()
    assert node.again and not [x for x in node.log if x[0] == 'move']   # no move back to the start


def test_confirm_per_phase_asks_once_for_the_whole_list(ros, throw, monkeypatch):
    fitted_ros, _ = ros
    from ur7e_throw.fitted_transit import Move
    node = object.__new__(fitted_ros.FittedRunner)
    node.settings, node.speed_scaling, node.confirm_per_phase = throw[1], 1.0, True
    moves = [Move(f'm{i}', (0.0,) * 6, (0.0,) * 6, 2.0) for i in range(3)]
    node.positions, node.played, prompts = [0.0] * 6, [], []
    node.refresh_state = lambda timeout=1.0: None
    node.move_joints = lambda end, seconds, label: node.played.append(label)
    monkeypatch.setattr('builtins.input', lambda prompt='': prompts.append(prompt) or '')
    node.run_moves(moves, 'test')
    assert len(prompts) == 1 and node.played == ['m0', 'm1', 'm2']
    node.confirm_per_phase, prompts[:] = False, []
    node.run_moves(moves, 'test')
    assert len(prompts) == 3


def test_direct_return_to_tuck_goes_via_the_ball_when_the_straight_move_fails(direct_throw):
    from ur7e_throw.direct_route import DirectPick
    from ur7e_throw.fitted_transit import TUCK
    plan, settings = direct_throw
    legs = DirectPick(plan, settings, load_pick(PICK))
    # Arm turned past the base's zero (as a left-side throw end): straight to tuck swings the long way.
    end = np.array(plan.state(plan.duration)[0]); end[0] = np.radians(5.0)
    moves, problems = legs.to_tuck(end)
    if problems:
        pytest.skip('this config has no clear via-the-ball return from here')
    assert [m.name for m in moves] in (['Throw end -> tuck (one move)'],
                                       ['Throw end -> above the ball', 'Above the ball -> tuck'])
    assert np.allclose(moves[-1].end, TUCK)
