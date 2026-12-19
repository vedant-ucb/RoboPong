from pathlib import Path

import numpy as np
import pytest

from ur7e_throw.fitted_trajectory import ConfigError, FittedTrajectory, load_settings
from ur7e_throw.fitted_transit import TUCK, approach_moves, clearances, require_near_tuck, return_moves, transit_report

ROOT = Path(__file__).resolve().parents[1]


def setup():
    s = load_settings(ROOT/'config/fitted_throw_candle.yaml')
    plan = FittedTrajectory(ROOT/'data/tossingbot_v4.json', s['duration_seconds'], s['tcp_offset_m'],
                            s['yaw_rad'], s['start_frame'], s['wrist_3_turns'])
    return s, plan


def test_route_only_turns_base_and_wrists_while_upright():
    s, plan = setup()
    moves = approach_moves(plan.q[0], s['transit'])
    assert [m.name for m in moves] == ['Raise the arm to upright', 'Turn the base (arm upright)',
                                       'Turn the wrists (arm upright)', 'Lower to the path start']
    for move in moves[1:3]:
        np.testing.assert_allclose(move.start[1:4], (-np.pi/2, 0, -np.pi/2))
    np.testing.assert_allclose(moves[-1].end, plan.q[0])
    assert abs(moves[1].end[0]-moves[1].start[0]) < 1.6               # short base turn
    assert abs(plan.q[0][5]-TUCK[5]) < .01                             # no wrist_3 turn


def test_whole_run_passes_and_return_ends_at_tuck():
    s, plan = setup()
    report = transit_report(plan, s)
    assert all(min(m['wall'], m['floor'], m['self']) >= 0 for m in report)
    np.testing.assert_allclose(return_moves(plan.q[-1], s['transit'])[-1].end, TUCK)


def test_old_long_way_backswing_pose_is_rejected_by_the_wall():
    s, _ = setup()
    old_stop = np.array([4.71528435, -0.82115890, -0.61752731, 0.78426330, 1.60245228, -3.14848644])
    assert clearances(old_stop, s)['wall'] < 0


def test_route_refuses_to_start_away_from_tuck():
    s, _ = setup()
    require_near_tuck(TUCK+.02, s['transit'])
    with pytest.raises(ConfigError, match='tuck'):
        require_near_tuck(TUCK+np.array([0, 0, .3, 0, 0, 0]), s['transit'])


def test_direct_move_from_the_path_end_goes_to_the_start():
    from ur7e_throw.fitted_transit import direct_move_to_start
    s, plan = setup()
    move = direct_move_to_start(plan.state(plan.duration)[0], plan.q[0], s)
    assert move is not None
    np.testing.assert_allclose(move.end, plan.q[0])


def test_direct_move_is_not_offered_from_tuck_or_another_wrist_pose():
    from ur7e_throw.fitted_transit import direct_move_to_start
    s, plan = setup()
    assert direct_move_to_start(TUCK, plan.q[0], s) is None
    flipped = plan.q[0].copy()
    flipped[4] += .5
    assert direct_move_to_start(flipped, plan.q[0], s) is None


def test_direct_move_is_refused_if_it_breaks_a_limit():
    from ur7e_throw.fitted_transit import direct_move_to_start
    s, plan = setup()
    s = dict(s, transit=dict(s['transit'], back_wall_distance_m=.05))
    with pytest.raises(ConfigError, match='back wall'):
        direct_move_to_start(plan.state(plan.duration)[0], plan.q[0], s)


@pytest.mark.parametrize('tag, seconds', [('4s', 4.0), ('3p5s', 3.5), ('3s', 3.0)])
def test_faster_versions_keep_the_same_path_and_pass_every_check(tag, seconds):
    from ur7e_throw.fitted_trajectory import execution_fingerprint, validate
    base, slow = setup()
    s = load_settings(ROOT/f'config/fitted_throw_candle_{tag}.yaml')
    plan = FittedTrajectory(ROOT/'data/tossingbot_v4.json', s['duration_seconds'], s['tcp_offset_m'],
                            s['yaw_rad'], s['start_frame'], s['wrist_3_turns'])
    assert plan.duration == seconds
    np.testing.assert_allclose(plan.q, slow.q)
    validate(plan, s)
    transit_report(plan, s)


def test_via_pose_keeps_the_candle_route_then_moves_to_the_path_start():
    from ur7e_throw.fitted_transit import parse_transit
    s, plan = setup()
    candle = approach_moves(plan.q[0], s['transit'])
    other_start = np.array(plan.q[0]) + np.array([-.05, .4, -.05, .4, 0, 0])
    via = dict(s['transit'], via_pose_rad=tuple(plan.q[0]))
    moves = approach_moves(other_start, via)
    assert [m.name for m in moves[:4]] == [m.name for m in candle[:3]] + ['Lower to the via pose']
    for a, b in zip(moves[:4], candle):
        np.testing.assert_allclose(a.end, b.end)                       # same route as without the via
    assert moves[-1].name == 'Move from the via pose to the path start'
    np.testing.assert_allclose(moves[-1].start, plan.q[0])
    np.testing.assert_allclose(moves[-1].end, other_start)
    with pytest.raises(ConfigError, match='six joint positions'):
        parse_transit({'via_pose_rad': [0, 1]})
