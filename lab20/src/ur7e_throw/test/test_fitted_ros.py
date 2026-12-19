"""Message and feedback contracts without requiring a ROS installation."""
import importlib
import sys
from types import ModuleType, SimpleNamespace as NS
from pathlib import Path

import numpy as np
import pytest
from ur7e_throw.fitted_trajectory import FittedTrajectory, JOINT_NAMES


@pytest.fixture
def adapter(monkeypatch):
    modules={name:ModuleType(name) for name in ['rclpy','rclpy.node','rclpy.action','rclpy.qos','sensor_msgs','sensor_msgs.msg','trajectory_msgs','trajectory_msgs.msg','control_msgs','control_msgs.action']}
    modules['rclpy.node'].Node=object
    modules['rclpy.action'].ActionClient=object
    modules['rclpy.qos'].QoSProfile=object
    modules['rclpy.qos'].DurabilityPolicy=NS(TRANSIENT_LOCAL=1)
    modules['sensor_msgs.msg'].JointState=object
    class Point:
        def __init__(self):self.time_from_start=NS(sec=0,nanosec=0)
    class Trajectory:
        def __init__(self):self.points=[]
    modules['trajectory_msgs.msg'].JointTrajectory=Trajectory
    modules['trajectory_msgs.msg'].JointTrajectoryPoint=Point
    modules['control_msgs.action'].FollowJointTrajectory=object
    for k,v in modules.items():monkeypatch.setitem(sys.modules,k,v)
    sys.modules.pop('ur7e_throw.fitted_ros',None)
    mod=importlib.import_module('ur7e_throw.fitted_ros')
    yield mod
    sys.modules.pop('ur7e_throw.fitted_ros',None)


def test_ros_message_carries_exact_pva(adapter):
    plan=FittedTrajectory(Path(__file__).resolve().parents[1]/'data/tossingbot_v4.json')
    msg=adapter.make_trajectory(plan)
    assert msg.joint_names==JOINT_NAMES
    assert len(msg.points)==25
    ts=[]
    for p in msg.points:
        t=p.time_from_start.sec+p.time_from_start.nanosec*1e-9
        ts.append(t)
        for expected,actual in zip(plan.state(t-.1),[p.positions,p.velocities,p.accelerations]):
            np.testing.assert_allclose(expected,actual,atol=1e-8)
    assert ts[0]==pytest.approx(.1) and ts[-1]==pytest.approx(13.9)
    assert all(b>a for a,b in zip(ts,ts[1:]))


def test_generated_swing_is_sent_as_a_dense_table(adapter):
    from ur7e_throw.whip import load_whip
    plan, _ = load_whip(Path(__file__).resolve().parents[1]/'config/throw_2p5m.yaml')
    msg = adapter.make_trajectory(plan)
    assert len(msg.points) == len(plan.sample_times())
    for point in msg.points:
        t = point.time_from_start.sec + point.time_from_start.nanosec * 1e-9 - 0.1
        q, qd, qdd = plan.state(t)
        np.testing.assert_allclose(point.positions, q, atol=1e-8)
        np.testing.assert_allclose(point.velocities, qd, atol=1e-8)
        np.testing.assert_allclose(point.accelerations, qdd, atol=1e-8)


def test_state_order_and_invalid_state_does_not_refresh(adapter):
    node=object.__new__(adapter.FittedRunner)
    node.state_at=None
    node.on_state(NS(name=JOINT_NAMES[::-1],position=list(range(6)),velocity=[0]*6))
    assert node.positions==list(range(6))[::-1]
    before=node.state_at
    node.on_state(NS(name=JOINT_NAMES,position=[0]*6,velocity=[]))
    assert node.state_at==before
    assert adapter.FittedRunner.ordered(['x']*6,[0]*6) is None


def test_feedback_latches_phase_diagnostic_once_and_flags_error(adapter):
    node=object.__new__(adapter.FittedRunner)
    node.settings={'tracking_tolerance_rad':.15}
    node.plan=NS(release_time=1.)
    node.phase=None;node.marker_logged=False;node.fault=None
    events=[];node.get_logger=lambda:NS(info=events.append)
    def feedback(t,error):
        return NS(feedback=NS(joint_names=JOINT_NAMES,error=NS(positions=error),desired=NS(time_from_start=NS(sec=0,nanosec=round(t*1e9)))))
    node.on_feedback(feedback(1.2,[0]*6))
    node.on_feedback(feedback(1.3,[0]*6))
    assert len(events)==1 and node.marker_logged
    node.on_feedback(feedback(1.4,[.2]*6))
    assert 'Tracking error' in node.fault
    node.on_feedback(feedback(.5,[0]*6))
    assert 'backwards' in node.fault


def test_approach_uses_the_direct_move_near_the_start(adapter):
    from ur7e_throw.fitted_trajectory import load_settings
    root = Path(__file__).resolve().parents[1]
    s = load_settings(root/'config/fitted_throw_candle.yaml')
    plan = FittedTrajectory(root/'data/tossingbot_v4.json', s['duration_seconds'], s['tcp_offset_m'],
                            s['yaw_rad'], s['start_frame'], s['wrist_3_turns'])
    node = object.__new__(adapter.FittedRunner)
    node.plan, node.settings = plan, s
    node.positions = list(plan.state(plan.duration)[0])
    node.refresh_state = lambda: None
    calls = []
    node.run_moves = lambda moves, title: calls.append(([m.name for m in moves], title))
    adapter.rclpy.ok = lambda: False
    node.approach()
    assert calls == [(['Move to the path start'], 'Arm is near the path start: moving straight there')]


class FakeGripper:
    def __init__(self, accepted=True): self.accepted, self.calls = accepted, []
    def open(self, gc, wait=True): self.calls.append(('open', wait))
    def move(self, count, speed, force): self.calls.append(('move', count))
    def grip_ball(self, gc): self.calls.append(('grip',)); return self.accepted, 38.0, 'test'


def grip_node(adapter, gripper, no_ball=False):
    from ur7e_throw.fitted_trajectory import load_settings
    root = Path(__file__).resolve().parents[1]
    s = load_settings(root/'config/fitted_throw_candle.yaml')
    node = object.__new__(adapter.FittedRunner)
    node.settings, node.gripper, node.no_ball, node.released = s, gripper, no_ball, False
    node.get_logger = lambda: NS(info=lambda *a: None, error=lambda *a: None, warning=lambda *a: None)
    return node


def test_ball_is_gripped_and_a_bad_grip_stops_the_run(adapter, monkeypatch):
    import builtins
    from ur7e_throw.fitted_trajectory import ConfigError
    monkeypatch.setattr(builtins, 'input', lambda *a: '')
    good = FakeGripper()
    grip_node(adapter, good).load_gripper()
    assert good.calls == [('open', True), ('grip',)]
    with pytest.raises(ConfigError, match='Grip rejected'):
        grip_node(adapter, FakeGripper(False)).load_gripper()


def test_no_ball_closes_the_jaws_without_a_ball_check(adapter, monkeypatch):
    import builtins
    monkeypatch.setattr(builtins, 'input', lambda *a: '')
    g = FakeGripper()
    grip_node(adapter, g, no_ball=True).load_gripper()
    assert [c[0] for c in g.calls] == ['open', 'move']


def test_release_sends_a_non_blocking_open(adapter):
    g = FakeGripper()
    node = grip_node(adapter, g)
    node.release_jaws()
    assert g.calls == [('open', False)] and node.released


def fast_plan():
    import json
    from ur7e_throw.fitted_retime import RetimedTrajectory
    from ur7e_throw.fitted_trajectory import load_settings
    root = Path(__file__).resolve().parents[1]
    s = load_settings(root/'config/fitted_throw_candle_fast.yaml')
    table = json.loads((root/s['retime_table']).read_text())
    return s, RetimedTrajectory(root/'data/tossingbot_v4.json', table, s['tcp_offset_m'], s['yaw_rad'], s['start_frame'], s['wrist_3_turns'], s['opening_delay_seconds'])


def test_position_trigger_opens_once_at_the_release_point(adapter):
    s, plan = fast_plan()
    gripper = FakeGripper()
    node = grip_node(adapter, gripper)
    node.plan, node.marker_logged = plan, False
    node.arm_release_trigger()
    fired = []
    for t in np.arange(0, plan.duration, .002):
        q, qd, _ = plan.state(float(t))
        before = len(gripper.calls)
        node.on_state(NS(name=list(JOINT_NAMES), position=q.tolist(), velocity=qd.tolist()))
        if len(gripper.calls) > before:
            fired.append(float(t))
    assert len(fired) == 1 and abs(fired[0]-plan.command_time) < .012
    assert abs(plan.release_time-plan.command_time-.07) < 1e-9


def test_fast_timing_keeps_the_candle_path_inside_the_limits():
    from ur7e_throw.fitted_trajectory import execution_fingerprint, validate
    from ur7e_throw.fitted_transit import transit_report
    s, plan = fast_plan()
    candle = FittedTrajectory(Path(__file__).resolve().parents[1]/'data/tossingbot_v4.json', 9.0, s['tcp_offset_m'], s['yaw_rad'], s['start_frame'], s['wrist_3_turns'])
    for fraction in (0, .25, .5, .75, 1):
        u = fraction*plan.geometry.segments
        np.testing.assert_allclose(plan.geometry.state(u)[0], candle.state(u*candle.dt)[0], atol=1e-9)
    checks = validate(plan, s)
    assert max(checks['peak_speed_rad_s']) <= 2.9 and max(checks['peak_acceleration_rad_s2']) <= 14.0
    transit_report(plan, s)


def test_speed_returns_to_20_percent_before_the_return_to_tuck(adapter):
    node = object.__new__(adapter.FittedRunner)
    calls = []
    node.set_speed_slider = lambda fraction: calls.append(('speed', fraction))
    node.return_to_tuck = lambda: calls.append(('tuck',))
    node.finish_path()
    node.reset_speed_slider()
    assert calls == [('speed', .20), ('tuck',)]


def test_failed_speed_reset_warns_without_hiding_the_run_result(adapter, capsys):
    node = object.__new__(adapter.FittedRunner)
    def refuse(fraction):
        raise RuntimeError('service unavailable')
    node.set_speed_slider = refuse
    assert node.reset_speed_slider() is False
    assert 'speed_slider_fraction: 0.2' in capsys.readouterr().out


def test_speed_is_reset_when_a_run_stops_early(adapter, monkeypatch):
    calls = []
    class Runner:
        def __init__(self, *a): pass
        def execute(self): raise KeyboardInterrupt
        def reset_speed_slider(self): calls.append('reset')
        def destroy_node(self): calls.append('destroy')
    monkeypatch.setattr(adapter, 'FittedRunner', Runner)
    adapter.rclpy.init = lambda: None
    adapter.rclpy.shutdown = lambda: calls.append('shutdown')
    with pytest.raises(SystemExit):
        adapter.run(None, {}, execute=True)
    assert calls == ['reset', 'destroy', 'shutdown']


def test_return_to_tuck_uses_the_transit_speed_then_the_run_resets_to_20_percent(adapter):
    node = object.__new__(adapter.FittedRunner)
    calls = []
    node.set_speed_slider = lambda fraction: calls.append(('speed', fraction))
    node.return_to_tuck = lambda: calls.append(('tuck',))
    node.transit_speed, node.slider_now = .50, .30          # the swing ran at 30%
    node.finish_path()
    node.reset_speed_slider()                               # what run() does at the end
    assert calls == [('speed', .50), ('tuck',), ('speed', .20)]


def test_route_runs_at_transit_speed_and_swing_at_speed(adapter):
    node = object.__new__(adapter.FittedRunner)
    calls = []
    node.set_speed_slider = lambda fraction: calls.append(fraction)
    node.requested_speed, node.transit_speed = .30, .60
    node.use_speed(node.transit_speed)   # before the approach
    node.use_speed(node.requested_speed) # before the swing
    node.use_speed(node.requested_speed) # already set: no second service call
    node.use_speed(None)                 # no flag given: slider left alone
    assert calls == [.60, .30]


def test_transit_speed_needs_execute_and_a_valid_percentage(capsys):
    from ur7e_throw.fitted_throw import main
    for argv in (['--transit-speed', '20'], ['--execute', '--no-ball', '--transit-speed', '0']):
        with pytest.raises(SystemExit) as exc:
            main(argv)
        assert exc.value.code == 2
    assert '--transit-speed' in capsys.readouterr().err


def _v3_runner(adapter, monkeypatch, answers):
    from ur7e_throw.whip import load_whip
    plan, settings = load_whip(Path(__file__).resolve().parents[1]/'config/Nov20/throw_2p5m_from_candle_start_v3.yaml')
    node = object.__new__(adapter.FittedRunner)
    node.plan, node.settings, node.moves = plan, settings, []
    node.refresh_state = lambda timeout=1.0: None
    node.run_moves = lambda moves, title: node.moves.extend(m.name for m in moves)
    replies = iter(answers)
    monkeypatch.setattr('builtins.input', lambda prompt='': next(replies))
    return node, plan


def test_after_the_throw_enter_moves_back_to_the_start_pose(adapter, monkeypatch):
    node, plan = _v3_runner(adapter, monkeypatch, [''])
    node.return_to_tuck()
    assert node.moves == ['Move back to the path start']


def test_after_the_throw_t_still_returns_to_tuck(adapter, monkeypatch):
    node, plan = _v3_runner(adapter, monkeypatch, ['t'])
    node.return_to_tuck()
    assert node.moves[-1] == 'Lower to tuck' and 'Move back to the path start' not in node.moves


def test_a_new_run_from_the_last_throws_end_pose_moves_back_to_the_start(adapter, monkeypatch):
    node, plan = _v3_runner(adapter, monkeypatch, [])
    monkeypatch.setattr(adapter.rclpy, 'ok', lambda: False, raising=False)
    node.positions = list(plan.state(plan.duration)[0])
    node.approach()
    assert node.moves == ['Move back to the path start']
