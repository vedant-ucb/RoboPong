"""Play a throw through the Hand-E contact grasp.

The default plan is ``throw_2p5m_min_motion.yaml``: the least-motion swing from
``optimize_throw.py`` that lands about 2.5 m out along +x. A fitted-throw YAML (the candle path,
for example) still plays through the same grasp. The ball is pinched at
``grasp_center`` and leaves only when the pads lose contact. Air load is
applied at the centre every step.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SRC / 'ur7e_throw'))

from ball_aero import aero_wrench  # noqa: E402
from hande_model import (  # noqa: E402
    EFFORT_LIMITS, GRIP_TARGET_M, JOINTS, OPEN_TARGET_M, load_scene)
from ur7e_throw.fitted_retime import RetimedTrajectory  # noqa: E402
from ur7e_throw.fitted_trajectory import FittedTrajectory, forward, load_settings  # noqa: E402
from ur7e_throw.grip import speed_request_to_mm_s  # noqa: E402
from whip_throw import load_whip  # noqa: E402
from ur7e_throw.robot_limits import LimitedPlayback, playback  # noqa: E402

PACKAGE = SRC / 'ur7e_throw'
PROFILE = PACKAGE / 'data' / 'tossingbot_v4.json'
DEFAULT_CONFIG = PACKAGE / 'config' / 'throw_2p5m_min_motion.yaml'
# Rigid ball: the real Hand-E squeezes a flexing ball by 7 mm. More than 1 mm
# of interference on this rigid sphere kicks it out of the pads.
MAX_RIGID_SQUEEZE_M = 0.001
ARM_KP = 800.0
ARM_KV = 56.0
PAD_NAMES = ('left_pad', 'right_pad')


def _ids(model):
    arm_q = np.array([model.jnt_qposadr[model.joint(name).id] for name in JOINTS])
    arm_v = np.array([model.jnt_dofadr[model.joint(name).id] for name in JOINTS])
    jaws = {
        side: (
            model.jnt_qposadr[model.joint(f'{side}_jaw').id],
            model.actuator(f'{side}_jaw_servo').id,
        )
        for side in ('left', 'right')
    }
    return {
        'arm_q': arm_q,
        'arm_v': arm_v,
        'arm_ctrl': np.array([model.actuator(f'{name}_servo').id for name in JOINTS]),
        'jaws': jaws,
        'ball_q': model.jnt_qposadr[model.joint('ball_free').id],
        'ball_body': model.body('ping_pong_ball').id,
        'grasp_site': model.site('grasp_center').id,
        'hand_body': model.body('hande_base').id,
        'pads': {name: model.geom(name).id for name in (*PAD_NAMES, 'ball')},
    }


def place_ball(model, data, ids, grip=GRIP_TARGET_M):
    """Put a non-spinning ball on the grasp site, jaws already at the squeeze target."""
    mujoco.mj_forward(model, data)
    adr = ids['ball_q']
    data.qpos[adr:adr + 3] = data.site_xpos[ids['grasp_site']]
    data.qpos[adr + 3:adr + 7] = (1, 0, 0, 0)
    data.qvel[:] = 0
    for side in ('left', 'right'):
        qadr, ctrl = ids['jaws'][side]
        data.qpos[qadr] = grip
        data.ctrl[ctrl] = grip
    mujoco.mj_forward(model, data)


def arm_torque(model, data, ids, q_des, qd_des, mass, qdd_des=None, raw=False):
    q = data.qpos[ids['arm_q']]
    qd = data.qvel[ids['arm_v']]
    accel = ARM_KP * (q_des - q) + ARM_KV * (qd_des - qd)
    if qdd_des is not None:
        accel = accel + qdd_des
    block = mass[np.ix_(ids['arm_v'], ids['arm_v'])]
    torque = data.qfrc_bias[ids['arm_v']] + block @ accel
    clipped = np.clip(torque, -EFFORT_LIMITS, EFFORT_LIMITS)
    return (clipped, torque) if raw else clipped


def contact_state(model, data, ids):
    """Which pads touch the ball, and the contact point in the grasp frame."""
    pads = ids['pads']
    ball = pads['ball']
    origin = data.site_xpos[ids['grasp_site']]
    rotation = data.site_xmat[ids['grasp_site']].reshape(3, 3)
    touching = {}
    points = []
    normal_force = {}
    wrench = np.zeros(6)
    for index in range(data.ncon):
        contact = data.contact[index]
        pair = {int(contact.geom1), int(contact.geom2)}
        if ball not in pair:
            continue
        for name in PAD_NAMES:
            if pads[name] in pair:
                touching[name] = True
                local = rotation.T @ (contact.pos - origin)
                points.append(local)
                mujoco.mj_contactForce(model, data, index, wrench)
                normal_force[name] = float(wrench[0])
    return touching, points, normal_force


def body_velocity(model, data, body_id):
    velocity = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body_id, velocity, 0)
    return velocity[:3].copy(), velocity[3:].copy()


def apply_air(model, data, ids):
    data.qfrc_applied[:] = 0
    angular, linear = body_velocity(model, data, ids['ball_body'])
    force, torque = aero_wrench(linear, angular)
    point = data.xpos[ids['ball_body']]
    mujoco.mj_applyFT(model, data, force, torque, point, ids['ball_body'], data.qfrc_applied)
    return linear, angular, force


def step_hold(model, data, ids, q_des, mass):
    torque = arm_torque(model, data, ids, q_des, np.zeros(6), mass)
    data.ctrl[ids['arm_ctrl']] = torque
    apply_air(model, data, ids)
    mujoco.mj_step(model, data)


def viewer_paused(viewer):
    """True when the left-panel Pause button or the space bar has paused the GUI."""
    if viewer is None:
        return False
    get_sim = getattr(viewer, '_sim', None)
    sim = get_sim() if callable(get_sim) else None
    if sim is None:
        return False
    try:
        return not bool(sim.run)
    except (AttributeError, mujoco.UnexpectedError):
        return False


def mark_playback(viewer, paused):
    if viewer is None:
        return
    try:
        viewer.set_texts((
            mujoco.mjtFontScale.mjFONTSCALE_150,
            mujoco.mjtGridPos.mjGRID_BOTTOMRIGHT,
            'Paused' if paused else 'Playing',
            'Space or Pause',
        ))
    except (AttributeError, mujoco.UnexpectedError):
        pass


class _Pace:
    """Show the passive viewer and keep the sim clock near wall time."""

    def __init__(self, viewer, data):
        self.viewer = viewer
        self.data = data
        self.slow = 1.0
        self.wall = time.perf_counter()
        self.sim0 = float(data.time)
        self.steps = 0
        self._shown_pause = None

    def running(self):
        return self.viewer is None or self.viewer.is_running()

    def wait_if_paused(self):
        """Hold the frame while Pause is on. The wall clock does not run ahead."""
        while viewer_paused(self.viewer):
            if not self.running():
                return False
            self._show(True)
            self.wall = time.perf_counter() - (self.data.time - self.sim0) * self.slow
            self.viewer.sync()
            time.sleep(0.02)
        self._show(False)
        return self.running()

    def _show(self, paused):
        if paused == self._shown_pause:
            return
        self._shown_pause = paused
        mark_playback(self.viewer, paused)

    def tick(self):
        self.steps += 1
        if self.viewer is None or self.steps % 16:
            return self.running()
        ahead = (self.data.time - self.sim0) * self.slow - (time.perf_counter() - self.wall)
        if ahead > 0:
            time.sleep(ahead)
        self._show(False)
        self.viewer.sync()
        return self.viewer.is_running()


def settle_grasp(model, data, ids, q_des, seconds=0.4, pace=None, grip=GRIP_TARGET_M):
    """Hold the start pose and the squeeze. Returns slip, jaw mismatch, spin error."""
    place_ball(model, data, ids, grip)
    data.qpos[ids['arm_q']] = q_des
    data.ctrl[ids['arm_ctrl']] = 0
    mujoco.mj_forward(model, data)
    mass = np.zeros((model.nv, model.nv))
    slip = jaw_gap = spin_error = 0.0
    min_normal = None
    steps = int(seconds / model.opt.timestep)
    for _ in range(steps):
        if pace is not None and not pace.running():
            break
        if pace is not None and not pace.wait_if_paused():
            break
        mujoco.mj_fullM(model, data, mass)
        if pace is not None and pace.viewer is not None:
            with pace.viewer.lock():
                step_hold(model, data, ids, q_des, mass)
        else:
            step_hold(model, data, ids, q_des, mass)
        if pace is not None and not pace.tick():
            break
        left = data.qpos[ids['jaws']['left'][0]]
        right = data.qpos[ids['jaws']['right'][0]]
        jaw_gap = max(jaw_gap, abs(float(left - right)))
        touching, points, normal = contact_state(model, data, ids)
        if touching.keys() == set(PAD_NAMES):
            centre = data.xpos[ids['ball_body']]
            slip = max(slip, float(np.linalg.norm(centre - data.site_xpos[ids['grasp_site']])))
            ball_w, _ = body_velocity(model, data, ids['ball_body'])
            hand_w, _ = body_velocity(model, data, ids['hand_body'])
            spin_error = max(spin_error, float(np.linalg.norm(ball_w - hand_w)))
            if normal:
                low = min(normal.values())
                min_normal = low if min_normal is None else min(min_normal, low)
    return {
        'both_pads': touching.keys() == set(PAD_NAMES),
        'max_centre_slip_m': slip,
        'max_jaw_mismatch_m': jaw_gap,
        'max_spin_error_rad_s': spin_error,
        'min_normal_n': min_normal,
        'contact_points_grasp_m': [point.tolist() for point in points],
    }


def kill_relative_spin(model, data, ids, q_des, rate=20.0, seconds=0.2):
    """Spin the ball about the pinch axis and see if the pads take the moment."""
    settle_grasp(model, data, ids, q_des, seconds=0.2)
    pinch = data.site_xmat[ids['grasp_site']].reshape(3, 3)[:, 0]
    # MuJoCo 4 free-joint qvel is linear velocity, then angular velocity.
    adr = model.jnt_dofadr[model.joint('ball_free').id] + 3
    data.qvel[adr:adr + 3] = rate * pinch
    mujoco.mj_forward(model, data)
    ball_w, _ = body_velocity(model, data, ids['ball_body'])
    hand_w, _ = body_velocity(model, data, ids['hand_body'])
    errors = [float(np.dot(ball_w - hand_w, pinch))]
    mass = np.zeros((model.nv, model.nv))
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_fullM(model, data, mass)
        step_hold(model, data, ids, q_des, mass)
        ball_w, _ = body_velocity(model, data, ids['ball_body'])
        hand_w, _ = body_velocity(model, data, ids['hand_body'])
        errors.append(float(np.dot(ball_w - hand_w, pinch)))
    return {'pinch_spin_error_start': errors[0], 'pinch_spin_error_end': errors[-1]}


def _frame(viewer, camera=None):
    camera = camera or {}
    viewer.cam.lookat[:] = camera.get('lookat', (0.45, 0.13, 1.0))
    viewer.cam.distance = camera.get('distance', 2.4)
    viewer.cam.azimuth = camera.get('azimuth', 125)
    viewer.cam.elevation = camera.get('elevation', -18)
    viewer.sync()


SIM_BALL_MM = 40.0  # the contact sim's only object: the 40 mm ping-pong ball in hande_model.py


def grip_command(settings):
    gripper = settings.get('gripper') or {}
    width = float(gripper.get('ball_diameter_mm', SIM_BALL_MM))
    if abs(width - SIM_BALL_MM) > 1e-9:
        print(f'NOTE: the config grips a {width:g} mm object, but the contact sim only models the '
              f'{SIM_BALL_MM:g} mm ball. Simulating the {SIM_BALL_MM:g} mm ball: the arm motion and '
              'release timing are the same, the flight and landing are not those of your object.')
    diameter = SIM_BALL_MM / 1000.0
    squeeze = float(gripper.get('squeeze_mm', 1.0)) / 1000.0
    grip = (diameter - min(squeeze, MAX_RIGID_SQUEEZE_M * 2.0)) / 2.0
    gap_speed = speed_request_to_mm_s(int(gripper.get('speed', 255))) / 1000.0
    return grip, gap_speed / 2.0


def load_plan(config_path, as_planned=False, range_m=None, base_angle_deg=None):
    """Build either the 2.5 m whip or a fitted_throw plan from its YAML file.

    A whip is played as the real robot plays it (robot_limits: the flange speed cap slows the
    swing down), unless as_planned or the config says robot_limits: {enabled: false}.
    """
    raw = yaml.safe_load(Path(config_path).read_text())
    if isinstance(raw, dict) and ('release_velocity_rad_s' in raw or 'release' in raw):
        plan, settings = load_whip(config_path, range_m, base_angle_deg)
        if not as_planned:
            plan = playback(plan, settings)
        grip, jaw_speed = grip_command(settings)
        return plan, settings, grip, jaw_speed
    settings = load_settings(config_path)
    if settings.get('retime_table'):
        table = json.loads((PACKAGE / settings['retime_table']).read_text())
        plan = RetimedTrajectory(
            PROFILE, table, settings['tcp_offset_m'], settings['yaw_rad'],
            settings['start_frame'], settings['wrist_3_turns'], settings['opening_delay_seconds'])
    else:
        plan = FittedTrajectory(
            PROFILE, settings['duration_seconds'], settings['tcp_offset_m'], settings['yaw_rad'],
            settings['start_frame'], settings['wrist_3_turns'])
        plan.command_time = plan.release_time - settings['opening_delay_seconds']
    grip, jaw_speed = grip_command(settings)
    return plan, settings, grip, jaw_speed


def play(config_path=DEFAULT_CONFIG, flight_s=4.0, show=False, as_planned=False, cell=False,
         range_m=None, base_angle_deg=None, grasp_m=None):
    plan, settings, grip, jaw_speed = load_plan(config_path, as_planned, range_m, base_angle_deg)
    if cell:
        from cell_scene import load_cell_scene
        model, data = load_cell_scene(grasp_m)
    else:
        model, data = load_scene(grasp_m)
    ids = _ids(model)
    q0 = plan.state(0.0)[0]
    data.qpos[ids['arm_q']] = q0
    if not show:
        return _play_loaded(model, data, ids, plan, q0, flight_s, None, grip, jaw_speed, config_path)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        _frame(viewer, getattr(plan, 'camera', None) or settings.get('camera'))
        return _play_loaded(model, data, ids, plan, q0, flight_s, viewer, grip, jaw_speed, config_path)


def _play_loaded(model, data, ids, plan, q0, flight_s, viewer, grip, jaw_speed, config_path):
    pace = _Pace(viewer, data) if viewer is not None else None
    grasp = settle_grasp(model, data, ids, q0, seconds=0.3, pace=pace, grip=grip)
    mass = np.zeros((model.nv, model.nv))
    duration = float(plan.duration)
    release = float(plan.release_time)
    open_at = float(getattr(plan, 'command_time', release))
    jaw_command = grip
    tracking = 0.0
    separated_at = None
    samples = []
    saturated = False
    peak_torque = np.zeros(6)
    peak_speed = np.zeros(6)
    peak_hand_speed = 0.0
    lowest_body = (np.inf, '')
    arm_bodies = [model.body(name).id for name in (
        'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link',
        'hande_base', 'left_finger', 'right_finger')]
    slip = grasp['max_centre_slip_m']
    jaw_gap = grasp['max_jaw_mismatch_m']
    spin_error = grasp['max_spin_error_rad_s']
    total = duration + flight_s
    steps = int(total / model.opt.timestep)
    for step in range(steps):
        if pace is not None and not pace.running():
            break
        if pace is not None and not pace.wait_if_paused():
            break
        sim_t = step * model.opt.timestep
        if sim_t <= duration:
            q_des, qd_des, qdd_des = plan.state(sim_t)
        else:
            q_des, qd_des, qdd_des = plan.state(duration)[0], np.zeros(6), np.zeros(6)
        if sim_t >= open_at:
            jaw_command = min(OPEN_TARGET_M, jaw_command + jaw_speed * model.opt.timestep)
        for side in ('left', 'right'):
            data.ctrl[ids['jaws'][side][1]] = jaw_command
        mujoco.mj_fullM(model, data, mass)
        torque, required = arm_torque(model, data, ids, q_des, qd_des, mass, qdd_des, raw=True)
        saturated = saturated or bool(np.any(np.abs(required) > EFFORT_LIMITS))
        peak_torque = np.maximum(peak_torque, np.abs(required))
        peak_speed = np.maximum(peak_speed, np.abs(data.qvel[ids['arm_v']]))
        if separated_at is None:
            _, hand_v = body_velocity(model, data, ids['ball_body'])
            peak_hand_speed = max(peak_hand_speed, float(np.linalg.norm(hand_v)))
        for body in arm_bodies:
            if data.xpos[body][2] < lowest_body[0]:
                lowest_body = (float(data.xpos[body][2]), model.body(body).name)
        tracking = max(tracking, float(np.max(np.abs(data.qpos[ids['arm_q']] - q_des))))
        data.ctrl[ids['arm_ctrl']] = torque
        linear, angular, _ = apply_air(model, data, ids)
        if pace is not None and pace.viewer is not None:
            with pace.viewer.lock():
                mujoco.mj_step(model, data)
        else:
            mujoco.mj_step(model, data)
        if pace is not None and not pace.tick():
            break
        left = float(data.qpos[ids['jaws']['left'][0]])
        right = float(data.qpos[ids['jaws']['right'][0]])
        jaw_gap = max(jaw_gap, abs(left - right))
        touching, _, _ = contact_state(model, data, ids)
        held = touching.keys() == set(PAD_NAMES)
        if held and sim_t < open_at:
            centre = data.xpos[ids['ball_body']]
            slip = max(slip, float(np.linalg.norm(centre - data.site_xpos[ids['grasp_site']])))
            hand_w, _ = body_velocity(model, data, ids['hand_body'])
            spin_error = max(spin_error, float(np.linalg.norm(angular - hand_w)))
        if separated_at is None and sim_t >= open_at and not touching:
            separated_at = sim_t
            samples.append(_sample(sim_t, data, ids, linear, angular, 'separation'))
        if step % 50 == 0:
            samples.append(_sample(sim_t, data, ids, linear, angular, 'trace'))
        if separated_at is not None and data.xpos[ids['ball_body']][2] <= 0.02 and linear[2] < 0:
            samples.append(_sample(sim_t, data, ids, linear, angular, 'landing'))
            break
    if viewer is not None and viewer.is_running():
        print('Throw finished. Close the MuJoCo window to exit.')
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.05)
    q_rel, qd_rel, _ = plan.state(release)
    nominal, jac, _, _ = forward(q_rel, plan.tcp)
    nominal_v = jac[:3] @ qd_rel
    landing = next((row for row in reversed(samples) if row['event'] == 'landing'), None)
    separation = next((row for row in samples if row['event'] == 'separation'), None)
    report = {
        'trajectory': Path(config_path).name,
        'duration_s': duration,
        'nominal_release_s': release,
        'open_command_s': open_at,
        'opening_delay_s': release - open_at,
        'grip_per_finger_m': grip,
        'jaw_speed_m_s': jaw_speed,
        'max_tracking_error_rad': tracking,
        'grasp_settle': grasp,
        'held_until_open_command': grasp['both_pads'],
        'max_centre_slip_m': slip,
        'max_jaw_mismatch_m': jaw_gap,
        'max_spin_error_while_held_rad_s': spin_error,
        'effort_saturated': saturated,
        'peak_joint_torque_nm': peak_torque.tolist(),
        'torque_fraction_of_limit': (peak_torque / EFFORT_LIMITS).tolist(),
        'peak_joint_speed_rad_s': peak_speed.tolist(),
        'peak_held_ball_speed_m_s': peak_hand_speed,
        'lowest_arm_point': {'z_m': lowest_body[0], 'body': lowest_body[1]},
        'separation': separation,
        'landing': landing,
        'nominal_proxy_release': {
            'position_m': nominal.tolist(),
            'velocity_m_s': nominal_v.tolist(),
            'note': 'tcp 0.20 m proxy from the video fit, not the Hand-E grasp site',
        },
        'trace_samples': len(samples),
        'robot_playback': plan.summary() if isinstance(plan, LimitedPlayback) else None,
    }
    return report, samples


def _sample(time, data, ids, linear, angular, event):
    return {
        'event': event,
        'time_s': time,
        'ball_position_m': data.xpos[ids['ball_body']].tolist(),
        'ball_velocity_m_s': linear.tolist(),
        'ball_spin_rad_s': angular.tolist(),
        'speed_m_s': float(np.linalg.norm(linear)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--headless', action='store_true', help='Run the throw without opening a window')
    parser.add_argument('--as-planned', action='store_true',
                        help='Play the swing at its planned speed, ignoring robot_limits (the real robot '
                             'slows any swing whose flange would pass the measured cap)')
    parser.add_argument('--cell', action='store_true',
                        help='Play inside the lab cell (pedestal, cabinet, side walls and table)')
    parser.add_argument('--range', type=float, metavar='M', dest='range_m',
                        help='Landing distance for a config with a throw_ranges: table')
    parser.add_argument('--base-angle', type=float, metavar='DEG', dest='base_angle',
                        help='Turn the whole throw about the base axis (degrees, counter-clockwise from above)')
    parser.add_argument('--grasp-at', type=float, metavar='M',
                        help='Where the gripper really holds the ball, from the flange (stock Hand-E: 0.1425). '
                             'The joint motion stays as planned with tcp_offset_m.')
    args = parser.parse_args()
    report, _ = play(config_path=args.config, show=not args.headless, as_planned=args.as_planned,
                     cell=args.cell, range_m=args.range_m, base_angle_deg=args.base_angle, grasp_m=args.grasp_at)
    robot = report.get('robot_playback')
    if robot:
        print(f"robot_limits: flange capped at {robot['tool_speed_limit_m_s']:.2f} m/s; "
              + (f"the robot slows this swing to {robot['min_speed_scaling']*100:.0f} % "
                 f"({robot['real_duration_s']:.2f} s instead of {robot['planned_duration_s']:.2f} s)"
                 if robot['limited'] else 'the swing fits under it')
              + '. --as-planned plays it unlimited.')
    elif args.as_planned:
        print('Played as planned (--as-planned): the real robot may be slower, see robot_limits.')
    out = ROOT / 'outputs' / (args.config.stem + (f'_range_{args.range_m:g}m' if args.range_m is not None else '')
                              + (f'_base_{args.base_angle:g}deg' if args.base_angle is not None else '')
                              + (f'_grasp_{args.grasp_at:g}m' if args.grasp_at is not None else '')) / 'report.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    separation = report['separation'] or {}
    landing = report['landing'] or {}
    print(f"grasp slip {report['max_centre_slip_m'] * 1000:.2f} mm, "
          f"jaw mismatch {report['max_jaw_mismatch_m'] * 1000:.3f} mm, "
          f"spin error {report['max_spin_error_while_held_rad_s']:.3f} rad/s")
    print(f"open at {report['open_command_s']:.3f} s, "
          f"separation at {separation.get('time_s', float('nan')):.3f} s, "
          f"release speed {separation.get('speed_m_s', float('nan')):.3f} m/s")
    if landing:
        print(f"landing {['%.3f' % v for v in landing['ball_position_m']]} m")
    print(out)


if __name__ == '__main__':
    main()
