"""Send the trained policy through the existing pick-and-throw loop.

This file is the only robot hook for the policy. fitted_throw, pick_throw, and the
trajectory configs are unchanged. The pick, the route from tuck, and the return to the
start are the hardcoded moves. The swing is the policy.

    tuck -> this target's start pose -> pick the ball -> back to that start -> policy throw
    then p: type the next distance and angle, move to that start, pick, and throw again

Distance is how far the target is from the base, in metres. Angle is degrees from +x
(positive toward +y). The forward coordinate is distance * cos(angle).

From src/ur7e_sim, after sourcing ROS:

    PYTHONPATH=../ur7e_throw .venv/bin/python -m rl.robot --distance 1.25 --angle 5 --show
    PYTHONPATH=../ur7e_throw .venv/bin/python -m rl.robot --distance 1.25 --angle 5 --pick
    PYTHONPATH=../ur7e_throw .venv/bin/python -m rl.robot --distance 1.25 --angle 5 --pick --execute --no-ball --speed 100 --transit-speed 20

Aim at a point instead of a bin (base_link, m), or at the ArUco tag lab21 publishes
(scripts/perception.sh, handoff mode). rl/aim_target.py turns the point into the bin:

    PYTHONPATH=../ur7e_throw .venv/bin/python -m rl.robot --target 1.20 0.05 -0.88 --show
    PYTHONPATH=../ur7e_throw .venv/bin/python -m rl.robot --aruco --pick --execute --no-ball --speed 100 --transit-speed 20

Without --execute nothing is sent to the robot. --speed 100 is the throw the policy was
trained on. A lower slider plays the same shape more slowly, so the ball lands short.
"""
import argparse
import math
from pathlib import Path

import numpy as np

from rl import mdp, nominal as nom
from rl.train import Policy
from rl.watch import _cup, commanded_state

PACKAGE = Path(__file__).resolve().parents[2] / 'ur7e_throw'
DEFAULT_CONFIG = PACKAGE / 'config' / 'Nov24' / 'throw_range_v6_0p8_to_1p7m.yaml'
DEFAULT_PICK = PACKAGE / 'config' / 'Nov24' / 'ball_pick.yaml'
DEFAULT_POLICY = Path(__file__).resolve().parents[1] / 'outputs' / 'rl' / 'policy.npz'
JOINTS = ('pan', 'lift', 'elbow', 'wrist 1', 'wrist 2', 'wrist 3')


class PolicyPlan:
    """The policy command with the methods the existing runner already calls."""

    dense_samples = True
    position_release = False

    def __init__(self, swing, branch_pan):
        whip = swing['plan']
        self.swing = swing
        # The simulator stores shoulder pan near 0. The lab keeps the same angle near +2*pi
        # so the cable is not unwound. Shift the whole swing onto that branch.
        self.pan_offset = round((float(branch_pan) - float(swing['plane_pan'])) / (2.0 * math.pi)) * 2.0 * math.pi
        # Bins left of 0 deg put that branch past +2*pi, outside shoulder_pan's range. Go one turn
        # back instead, as the family configs do; the checked route then turns the base the long way.
        # branch_turn records that turn so policy_plan() can move the route's via pose with it.
        pan = float(swing['plane_pan']) + self.pan_offset
        self.branch_turn = 0.0
        if pan > 2.0 * math.pi:
            self.branch_turn = -2.0 * math.pi
        elif pan < -2.0 * math.pi:
            self.branch_turn = 2.0 * math.pi
        self.pan_offset += self.branch_turn
        self.duration = float(whip.duration)
        self.command_time = float(whip.command_time)
        self.release_time = float(whip.release_time)
        self.path_release_time = float(whip.path_release_time)
        self.release_offset = float(whip.release_offset)
        self.tcp = float(whip.tcp)
        self.yaw = 0.0
        self.sample_period = 0.008
        self.profile_sha256 = 'rl-policy'
        self.start_frame = whip.start_frame
        self.wrist_3_turns = whip.wrist_3_turns
        self.q_release = self.state(self.release_time)[0]
        self.qd_release = self.state(self.release_time)[1]

    @property
    def q(self):
        return np.array([self.state(0.0)[0]])

    def state(self, t):
        q, qd, qdd = commanded_state(self.swing, float(t))
        q = np.array(q, dtype=float, copy=True)
        q[0] += self.pan_offset
        return q, qd, qdd

    def sample_times(self, period=None):
        period = self.sample_period if period is None else float(period)
        grid = np.arange(0.0, self.duration, period)
        extra = (0.0, self.command_time, self.release_time, self.duration)
        return np.unique(np.round(np.concatenate([grid, extra]), 6))

    def extrema(self):
        times = self.sample_times(0.01)
        q = np.array([self.state(t)[0] for t in times])
        qd = np.array([self.state(t)[1] for t in times])
        qdd = np.array([self.state(t)[2] for t in times])
        jerk = np.max(np.abs(np.diff(qdd, axis=0)), axis=0) / 0.01
        peaks = np.vstack([np.max(np.abs(qd), axis=0), np.max(np.abs(qdd), axis=0), jerk])
        return q.min(axis=0), q.max(axis=0), peaks

    def ball_velocity(self, t):
        from ur7e_throw.fitted_trajectory import forward
        q, qd, _ = self.state(t)
        _, jac, _, _ = forward(q, self.tcp)
        return jac[:3] @ qd


# Real-robot aim correction (degrees, added to every target angle; positive turns toward +y).
# Off by default: on 2026-12-09 the tag 3 cup throw went in without it, so the ~2 deg toward -y
# seen in other throws (tag 3 aimed at the bare tag, tag 7 at 1.23 m) is not yet a confirmed
# constant. Pass --angle-correction DEG to try one.
REAL_ANGLE_CORRECTION_DEG = 0.0


def _load_policy(path):
    nom.init_worker()
    if not path.is_file():
        raise SystemExit(f'No saved policy at {path}. Train with python -m rl.train first.')
    weights = np.load(path)
    policy = Policy(np.random.default_rng(0))
    policy.w1, policy.b1 = weights['w1'], weights['b1']
    policy.w2, policy.b2 = weights['w2'], weights['b2']
    policy.log_std = weights['log_std']
    family = bool(np.all(policy.w2 == 0.0) and np.all(policy.b2 == 0.0))
    return policy, family


def _check_target(distance, angle_deg):
    """Only the distance is limited. Any base angle works: the policy's planar swing is turned
    to it (nominal.policy_theta). The route checks still refuse directions that are unsafe."""
    from ur7e_throw.fitted_trajectory import ConfigError
    del angle_deg
    if not nom.DISTANCE_MIN_M <= distance <= nom.DISTANCE_MAX_M:
        raise ConfigError(
            f'distance {distance:.3f} m is outside the trained range '
            f'{nom.DISTANCE_MIN_M:.2f} to {nom.DISTANCE_MAX_M:.2f} m')


def build(distance, angle_deg, policy_path, z_m=None):
    """The mean policy action for this target, as the simulator's swing dict.

    z_m: bin height above the sim floor, for a height policy (rl.train --height). None = floor.
    """
    from ur7e_throw.fitted_trajectory import ConfigError
    _check_target(distance, angle_deg)
    policy, family = _load_policy(policy_path)
    cup = _cup(distance, angle_deg, z_m)
    action, _ = policy.mean(cup)
    swing, error = mdp.commanded_swing(cup, action, None)
    if swing is None:
        raise ConfigError(error)
    return swing, cup, np.asarray(action, dtype=float), family


def policy_plan(swing, settings):
    """(PolicyPlan, settings) for this swing. If the swing had to go one base turn back to stay
    inside shoulder_pan's limits, the route's via pose turns with it (as whip's base-angle turn does)."""
    via = (settings.get('transit') or {}).get('via_pose_rad')
    plan = PolicyPlan(swing, float(via[0]) if via is not None else 2.0 * math.pi)
    if plan.branch_turn and via is not None:
        settings = dict(settings)
        settings['transit'] = {**settings['transit'], 'via_pose_rad': (via[0] + plan.branch_turn, *via[1:])}
    return plan, settings


def _settings(config_path):
    """Gripper, transit, and limits from the lab config. The motion comes from the policy."""
    from ur7e_throw.whip import load_whip
    _, settings = load_whip(config_path)
    return settings


def _degrees(q):
    return '  '.join(f'{name} {math.degrees(value):+.1f}' for name, value in zip(JOINTS, q))


def _report(plan, settings, cup, action, family):
    from ur7e_throw.fitted_trajectory import validate
    from ur7e_throw.fitted_transit import rest_pose_radii, transit_report
    from ur7e_throw.robot_limits import peak_tool_speed

    checks = validate(plan, settings)
    start = plan.state(0.0)[0]
    release = plan.ball_velocity(plan.release_time)
    speed = float(np.linalg.norm(release))
    elevation = math.degrees(math.atan2(release[2], math.hypot(release[0], release[1])))
    flange = peak_tool_speed(plan, 0.0, step=0.02)
    cap = (settings.get('robot_limits') or {}).get('tool_speed_m_s', 1.35)
    print('RL policy throw. ' + ('Saved weights are zero, so this is the family swing.'
                                 if family else 'Jerk residual on lift, elbow, and wrist 1.'))
    print(f"target  distance {cup['distance_m']:.3f} m at {math.degrees(cup['theta_rad']):+.1f} deg  "
          f"x {cup['xy_m'][0]:.3f} m  y {cup['xy_m'][1]:.3f} m")
    shown = math.degrees(nom.policy_theta(cup['theta_rad']))
    if abs(shown - math.degrees(cup['theta_rad'])) > 1e-6:
        print(f"        base angle outside the trained {math.degrees(nom.THETA_MIN_RAD):+.0f}..{math.degrees(nom.THETA_MAX_RAD):+.0f} deg band: "
              f"the swing learned at {shown:+.1f} deg, turned to {math.degrees(cup['theta_rad']):+.1f} deg")
    print(f"swing   {plan.duration:.3f} s, jaws open at {plan.command_time:.3f} s, "
          f"release {speed:.2f} m/s at {elevation:.1f} deg")
    print(f"flange  peak {flange:.2f} m/s, cap {cap:.2f} m/s. "
          + ('The swing fits under the cap.' if flange <= cap + 1e-3
             else 'WARNING: above the cap, so the robot will slow it and the ball lands short.'))
    print(f"start   {_degrees(start)}")
    peak = checks['peak_speed_rad_s']
    print('joints  peak rad/s ' + '  '.join(f'{name} {value:.2f}' for name, value in zip(JOINTS, peak)))
    if not np.allclose(action, 0.0):
        print('residual ' + np.array2string(action, precision=3, suppress_small=True))
    if settings.get('transit'):
        report = transit_report(plan, settings)
        print('\nChecked route (clearance beyond the required margins):')
        for row in report:
            note = ''
            if row['phase'] == 'reset':
                note = '  (offered after the throw)' if row['available'] else '  (not offered)'
            print(f"  {row['phase']:8s} {row['name']:36s} {row['seconds']:5.1f} s  "
                  f"wall {row['wall'] * 100:+6.1f} cm  floor {row['floor'] * 100:+6.1f} cm  "
                  f"arm {row['self'] * 100:+6.1f} cm{note}")
        limit = settings['transit']['min_hand_radius_m']
        print(f'\nWhere the arm stops, hand distance from the base axis (minimum {limit * 100:.0f} cm):')
        for name, _, radius in rest_pose_radii(plan, settings):
            print(f'  {name:12s} {radius * 100:5.1f} cm')
    return checks


def show_flow(plan, settings, pick, speedup, config_path):
    """MuJoCo playback of the robot loop: tuck, pick, back to the start, policy throw."""
    import time

    import mujoco
    import mujoco.viewer

    import play_fitted as pf
    import play_pick
    from hande_model import OPEN_TARGET_M, load_scene
    from ur7e_throw.fitted_transit import TUCK, approach_moves
    from ur7e_throw.pick_route import pick_moves

    start = plan.state(0.0)[0]
    down, up = pick_moves(start, pick, settings)
    route = approach_moves(start, settings['transit'])
    if settings.get('direct_route'):
        from ur7e_throw.direct_route import DirectPick
        legs = DirectPick(plan, settings, pick)
        to_ball, problems = legs.to_ball(TUCK, 'Tuck -> above the ball (one move)')
        if problems or legs.to_start_problems:
            print('Sim: a direct leg fails its checks, so this shows the upright route.', flush=True)
        else:
            route, down, up = [], [to_ball, legs.descend], [legs.lift, legs.to_start]
    model, data = load_scene()
    ids = pf._ids(model)
    data.qpos[ids['arm_q']] = np.array(TUCK, dtype=float)
    for side in ('left', 'right'):
        data.qpos[ids['jaws'][side][0]] = OPEN_TARGET_M
    mujoco.mj_forward(model, data)
    grip, jaw_speed = pf.grip_command(settings)

    def run(viewer):
        pace = pf._Pace(viewer, data) if viewer is not None else None
        sim = play_pick.Sim(model, data, ids, pace)
        sim.pin = play_pick.grasp_world(model, data, ids, pick['pose'])
        print('Sim: tuck to the policy start, then the pick, then the throw. '
              f'The route is {speedup:g} times faster than the robot.', flush=True)
        for move in route:
            print(f'  tuck -> start   {move.name}', flush=True)
            if not sim.move(move, speedup):
                return False
        for move in down:
            print(f'  to the ball     {move.name}', flush=True)
            if not sim.move(move, speedup):
                return False
        sim.hold(pick['pose'], play_pick.HOLD_S)
        while sim.jaw > grip and not sim.stopped:
            sim.jaw = max(grip, sim.jaw - jaw_speed * model.opt.timestep)
            sim.step(pick['pose'], np.zeros(6))
            touching, _, _ = pf.contact_state(model, data, ids)
            if sim.pin is not None and touching.keys() == set(pf.PAD_NAMES):
                sim.pin = None
        sim.pin = None
        sim.hold(pick['pose'], play_pick.HOLD_S)
        for move in up:
            print(f'  back to start   {move.name}', flush=True)
            if not sim.move(move, speedup):
                return False
        if sim.stopped:
            return False
        print('  policy throw', flush=True)
        pf._play_loaded(model, data, ids, plan, start, 3.0, viewer, grip, jaw_speed, config_path)
        return viewer is None or viewer.is_running()

    with mujoco.viewer.launch_passive(model, data) as viewer:
        pf._frame(viewer, settings.get('camera'))
        if run(viewer) and viewer.is_running():
            print('Flow finished. Close the MuJoCo window to exit.', flush=True)
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.05)


def add_direct_args(parser):
    parser.add_argument('--direct', action='store_true',
                        help='Pick first, then one straight checked move per leg (ur7e_throw/direct_route.py) '
                             'instead of the upright route; one ENTER per phase')
    parser.add_argument('--direct-speed', type=float, default=0.6, metavar='RAD_S',
                        help='With --direct: peak joint speed of the straight moves at 100 %% slider (max 1.0)')
    parser.add_argument('--direct-min-move', type=float, default=1.5, metavar='S',
                        help='With --direct: shortest straight move in seconds (at least 1.0)')


def with_direct(settings, args):
    """settings with a direct_route block when --direct is given (checked by direct_route.parse_direct)."""
    if not getattr(args, 'direct', False):
        return settings
    from ur7e_throw.direct_route import parse_direct
    return {**settings, 'direct_route': parse_direct({'speed_rad_s': args.direct_speed,
                                                     'min_s': args.direct_min_move})}


def _policy_pick_runner():
    """The merged pick loop, with the swing replaced by the policy."""
    from ur7e_throw.fitted_trajectory import ConfigError, validate
    from ur7e_throw.fitted_transit import back_to_start, return_moves, route_from_pose
    from ur7e_throw.pick_ros import AimedPickRunner
    from ur7e_throw.pick_route import pick_report

    # AimedPickRunner is PickThrowRunner plus one fallback: if the arm is neither at tuck nor near
    # the throw (it is where the lab21 ArUco scan left it), a checked route from there is planned.
    class Runner(AimedPickRunner):
        def __init__(self, plan, settings, speed=None, gripper=None, no_ball=False, transit_speed=None,
                     pick=None, policy_path=None, branch=0.0, distance=0.0, angle=0.0, base_settings=None,
                     z_m=None, angle_correction=0.0):
            super().__init__(plan, settings, speed, gripper, no_ball, transit_speed, pick=pick)
            # The config's own settings; each new target derives its route settings from these.
            self.base_settings = base_settings if base_settings is not None else settings
            self.policy_path = Path(policy_path)
            self.branch = float(branch)
            self.distance = float(distance)
            self.angle = float(angle)
            self.angle_correction = float(angle_correction)
            # A height policy keeps the first target's bin height for typed follow-up targets.
            self.z_m = z_m

        def _ask_plan(self):
            """A new policy plan, or None to throw at the same target again."""
            print(f"\nLast target: {self.distance:.3f} m at {self.angle:+.1f} deg.")
            while True:
                raw = input('Next distance and angle (metres, degrees), or ENTER for the same target: ').strip()
                if not raw:
                    return None
                parts = raw.split()
                if len(parts) != 2:
                    print('Type two numbers, for example: 1.10 -3')
                    continue
                try:
                    distance, angle = float(parts[0]), float(parts[1])
                    swing, cup, action, family = build(distance, angle + self.angle_correction,
                                                       self.policy_path, self.z_m)
                    plan, settings = policy_plan(swing, self.base_settings)
                    validate(plan, settings)
                    pick_report(plan, settings, self.pick)
                except (ConfigError, ValueError) as exc:
                    print(f'Not used: {exc}')
                    continue
                _report(plan, settings, cup, action, family)
                self.distance, self.angle = distance, angle
                return plan, settings

        def return_to_tuck(self):
            """After the policy throw: pick again, with a new target if one is typed."""
            transit = self.settings['transit']
            back, problems, _ = back_to_start(self.plan, self.settings)
            if problems:
                print(f"\nMoving back to the start pose is not offered ({'; '.join(problems)}), so neither is "
                      'picking another ball.')
                answer = input('Throw finished. Press ENTER to return to tuck by the safe route, '
                               'or type q to stay here: ')
                choice = 'q' if answer.strip().lower() == 'q' else 't'
            else:
                answer = input('\nThrow finished. Type p to pick another ball and throw '
                               '(you can enter a new distance and angle), '
                               'press ENTER to go to this start pose, t to return to tuck, or q to stay here: ')
                choice = {'p': 'p', 't': 't', 'q': 'q'}.get(answer.strip().lower(), 's')
            if choice == 'q':
                return
            self.refresh_state()
            if choice == 't':
                if self.after_throw_direct('t'):
                    return
                self.run_moves(return_moves(self.plan.state(self.plan.duration)[0], transit), 'Safe return to tuck')
                return
            if choice == 's':
                self.run_moves([back], 'Back to the start pose')
                print('\nAt the start pose. Run the same command again to pick and throw from here.')
                return
            choice = self._ask_plan()
            self.refresh_state()
            if self.direct:
                # The next approach goes from here straight above the ball, then to the (new) start.
                if choice is not None:
                    self.plan, self.settings = choice
                self.again = True
                return
            if choice is None:
                self.run_moves([back], 'Back to the start pose')
            else:
                plan, self.settings = choice
                goal = plan.state(0.0)[0]
                moves = route_from_pose(self.positions, goal, self.settings)
                self.run_moves(moves, 'Checked route to the new throw start')
                self.plan = plan
            self.again = True

    return Runner


def _aim(args):
    """(distance, angle) of the policy bin for --target or the ArUco tag, with the aim printed."""
    from rl import aim_target
    if args.aruco:
        from ur7e_throw.aruco_throw import read_target
        target, std = read_target(args.topic, args.target_timeout)
        source = (f'ArUco tag on {args.topic} (std {std[0] * 100:.1f}, {std[1] * 100:.1f}, '
                  f'{std[2] * 100:.1f} cm)')
    else:
        target, source = tuple(args.target), 'typed target'
    policy, _ = _load_policy(args.policy)
    distance, angle, info = aim_target.aim_policy(policy, target)
    print(f'Aiming the RL policy at the {source}:')
    for line in aim_target.describe(info):
        print('  ' + line)
    print()
    return distance, angle, info['z_m']


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--distance', type=float,
                        help='Target distance from the base, metres (trained 0.80 to 1.70)')
    parser.add_argument('--angle', type=float,
                        help='Target angle in degrees from +x, positive toward +y. Any angle: the '
                             'planar swing is turned to it (the policy was trained at -8 to +12)')
    parser.add_argument('--target', type=float, nargs=3, metavar=('X', 'Y', 'Z'),
                        help='Aim at this point in base_link (m) instead of --distance/--angle '
                             '(rl/aim_target.py picks the policy bin, correcting for its height)')
    parser.add_argument('--aruco', action='store_true',
                        help='Aim at the ArUco tag lab21 publishes on /throw_target/pose (needs ROS)')
    parser.add_argument('--topic', default='/throw_target/pose', help='With --aruco: the target topic')
    parser.add_argument('--target-timeout', type=float, default=30.0,
                        help='With --aruco: seconds to wait for the target')
    parser.add_argument('--policy', type=Path, default=DEFAULT_POLICY)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG,
                        help='Lab config used for the gripper, the transit route, and the limits')
    parser.add_argument('--execute', action='store_true', help='Send the swing to the robot')
    parser.add_argument('--no-ball', action='store_true', help='Close the jaws empty and still open them at release')
    parser.add_argument('--speed', type=float, metavar='PCT',
                        help='Speed slider for the swing. 100 is the trained throw')
    parser.add_argument('--transit-speed', type=float, metavar='PCT',
                        help='Speed slider for the route to and from the start pose')
    parser.add_argument('--show', action='store_true',
                        help='Play tuck, the pick, and this policy throw in the MuJoCo window')
    parser.add_argument('--route-speedup', type=float, default=4.0,
                        help='With --show, play the tuck and pick this many times faster than the robot')
    parser.add_argument('--pick', action='store_true',
                        help='On the robot: pick the ball, return to this start, throw, then ask for the next target')
    parser.add_argument('--pick-file', type=Path, default=DEFAULT_PICK)
    parser.add_argument('--robot-ip', default=None)
    parser.add_argument('--angle-correction', type=float, default=REAL_ANGLE_CORRECTION_DEG, metavar='DEG',
                        help='Degrees added to the target angle to cancel the measured real-robot '
                             f'rotation (default {REAL_ANGLE_CORRECTION_DEG}; 0 turns it off)')
    add_direct_args(parser)
    args = parser.parse_args()
    for flag, value in (('--speed', args.speed), ('--transit-speed', args.transit_speed)):
        if value is not None and not 0 < value <= 100:
            parser.error(f'{flag} must be between 1 and 100')
        if value is not None and not args.execute:
            parser.error(f'{flag} needs --execute')
    if args.show and args.execute:
        parser.error('--show is the simulator; it does not take --execute')
    if args.route_speedup <= 0:
        parser.error('--route-speedup must be positive')
    sources = sum((args.distance is not None or args.angle is not None, args.target is not None, args.aruco))
    if sources != 1:
        parser.error('give exactly one of: --distance D --angle A, --target X Y Z, or --aruco')
    if args.target is None and not args.aruco and (args.distance is None or args.angle is None):
        parser.error('--distance and --angle go together')

    from ur7e_throw.fitted_trajectory import ConfigError
    try:
        z_m = None
        if args.target is not None or args.aruco:
            args.distance, args.angle, z_m = _aim(args)
        if args.angle_correction:
            print(f'Angle correction {args.angle_correction:+.1f} deg (measured real-robot rotation): '
                  f'target {args.angle:+.2f} deg is thrown at {args.angle + args.angle_correction:+.2f} deg.\n')
        swing, cup, action, family = build(args.distance, args.angle + args.angle_correction, args.policy, z_m)
        base_settings = with_direct(_settings(args.config), args)
        via = (base_settings.get('transit') or {}).get('via_pose_rad')
        branch = float(via[0]) if via is not None else 2.0 * math.pi
        plan, settings = policy_plan(swing, base_settings)
        _report(plan, settings, cup, action, family)
        if args.pick:
            from ur7e_throw.pick_route import load_pick, pick_report
            pick = load_pick(args.pick_file)
            report = pick_report(plan, settings, pick)
            g = report['grasp_m']
            print(f"\nPick at x {g[0]:+.3f}, y {g[1]:+.3f}, z {g[2]:+.3f} m, then back to this target's start.")
            print('After the throw, p picks another ball. A new distance and angle moves to that start first.')
            if args.direct:
                from ur7e_throw.direct_route import DirectPick, print_report
                print_report(DirectPick(plan, settings, pick))
        if args.show:
            from ur7e_throw.pick_route import load_pick
            show_flow(plan, settings, load_pick(args.pick_file), args.route_speedup, args.config)
            return
        if not args.execute:
            print('\nOFFLINE PREVIEW ONLY: no ROS initialization, robot or gripper commands.')
            print('The robot loop is --pick --execute --speed 100 --transit-speed 20 (add --direct for the '
                  'straight route). Add --no-ball for empty jaws.')
            return
        from ur7e_throw.fitted_ros import run
        runner = None
        if args.pick:
            import functools
            from ur7e_throw.pick_route import load_pick
            runner = functools.partial(
                _policy_pick_runner(), pick=load_pick(args.pick_file), policy_path=args.policy,
                branch=branch, distance=args.distance, angle=args.angle, base_settings=base_settings, z_m=z_m,
                angle_correction=args.angle_correction)
        has_gripper = bool(settings.get('gripper', {}).get('enabled'))
        run(plan, settings, execute=True,
            speed=None if args.speed is None else args.speed / 100.0,
            use_gripper=has_gripper, no_ball=args.no_ball, robot_ip=args.robot_ip,
            transit_speed=None if args.transit_speed is None else args.transit_speed / 100.0,
            runner=runner)
    except (ConfigError, OSError, ValueError) as exc:
        print(f'Configuration/execution error: {exc}')
        raise SystemExit(2)


if __name__ == '__main__':
    main()
