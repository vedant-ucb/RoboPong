"""Run an rl_trajectory checkpoint (XYZ-conditioned full-trajectory throw) through the lab's robot loop.

The checkpoint gives, for a target point, the whole swing of shoulder lift, elbow and wrist 1 and
the jaw-open time (rl_trajectory.train.trajectory). The base is turned so the vertical grasp
plane passes through the target, as in training. This file only wraps that motion in the plan
interface the existing runner plays (rl.robot.PolicyPlan), so the route from tuck, the pick, the
lab limit and clearance checks, the jaw firing and the speed slider are the ones every other throw
uses. The jaws are opened on controller time at the policy's open time, as in training.

From src/ur7e_sim, after sourcing ROS (or through scripts/rl_throw.sh / scripts/throw_at.sh with
--policy pointing at the checkpoint):

    PYTHONPATH=../ur7e_throw .venv/bin/python -m rl_trajectory.robot --policy outputs/.../best.npz --target 1.0 -0.06 -0.755
    ... --show                                       tuck, pick and this throw in the MuJoCo window
    ... --pick --execute --no-ball --speed 100 --transit-speed 20

Targets are base_link (m). The checkpoint was trained on targets inside its `bounds` (sim world:
x 0.8-1.6, y -0.25-0.25, z 0-1.5 m above the floor); targets outside them are refused. Before
anything moves, the throw is scored in the checkpoint's own contact sim (its cell, keep-out boxes
and camera box), and the predicted crossing at the target height is printed.
"""
import argparse
import functools
import math
from pathlib import Path

import numpy as np

from rl.from_rest import as_swing
from rl.robot import DEFAULT_CONFIG, DEFAULT_PICK, JOINTS, _degrees, _settings, add_direct_args, policy_plan, with_direct
from rl_trajectory.train import BIN_RADIUS_M, N_ACTIONS, READY, Policy, score_cpu, trajectory

MOUNT_Z_M = 0.90   # the sim world is base_link raised by the 0.90 m pedestal, no rotation


def is_checkpoint(path):
    """True if path is an rl_trajectory checkpoint (rather than an rl/ jerk-residual policy)."""
    try:
        with np.load(path) as saved:
            return {'features', 'weights', 'bounds', 'ready'} <= set(saved.files)
    except (OSError, ValueError):
        return False


def load(path):
    from ur7e_throw.fitted_trajectory import ConfigError
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f'No checkpoint at {path}')
    with np.load(path) as saved:
        keys = set(saved.files)
        if not {'features', 'weights', 'bounds', 'ready'} <= keys:
            raise ConfigError(f'{path} is not an rl_trajectory checkpoint (it holds {sorted(keys)}); '
                              'rl/ policies run through rl.robot')
        if not np.array_equal(saved['ready'], READY):
            raise ConfigError('The checkpoint was trained from a different grasp pose than this code\'s READY')
        bounds = np.array(saved['bounds'], dtype=float)
        policy = Policy(np.random.default_rng(0), bounds)
        policy.features, policy.weights = saved['features'], saved['weights']
        if policy.weights.shape[1] != N_ACTIONS:
            raise ConfigError('This is a legacy checkpoint that moves all six joints without aiming the base; '
                              'only planar checkpoints run on the robot')
        info = {'path': path, 'iteration': int(saved['iteration']), 'bounds': bounds,
                'speed_limit': float(saved['speed_limit']), 'accel_limit': float(saved['accel_limit']),
                'buffer': float(saved['clearance_buffer']),
                'boxes': np.array(saved['keepout_boxes'], dtype=float).reshape(-1, 6)}
    return policy, info


def world_target(target):
    x, y, z = (float(c) for c in target)
    return np.array([x, y, z + MOUNT_Z_M])


def check_target(target, info):
    from ur7e_throw.fitted_trajectory import ConfigError
    world = world_target(target)
    shift = np.array([0.0, 0.0, MOUNT_Z_M])   # the bounds are in the sim world; report them in base_link
    outside = []
    for axis, value, (lo, hi), s in zip('xyz', world, info['bounds'], shift):
        if not lo - 1e-9 <= value <= hi + 1e-9:
            outside.append(f'{axis} {value - s:+.3f} m (trained {lo - s:+.2f} to {hi - s:+.2f})')
    if outside:
        raise ConfigError('The target is outside what this checkpoint was trained on (base_link): '
                          + '; '.join(outside))
    return world


def build(policy, info, target):
    """(swing, motion, world target) for this target; refused if the policy's own clearance check fails."""
    from ur7e_throw.fitted_trajectory import FIRST_FRAME, ConfigError
    world = check_target(target, info)
    action = (policy.encode(world[None]) @ policy.weights)[0]
    motion = trajectory(action, info['speed_limit'], info['accel_limit'], target=world,
                        buffer=info['buffer'], extra_boxes=info['boxes'])
    if motion['clearance_m'] < 0:
        raise ConfigError(f"The checkpoint's own cell clearance check rejects this path "
                          f"({-motion['clearance_m'] * 100:.1f} cm inside its {info['buffer'] * 100:.0f} cm margin)")
    swing = as_swing(motion['q'][0], motion)
    # The attributes rl.robot.PolicyPlan reads from a whip plan; this swing has no separate release offset.
    hold = swing['plan']
    hold.path_release_time = hold.release_time
    hold.release_offset = 0.0
    hold.start_frame = FIRST_FRAME
    hold.wrist_3_turns = 0
    return swing, motion, world


def sim_check(motion, world, info):
    """(closest, crossing) in metres from the checkpoint's own contact sim: crossing = miss where the
    ball comes down through the target height (inf if it never does)."""
    from play_fitted import grip_command
    from rl_trajectory.scene import load_scene
    model, data, ids = load_scene(info['boxes'])
    return score_cpu(motion, world, dict(model=model, data=data, ids=ids, grip=grip_command({})))


def report(plan, settings, motion, world, target, info, predicted):
    from ur7e_throw.fitted_trajectory import validate
    from ur7e_throw.fitted_transit import rest_pose_radii, transit_report
    from ur7e_throw.robot_limits import peak_tool_speed

    checks = validate(plan, settings)
    x, y, z = target
    closest, crossing = predicted
    flange = peak_tool_speed(plan, 0.0, step=0.02)
    cap = (settings.get('robot_limits') or {}).get('tool_speed_m_s', 1.35)
    print(f"rl_trajectory checkpoint {info['path'].name}, update {info['iteration']} (full-trajectory policy).")
    print(f'target  base_link x {x:+.3f} y {y:+.3f} z {z:+.3f} m  ({math.hypot(x, y):.3f} m at '
          f'{math.degrees(math.atan2(y, x)):+.1f} deg); sim world z {world[2]:.3f} m above the floor')
    print(f"swing   {plan.duration:.3f} s, jaws open at {plan.command_time:.3f} s")
    print(f"flange  peak {flange:.2f} m/s, cap {cap:.2f} m/s. "
          + ('The swing fits under the cap.' if flange <= cap + 1e-3
             else 'WARNING: above the cap, so the robot will slow it and the ball lands short.'))
    if math.isfinite(crossing):
        verdict = 'HIT' if crossing <= BIN_RADIUS_M else 'MISS'
        print(f'sim     {verdict}: the ball comes down through the target height {crossing * 100:.1f} cm from it '
              f'(a hit is within {BIN_RADIUS_M * 100:.0f} cm; closest approach {closest * 100:.1f} cm)')
    else:
        print('sim     MISS: the ball never comes down through the target height '
              f'(closest approach {closest * 100:.1f} cm)' if math.isfinite(closest)
              else 'sim     MISS: the ball did not leave the hand')
    print(f"start   {_degrees(plan.state(0.0)[0])}")
    print('joints  peak rad/s ' + '  '.join(f'{name} {value:.2f}' for name, value in
                                             zip(JOINTS, checks['peak_speed_rad_s'])))
    if settings.get('transit'):
        rows = transit_report(plan, settings)
        print('\nChecked route (clearance beyond the required margins):')
        for row in rows:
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--policy', type=Path, required=True, help='rl_trajectory checkpoint (best.npz / latest.npz)')
    parser.add_argument('--target', type=float, nargs=3, metavar=('X', 'Y', 'Z'), help='Target in base_link (m)')
    parser.add_argument('--aruco', action='store_true', help='Aim at the ArUco tag lab21 publishes (needs ROS)')
    parser.add_argument('--topic', default='/throw_target/pose')
    parser.add_argument('--target-timeout', type=float, default=30.0)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG,
                        help='Lab config used for the gripper, the route and the limits')
    parser.add_argument('--execute', action='store_true', help='Send it to the robot')
    parser.add_argument('--no-ball', action='store_true', help='Close the jaws empty and still open them at release')
    parser.add_argument('--speed', type=float, metavar='PCT', help='Speed slider for the swing (100 = as trained)')
    parser.add_argument('--transit-speed', type=float, metavar='PCT', help='Speed slider for the route')
    parser.add_argument('--show', action='store_true', help='Play tuck, the pick and this throw in the MuJoCo window')
    parser.add_argument('--route-speedup', type=float, default=4.0)
    parser.add_argument('--pick', action='store_true', help='On the robot: pick the ball first, then throw')
    parser.add_argument('--pick-file', type=Path, default=DEFAULT_PICK)
    parser.add_argument('--robot-ip', default=None)
    parser.add_argument('--no-sim-check', action='store_true', help='Skip the contact-sim prediction (faster)')
    # rl.robot options that do not apply here, accepted so the scripts can pass the same flags.
    parser.add_argument('--distance', type=float, help=argparse.SUPPRESS)
    parser.add_argument('--angle', type=float, help=argparse.SUPPRESS)
    add_direct_args(parser)
    args = parser.parse_args()
    for flag, value in (('--speed', args.speed), ('--transit-speed', args.transit_speed)):
        if value is not None and not 0 < value <= 100:
            parser.error(f'{flag} must be between 1 and 100')
        if value is not None and not args.execute:
            parser.error(f'{flag} needs --execute')
    if args.show and args.execute:
        parser.error('--show is the simulator; it does not take --execute')
    if args.distance is not None or args.angle is not None:
        if args.target is not None or args.aruco or args.distance is None or args.angle is None:
            parser.error('give one target: --target X Y Z, --aruco, or --distance D --angle A (floor)')
        a = math.radians(args.angle)
        args.target = [args.distance * math.cos(a), args.distance * math.sin(a), -0.88]
    if (args.target is not None) == bool(args.aruco):
        parser.error('give exactly one of --target X Y Z or --aruco')

    from ur7e_throw.fitted_trajectory import ConfigError
    try:
        policy, info = load(args.policy)
        if args.aruco:
            from ur7e_throw.aruco_throw import read_target
            target, std = read_target(args.topic, args.target_timeout)
            print(f'ArUco target on {args.topic} (std {std[0] * 100:.1f}, {std[1] * 100:.1f}, {std[2] * 100:.1f} cm)')
        else:
            target = tuple(args.target)
        swing, motion, world = build(policy, info, target)
        plan, settings = policy_plan(swing, with_direct(_settings(args.config), args))
        predicted = (math.nan, math.nan) if args.no_sim_check else sim_check(motion, world, info)
        report(plan, settings, motion, world, target, info, predicted)
        pick = None
        if args.pick or args.show:
            from ur7e_throw.pick_route import load_pick, pick_report
            pick = load_pick(args.pick_file)
            g = pick_report(plan, settings, pick)['grasp_m']
            print(f"\nPick at x {g[0]:+.3f}, y {g[1]:+.3f}, z {g[2]:+.3f} m, then back to this throw's start.")
            if args.direct:
                from ur7e_throw.direct_route import DirectPick, print_report
                print_report(DirectPick(plan, settings, pick))
        if args.show:
            from rl.robot import show_flow
            show_flow(plan, settings, pick, args.route_speedup, args.config)
            return
        if not args.execute:
            print('\nOFFLINE PREVIEW ONLY: no ROS initialization, robot or gripper commands.')
            return
        from ur7e_throw.fitted_ros import run
        runner = None
        if args.pick:
            from ur7e_throw.pick_ros import AimedPickRunner
            runner = functools.partial(AimedPickRunner, pick=pick)
        run(plan, settings, execute=True,
            speed=None if args.speed is None else args.speed / 100.0,
            use_gripper=bool(settings.get('gripper', {}).get('enabled')), no_ball=args.no_ball,
            robot_ip=args.robot_ip,
            transit_speed=None if args.transit_speed is None else args.transit_speed / 100.0,
            runner=runner)
    except (ConfigError, OSError, ValueError) as exc:
        print(f'Configuration/execution error: {exc}')
        raise SystemExit(2)


if __name__ == '__main__':
    main()
