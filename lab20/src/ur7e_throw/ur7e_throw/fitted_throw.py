"""Preview/export by default. ROS is imported only for explicitly selected ROS modes."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
import yaml

from .fitted_trajectory import (
    ConfigError, FittedTrajectory, JOINT_NAMES, SOURCE_COMMIT,
    forward, load_settings, release_summary, validate, execution_fingerprint,
)
from .whip import is_whip, load_whip


def resource_root():
    local = Path(__file__).resolve().parents[1]
    if (local/'data/tossingbot_v4.json').exists():
        return local
    from ament_index_python.packages import get_package_share_directory
    return Path(get_package_share_directory('ur7e_throw'))


def export(plan, settings, checks, destination):
    destination.mkdir(parents=True, exist_ok=True)
    samples = []
    for t in plan.sample_times(settings['sample_period_seconds']):
        q, qd, qdd = plan.state(t)
        pos, jac, _, _ = forward(q, plan.tcp)
        samples.append({'t': float(t), 'q_rad': q.tolist(), 'qd_rad_s': qd.tolist(),
                        'qdd_rad_s2': qdd.tolist(), 'tcp_reference_base_m': pos.tolist(),
                        'tcp_velocity_reference_base_m_s': (jac[:3] @ qd).tolist()})
    payload = {'schema_version': 1, 'source_site_commit': SOURCE_COMMIT,
               'profile_sha256': plan.profile_sha256, 'execution_sha256': execution_fingerprint(plan, settings), 'joint_names': JOINT_NAMES,
               'duration_seconds': plan.duration, 'tcp_offset_m': plan.tcp,
               'yaw_rad': plan.yaw, 'reference_frame': 'site base: Rz(pi), not calibrated ROS base_link',
               'release': release_summary(plan, settings), 'checks': checks,
               'limitations': 'Monocular fit; ~80 degree reconstructed launch, not paper 45 degrees. No collision, torque or gripper-contact model. No gripper actuation.',
               'samples': samples}
    (destination/'trajectory.json').write_text(json.dumps(payload, indent=2)+'\n')
    with (destination/'trajectory.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['time_s']+[f'{name}_{suffix}' for suffix in ['rad', 'rad_s', 'rad_s2'] for name in JOINT_NAMES]+['tcp_x_m','tcp_y_m','tcp_z_m','tcp_vx_m_s','tcp_vy_m_s','tcp_vz_m_s'])
        for s in samples:
            w.writerow([s['t']]+s['q_rad']+s['qd_rad_s']+s['qdd_rad_s2']+s['tcp_reference_base_m']+s['tcp_velocity_reference_base_m_s'])
    return payload


def robot_prediction(plan, settings, raw, speed_percent):
    """Print and return how the real robot will play this swing under its tool-speed cap."""
    from .robot_limits import LimitedPlayback, retime_to_limit
    limits = dict(settings['robot_limits'])
    if speed_percent is not None:
        limits['slider'] = speed_percent / 100.0
    real = LimitedPlayback(plan, limits, settings['opening_delay_seconds'])
    out = real.summary()
    cap = limits['tool_speed_m_s']
    print(f"\nOn the real robot (robot_limits: flange capped at {cap:.2f} m/s, slider {limits['slider']*100:.0f} %):")
    print(f"  planned peak flange speed {out['planned_peak_tool_speed_m_s']:.2f} m/s")
    if out['limited']:
        print(f"  WARNING: the robot will slow this swing to {out['min_speed_scaling']*100:.0f} % at its slowest; it takes "
              f"{out['real_duration_s']:.2f} s instead of {out['planned_duration_s']:.2f} s")
    else:
        print('  the swing fits under the cap: the robot plays it as planned')
    print(f"  ball at release: {out['ball_speed_m_s']:.2f} m/s at {out['ball_elevation_deg']:.1f} deg "
          f"(planned {out['planned_ball_speed_m_s']:.2f} m/s at {out['planned_ball_elevation_deg']:.1f} deg)")
    if out['limited'] and 'release' in raw:
        new, k, _ = retime_to_limit(raw, settings['robot_limits'])
        out['speed_m_s_within_limit'] = new['release']['speed_m_s']
        sw = new['swing']
        print(f"  to play this same path under the cap, slow it x{k:.3f}: release.speed_m_s {new['release']['speed_m_s']:.3f}, "
              f"swing.max_joint_acceleration_rad_s2 {sw['max_joint_acceleration_rad_s2']:.4f}, coast_before_s "
              f"{sw['coast_before_s']:.4f}, coast_after_s {sw['coast_after_s']:.4f}"
              + (f", release_offset_s {sw['release_offset_s']:+.4f}" if sw.get('release_offset_s') else ''))
        print('  (or search for a better shape under the cap: ur7e_sim/plan_within_limits.py)')
    print('  The MuJoCo sim and the playground play this robot-limited swing.')
    return out


def main(argv=None, hooks=None):
    """hooks (pick_throw): optional command, add_arguments(parser), check(plan, settings, args) for the
    preview (raise ConfigError to refuse), runner(args) -> FittedRunner factory for --execute."""
    command = getattr(hooks, 'command', 'fitted_throw')
    parser = argparse.ArgumentParser(description=getattr(hooks, 'description', __doc__))
    parser.add_argument('--config', type=Path)
    parser.add_argument('--profile', type=Path)
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument('--duration', type=float, help='Uniformly retime the fitted path (seconds)')
    timing.add_argument('--launch-speed', type=float, help='Retiming by nominal TCP speed, subject to configured limits')
    parser.add_argument('--output', type=Path, help='Directory for trajectory.json and trajectory.csv')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--publish-preview', action='store_true', help='Publish /throwbot_preview/joint_trajectory; no controller action')
    mode.add_argument('--execute', action='store_true',
                      help='Run the reviewed path on the robot (same flag as dry_throw). Needs --no-ball.')
    mode.add_argument('--rviz-preview', action='store_true',
                      help='Show the route from tuck and the swing in RViz with the obstacles. Never moves the robot.')
    mode.add_argument('--execute-dry', action='store_true',
                      help='Old name for --execute --no-ball (kept for existing instructions)')
    parser.add_argument('--no-ball', action='store_true',
                        help='Empty jaws (same flag as dry_throw): skip the ball check. With a '
                             'gripper: section the jaws still close and open at the release.')
    parser.add_argument('--robot-ip', default=None, help='Gripper address; defaults to $EE106_UR_ROBOT_IP')
    parser.add_argument('--moveit-approach', nargs='?', type=Path, const='default', metavar='SCENE',
                        help='Reach the start pose from tuck with MoveIt, avoiding the obstacles in SCENE '
                             '(default config/moveit_scene.yaml). Without --execute it only checks the route.')
    parser.add_argument('--range', type=float, metavar='M', dest='range_m',
                        help='Landing distance in metres, for a config with a throw_ranges: table '
                             '(interpolated between its rows; default: its default_m)')
    parser.add_argument('--base-angle', type=float, metavar='DEG', dest='base_angle',
                        help='Turn the whole throw this many degrees about the base axis (positive = '
                             'counter-clockwise seen from above; default: the config\'s base_angle_deg, 0)')
    parser.add_argument('--speed', type=float, metavar='PCT',
                        help='Speed slider percentage for the throw itself (same as dry_throw --speed); '
                             'the controller runs the swing proportionally slower. Also used for the '
                             'route from tuck when --transit-speed is not given.')
    parser.add_argument('--transit-speed', type=float, metavar='PCT',
                        help='Speed slider percentage for the checked route from tuck to the start pose '
                             'and back to tuck. The slider is switched to --speed just before the swing.')
    if hooks is not None and hasattr(hooks, 'add_arguments'):
        hooks.add_arguments(parser)
    args = parser.parse_args(argv)
    if args.execute_dry:
        args.execute, args.no_ball = True, True
    for flag, value in (('--speed', args.speed), ('--transit-speed', args.transit_speed)):
        if value is not None:
            if not args.execute:
                parser.error(f'{flag} sets the robot speed slider, so it needs --execute')
            if not 0 < value <= 100:
                parser.error(f'{flag} must be between 1 and 100 (percent)')
    try:
        root = resource_root()
        config_path = args.config or root/'config/fitted_throw.yaml'
        raw = yaml.safe_load(Path(config_path).read_text())
        whip = is_whip(raw)
        if whip:
            if args.duration is not None or args.launch_speed is not None or args.profile is not None:
                raise ConfigError('A generated swing has its own timing; --duration, --launch-speed and --profile do not apply')
            plan, settings = load_whip(config_path, args.range_m, args.base_angle)
        else:
            settings = load_settings(config_path)
        has_gripper = bool(settings.get('gripper', {}).get('enabled'))
        if has_gripper:
            from .grip import GripperConfig, grip_summary
            print('Gripper: ' + grip_summary(GripperConfig(**settings['gripper'])))
        if args.execute and not args.no_ball and not has_gripper:
            parser.error('this config has no gripper: section, so it cannot grip or release a ball. '
                         'Run it with empty jaws and pass --no-ball (e.g. --execute --no-ball).')
        profile = args.profile or root/'data/tossingbot_v4.json'
        duration = None if whip else args.duration if args.duration is not None else settings['duration_seconds']
        if whip:
            pass
        elif settings.get('retime_table'):
            if args.duration is not None or args.launch_speed is not None:
                raise ConfigError('--duration and --launch-speed cannot change an optimized timing table')
            from .fitted_retime import RetimedTrajectory
            table = json.loads((root/settings['retime_table']).read_text())
            plan = RetimedTrajectory(profile, table, settings['tcp_offset_m'], settings['yaw_rad'],
                                     settings['start_frame'], settings['wrist_3_turns'],
                                     settings['opening_delay_seconds'])
        else:
            plan = FittedTrajectory(profile, duration, settings['tcp_offset_m'], settings['yaw_rad'],
                                    settings['start_frame'], settings['wrist_3_turns'])
        if args.launch_speed is not None:
            from .fitted_trajectory import finite
            speed = finite(args.launch_speed, 'launch-speed', True)
            native = release_summary(plan, settings)['speed_m_s']
            if native <= 1e-8:
                raise ConfigError('Cannot retime a zero-speed release')
            plan = FittedTrajectory(profile, plan.duration*native/speed, plan.tcp, plan.yaw,
                                    plan.start_frame, plan.wrist_3_turns)
        checks = validate(plan, settings)
        if whip:
            start = np.array2string(plan.q[0], precision=4, separator=', ')
            level = getattr(plan, 'throw_level', None)
            if level:
                if 'range_m' in level:
                    print(f"throw_ranges: {level['range_m']:.3f} m "
                          + ('(a table row)' if level['table_row'] else '(interpolated between table rows)')
                          + f"; this config covers {level['table_m'][0]:.2f}-{level['table_m'][1]:.2f} m")
                print(f"throw_level: reach {level['reach_m']:.3f} m, speed_fraction {level['speed_fraction']:.3f} -> "
                      f"release.speed_m_s {level['speed_m_s']:.4f} (full fraction {level['speed_m_s_at_full_fraction']:.4f}), "
                      f"acceleration {level['max_joint_acceleration_rad_s2']:.4f} rad/s^2")
            if getattr(plan, 'base_angle_deg', 0.0):
                print(f"base angle {plan.base_angle_deg:+.1f} deg: the whole throw is turned about the base axis "
                      f"(shoulder_pan {math.degrees(plan.base_turn_rad):+.1f} deg from the config's own direction)")
            print(f'Generated swing, {plan.duration:.3f} s. Start pose (rad): {start}')
            solved = getattr(plan, 'solved_release', None)
            if solved:
                fmt = lambda v: np.array2string(np.array(v), precision=4, separator=', ', suppress_small=True)
                print('Solved from the release: block:')
                print(f"  release_position_rad:   {fmt(solved['release_position_rad'])}")
                print(f"  release_velocity_rad_s: {fmt(solved['release_velocity_rad_s'])}")
                print(f"  ball velocity (m/s):    {fmt(solved['ball_velocity_m_s'])}")
                print(f"  speed-up/slow-down {solved['accel_time_s']:.4f} s, coast {solved['coast_before_s']} s "
                      f"before and {solved['coast_after_s']} s after the release")
            low, high = getattr(plan, 'release_offset_range', (0.0, 0.0))
            v = plan.ball_velocity(plan.release_time)
            print(f'Jaws release {plan.release_offset:+.3f} s from the release point (allowed {low:+.3f} to '
                  f'{high:+.3f} s along this swing): ball {np.linalg.norm(v):.2f} m/s at '
                  f'{np.degrees(np.arctan2(v[2], np.hypot(v[0], v[1]))):.1f} deg')
            if settings.get('transit'):
                print('Checked route: start with the arm in tuck and --execute moves it to that pose.')
            else:
                print('No checked transit: the arm must already be at that pose before --execute.')
            print(f'ros2 run ur7e_throw {command} --config {config_path}'
                  + (hooks.hint_args if getattr(hooks, 'hint_args', None) is not None else
                     (f' --range {args.range_m:g}' if args.range_m is not None else '')
                     + (f' --base-angle {args.base_angle:g}' if args.base_angle is not None else ''))
                  + ' --execute --no-ball --speed 20'
                  + (' --transit-speed 20' if settings.get('transit') else ''))
            print('--speed scales the swing, so --speed 20 plays it at one fifth of the simulated '
                  'release speed; --speed 100 is the simulated throw (the sim plays the robot_limits slowdown).'
                  + (' --transit-speed sets the slider for the route to and from tuck.' if settings.get('transit') else ''))
        robot = None
        if whip and settings.get('robot_limits'):
            robot = robot_prediction(plan, settings, raw, args.speed)
        elif whip:
            print('robot_limits: enabled: false -- the swing is assumed to play at full planned speed.')
        transit = None
        if settings.get('transit'):
            from .fitted_transit import transit_report
            transit = transit_report(plan, settings)
        summary = release_summary(plan, settings)
        mode = 'preview' if not args.execute else 'execute (no ball)' if args.no_ball else 'execute (grip and release the ball)'
        print(json.dumps({'mode': mode, 'gripper_commands': bool(args.execute and has_gripper),
                          'speed_slider_percent': args.speed,
                          'transit_speed_slider_percent': args.transit_speed if args.transit_speed is not None else args.speed,
                          'duration_seconds': plan.duration, 'profile_sha256': plan.profile_sha256, 'execution_sha256': execution_fingerprint(plan, settings),
                          'release': summary, 'checks': checks,
                          **({'robot_prediction': robot} if robot else {})}, indent=2))
        if transit:
            print('\nSafe route (clearance beyond the required margins):')
            for m in transit:
                listed = f"  obstacles {m['obstacle']*100:+6.1f} cm" if 'obstacle' in m else ''
                note = ''
                if m['phase'] == 'reset':
                    note = ('  (offered after the throw)' if m['available']
                            else '  (fails a check: not offered, the arm returns to tuck instead)')
                print(f"  {m['phase']:8s} {m['name']:36s} {m['seconds']:5.1f} s  wall {m['wall']*100:+6.1f} cm  "
                      f"floor {m['floor']*100:+6.1f} cm  arm {m['self']*100:+6.1f} cm{listed}{note}")
            from .fitted_transit import rest_pose_radii
            limit = settings['transit']['min_hand_radius_m']
            print(f'\nWhere the arm stops, hand distance from the base axis (minimum {limit*100:.0f} cm):')
            for name, _, radius in rest_pose_radii(plan, settings):
                print(f'  {name:12s} {radius*100:5.1f} cm')
        if hooks is not None and hasattr(hooks, 'check'):
            hooks.check(plan, settings, args)
        moveit_scene = None
        if args.moveit_approach is not None or args.rviz_preview:
            from .moveit_approach import load_scene, preflight
            default = args.moveit_approach is None or str(args.moveit_approach) == 'default'
            moveit_scene = load_scene(root/'config/moveit_scene.yaml' if default else args.moveit_approach)
            print('\nMoveIt approach check (gap from the arm to the closest obstacle):')
            try:
                for name, gap, obstacle in preflight(plan, settings, moveit_scene):
                    print(f'  {name:36s} {gap*100:6.1f} cm  {obstacle}')
            except ConfigError as exc:
                if not args.rviz_preview:
                    raise
                print(f'  WARNING: the real robot run would be refused. {exc}')
        if args.output:
            export(plan, settings, checks, args.output)
            print(f'Wrote trajectory.json and trajectory.csv to {args.output}')
        if args.rviz_preview:
            from .moveit_approach import run_rviz_preview
            run_rviz_preview(plan, moveit_scene)
        elif args.publish_preview or args.execute:
            from .fitted_ros import run
            run(plan, settings, execute=args.execute,
                speed=None if args.speed is None else args.speed/100.0,
                use_gripper=args.execute and has_gripper, no_ball=args.no_ball, robot_ip=args.robot_ip,
                moveit_scene=moveit_scene,
                transit_speed=None if args.transit_speed is None else args.transit_speed/100.0,
                runner=hooks.runner(args) if hooks is not None and hasattr(hooks, 'runner') else None)
        else:
            print('OFFLINE PREVIEW ONLY: no ROS initialization, robot or gripper commands.')
    except (ConfigError, OSError, ValueError) as exc:
        print(f'Configuration/execution error: {exc}', file=sys.stderr)
        raise SystemExit(2)


if __name__ == '__main__':
    main()
