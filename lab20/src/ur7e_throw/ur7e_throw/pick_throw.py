"""Pick a ball from a taught pose, then throw it: fitted_throw with a pick step.

    1. tuck -> the throw's start pose (the same checked route as fitted_throw)
    2. start pose -> straight above the pick pose -> straight down          (jaws open)
    3. grip the ball (the same accept check as fitted_throw)
    4. straight up -> back to the start pose
    5. the swing; the jaws open at the release point
    6. prompt: p pick the next ball and throw again, ENTER start pose, t tuck, q stay

Every option of fitted_throw works the same (--config, --range, --speed, --transit-speed,
--no-ball, ...). The pick pose comes from --pick (default config/Nov24/ball_pick.yaml).
Without --execute it only previews: the throw checks, then every pick move with its clearances.

    ros2 run ur7e_throw pick_throw --config src/ur7e_throw/config/Nov24/throw_range_v6_0p8_to_1p7m.yaml --range 1.2
    ros2 run ur7e_throw pick_throw --config ... --range 1.2 --execute --no-ball --speed 20 --transit-speed 20
"""
import functools
from pathlib import Path

from . import fitted_throw
from .pick_route import load_pick, pick_report


DEFAULT_PICK = 'config/Nov24/ball_pick.yaml'


class PickHooks:
    command = 'pick_throw'
    description = __doc__

    def __init__(self):
        self.pick = None

    def add_arguments(self, parser):
        parser.add_argument('--pick', type=Path, metavar='YAML',
                            help='Pick pose file (default: config/Nov24/ball_pick.yaml in the package)')
        parser.add_argument('--direct', action='store_true',
                            help='Pick first, then one straight checked move per leg (direct_route.py) instead of '
                                 'the upright route; one ENTER per phase')
        parser.add_argument('--direct-speed', type=float, default=0.6, metavar='RAD_S',
                            help='With --direct: peak joint speed of the straight moves at 100 %% slider (max 1.0)')
        parser.add_argument('--direct-min-move', type=float, default=1.5, metavar='S',
                            help='With --direct: shortest straight move in seconds (at least 1.0)')

    def check(self, plan, settings, args):
        path = args.pick
        if path is None:  # installed configs only include config/*.yaml, so also look in the source tree
            candidates = [fitted_throw.resource_root() / DEFAULT_PICK, Path('src/ur7e_throw') / DEFAULT_PICK, Path(DEFAULT_PICK)]
            path = next((p for p in candidates if p.exists()), candidates[0])
        self.pick = load_pick(path)
        if not settings.get('gripper', {}).get('enabled'):
            from .fitted_trajectory import ConfigError
            raise ConfigError('pick_throw needs a gripper: section with enabled: true')
        report = pick_report(plan, settings, self.pick)
        g = report['grasp_m']
        print(f'\nBall pick ({path}): grasp at x {g[0]:+.3f}, y {g[1]:+.3f}, z {g[2]:+.3f} m from the base, '
              f"hand {report['hand_radius_m'] * 100:.1f} cm from the base axis; "
              f"{self.pick['approach_height_m'] * 100:.0f} cm straight descent "
              f"(drifts {report['descent_drift_m'] * 1000:.1f} mm sideways).")
        print(f"Pick route (clearance beyond the required margins; lowest gripper point within "
              f"{self.pick['zone_radius_m'] * 100:.0f} cm of the pick spot):")
        for m in report['rows']:
            print(f"  {m['phase']:9s} {m['name']:40s} {m['seconds']:5.1f} s  wall {m['wall'] * 100:+6.1f} cm  "
                  f"floor {m['floor'] * 100:+6.1f} cm  arm {m['self'] * 100:+6.1f} cm  "
                  + (f"over the pick spot >= {m['gripper_above_grasp_m'] * 100:+5.1f} cm above the grasp"
                     if m['gripper_above_grasp_m'] is not None else 'not over the pick spot'))
        if getattr(args, 'direct', False):
            from .direct_route import DirectPick, parse_direct, print_report
            # The runner gets this same settings dict, so the block switches its direct route on.
            settings['direct_route'] = parse_direct({'speed_rad_s': args.direct_speed,
                                                     'min_s': args.direct_min_move})
            print_report(DirectPick(plan, settings, self.pick))
        if not report['repeat_available']:
            print('  After the throw, "pick the next ball" is not offered: the move back to the start pose '
                  f"fails a check ({'; '.join(report['repeat_problems'])}).")

    def runner(self, args):
        from .pick_ros import PickThrowRunner
        return functools.partial(PickThrowRunner, pick=self.pick)


def main(argv=None):
    fitted_throw.main(argv, hooks=PickHooks())


if __name__ == '__main__':
    main()
