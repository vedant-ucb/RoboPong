"""Pick a ball and throw it at an ArUco target found by lab21's aruco_throw_alignment.

    1. lab21 scans for tags, the operator picks one, it centres and estimates it, and publishes
       /throw_target/pose (base_link). Run it with handoff:=true so it stops there (no backswing):
           ros2 launch aruco_throw_alignment lab21.launch.py execute:=true handoff:=true
    2. This command reads that pose, works out which --range and --base-angle of the throw_ranges
       config land the ball on it (ur7e_throw/aim.py: the base angle puts the TCP's throw plane
       through the target, and the range is solved so the ball comes down through the target's
       height at its distance), and runs pick_throw with them:
       scan pose / tuck -> throw start (checked route) -> pick the ball -> back -> throw at the tag
       -> prompt (p: pick the next ball and throw at the same tag, ENTER start, t tuck, q stay)

    ros2 run ur7e_throw aruco_throw --config src/ur7e_throw/config/Nov24/throw_range_v6_0p8_to_1p7m.yaml
    ros2 run ur7e_throw aruco_throw --config ... --execute --no-ball --speed 20 --transit-speed 20
    ros2 run ur7e_throw aruco_throw --config ... --target 1.0 0.4 -0.72      # no camera: a typed target

Every pick_throw/fitted_throw option works (--pick, --execute, --no-ball, --speed, ...), except
--range and --base-angle, which come from the target. Without --execute it only previews.
"""
import argparse
import functools
import math
import sys
import time

from .fitted_trajectory import ConfigError
from .pick_throw import PickHooks
from . import fitted_throw

TOPIC = '/throw_target/pose'
FRAME = 'base_link'


def read_target(topic=TOPIC, timeout=30.0):
    """One PoseWithCovarianceStamped from lab21 (transient-local, so a retained estimate arrives at once)."""
    import rclpy
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    rclpy.init()
    node = rclpy.create_node('aruco_throw_target_reader')
    got = {}
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
    node.create_subscription(PoseWithCovarianceStamped, topic, lambda m: got.setdefault('msg', m), qos)
    print(f'Waiting up to {timeout:.0f} s for the ArUco target on {topic} ...', flush=True)
    try:
        until = time.monotonic() + timeout
        while rclpy.ok() and 'msg' not in got and time.monotonic() < until:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    if 'msg' not in got:
        raise ConfigError(f'No target on {topic} within {timeout:.0f} s: is lab21 running with handoff:=true '
                          'and has it published an estimate?')
    msg = got['msg']
    if msg.header.frame_id.lstrip('/') != FRAME:
        raise ConfigError(f'The target is in frame {msg.header.frame_id!r}; aruco_throw needs {FRAME}')
    p = msg.pose.pose.position
    cov = list(msg.pose.covariance)
    std = [math.sqrt(max(cov[i * 7], 0.0)) for i in range(3)]
    return (p.x, p.y, p.z), std


class AimHooks(PickHooks):
    command = 'aruco_throw'
    description = __doc__

    def runner(self, args):
        from .pick_ros import AimedPickRunner
        return functools.partial(AimedPickRunner, pick=self.pick)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--target', type=float, nargs=3, metavar=('X', 'Y', 'Z'),
                     help='Target in base_link (m) instead of reading the ArUco topic')
    pre.add_argument('--topic', default=TOPIC)
    pre.add_argument('--target-timeout', type=float, default=30.0)
    pre.add_argument('--config')
    pre.add_argument('-h', '--help', action='store_true')
    known, rest = pre.parse_known_args(argv)
    if known.help:
        print(__doc__)
        print('Target options: --target X Y Z | --topic TOPIC (default /throw_target/pose) | --target-timeout S')
        print('All other options are pick_throw\'s; see: ros2 run ur7e_throw pick_throw --help')
        return
    for flag in ('--range', '--base-angle'):
        if any(a == flag or a.startswith(flag + '=') for a in rest):
            print(f'aruco_throw sets {flag} from the target; do not pass it', file=sys.stderr)
            raise SystemExit(2)
    if not known.config:
        print('aruco_throw needs --config (a config with a throw_ranges: table)', file=sys.stderr)
        raise SystemExit(2)
    try:
        from .aim import aim
        if known.target:
            target, std = tuple(known.target), None
        else:
            target, std = read_target(known.topic, known.target_timeout)
        range_m, angle, info = aim(known.config, target)
    except (ConfigError, OSError, ValueError) as exc:
        print(f'Aiming error: {exc}', file=sys.stderr)
        raise SystemExit(2)
    x, y, z = target
    print(f'\nArUco target (base_link): x {x:+.3f}, y {y:+.3f}, z {z:+.3f} m'
          + (f'  (std {std[0] * 100:.1f}, {std[1] * 100:.1f}, {std[2] * 100:.1f} cm)' if std else '  (typed)'))
    print(f"  {info['target_distance_m']:.3f} m from the base axis, bearing {info['target_bearing_deg']:+.1f} deg "
          f'-> --range {range_m:.4f} --base-angle {angle:+.2f}')
    print(f"  Throw plane: through the release point (TCP) along the ball's release direction, "
          f"{info['plane_offset_m'] * 100:+.1f} cm to the side of the base axis; turned by the base angle it passes "
          f"{abs(info['target_off_plane_m']) * 1000:.1f} mm from the target.")
    print(f"  The ball leaves at {info['release_speed_m_s']:.2f} m/s, {info['distance_along_plane_m']:.3f} m before the "
          f"target along the plane, and comes down through the target's height z {z:+.3f} m after "
          f"{info['flight_s']:.2f} s.")
    print('  (contact sim, 2026-11-25: within 0.3 cm for targets from the sim floor up to 0.4 m below the base, '
          'within 0.9 cm at the base\'s own height)\n')
    hooks = AimHooks()
    hooks.hint_args = (f' --target {x:g} {y:g} {z:g}' if known.target else
                       (f' --topic {known.topic}' if known.topic != TOPIC else ''))
    fitted_throw.main(['--config', known.config, *rest, '--range', f'{range_m:.4f}', '--base-angle', f'{angle:.2f}'],
                      hooks=hooks)


if __name__ == '__main__':
    main()
