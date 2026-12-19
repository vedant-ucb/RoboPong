#!/usr/bin/env python3
"""Measure how long the Hand-E takes from the open command to actually letting go.

The sim assumes opening_delay_seconds (0.034 s in the v4 config): the ball comes free 34 ms
after the open command. This sends the same release command fitted_throw sends
(SET SPE 255 POS open_count, no wait) and polls the jaw position as fast as the URCap answers.

Arm stopped, gripper activated:
    python3 src/ur7e_throw/tools/gripper_latency.py --config src/ur7e_throw/config/Nov21/throw_2p5m_release_params_v4.yaml
    ... --ball      hold the ball and grip it first (closest to the real throw; recommended)
    ... --trials 5
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ur7e_throw.grip import count_to_width, grip_target_count  # noqa: E402
from ur7e_throw.hande import HandE  # noqa: E402
from ur7e_throw.whip import load_whip  # noqa: E402
from ur7e_throw.grip import GripperConfig  # noqa: E402


def trial(g, gc, ball):
    g.open(gc)
    if ball:
        input(f'Hold the {gc.ball_diameter_mm:g} mm ball between the jaws, press ENTER to grip: ')
        accepted, width, reason = g.grip_ball(gc)
        if not accepted:
            raise SystemExit(f'Grip rejected: {reason}')
        input('Ball gripped. Keep a hand under it; press ENTER to fire the release: ')
    else:
        g.move(grip_target_count(gc), gc.speed, gc.force)
    start_pos = g.get('POS')
    w0 = count_to_width(start_pos, gc)
    samples = []
    t0 = time.monotonic()
    g.open(gc, wait=False)  # exactly the release path fitted_throw uses
    while time.monotonic() - t0 < 0.6:
        pos = g.get('POS')
        samples.append((time.monotonic() - t0, count_to_width(pos, gc) - w0))
    gaps = [b[0] - a[0] for a, b in zip(samples, samples[1:])]

    def first(mm):
        return next((ts for ts, d in samples if d >= mm), float('nan'))

    return {'start_width_mm': w0, 'poll_ms': 1000 * statistics.median(gaps),
            'moved_0.5mm': first(0.5), 'moved_1mm': first(1.0), 'moved_2mm': first(2.0),
            'moved_5mm': first(5.0)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--robot-ip')
    ap.add_argument('--ball', action='store_true')
    ap.add_argument('--trials', type=int, default=3)
    args = ap.parse_args()
    _, settings = load_whip(args.config)
    gc = GripperConfig(**settings['gripper'])
    print(f"Sim assumes the ball is free {settings['opening_delay_seconds'] * 1000:.0f} ms after the command.")
    with HandE(args.robot_ip) as g:
        g.require_active()
        rows = [trial(g, gc, args.ball) for _ in range(args.trials)]
    print('\n trial  start width  poll   +0.5mm   +1mm    +2mm    +5mm   (ms after the open command)')
    for i, r in enumerate(rows, 1):
        print(f" {i:4d}   {r['start_width_mm']:6.1f} mm  {r['poll_ms']:4.1f}  "
              + '  '.join(f"{1000 * r[k]:6.0f}" for k in ('moved_0.5mm', 'moved_1mm', 'moved_2mm', 'moved_5mm')))
    print('\nThe ball is free somewhere between +0.5 and +2 mm of opening. Each reading can be up to one '
          'poll interval late. Use that time as the delay in compare_throw.py, and as\n'
          'opening_delay_seconds in the config so the sim and the robot fire the jaws at the same point.')


if __name__ == '__main__':
    main()
