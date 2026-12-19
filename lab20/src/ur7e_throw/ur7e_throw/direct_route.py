"""Direct pick-and-throw route: single straight joint moves instead of the upright "candle" route.

    tuck (or wherever the arm is) -> above the ball -> descend, grip, lift -> throw start
    throw -> (next ball) throw end -> above the ball -> ...      or   throw end -> tuck

The candle route (fitted_transit) raises the arm upright for every change between the tuck/pick
arm branch and the throw's arm branch, and it is planned at transit.speed_rad_s with a 3 s
minimum per move. Here each leg is one rest-to-rest move, timed at direct_route.speed_rad_s with
direct_route.min_s as the shortest move, and every sampled pose passes the same checks as the
candle route: back wall, floor, arm/gripper, listed obstacles, joint limits, and near the ball the
pick-zone rule (nothing but the straight descent goes lower than pick.approach_min_m above the
grasp within pick.zone_radius_m of it). A leg that fails is reported, and the runner then uses the
candle route for the whole pick instead. No ROS imports.

Enable it by putting a direct_route block in the settings, {'speed_rad_s': 0.6, 'min_s': 1.5}
(rl.robot / rl_trajectory.robot --direct do this).
"""
import math

import numpy as np

from .fitted_trajectory import ConfigError, forward
from .fitted_transit import CHECKS, SAMPLES_PER_MOVE, TUCK, Move, _tightest
from .pick_route import pick_moves, pre_pick_pose

DEFAULTS = {'speed_rad_s': 0.6, 'min_s': 1.5}
MAX_SPEED_RAD_S = 1.0   # a fifth of the UR7e's slowest joint limit; peak of the rest-to-rest cubic
MIN_MIN_S = 1.0


def parse_direct(raw):
    """None (direct route off) or {'speed_rad_s', 'min_s'} with the defaults filled in."""
    if raw is None or raw is False:
        return None
    if raw is True:
        raw = {}
    if not isinstance(raw, dict) or set(raw) - set(DEFAULTS):
        raise ConfigError(f"direct_route may only contain: {', '.join(sorted(DEFAULTS))}")
    out = {k: float(raw.get(k, v)) for k, v in DEFAULTS.items()}
    if not 0.0 < out['speed_rad_s'] <= MAX_SPEED_RAD_S:
        raise ConfigError(f'direct_route.speed_rad_s must be above 0 and at most {MAX_SPEED_RAD_S} rad/s')
    if out['min_s'] < MIN_MIN_S:
        raise ConfigError(f'direct_route.min_s must be at least {MIN_MIN_S} s')
    return out


def enabled(settings):
    return parse_direct(settings.get('direct_route')) is not None


def straight_move(name, start, end, settings):
    """A rest-to-rest joint move timed so the fastest joint peaks at direct_route.speed_rad_s."""
    direct = parse_direct(settings.get('direct_route')) or DEFAULTS
    a, b = np.array(start, dtype=float), np.array(end, dtype=float)
    biggest = float(np.max(np.abs(b - a)))
    return Move(name, tuple(map(float, a)), tuple(map(float, b)),
                max(1.5 * biggest / direct['speed_rad_s'], direct['min_s']))


def move_problems(move, settings, pick=None):
    """[] if every sampled pose passes the route checks (and the pick-zone rule when pick is given)."""
    poses = [move.pose(k / (SAMPLES_PER_MOVE - 1)) for k in range(SAMPLES_PER_MOVE)]
    worst = _tightest(poses, settings)
    problems = [f'{-worst[key] * 100:.1f} cm inside the {label} margin' for key, label in CHECKS
                if worst.get(key, 0.0) < 0]
    if any(np.any(q < settings['position_min_rad']) or np.any(q > settings['position_max_rad']) for q in poses):
        problems.append('outside the joint position limits')
    if pick is not None:
        tcp = settings['tcp_offset_m']
        grasp = forward(pick['pose'], tcp)[0]
        low = math.inf
        for q in poses:
            ball, _, tool, _ = forward(q, tcp)
            for p in (ball, tool[:3, 3]):
                if np.linalg.norm(p[:2] - grasp[:2]) <= pick['zone_radius_m']:
                    low = min(low, float(p[2] - grasp[2]))
        if low < pick['approach_min_m'] - 1e-3:
            problems.append(f'{low * 100:.1f} cm above the grasp over the pick spot '
                            f'(minimum {pick["approach_min_m"] * 100:.0f} cm outside the straight descent)')
    return problems, worst


def checked(name, start, end, settings, pick=None):
    """(Move, problems) for one straight move."""
    move = straight_move(name, start, end, settings)
    problems, _ = move_problems(move, settings, pick)
    return move, problems


class DirectPick:
    """The direct legs for one throw plan. Every leg is checked when it is built."""

    def __init__(self, plan, settings, pick):
        self.plan, self.settings, self.pick = plan, settings, pick
        self.start = np.array(plan.state(0.0)[0], dtype=float)
        self.end = np.array(plan.state(plan.duration)[0], dtype=float)
        self.above = pre_pick_pose(pick['pose'], pick['approach_height_m'], settings['tcp_offset_m'])
        # The straight descent and lift are the pick route's own (already checked by pick_report).
        down, up = pick_moves(self.start, pick, settings)
        self.descend, self.lift = down[-1], up[0]
        self.to_start, self.to_start_problems = checked('Above the ball -> throw start (one move)',
                                                        self.above, self.start, settings, pick)

    def to_ball(self, positions, label='Current pose -> above the ball (one move)'):
        return checked(label, positions, self.above, self.settings, self.pick)

    def to_tuck(self, positions):
        """(moves, problems): one straight move to tuck, or, if that fails (left-side throws, where the
        base would swing the long way past the back wall), two: above the ball, then tuck."""
        move, problems = checked('Throw end -> tuck (one move)', positions, TUCK, self.settings, self.pick)
        if not problems:
            return [move], []
        legs = [checked('Throw end -> above the ball', positions, self.above, self.settings, self.pick),
                checked('Above the ball -> tuck', self.above, TUCK, self.settings, self.pick)]
        two = [p for _, ps in legs for p in ps]
        return [m for m, _ in legs], (['straight: ' + '; '.join(problems), 'via the ball: ' + '; '.join(two)]
                                      if two else [])

    def report(self):
        """Rows for the preview: the direct legs from tuck and from the throw end, with their checks."""
        rows = []
        for name, (move, problems) in (
                ('from tuck', self.to_ball(TUCK, 'Tuck -> above the ball (one move)')),
                ('pick', (self.descend, [])),
                ('pick', (self.lift, [])),
                ('to start', (self.to_start, self.to_start_problems)),
                ('next ball', self.to_ball(self.end, 'Throw end -> above the ball (one move)'))):
            _, worst = move_problems(move, self.settings)
            rows.append({'phase': name, 'name': move.name, 'seconds': move.seconds, 'problems': problems, **worst})
        moves, problems = self.to_tuck(self.end)
        for move in moves:
            _, worst = move_problems(move, self.settings)
            rows.append({'phase': 'to tuck', 'name': move.name, 'seconds': move.seconds, 'problems': problems, **worst})
        return rows


def print_report(direct):
    rows = direct.report()
    print('\nDirect route (--direct): one straight checked move per leg instead of the upright route:')
    for r in rows:
        status = 'ok' if not r['problems'] else 'FAILS: ' + '; '.join(r['problems'])
        print(f"  {r['phase']:9s} {r['name']:42s} {r['seconds']:5.1f} s  wall {r['wall'] * 100:+6.1f}  "
              f"floor {r['floor'] * 100:+6.1f}  arm {r['self'] * 100:+6.1f} cm  {status}")
    first = sum(r['seconds'] for r in rows[:4])
    again = sum(r['seconds'] for r in rows[1:5])
    tuck = sum(r['seconds'] for r in rows[5:])
    print(f'  tuck -> ball -> throw start: {first:.1f} s of motion; each next ball (throw end -> start): '
          f'{again:.1f} s, plus the {direct.plan.duration:.1f} s swing; '
          f'throw end -> tuck: {tuck:.1f} s.')
    if any(r['problems'] for r in rows[:4]):
        print('  A leg fails, so the runner uses the upright route for that pick.')
    if any(r['problems'] for r in rows[5:]):
        print('  The direct return to tuck fails, so t uses the upright route.')
    return rows
