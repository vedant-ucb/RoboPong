"""Safe transit between the course tuck pose and the fitted path. No ROS imports.

Route: tuck -> upright "candle" -> turn the base -> turn the wrists -> lower to the path
start, and the same idea in reverse afterwards. With transit.fast_route: true it is three
moves instead: raise to upright while the wrists turn, turn the base alone (arm upright),
lower while the wrists finish turning. Only the base waits for the arm to be upright. The base and wrists only move while the
arm is upright, where its horizontal reach is smallest, and the elbow changes sign while
it points straight up instead of reaching out sideways.

Every sampled pose of every move (transit and path) is checked against the back wall, the
floor and the arm itself. The body is modelled as capsules around the link centre lines,
so this is a planning check, not a certified collision model.
"""
from dataclasses import dataclass
import math

import numpy as np

from .fitted_trajectory import ConfigError, JOINT_NAMES, finite, forward

TUCK = np.radians([271.0, -106.0, -82.0, -80.0, 91.0, -180.0])
CANDLE_ARM = (-math.pi/2, 0.0, -math.pi/2)  # shoulder_lift, elbow, wrist_1
MIN_MOVE_SECONDS = 3.0
# "Near the path start": the base and wrist_2/wrist_3 already match it, and the arm joints
# are within the range the fitted path itself moves through (any pose on the path counts).
NEAR_START_FIXED_RAD = .10
NEAR_START_ARM_RAD = 1.0
SAMPLES_PER_MOVE = 61
CHECKS = (('wall', 'back wall'), ('floor', 'floor'), ('self', 'arm/gripper'), ('obstacle', 'listed obstacle'))
DEFAULTS = {'back_wall_distance_m': .60, 'back_wall_azimuth_deg': -90.0, 'wall_margin_m': .10,
            'body_radius_m': .06, 'floor_margin_m': .15, 'self_clearance_m': .10,
            'speed_rad_s': .25, 'tuck_tolerance_rad': .10, 'min_hand_radius_m': .30}
# Poses where the arm comes to rest (path start and end, via pose) must keep the wrist and gripper
# at least min_hand_radius_m from the base axis, measured horizontally. Route poses that pass
# through upright are exempt: the hand is above the base there, not beside it.
HAND_FRAMES = 4  # wrist 2, wrist 3, tool flange, ball centre (the last four body_frames)


@dataclass(frozen=True)
class Move:
    name: str
    start: tuple
    end: tuple
    seconds: float

    def pose(self, fraction):
        s = 3*fraction**2 - 2*fraction**3  # rest-to-rest cubic, as the controller plays it
        return np.array(self.start) + (np.array(self.end)-np.array(self.start))*s


def parse_transit(raw):
    if raw is None:
        return None
    allowed = set(DEFAULTS) | {'via_pose_rad', 'fast_route'}
    if not isinstance(raw, dict) or set(raw) - allowed:
        raise ConfigError(f"transit may only contain: {', '.join(sorted(allowed))}")
    values = {k: finite(raw.get(k, v), f'transit.{k}') for k, v in DEFAULTS.items()}
    fast = raw.get('fast_route', False)
    if not isinstance(fast, bool):
        raise ConfigError('transit.fast_route must be true or false')
    values['fast_route'] = fast
    for key in ('back_wall_distance_m', 'speed_rad_s', 'tuck_tolerance_rad', 'min_hand_radius_m'):
        if values[key] <= 0:
            raise ConfigError(f'transit.{key} must be greater than zero')
    if raw.get('via_pose_rad') is not None:
        via = raw['via_pose_rad']
        if not isinstance(via, (list, tuple)) or len(via) != 6:
            raise ConfigError('transit.via_pose_rad needs six joint positions')
        values['via_pose_rad'] = tuple(finite(v, 'transit.via_pose_rad') for v in via)
    return values


def _move(name, start, end, transit):
    biggest = float(np.max(np.abs(np.array(end)-np.array(start))))
    seconds = max(1.5*biggest/transit['speed_rad_s'], MIN_MOVE_SECONDS)
    return Move(name, tuple(map(float, start)), tuple(map(float, end)), seconds)


def _chain(moves_spec, first, transit):
    moves, current = [], np.array(first, dtype=float)
    for name, joints, target in moves_spec:
        end = current.copy()
        end[joints] = target[joints]
        if np.max(np.abs(end-current)) >= .01:
            moves.append(_move(name, current, end, transit))
        current = end
    return moves


def _fast_chain(first, goal, transit, raise_name, base_name, lower_name):
    """Raise to upright + part of the wrist turn, base alone (upright), lower + the rest of the wrists.

    The wrist turn is split in proportion to how far the arm joints move in the raise and in the
    lower, so neither move is stretched by it: the route takes max(raise + lower, wrist turn) instead
    of raise + wrists + lower.
    """
    current, goal = np.array(first, dtype=float), np.array(goal, dtype=float)
    candle = current.copy()
    candle[[1, 2, 3]] = CANDLE_ARM
    up = float(np.max(np.abs(candle[[1, 2, 3]] - current[[1, 2, 3]])))
    down = float(np.max(np.abs(goal[[1, 2, 3]] - np.array(CANDLE_ARM))))
    share = up / (up + down) if up + down > 1e-9 else 0.5
    raised = candle.copy()
    raised[[4, 5]] = current[[4, 5]] + share * (goal[[4, 5]] - current[[4, 5]])
    turned = raised.copy()
    turned[0] = goal[0]
    moves = []
    for name, a, b in ((raise_name, current, raised), (base_name, raised, turned), (lower_name, turned, goal)):
        if np.max(np.abs(b - a)) >= .01:
            moves.append(_move(name, a, b, transit))
    return moves


def approach_moves(path_start, transit, first=TUCK):
    """Tuck -> upright -> base -> wrists -> lower. With transit.via_pose_rad the route lowers to
    that pose instead (for example another config's path start) and then makes one straight,
    checked move to this path's start."""
    path_start = np.array(path_start, dtype=float)
    via = transit.get('via_pose_rad')
    goal = path_start if via is None else np.array(via, dtype=float)
    if transit.get('fast_route'):
        moves = _fast_chain(first, goal, transit, 'Raise to upright, turning the wrists', 'Turn the base (arm upright)',
                            'Lower to the path start, turning the wrists' if via is None
                            else 'Lower to the via pose, turning the wrists')
        if via is not None and np.max(np.abs(path_start-goal)) >= .01:
            moves.append(_move('Move from the via pose to the path start', goal, path_start, transit))
        return moves
    candle = np.array(goal)
    candle[[1, 2, 3]] = CANDLE_ARM
    moves = _chain([('Raise the arm to upright', [1, 2, 3], candle),
                    ('Turn the base (arm upright)', [0], goal),
                    ('Turn the wrists (arm upright)', [4, 5], goal),
                    ('Lower to the path start' if via is None else 'Lower to the via pose', [1, 2, 3], goal)],
                   first, transit)
    if via is not None and np.max(np.abs(path_start-goal)) >= .01:
        moves.append(_move('Move from the via pose to the path start', goal, path_start, transit))
    return moves


def return_moves(path_end, transit, last=TUCK):
    if transit.get('fast_route'):
        return _fast_chain(path_end, last, transit, 'Raise to upright, turning the wrists back',
                           'Turn the base back (arm upright)', 'Lower to tuck, turning the wrists')
    goal = np.array(last, dtype=float)
    candle = np.array(goal)
    candle[[1, 2, 3]] = CANDLE_ARM
    return _chain([('Raise the arm to upright', [1, 2, 3], candle),
                   ('Turn the wrists back (arm upright)', [4, 5], goal),
                   ('Turn the base back (arm upright)', [0], goal),
                   ('Lower to tuck', [1, 2, 3], goal)], path_end, transit)


def _segment_points(a, b, step=.03):
    count = max(2, int(np.linalg.norm(b-a)/step)+1)
    return [a+(b-a)*k/(count-1) for k in range(count)]


def _segment_distance(p, a, b):
    ab = b-a
    t = np.clip(np.dot(p-a, ab)/max(np.dot(ab, ab), 1e-12), 0, 1)
    return float(np.linalg.norm(p-(a+t*ab)))


def body_frames(q, tcp):
    ball, _, tool, links = forward(q, tcp)
    return [l[:3, 3].copy() for l in links[1:]] + [tool[:3, 3].copy(), ball]


def clearances(q, settings):
    """Metres of clearance beyond each required margin; negative means a violation."""
    transit, tcp = settings['transit'], settings['tcp_offset_m']
    frames = body_frames(q, tcp)
    azimuth = math.radians(transit['back_wall_azimuth_deg'])
    back = np.array([math.cos(azimuth), math.sin(azimuth), 0.0])
    points = [p for a, b in zip(frames[1:], frames[2:]) for p in _segment_points(a, b)]
    radius = transit['body_radius_m']
    wall = transit['back_wall_distance_m'] - max(float(p @ back) for p in points) - radius
    floor = min(float(p[2]) for p in points) + settings['mount_height_m'] - radius
    shoulder, elbow, wrist = frames[1], frames[2], frames[3]
    # Only the outer gripper can swing into the arm; the flange is bolted next to the wrist.
    flange, ball = frames[-2], frames[-1]
    tool_points = _segment_points(flange+(ball-flange)*.4, ball)
    forearm = wrist-elbow
    wrist = elbow+forearm*max(0.0, 1-.15/max(float(np.linalg.norm(forearm)), 1e-9))
    column_bottom = np.array([0.0, 0.0, -settings['mount_height_m']])
    column_top = np.array([0.0, 0.0, frames[0][2]])
    body = min(min(_segment_distance(p, shoulder, elbow), _segment_distance(p, elbow, wrist),
                   _segment_distance(p, column_bottom, column_top)) for p in tool_points) - 2*radius
    result = {'wall': wall-transit['wall_margin_m'], 'floor': floor-transit['floor_margin_m'],
              'self': body-transit['self_clearance_m']}
    obstacles = settings.get('obstacles')
    if obstacles:
        body_points = np.array(points)
        gaps = [np.min(np.linalg.norm(np.maximum(np.abs(body_points-np.array(box['center']))-np.array(box['size'])/2, 0.0),
                                      axis=1)) for box in obstacles['boxes']]
        result['obstacle'] = float(min(gaps)) - radius - obstacles['margin_m']
    return result


def _tightest(poses, settings):
    worst = {'wall': math.inf, 'floor': math.inf, 'self': math.inf}
    for q in poses:
        for key, value in clearances(q, settings).items():
            worst[key] = min(worst.get(key, math.inf), value)
    return worst


def hand_radius(q, tcp):
    """Smallest horizontal distance (m) from the base axis to the wrist and gripper."""
    return min(float(math.hypot(p[0], p[1])) for p in body_frames(q, tcp)[-HAND_FRAMES:])


def rest_pose_radii(plan, settings):
    """Hand radius at every pose where the arm stops: [(name, pose, radius)]."""
    transit, tcp = settings['transit'], settings['tcp_offset_m']
    poses = [('path start', plan.state(0.0)[0]), ('path end', plan.state(plan.duration)[0])]
    if transit.get('via_pose_rad') is not None:
        poses.insert(0, ('via pose', np.array(transit['via_pose_rad'], dtype=float)))
    return [(name, q, hand_radius(q, tcp)) for name, q in poses]


def back_to_start(plan, settings):
    """One straight move from the path end back to the path start, ready for another run.

    Returns (move, problems). problems is empty when every sampled pose passes the same wall,
    floor, arm and obstacle checks as the route and stays inside the joint limits.
    """
    start, end = plan.state(0.0)[0], plan.state(plan.duration)[0]
    move = _move('Move back to the path start', end, start, settings['transit'])
    poses = [move.pose(k/(SAMPLES_PER_MOVE-1)) for k in range(SAMPLES_PER_MOVE)]
    worst = _tightest(poses, settings)
    problems = [f"{-worst[key]*100:.1f} cm inside the {label} margin" for key, label in CHECKS
                if worst.get(key, 0.0) < 0]
    if any(np.any(q < settings['position_min_rad']) or np.any(q > settings['position_max_rad']) for q in poses):
        problems.append('outside the joint position limits')
    return move, problems, worst


def transit_report(plan, settings):
    """Check the whole run; raises ConfigError if any move breaks a limit."""
    transit = settings['transit']
    limits_low, limits_high = settings['position_min_rad'], settings['position_max_rad']
    start, end = plan.state(0.0)[0], plan.state(plan.duration)[0]
    timeline = [(m, 'approach') for m in approach_moves(start, transit)]
    report, errors = [], []
    for name, _, radius in rest_pose_radii(plan, settings):
        if radius < transit['min_hand_radius_m']:
            errors.append(f"{name}: hand {radius*100:.1f} cm from the base axis, under the "
                          f"{transit['min_hand_radius_m']*100:.0f} cm minimum for a pose the arm stops at")
    path_poses = [plan.state(t)[0] for t in np.linspace(0, plan.duration, 181)]
    entries = [(m.name, 'approach', m.seconds, [m.pose(k/(SAMPLES_PER_MOVE-1)) for k in range(SAMPLES_PER_MOVE)])
               for m, _ in timeline]
    entries.append(('Play the throw' if hasattr(plan, 'waypoints') else 'Play the fitted path', 'path', plan.duration, path_poses))
    entries += [(m.name, 'return', m.seconds, [m.pose(k/(SAMPLES_PER_MOVE-1)) for k in range(SAMPLES_PER_MOVE)])
                for m in return_moves(end, transit)]
    for name, phase, seconds, poses in entries:
        worst = _tightest(poses, settings)
        report.append({'name': name, 'phase': phase, 'seconds': seconds, **worst})
        for key, label in CHECKS:
            if worst.get(key, 0.0) < 0:
                errors.append(f"{name}: {-worst[key]*100:.1f} cm inside the {label} margin")
        if any(np.any(q < limits_low) or np.any(q > limits_high) for q in poses):
            errors.append(f'{name}: outside the joint position limits')
    if errors:
        raise ConfigError('Transit safety check failed: ' + '; '.join(errors))
    # Optional after the path: offered only when it passes, so it never blocks a config.
    move, problems, worst = back_to_start(plan, settings)
    report.append({'name': move.name, 'phase': 'reset', 'seconds': move.seconds, **worst,
                   'available': not problems})
    return report


def direct_move_to_start(positions, path_start, settings):
    """A checked straight move to the path start, or None if the arm is not near it.

    Raises ConfigError if the arm is near the start but this exact move breaks a limit.
    """
    current, goal = np.array(positions, dtype=float), np.array(path_start, dtype=float)
    off = np.abs(goal-current)
    if np.max(off[[0, 4, 5]]) > NEAR_START_FIXED_RAD or np.max(off[[1, 2, 3]]) > NEAR_START_ARM_RAD:
        return None
    move = _move('Move to the path start', current, goal, settings['transit'])
    poses = [move.pose(k/(SAMPLES_PER_MOVE-1)) for k in range(SAMPLES_PER_MOVE)]
    worst = _tightest(poses, settings)
    broken = [label for key, label in CHECKS if worst.get(key, 0.0) < 0]
    if any(np.any(q < settings['position_min_rad']) or np.any(q > settings['position_max_rad']) for q in poses):
        broken.append('joint limits')
    if broken:
        raise ConfigError(f"Direct move to the path start refused: it breaks the {', '.join(broken)} check")
    return move


def require_near_tuck(positions, transit):
    off = np.abs(np.array(positions, dtype=float)-TUCK)
    if np.max(off) > transit['tuck_tolerance_rad']:
        joint = JOINT_NAMES[int(np.argmax(off))]
        raise ConfigError(f'The arm is not near the path start, and the safe route is only checked '
                          f'from the tuck pose ({joint} is {np.max(off):.2f} rad from tuck). '
                          'Run: ros2 run ur7e_utils tuck')


def route_from_pose(positions, path_start, settings):
    """The approach route (upright -> base -> lower) starting from wherever the arm is now.

    For a start that is neither tuck nor near the path start, e.g. where lab21's ArUco scan left
    the arm. Every sampled pose of every move gets the same wall, floor, arm, obstacle and
    joint-limit checks as the route from tuck; raises ConfigError (moving nothing) if one fails.
    """
    current = np.array(positions, dtype=float)
    moves = approach_moves(path_start, settings['transit'], first=current)
    problems = []
    for move in moves:
        poses = [move.pose(k/(SAMPLES_PER_MOVE-1)) for k in range(SAMPLES_PER_MOVE)]
        worst = _tightest(poses, settings)
        problems += [f"{move.name}: {-worst[key]*100:.1f} cm inside the {label} margin"
                     for key, label in CHECKS if worst.get(key, 0.0) < 0]
        if any(np.any(q < settings['position_min_rad']) or np.any(q > settings['position_max_rad']) for q in poses):
            problems.append(f'{move.name}: outside the joint position limits')
    if problems:
        raise ConfigError('The route from the current pose fails a check (' + '; '.join(problems) + '). '
                          'Move the arm to tuck first: ros2 run ur7e_utils tuck')
    return moves
