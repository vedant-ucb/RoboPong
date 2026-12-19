"""Throw playground: vary the release in a browser, check it, and run the MuJoCo contact sim.

    python3 src/ur7e_sim/playground.py                      # starts from Nov21/throw_2p5m_release_params_v4.yaml
    python3 src/ur7e_sim/playground.py --config <file.yaml> --port 8765

Then open http://localhost:8765. Nothing here talks to the robot.

* Every change re-solves the release with the same loader and checks as fitted_throw
  (whip.load_whip, validate, transit_report): joint speeds and limits, the 30 cm hand rule,
  the route clearances, plus a drag-only landing estimate. This takes milliseconds.
* "Run MuJoCo sim" plays the same contact simulation as play_fitted.py, headless, and returns
  rendered frames and the measured landing.
* "Save" writes the parameters as a new config next to the starting one (never overwrites).
The base config must use a release: block (see config/Nov21/throw_2p5m_release_params_v4.yaml).
"""
import argparse
import base64
import contextlib
import copy
import datetime
import json
import math
import re
import struct
import sys
import tempfile
import zlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import play_fitted as pf  # noqa: E402  (also puts ur7e_throw on the path)
from ball_aero import DRAG_COEFFICIENT, DYNAMIC, MASS_KG  # noqa: E402
from ur7e_throw.fitted_trajectory import ConfigError, JOINT_NAMES, release_summary, validate  # noqa: E402
from ur7e_throw.fitted_transit import rest_pose_radii, transit_report  # noqa: E402
from ur7e_throw.robot_limits import LimitedPlayback, parse_robot_limits, retime_to_limit  # noqa: E402
from ur7e_throw.whip import load_whip  # noqa: E402

CONFIG_DIR = ROOT.parent / 'ur7e_throw' / 'config'
DEFAULT_CONFIG = CONFIG_DIR / 'Nov21' / 'throw_2p5m_release_params_v4.yaml'
PAGE = ROOT / 'playground.html'
DRAG = DYNAMIC * DRAG_COEFFICIENT / MASS_KG
FPS = 20
FRAME_SIZE = (360, 480)  # height, width
RELEASE_FIELDS = ('point_m', 'speed_m_s', 'elevation_deg', 'azimuth_deg', 'gripper_pitch_rad',
                  'wrist1_to_elbow_speed_ratio')
SWING_FIELDS = ('max_joint_acceleration_rad_s2', 'coast_before_s', 'coast_after_s', 'release_offset_s')


# ---------------------------------------------------------------- parameters -> config

def parameters_of(raw):
    """The adjustable values of a config, as the page shows them."""
    release, swing = raw['release'], raw.get('swing') or {}
    limits = parse_robot_limits(raw.get('robot_limits'))
    return {**{k: release[k] for k in RELEASE_FIELDS},
            **{k: swing.get(k, 0.0 if k == 'release_offset_s' else None) for k in SWING_FIELDS},
            'opening_delay_seconds': raw['opening_delay_seconds'],
            # 0 = play the swing as planned (robot_limits: enabled: false).
            'robot_tool_speed_m_s': limits['tool_speed_m_s'] if limits else 0.0,
            'base_angle_deg': float(raw.get('base_angle_deg', 0.0)),
            # Two-knob family (config throw_level: block); when present these set point x and the speed.
            **({'throw_reach_m': float(raw['throw_level'].get('reach_m', release['point_m'][0])),
                'throw_speed_fraction': float(raw['throw_level']['speed_fraction'])}
               if isinstance(raw.get('throw_level'), dict) else {}),
            # One config, many distances (throw_ranges: table): the landing distance to play.
            **({'throw_range_m': float(raw['throw_ranges'].get('default_m', raw['throw_ranges']['table'][0]['range_m']))}
               if isinstance(raw.get('throw_ranges'), dict) else {})}


def apply_parameters(base_raw, params):
    raw = copy.deepcopy(base_raw)
    for key in RELEASE_FIELDS:
        if key in params:
            raw['release'][key] = [float(v) for v in params[key]] if key == 'point_m' else float(params[key])
    raw.setdefault('swing', {})
    for key in SWING_FIELDS:
        if params.get(key) is not None:
            raw['swing'][key] = float(params[key])
    if 'opening_delay_seconds' in params:
        raw['opening_delay_seconds'] = float(params['opening_delay_seconds'])
    if params.get('base_angle_deg') is not None:
        raw['base_angle_deg'] = float(params['base_angle_deg'])
    if isinstance(raw.get('throw_ranges'), dict) and params.get('throw_range_m') is not None:
        raw['throw_ranges']['default_m'] = float(params['throw_range_m'])
    if isinstance(raw.get('throw_level'), dict):
        if params.get('throw_reach_m') is not None:
            raw['throw_level']['reach_m'] = float(params['throw_reach_m'])
        if params.get('throw_speed_fraction') is not None:
            raw['throw_level']['speed_fraction'] = float(params['throw_speed_fraction'])
    if params.get('robot_tool_speed_m_s') is not None:
        cap = float(params['robot_tool_speed_m_s'])
        limits = dict(raw.get('robot_limits') or {})
        if cap > 0:
            limits.pop('enabled', None)
            limits['tool_speed_m_s'] = cap
        else:
            limits['enabled'] = False
        raw['robot_limits'] = limits
    return raw


@contextlib.contextmanager
def config_file(raw):
    """load_whip and play_fitted read a path, so hand them a temporary copy."""
    with tempfile.NamedTemporaryFile('w', suffix='.yaml', prefix='playground_', delete=False) as f:
        yaml.safe_dump(raw, f, sort_keys=False)
        path = Path(f.name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


# ---------------------------------------------------------------- fast checks

class Scene:
    """One MuJoCo model, reused for the drag-only landing estimate and for rendering."""

    def __init__(self):
        self.model, self.data = pf.load_scene()
        self.ids = pf._ids(self.model)
        self.site = self.model.site('grasp_center').id
        self.jac = np.zeros((3, self.model.nv))

    def release_state(self, q, qd):
        """World position and velocity of the grasp centre (the sim's frame and ground)."""
        d = self.data
        d.qpos[self.ids['arm_q']] = q
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        mujoco.mj_jacSite(self.model, d, self.jac, None, self.site)
        return d.site_xpos[self.site].copy(), self.jac[:, self.ids['arm_v']] @ qd


def drag_flight(position, velocity, dt=0.002):
    """Ball flight with quadratic drag and no spin, until it reaches the floor (z = 0.02 m)."""
    x, v = np.array(position, dtype=float), np.array(velocity, dtype=float)
    path = [x.copy()]
    for _ in range(5000):
        if x[2] <= 0.02 and v[2] < 0:
            break
        speed = float(np.linalg.norm(v))
        v = v - (DRAG * speed * v + np.array([0.0, 0.0, 9.81])) * dt
        x = x + v * dt
        path.append(x.copy())
    return x, np.array(path[::10] + [x])


def evaluate(base_raw, params, scene):
    """Solve and check one set of parameters. Never raises for a bad throw: reports it."""
    raw = apply_parameters(base_raw, params)
    out = {'ok': False, 'stage': 'solve', 'errors': []}
    with config_file(raw) as path:
        try:
            plan, settings = load_whip(path)
        except ConfigError as exc:
            if 'release_offset_s' in str(exc) and float(params.get('release_offset_s') or 0.0) != 0.0:
                # Show the swing and its release region anyway, so the slider can be brought back inside.
                shown = evaluate(base_raw, dict(params, release_offset_s=0.0), scene)
                shown.update(ok=False, errors=[str(exc)] + shown['errors'], offset_refused=True)
                return shown
            out['errors'].append(str(exc))
            return out
    solved = plan.solved_release or {}
    out.update({
        'stage': 'checks',
        'release_position_rad': plan.q_release.tolist(),
        'release_velocity_rad_s': plan.qd_release.tolist(),
        'start_pose_rad': plan.state(0.0)[0].tolist(),
        'end_pose_rad': plan.state(plan.duration)[0].tolist(),
        'duration_s': plan.duration,
        'ramp_s': solved.get('accel_time_s'),
        'speed_limit_rad_s': settings['max_joint_speed_rad_s'],
        'accel_limit_rad_s2': settings['max_joint_acceleration_rad_s2'],
        'joint_names': list(JOINT_NAMES),
    })
    try:
        checks = validate(plan, settings)
        out['peak_speed_rad_s'] = checks['peak_speed_rad_s']
        out['peak_acceleration_rad_s2'] = checks['peak_acceleration_rad_s2']
    except ConfigError as exc:
        out['errors'].append(str(exc))
    summary = release_summary(plan, settings)
    out['release_reference'] = {'position_m': summary['position_reference_base_m'],
                                'velocity_m_s': summary['velocity_reference_base_m_s']}
    if settings.get('transit'):
        limit = settings['transit']['min_hand_radius_m']
        out['hand_radius_limit_m'] = limit
        out['rest_poses'] = [{'name': n, 'radius_m': r, 'ok': r >= limit} for n, _, r in rest_pose_radii(plan, settings)]
        try:
            out['route'] = [{k: m[k] for k in ('name', 'phase', 'seconds', 'wall', 'floor', 'self')}
                            for m in transit_report(plan, settings)]
        except ConfigError as exc:
            out['errors'].append(str(exc))
    # As planned: where the jaws let go and the drag-only landing.
    q_jaw, qd_jaw, _ = plan.state(plan.release_time)
    planned_position, planned_velocity = scene.release_state(q_jaw, qd_jaw)
    planned_landing, _ = drag_flight(planned_position, planned_velocity)
    # On the robot: the same path, slowed wherever the flange would pass the cap.
    real = plan
    if settings.get('robot_limits'):
        real = LimitedPlayback(plan, settings['robot_limits'], settings['opening_delay_seconds'])
        robot = real.summary()
        if robot['limited']:
            try:
                robot['speed_m_s_within_limit'] = retime_to_limit(raw, settings['robot_limits'])[0]['release']['speed_m_s']
            except ConfigError:
                robot['speed_m_s_within_limit'] = None
        out['robot'] = robot
    else:
        out['robot'] = None
    q_jaw, qd_jaw, _ = real.state(real.release_time)
    position, velocity = scene.release_state(q_jaw, qd_jaw)
    landing, path = drag_flight(position, velocity)
    out['planned_estimate'] = {'distance_m': float(math.hypot(planned_landing[0], planned_landing[1])),
                               'speed_m_s': float(np.linalg.norm(planned_velocity)),
                               'elevation_deg': math.degrees(math.atan2(planned_velocity[2],
                                                                        math.hypot(*planned_velocity[:2])))}
    low, high = plan.release_offset_range
    times = np.linspace(0.0, plan.duration, 121)
    hand = []
    for t in times:
        q, qd, _ = plan.state(t)
        p, _ = scene.release_state(q, qd)
        hand.append(p.tolist())
    out['swing_path'] = {'times_s': times.tolist(), 'hand_m': hand,
                         'region_s': [plan.path_release_time + low, plan.path_release_time + high],
                         'path_release_s': plan.path_release_time, 'jaw_release_s': plan.release_time,
                         'offset_range_s': [low, high], 'offset_s': plan.release_offset}
    ref = plan.ball_velocity(plan.release_time)
    out['jaw_release'] = {'speed_m_s': float(np.linalg.norm(velocity)),
                          'elevation_deg': math.degrees(math.atan2(velocity[2], math.hypot(velocity[0], velocity[1]))),
                          'position_world_m': position.tolist(),
                          'reference_speed_m_s': float(np.linalg.norm(ref))}
    out['estimate'] = {'release_world_m': position.tolist(), 'release_velocity_world_m_s': velocity.tolist(),
                       'landing_m': landing.tolist(), 'distance_m': float(math.hypot(landing[0], landing[1])),
                       'flight_path_m': path.tolist()}
    out['ok'] = not out['errors']
    return out


# ---------------------------------------------------------------- full contact sim

class RecordingViewer:
    """Stands in for MuJoCo's passive viewer: records the state on every sync, no window."""

    def __init__(self, model, data):
        self.model, self.data = model, data
        self.cam = mujoco.MjvCamera()
        self.states, self.still, self.done = [], 0, False

    def sync(self):
        t = float(self.data.time)
        if self.states and t == self.states[-1][0]:
            self.still += 1
            self.done = self.still >= 3  # the sim clock stopped: the run is over
            return
        self.still = 0
        self.states.append((t, self.data.qpos.copy()))

    def is_running(self):
        return not self.done

    def lock(self):
        return contextlib.nullcontext()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FastPace:
    """play_fitted's pacing without the wall-clock sleep: record every 16th step."""

    def __init__(self, viewer, data):
        self.viewer, self.data, self.steps = viewer, data, 0

    def running(self):
        return True

    def tick(self):
        self.steps += 1
        if self.steps % 16 == 0:
            self.viewer.sync()
        return True


def png(image):
    h, w, _ = image.shape
    raw = b''.join(b'\x00' + image[y].tobytes() for y in range(h))

    def chunk(kind, body):
        return struct.pack('>I', len(body)) + kind + body + struct.pack('>I', zlib.crc32(kind + body) & 0xffffffff)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b''))


def simulate(base_raw, params, renderer_cache={}):
    """Run play_fitted's contact sim headless; return the report and rendered frames."""
    raw = apply_parameters(base_raw, params)
    recorded = {}

    def launch(model, data):
        recorded['viewer'] = RecordingViewer(model, data)
        return recorded['viewer']
    real_launch, real_pace = pf.mujoco.viewer.launch_passive, pf._Pace
    pf.mujoco.viewer.launch_passive, pf._Pace = launch, FastPace
    try:
        with config_file(raw) as path, contextlib.redirect_stdout(sys.stderr):
            report, samples = pf.play(config_path=path, show=True)
    finally:
        pf.mujoco.viewer.launch_passive, pf._Pace = real_launch, real_pace
    viewer = recorded['viewer']
    model = viewer.model
    key = id(model)
    if key not in renderer_cache:
        renderer_cache.clear()
        renderer_cache[key] = mujoco.Renderer(model, *FRAME_SIZE)
    renderer = renderer_cache[key]
    camera = mujoco.MjvCamera()
    view = raw.get('camera') or {}
    camera.lookat[:] = view.get('lookat', (1.15, 0.05, 0.75))
    camera.distance = view.get('distance', 3.4)
    camera.azimuth = view.get('azimuth', 120)
    camera.elevation = view.get('elevation', -16)
    data = mujoco.MjData(model)
    times = np.array([t for t, _ in viewer.states])
    frames = []
    for target in np.arange(times[0], times[-1] + 1e-9, 1.0 / FPS):
        i = min(int(np.searchsorted(times, target)), len(times) - 1)
        data.qpos[:] = viewer.states[i][1]
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=camera)
        frames.append({'t': round(float(times[i]), 3),
                       'src': 'data:image/png;base64,' + base64.b64encode(png(renderer.render())).decode()})
    landing = report.get('landing') or {}
    separation = report.get('separation') or {}
    flight = [row['ball_position_m'] for row in samples if row['event'] in ('separation', 'trace', 'landing')
              and row['time_s'] >= separation.get('time_s', math.inf)]
    gripper = raw.get('gripper') or {}
    width = float(gripper.get('object_width_mm', gripper.get('ball_diameter_mm', pf.SIM_BALL_MM)))
    note = (f'The config grips a {width:g} mm object; the contact sim only models the {pf.SIM_BALL_MM:g} mm ball, '
            'so the arm and release timing match but the flight and landing are the ball\'s.'
            if abs(width - pf.SIM_BALL_MM) > 1e-9 else '')
    return {
        'note': note,
        'frames': frames, 'fps': FPS,
        'landing_m': landing.get('ball_position_m'),
        'distance_m': math.hypot(*landing['ball_position_m'][:2]) if landing else None,
        'separation_s': separation.get('time_s'), 'release_speed_m_s': separation.get('speed_m_s'),
        'held_until_open': report['held_until_open_command'],
        'grasp_slip_mm': report['max_centre_slip_m'] * 1000,
        'torque_fraction': report['torque_fraction_of_limit'],
        'lowest_arm_z_m': report['lowest_arm_point']['z_m'],
        'flight_path_m': flight,
        'robot': report.get('robot_playback'),
    }


# ---------------------------------------------------------------- saving

def save(base_path, base_raw, params, name, sim=None):
    """Write the parameters as a new config beside the base config. Refuses to overwrite."""
    if not re.fullmatch(r'[A-Za-z0-9_\-]{1,80}', name or ''):
        raise ConfigError('Name the file with letters, digits, _ or - (no extension)')
    folder = CONFIG_DIR / datetime.date.today().strftime('%b%d').replace(' ', '')
    folder.mkdir(exist_ok=True)
    target = folder / f'{name}.yaml'
    if target.exists():
        raise ConfigError(f'{target.relative_to(CONFIG_DIR.parent.parent.parent)} already exists; pick another name')
    raw = apply_parameters(base_raw, params)
    result = evaluate(base_raw, params, SCENE)
    if not result['ok']:
        raise ConfigError('Not saved: this throw fails a check. ' + ' '.join(result['errors']))
    rel = target.relative_to(CONFIG_DIR.parent.parent.parent)
    r = raw['release']
    lines = [
        f'# Saved from the throw playground on {datetime.date.today().isoformat()}, starting from {base_path.name}.',
        f'#   Check: ros2 run ur7e_throw fitted_throw --config {rel}',
        f'#   Arm:   ros2 run ur7e_throw fitted_throw --config {rel} --execute --no-ball --speed 20 --transit-speed 20',
        f"# Release: point {r['point_m']} m, {r['speed_m_s']} m/s at {r['elevation_deg']} deg elevation, "
        f"{r['azimuth_deg']} deg azimuth; jaws open {raw['swing'].get('release_offset_s', 0.0):+.3f} s from that "
        f"point along the swing ({result['jaw_release']['speed_m_s']:.2f} m/s at {result['jaw_release']['elevation_deg']:.1f} deg).",
        f"# Peak joint speed {max(result['peak_speed_rad_s']):.3f} rad/s; hand stops "
        + ', '.join(f"{p['name']} {p['radius_m']*100:.1f} cm" for p in result['rest_poses']) + '.',
        (f"# On the robot (flange capped at {result['robot']['tool_speed_limit_m_s']:.2f} m/s): "
         + (f"slowed to {result['robot']['min_speed_scaling']*100:.0f} %, " if result['robot']['limited'] else 'not slowed, ')
         + f"ball {result['robot']['ball_speed_m_s']:.2f} m/s at {result['robot']['ball_elevation_deg']:.1f} deg; "
         f"as planned {result['planned_estimate']['distance_m']:.2f} m drag-only." if result.get('robot') else
         '# robot_limits off: assumes the robot plays the swing at full planned speed.'),
        f"# Drag-only landing estimate {result['estimate']['distance_m']:.2f} m"
        + (' on the robot.' if result.get('robot') else '.')
        + (f" MuJoCo contact sim landing {sim['distance_m']:.2f} m." if sim and sim.get('distance_m') else
           ' Not run in the MuJoCo contact sim yet: run play_fitted.py before the robot.'),
    ]
    target.write_text('\n'.join(lines) + '\n' + yaml.safe_dump(raw, sort_keys=False, default_flow_style=None))
    return str(rel)


# ---------------------------------------------------------------- web server

SCENE = None
BASE = {}


class Handler(BaseHTTPRequestHandler):
    def _send(self, status, body, kind='application/json'):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ('/', '/index.html'):
            self._send(200, PAGE.read_bytes(), 'text/html; charset=utf-8')
        elif self.path == '/api/base':
            table = (BASE['raw'].get('throw_ranges') or {}).get('table') or []
            self._send(200, {'config': BASE['path'].name, 'parameters': parameters_of(BASE['raw']),
                             'range_m_bounds': [min(r['range_m'] for r in table), max(r['range_m'] for r in table)]
                             if table else None})
        else:
            self._send(404, {'error': 'not found'})

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
            params = body.get('parameters', {})
            if self.path == '/api/evaluate':
                self._send(200, evaluate(BASE['raw'], params, SCENE))
            elif self.path == '/api/simulate':
                check = evaluate(BASE['raw'], params, SCENE)
                if not check['ok']:
                    self._send(200, {'error': 'Fix the failed checks first: ' + ' '.join(check['errors'])})
                else:
                    self._send(200, simulate(BASE['raw'], params))
            elif self.path == '/api/fit_speed':
                # Same path, slowed uniformly so the flange stays under the cap.
                raw = apply_parameters(BASE['raw'], params)
                if raw.get('throw_level') or raw.get('throw_ranges'):
                    raise ConfigError('This config is set by throw_level: speed_fraction 1.0 is already the fastest '
                                      'swing under the cap; lower it to throw shorter')
                if not raw.get('robot_limits') or raw['robot_limits'].get('enabled') is False:
                    raise ConfigError('Set a flange speed cap first (it is 0 = off)')
                new, k, peak = retime_to_limit(raw)
                fitted = parameters_of(new)
                self._send(200, {'parameters': {key: fitted[key] for key in ('speed_m_s', *SWING_FIELDS)},
                                 'k': k, 'peak_tool_speed_m_s': peak})
            elif self.path == '/api/save':
                self._send(200, {'saved': save(BASE['path'], BASE['raw'], params, body.get('name'), body.get('sim'))})
            else:
                self._send(404, {'error': 'not found'})
        except (ConfigError, ValueError, KeyError, TypeError) as exc:
            self._send(200, {'error': str(exc)})

    def log_message(self, fmt, *args):
        pass


def load_base(path):
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict) or 'release' not in raw:
        raise SystemExit(f'{path} has no release: block; start from config/Nov21/throw_2p5m_release_params_v4.yaml')
    return raw


def main():
    global SCENE
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    BASE.update(path=args.config.resolve(), raw=load_base(args.config))
    SCENE = Scene()
    server = HTTPServer(('127.0.0.1', args.port), Handler)
    print(f'Throw playground for {args.config.name}: open http://localhost:{args.port}  (Ctrl+C to stop)')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
