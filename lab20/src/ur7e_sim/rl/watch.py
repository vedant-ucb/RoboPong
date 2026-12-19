"""Play the trained throws in the MuJoCo cell, one at a time.

Training itself scores drag flights with no window. This opens the lab cell and runs the
same joint command through the contact grasp, so the arm, the jaws, and the ball are
visible. The green disk on the floor is the 10 cm bin.

    cd src/ur7e_sim
    DISPLAY=:1 .venv/bin/python -m rl.watch
    DISPLAY=:1 .venv/bin/python -m rl.watch --angle 5 --distance 1.20
    DISPLAY=:1 .venv/bin/python -m rl.watch --throws 8 --slow 2

`--angle` is degrees from the forward throw (+x). `--distance` is how far the cup is from
the base, in metres. The cup's sideways coordinate is y = distance * sin(angle). The green
disk is that cup. The printout is the policy command and the MuJoCo landing.

`--slow 2` plays the swing at half speed, which makes the lift, elbow, and wrist easier
to follow. Close the window to stop. During training, `python -m rl.train --show` plays
one sampled throw from each iteration in the same window.
"""
import argparse
import time
from pathlib import Path

import mujoco
import numpy as np

from play_fitted import (
    OPEN_TARGET_M, _ids, apply_air, arm_torque, contact_state, grip_command, mark_playback,
    settle_grasp, viewer_paused)
from rl import mdp, nominal as nom
from rl.train import Policy

OUT = Path(__file__).resolve().parents[1] / 'outputs' / 'rl' / 'policy.npz'
# 10 cm across, sitting on the floor. Visual only: the ball does not bounce off it.
BIN_XML = (
    '<geom name="bin" type="cylinder" pos="1.2 0 0.03" size="0.050 0.030" '
    'rgba="0.15 0.62 0.28 0.45" contype="0" conaffinity="0"/>'
)
JOINT_LABELS = ('pan', 'lift', 'elbow', 'wrist 1', 'wrist 2', 'wrist 3')


def load_scene(floor_z=0.0):
    """The cell with the bin. floor_z lowers the floor plane (sim world z) for targets under it."""
    from cell_scene import cell_xml
    xml = cell_xml().replace('</worldbody>', BIN_XML + '\n  </worldbody>', 1)
    if floor_z:
        tag = '<geom name="floor" type="plane"'
        if tag not in xml:
            raise ValueError('cell scene has no floor plane to lower')
        xml = xml.replace(tag, f'<geom name="floor" pos="0 0 {float(floor_z):.4f}" type="plane"', 1)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    return model, data, _ids(model)


def place_bin(model, data, xy, z=0.0):
    gid = model.geom('bin').id
    model.geom_pos[gid][0] = float(xy[0])
    model.geom_pos[gid][1] = float(xy[1])
    # The cylinder is 6 cm tall, so a floor bin is centred 3 cm up. A raised bin is centred at z.
    model.geom_pos[gid][2] = 0.03 if float(z) <= 0.03 else float(z)
    mujoco.mj_forward(model, data)


def frame(viewer, camera):
    camera = camera or {}
    viewer.cam.lookat[:] = camera.get('lookat', (1.15, 0.05, 0.75))
    viewer.cam.distance = camera.get('distance', 3.4)
    viewer.cam.azimuth = camera.get('azimuth', 120)
    viewer.cam.elevation = camera.get('elevation', -16)
    viewer.sync()


def _interp_rows(times, values, t):
    t = float(np.clip(t, times[0], times[-1]))
    index = int(np.searchsorted(times, t, side='right') - 1)
    index = min(max(index, 0), len(times) - 2)
    span = float(times[index + 1] - times[index])
    blend = 0.0 if span <= 1e-9 else (t - float(times[index])) / span
    return (1.0 - blend) * values[index] + blend * values[index + 1]


def commanded_state(swing, t):
    """Whip state plus the residual. A planar swing holds the base on the aim angle."""
    plan = swing['plan']
    t_plan = min(max(float(t), 0.0), float(plan.duration))
    q, qd, qdd = (np.array(part, dtype=float) for part in plan.state(t_plan))
    q = q + _interp_rows(swing['times'], swing['delta_q'], t_plan)
    qd = qd + _interp_rows(swing['times'], swing['delta_qd'], t_plan)
    qdd = qdd + _interp_rows(swing['times'], swing['delta_qdd'], t_plan)
    if t >= plan.duration:
        qd = np.zeros(6)
        qdd = np.zeros(6)
    if 'plane_pan' in swing:
        q[0] = float(swing['plane_pan'])
        qd[0] = 0.0
        qdd[0] = 0.0
        q[4:6] = np.asarray(swing['plane_wrist'], dtype=float)
        qd[4:6] = 0.0
        qdd[4:6] = 0.0
    return q, qd, qdd


class _Pace:
    def __init__(self, viewer, data, slow):
        self.viewer = viewer
        self.data = data
        self.slow = max(float(slow), 1e-3)
        self.wall = time.perf_counter()
        self.sim0 = float(data.time)
        self.steps = 0
        self._shown_pause = None

    def running(self):
        return self.viewer is None or self.viewer.is_running()

    def wait_if_paused(self):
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
        if self.viewer is None or self.steps % 8:
            return self.running()
        ahead = (self.data.time - self.sim0) * self.slow - (time.perf_counter() - self.wall)
        if ahead > 0:
            time.sleep(ahead)
        self._show(False)
        self.viewer.sync()
        return self.viewer.is_running()


def _hold(pace, seconds):
    if pace is None or seconds <= 0:
        return True
    remaining = seconds * pace.slow
    while remaining > 0:
        if not pace.running():
            return False
        if not pace.wait_if_paused():
            return False
        pace.viewer.sync()
        time.sleep(0.02)
        remaining -= 0.02
    return pace.running()


def play_swing(model, data, ids, viewer, swing, grip, jaw_speed, slow=1.0, flight_s=3.0, hold_s=1.0,
               target=None, frame_observer=None, land_z=0.02):
    """Run one command. Returns the landing, None if the ball misses the floor, or 'closed'.

    `target` is a world point. The landing then also carries the closest the ball came to it
    after it left the hand.
    land_z: sim-world height of the ball centre that counts as the landing. 0.02 is the floor;
    a raised target (an ArUco tag on a table) passes its own height.
    """
    plan = swing['plan']
    q0, _, _ = commanded_state(swing, 0.0)
    mujoco.mj_resetData(model, data)
    data.qpos[ids['arm_q']] = q0
    mujoco.mj_forward(model, data)
    pace = _Pace(viewer, data, slow) if viewer is not None else None
    settle_grasp(model, data, ids, q0, seconds=0.25, pace=pace, grip=grip)
    if pace is not None and not pace.running():
        return 'closed'
    mass = np.zeros((model.nv, model.nv))
    duration = float(plan.duration)
    open_at = float(plan.command_time)
    jaw_command = grip
    separated_at = None
    landing = None
    closest = None
    target = None if target is None else np.asarray(target, dtype=float)
    peak_speed = np.zeros(6)
    steps = int((duration + flight_s) / model.opt.timestep)
    if frame_observer is not None:
        frame_observer(0.0)
    for step in range(steps):
        if pace is not None and not pace.running():
            return 'closed'
        if pace is not None and not pace.wait_if_paused():
            return 'closed'
        sim_t = step * model.opt.timestep
        q_des, qd_des, qdd_des = commanded_state(swing, sim_t)
        if sim_t >= open_at:
            jaw_command = min(OPEN_TARGET_M, jaw_command + jaw_speed * model.opt.timestep)
        for side in ('left', 'right'):
            data.ctrl[ids['jaws'][side][1]] = jaw_command
        mujoco.mj_fullM(model, data, mass)
        data.ctrl[ids['arm_ctrl']] = arm_torque(model, data, ids, q_des, qd_des, mass, qdd_des)
        linear, _, _ = apply_air(model, data, ids)
        if pace is not None and pace.viewer is not None:
            with pace.viewer.lock():
                mujoco.mj_step(model, data)
        else:
            mujoco.mj_step(model, data)
        if frame_observer is not None:
            frame_observer((step + 1) * model.opt.timestep)
        peak_speed = np.maximum(peak_speed, np.abs(data.qvel[ids['arm_v']]))
        if pace is not None and not pace.tick():
            return 'closed'
        touching, _, _ = contact_state(model, data, ids)
        if separated_at is None and sim_t >= open_at and not touching:
            separated_at = sim_t
        if separated_at is not None and target is not None:
            gap = float(np.linalg.norm(data.xpos[ids['ball_body']] - target))
            if closest is None or gap < closest:
                closest = gap
        if separated_at is not None and data.xpos[ids['ball_body']][2] <= land_z and linear[2] < 0:
            landing = {
                'position_m': data.xpos[ids['ball_body']].copy(),
                'separation_s': separated_at,
                'peak_joint_rad_s': peak_speed.copy(),
            }
            break
    if landing is None and closest is not None:
        landing = {
            'position_m': data.xpos[ids['ball_body']].copy(),
            'separation_s': separated_at,
            'peak_joint_rad_s': peak_speed.copy(),
        }
    if landing is not None and closest is not None:
        landing['target_miss_m'] = closest
    if landing is not None and not _hold(pace, hold_s):
        return 'closed'
    return landing


def _policy_and_calib(path, rng):
    nom.init_worker()
    weights = np.load(path) if path.is_file() else None
    policy = Policy(rng)
    if weights is not None:
        policy.w1, policy.b1 = weights['w1'], weights['b1']
        policy.w2, policy.b2 = weights['w2'], weights['b2']
        policy.log_std = weights['log_std']
        calib = {
            'distance_m': np.array(weights['bias_distance_m'], dtype=float),
            'bias_rad': np.array(weights['bias_rad'], dtype=float),
        }
    else:
        distances = (0.90, 1.25, 1.60)
        calib = {
            'distance_m': np.array(distances),
            'bias_rad': np.array([nom.measure_bias(d) for d in distances]),
        }
    family = bool(np.all(policy.w2 == 0.0) and np.all(policy.b2 == 0.0))
    return policy, calib, family


def _cups(rng, throws, distance, theta, z=None, height=False):
    if distance is None and theta is None:
        return [nom.sample_cup(rng, height=height) for _ in range(throws)]
    if distance is None or theta is None:
        raise SystemExit('Pass both --distance and --angle, or neither.')
    return [_cup(distance, theta, z, rng if height and z is None else None) for _ in range(throws)]


def _cup(distance, angle_deg, z=None, rng=None):
    theta = float(np.deg2rad(angle_deg))
    distance = float(distance)
    cup = {
        'distance_m': distance,
        'theta_rad': theta,
        'xy_m': np.array([distance * np.cos(theta), distance * np.sin(theta)]),
    }
    if z is not None:
        cup['z_m'] = float(z)
    elif rng is not None:
        cup['z_m'] = float(rng.uniform(nom.Z_MIN_M, nom.Z_MAX_M))
    return cup


def _policy_line(cup, action, swing):
    """What the policy commands for this cup, before the ball flies."""
    pan = float(swing.get('plane_pan', swing['q'][0, 0]))
    residual = np.asarray(action, dtype=float)
    if np.allclose(residual, 0.0):
        jerk = 'zero (family swing)'
    else:
        jerk = np.array2string(residual, precision=3, suppress_small=True)
    height = f"z {cup['z_m']:.3f} m  " if 'z_m' in cup else ''
    print(
        f"policy  angle {np.degrees(cup['theta_rad']):+.1f} deg  "
        f"distance {cup['distance_m']:.3f} m  "
        f"cup x {cup['xy_m'][0]:.3f} m  y {cup['xy_m'][1]:.3f} m  "
        f"{height}"
        f"base held at {np.degrees(pan):+.2f} deg  "
        f"jerk residual {jerk}",
        flush=True)


def _bin_target(cup):
    """World point the ball has to pass through. None for a floor bin, which is scored on landing."""
    if 'z_m' not in cup:
        return None
    z = max(float(cup['z_m']), 0.02)
    return np.array([cup['xy_m'][0], cup['xy_m'][1], z], dtype=float)


def _report_line(index, total, cup, landing):
    prefix = f'throw {index}/{total}  ' if total else ''
    height = f"  height {cup['z_m']:.2f} m" if 'z_m' in cup else ''
    if landing is None:
        print(f"{prefix}bin {cup['distance_m']:.2f} m at {np.degrees(cup['theta_rad']):+.1f} deg{height}  "
              f"ball did not reach the floor")
        return
    landed = np.asarray(landing['position_m'], dtype=float)
    if 'target_miss_m' in landing:
        miss = float(landing['target_miss_m'])
    else:
        miss = float(np.linalg.norm(landed[:2] - cup['xy_m']))
    hit = 'in bin' if miss <= nom.BIN_RADIUS_M else 'outside bin'
    speed = landing['peak_joint_rad_s']
    joints = ', '.join(
        f'{label} {speed[i]:.2f}' for i, label in enumerate(JOINT_LABELS) if i in (1, 2, 3))
    print(
        f"{prefix}mujoco  landing x {landed[0]:.3f} m  y {landed[1]:.3f} m  z {landed[2]:.3f} m{height}  "
        f"miss {miss * 100:.1f} cm ({hit})  peak rad/s: {joints}",
        flush=True)


def show_throw(model, data, ids, viewer, cup, coeffs, calib, grip, jaw_speed, slow=1.0, hold_s=0.6):
    """One training sample in an already-open viewer. Returns False if the window was closed."""
    swing, error = mdp.commanded_swing(cup, coeffs, calib)
    if swing is None:
        print(f'skip: {error}')
        return True
    place_bin(model, data, cup['xy_m'], cup.get('z_m', 0.0))
    landing = play_swing(model, data, ids, viewer, swing, grip, jaw_speed, slow=slow, hold_s=hold_s,
                         target=_bin_target(cup))
    if landing == 'closed':
        return False
    _report_line(0, 0, cup, landing)
    return True


def watch(throws, seed, policy_path, slow, distance, theta, headless, z=None):
    rng = np.random.default_rng(seed)
    policy, calib, family = _policy_and_calib(policy_path, rng)
    height = policy.w1.shape[0] == 3
    template = nom._STATE['template']
    grip, jaw_speed = grip_command(template)
    cups = _cups(rng, throws, distance, theta, z, height)
    if family:
        print('Saved policy is the aimed v6 swing (no jerk residual).')
    else:
        print('Playing the learned jerk residual on lift, elbow, and wrist 1.')
    pace = 'at robot speed' if abs(slow - 1.0) < 1e-6 else f'{slow:g} times slower than the robot'
    print(f'{throws} throws into a 10 cm bin. The green marker is the bin. Playback is {pace}.')
    model, data, ids = load_scene()
    if headless:
        for index, cup in enumerate(cups, start=1):
            action, _ = policy.mean(cup)
            swing, error = mdp.commanded_swing(cup, action, calib)
            if swing is None:
                print(f'throw {index}/{throws}  failed: {error}')
                continue
            place_bin(model, data, cup['xy_m'], cup.get('z_m', 0.0))
            _policy_line(cup, action, swing)
            landing = play_swing(model, data, ids, None, swing, grip, jaw_speed, slow=1.0, hold_s=0.0,
                                 target=_bin_target(cup))
            _report_line(index, throws, cup, landing)
        return
    import mujoco.viewer
    with mujoco.viewer.launch_passive(model, data) as viewer:
        frame(viewer, template.get('camera'))
        for index, cup in enumerate(cups, start=1):
            if not viewer.is_running():
                break
            action, _ = policy.mean(cup)
            swing, error = mdp.commanded_swing(cup, action, calib)
            if swing is None:
                print(f'throw {index}/{throws}  failed: {error}')
                continue
            place_bin(model, data, cup['xy_m'], cup.get('z_m', 0.0))
            height = f"  height {cup['z_m']:.2f} m" if 'z_m' in cup else ''
            print(f'throw {index}/{throws}  aiming {cup["distance_m"]:.2f} m '
                  f'at {np.degrees(cup["theta_rad"]):+.1f} deg{height}')
            _policy_line(cup, action, swing)
            landing = play_swing(
                model, data, ids, viewer, swing, grip, jaw_speed, slow=slow, hold_s=1.2,
                target=_bin_target(cup))
            if landing == 'closed':
                break
            _report_line(index, throws, cup, landing)
        if viewer.is_running():
            print('Throws finished. Close the MuJoCo window to exit.')
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.05)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--throws', type=int, default=None)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--policy', type=Path, default=OUT)
    parser.add_argument('--slow', type=float, default=1.0, help='1 plays at robot speed; 2 is half speed')
    parser.add_argument('--distance', '--y', type=float, default=None,
                        help='How far the cup is from the base, in metres')
    parser.add_argument('--angle', '--theta', type=float, default=None,
                        help='Cup angle in degrees from the forward throw (+x)')
    parser.add_argument('--z', type=float, default=None,
                        help='Bin height above the floor, in metres. The height policy draws 0 to 2 when this is omitted')
    parser.add_argument('--headless', action='store_true')
    args = parser.parse_args()
    aimed = args.distance is not None or args.angle is not None or args.z is not None
    throws = args.throws if args.throws is not None else (1 if aimed else 5)
    watch(throws, args.seed, args.policy, args.slow, args.distance, args.angle, args.headless, args.z)


if __name__ == '__main__':
    main()
