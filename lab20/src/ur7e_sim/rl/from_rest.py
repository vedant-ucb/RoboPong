"""From-rest throw search for one bin.

The arm starts held at the cocked stance of the v6 swing for that bin, with zero joint speed.
The base is already on the aim angle for the bin and stays there. The action is a sine-series
jerk on lift, elbow, and wrist 1, plus the time the jaws open. Wrist 2 and wrist 3 stay put,
so the throw cannot slew sideways or spin the ball out of that plane. A zero action stays still.

The v6 swing is scored once as a check that the scorer still lands that known throw.
It is not given to the search as a starting action. With a GPU the search ranks contact
landings from MuJoCo Warp. `--cpu` ranks the drag flight instead.

    cd src/ur7e_sim
    .venv/bin/python -m rl.from_rest --distance 1.25 --theta 0 --iters 8 --batch 24
    DISPLAY=:1 .venv/bin/python -m rl.from_rest --play --slow 2
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from rl import nominal as nom
from ur7e_throw.robot_limits import PLAN_MARGIN, tool_point_velocity

OUT = Path(__file__).resolve().parents[1] / 'outputs' / 'rl'
HORIZON_S = 1.2
DT = 0.05
# Lift, elbow, wrist 1. The base is set to the bin and then held.
ACTIVE = np.array([1, 2, 3])
N_MODES = 4
JERK_SCALE = 28.0
JOINT_LIMIT = np.array([math.tau, math.tau, 2.792527, math.tau, math.tau, math.tau])
RELEASE_LO = 0.25
RELEASE_HI = 0.80


def _steps():
    count = int(round(HORIZON_S / DT)) + 1
    return count, np.arange(count) * DT


def _jerk(coeffs, times):
    """`coeffs` is (3 joints, n_modes) in rad/s^3."""
    duration = float(times[-1]) if times[-1] > 0 else DT
    jerk = np.zeros((len(times), len(ACTIVE)))
    for mode in range(N_MODES):
        shape = np.sin((mode + 1) * math.pi * times / duration)
        jerk += coeffs[:, mode] * shape[:, None]
    return jerk


def synthesize(q_ready, raw_coeffs):
    """Integrate the jerk from a hold, clip, then slow the swing if the flange exceeds 1.35 m/s.

    `raw_coeffs` is 3*N_MODES jerk units in [-1, 1], then one release fraction in [-1, 1].
    """
    q_ready = np.asarray(q_ready, dtype=float)
    raw = np.asarray(raw_coeffs, dtype=float)
    coeff = np.tanh(raw[:-1]).reshape(len(ACTIVE), N_MODES) * JERK_SCALE
    release_u = RELEASE_LO + (RELEASE_HI - RELEASE_LO) * (np.tanh(raw[-1]) + 1.0) * 0.5
    count, times = _steps()
    jerk = _jerk(coeff, times)
    q = np.repeat(q_ready[None, :], count, axis=0)
    qd = np.zeros_like(q)
    qdd = np.zeros_like(q)
    delta_q = np.zeros(len(ACTIVE))
    delta_qd = np.zeros(len(ACTIVE))
    delta_qdd = np.zeros(len(ACTIVE))
    for index, step in enumerate(jerk[:-1]):
        delta_q = delta_q + delta_qd * DT + 0.5 * delta_qdd * DT ** 2 + step * DT ** 3 / 6.0
        delta_qd = delta_qd + delta_qdd * DT + 0.5 * step * DT ** 2
        delta_qdd = delta_qdd + step * DT
        delta_qd = np.clip(delta_qd, -nom.JOINT_SPEED_RAD_S, nom.JOINT_SPEED_RAD_S)
        delta_qdd = np.clip(delta_qdd, -nom.JOINT_ACCEL_RAD_S2, nom.JOINT_ACCEL_RAD_S2)
        nxt = q_ready.copy()
        nxt[ACTIVE] = np.clip(q_ready[ACTIVE] + delta_q, -JOINT_LIMIT[ACTIVE], JOINT_LIMIT[ACTIVE])
        delta_q = nxt[ACTIVE] - q_ready[ACTIVE]
        q[index + 1] = nxt
        qd[index + 1, ACTIVE] = delta_qd
        qdd[index + 1, ACTIVE] = delta_qdd
    flange = np.array([
        float(np.linalg.norm(tool_point_velocity(q[i], qd[i], 0.0))) for i in range(count)])
    peak = float(np.max(flange)) if count else 0.0
    scale = 1.0
    if peak > nom.TOOL_SPEED_M_S:
        scale = nom.TOOL_SPEED_M_S * PLAN_MARGIN / peak
        qd = qd * scale
        qdd = qdd * scale ** 2
        jerk = jerk * scale ** 3
        times = times / scale
        flange = flange * scale
        peak = float(np.max(flange))
    release_index = int(np.clip(round(release_u * (count - 1)), 1, count - 2))
    return {
        'times': times,
        'q': q,
        'qd': qd,
        'qdd': qdd,
        'jerk': jerk,
        'release_index': release_index,
        'flange_peak_m_s': peak,
        'speed_scale': float(scale),
        'joint_peak_rad_s': float(np.max(np.abs(qd))),
        'accel_peak_rad_s2': float(np.max(np.abs(qdd))),
    }


class _Hold:
    """Stood-still command. The learned motion is stored as a delta on top of this."""

    def __init__(self, q0, duration, command_time):
        self.q0 = np.asarray(q0, dtype=float).copy()
        self.duration = float(duration)
        self.command_time = float(command_time)
        self.release_time = float(command_time)
        self.tcp = 0.2

    def state(self, t):
        return self.q0.copy(), np.zeros(6), np.zeros(6)


def as_swing(q_ready, motion):
    """The dict rl.watch plays: hold pose plus the learned joint delta."""
    q_ready = np.asarray(q_ready, dtype=float)
    release_t = float(motion['times'][motion['release_index']])
    return {
        'plan': _Hold(q_ready, float(motion['times'][-1]), release_t),
        'times': motion['times'],
        'delta_q': motion['q'] - q_ready,
        'delta_qd': motion['qd'],
        'delta_qdd': motion['qdd'],
        'plane_pan': float(q_ready[0]),
        'plane_wrist': q_ready[4:6].copy(),
    }


def _score(motion, target):
    from playground import drag_flight
    index = motion['release_index']
    position, velocity = nom._STATE['scene'].release_state(motion['q'][index], motion['qd'][index])
    landing, _ = drag_flight(position, velocity)
    miss = float(np.linalg.norm(np.asarray(landing[:2]) - np.asarray(target)))
    return {
        'ok': True,
        'miss_m': miss,
        'in_bin': miss <= nom.BIN_RADIUS_M,
        'landing_m': np.asarray(landing, dtype=float),
        'release_speed_m_s': float(np.linalg.norm(velocity)),
        'flange_peak_m_s': motion['flange_peak_m_s'],
        'speed_scale': motion['speed_scale'],
        'joint_peak_rad_s': motion['joint_peak_rad_s'],
        'accel_peak_rad_s2': motion['accel_peak_rad_s2'],
    }


def _worker(spec):
    motion = synthesize(spec['q_ready'], spec['coeffs'])
    row = _score(motion, spec['target'])
    row['coeffs'] = spec['coeffs']
    return row


def _v6_miss(cup, calib):
    """Drag landing of the planar family swing, and the cocked pose with the base aimed."""
    del calib
    from playground import drag_flight
    from rl.mdp import plane_basis

    basis, error = plane_basis(cup['distance_m'])
    if basis is None:
        return None, error
    pan = basis['pan'] + (cup['theta_rad'] - basis['azimuth'])
    index = basis['release_index']
    q_rel = basis['q'][index].copy()
    q_rel[0] = pan
    position, velocity = nom._STATE['scene'].release_state(q_rel, basis['qd'][index])
    landing, _ = drag_flight(position, velocity)
    landing = np.asarray(landing, dtype=float)
    q0 = basis['q'][0].copy()
    q0[0] = pan
    return {
        'miss_m': float(np.linalg.norm(landing[:2] - cup['xy_m'])),
        'landing_m': landing,
        'q_ready': q0,
        'flange_peak_m_s': basis['flange_peak_m_s'],
    }, None


def _summarize(rows):
    miss = np.array([row['miss_m'] for row in rows])
    return {
        'best_cm': float(np.min(miss) * 100),
        'median_cm': float(np.median(miss) * 100),
        'in_bin': int(np.sum(miss <= nom.BIN_RADIUS_M)),
        'n': int(miss.size),
        'max_flange_m_s': float(max(row['flange_peak_m_s'] for row in rows)),
        'max_joint_rad_s': float(max(row['joint_peak_rad_s'] for row in rows)),
        'max_accel_rad_s2': float(max(row['accel_peak_rad_s2'] for row in rows)),
        'slowed': int(sum(row['speed_scale'] < 0.999 for row in rows)),
    }


def _contact_rows(motions, coeffs, target, grip, jaw_speed):
    """Score a batch with the GPU contact rollout. `miss_m` is the floor landing."""
    from rl.warp_rollout import score_throws
    landings = score_throws(list(motions), grip, jaw_speed)
    rows = []
    target = np.asarray(target, dtype=float)
    for motion, coeff, landing in zip(motions, coeffs, landings):
        index = motion['release_index']
        _, velocity = nom._STATE['scene'].release_state(motion['q'][index], motion['qd'][index])
        if landing is None:
            miss = 10.0
            landing_m = np.full(3, np.nan)
        else:
            landing_m = np.asarray(landing, dtype=float)
            miss = float(np.linalg.norm(landing_m[:2] - target))
        rows.append({
            'ok': landing is not None,
            'miss_m': miss,
            'in_bin': miss <= nom.BIN_RADIUS_M,
            'landing_m': landing_m,
            'release_speed_m_s': float(np.linalg.norm(velocity)),
            'flange_peak_m_s': motion['flange_peak_m_s'],
            'speed_scale': motion['speed_scale'],
            'joint_peak_rad_s': motion['joint_peak_rad_s'],
            'accel_peak_rad_s2': motion['accel_peak_rad_s2'],
            'coeffs': np.asarray(coeff, dtype=float),
        })
    return rows


def search(cup, calib, q_ready, iters, batch, workers, seed, minutes=None, on_iter=None, use_gpu=None):
    import multiprocessing as mp
    from rl.warp_rollout import gpu_ready
    if use_gpu is None:
        use_gpu = gpu_ready()
    rng = np.random.default_rng(seed)
    width = len(ACTIVE) * N_MODES + 1
    mean = np.zeros(width)
    std = np.full(width, 0.35)
    pool = None
    grip = jaw_speed = None
    if use_gpu:
        from play_fitted import grip_command
        nom.init_worker()
        grip, jaw_speed = grip_command(nom._STATE['template'])
        print('Scoring landings with MuJoCo Warp contact on the GPU.', flush=True)
    else:
        pool = mp.get_context('spawn').Pool(workers, initializer=nom.init_worker)
        print('Scoring landings with the CPU drag flight.', flush=True)
    history = []
    best = None
    started = time.perf_counter()
    deadline = None if minutes is None else started + minutes * 60.0
    step = 0
    try:
        while True:
            if deadline is None and step >= iters:
                break
            if deadline is not None and step > 0 and time.perf_counter() >= deadline:
                break
            draw = mean + std * rng.normal(size=(batch, width))
            if use_gpu:
                motions = [synthesize(q_ready, row) for row in draw]
                rows = _contact_rows(motions, draw, cup['xy_m'], grip, jaw_speed)
            else:
                jobs = [{'q_ready': q_ready, 'coeffs': row, 'target': cup['xy_m']} for row in draw]
                rows = pool.map(_worker, jobs)
            summary = _summarize(rows)
            step += 1
            summary['iter'] = step
            summary['elapsed_s'] = round(time.perf_counter() - started, 1)
            history.append(summary)
            elite = sorted(rows, key=lambda row: row['miss_m'])[:max(4, batch // 4)]
            elite_w = np.array([row['coeffs'] for row in elite])
            mean = elite_w.mean(axis=0)
            std = elite_w.std(axis=0) + 0.05
            champion = elite[0]
            if best is None or champion['miss_m'] < best['miss_m']:
                best = dict(champion)
                best['motion_coeffs'] = np.array(champion['coeffs'], dtype=float)
                best['scorer'] = 'mjwarp_contact' if use_gpu else 'drag'
            print(f"  iter {step:04d}  {summary['elapsed_s'] / 60:.1f} min: "
                  f"batch best {summary['best_cm']:.1f} cm  "
                  f"median {summary['median_cm']:.1f} cm  in bin {summary['in_bin']}/{summary['n']}  "
                  f"kept {best['miss_m'] * 100:.1f} cm  "
                  f"flange ≤ {summary['max_flange_m_s']:.2f} m/s  "
                  f"slowed {summary['slowed']}/{summary['n']}",
                  flush=True)
            if on_iter is not None and best is not None:
                on_iter(best, history)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    motion = synthesize(q_ready, best['motion_coeffs'])
    best['motion'] = motion
    return best, history, mean


def _cup(distance, theta_deg):
    theta = math.radians(theta_deg)
    return {
        'distance_m': float(distance),
        'theta_rad': theta,
        'xy_m': np.array([float(distance) * math.cos(theta), float(distance) * math.sin(theta)]),
    }


def _calib():
    distances = (0.90, 1.25, 1.60)
    return {
        'distance_m': np.array(distances),
        'bias_rad': np.array([nom.measure_bias(d) for d in distances]),
    }


def _save(cup, v6, zero, best, history):
    OUT.mkdir(parents=True, exist_ok=True)
    motion = best['motion']
    np.savez(
        OUT / 'from_rest.npz',
        q_ready=v6['q_ready'], coeffs=best['motion_coeffs'],
        times=motion['times'], q=motion['q'], qd=motion['qd'], qdd=motion['qdd'],
        release_index=np.array(motion['release_index']),
        distance_m=np.array(cup['distance_m']), theta_rad=np.array(cup['theta_rad']))
    report = {
        'distance_m': cup['distance_m'],
        'theta_deg': math.degrees(cup['theta_rad']),
        'v6_drag_miss_cm': v6['miss_m'] * 100,
        'v6_flange_m_s': v6['flange_peak_m_s'],
        'hold_still_miss_cm': zero['miss_m'] * 100,
        'scorer': best.get('scorer', 'drag'),
        'best_drag_miss_cm': None if best.get('scorer') == 'mjwarp_contact' else best['miss_m'] * 100,
        'best_contact_miss_cm': best['miss_m'] * 100 if best.get('scorer') == 'mjwarp_contact' else None,
        'best_in_bin': bool(best['in_bin']),
        'best_release_speed_m_s': best['release_speed_m_s'],
        'best_flange_m_s': best['flange_peak_m_s'],
        'best_joint_rad_s': best['joint_peak_rad_s'],
        'best_accel_rad_s2': best['accel_peak_rad_s2'],
        'best_speed_scale': best['speed_scale'],
        'best_landing_m': best['landing_m'].tolist(),
        'history': history,
    }
    (OUT / 'from_rest_report.json').write_text(json.dumps(report, indent=2))
    return report


def _load_npz(path):
    last = None
    for _ in range(8):
        try:
            with np.load(path) as saved:
                return {key: np.array(saved[key]) for key in saved.files}
        except Exception as exc:
            last = exc
            time.sleep(0.05)
    raise SystemExit(f'could not read {path}: {last}')


def _play_batch(npz_path, slow, count):
    """Play `count` swings around the saved best, using the search's noise floor."""
    import mujoco.viewer
    from play_fitted import grip_command
    from rl.watch import frame, load_scene, place_bin, play_swing

    saved = _load_npz(npz_path)
    center = saved['coeffs']
    expected = len(ACTIVE) * N_MODES + 1
    if center.size != expected:
        raise SystemExit(
            f'{npz_path} has {center.size} coefficients. The planar search uses {expected} '
            '(lift, elbow, wrist 1, and the release time). Run the search again.')
    draws = center + 0.05 * np.random.default_rng(1).normal(size=(count, center.size))
    draws[0] = center
    q_ready = saved['q_ready']
    cup = _cup(float(saved['distance_m']), math.degrees(float(saved['theta_rad'])))
    nom.init_worker()
    grip, jaw_speed = grip_command(nom._STATE['template'])
    swings = []
    for index, coeffs in enumerate(draws, start=1):
        motion = synthesize(q_ready, coeffs)
        score = _score(motion, cup['xy_m'])
        swings.append(as_swing(q_ready, motion))
        hit = 'in bin' if score['in_bin'] else 'outside'
        print(f"batch {index:02d}/{count}  drag miss {score['miss_m'] * 100:.1f} cm ({hit})  "
              f"release {score['release_speed_m_s']:.2f} m/s  "
              f"flange {score['flange_peak_m_s']:.2f} m/s", flush=True)
    model, data, ids = load_scene()
    with mujoco.viewer.launch_passive(model, data) as viewer:
        frame(viewer, nom._STATE['template'].get('camera'))
        for index, swing in enumerate(swings, start=1):
            if not viewer.is_running():
                break
            place_bin(model, data, cup['xy_m'])
            print(f'playing {index}/{count}', flush=True)
            landing = play_swing(
                model, data, ids, viewer, swing, grip, jaw_speed, slow=slow, hold_s=0.4)
            if landing == 'closed':
                break
        if viewer.is_running():
            print('Batch finished. Close the MuJoCo window to exit.')
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.05)


def _play(npz_path, slow, headless):
    from play_fitted import grip_command
    from rl.watch import load_scene, frame, play_swing
    saved = np.load(npz_path)
    q_ready = saved['q_ready']
    motion = {
        'times': saved['times'], 'q': saved['q'], 'qd': saved['qd'], 'qdd': saved['qdd'],
        'release_index': int(saved['release_index']),
    }
    swing = as_swing(q_ready, motion)
    cup = _cup(float(saved['distance_m']), math.degrees(float(saved['theta_rad'])))
    nom.init_worker()
    grip, jaw_speed = grip_command(nom._STATE['template'])
    model, data, ids = load_scene()
    from rl.watch import place_bin
    place_bin(model, data, cup['xy_m'])
    if headless:
        landing = play_swing(model, data, ids, None, swing, grip, jaw_speed, slow=1.0, hold_s=0.0)
        return landing, cup
    import mujoco.viewer
    import time
    with mujoco.viewer.launch_passive(model, data) as viewer:
        frame(viewer, nom._STATE['template'].get('camera'))
        place_bin(model, data, cup['xy_m'])
        landing = play_swing(model, data, ids, viewer, swing, grip, jaw_speed, slow=slow, hold_s=1.5)
        if viewer.is_running():
            print('Throw finished. Close the MuJoCo window to exit.')
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.05)
    return landing, cup


def train(distance, theta_deg, iters, batch, workers, seed, minutes=None, use_gpu=None):
    nom.init_worker()
    cup = _cup(distance, theta_deg)
    calib = _calib()
    v6, error = _v6_miss(cup, calib)
    if v6 is None:
        raise SystemExit(error)
    zero = _worker({'q_ready': v6['q_ready'], 'coeffs': np.zeros(len(ACTIVE) * N_MODES + 1), 'target': cup['xy_m']})
    print(f"Bin {cup['distance_m']:.2f} m at {theta_deg:+.1f} deg. "
          f"The base is held at the aim angle. The search moves lift, elbow, and wrist 1.")
    print(f"  drag check, planar swing: {v6['miss_m'] * 100:.2f} cm, "
          f"flange {v6['flange_peak_m_s']:.2f} m/s")
    print(f"  drag check, hold still: {zero['miss_m'] * 100:.1f} cm, "
          f"release speed {zero['release_speed_m_s']:.3f} m/s", flush=True)
    from rl.warp_rollout import gpu_ready
    if use_gpu is None:
        use_gpu = gpu_ready()
    elif use_gpu and not gpu_ready():
        print('No CUDA device. Scoring the drag flight on CPU.', flush=True)
        use_gpu = False
    if use_gpu:
        from play_fitted import grip_command
        from rl.mdp import commanded_swing, n_coeffs
        grip, jaw_speed = grip_command(nom._STATE['template'])
        family, family_error = commanded_swing(cup, np.zeros(n_coeffs()), calib)
        if family is None:
            raise SystemExit(family_error)
        held = synthesize(v6['q_ready'], np.zeros(len(ACTIVE) * N_MODES + 1))
        family_row, held_row = _contact_rows(
            [family, held],
            [np.zeros(len(ACTIVE) * N_MODES), np.zeros(len(ACTIVE) * N_MODES + 1)],
            cup['xy_m'], grip, jaw_speed)
        print(f"  contact check, v6 swing: {family_row['miss_m'] * 100:.2f} cm")
        print(f"  contact check, hold still: {held_row['miss_m'] * 100:.1f} cm", flush=True)
    if minutes is not None:
        print(f"Running for {minutes:.0f} min. The best swing is rewritten after each iteration.", flush=True)

    def _checkpoint(champion, history):
        motion = synthesize(v6['q_ready'], champion['motion_coeffs'])
        snapshot = dict(champion)
        snapshot['motion'] = motion
        _save(cup, v6, zero, snapshot, history)

    best, history, _ = search(
        cup, calib, v6['q_ready'], iters, batch, workers, seed,
        minutes=minutes, on_iter=_checkpoint if minutes else None, use_gpu=use_gpu)
    report = _save(cup, v6, zero, best, history)
    scored = report['best_contact_miss_cm'] if report['scorer'] == 'mjwarp_contact' else report['best_drag_miss_cm']
    label = 'contact miss' if report['scorer'] == 'mjwarp_contact' else 'drag miss'
    print(f"Best from-rest swing: {label} {scored:.1f} cm, "
          f"release {report['best_release_speed_m_s']:.2f} m/s, "
          f"flange {report['best_flange_m_s']:.2f} m/s, "
          f"speed scale {report['best_speed_scale']:.2f}")
    print(f"Wrote {OUT / 'from_rest.npz'}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--distance', type=float, default=1.25)
    parser.add_argument('--theta', type=float, default=0.0, help='Bin angle in degrees')
    parser.add_argument('--iters', type=int, default=8)
    parser.add_argument('--minutes', type=float, default=None,
                        help='Keep iterating until this many minutes have elapsed')
    parser.add_argument('--batch', type=int, default=24)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--play', action='store_true', help='Play the saved from-rest swing and exit')
    parser.add_argument('--play-batch', type=int, nargs='?', const=24, default=None,
                        help='Play this many swings around the saved best (default 24, one batch)')
    parser.add_argument('--slow', type=float, default=2.0)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--cpu', action='store_true', help='Score the drag flight on CPU instead of MuJoCo Warp')
    args = parser.parse_args()
    if args.play_batch is not None:
        _play_batch(OUT / 'from_rest.npz', args.slow, args.play_batch)
        return
    if args.play:
        landing, cup = _play(OUT / 'from_rest.npz', args.slow, args.headless)
        if isinstance(landing, dict):
            miss = float(np.linalg.norm(landing['position_m'][:2] - cup['xy_m']))
            print(f"contact landing miss {miss * 100:.1f} cm at "
                  f"{['%.3f' % v for v in landing['position_m']]}")
        return
    train(args.distance, args.theta, args.iters, args.batch, args.workers, args.seed,
          minutes=args.minutes, use_gpu=not args.cpu)


if __name__ == '__main__':
    main()
