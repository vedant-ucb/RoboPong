"""Train the NP-Throw jerk residual.

    cd src/ur7e_sim
    .venv/bin/python -m rl.train --iters 12 --batch 24
    .venv/bin/python -m rl.train --cpu --workers 8 --iters 12 --batch 24
    .venv/bin/python -m rl.train --height --minutes 45 --batch 24

`--height` trains a second policy. The bin keeps its distance and angle, and its height is
drawn from the floor up to 2 m. That policy is written to outputs/rl_z and the floor policy
in outputs/rl is left alone. The capped swing cannot loft a ball much past 1.5 m, so the
prior aims at the highest arc it can and targets above that are misses.

The policy is a small Gaussian over the jerk coefficients in rl/mdp.py. Zero mean is the
v6 swing aimed at the cup, so the first samples stay near a throw that already lands close.
With a GPU, each batch is a MuJoCo Warp contact rollout and the return is the landing
miss. `--cpu` runs that same contact grasp on a process pool, one throw per worker.
`--minutes 30` keeps going until half an hour has passed. `--resume` loads
outputs/rl/policy.npz and keeps training that residual. The previous file is copied to
policy_45min.npz, and it is replaced only when the same holdout cups land closer.

`--show` opens the cell and plays one sampled throw after each iteration. The rest of the
batch stays headless. Close the window to keep training without it. To watch the saved
policy without training, use `python -m rl.watch`.
"""
import argparse
import json
import math
import multiprocessing as mp
import shutil
import time
from pathlib import Path

import numpy as np

from rl import mdp, nominal as nom

OUT = Path(__file__).resolve().parents[1] / 'outputs' / 'rl'
OUT_Z = Path(__file__).resolve().parents[1] / 'outputs' / 'rl_z'


class Policy:
    """Maps (distance, angle) or (distance, angle, height) to the 12 jerk coefficients.

    The last layer starts at zero, so the first throw is the family swing.
    """

    def __init__(self, rng, n_in=2):
        width = mdp.n_coeffs()
        self.w1 = rng.normal(0.0, 0.1, size=(n_in, 32))
        self.b1 = np.zeros(32)
        self.w2 = np.zeros((32, width))
        self.b2 = np.zeros(width)
        self.log_std = np.array(-3.0)  # std about 0.05, local to a swing that already lands close

    def _features(self, cup):
        # The base angle is free (see nominal.policy_theta); the network sees it in its band.
        values = [(cup['distance_m'] - 1.25) / 0.45, nom.policy_theta(cup['theta_rad']) / 0.20]
        if self.w1.shape[0] == 3:
            values.append((float(cup.get('z_m', 0.0)) - 1.0) / 1.0)
        return np.array(values, dtype=float)

    def mean(self, cup):
        x = self._features(cup)
        hidden = np.tanh(x @ self.w1 + self.b1)
        return np.tanh(hidden @ self.w2 + self.b2), hidden

    def sample(self, cup, rng):
        mean, hidden = self.mean(cup)
        noise = rng.normal(size=mean.shape)
        action = mean + math.exp(float(self.log_std)) * noise
        return action, mean, hidden, noise

    def update(self, batch, lr=0.005):
        if len(batch) < 2:
            return
        returns = np.array([row['return'] for row in batch])
        advantage = (returns - returns.mean()) / (returns.std() + 1e-6)
        std = math.exp(float(self.log_std))
        grad = {name: np.zeros_like(value) for name, value in (
            ('w1', self.w1), ('b1', self.b1), ('w2', self.w2), ('b2', self.b2))}
        grad_std = 0.0
        for row, adv in zip(batch, advantage):
            mean, hidden = row['mean'], row['hidden']
            action = row['action']
            g_mean = adv * (action - mean) / std ** 2
            g_pre = g_mean * (1.0 - mean ** 2)
            grad['w2'] += np.outer(hidden, g_pre)
            grad['b2'] += g_pre
            g_hidden = (g_pre @ self.w2.T) * (1.0 - hidden ** 2)
            x = self._features(row['cup'])
            grad['w1'] += np.outer(x, g_hidden)
            grad['b1'] += g_hidden
            grad_std += adv * (float(np.sum(((action - mean) / std) ** 2)) - mean.size)
        scale = lr / len(batch)
        self.w1 += scale * grad['w1']
        self.b1 += scale * grad['b1']
        self.w2 += scale * grad['w2']
        self.b2 += scale * grad['b2']
        self.log_std += scale * grad_std
        self.log_std = np.clip(self.log_std, -3.0, -0.5)


_CONTACT = {}


def _contact_init():
    """One MuJoCo model per worker. The throw is the same contact grasp as the viewer."""
    nom.init_worker()
    from hande_model import load_scene
    from play_fitted import _ids, grip_command
    model, data = load_scene()
    grip, jaw_speed = grip_command(nom._STATE['template'])
    _CONTACT['model'] = model
    _CONTACT['data'] = data
    _CONTACT['ids'] = _ids(model)
    _CONTACT['grip'] = grip
    _CONTACT['jaw_speed'] = jaw_speed


def _pool(workers):
    ctx = mp.get_context('spawn')
    return ctx.Pool(workers, initializer=_contact_init)


def _finish(pool):
    pool.close()
    pool.join()


def bin_reward(miss_m):
    """1.00 when the ball lands in the bin, 1.25 on the centre. A miss is negative."""
    radius = nom.CUP_RADIUS_M
    if miss_m <= radius:
        return 1.0 + 0.25 * (1.0 - miss_m / radius)
    return -min(miss_m / max(radius, 1e-6), 4.0)


def _contact_episode(spec):
    """One planar swing. A floor bin is scored where the ball lands; a raised bin by the closest pass."""
    from rl.watch import _bin_target, play_swing
    cup = spec['cup']
    swing, error = mdp.commanded_swing(cup, spec['coeffs'], spec['calib'])
    if swing is None:
        return {'ok': False, 'error': error, 'cup': cup, 'miss_m': 10.0, 'return': -4.0}
    target = _bin_target(cup)
    landing = play_swing(
        _CONTACT['model'], _CONTACT['data'], _CONTACT['ids'], None, swing,
        _CONTACT['grip'], _CONTACT['jaw_speed'], hold_s=0.0, target=target)
    if not isinstance(landing, dict):
        return {'ok': False, 'error': 'no landing', 'cup': cup, 'miss_m': 10.0, 'return': -4.0}
    if target is None:
        miss = float(np.linalg.norm(landing['position_m'][:2] - cup['xy_m']))
    else:
        miss = float(landing.get('target_miss_m', 10.0))
    return {
        'ok': True,
        'cup': cup,
        'miss_m': miss,
        'in_cup': miss <= nom.CUP_RADIUS_M,
        'return': bin_reward(miss),
        'landing_m': np.asarray(landing['position_m'], dtype=float),
        'joint_peak_rad_s': float(np.max(np.abs(swing['qd']))),
        'accel_peak_rad_s2': float(np.max(np.abs(swing['qdd']))),
    }


def _worker(spec):
    if spec.get('kind') == 'bias':
        return nom.measure_bias(spec['distance'])
    return _contact_episode(spec)


def _misses(rows):
    good = [row for row in rows if isinstance(row, dict) and row.get('ok')]
    if not good:
        return None
    miss = np.array([row['miss_m'] for row in good])
    return {
        'n': int(miss.size),
        'median_cm': float(np.median(miss) * 100),
        'in_cup': float(np.mean(miss <= nom.CUP_RADIUS_M)),
        'max_joint_rad_s': float(max(row.get('joint_peak_rad_s', 0.0) for row in good)),
        'max_accel_rad_s2': float(max(row.get('accel_peak_rad_s2', 0.0) for row in good)),
        'binned': int(sum(bool(row.get('in_cup')) for row in good)),
        'reward_mean': float(np.mean([row['return'] for row in good])),
    }


def _snapshot(policy):
    return {
        'w1': np.array(policy.w1, copy=True),
        'b1': np.array(policy.b1, copy=True),
        'w2': np.array(policy.w2, copy=True),
        'b2': np.array(policy.b2, copy=True),
        'log_std': np.array(policy.log_std, copy=True),
    }


def _restore(policy, snap):
    policy.w1[:] = snap['w1']
    policy.b1[:] = snap['b1']
    policy.w2[:] = snap['w2']
    policy.b2[:] = snap['b2']
    policy.log_std = np.array(snap['log_std'], copy=True)


def _install(policy, path):
    weights = np.load(path)
    try:
        policy.w1[:] = weights['w1']
        policy.b1[:] = weights['b1']
        policy.w2[:] = weights['w2']
        policy.b2[:] = weights['b2']
        policy.log_std = np.array(weights['log_std'], dtype=float)
    finally:
        weights.close()


def _improved(candidate, baseline):
    """More balls in the bin, or the same count with a smaller median miss."""
    if candidate is None:
        return False
    if baseline is None:
        return True
    if candidate['in_cup'] != baseline['in_cup']:
        return candidate['in_cup'] > baseline['in_cup']
    return candidate['median_cm'] < baseline['median_cm']


def _print_miss(label, summary):
    if summary is None:
        print(f'{label}: no landing')
        return
    print(f"{label}: binned {summary['binned']}/{summary['n']}  "
          f"reward mean {summary['reward_mean']:+.3f}  "
          f"median miss {summary['median_cm']:.2f} cm  "
          f"joint ≤ {summary['max_joint_rad_s']:.2f} rad/s  "
          f"accel ≤ {summary['max_accel_rad_s2']:.1f} rad/s^2", flush=True)


def _eval(pool, policy, cups, calib, rng):
    jobs = []
    cache = []
    for cup in cups:
        if policy is None:
            action = np.zeros(mdp.n_coeffs())
            mean, hidden = action, np.zeros(32)
        else:
            action, mean, hidden, _ = policy.sample(cup, rng)
        jobs.append({'cup': cup, 'coeffs': action, 'calib': calib})
        cache.append({'cup': cup, 'action': action, 'mean': mean, 'hidden': hidden})
    rows = pool.map(_worker, jobs)
    for row, extra in zip(rows, cache):
        row.update(extra)
    return rows


def _open_viewer():
    """Cell window for --show. None if the display will not open."""
    import mujoco.viewer

    from play_fitted import grip_command
    from rl.watch import frame, load_scene

    nom.init_worker()
    try:
        model, data, ids = load_scene()
        viewer_cm = mujoco.viewer.launch_passive(model, data)
        viewer = viewer_cm.__enter__()
    except Exception as exc:
        print(f'No viewer ({exc}). Training continues without a window.')
        return None
    frame(viewer, nom._STATE['template'].get('camera'))
    grip, jaw_speed = grip_command(nom._STATE['template'])
    return {
        'cm': viewer_cm, 'viewer': viewer, 'model': model, 'data': data, 'ids': ids,
        'grip': grip, 'jaw_speed': jaw_speed,
    }


def _show_sample(view, row, calib, step):
    from rl.watch import show_throw
    if view is None or not view['viewer'].is_running():
        return False
    cup = row['cup']
    height = f", height {cup['z_m']:.2f} m" if 'z_m' in cup else ''
    print(f"  viewer: iter {step:02d} sample, "
          f"{cup['distance_m']:.2f} m at {np.degrees(cup['theta_rad']):+.1f} deg{height}")
    alive = show_throw(
        view['model'], view['data'], view['ids'], view['viewer'], cup, row['action'], calib,
        view['grip'], view['jaw_speed'])
    return alive and view['viewer'].is_running()


def _close_viewer(view, hold):
    if view is None:
        return
    import time
    viewer = view['viewer']
    if hold and viewer.is_running():
        print('Training finished. Close the MuJoCo window to exit.')
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.05)
    view['cm'].__exit__(None, None, None)


def _eval_gpu(policy, cups, calib, rng, grip, jaw_speed):
    """One contact landing per cup. The return is the negative miss, in metres."""
    from rl.warp_rollout import score_throws
    swings = []
    metas = []
    for cup in cups:
        if policy is None:
            action = np.zeros(mdp.n_coeffs())
            mean, hidden = action, np.zeros(32)
        else:
            action, mean, hidden, _ = policy.sample(cup, rng)
        swing, error = mdp.commanded_swing(cup, action, calib)
        swings.append(swing)
        metas.append({
            'cup': cup, 'action': action, 'mean': mean, 'hidden': hidden,
            'error': error, 'swing': swing,
        })
    present = [(index, swing) for index, swing in enumerate(swings) if swing is not None]
    landings = [None] * len(swings)
    if present:
        scored = score_throws([swing for _, swing in present], grip, jaw_speed)
        for (index, _), landing in zip(present, scored):
            landings[index] = landing
    rows = []
    for meta, landing in zip(metas, landings):
        row = dict(meta)
        swing = meta['swing']
        if swing is None or landing is None:
            row.update(ok=False, error=meta['error'] or 'no landing', miss_m=10.0)
            row['return'] = -4.0
        else:
            miss = float(np.linalg.norm(np.asarray(landing[:2]) - meta['cup']['xy_m']))
            row.update(
                ok=True, miss_m=miss, in_cup=miss <= nom.CUP_RADIUS_M,
                landing_m=np.asarray(landing, dtype=float),
                joint_peak_rad_s=float(np.max(np.abs(swing['qd']))),
                accel_peak_rad_s2=float(np.max(np.abs(swing['qdd']))),
            )
            row['return'] = bin_reward(miss)
        rows.append(row)
    return rows


def train(workers, iters, batch, seed, show=False, use_gpu=None, minutes=None, height=False,
          resume=False):
    from rl.warp_rollout import gpu_ready
    out = OUT_Z if height else OUT
    if height:
        # The raised bin is scored on the contact flight. The GPU scorer only records the floor landing.
        use_gpu = False
    if use_gpu is None:
        use_gpu = gpu_ready()
    elif use_gpu and not gpu_ready():
        print('No CUDA device. Scoring contact on the CPU pool.')
        use_gpu = False
    rng = np.random.default_rng(seed)
    policy = Policy(rng, n_in=3 if height else 2)
    prior_iters = 0
    if resume:
        resume_path = out / 'policy.npz'
        if not resume_path.is_file():
            raise SystemExit(f'No checkpoint to resume at {resume_path}')
        backup = out / 'policy_45min.npz'
        if not backup.is_file():
            shutil.copy2(resume_path, backup)
            report_path = out / 'report.json'
            if report_path.is_file():
                shutil.copy2(report_path, out / 'report_45min.json')
        if (out / 'report.json').is_file():
            try:
                prior_iters = int(json.loads((out / 'report.json').read_text()).get('iterations', 0))
            except (json.JSONDecodeError, TypeError, ValueError):
                prior_iters = 0
        _install(policy, resume_path)
        print(f'Resuming the saved jerk residual from {resume_path}. '
              f'The 45-minute file stays at {backup}.', flush=True)
    where = 'MuJoCo Warp contact on the GPU' if use_gpu else f'CPU contact, {workers} workers'
    print('NP-Throw jerk residual. Policy rate 20 Hz, lift, elbow, and wrist 1. '
          'The base stays at the aim angle, and wrist 2 and wrist 3 stay put. '
          f'Flange cap {nom.TOOL_SPEED_M_S:.2f} m/s, '
          f'joint speed {nom.JOINT_SPEED_RAD_S:.2f} rad/s, '
          f'joint accel {nom.JOINT_ACCEL_RAD_S2:.1f} rad/s^2. '
          f'Scoring with {where}.')
    print('Reward +1.00 for a ball in the bin, +1.25 at the centre. A miss is negative, '
          'down to -4. The line to follow is "reward".', flush=True)
    if height:
        print(f'Height policy. Bin centre is drawn from {nom.Z_MIN_M:.0f} m to {nom.Z_MAX_M:.0f} m '
              f'above the floor. The capped swing tops out near {nom.HEIGHT_BLEND_M:.1f} m, so a higher '
              'bin is out of reach and the prior aims at that highest arc. '
              f'Writing to {out}.', flush=True)
    log_path = out / 'reward_log.txt'
    out.mkdir(parents=True, exist_ok=True)
    if resume and log_path.is_file():
        with log_path.open('a') as handle:
            handle.write(f'\n# resume from iter {prior_iters}\n')
    else:
        log_path.write_text(
            'iter  minutes  binned  reward_mean  reward_best  median_miss_cm\n')
    pool = None if use_gpu else _pool(workers)
    grip = jaw_speed = None
    if use_gpu:
        from play_fitted import grip_command
        nom.init_worker()
        grip, jaw_speed = grip_command(nom._STATE['template'])
    view = None
    try:
        distances = (0.90, 1.25, 1.60)
        if use_gpu:
            bias = [nom.measure_bias(d) for d in distances]
        else:
            bias = pool.map(_worker, [{'kind': 'bias', 'distance': d} for d in distances])
        calib = {'distance_m': np.array(distances), 'bias_rad': np.array(bias, dtype=float)}
        for distance, angle in zip(distances, bias):
            print(f'  aim bias at {distance:.2f} m: {math.degrees(angle):+.2f} deg')
        if show:
            view = _open_viewer()
            if view is not None:
                print('Viewer open. One sampled throw plays after each iteration.')
        holdout = [nom.sample_cup(rng, height=height) for _ in range(16)]
        nominal_rows = (_eval_gpu(None, holdout, calib, rng, grip, jaw_speed) if use_gpu
                         else _eval(pool, None, holdout, calib, rng))
        nominal = _misses(nominal_rows)
        _print_miss('family swing, no jerk residual', nominal)

        def _mean_holdout():
            rows = (_eval_gpu(_Mean(policy), holdout, calib, rng, grip, jaw_speed) if use_gpu
                    else _eval(pool, _Mean(policy), holdout, calib, rng))
            return _misses(rows)

        baseline = _mean_holdout() if resume else None
        if resume:
            _print_miss('loaded residual on these cups', baseline)
        best_summary = baseline
        best_weights = _snapshot(policy)
        improved = False
        started = time.perf_counter()
        step = prior_iters
        seen = 0
        while True:
            if minutes is None and seen >= iters:
                break
            if minutes is not None and (time.perf_counter() - started) >= minutes * 60.0:
                break
            cups = [nom.sample_cup(rng, height=height) for _ in range(batch)]
            rows = (_eval_gpu(policy, cups, calib, rng, grip, jaw_speed) if use_gpu
                     else _eval(pool, policy, cups, calib, rng))
            usable = [row for row in rows if row.get('ok')]
            policy.update(usable)
            rewards = [row['return'] for row in usable]
            binned = sum(1 for row in usable if row.get('in_cup'))
            elapsed = time.perf_counter() - started
            median_cm = float(np.median([row['miss_m'] for row in usable]) * 100) if usable else float('nan')
            mean_reward = float(np.mean(rewards)) if rewards else float('nan')
            best_reward = float(np.max(rewards)) if rewards else float('nan')
            line = (f"reward  iter {step + 1:04d}  {elapsed / 60:.1f} min  "
                    f"binned {binned}/{len(usable)}  "
                    f"reward mean {mean_reward:+.3f}  best {best_reward:+.3f}  "
                    f"median miss {median_cm:.2f} cm")
            print(line, flush=True)
            with log_path.open('a') as handle:
                handle.write(
                    f"{step + 1:04d}  {elapsed / 60:.2f}  {binned}/{len(usable)}  "
                    f"{mean_reward:+.3f}  {best_reward:+.3f}  {median_cm:.2f}\n")
            if view is not None and usable:
                typical = min(usable, key=lambda row: abs(row['miss_m'] - np.median(
                    [item['miss_m'] for item in usable])))
                if not _show_sample(view, typical, calib, step + 1):
                    print('Viewer closed. The remaining iterations stay headless.')
                    _close_viewer(view, hold=False)
                    view = None
            step += 1
            seen += 1
            if resume and seen % 50 == 0:
                check = _mean_holdout()
                _print_miss(f'holdout mean action at iter {step}', check)
                if _improved(check, best_summary):
                    best_summary = check
                    best_weights = _snapshot(policy)
                    improved = True
                    print('This residual beat the previous holdout. It is the one that will be saved.',
                          flush=True)
        learned = _mean_holdout()
        _print_miss('learned mean action on the same cups', learned)
        saved = 'jerk_residual'
        if resume:
            if _improved(learned, best_summary):
                best_summary = learned
                best_weights = _snapshot(policy)
                improved = True
            _restore(policy, best_weights)
            learned = best_summary
            if improved:
                print('Kept the continued residual. It beat the loaded checkpoint on the holdout.',
                      flush=True)
            else:
                saved = 'resumed_checkpoint'
                print('More training did not beat the loaded residual on the holdout. '
                      'Kept that checkpoint.', flush=True)
        else:
            learned_bins = 0.0 if learned is None else learned['in_cup']
            nominal_bins = 0.0 if nominal is None else nominal['in_cup']
            learned_miss = 1e9 if learned is None else learned['median_cm']
            nominal_miss = 1e9 if nominal is None else nominal['median_cm']
            if learned_bins < nominal_bins or (learned_bins == nominal_bins and learned_miss > nominal_miss):
                policy.w2[:] = 0.0
                policy.b2[:] = 0.0
                learned = nominal
                saved = 'family_swing'
                print('The learned throws binned fewer balls than the family swing, so the saved policy is that swing.',
                      flush=True)
        _close_viewer(view, hold=True)
        view = None
    finally:
        _close_viewer(view, hold=False)
        if pool is not None:
            _finish(pool)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / 'policy.npz', w1=policy.w1, b1=policy.b1, w2=policy.w2, b2=policy.b2,
             log_std=policy.log_std, bias_distance_m=calib['distance_m'], bias_rad=calib['bias_rad'])
    report = {'nominal_holdout': nominal, 'learned_holdout': learned, 'saved_policy': saved,
              'iterations': step, 'minutes': minutes,
              'resumed_from': 'policy_45min.npz' if resume else None,
              'checkpoint_holdout': baseline if resume else None,
              'reward': '1.00 in the bin, 1.25 at the centre, miss down to -4',
              'scorer': 'mjwarp_contact' if use_gpu else 'cpu_contact',
              'paper': 'arXiv:2609.00771', 'policy_hz': mdp.POLICY_HZ,
              'height_m': [nom.Z_MIN_M, nom.Z_MAX_M] if height else None}
    (out / 'report.json').write_text(json.dumps(report, indent=2))
    print(f'Wrote {out / "policy.npz"}')


class _Mean:
    """Draws the deterministic action, so a holdout cup is one throw."""

    def __init__(self, policy):
        self.policy = policy

    def sample(self, cup, rng):
        mean, hidden = self.policy.mean(cup)
        return mean, mean, hidden, np.zeros_like(mean)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--workers', type=int, default=min(8, mp.cpu_count() or 1))
    parser.add_argument('--iters', type=int, default=12)
    parser.add_argument('--minutes', type=float, default=None,
                        help='Keep iterating until this many minutes have elapsed')
    parser.add_argument('--batch', type=int, default=24)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--show', action='store_true',
                        help='Open the cell and play one sampled throw after each iteration')
    parser.add_argument('--cpu', action='store_true',
                        help='Score the contact grasp on a CPU pool instead of MuJoCo Warp')
    parser.add_argument('--height', action='store_true',
                        help='Train outputs/rl_z for a bin whose height is random from the floor to 2 m')
    parser.add_argument('--resume', action='store_true',
                        help='Keep training outputs/rl/policy.npz instead of starting from the family swing')
    args = parser.parse_args()
    train(args.workers, args.iters, args.batch, args.seed, show=args.show,
          use_gpu=not args.cpu, minutes=args.minutes, height=args.height, resume=args.resume)


if __name__ == '__main__':
    main()
