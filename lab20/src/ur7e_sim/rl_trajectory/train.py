"""Train an XYZ-conditioned throw from rest using contact simulation."""

import argparse
import csv
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import numpy as np

from ball_aero import RADIUS_M as BALL_RADIUS_M
from rl.from_rest import JOINT_LIMIT, _Hold
from rl.nominal import BIN_RADIUS_M, JOINT_ACCEL_RAD_S2, JOINT_SPEED_RAD_S, TOOL_SPEED_M_S
from rl_trajectory.clearance import DEFAULT_BUFFER, clearance
from rl_trajectory.warp_rollout import MAX_SWING_S
from ur7e_throw.fitted_trajectory import ORIGINS, TOOL

OUT = Path(__file__).resolve().parents[1] / 'outputs' / 'rl_trajectory'
BOUNDS = np.array([[0.8, 1.6], [-0.25, 0.25], [0.0, 1.5]])
# Fixed grasp pose from the cell's neutral throw setup, shared by all targets.
READY = np.array([-0.1067661, -1.03350514, 1.94414307, -2.11516572, -1.57079633, -math.pi])
EXCURSION = np.array([0.65, 0.95, 1.15, 1.25, 0.65, 0.65])
PHASE = np.linspace(0, 1, 101)
ACTIVE = np.array([1, 2, 3])
N_ACTIONS = 4 * len(ACTIVE) + 1
GRASP_PLANE_OFFSET = 0.1333
EXPLORATION_STD = 0.22
CPU = {}
WORKER_BOXES = ()


def _basis(degree):
    return np.column_stack([math.comb(degree, k) * PHASE**k * (1 - PHASE)**(degree - k)
                            for k in range(degree + 1)])


BASIS = tuple(_basis(degree) for degree in (8, 7, 6))


def _kinematics(poses):
    count = len(poses)
    transform = np.broadcast_to(np.eye(4), (count, 4, 4))
    rotations = np.tile(np.eye(4), (count, 6, 1, 1))
    cosine, sine = np.cos(poses), np.sin(poses)
    rotations[:, :, 0, 0] = rotations[:, :, 1, 1] = cosine
    rotations[:, :, 1, 0] = sine
    rotations[:, :, 0, 1] = -sine
    points, axes = [], []
    for joint, origin in enumerate(ORIGINS):
        transform = transform @ origin
        points.append(transform[:, :3, 3])
        axes.append(transform[:, :3, 2])
        transform = transform @ rotations[:, joint]
    return np.stack(points, axis=1), np.stack(axes, axis=1), transform @ TOOL


def _flange_peak(poses, rates):
    """Evaluate the existing flange kinematics across all path samples at once."""
    points, axes, tool = _kinematics(poses)
    flange = (tool @ np.array([0, 0, 1e-9, 1]))[:, None, :3]
    jacobian = np.cross(axes, flange - points)
    velocity = np.einsum('nij,ni->nj', jacobian, rates)
    # The fixed base-frame rotation in forward() leaves the speed norm unchanged.
    return float(np.linalg.norm(velocity, axis=1).max())


def trajectory(action, speed_limit=JOINT_SPEED_RAD_S, accel_limit=JOINT_ACCEL_RAD_S2, *,
               target=None, buffer=DEFAULT_BUFFER, extra_boxes=()):
    """Build the entire path and retime it to satisfy joint command limits."""
    action = np.tanh(action)
    ready = READY.copy()
    joints = np.arange(6) if target is None else ACTIVE
    if target is not None:
        x, y = target[:2]
        radius = max(math.hypot(x, y), GRASP_PLANE_OFFSET)
        ready[0] = math.atan2(y, x) - math.asin(GRASP_PLANE_OFFSET / radius)
    free = np.tile(ready, (4, 1))
    free[:, joints] = np.clip(ready[joints] + action[:-1].reshape(4, len(joints)) * EXCURSION[joints],
                              -JOINT_LIMIT[joints], JOINT_LIMIT[joints])
    # Triple endpoints ensure the swing joins the start and end holds smoothly.
    points = np.vstack((ready, ready, ready, free, free[-1], free[-1]))
    first = 8 * np.diff(points, axis=0)
    second = 7 * np.diff(first, axis=0)
    third = 6 * np.diff(second, axis=0)
    q, qd, qdd = (basis @ values for basis, values in zip(BASIS, (points, first, second)))
    if target is not None:
        q[:, [0, 4, 5]] = ready[[0, 4, 5]]
    # Bound inter-sample peaks using the convex hull of the next derivative.
    half_cell = 0.5 / (len(PHASE) - 1)
    speed = np.abs(qd).max(axis=0) + half_cell * np.abs(second).max(axis=0)
    accel = np.abs(qdd).max(axis=0) + half_cell * np.abs(third).max(axis=0)
    flange = _flange_peak(q[::2], qd[::2])
    duration = max(0.65, float(np.max(speed / speed_limit)),
                   math.sqrt(float(np.max(accel / accel_limit))), flange / (0.97 * TOOL_SPEED_M_S))
    if duration > MAX_SWING_S:
        # Keep very low custom limits within the rollout horizon by shortening the path.
        ratio = MAX_SWING_S / duration
        scale = ratio**2
        q = ready + scale * (q - ready)
        qd *= scale
        qdd *= scale
        duration = MAX_SWING_S
    release = round((0.5 + 0.3 * action[-1]) * (len(PHASE) - 1))
    margin = math.inf
    if target is not None:
        # Check the aiming sweep at the fixed ready shape. Simulation resets at its endpoint.
        aim = np.tile(READY, (len(PHASE), 1))
        aim[:, 0] = np.linspace(READY[0], ready[0], len(PHASE))
        origins, axes, tool = _kinematics(np.vstack((aim, q)))
        # Bound material-point travel from either endpoint of a phase cell.
        slack = 1.3 * half_cell * max(abs(ready[0] - READY[0]), float(np.sum(speed)))
        margin = clearance(origins, axes[:, -1], tool, np.asarray(extra_boxes).reshape(-1, 6), buffer, slack)
    return dict(times=PHASE * duration, q=q, qd=qd / duration, qdd=qdd / duration**2,
                release_index=release, clearance_m=margin)


def _cpu_init(extra_boxes):
    from rl_trajectory.scene import load_scene
    from play_fitted import grip_command

    model, data, ids = load_scene(extra_boxes)
    CPU.update(model=model, data=data, ids=ids, grip=grip_command({}))


def _worker_init(extra_boxes):
    global WORKER_BOXES
    WORKER_BOXES = extra_boxes


def _plan_job(job, *, speed_limit, accel_limit, buffer):
    action, target = job
    return trajectory(action, speed_limit, accel_limit, target=target,
                      buffer=buffer, extra_boxes=WORKER_BOXES)


def _cpu_score(job):
    if not CPU:
        _cpu_init(WORKER_BOXES)
    return score_cpu(*job, CPU)


def _scoring_targets(targets):
    """The ball center reaches one ball radius at floor contact."""
    targets = np.array(targets, dtype=float, copy=True)
    targets[..., 2] = np.maximum(targets[..., 2], BALL_RADIUS_M)
    return targets


def score_cpu(motion, target, scene, frame_observer=None):
    from rl_trajectory.cpu_rollout import play_swing

    target = _scoring_targets(target)
    open_at = motion['times'][motion['release_index']]
    ready = motion['q'][0]
    swing = dict(plan=_Hold(ready, motion['times'][-1], open_at), times=motion['times'],
                 delta_q=motion['q'] - ready, delta_qd=motion['qd'], delta_qdd=motion['qdd'])
    closest = crossing = math.inf
    previous = None

    def observe(position, grasp):
        nonlocal closest, crossing, previous
        if previous is None and np.linalg.norm(position - grasp) <= 0.04:
            return
        closest = min(closest, math.dist(position, target))
        if previous is not None and previous[2] > target[2] >= position[2]:
            fraction = (previous[2] - target[2]) / (previous[2] - position[2])
            crossing = min(crossing, math.dist(previous + fraction * (position - previous), target))
        previous = position.copy()

    play_swing(scene['model'], scene['data'], scene['ids'], None, swing, *scene['grip'],
               hold_s=0, flight_observer=observe, frame_observer=frame_observer)
    return closest, crossing


def _score_valid(device, score, motions, targets):
    valid = np.array([motion['clearance_m'] >= 0 for motion in motions])
    result = np.full((len(motions), 2), math.inf)
    index = np.flatnonzero(valid)
    if len(index):
        if device == 'gpu':
            # The captured GPU graph has a fixed world count. Duplicate a valid
            # path in rejected slots and discard those slots' flight results.
            fallback = motions[index[0]]
            padded = [motion if ok else fallback for motion, ok in zip(motions, valid)]
            result[valid] = score(padded, _scoring_targets(targets))[valid]
        else:
            result[valid] = score([motions[i] for i in index], targets[valid])
    return result, valid


class Policy:
    def __init__(self, rng, bounds):
        self.bounds = bounds
        self.features = rng.normal(0, 1, (3, 24))
        self.weights = rng.normal(0, 0.03, (25, N_ACTIONS))
        self.moment = np.zeros_like(self.weights)
        self.variance = np.zeros_like(self.weights)

    def encode(self, targets):
        scaled = 2 * (targets - self.bounds[:, 0]) / np.ptp(self.bounds, axis=1) - 1
        return np.column_stack((np.ones(len(targets)), np.tanh(scaled @ self.features)))

    def update(self, features, noise, rewards, step, sigma):
        half = len(noise)
        diff = rewards[:half] - rewards[half:]
        advantage = diff / max(float(np.std(diff)), 0.25)
        gradient = features.T @ (advantage[:, None] * noise) / (2 * half * sigma)
        self.moment = 0.9 * self.moment + 0.1 * gradient
        self.variance = 0.999 * self.variance + 0.001 * gradient**2
        self.weights += 0.01 * (self.moment / (1 - 0.9**step)) / (
            np.sqrt(self.variance / (1 - 0.999**step)) + 1e-8)


def _select_backend(args, pool, motions, targets):
    from play_fitted import grip_command
    from rl_trajectory.warp_rollout import Batch, gpu_ready

    def cpu(batch, goals):
        return np.asarray(pool.map(_cpu_score, zip(batch, goals)))

    if args.device == 'cpu':
        return 'cpu', cpu
    try:
        if not gpu_ready():
            raise RuntimeError('Warp cannot access CUDA')
        runner = Batch(args.batch, extra_boxes=args.keepout_boxes)
        grip = grip_command({})

        def gpu(batch, goals):
            return runner.score(batch, *grip, targets=goals)

        if args.device == 'gpu':
            return 'gpu', gpu
        timings = {}
        for name, score in (('gpu', gpu), ('cpu', cpu)):
            _score_valid(name, score, motions, targets)
            started = time.perf_counter()
            _score_valid(name, score, motions, targets)
            timings[name] = time.perf_counter() - started
        print(f"Backend benchmark per batch  CPU {timings['cpu']:.2f}s  GPU {timings['gpu']:.2f}s")
        return ('gpu', gpu) if timings['gpu'] < timings['cpu'] else ('cpu', cpu)
    except (ImportError, RuntimeError, ValueError) as exc:
        if args.device == 'gpu':
            raise
        print(f'GPU unavailable for this run ({exc}). Using CPU.', flush=True)
        return 'cpu', cpu


def _save(path, policy, args, step):
    temporary = path.with_suffix('.tmp.npz')
    np.savez(temporary, features=policy.features, weights=policy.weights, bounds=policy.bounds,
             ready=READY, iteration=step, speed_limit=args.joint_speed, accel_limit=args.joint_accel,
             clearance_buffer=args.clearance_buffer, keepout_boxes=args.keepout_boxes)
    temporary.replace(path)


def _record_best(args, step):
    env = os.environ.copy()
    env.setdefault('MUJOCO_GL', 'egl')
    command = [sys.executable, '-m', 'rl_trajectory.record', str(args.out / 'best.npz'),
               '--out', str(args.out / 'videos' / f'update_{step:06d}'),
               '--seed', str(args.seed), '--throws', str(args.video_throws)]
    try:
        subprocess.run(command, env=env, check=True)
    except subprocess.CalledProcessError as exc:
        print(f'Video evaluation at update {step} failed (exit {exc.returncode}). Training continues.',
              flush=True)


def train(args):
    rng = np.random.default_rng(args.seed)
    bounds = np.array([args.x_range, args.y_range, args.z_range])
    policy = Policy(rng, bounds)
    holdout = np.random.default_rng(args.seed + 1).uniform(*bounds.T, size=(args.batch, 3))
    holdout_features = policy.encode(holdout)
    args.out.mkdir(parents=True, exist_ok=True)

    with (args.out / 'metrics.csv').open('x', newline='') as log:
        workers = (nullcontext() if args.device == 'gpu' and args.workers == 1 else
                   mp.get_context('spawn').Pool(args.workers, initializer=_worker_init,
                                                initargs=(args.keepout_boxes,)))
        with workers as pool:
            _worker_init(args.keepout_boxes)
            plan_job = partial(_plan_job, speed_limit=args.joint_speed, accel_limit=args.joint_accel,
                               buffer=args.clearance_buffer)

            def build(actions, targets):
                jobs = zip(actions, targets)
                if args.workers == 1:
                    return list(map(plan_job, jobs))
                return pool.map(plan_job, jobs)

            neutral = build(np.zeros((len(holdout), N_ACTIONS)), holdout)
            if not any(motion['clearance_m'] >= 0 for motion in neutral):
                raise ValueError('Every sampled ready pose violates the specified clearances. Check the fixture geometry.')
            benchmark_motions = []
            if args.device == 'auto':
                benchmark_rng = np.random.default_rng(args.seed + 2)
                benchmark_actions = holdout_features @ policy.weights + benchmark_rng.normal(
                    0, EXPLORATION_STD, size=(args.batch, N_ACTIONS))
                benchmark_motions = build(benchmark_actions, holdout)
                if not any(motion['clearance_m'] >= 0 for motion in benchmark_motions):
                    benchmark_motions = neutral
            device, score = _select_backend(args, pool, benchmark_motions, holdout)
            print(f'Training on {device} with {args.workers} path workers. Logs and policies in {args.out}',
                  flush=True)
            writer = csv.writer(log)
            writer.writerow(['iteration', 'split', 'device', 'elapsed_s', 'throws_per_s',
                             'reward_mean', 'hit_rate', 'median_flight_miss_m', 'release_rate',
                             'peak_command_rad_s', 'peak_command_rad_s2', 'rejected_clearance_rate',
                             'min_planned_clearance_m', 'path_prep_s', 'rollout_s'])
            start = time.perf_counter()

            def evaluate(step, split, actions, targets):
                batch_start = time.perf_counter()
                motions = build(actions, targets)
                rollout_start = time.perf_counter()
                distances, valid = _score_valid(device, score, motions, targets)
                finished = time.perf_counter()
                closest, crossing = distances.T
                released = np.isfinite(closest)
                hit = crossing <= BIN_RADIUS_M
                reward = np.where(released, -np.log1p(closest / BIN_RADIUS_M), -6) + 3 * hit
                clearance_m = np.array([m['clearance_m'] for m in motions])
                reward[~valid] = -6 + 5 * clearance_m[~valid]
                miss = float(np.median(closest[released])) if released.any() else math.nan
                elapsed = time.perf_counter() - start
                prep_s, rollout_s = rollout_start - batch_start, finished - rollout_start
                rate = len(hit) / max(prep_s + rollout_s, 1e-9)
                writer.writerow([step, split, device, elapsed, rate, reward.mean(), hit.mean(), miss,
                                 released.mean(), max(np.abs(m['qd']).max() for m in motions),
                                 max(np.abs(m['qdd']).max() for m in motions),
                                 (~valid).mean(), clearance_m.min(), prep_s, rollout_s])
                log.flush()
                print(f'{step:05d} {split:7s} reward {reward.mean():+.3f}  hits {hit.sum()}/{len(hit)}  '
                      f'rejected {(~valid).sum()}  released {released.mean():.0%}  '
                      f'median miss {miss * 100:.1f} cm  {rate:.1f} throws/s  '
                      f'prep {prep_s:.2f}s  rollout {rollout_s:.2f}s',
                      flush=True)
                return reward, (hit.mean(), reward.mean())

            _, best = evaluate(0, 'holdout', holdout_features @ policy.weights, holdout)
            _save(args.out / 'best.npz', policy, args, 0)
            _save(args.out / 'latest.npz', policy, args, 0)
            step = 0
            while not args.iters or step < args.iters:
                step += 1
                targets = rng.uniform(*bounds.T, size=(args.batch // 2, 3))
                features = policy.encode(targets)
                mean = features @ policy.weights
                noise = rng.normal(size=mean.shape)
                sigma = max(0.07, EXPLORATION_STD * 0.997**step)
                actions = np.vstack((mean + sigma * noise, mean - sigma * noise))
                rewards, _ = evaluate(step, 'train', actions, np.vstack((targets, targets)))
                policy.update(features, noise, rewards, step, sigma)
                _save(args.out / 'latest.npz', policy, args, step)
                record = args.video_every > 0 and step % args.video_every == 0
                if step % args.eval_every == 0 or step == args.iters or record:
                    _, quality = evaluate(step, 'holdout', holdout_features @ policy.weights, holdout)
                    if quality > best:
                        best = quality
                        _save(args.out / 'best.npz', policy, args, step)
                if record:
                    _record_best(args, step)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('auto', 'cpu', 'gpu'), default='auto')
    parser.add_argument('--workers', type=int, default=min(8, mp.cpu_count()),
                        help='CPU path preparation workers, also used for CPU rollouts')
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--iters', type=int, default=0, help='Updates to run. Zero runs until Ctrl-C.')
    parser.add_argument('--eval-every', type=int, default=10)
    parser.add_argument('--video-every', type=int, default=100, help='Record best policy every N updates. Zero disables.')
    parser.add_argument('--video-throws', type=int, default=6, help='Number of fixed targets in each video evaluation')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', type=Path, default=OUT, help='Fresh directory for logs and policies')
    for axis, limits in zip('xyz', BOUNDS):
        parser.add_argument(f'--{axis}-range', nargs=2, type=float, default=limits, metavar=('MIN', 'MAX'))
    parser.add_argument('--joint-speed', type=float, default=0.8 * JOINT_SPEED_RAD_S, help='rad/s')
    parser.add_argument('--joint-accel', type=float, default=0.8 * JOINT_ACCEL_RAD_S2, help='rad/s²')
    parser.add_argument('--clearance-buffer', type=float, default=DEFAULT_BUFFER,
                        help='Extra clearance in metres around the arm and gripper')
    parser.add_argument('--keepout-box', action='append', nargs=6, type=float, default=[],
                        metavar=('X', 'Y', 'Z', 'WIDTH_X', 'WIDTH_Y', 'HEIGHT_Z'),
                        help='Extra obstacle in cell/world metres, center XYZ and full extents. Repeat as needed.')
    args = parser.parse_args()
    if args.video_every < 0 or args.video_throws < 1:
        parser.error('Use a nonnegative video interval and a positive number of video throws.')
    if args.batch < 4 or args.batch % 2 or min(args.workers, args.eval_every) < 1 or args.iters < 0:
        parser.error('Use an even batch of at least 4, positive workers and eval interval, and nonnegative iterations.')
    for axis in 'xyz':
        low, high = getattr(args, f'{axis}_range')
        if not (math.isfinite(low) and math.isfinite(high) and low < high) or (axis == 'z' and low < 0):
            parser.error(f'Use finite increasing {axis} bounds and nonnegative heights.')
    if not (0 < args.joint_speed <= JOINT_SPEED_RAD_S and 0 < args.joint_accel <= JOINT_ACCEL_RAD_S2):
        parser.error('Joint caps must be positive and at or below the configured limits.')
    if not math.isfinite(args.clearance_buffer) or args.clearance_buffer < DEFAULT_BUFFER:
        parser.error(f'Clearance buffer must be at least {DEFAULT_BUFFER:.2f} m.')
    args.keepout_boxes = np.asarray(args.keepout_box).reshape(-1, 6)
    if not np.all(np.isfinite(args.keepout_boxes)) or np.any(args.keepout_boxes[:, 3:] <= 0):
        parser.error('Keep-out boxes need finite coordinates and positive dimensions.')
    args.keepout_boxes[:, 3:] /= 2
    try:
        train(args)
    except FileExistsError:
        parser.error(f'{args.out} already contains metrics.csv. Choose a fresh --out directory.')
    except ValueError as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        print('Stopped. Check the run directory for the saved policies.', flush=True)


if __name__ == '__main__':
    main()
