"""Record training samples that land outside the bin.

The saved policy's mean action bins the holdout cups. A training iteration does not play
that mean: it adds Gaussian noise, and those noisy swings are the misses in the log.
This writes a few of them to outputs/rl/misses. The gif is half-speed; the joint command
is the robot-speed swing.

    cd src/ur7e_sim
    PYTHONPATH=../ur7e_throw .venv/bin/python -m rl.record_misses
"""
import argparse
import csv
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from play_fitted import grip_command
from rl import mdp, nominal as nom
from rl.train import OUT, Policy
from rl.watch import load_scene, place_bin, play_swing

FRAME_MS = 50
SIM_INTERVAL = 0.025
MISSES = OUT / 'misses'


def _landing_miss(cup, landing):
    if not isinstance(landing, dict):
        return None
    return float(np.linalg.norm(np.asarray(landing['position_m'][:2]) - cup['xy_m']))


def record(policy_path, out, seed, count, max_throws):
    rng = np.random.default_rng(seed)
    nom.init_worker()
    policy = Policy(rng)
    with np.load(policy_path) as weights:
        policy.w1[:] = weights['w1']
        policy.b1[:] = weights['b1']
        policy.w2[:] = weights['w2']
        policy.b2[:] = weights['b2']
        policy.log_std = np.array(weights['log_std'], dtype=float)
        calib = {
            'distance_m': np.array(weights['bias_distance_m'], dtype=float),
            'bias_rad': np.array(weights['bias_rad'], dtype=float),
        }
    grip, jaw_speed = grip_command(nom._STATE['template'])
    model, data, ids = load_scene()
    options = mujoco.MjvOption()
    for name in ('front_wall', 'rear_wall', 'table'):
        model.geom_group[model.geom(name).id] = 5
    options.geomgroup[5] = 0
    bin_geom = model.geom('bin').id
    model.geom_rgba[bin_geom] = (0.15, 0.75, 0.28, 0.85)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (1.05, 0.0, 0.45)
    camera.distance = 3.1
    camera.azimuth = 132
    camera.elevation = -18
    out.mkdir(parents=True, exist_ok=True)
    saved = 0
    seen = 0
    with mujoco.Renderer(model, height=360, width=480) as renderer, (out / 'misses.csv').open(
            'w', newline='') as log:
        writer = csv.writer(log)
        writer.writerow(['video', 'distance_m', 'angle_deg', 'cup_x_m', 'cup_y_m',
                         'landing_x_m', 'landing_y_m', 'miss_cm'])
        while saved < count and seen < max_throws:
            seen += 1
            cup = nom.sample_cup(rng)
            action, _, _, _ = policy.sample(cup, rng)
            swing, error = mdp.commanded_swing(cup, action, calib)
            if swing is None:
                print(f'sample {seen}: no swing ({error})', flush=True)
                continue
            place_bin(model, data, cup['xy_m'])
            landing = play_swing(model, data, ids, None, swing, grip, jaw_speed, hold_s=0.0)
            miss = _landing_miss(cup, landing)
            if miss is not None and miss <= nom.BIN_RADIUS_M:
                continue
            frames = []

            def capture(seconds):
                if seconds + 1e-9 >= len(frames) * SIM_INTERVAL:
                    renderer.update_scene(data, camera=camera, scene_option=options)
                    frames.append(Image.fromarray(renderer.render()))

            place_bin(model, data, cup['xy_m'])
            landing = play_swing(model, data, ids, None, swing, grip, jaw_speed, hold_s=0.0,
                                 frame_observer=capture)
            miss = _landing_miss(cup, landing)
            saved += 1
            if miss is None:
                result = 'MISS | ball did not reach the floor'
                landed = (float('nan'), float('nan'))
                miss_cm = float('nan')
            else:
                landed = np.asarray(landing['position_m'][:2], dtype=float)
                miss_cm = miss * 100.0
                result = f'MISS | {miss_cm:.1f} cm from the bin centre'
            angle = float(np.degrees(cup['theta_rad']))
            label = (f'Noisy training sample {saved}/{count} | '
                     f'{cup["distance_m"]:.2f} m at {angle:+.1f} deg')
            for frame in frames:
                draw = ImageDraw.Draw(frame)
                draw.rectangle((0, 0, frame.width, 36), fill='black')
                draw.text((8, 4), label, fill='white')
                draw.text((8, 20), result, fill='white')
            filename = out / f'miss_{saved:02d}.gif'
            frames[0].save(filename, save_all=True, append_images=frames[1:], loop=0,
                           duration=[FRAME_MS] * (len(frames) - 1) + [750])
            writer.writerow([filename.name, cup['distance_m'], angle, cup['xy_m'][0], cup['xy_m'][1],
                             landed[0], landed[1], miss_cm])
            log.flush()
            print(f'{filename.name}  {cup["distance_m"]:.2f} m at {angle:+.1f} deg  {result}', flush=True)
    print(f'Saved {saved} misses from {seen} noisy samples to {out}', flush=True)
    if saved < count:
        raise SystemExit(f'Only found {saved} misses in {max_throws} samples.')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--policy', type=Path, default=OUT / 'policy_45min.npz')
    parser.add_argument('--out', type=Path, default=MISSES)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--count', type=int, default=6)
    parser.add_argument('--max-throws', type=int, default=80)
    args = parser.parse_args()
    if not args.policy.is_file():
        parser.error(f'No policy at {args.policy}')
    if args.count < 1 or args.max_throws < args.count:
        parser.error('Ask for at least one miss, and allow at least that many throws.')
    record(args.policy, args.out, args.seed, args.count, args.max_throws)


if __name__ == '__main__':
    main()
