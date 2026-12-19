"""Render a saved policy on a fixed, independent set of evaluation targets."""
import argparse
import csv
import math
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from play_fitted import grip_command
from rl_trajectory.scene import load_scene
from rl_trajectory.train import BIN_RADIUS_M, N_ACTIONS, Policy, READY, score_cpu, trajectory

FRAME_MS = 50
SIM_INTERVAL = 0.025


def record(checkpoint, out, seed, throws):
    with np.load(checkpoint) as saved:
        if not np.array_equal(saved['ready'], READY):
            raise ValueError('Checkpoint grasp pose differs from this simulator.')
        bounds = saved['bounds']
        policy = Policy(np.random.default_rng(0), bounds)
        policy.features, policy.weights = saved['features'], saved['weights']
        step = int(saved['iteration'])
        speed_limit, accel_limit = float(saved['speed_limit']), float(saved['accel_limit'])
        planar = policy.weights.shape[1] == N_ACTIONS
        buffer = float(saved['clearance_buffer']) if planar else None
        boxes = saved['keepout_boxes'] if planar else ()
    rng = np.random.default_rng(np.random.SeedSequence([seed, 345801]))
    targets = rng.uniform(*bounds.T, size=(throws, 3))
    actions = policy.encode(targets) @ policy.weights
    model, data, ids = load_scene(boxes, show_bin=True)
    scene = dict(model=model, data=data, ids=ids, grip=grip_command({}))
    # Hide foreground obstructions in the render while retaining their collisions.
    options = mujoco.MjvOption()
    for name in ('front_wall', 'rear_wall', 'table'):
        model.geom_group[model.geom(name).id] = 5
    options.geomgroup[5] = 0
    bin_geom = model.geom('bin').id
    model.geom_rgba[bin_geom] = (0.18, 0.95, 0.30, 0.85)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (0.8, 0, 0.75)
    camera.distance = 3.2
    camera.azimuth = 125
    camera.elevation = -18
    out.mkdir(parents=True, exist_ok=True)
    hits = 0
    with mujoco.Renderer(model, height=360, width=480) as renderer, (out / 'eval.csv').open(
            'w', newline='') as log:
        writer = csv.writer(log)
        writer.writerow(['checkpoint_update', 'throw', 'x_m', 'y_m', 'z_m', 'hit',
                         'closest_m', 'descending_crossing_m', 'reward', 'clearance_m', 'status'])
        for index, (target, action) in enumerate(zip(targets, actions), start=1):
            model.geom_pos[bin_geom] = target
            frames = []

            def capture(seconds):
                if seconds + 1e-9 >= len(frames) * SIM_INTERVAL:
                    renderer.update_scene(data, camera=camera, scene_option=options)
                    frames.append(Image.fromarray(renderer.render()))

            motion = trajectory(action, speed_limit, accel_limit, target=target if planar else None,
                                buffer=buffer, extra_boxes=boxes)
            margin = motion['clearance_m']
            if margin < 0:
                writer.writerow([step, index, *target, 0, '', '', -6 + 5 * margin, margin, 'clearance_rejected'])
                log.flush()
                continue
            closest, crossing = score_cpu(motion, target, scene, frame_observer=capture)
            hit = crossing <= BIN_RADIUS_M
            hits += hit
            reward = (-math.log1p(closest / BIN_RADIUS_M) if math.isfinite(closest) else -6) + 3 * hit
            result = f'{"HIT" if hit else "MISS"} | Crossing {crossing * 100:.1f} cm'
            if not math.isfinite(crossing):
                result = 'MISS | No descending crossing'
            label = f'Checkpoint {step} | Throw {index}/{throws} | XYZ {target[0]:.2f}, {target[1]:+.2f}, {target[2]:.2f} m'
            for frame in frames:
                draw = ImageDraw.Draw(frame)
                draw.rectangle((0, 0, frame.width, 36), fill='black')
                draw.text((8, 4), label, fill='white')
                draw.text((8, 20), result, fill='lime' if hit else 'white')
            filename = out / f'throw_{index:02d}.gif'
            frames[0].save(filename, save_all=True, append_images=frames[1:], loop=0,
                           duration=[FRAME_MS] * (len(frames) - 1) + [750])
            writer.writerow([step, index, *target, int(hit), closest, crossing, reward,
                             margin if planar else '', 'planar' if planar else 'legacy'])
            log.flush()
    print(f'Video evaluation of checkpoint {step}, CPU hits {hits}/{throws}. Saved to {out}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--throws', type=int, default=6)
    args = parser.parse_args()
    if args.seed < 0 or args.throws < 1:
        parser.error('Use a nonnegative seed and at least one throw.')
    record(args.checkpoint, args.out, args.seed, args.throws)


if __name__ == '__main__':
    main()
