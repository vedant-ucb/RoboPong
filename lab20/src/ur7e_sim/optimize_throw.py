"""Find the least-motion swing that lands the ball 2.5-2.6 m out along +x.

The swing is a straight line in joint space through the release pose (see
``whip_throw.WhipThrow``), so total joint travel is |qd| * (accel time + coasts).
Minimising travel also minimises the joint speeds, under these limits:

* every joint at or below ``--speed-fraction`` of the UR7e 180 deg/s rating;
* joint acceleration at or below ``--max-accel`` (the fitted_throw configs use 15 rad/s^2);
* inverse-dynamics torque at or below ``--torque-fraction`` of 150/150/150/28/28/28 N m,
  with the official UR7e link inertias and the Hand-E;
* no arm body below ``--floor-z`` (the reviewed candle path's lowest point is 0.82 m);
* every arm body clear of the candle config's back wall at y = -0.60 m;
* drag landing (no spin) at x between 2.5 and 2.6 m with |y| under 0.1 m.

Writes a ``throw_2p5m.yaml``-style file that ``play_fitted.py`` plays.
"""
import argparse
import math
import time
from pathlib import Path

import mujoco
import numpy as np
import yaml
from scipy.optimize import differential_evolution

from ball_aero import DRAG_COEFFICIENT, DYNAMIC, MASS_KG
from hande_model import EFFORT_LIMITS, JOINTS, load_scene
from whip_throw import WhipThrow

ROOT = Path(__file__).resolve().parent
CONFIG_DIR = ROOT.parent / 'ur7e_throw' / 'config'
RATED_SPEED = math.pi
DRAG = DYNAMIC * DRAG_COEFFICIENT / MASS_KG
W3 = -math.pi
COAST = 0.03
# pan, lift, elbow, wrist 1, wrist 2 positions, then the same five joint rates, then joint accel.
LOWER = np.array([-1.0, -2.4, 0.15, -3.2, -math.pi / 2 - 0.9, -1, -1, -1, -1, -1, 4.0])
UPPER = np.array([1.0, 0.4, 2.8, 0.6, -math.pi / 2 + 0.9, 1, 1, 1, 1, 1, 20.0])
ARM_BODIES = ('upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link',
              'hande_base', 'left_finger', 'right_finger')


class Problem:
    def __init__(self, speed_cap, torque_fraction, floor_z, wall_y, target):
        self.model, self.data = load_scene()
        m = self.model
        self.arm_q = np.array([m.jnt_qposadr[m.joint(n).id] for n in JOINTS])
        self.arm_v = np.array([m.jnt_dofadr[m.joint(n).id] for n in JOINTS])
        self.site = m.site('grasp_center').id
        self.bodies = [m.body(n).id for n in ARM_BODIES]
        self.speed_cap = speed_cap
        self.torque_cap = torque_fraction * EFFORT_LIMITS
        self.floor_z = floor_z
        self.wall_y = wall_y
        self.target = target
        self.jac = np.zeros((3, m.nv))

    def plan(self, x):
        q = np.r_[x[0:5], W3]
        qd = np.r_[x[5:10] * self.speed_cap, 0.0]
        accel = float(x[10])
        windup = math.pi * float(np.max(np.abs(qd))) / (2.0 * accel)
        return WhipThrow(q, qd, max(windup, 0.05), COAST, COAST, max(windup, 0.05), 0.0)

    def release(self, q, qd):
        d = self.data
        d.qpos[self.arm_q] = q
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        mujoco.mj_jacSite(self.model, d, self.jac, None, self.site)
        return d.site_xpos[self.site].copy(), self.jac[:, self.arm_v] @ qd

    @staticmethod
    def landing(pos, vel):
        x, v = pos.copy(), vel.copy()
        dt = 0.003
        for _ in range(1500):
            if x[2] <= 0.02 and v[2] < 0:
                break
            speed = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
            v[0] -= DRAG * speed * v[0] * dt
            v[1] -= DRAG * speed * v[1] * dt
            v[2] -= (DRAG * speed * v[2] + 9.81) * dt
            x += v * dt
        return x

    def evaluate(self, x, detail=False):
        plan = self.plan(x)
        pos, vel = self.release(plan.q_release, plan.qd_release)
        land = self.landing(pos, vel)
        dist = math.hypot(land[0], land[1])
        low, high = self.target
        miss = max(0.0, low - land[0]) + max(0.0, land[0] - high) + max(0.0, abs(land[1]) - 0.1)
        m, d = self.model, self.data
        lowest, wall = np.inf, np.inf
        peak_torque = np.zeros(6)
        for t in np.linspace(0.0, plan.duration, 28):
            q, qd, qdd = plan.state(t)
            d.qpos[self.arm_q] = q
            d.qvel[:] = 0
            d.qacc[:] = 0
            d.qvel[self.arm_v] = qd
            d.qacc[self.arm_v] = qdd
            mujoco.mj_inverse(m, d)
            peak_torque = np.maximum(peak_torque, np.abs(d.qfrc_inverse[self.arm_v]))
            heights = d.xpos[self.bodies]
            lowest = min(lowest, float(heights[:, 2].min()))
            wall = min(wall, float(heights[:, 1].min()))
        torque_over = float(np.sum(np.maximum(0.0, peak_torque - self.torque_cap) / EFFORT_LIMITS))
        floor_over = max(0.0, self.floor_z - lowest)
        wall_over = max(0.0, self.wall_y - wall)
        elbow_over = max(0.0, 0.15 - min(plan.state(0)[0][2], plan.state(plan.duration)[0][2]))
        travel = float(np.sum(np.abs(plan.qd_release)) * (plan.accel_time + 2 * COAST))
        cost = math.degrees(travel) + 4000.0 * (miss + torque_over + floor_over + wall_over + elbow_over)
        if not detail:
            return cost
        return {
            'cost': cost, 'travel_deg': math.degrees(travel), 'landing': land.tolist(), 'distance': dist,
            'release_position': pos.tolist(), 'release_velocity': vel.tolist(),
            'release_speed': float(np.linalg.norm(vel)),
            'elevation_deg': math.degrees(math.atan2(vel[2], math.hypot(vel[0], vel[1]))),
            'peak_torque': peak_torque.tolist(), 'torque_fraction': (peak_torque / EFFORT_LIMITS).tolist(),
            'lowest_z': lowest, 'min_y': wall, 'plan': plan,
            'violations': {'landing': miss, 'torque': torque_over, 'floor': floor_over, 'wall': wall_over,
                           'elbow': elbow_over},
        }


def write_config(path, plan, info, args):
    camera = {'lookat': [1.15, 0.05, 0.85], 'distance': 3.4, 'azimuth': 120, 'elevation': -16}
    peak = float(np.max(np.abs(plan.qd_release)))
    lines = [
        '# Least-motion swing found by optimize_throw.py. Play with:',
        f'#   python play_fitted.py --config ../ur7e_throw/config/{path.name}',
        f'# Peak joint speed {math.degrees(peak):.0f} deg/s ({peak / RATED_SPEED:.0%} of the 180 deg/s rating), '
        f'total joint travel {info["travel_deg"]:.0f} deg.',
        f'# Peak joint acceleration {math.pi * peak / (2 * plan.accel_time):.1f} rad/s^2. '
        f'Peak torque fraction {max(info["torque_fraction"]):.0%} of the UR7e limits; '
        f'lowest arm point {info["lowest_z"]:.2f} m (mount 0.90 m).',
        '# This file is for the MuJoCo player; fitted_throw does not execute it.',
    ]
    body = {
        'joint_names': list(JOINTS),
        'release_position_rad': [round(float(v), 8) for v in plan.q_release],
        'release_velocity_rad_s': [round(float(v), 8) for v in plan.qd_release],
        'accel_time_s': round(plan.accel_time, 4),
        'coast_before_s': COAST,
        'coast_after_s': COAST,
        'decel_time_s': round(plan.decel_time, 4),
        'opening_delay_seconds': args.opening_delay,
        'tcp_offset_m': 0.20,
        'camera': camera,
        'gripper': {'enabled': True, 'ball_diameter_mm': 40.0, 'squeeze_mm': 7.0, 'accept_below_mm': 5.0,
                    'accept_above_mm': 1.5, 'force': 0, 'speed': 64, 'stroke_mm': 50.0,
                    'open_count': 3, 'closed_count': 248},
    }
    path.write_text('\n'.join(lines) + '\n' + yaml.safe_dump(body, sort_keys=False, default_flow_style=None))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--speed-fraction', type=float, default=0.8)
    parser.add_argument('--torque-fraction', type=float, default=0.7)
    parser.add_argument('--max-accel', type=float, default=15.0)
    parser.add_argument('--floor-z', type=float, default=0.80)
    parser.add_argument('--wall-y', type=float, default=-0.44, help='0.60 m wall less 0.10 margin and 0.06 body radius')
    parser.add_argument('--target', type=float, nargs=2, default=(2.5, 2.6))
    parser.add_argument('--opening-delay', type=float, default=0.04)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--maxiter', type=int, default=250)
    parser.add_argument('--output', type=Path, default=CONFIG_DIR / 'throw_2p5m_min_motion.yaml')
    args = parser.parse_args()
    problem = Problem(args.speed_fraction * RATED_SPEED, args.torque_fraction, args.floor_z, args.wall_y,
                      tuple(args.target))
    upper = UPPER.copy()
    upper[10] = args.max_accel
    start = time.time()
    result = differential_evolution(problem.evaluate, list(zip(LOWER, upper)), seed=args.seed,
                                    maxiter=args.maxiter, popsize=20, tol=1e-7, mutation=(0.5, 1.0),
                                    recombination=0.8, polish=False, updating='immediate')
    info = problem.evaluate(result.x, detail=True)
    plan = info['plan']
    print(f'{time.time() - start:.0f} s, cost {info["cost"]:.1f}, violations {info["violations"]}')
    print(f'travel {info["travel_deg"]:.1f} deg, drag landing {np.round(info["landing"], 3)} ({info["distance"]:.3f} m)')
    print(f'release speed {info["release_speed"]:.2f} m/s at {info["elevation_deg"]:.1f} deg, '
          f'from {np.round(info["release_position"], 3)}')
    print(f'peak joint speed {np.round(np.abs(plan.qd_release), 3)} rad/s, accel time {plan.accel_time:.3f} s')
    print(f'torque fraction {np.round(info["torque_fraction"], 3)}, lowest {info["lowest_z"]:.3f} m, '
          f'min y {info["min_y"]:.3f} m')
    if any(v > 1e-6 for v in info['violations'].values()):
        print('No swing met every limit; nothing written.')
        return
    write_config(args.output, plan, info, args)
    print(args.output)


if __name__ == '__main__':
    main()
