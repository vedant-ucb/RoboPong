"""pick_throw in the MuJoCo contact sim: route, pick, carry, throw.

    python3 src/ur7e_sim/play_pick.py --config src/ur7e_throw/config/Nov24/throw_range_v6_0p8_to_1p7m.yaml --range 1.2
    ... --headless           numbers only
    ... --route-speedup 1    play the route moves at the robot's real (100 % slider) speed

Plays what `ros2 run ur7e_throw pick_throw ... --execute` does, with the same route
(pick_route.pick_moves) and the same pick file (--pick, default config/Nov24/ball_pick.yaml):

    tuck -> throw start (fitted_transit route; --no-tuck starts at the throw start)
    -> above the pick -> straight down with the jaws open -> close the jaws on the ball
    -> straight up -> back to the throw start, carrying the ball
    -> the throw (play_fitted's contact sim, robot_limits slowdown included)

The sim has no table, so the ball is held in place at the pick spot until both pads touch it
(or the jaws finish closing); from then on it is free and only the grip holds it. The report
says whether the ball sat between the pads when the hand arrived, whether the grip took it, and
whether it stayed in the hand along the route. The route moves are played --route-speedup times
faster than the robot plays them (the real durations are printed).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import play_fitted as pf  # noqa: E402  (also puts ur7e_throw on the path)
from hande_model import OPEN_TARGET_M, load_scene  # noqa: E402
from ur7e_throw.fitted_transit import TUCK, approach_moves  # noqa: E402
from ur7e_throw.pick_route import load_pick, pick_moves, pick_report  # noqa: E402
from ur7e_throw.whip import load_whip  # noqa: E402

DEFAULT_PICK = ROOT.parent / 'ur7e_throw' / 'config' / 'Nov24' / 'ball_pick.yaml'
HOLD_S = 0.3


class Sim:
    def __init__(self, model, data, ids, pace):
        self.model, self.data, self.ids, self.pace = model, data, ids, pace
        self.mass = np.zeros((model.nv, model.nv))
        self.jaw = OPEN_TARGET_M
        self.pin = None              # ball held here (world) until released
        self.min_ball_offset = math.inf
        self.max_carry_offset = 0.0
        self.carrying = False
        self.stopped = False
        self.watch_touch = False     # on the way down with open jaws: any pad touching the ball?
        self.touched = []

    def set_jaws(self, target):
        for side in ('left', 'right'):
            self.data.ctrl[self.ids['jaws'][side][1]] = target

    def step(self, q_des, qd_des, qdd_des=None):
        m, d, ids = self.model, self.data, self.ids
        if self.pace is not None and not self.pace.running():
            self.stopped = True
            return False
        if self.pin is not None:
            adr = ids['ball_q']
            d.qpos[adr:adr + 3] = self.pin
            d.qpos[adr + 3:adr + 7] = (1, 0, 0, 0)
            dof = m.jnt_dofadr[m.joint('ball_free').id]
            d.qvel[dof:dof + 6] = 0
        self.set_jaws(self.jaw)
        mujoco.mj_fullM(m, d, self.mass)
        d.ctrl[ids['arm_ctrl']] = pf.arm_torque(m, d, ids, q_des, qd_des, self.mass, qdd_des)
        pf.apply_air(m, d, ids)
        if self.pace is not None and self.pace.viewer is not None:
            with self.pace.viewer.lock():
                mujoco.mj_step(m, d)
        else:
            mujoco.mj_step(m, d)
        if self.watch_touch:
            touching, _, _ = pf.contact_state(m, d, ids)
            if touching:
                self.touched.append(float(d.time))
        offset = float(np.linalg.norm(d.xpos[ids['ball_body']] - d.site_xpos[ids['grasp_site']]))
        if self.carrying:
            self.max_carry_offset = max(self.max_carry_offset, offset)
        if self.pace is not None and not self.pace.tick():
            self.stopped = True
            return False
        return True

    def move(self, move, speedup):
        """Play one rest-to-rest route move (fitted_transit.Move: cubic in time)."""
        seconds = move.seconds / speedup
        start, end = np.array(move.start), np.array(move.end)
        for k in range(int(seconds / self.model.opt.timestep) + 1):
            f = min(k * self.model.opt.timestep / seconds, 1.0)
            q = start + (end - start) * (3 * f ** 2 - 2 * f ** 3)
            qd = (end - start) * (6 * f - 6 * f ** 2) / seconds
            qdd = (end - start) * (6 - 12 * f) / seconds ** 2
            if not self.step(q, qd, qdd):
                return False
        return True

    def hold(self, q, seconds):
        for _ in range(int(seconds / self.model.opt.timestep)):
            if not self.step(q, np.zeros(6)):
                return False
        return True


def grasp_world(model, data, ids, q):
    """Where the sim's grasp centre is with the arm at q (positions only, state restored)."""
    saved = data.qpos.copy()
    data.qpos[ids['arm_q']] = q
    mujoco.mj_kinematics(model, data)
    point = data.site_xpos[ids['grasp_site']].copy()
    data.qpos[:] = saved
    mujoco.mj_forward(model, data)
    return point


def play(config, range_m=None, pick_path=DEFAULT_PICK, from_tuck=True, speedup=4.0, show=True,
         as_planned=False, flight_s=4.0, base_angle_deg=None):
    base_plan, settings = load_whip(config, range_m, base_angle_deg)
    pick = load_pick(pick_path)
    pick_report(base_plan, settings, pick)          # the same checks pick_throw runs
    plan, _, grip, jaw_speed = pf.load_plan(config, as_planned, range_m, base_angle_deg)
    start = base_plan.state(0.0)[0]
    down, up = pick_moves(start, pick, settings)
    route = approach_moves(start, settings['transit']) if from_tuck else []
    model, data = load_scene()
    ids = pf._ids(model)
    q0 = np.array(TUCK if from_tuck else start, dtype=float)
    data.qpos[ids['arm_q']] = q0
    for side in ('left', 'right'):
        data.qpos[ids['jaws'][side][0]] = OPEN_TARGET_M
    mujoco.mj_forward(model, data)

    def run(viewer):
        pace = pf._Pace(viewer, data) if viewer is not None else None
        sim = Sim(model, data, ids, pace)
        sim.pin = grasp_world(model, data, ids, pick['pose'])   # the ball waits at the pick spot
        steps = []
        for m in route:
            if not sim.move(m, speedup):
                return sim, steps, None
            steps.append(('tuck -> start', m.name, m.seconds))
        sim.watch_touch = True
        for m in down:
            if not sim.move(m, speedup):
                return sim, steps, None
            steps.append(('to pick', m.name, m.seconds))
        sim.hold(pick['pose'], HOLD_S)
        sim.watch_touch = False
        arrival = float(np.linalg.norm(data.xpos[ids['ball_body']] - data.site_xpos[ids['grasp_site']]))
        # Close the jaws at the gripper's speed; let go of the ball once both pads touch it.
        while sim.jaw > grip and not sim.stopped:
            sim.jaw = max(grip, sim.jaw - jaw_speed * model.opt.timestep)
            sim.step(pick['pose'], np.zeros(6))
            touching, _, _ = pf.contact_state(model, data, ids)
            if sim.pin is not None and touching.keys() == set(pf.PAD_NAMES):
                sim.pin = None
        sim.pin = None
        sim.hold(pick['pose'], HOLD_S)
        touching, _, _ = pf.contact_state(model, data, ids)
        gripped = touching.keys() == set(pf.PAD_NAMES)
        sim.carrying = True
        for m in up:
            if not sim.move(m, speedup):
                return sim, steps, None
            steps.append(('from pick', m.name, m.seconds))
        sim.carrying = False
        offset = float(np.linalg.norm(data.xpos[ids['ball_body']] - data.site_xpos[ids['grasp_site']]))
        pick_result = {'ball_offset_at_arrival_m': arrival, 'gripped': gripped,
                       'pads_touched_ball_before_closing': bool(sim.touched),
                       'held_along_route': gripped and sim.max_carry_offset < 0.01 and offset < 0.01,
                       'max_ball_offset_along_route_m': sim.max_carry_offset}
        if sim.stopped:
            return sim, steps, None
        # The throw: play_fitted's contact sim from the start pose (it re-seats the ball in the grip).
        report, samples = pf._play_loaded(model, data, ids, plan, start, flight_s, viewer, grip, jaw_speed, config)
        report['pick'] = pick_result
        return sim, steps, (report, samples)

    if show:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            pf._frame(viewer, getattr(plan, 'camera', None) or settings.get('camera'))
            sim, steps, result = run(viewer)
    else:
        sim, steps, result = run(None)
    return steps, result, speedup


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--range', type=float, dest='range_m', metavar='M')
    ap.add_argument('--pick', type=Path, default=DEFAULT_PICK)
    ap.add_argument('--base-angle', type=float, metavar='DEG', dest='base_angle',
                    help='Turn the whole throw about the base axis (degrees, counter-clockwise from above)')
    ap.add_argument('--no-tuck', action='store_true', help='start at the throw start pose (skip the route from tuck)')
    ap.add_argument('--route-speedup', type=float, default=4.0,
                    help='play the route moves this many times faster than the robot (default 4)')
    ap.add_argument('--headless', action='store_true')
    ap.add_argument('--as-planned', action='store_true', help='throw at full planned speed (ignore robot_limits)')
    args = ap.parse_args()
    if args.route_speedup <= 0:
        ap.error('--route-speedup must be positive')
    steps, result, speedup = play(args.config, args.range_m, args.pick, not args.no_tuck, args.route_speedup,
                                  show=not args.headless, as_planned=args.as_planned, base_angle_deg=args.base_angle)
    total = sum(s for _, _, s in steps)
    print(f'Route: {len(steps)} moves, {total:.0f} s on the robot at 100 % slider (played {speedup:g}x faster here).')
    for phase, name, seconds in steps:
        print(f'  {phase:13s} {name:44s} {seconds:5.1f} s')
    if result is None:
        print('Stopped before the throw.')
        return
    report, _ = result
    p = report['pick']
    print(f"Pick: open jaws {'TOUCHED the ball' if p['pads_touched_ball_before_closing'] else 'cleared the ball'} "
          f"on the way down; gripped: {'yes' if p['gripped'] else 'NO'}; stayed in the hand along the route: "
          f"{'yes' if p['held_along_route'] else 'NO'} (max {p['max_ball_offset_along_route_m'] * 1000:.1f} mm).")
    sep, land = report.get('separation') or {}, report.get('landing')
    print(f"Throw: separation at {sep.get('time_s', float('nan')):.3f} s, {sep.get('speed_m_s', float('nan')):.2f} m/s; "
          + (f"landing {math.hypot(*land['ball_position_m'][:2]):.3f} m from the base, heading "
             f"{math.degrees(math.atan2(land['ball_position_m'][1], land['ball_position_m'][0])):+.1f} deg" if land else 'no landing'))
    out = ROOT / 'outputs' / (args.config.stem + (f'_range_{args.range_m:g}m' if args.range_m is not None else '')
                              + (f'_base_{args.base_angle:g}deg' if args.base_angle is not None else '')
                              + '_pick') / 'report.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'route': [{'phase': a, 'name': b, 'seconds': c} for a, b, c in steps], **report},
                              indent=2, default=float))
    print(out)


if __name__ == '__main__':
    main()
