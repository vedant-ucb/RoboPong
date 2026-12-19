"""CPU contact rollout adapted from rl.watch for XYZ scoring."""
import mujoco
import numpy as np

from play_fitted import OPEN_TARGET_M, apply_air, arm_torque, contact_state, settle_grasp
from rl.watch import _Pace, _hold, commanded_state


def play_swing(model, data, ids, viewer, swing, grip, jaw_speed, slow=1.0, flight_s=3.0, hold_s=1.0,
               target=None, flight_observer=None, frame_observer=None):
    """Run one command. Returns the landing, None if the ball misses the floor, or 'closed'.

    `target` is a world point. The landing then also carries the closest the ball came to it
    after it left the hand.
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
        if flight_observer is not None and sim_t >= open_at:
            flight_observer(data.xpos[ids['ball_body']], data.site_xpos[ids['grasp_site']])
        if separated_at is not None and target is not None:
            gap = float(np.linalg.norm(data.xpos[ids['ball_body']] - target))
            if closest is None or gap < closest:
                closest = gap
        if separated_at is not None and data.xpos[ids['ball_body']][2] <= 0.02 and linear[2] < 0:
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
