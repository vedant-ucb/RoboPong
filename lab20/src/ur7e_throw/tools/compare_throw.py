#!/usr/bin/env python3
"""Compare a recorded real throw (record_throw.py CSV) with the planned swing in its config.

    python3 src/ur7e_throw/tools/compare_throw.py \
        --config src/ur7e_throw/config/Nov21/throw_2p5m_release_params_v4.yaml --csv throw_run1.csv

The generated swing is a straight line in joint space, q = q_release + s * qd_release, so
the measured joint velocity projected on qd_release gives one number, s_dot:
    s_dot = 1.0  -> the arm is at the planned speed (coast phase)
    s_dot = 0.8  -> every joint is at 80 % of the planned speed -> ball ~0.8x, range ~0.64x
It answers: was the arm slower than planned (speed scaling / safety / torque), did it
leave the planned path, and when did the gripper command go out compared with the plan.
"""
import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ur7e_throw.fitted_trajectory import JOINT_NAMES, forward  # noqa: E402
from ur7e_throw.robot_limits import MEASURED, LimitedPlayback  # noqa: E402
from ur7e_throw.whip import load_whip  # noqa: E402

G = 9.81


def load_csv(path):
    js, ref, scale, logs = [], [], [], []
    with open(path) as f:
        for row in csv.reader(f):
            if not row:
                continue
            kind, t = row[0], float(row[1])
            if kind == 'js':
                js.append([t] + [float(x) for x in row[2:14]])
            elif kind == 'ref':
                ref.append([t] + [float(x) for x in row[2:14]])
            elif kind in ('scale', 'ctrlscale'):
                scale.append((t, float(row[2])))
            elif kind == 'log':
                logs.append((t, ','.join(row[2:])))
    js = np.array(js) if js else np.zeros((0, 13))
    ref = np.array(ref) if ref else np.zeros((0, 13))
    return js[np.argsort(js[:, 0])], ref, np.array(scale) if scale else np.zeros((0, 2)), logs


def ball(q, qd, plan):
    p, jac, _, _ = forward(q, plan.tcp)
    return p, jac[:3] @ qd


def vacuum_range(p, v, mount):
    """Horizontal distance from the base axis where a drag-free ball reaches the floor."""
    z0 = p[2] + mount
    t = (v[2] + math.sqrt(max(v[2] ** 2 + 2 * G * z0, 0.0))) / G
    return math.hypot(p[0] + v[0] * t, p[1] + v[1] * t)


def describe(label, p, v, mount):
    speed = np.linalg.norm(v)
    elev = math.degrees(math.atan2(v[2], math.hypot(v[0], v[1])))
    print(f'  {label:34s} {speed:5.2f} m/s  elev {elev:5.1f} deg  '
          f'height {p[2] + mount:4.2f} m  -> drag-free range {vacuum_range(p, v, mount):4.2f} m')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--csv', required=True)
    ap.add_argument('--plot', help='PNG to write (default: next to the CSV)')
    ap.add_argument('--gripper-delays', default='0.034,0.06,0.08,0.10,0.15',
                    help='seconds from the open command to the ball coming free, to try')
    args = ap.parse_args()

    plan, settings = load_whip(args.config)
    mount = settings['mount_height_m']
    js, ref, scale, logs = load_csv(args.csv)
    if len(js) < 10:
        raise SystemExit('No /joint_states rows in the CSV')
    t, q, qd = js[:, 0], js[:, 1:7], js[:, 7:13]
    u = plan.qd_release / np.dot(plan.qd_release, plan.qd_release)
    s_act, sdot_act = (q - plan.q_release) @ u, qd @ u
    off_path = np.linalg.norm((q - plan.q_release) - np.outer(s_act, plan.qd_release), axis=1)

    # Plan on a fine grid.
    tp = np.arange(0.0, plan.duration + 1e-9, 0.001)
    qp = np.array([plan.state(x)[0] for x in tp])
    qdp = np.array([plan.state(x)[1] for x in tp])
    sdot_plan = qdp @ u
    q0 = qp[0]

    # Align: the first sample where the arm has moved 0.01 rad from the start pose.
    moved = np.max(np.abs(q - q0), axis=1) > 0.01
    if not moved.any():
        raise SystemExit('The arm never left the swing start pose in this recording')
    i0 = int(np.argmax(moved))
    if np.max(np.abs(q[max(i0 - 1, 0)] - q0)) > 0.05:
        print('WARNING: the arm was not at the swing start pose before it moved; '
              'was the recorder started before the swing?')
    tp0 = tp[int(np.argmax(np.max(np.abs(qp - q0), axis=1) > 0.01))]
    shift = t[i0] - tp0            # real time = plan time + shift (at the start)
    swing = (t >= t[i0] - 0.2) & (t <= t[i0] + 3 * plan.duration)
    tr = t - shift

    print(f'Plan: {plan.duration:.3f} s swing, release (path) at {plan.path_release_time:.3f} s, '
          f'jaws commanded at {plan.command_time:.3f} s, opening delay {plan.release_time - plan.command_time:.3f} s')
    print(f'Recording: {len(js)} joint states, {1 / np.median(np.diff(t)):.0f} Hz')

    # 1. Speed: s_dot and per-joint peaks.
    peak = np.max(sdot_act[swing])
    print(f'\n1) SPEED  peak s_dot measured {peak:.3f}  (plan 1.000).  '
          f'Ball speed scales with s_dot, range ~ s_dot^2.')
    print('   joint             plan peak  real peak   ratio   (rad/s)')
    for j, name in enumerate(JOINT_NAMES):
        pp = np.max(np.abs(qdp[:, j]))
        if pp < 1e-3:
            continue
        rp = np.max(np.abs(qd[swing, j]))
        print(f'   {name:18s} {pp:8.3f}  {rp:9.3f}  {rp / pp:6.3f}')
    real_end = t[swing][np.nonzero(np.abs(sdot_act[swing]) > 0.02)[0][-1]] if (np.abs(sdot_act[swing]) > 0.02).any() else t[i0]
    plan_end = tp[np.nonzero(np.abs(sdot_plan) > 0.02)[0][-1]]
    print(f'   swing took {real_end - t[i0]:.3f} s real vs {plan_end - tp0:.3f} s planned '
          '(longer = the controller slowed the trajectory clock)')
    if len(scale):
        sw = (scale[:, 0] >= t[i0] - 0.5) & (scale[:, 0] <= real_end + 0.2)
        if sw.any():
            vals = scale[sw, 1]
            vals = np.where(vals > 1.5, vals / 100.0, vals)
            print(f'   robot speed scaling during the swing: min {vals.min():.3f}, mean {vals.mean():.3f} '
                  '(below 1.0 = slider not at 100 % or the robot slowed itself for safety limits)')
    else:
        print('   (no speed scaling rows recorded)')
    if len(ref):
        # The scaled controller reports its reference velocity BEFORE speed scaling, so the
        # arm is following it if measured s_dot ~= reference s_dot * speed scaling.
        rsd = ref[:, 7:13] @ u
        rw = (ref[:, 0] >= t[i0]) & (ref[:, 0] <= real_end) & (np.abs(rsd) > 0.05)
        if rw.any() and len(scale):
            sv = np.where(scale[:, 1] > 1.5, scale[:, 1] / 100.0, scale[:, 1])
            expected = rsd[rw] * np.interp(ref[rw, 0], scale[:, 0], sv)
            measured = np.interp(ref[rw, 0], t, sdot_act)
            ratio = np.median(measured / expected)
            print(f'   measured / (controller reference x speed scaling) = {ratio:.3f}: ~1.0 means the arm '
                  'follows the controller and the slowdown is the robot\'s speed scaling (slider or safety '
                  'limit); well below 1.0 means the joints cannot keep up (torque/acceleration)')
    # The robot_limits model's prediction for this run (cap from the config, slider from the data).
    model = LimitedPlayback(plan, settings['robot_limits'] or MEASURED, plan.release_time - plan.command_time)
    tm = np.arange(0.0, model.duration, 0.001)
    tm0 = tm[int(np.argmax([np.max(np.abs(model.state(x)[0] - q0)) > 0.01 for x in tm]))]
    sdot_model = np.array([model.state(x)[1] @ u for x in tm])
    print(f"   robot_limits model (flange cap {model.limits['tool_speed_m_s']:.2f} m/s): peak s_dot "
          f"{sdot_model.max():.3f}, min scaling {model.min_rate:.3f}, swing "
          f"{tm[np.nonzero(np.abs(sdot_model) > 0.02)[0][-1]] - tm0:.3f} s (measured as above). "
          'If these disagree with the measurement, the pendant limits changed: refit robot_limits.')
    print(f'   max distance from the planned joint line during the swing: {np.max(off_path[swing]):.3f} rad')

    # 2. Release timing.
    s_cmd_plan = (plan.state(plan.command_time)[0] - plan.q_release) @ u
    i_cmd = None
    opened = [lt for lt, text in logs if 'opening the gripper' in text]
    print('\n2) RELEASE')
    if opened:
        t_cmd = opened[-1]
        i_cmd = int(np.argmin(np.abs(t - t_cmd)))
        print(f'   gripper open command logged at real s = {s_act[i_cmd]:+.4f} (plan {s_cmd_plan:+.4f}); '
              f's_dot there {sdot_act[i_cmd]:.3f}')
        print(f'   in time: {t_cmd - shift:.3f} s after the swing start on the plan clock '
              f'(plan {plan.command_time:.3f} s)')
    else:
        print('   no "opening the gripper" log line (dry run, or /rosout not recorded); '
              'using the moment the arm passed the planned command pose')
        past = np.nonzero(swing & (s_act >= s_cmd_plan))[0]
        if len(past):
            i_cmd = int(past[0])
            t_cmd = t[i_cmd]
    pr, vr = ball(plan.state(plan.release_time)[0], plan.state(plan.release_time)[1], plan)
    print('\n3) BALL at release (drag-free range; the sim adds drag, so compare plan vs real, not with the sim number)')
    describe('plan', pr, vr, mount)
    if i_cmd is not None:
        for d in [float(x) for x in args.gripper_delays.split(',')]:
            k = int(np.argmin(np.abs(t - (t_cmd + d))))
            p, v = ball(q[k], qd[k], plan)
            describe(f'real, ball free {d * 1000:.0f} ms after cmd', p, v, mount)
        print('   Measure the real delay with gripper_latency.py and read the matching row.')

    # Plot.
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('\n(matplotlib not installed: no plot)')
        return
    out = args.plot or str(Path(args.csv).with_suffix('.png'))
    fig, ax = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    ax[0].plot(tp, sdot_plan, 'k--', label='plan')
    ax[0].plot(tr[swing], sdot_act[swing], label='measured')
    if len(ref):
        ax[0].plot(ref[:, 0] - shift, ref[:, 7:13] @ u, ':', label='controller reference')
    ax[0].plot(tm - tm0 + tp0, sdot_model, '--', color='tab:green', label='robot_limits model')
    ax[0].set_ylabel('s_dot (1 = planned speed)')
    for a in ax:
        a.axvline(plan.command_time, color='r', lw=0.8)
        if i_cmd is not None:
            a.axvline(t_cmd - shift, color='m', lw=0.8)
    ax[0].legend(title='red: planned open cmd, magenta: real open cmd')
    for j in range(6):
        if np.max(np.abs(qdp[:, j])) > 1e-3:
            line, = ax[1].plot(tr[swing], qd[swing, j], label=JOINT_NAMES[j])
            ax[1].plot(tp, qdp[:, j], '--', color=line.get_color())
    ax[1].set_ylabel('joint velocity rad/s (dashed = plan)')
    ax[1].legend(fontsize=8)
    if len(scale):
        vals = np.where(scale[:, 1] > 1.5, scale[:, 1] / 100.0, scale[:, 1])
        ax[2].plot(scale[:, 0] - shift, vals, label='speed scaling')
    ax[2].plot(tr[swing], off_path[swing], label='off planned line (rad)')
    ax[2].set_xlabel('plan time (s)')
    ax[2].legend()
    ax[2].set_xlim(-0.2, plan.duration + 0.5)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f'\nPlot: {out}')


if __name__ == '__main__':
    main()
