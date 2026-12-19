"""Fastest smooth timing along the unchanged fitted path, and the best jaw-opening point.

The joint-space path stays exactly the same; only the speed along it changes. The timing is
limited by joint speed and acceleration, then smoothed so acceleration has no sudden jumps.
Build the stored table with:
  python3 -m ur7e_throw.fitted_retime --config config/fitted_throw_candle.yaml --output data/candle_fast_retime.json
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .fitted_trajectory import ConfigError, FittedTrajectory, forward, load_settings

G = 9.81
RELEASE_DELAYS = (0.0, .06, .12)
BALL_DRAG = .5*1.2*.5*math.pi*.02**2/.0027  # 40 mm, 2.7 g ball


class RetimedTrajectory:
    position_release = True

    def __init__(self, profile_path, table, tcp=.2, yaw=0.0, start_frame=48, wrist_3_turns=0, opening_delay=0.0):
        segments = 23-(start_frame-48)
        self.geometry = FittedTrajectory(profile_path, float(segments), tcp, yaw, start_frame, wrist_3_turns)
        self.table = table
        self.dt = float(table['dt'])
        self.u, self.ud, self.udd = (np.array(table[k], dtype=float) for k in ('u', 'ud', 'udd'))
        self.t = np.arange(len(self.u))*self.dt
        self.duration = float(self.t[-1])
        self.tcp, self.yaw, self.start_frame, self.wrist_3_turns = tcp, yaw, start_frame, wrist_3_turns
        self.q = self.geometry.q
        self.release_time = float(np.interp(table['release_u'], self.u, self.t))
        # release_time is when the ball comes free; the open command goes out opening_delay earlier.
        self.command_time = self.release_time-float(opening_delay)
        self.release_pose = self.state(self.command_time)[0]
        self.trigger_pre = self.state(max(0.0, self.command_time-.08))[0]
        digest = json.dumps({k: table[k] for k in ('dt', 'u', 'release_u')}, sort_keys=True)
        self.profile_sha256 = hashlib.sha256((self.geometry.profile_sha256+digest).encode()).hexdigest()

    def state(self, t):
        t = float(np.clip(t, 0, self.duration))
        u, ud, udd = (float(np.interp(t, self.t, x)) for x in (self.u, self.ud, self.udd))
        q, qs, qss = self.geometry.state(u)
        return q, qs*ud, qss*ud*ud+qs*udd

    def waypoints(self):
        times = np.unique(np.r_[self.t[::5], self.command_time, self.release_time, self.duration])
        points = []
        for t in times:
            q, qd, _ = self.state(float(t))
            points.append((float(t), q, np.zeros(6) if t in (0.0, self.duration) else qd))
        return points

    def sample_times(self, period=.004):
        return np.unique(np.r_[np.arange(0, self.duration, period), self.release_time, self.duration])

    def extrema(self):
        states = [self.state(float(t)) for t in self.t]
        q, qd, qdd = (np.array([s[k] for s in states]) for k in range(3))
        jerk = np.gradient(qdd, self.dt, axis=0)
        return q.min(axis=0), q.max(axis=0), np.array([np.abs(qd).max(axis=0), np.abs(qdd).max(axis=0), np.abs(jerk).max(axis=0)])


def _fastest_profile(geometry, speed, accel, grid=1800):
    end = float(geometry.segments)
    u = np.linspace(0, end, grid+1)
    step = u[1]-u[0]
    states = [geometry.state(float(x)) for x in u]
    qs, qss = np.array([s[1] for s in states]), np.array([s[2] for s in states])
    limit = np.minimum(400.0, np.min((speed/np.maximum(np.abs(qs), 1e-9))**2, axis=1))

    def accel_range(i, b):
        low, high = -1e9, 1e9
        for first, second in zip(qs[i], qss[i]):
            if abs(first) < 1e-7:
                if abs(second*b) > accel:
                    return None
                continue
            x, y = (-accel-second*b)/first, (accel-second*b)/first
            low, high = max(low, min(x, y)), min(high, max(x, y))
        return low, high

    reachable = np.zeros(grid+1)
    for i in range(grid-1, -1, -1):
        def feasible(b):
            r = accel_range(i, b)
            return r is not None and max(r[0], -b/(2*step)) <= min(r[1], (reachable[i+1]-b)/(2*step))+1e-12
        low, high = 0.0, float(limit[i])
        if feasible(high):
            low = high
        else:
            for _ in range(45):
                middle = (low+high)/2
                low, high = (middle, high) if feasible(middle) else (low, middle)
        reachable[i] = low
    b = np.zeros(grid+1)
    for i in range(grid):
        r = accel_range(i, b[i])
        a = max(max(r[0], -b[i]/(2*step)), min(r[1], (reachable[i+1]-b[i])/(2*step)))
        b[i+1] = min(reachable[i+1], max(0.0, b[i]+2*step*a))
    rate = np.sqrt(b)
    return u, np.r_[0, np.cumsum(2*step/np.maximum(rate[:-1]+rate[1:], 1e-6))]


def build_table(profile_path, settings, speed_limit=2.9, accel_limit=14.0, smooth=.06, dt=.002):
    geometry = FittedTrajectory(profile_path, float(23-(settings['start_frame']-48)), settings['tcp_offset_m'],
                                settings['yaw_rad'], settings['start_frame'], settings['wrist_3_turns'])
    speed, accel = speed_limit, accel_limit
    for _ in range(30):
        u, time_at = _fastest_profile(geometry, speed, accel)
        t = np.arange(0, time_at[-1]+dt, dt)
        rate = np.gradient(np.interp(t, time_at, u), dt)
        width = max(3, int(smooth/dt)) | 1
        kernel = np.hanning(width+2)[1:-1]
        rate = np.convolve(np.r_[np.zeros(width), rate, np.zeros(width)], kernel/kernel.sum(), mode='same')
        rate[0], rate[-1] = 0.0, 0.0
        position = np.r_[0, np.cumsum((rate[1:]+rate[:-1])*dt/2)]
        rate *= u[-1]/position[-1]
        position *= u[-1]/position[-1]
        rate_dot = np.gradient(rate, dt)
        states = [geometry.state(float(x)) for x in position]
        qd = np.array([s[1]*r for s, r in zip(states, rate)])
        qdd = np.array([s[2]*r*r+s[1]*a for s, r, a in zip(states, rate, rate_dot)])
        if np.abs(qd).max() <= speed_limit and np.abs(qdd).max() <= accel_limit:
            return {'dt': dt, 'u': position.round(6).tolist(), 'ud': rate.round(6).tolist(), 'udd': rate_dot.round(5).tolist(),
                    'release_u': 0.0}
        speed, accel = speed*.985, accel*.96
    raise ConfigError('Could not find a smooth timing inside the joint limits')


def _ball_state(plan, t):
    q, qd, _ = plan.state(t)
    ball, jacobian, tool, _ = forward(q, plan.tcp)
    return ball, jacobian[:3]@qd, tool


def landing_with_drag(position, velocity, floor):
    x, v = np.array(position, dtype=float), np.array(velocity, dtype=float)
    while x[2] > floor:
        v += (-BALL_DRAG*np.linalg.norm(v)*v+np.array([0, 0, -G]))*.002
        x += v*.002
    return x


def clears_gripper(plan, t0):
    ball, velocity, _ = _ball_state(plan, t0)
    for k in range(1, 120):
        tau = k*.004
        position = ball+velocity*tau+np.array([0, 0, -.5*G*tau*tau])
        _, _, tool = _ball_state(plan, min(plan.duration, t0+tau))
        local = tool[:3, :3].T@(position-tool[:3, 3])
        along = local[2]-plan.tcp
        if along < -.008:
            return False
        if math.hypot(local[0], local[1]) >= .055 or along >= .06:
            return True
    return False


def choose_release(plan, floor):
    """Latest-jaw-safe release: best worst-case landing distance over the jaw delays."""
    best = None
    for t in np.arange(.08, plan.duration-.2, .01):
        if not all(clears_gripper(plan, float(t+d)) for d in RELEASE_DELAYS):
            continue
        reach = [float(np.hypot(*landing_with_drag(*_ball_state(plan, float(t+d))[:2], floor)[:2])) for d in RELEASE_DELAYS]
        if best is None or min(reach) > best[0]:
            best = (min(reach), float(t), reach)
    if best is None:
        raise ConfigError('No release point clears the gripper')
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    settings = load_settings(args.config)
    root = Path(__file__).resolve().parents[1]
    profile = root/'data/tossingbot_v4.json'
    table = build_table(profile, settings)
    plan = RetimedTrajectory(profile, table, settings['tcp_offset_m'], settings['yaw_rad'], settings['start_frame'], settings['wrist_3_turns'])
    worst, release, reach = choose_release(plan, -settings['mount_height_m'])
    table['release_u'] = round(float(np.interp(release, plan.t, plan.u)), 6)
    args.output.write_text(json.dumps(table, separators=(',', ':')))
    print(f'path {plan.duration:.3f} s, release {release:.3f} s, landing with drag {[round(x, 2) for x in reach]} m')


if __name__ == '__main__':
    main()
