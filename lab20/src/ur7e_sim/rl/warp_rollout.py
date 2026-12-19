"""Contact throws for a batch of swings, stepped together on MuJoCo Warp.

Each world is the Hand-E scene. The arm torque is the same inverse-dynamics PD as
play_fitted: kp 800, kv 56, plus the commanded joint acceleration, clipped to the
motor limits. The jaws are the position actuators. Air load is the same drag,
Magnus, and spin damping, applied at the ball. The landing is the ball position
when it crosses the floor after the jaws are told to open.
"""
import math

import numpy as np

DT = 0.001
SETTLE_S = 0.25
FLIGHT_S = 3.0
MAX_SWING_S = 8.0
ARM_KP = 800.0
ARM_KV = 56.0

_RUNNER = None


def gpu_ready():
    """True when Warp can see an NVIDIA GPU."""
    try:
        import warp as wp
        wp.init()
    except Exception:
        return False
    device = wp.get_device()
    return bool(getattr(device, 'is_cuda', False))


def _tape(swing, steps, settle_steps):
    """Command samples at DT, with a hold in front so the grasp can settle."""
    q = np.zeros((steps, 6), dtype=np.float32)
    qd = np.zeros((steps, 6), dtype=np.float32)
    qdd = np.zeros((steps, 6), dtype=np.float32)
    duration = _duration(swing)
    q0, _, _ = _command(swing, 0.0)
    open_at = _open_time(swing)
    for index in range(steps):
        sim_t = (index - settle_steps) * DT
        if sim_t <= 0.0:
            q[index] = q0
            continue
        if sim_t >= duration:
            q[index] = _command(swing, duration)[0]
            continue
        sample_q, sample_qd, sample_qdd = _command(swing, sim_t)
        q[index] = sample_q
        qd[index] = sample_qd
        qdd[index] = sample_qdd
    open_step = settle_steps + int(round(open_at / DT))
    return q, qd, qdd, int(np.clip(open_step, 1, steps - 1))


def _duration(swing):
    if 'plan' in swing:
        return float(swing['plan'].duration)
    return float(swing['times'][-1])


def _open_time(swing):
    if 'plan' in swing:
        return float(swing['plan'].command_time)
    return float(swing['times'][int(swing['release_index'])])


def _command(swing, t):
    if 'plan' in swing:
        from rl.watch import commanded_state
        return commanded_state(swing, t)
    times = np.asarray(swing['times'], dtype=float)
    t = float(np.clip(t, times[0], times[-1]))
    index = int(np.searchsorted(times, t, side='right') - 1)
    index = min(max(index, 0), len(times) - 2)
    span = float(times[index + 1] - times[index])
    blend = 0.0 if span <= 1e-9 else (t - float(times[index])) / span
    def mix(name):
        values = np.asarray(swing[name], dtype=float)
        return (1.0 - blend) * values[index] + blend * values[index + 1]
    return mix('q'), mix('qd'), mix('qdd')


class Batch:
    """One GPU model and a fixed world count. Reused across training iterations."""

    def __init__(self, nworld):
        import mujoco_warp as mjw
        import warp as wp
        from ball_aero import (
            DRAG_COEFFICIENT, DYNAMIC, MAGNUS_COEFFICIENT, RADIUS_M, SPIN_COEFFICIENT)
        from hande_model import EFFORT_LIMITS, load_scene
        from play_fitted import _ids

        self.wp = wp
        self.mjw = mjw
        self.nworld = int(nworld)
        model, _ = load_scene()
        ids = _ids(model)
        self.model = model
        self.arm_q = np.asarray(ids['arm_q'], dtype=int)
        self.jaw_q = np.array([ids['jaws']['left'][0], ids['jaws']['right'][0]], dtype=int)
        self.ball_q = int(ids['ball_q'])
        self.ball_v = int(model.jnt_dofadr[model.joint('ball_free').id])
        self.ball_body = int(ids['ball_body'])
        self.grasp_site = int(ids['grasp_site'])
        self.nq = int(model.nq)
        self.nv = int(model.nv)
        self.nbody = int(model.nbody)
        self.limits = wp.array(np.asarray(EFFORT_LIMITS, dtype=np.float32), dtype=float)
        self.m = mjw.put_model(model)
        self.d = mjw.make_data(model, nworld=self.nworld, nconmax=16, njmax=64)
        steps = _max_steps()
        self.max_steps = steps
        self.q_cmd = wp.zeros((self.nworld, steps, 6), dtype=float)
        self.qd_cmd = wp.zeros((self.nworld, steps, 6), dtype=float)
        self.qdd_cmd = wp.zeros((self.nworld, steps, 6), dtype=float)
        self.open_step = wp.zeros(self.nworld, dtype=int)
        self.jaw = wp.zeros(self.nworld, dtype=float)
        self.grip = wp.zeros(1, dtype=float)
        self.jaw_speed = wp.zeros(1, dtype=float)
        self.qacc_in = wp.zeros((self.nworld, self.nv), dtype=float)
        self.m_out = wp.zeros((self.nworld, self.nv), dtype=float)
        self.step = wp.zeros(1, dtype=int)
        self.landed = wp.zeros(self.nworld, dtype=int)
        self.landing = wp.zeros((self.nworld, 3), dtype=float)
        self._drag = float(DYNAMIC * DRAG_COEFFICIENT)
        self._magnus = float(DYNAMIC * MAGNUS_COEFFICIENT * RADIUS_M)
        self._spin = float(DYNAMIC * SPIN_COEFFICIENT * RADIUS_M ** 3)
        self._kernels = _kernels()
        self.graph = self._capture()

    def score(self, swings, grip, jaw_speed, flight_s=FLIGHT_S, settle_s=SETTLE_S):
        if len(swings) != self.nworld:
            raise ValueError(f'batch holds {self.nworld} worlds, got {len(swings)} swings')
        wp = self.wp
        settle_steps = int(round(settle_s / DT))
        flight_steps = int(round(flight_s / DT))
        durations = [_duration(swing) for swing in swings]
        swing_steps = int(math.ceil(max(durations) / DT)) + 1
        steps = settle_steps + swing_steps + flight_steps
        if steps > self.max_steps:
            raise ValueError(f'swing of {max(durations):.2f}s needs {steps} steps, cap is {self.max_steps}')
        q = np.zeros((self.nworld, self.max_steps, 6), dtype=np.float32)
        qd = np.zeros_like(q)
        qdd = np.zeros_like(q)
        open_step = np.zeros(self.nworld, dtype=np.int32)
        for world, swing in enumerate(swings):
            world_q, world_qd, world_qdd, open_step[world] = _tape(swing, steps, settle_steps)
            q[world, :steps] = world_q
            qd[world, :steps] = world_qd
            qdd[world, :steps] = world_qdd
        wp.copy(self.q_cmd, wp.array(q, dtype=float))
        wp.copy(self.qd_cmd, wp.array(qd, dtype=float))
        wp.copy(self.qdd_cmd, wp.array(qdd, dtype=float))
        wp.copy(self.open_step, wp.array(open_step, dtype=int))
        self._reset(q[:, 0, :], float(grip))
        self.grip.fill_(float(grip))
        self.jaw_speed.fill_(float(jaw_speed))
        self.jaw.fill_(float(grip))
        self.step.zero_()
        self.landed.zero_()
        self.landing.fill_(float('nan'))
        earliest = int(open_step.min())
        for index in range(steps):
            wp.capture_launch(self.graph)
            if index > earliest and index % 200 == 199:
                if int(self.landed.numpy().min()) == 1:
                    break
        landed = self.landed.numpy()
        landing = self.landing.numpy()
        out = []
        for world in range(self.nworld):
            out.append(None if int(landed[world]) == 0 else np.asarray(landing[world], dtype=float))
        return out

    def _capture(self):
        """One simulation step, replayed for the whole throw. The command index lives on device."""
        wp = self.wp
        fill, apply, record, bump, _place = self._kernels
        with wp.ScopedCapture() as capture:
            wp.launch(
                fill, dim=self.nworld,
                inputs=[
                    self.step, self.d.qpos, self.d.qvel, self.q_cmd, self.qd_cmd, self.qdd_cmd,
                    self.max_steps, self.nv, self.qacc_in,
                ])
            self.mjw.mul_m(self.m, self.d, self.m_out, self.qacc_in)
            wp.launch(
                apply, dim=self.nworld,
                inputs=[
                    self.step, self.d.qvel, self.d.qfrc_bias, self.m_out, self.open_step, self.jaw,
                    self.grip, self.jaw_speed, DT, self.limits, self.ball_v, self.ball_body,
                    self._drag, self._magnus, self._spin, self.nbody,
                    self.d.ctrl, self.d.xfrc_applied,
                ])
            self.mjw.step(self.m, self.d)
            wp.launch(
                record, dim=self.nworld,
                inputs=[
                    self.step, self.open_step, self.d.xpos, self.d.qvel, self.ball_body,
                    self.ball_v, self.landed, self.landing,
                ])
            wp.launch(bump, dim=1, inputs=[self.step])
        return capture.graph

    def _reset(self, q0, grip):
        wp = self.wp
        qpos = np.zeros((self.nworld, self.nq), dtype=np.float32)
        qpos[:, self.arm_q] = np.asarray(q0, dtype=np.float32)
        qpos[:, self.jaw_q] = grip
        qpos[:, self.ball_q + 3] = 1.0
        wp.copy(self.d.qpos, wp.array(qpos, dtype=float))
        self.d.qvel.zero_()
        self.d.ctrl.zero_()
        ctrl = np.zeros((self.nworld, int(self.model.nu)), dtype=np.float32)
        ctrl[:, self.jaw_q] = grip
        wp.copy(self.d.ctrl, wp.array(ctrl, dtype=float))
        self.mjw.forward(self.m, self.d)
        self.wp.launch(
            self._kernels[4], dim=self.nworld,
            inputs=[self.d.site_xpos, self.grasp_site, self.ball_q, self.d.qpos])
        self.d.qvel.zero_()
        self.mjw.forward(self.m, self.d)


def _max_steps():
    return int(round(SETTLE_S / DT)) + int(MAX_SWING_S / DT) + int(FLIGHT_S / DT) + 2


def _kernels():
    import warp as wp

    @wp.kernel
    def fill(
        step: wp.array(dtype=int),
        qpos: wp.array2d(dtype=float),
        qvel: wp.array2d(dtype=float),
        q_cmd: wp.array3d(dtype=float),
        qd_cmd: wp.array3d(dtype=float),
        qdd_cmd: wp.array3d(dtype=float),
        n_cmd: int,
        nv: int,
        qacc: wp.array2d(dtype=float),
    ):
        world = wp.tid()
        k = step[0]
        if k >= n_cmd:
            k = n_cmd - 1
        for joint in range(6):
            accel = (
                ARM_KP * (q_cmd[world, k, joint] - qpos[world, joint])
                + ARM_KV * (qd_cmd[world, k, joint] - qvel[world, joint])
                + qdd_cmd[world, k, joint])
            qacc[world, joint] = accel
        for dof in range(6, nv):
            qacc[world, dof] = 0.0

    @wp.kernel
    def apply(
        step: wp.array(dtype=int),
        qvel: wp.array2d(dtype=float),
        bias: wp.array2d(dtype=float),
        inertia_acc: wp.array2d(dtype=float),
        open_step: wp.array(dtype=int),
        jaw: wp.array(dtype=float),
        grip: wp.array(dtype=float),
        jaw_speed: wp.array(dtype=float),
        dt: float,
        limits: wp.array(dtype=float),
        ball_v: int,
        ball_body: int,
        drag_scale: float,
        magnus_scale: float,
        spin_scale: float,
        nbody: int,
        ctrl: wp.array2d(dtype=float),
        xfrc: wp.array2d(dtype=wp.spatial_vector),
    ):
        world = wp.tid()
        for joint in range(6):
            torque = bias[world, joint] + inertia_acc[world, joint]
            ctrl[world, joint] = wp.clamp(torque, -limits[joint], limits[joint])
        opening = jaw[world]
        if step[0] >= open_step[world]:
            opening = wp.min(0.025, opening + jaw_speed[0] * dt)
        else:
            opening = grip[0]
        jaw[world] = opening
        ctrl[world, 6] = opening
        ctrl[world, 7] = opening
        for body in range(nbody):
            xfrc[world, body] = wp.spatial_vector()
        linear = wp.vec3(qvel[world, ball_v], qvel[world, ball_v + 1], qvel[world, ball_v + 2])
        angular = wp.vec3(qvel[world, ball_v + 3], qvel[world, ball_v + 4], qvel[world, ball_v + 5])
        speed = wp.length(linear)
        force = -drag_scale * speed * linear + magnus_scale * wp.cross(angular, linear)
        rate = wp.length(angular)
        moment = -spin_scale * rate * angular
        # MJWarp stores the wrench as force in the top half and torque in the bottom half.
        xfrc[world, ball_body] = wp.spatial_vector(
            force[0], force[1], force[2], moment[0], moment[1], moment[2])

    @wp.kernel
    def record(
        step: wp.array(dtype=int),
        open_step: wp.array(dtype=int),
        xpos: wp.array2d(dtype=wp.vec3),
        qvel: wp.array2d(dtype=float),
        ball_body: int,
        ball_v: int,
        landed: wp.array(dtype=int),
        landing: wp.array2d(dtype=float),
    ):
        world = wp.tid()
        if landed[world] == 1 or step[0] < open_step[world]:
            return
        height = xpos[world, ball_body][2]
        fall = qvel[world, ball_v + 2]
        if height <= 0.02 and fall < 0.0:
            point = xpos[world, ball_body]
            landing[world, 0] = point[0]
            landing[world, 1] = point[1]
            landing[world, 2] = point[2]
            landed[world] = 1

    @wp.kernel
    def bump(step: wp.array(dtype=int)):
        step[0] = step[0] + 1

    @wp.kernel
    def place(
        site_xpos: wp.array2d(dtype=wp.vec3),
        site: int,
        ball_q: int,
        qpos: wp.array2d(dtype=float),
    ):
        world = wp.tid()
        point = site_xpos[world, site]
        qpos[world, ball_q + 0] = point[0]
        qpos[world, ball_q + 1] = point[1]
        qpos[world, ball_q + 2] = point[2]
        qpos[world, ball_q + 3] = 1.0
        qpos[world, ball_q + 4] = 0.0
        qpos[world, ball_q + 5] = 0.0
        qpos[world, ball_q + 6] = 0.0

    return fill, apply, record, bump, place


def score_throws(swings, grip, jaw_speed, flight_s=FLIGHT_S, settle_s=SETTLE_S):
    """Landings for these swings. One xyz array per swing, or None if it never reaches the floor."""
    global _RUNNER
    count = len(swings)
    if count == 0:
        return []
    if _RUNNER is None or _RUNNER.nworld != count:
        _RUNNER = Batch(count)
    return _RUNNER.score(swings, grip, jaw_speed, flight_s=flight_s, settle_s=settle_s)


def main():
    """Score the aimed v6 swing on the GPU and on the CPU contact loop."""
    from play_fitted import grip_command
    from rl import nominal as nom
    from rl.mdp import commanded_swing
    from rl.watch import play_swing

    nom.init_worker()
    distances = (0.90, 1.25, 1.60)
    calib = {
        'distance_m': np.array(distances),
        'bias_rad': np.array([nom.measure_bias(d) for d in distances]),
    }
    cup = {
        'distance_m': 1.25,
        'theta_rad': 0.0,
        'xy_m': np.array([1.25, 0.0]),
    }
    swing, error = commanded_swing(cup, np.zeros(12), calib)
    if swing is None:
        raise SystemExit(error)
    grip, jaw_speed = grip_command(nom._STATE['template'])
    model, data = __import__('hande_model', fromlist=['load_scene']).load_scene()
    from play_fitted import _ids
    cpu = play_swing(model, data, _ids(model), None, swing, grip, jaw_speed, hold_s=0.0)
    gpu = score_throws([swing], grip, jaw_speed)[0]
    cpu_xyz = None if not isinstance(cpu, dict) else cpu['position_m']
    print('cpu', None if cpu_xyz is None else np.round(cpu_xyz, 4))
    print('gpu', None if gpu is None else np.round(gpu, 4))
    if cpu_xyz is not None and gpu is not None:
        print(f'landing gap {np.linalg.norm(cpu_xyz - gpu) * 100:.2f} cm')


if __name__ == '__main__':
    main()
