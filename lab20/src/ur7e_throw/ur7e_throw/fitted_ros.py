"""ROS adapter for the fitted path. Deliberately sends no gripper commands."""
import math
import time

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile, DurabilityPolicy
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from control_msgs.action import FollowJointTrajectory

from .fitted_trajectory import ConfigError, JOINT_NAMES, check_start, validate
from .grip import GripperConfig, grip_target_count
from .hande import GripperError, HandE
from .fitted_transit import approach_moves, back_to_start, direct_move_to_start, require_near_tuck, return_moves, transit_report

ACTION = '/scaled_joint_trajectory_controller/follow_joint_trajectory'
PREVIEW = '/throwbot_preview/joint_trajectory'
# Same speed-slider interface as dry_throw --speed.
SPEED_SERVICE = '/io_and_status_controller/set_speed_slider'
SPEED_TOPIC = '/speed_scaling_state_broadcaster/speed_scaling'
MIN_SCALING = .05  # assume at most 20x slow-down when sizing the execution timeout
RESET_SPEED = .20  # speed slider fraction restored when a run ends
LEAD_IN = .1
STALE = .5


def set_duration(msg, seconds):
    ns = round(seconds*1e9)
    msg.sec, msg.nanosec = divmod(ns, 1000000000)


def make_trajectory(plan):
    # P/V/A at every knot reconstruct each quintic exactly on controllers using
    # quintic spline interpolation. Extra release point splits one same polynomial.
    # A generated swing is not a chain of those quintics, so it is sent as a dense
    # position/velocity/acceleration table instead.
    msg = JointTrajectory()
    msg.joint_names = list(JOINT_NAMES)
    if getattr(plan, 'dense_samples', False):
        for t in plan.sample_times(getattr(plan, 'sample_period', 0.008)):
            point = JointTrajectoryPoint()
            q, qd, qdd = plan.state(float(t))
            point.positions = q.tolist()
            point.velocities = qd.tolist()
            point.accelerations = qdd.tolist()
            set_duration(point.time_from_start, float(t) + LEAD_IN)
            msg.points.append(point)
        return msg
    if hasattr(plan, 'waypoints'):
        for t, q, qd in plan.waypoints():
            p = JointTrajectoryPoint()
            p.positions, p.velocities = [float(x) for x in q], [float(x) for x in qd]
            set_duration(p.time_from_start, t+LEAD_IN)
            msg.points.append(p)
        return msg
    times = sorted(set([i*plan.dt for i in range(plan.segments + 1)]+[plan.release_time]))
    for t in times:
        p = JointTrajectoryPoint()
        q, qd, qdd = plan.state(t)
        p.positions, p.velocities, p.accelerations = q.tolist(), qd.tolist(), qdd.tolist()
        set_duration(p.time_from_start, t+LEAD_IN)
        msg.points.append(p)
    return msg


class FittedRunner(Node):
    def __init__(self, plan, settings, speed=None, gripper=None, no_ball=False, transit_speed=None):
        super().__init__('ur7e_fitted_dry_throw')
        self.gripper, self.no_ball, self.released = gripper, no_ball, False
        # Imported here so the message-contract tests can fake only the modules above.
        from std_msgs.msg import Float64
        from ur_msgs.srv import SetSpeedSliderFraction
        self.slider_type = SetSpeedSliderFraction
        self.requested_speed = speed  # swing: fraction 0..1 from --speed, or None
        self.transit_speed = transit_speed  # route to/from tuck: fraction from --transit-speed, or None
        self.speed_scaling = None
        self.create_subscription(Float64, SPEED_TOPIC, self.on_speed_scaling, 10)
        self.speed_client = self.create_client(SetSpeedSliderFraction, SPEED_SERVICE)
        self.plan, self.settings = plan, settings
        self.state_at = None
        self.positions, self.velocities = None, None
        self.feedback_at = None
        self.fault = None
        self.goal = None
        self.phase = None
        self.marker_logged = False
        self.create_subscription(JointState, '/joint_states', self.on_state, 10)
        self.client = ActionClient(self, FollowJointTrajectory, ACTION)

    @staticmethod
    def ordered(names, values):
        if len(names) != len(values) or len(set(names)) != len(names):
            return None
        d = dict(zip(names, values))
        if not all(n in d and math.isfinite(d[n]) for n in JOINT_NAMES):
            return None
        return [d[n] for n in JOINT_NAMES]

    def on_state(self, msg):
        q, v = self.ordered(msg.name, msg.position), self.ordered(msg.name, msg.velocity)
        if q is None or v is None:
            return  # bad messages do not refresh the age of the last good state
        self.positions, self.velocities, self.state_at = q, v, time.monotonic()
        trigger = getattr(self, 'trigger', None)
        if trigger is not None:
            start, line, length = trigger
            if not self.trigger_armed:
                self.trigger_armed = max(abs(a-b) for a, b in zip(q, start)) < .2
            elif sum((a-b)*c for a, b, c in zip(q, start, line))/length >= 1.0:
                self.trigger = None
                self.marker_logged = True
                self.release_jaws()

    def on_speed_scaling(self, msg):
        value = msg.data
        self.speed_scaling = value/100.0 if value > 1.5 else value  # accept % or fraction

    def read_speed_scaling(self, timeout=1.0):
        self.speed_scaling = None
        until = time.monotonic()+timeout
        while rclpy.ok() and self.speed_scaling is None and time.monotonic() < until:
            rclpy.spin_once(self, timeout_sec=.05)
        return self.speed_scaling

    def set_speed_slider(self, fraction):
        # Same behaviour as dry_throw --speed: set the pendant slider, then confirm it
        # from the robot's own speed-scaling reading.
        if not 0.0 < fraction <= 1.0:
            raise ConfigError('--speed must be between 1 and 100 (percent)')
        if not self.speed_client.wait_for_service(timeout_sec=2.0):
            raise ConfigError(f'Speed slider service {SPEED_SERVICE} unavailable')
        future = self.speed_client.call_async(self.slider_type.Request(speed_slider_fraction=fraction))
        until = time.monotonic()+2
        while rclpy.ok() and not future.done() and time.monotonic() < until:
            rclpy.spin_once(self, timeout_sec=.02)
        if not future.done() or future.result() is None or not future.result().success:
            raise ConfigError('Robot refused the speed slider change')
        scaling = None
        until = time.monotonic()+1.5
        while time.monotonic() < until:
            scaling = self.read_speed_scaling(timeout=.3)
            if scaling is not None and abs(scaling-fraction) <= .02:
                break
        if scaling is not None and abs(scaling-fraction) <= .02:
            self.get_logger().info(f'Speed slider set to {fraction*100:.0f}% (robot confirms)')
        else:
            reading = 'no reading' if scaling is None else f'{scaling*100:.0f}%'
            self.get_logger().warning(f'Asked for {fraction*100:.0f}% but the robot reports {reading}. '
                                      'Check the pendant: the slider may be locked or the robot not in remote control.')

    def on_feedback(self, msg):
        f = msg.feedback
        error = self.ordered(f.joint_names, f.error.positions)
        if error is None:
            self.fault = 'Controller feedback has missing/nonfinite position errors'
            return
        self.feedback_at = time.monotonic()
        if max(map(abs, error)) > self.settings['tracking_tolerance_rad']:
            self.fault = 'Tracking error exceeded configured tolerance'
        d = f.desired.time_from_start
        phase = d.sec+d.nanosec*1e-9-LEAD_IN
        if self.phase is not None and phase < self.phase-.01:
            self.fault = 'Controller trajectory phase moved backwards'
        self.phase = phase
        late = .05 if getattr(self.plan, 'position_release', False) else 0.0  # backup for the position trigger
        if phase >= getattr(self.plan, 'command_time', self.plan.release_time)+late and not self.marker_logged:
            self.trigger = None
            self.marker_logged = True
            self.release_jaws()

    def arm_release_trigger(self):
        # Measure the last stretch before the release pose, on this curved path.
        start = [float(x) for x in self.plan.trigger_pre]
        line = [float(a-b) for a, b in zip(self.plan.release_pose, start)]
        self.trigger_armed = False
        self.trigger = (start, line, sum(x*x for x in line))

    def release_jaws(self):
        """One-shot open command at the nominal release phase; never blocks the callback."""
        gripper = getattr(self, 'gripper', None)
        if gripper is None:
            self.get_logger().info('Nominal release phase reached; DRY RUN, gripper unchanged')
            return
        try:
            gripper.open(GripperConfig(**self.settings['gripper']), wait=False)
            self.released = True
            self.get_logger().info('Nominal release phase reached: opening the gripper')
        except (GripperError, OSError) as exc:
            self.get_logger().error(f'Gripper open command failed: {exc}')

    def load_gripper(self):
        """Grip at the stopped start pose. Raises before the path if the grip is wrong."""
        gc = GripperConfig(**self.settings['gripper'])
        try:
            self.gripper.open(gc)
            if self.no_ball:
                input('\nJaws must be EMPTY. Press ENTER to close them to the grip width (Ctrl+C to cancel): ')
                self.gripper.move(grip_target_count(gc), gc.speed, gc.force)
                return
            input(f'\nJaws are open. Hold the {gc.ball_diameter_mm:g} mm object centred between them, then '
                  'press ENTER to grip it (Ctrl+C to cancel): ')
            accepted, _, reason = self.gripper.grip_ball(gc)
        except (GripperError, OSError) as exc:
            raise ConfigError(f'Gripper error: {exc}') from exc
        if not accepted:
            raise ConfigError(f'Grip rejected, jaws reopened, the path was not played: {reason}')
        self.get_logger().info(f'Grip accepted: {reason}')

    def cancel(self):
        if self.goal is not None:
            f = self.goal.cancel_goal_async()
            until = time.monotonic()+2
            while rclpy.ok() and not f.done() and time.monotonic()<until:
                rclpy.spin_once(self, timeout_sec=.02)
            if not f.done() or not f.result().goals_canceling:
                self.get_logger().error('Cancellation not confirmed; use the physical stop path')

    def refresh_state(self, timeout=1.0):
        # Joint states are not read while waiting at an input() prompt: catch up.
        until = time.monotonic()+timeout
        while rclpy.ok() and time.monotonic() < until:
            rclpy.spin_once(self, timeout_sec=.02)
            if self.state_at is not None and time.monotonic()-self.state_at < .05:
                return
        if self.state_at is None or time.monotonic()-self.state_at >= STALE:
            raise ConfigError('No fresh joint state')

    def move_joints(self, target, seconds, label):
        """One slow rest-to-rest move to `target` (all six joints), watched like the path."""
        self.refresh_state()
        msg = JointTrajectory()
        msg.joint_names = list(JOINT_NAMES)
        point = JointTrajectoryPoint()
        point.positions = [float(x) for x in target]
        point.velocities = [0.0]*6
        set_duration(point.time_from_start, seconds)
        msg.points.append(point)
        self.follow_trajectory(msg, seconds, label)

    def follow_trajectory(self, msg, seconds, label):
        """Send one trajectory to the controller and watch it until it finishes."""
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = msg
        pending = self.client.send_goal_async(goal)
        until = time.monotonic()+5
        while rclpy.ok() and not pending.done() and time.monotonic() < until:
            rclpy.spin_once(self, timeout_sec=.02)
        if not pending.done():
            raise ConfigError(f'{label}: goal acceptance unconfirmed; use the physical stop if it moves')
        self.goal = pending.result()
        if self.goal is None or not self.goal.accepted:
            self.goal = None
            raise ConfigError(f'{label}: controller rejected the move')
        result = self.goal.get_result_async()
        slowest = max(self.speed_scaling or MIN_SCALING, MIN_SCALING)
        deadline = time.monotonic() + seconds/slowest*1.5 + 10
        try:
            while rclpy.ok() and not result.done():
                rclpy.spin_once(self, timeout_sec=.02)
                if self.state_at is None or time.monotonic()-self.state_at > STALE:
                    raise ConfigError('Joint-state watchdog expired during the approach')
                if time.monotonic() > deadline:
                    raise ConfigError(f'{label}: timed out (controller paused or too slow)')
            out = result.result()
            if out is None or out.status != 4 or out.result.error_code != 0:
                raise ConfigError(f'{label}: controller did not report success')
            self.goal = None
        except BaseException:
            self.cancel()
            raise

    def run_moves(self, moves, title):
        """Play checked transit moves, each confirmed by the operator (or, with confirm_per_phase,
        the whole list confirmed once)."""
        print(f'\n{title}. Keep the emergency stop in hand; Ctrl+C cancels the current move.')
        scaling = max(self.speed_scaling or 1.0, MIN_SCALING)
        once = getattr(self, 'confirm_per_phase', False) and moves
        if once:
            for number, move in enumerate(moves, 1):
                print(f'  {number}. {move.name}  (about {move.seconds/scaling:.1f} s)')
            input(f'  {len(moves)} move(s), about {sum(m.seconds for m in moves)/scaling:.0f} s at the current '
                  'slider, played back to back. Press ENTER to move (Ctrl+C to cancel): ')
        for number, move in enumerate(moves, 1):
            if not once:
                scaling = max(self.speed_scaling or 1.0, MIN_SCALING)
                changed = ', '.join(f'{JOINT_NAMES[j]} {move.end[j]-move.start[j]:+.2f} rad' for j in range(6)
                                    if abs(move.end[j]-move.start[j]) >= .01)
                input(f'\nStep {number} of {len(moves)}: {move.name}\n  {changed}\n  about '
                      f'{move.seconds/scaling:.0f} s at the current slider. Press ENTER to move (Ctrl+C to cancel): ')
            self.refresh_state()
            if max(abs(a-b) for a, b in zip(self.positions, move.start)) > self.settings['transit']['tuck_tolerance_rad']:
                raise ConfigError(f'{move.name}: the arm is not where this checked move starts')
            self.move_joints(move.end, move.seconds, move.name)

    def approach(self):
        scene = getattr(self, 'moveit_scene', None)
        if scene is not None:
            from .moveit_approach import run_approach
            run_approach(self, self.plan, self.settings, scene)
            until = time.monotonic()+1.0
            while rclpy.ok() and time.monotonic() < until:
                rclpy.spin_once(self, timeout_sec=.05)
            return
        transit = self.settings.get('transit')
        if not transit:
            raise ConfigError('Robot is not at the reviewed start pose, and this config has no '
                              'checked transit: section for an automatic approach')
        self.refresh_state()
        direct = direct_move_to_start(self.positions, self.plan.q[0], self.settings)
        back, problems, _ = back_to_start(self.plan, self.settings)
        at_end = max(abs(a-b) for a, b in zip(self.positions, back.start)) <= transit['tuck_tolerance_rad']
        if direct is not None:
            self.run_moves([direct], 'Arm is near the path start: moving straight there')
        elif at_end and not problems:
            self.run_moves([back], 'Arm is at the end of the last throw: moving back to the start pose')
        else:
            require_near_tuck(self.positions, transit)
            self.run_moves(approach_moves(self.plan.q[0], transit), 'Safe approach from tuck')
        until = time.monotonic()+1.0
        while rclpy.ok() and time.monotonic() < until:
            rclpy.spin_once(self, timeout_sec=.05)

    def reset_speed_slider(self):
        """Put the slider back to 20% once per run; never hides the run's own result."""
        if getattr(self, 'speed_was_reset', False):
            return True
        try:
            self.set_speed_slider(RESET_SPEED)
        except Exception as exc:  # the run may be ending because ROS or the robot failed
            print(f'WARNING: could not reset the speed slider to {RESET_SPEED*100:.0f}% ({exc}). Set it with:\n'
                  f'  ros2 service call {SPEED_SERVICE} ur_msgs/srv/SetSpeedSliderFraction '
                  f'"{{speed_slider_fraction: {RESET_SPEED}}}"')
            return False
        self.speed_was_reset = True
        self.slider_now = RESET_SPEED
        return True

    def use_speed(self, fraction):
        """Set the slider for the next phase (None leaves it as it is)."""
        if fraction is None or getattr(self, 'slider_now', None) == fraction:
            return
        self.set_speed_slider(fraction)
        self.slider_now = fraction
        self.speed_was_reset = False  # the run still has to put the slider back to 20% at the end

    def finish_path(self):
        transit_speed = getattr(self, 'transit_speed', None)
        if transit_speed is None:
            self.reset_speed_slider()  # return to tuck at 20%, as before
        else:
            try:
                self.use_speed(transit_speed)
            except Exception as exc:
                print(f'WARNING: could not set the return speed to {transit_speed*100:.0f}% ({exc}).')
                self.reset_speed_slider()
        self.return_to_tuck()

    def return_to_tuck(self):
        """After the path: back to the start pose for another throw (default), or tuck, or stay."""
        transit = self.settings.get('transit')
        if not transit:
            return
        back, problems, _ = back_to_start(self.plan, self.settings)
        if problems:
            print(f"\nMoving back to the start pose is not offered ({'; '.join(problems)}).")
            answer = input('Path finished. Press ENTER to return to tuck by the safe route, or type q to stay here: ')
            choice = 'q' if answer.strip().lower() == 'q' else 't'
        else:
            answer = input('\nPath finished. Press ENTER to move back to the start pose for another throw, '
                           'type t to return to tuck by the safe route, or q to stay here: ')
            choice = {'t': 't', 'q': 'q'}.get(answer.strip().lower(), 's')
        if choice == 'q':
            return
        self.refresh_state()
        if choice == 's':
            self.run_moves([back], 'Back to the start pose')
            print('\nAt the start pose. Run the same command again for another throw; it starts here '
                  'without the route from tuck.')
            return
        self.run_moves(return_moves(self.plan.state(self.plan.duration)[0], transit), 'Safe return to tuck')

    def execute(self):
        validate(self.plan, self.settings)
        if self.settings.get('transit'):
            transit_report(self.plan, self.settings)
        deadline = time.monotonic()+5
        while rclpy.ok() and time.monotonic()<deadline:
            rclpy.spin_once(self, timeout_sec=.02)
            if self.state_at is not None and time.monotonic()-self.state_at<STALE:
                break
        if self.state_at is None or time.monotonic()-self.state_at>=STALE:
            raise ConfigError('No complete fresh joint state and velocity')
        if not self.client.wait_for_server(timeout_sec=5):
            raise ConfigError('Scaled trajectory action unavailable')
        if self.gripper is not None:
            try:
                self.gripper.require_active()
            except (GripperError, OSError) as exc:
                raise ConfigError(f'Gripper error: {exc}') from exc
        # Refresh after discovery; do not act on the state preceding a wait.
        rclpy.spin_once(self, timeout_sec=.02)
        if time.monotonic()-self.state_at>=STALE:
            raise ConfigError('Joint state stale before send')
        off = max(abs(a-b) for a, b in zip(self.positions, self.plan.q[0]))
        if off > self.settings['start_tolerance_rad']:
            # Route from tuck at --transit-speed (or at --speed when no transit speed is given).
            transit_speed = getattr(self, 'transit_speed', None)
            self.use_speed(transit_speed if transit_speed is not None else self.requested_speed)
            self.approach()
            if time.monotonic()-self.state_at>=STALE:
                raise ConfigError('Joint state stale after the approach')
        # The swing itself at --speed.
        self.use_speed(self.requested_speed)
        scaling = self.read_speed_scaling()
        if scaling is None:
            self.get_logger().warning('Could not read the speed slider; assuming it may be slow')
        else:
            self.get_logger().info(f'Swing at {scaling*100:.0f}% speed (robot reading): the '
                                   f'{self.plan.duration:.1f} s path takes about '
                                   f'{self.plan.duration/max(scaling, MIN_SCALING):.1f} s')
        if off > self.settings['start_tolerance_rad'] and self.gripper is None:
            input('\nAt the start pose. Press ENTER to play the reviewed path (Ctrl+C to cancel): ')
        if self.gripper is not None:
            self.refresh_state()
            check_start(self.positions, self.velocities, self.plan.q[0], self.settings['start_tolerance_rad'])
            self.load_gripper()
            input('\nSTEP CLEAR of the arm. Press ENTER to play the path; the jaws open at the release '
                  'point (Ctrl+C to cancel): ')
        self.refresh_state()
        check_start(self.positions, self.velocities, self.plan.q[0], self.settings['start_tolerance_rad'])
        if getattr(self.plan, 'position_release', False):
            # Fire from measured joint states (fast), measured from where the arm really is.
            self.arm_release_trigger()
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = make_trajectory(self.plan)
        pending = self.client.send_goal_async(goal, feedback_callback=self.on_feedback)
        # Keep the future until acceptance so a late accepted goal can be cancelled.
        deadline = time.monotonic()+5
        interrupted = False
        while rclpy.ok() and not pending.done():
            try:
                rclpy.spin_once(self, timeout_sec=.02)
            except KeyboardInterrupt:
                interrupted = True
            if time.monotonic()>deadline:
                self.get_logger().error('Goal acceptance unconfirmed; use physical stop if motion starts')
                # Register cancellation for any acceptance arriving before teardown.
                def cancel_late(f):
                    handle = f.result()
                    if handle is not None and handle.accepted:
                        handle.cancel_goal_async()
                pending.add_done_callback(cancel_late)
                raise ConfigError('Timed out waiting for goal acceptance')
        if not pending.done():
            raise ConfigError('ROS shut down before goal acceptance; acceptance unknown')
        self.goal = pending.result()
        if self.goal is None or not self.goal.accepted:
            self.goal = None
            raise ConfigError('Controller rejected trajectory')
        if interrupted:
            self.cancel()
            raise KeyboardInterrupt
        result = self.goal.get_result_async()
        started = time.monotonic()
        # The scaled controller stretches the path by 1/scaling (speed slider).
        slowest = max(scaling, MIN_SCALING) if scaling else MIN_SCALING
        timeout = self.plan.duration/slowest*1.5+10
        try:
            while rclpy.ok() and not result.done():
                rclpy.spin_once(self, timeout_sec=.02)
                now = time.monotonic()
                if self.state_at is None or now-self.state_at>STALE:
                    raise ConfigError('Joint-state watchdog expired')
                if now-started>1 and (self.feedback_at is None or now-self.feedback_at>STALE):
                    raise ConfigError('Controller-feedback watchdog expired')
                if self.fault:
                    raise ConfigError(self.fault)
                if now-started>timeout:
                    raise ConfigError('Execution timed out (controller paused or too slow)')
            if not result.done():
                raise ConfigError('ROS stopped during motion')
            out = result.result()
            if out is None or out.status != 4 or out.result.error_code != 0:
                raise ConfigError('Controller did not report successful completion')
            self.goal = None
        except BaseException:
            self.cancel()
            raise
        if self.gripper is not None and not self.released:
            self.get_logger().warning('The release point was not reached: the jaws are still closed')
        self.finish_path()


def run(plan, settings, execute=False, speed=None, use_gripper=False, no_ball=False, robot_ip=None, moveit_scene=None,
        transit_speed=None, runner=None):
    """runner: a FittedRunner subclass factory (pick_throw); it may set node.again to play again."""
    gripper = None
    if use_gripper:
        try:
            gripper = HandE(robot_ip)
        except GripperError as exc:
            raise ConfigError(f'Gripper error: {exc}') from exc
    rclpy.init()
    node = None
    try:
        if execute:
            node = (runner or FittedRunner)(plan, settings, speed, gripper, no_ball, transit_speed)
            node.moveit_scene = moveit_scene
            while True:
                node.again = False
                node.execute()
                print('Trajectory completed; the jaws opened at the release point.' if gripper is not None
                      else 'Empty-gripper trajectory completed; no gripper command was sent.')
                if not node.again:
                    break
        else:
            node = Node('throwbot_preview')
            qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            pub = node.create_publisher(JointTrajectory, PREVIEW, qos)
            until = time.monotonic()+10
            while rclpy.ok() and time.monotonic()<until:
                pub.publish(make_trajectory(plan))
                rclpy.spin_once(node, timeout_sec=.2)
            print(f'Published preview only on {PREVIEW}; no action goal sent.')
    except KeyboardInterrupt:
        raise SystemExit(130)
    finally:
        if execute and node is not None:
            node.reset_speed_slider()
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()
        if gripper is not None:
            gripper.close()
