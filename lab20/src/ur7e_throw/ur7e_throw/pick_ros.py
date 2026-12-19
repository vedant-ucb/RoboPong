"""ROS runner for pick_throw: fitted_throw's runner with a ball pick between the start pose and the swing.

    tuck -> start pose (the checked route, as fitted_throw)
    start -> above the pick -> down -> grip -> up -> start      (pick_route.pick_moves)
    swing (jaws open at the release point)
    prompt: p pick the next ball and throw again / s start pose / t tuck / q stay

With a direct_route block in the settings (rl.robot / rl_trajectory.robot --direct) the pick comes
first and every leg is one straight checked move (direct_route.py), confirmed once per phase:
    tuck (or wherever the arm is) -> above the ball -> down -> grip -> up -> start
    swing; p goes from the throw end straight back above the next ball, t straight to tuck.
If a direct leg fails its checks, that pick uses the route above instead.
"""
from .fitted_ros import FittedRunner
from .fitted_trajectory import ConfigError
from .fitted_transit import back_to_start, return_moves, route_from_pose
from .grip import GripperConfig, grip_target_count
from .hande import GripperError
from .pick_route import pick_moves
from . import direct_route


class PickThrowRunner(FittedRunner):
    direct = False            # direct_route block in the settings (set in __init__)
    holding = False           # the direct approach already picked the ball
    def __init__(self, plan, settings, speed=None, gripper=None, no_ball=False, transit_speed=None, pick=None):
        super().__init__(plan, settings, speed, gripper, no_ball, transit_speed)
        if pick is None:
            raise ConfigError('pick_throw needs a pick pose')
        self.pick = pick
        self.again = False
        self.holding = False
        self.direct = direct_route.enabled(settings)
        self.confirm_per_phase = self.direct

    def execute(self):
        # Fresh release bookkeeping for every throw of this run (the node is reused by 'p').
        self.released, self.marker_logged, self.phase, self.fault = False, False, None, None
        self.feedback_at, self.trigger = None, None
        super().execute()

    def _direct_legs(self):
        """(DirectPick, move from the current pose to above the ball) or None with the reason printed."""
        self.refresh_state()
        legs = direct_route.DirectPick(self.plan, self.settings, self.pick)
        to_ball, problems = legs.to_ball(self.positions)
        problems = [f'to the ball: {p}' for p in problems]
        problems += [f'to the throw start: {p}' for p in legs.to_start_problems]
        if problems:
            print('\nDirect route not used for this pick (' + '; '.join(problems) + '); using the upright route.')
            return None
        return legs, to_ball

    def _direct_pick(self, legs, to_ball):
        """Above the ball, down, grip, up, straight to the throw start. One ENTER per phase."""
        gc = GripperConfig(**self.settings['gripper'])
        try:
            self.gripper.open(gc)
        except (GripperError, OSError) as exc:
            raise ConfigError(f'Gripper error: {exc}') from exc
        self.run_moves([to_ball, legs.descend], 'Direct: to the ball (jaws open)')
        self.grasp(gc, [legs.lift, legs.to_start])
        self.run_moves([legs.lift, legs.to_start], 'Direct: lift the ball and go straight to the throw start')

    def approach(self):
        """With direct_route: pick on the way to the start, from wherever the arm is."""
        if self.direct and self.gripper is not None and not self.holding:
            found = self._direct_legs()
            if found is not None:
                self._direct_pick(*found)
                self.holding = True
                return
        super().approach()

    def load_gripper(self):
        """Called by FittedRunner.execute at the checked start pose, just before the swing."""
        if self.gripper is None:
            raise ConfigError('pick_throw needs the gripper (gripper: enabled in the config)')
        if self.holding:              # picked on the way here (direct approach)
            self.holding = False
            return
        if self.direct:
            found = self._direct_legs()
            if found is not None:
                swing_speed = self.requested_speed
                self.use_speed(self.transit_speed if self.transit_speed is not None else swing_speed)
                self._direct_pick(*found)
                self.use_speed(swing_speed)
                self.refresh_state()
                return
        gc = GripperConfig(**self.settings['gripper'])
        down, up = pick_moves(self.plan.q[0], self.pick, self.settings)
        swing_speed = self.requested_speed
        route_speed = self.transit_speed if self.transit_speed is not None else swing_speed
        self.use_speed(route_speed)
        try:
            self.gripper.open(gc)
        except (GripperError, OSError) as exc:
            raise ConfigError(f'Gripper error: {exc}') from exc
        self.run_moves(down, 'To the ball pick pose (jaws open)')
        self.grasp(gc, up)
        self.run_moves(up, 'Back to the throw start pose with the ball')
        self.use_speed(swing_speed)
        self.refresh_state()

    def grasp(self, gc, up):
        try:
            if self.no_ball:
                input('\nAt the pick pose with NO ball (--no-ball). Press ENTER to close the jaws empty '
                      '(Ctrl+C to cancel): ')
                self.gripper.move(grip_target_count(gc), gc.speed, gc.force)
                return
            while True:
                input(f'\nAt the pick pose. Check the {gc.ball_diameter_mm:g} mm object sits between the open jaws, '
                      'then press ENTER to grip it (Ctrl+C to cancel): ')
                accepted, _, reason = self.gripper.grip_ball(gc)
                if accepted:
                    self.get_logger().info(f'Grip accepted: {reason}')
                    return
                answer = input(f'Grip rejected ({reason}); the jaws reopened. Press ENTER to try again, '
                               'or type q to lift and go back to the start pose without throwing: ')
                if answer.strip().lower() == 'q':
                    self.run_moves(up, 'Back to the throw start pose without a ball')
                    raise ConfigError('No ball gripped; the swing was not played')
        except (GripperError, OSError) as exc:
            raise ConfigError(f'Gripper error: {exc}') from exc

    def return_to_tuck(self):
        """After the swing: pick the next ball (and throw again), start pose, tuck, or stay."""
        transit = self.settings['transit']
        back, problems, _ = back_to_start(self.plan, self.settings)
        if problems:
            print(f"\nMoving back to the start pose is not offered ({'; '.join(problems)}), so neither is "
                  'picking another ball.')
            answer = input('Throw finished. Press ENTER to return to tuck by the safe route, or type q to stay here: ')
            choice = 'q' if answer.strip().lower() == 'q' else 't'
        else:
            answer = input('\nThrow finished. Type p to pick the next ball and throw again, '
                           'press ENTER to go to the start pose, t to return to tuck, or q to stay here: ')
            choice = {'p': 'p', 't': 't', 'q': 'q'}.get(answer.strip().lower(), 's')
        if choice == 'q':
            return
        self.refresh_state()
        if self.after_throw_direct(choice):
            return
        if choice in ('s', 'p'):
            self.run_moves([back], 'Back to the start pose')
            if choice == 'p':
                self.again = True  # run() plays the pick and the swing again from here
            else:
                print('\nAt the start pose. Run the same command again to pick and throw from here.')
            return
        self.run_moves(return_moves(self.plan.state(self.plan.duration)[0], transit), 'Safe return to tuck')

    def after_throw_direct(self, choice):
        """Direct route after the swing. p: play again (the next approach goes from here straight above
        the ball); t: one checked move to tuck. True if handled here."""
        if not self.direct:
            return False
        if choice == 'p':
            self.again = True
            return True
        if choice == 't':
            legs = direct_route.DirectPick(self.plan, self.settings, self.pick)
            moves, problems = legs.to_tuck(self.positions)
            if problems:
                print('\nDirect move to tuck not used (' + '; '.join(problems) + '); using the upright route.')
                return False
            self.run_moves(moves, 'Direct: to tuck')
            return True
        return False


class AimedPickRunner(PickThrowRunner):
    """aruco_throw: like pick_throw, but may also start from wherever the ArUco scan left the arm."""

    def approach(self):
        try:
            super().approach()      # near the start, at the last throw's end, or at tuck: as before
            return
        except ConfigError as exc:
            if 'tuck' not in str(exc):
                raise
        self.refresh_state()
        moves = route_from_pose(self.positions, self.plan.q[0], self.settings)
        self.run_moves(moves, 'Checked route from the current pose (where the ArUco scan left the arm)')
