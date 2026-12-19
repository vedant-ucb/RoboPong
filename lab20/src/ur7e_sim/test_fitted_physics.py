"""Grasp, parallel-jaw, and aerodynamic checks for the fitted-throw scene."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / 'ur7e_throw'))

from ball_aero import (  # noqa: E402
    AIR_DENSITY, AREA, DRAG_COEFFICIENT, MAGNUS_COEFFICIENT, RADIUS_M, SHELL_INERTIA, aero_wrench)
from hande_model import PATCH_RADIUS_M, load_scene  # noqa: E402
from play_fitted import PROFILE, _ids, kill_relative_spin, settle_grasp  # noqa: E402
from ur7e_throw.fitted_trajectory import FittedTrajectory  # noqa: E402


class AeroTests(unittest.TestCase):
    def test_drag_opposes_velocity_and_magnus_follows_spin(self):
        velocity = np.array([4.0, 0.0, 0.0])
        spin = np.array([0.0, 50.0, 0.0])
        force, torque = aero_wrench(velocity, spin)
        speed = 4.0
        drag = -0.5 * AIR_DENSITY * DRAG_COEFFICIENT * AREA * speed * velocity
        magnus = 0.5 * AIR_DENSITY * MAGNUS_COEFFICIENT * AREA * RADIUS_M * np.cross(spin, velocity)
        np.testing.assert_allclose(force, drag + magnus, atol=1e-12)
        self.assertLess(force[0], 0.0)
        # Positive Y spin on a +X velocity is topspin, so Magnus points down.
        self.assertLess(force[2], 0.0)
        self.assertLess(torque[1], 0.0)
        self.assertAlmostEqual(SHELL_INERTIA, 7.2e-7)

    def test_patch_radius_matches_half_millimetre_squeeze(self):
        self.assertAlmostEqual(PATCH_RADIUS_M, math.sqrt(0.02 ** 2 - 0.0195 ** 2), places=6)


class GraspTests(unittest.TestCase):
    def test_parallel_pads_hold_the_ball_at_the_grasp_site(self):
        plan = FittedTrajectory(PROFILE, duration=13.8, tcp=0.2)
        model, data = load_scene()
        ids = _ids(model)
        q0 = plan.state(0.0)[0]
        data.qpos[ids['arm_q']] = q0
        report = settle_grasp(model, data, ids, q0, seconds=0.5)
        self.assertTrue(report['both_pads'], report)
        self.assertLess(report['max_centre_slip_m'], 0.005)
        self.assertLess(report['max_jaw_mismatch_m'], 1e-4)
        self.assertGreater(report['min_normal_n'], 0.05)
        points = np.array(report['contact_points_grasp_m'])
        self.assertEqual(len(points), 2)
        # Contacts sit on the pinch axis, opposite faces of the 20 mm ball.
        self.assertLess(np.max(np.abs(points[:, 1:])), 0.003)
        self.assertAlmostEqual(abs(points[0, 0]), 0.02, delta=0.002)
        self.assertAlmostEqual(abs(points[1, 0]), 0.02, delta=0.002)
        self.assertLess(points[0, 0] * points[1, 0], 0.0)

    def test_pads_kill_spin_about_the_pinch_axis(self):
        plan = FittedTrajectory(PROFILE, duration=13.8, tcp=0.2)
        model, data = load_scene()
        ids = _ids(model)
        q0 = plan.state(0.0)[0]
        data.qpos[ids['arm_q']] = q0
        result = kill_relative_spin(model, data, ids, q0)
        self.assertGreater(abs(result['pinch_spin_error_start']), 10.0)
        self.assertLess(abs(result['pinch_spin_error_end']), 1.0)


if __name__ == '__main__':
    unittest.main()
