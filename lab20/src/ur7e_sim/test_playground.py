"""Playground logic (no web server): checks, the contact sim, and saving."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import playground as pg  # noqa: E402
from ur7e_throw.fitted_trajectory import ConfigError  # noqa: E402
from ur7e_throw.whip import load_whip  # noqa: E402


class PlaygroundTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pg.SCENE = pg.Scene()
        cls.raw = pg.load_base(pg.DEFAULT_CONFIG)
        cls.params = pg.parameters_of(cls.raw)
        # As planned: robot_limits off, the swing plays at full speed (a robot with the cap raised).
        cls.unlimited = dict(cls.params, robot_tool_speed_m_s=0.0)

    def test_base_parameters_pass_every_check(self):
        r = pg.evaluate(self.raw, self.unlimited, pg.SCENE)
        self.assertTrue(r['ok'], r['errors'])
        self.assertTrue(all(p['ok'] for p in r['rest_poses']))
        self.assertGreater(r['estimate']['distance_m'], 2.0)
        self.assertIsNone(r['robot'])

    def test_the_measured_flange_cap_slows_v4_to_what_the_robot_threw(self):
        self.assertEqual(self.params['robot_tool_speed_m_s'], 1.35)
        r = pg.evaluate(self.raw, self.params, pg.SCENE)
        self.assertTrue(r['ok'], r['errors'])
        self.assertTrue(r['robot']['limited'])
        self.assertAlmostEqual(r['robot']['min_speed_scaling'], 0.30, delta=0.01)
        self.assertAlmostEqual(r['estimate']['distance_m'], 1.22, delta=0.05)
        self.assertGreater(r['planned_estimate']['distance_m'], 2.0)
        # Same path slowed x0.294 so the flange peaks at 97 % of the cap.
        self.assertAlmostEqual(r['robot']['speed_m_s_within_limit'], 1.488, delta=0.005)

    def test_fitting_under_the_cap_keeps_the_path_and_stops_the_slowdown(self):
        from ur7e_throw.robot_limits import retime_to_limit
        new, k, _ = retime_to_limit(pg.apply_parameters(self.raw, self.params))
        fitted = dict(self.params, **{key: pg.parameters_of(new)[key] for key in ('speed_m_s', *pg.SWING_FIELDS)})
        r = pg.evaluate(self.raw, fitted, pg.SCENE)
        base = pg.evaluate(self.raw, self.params, pg.SCENE)
        self.assertTrue(r['ok'], r['errors'])
        self.assertFalse(r['robot']['limited'])
        np.testing.assert_allclose(r['start_pose_rad'], base['start_pose_rad'], atol=1e-5)
        np.testing.assert_allclose(r['end_pose_rad'], base['end_pose_rad'], atol=1e-5)

    def test_a_release_over_the_joint_speed_limit_is_reported_not_raised(self):
        r = pg.evaluate(self.raw, dict(self.params, elevation_deg=55.0), pg.SCENE)
        self.assertFalse(r['ok'])
        self.assertIn('over the 3.142 rad/s limit', r['errors'][0])

    def test_contact_sim_matches_play_fitted(self):
        s = pg.simulate(self.raw, self.unlimited)
        self.assertGreater(len(s['frames']), 10)
        self.assertTrue(s['held_until_open'])
        self.assertAlmostEqual(s['distance_m'], 2.33, delta=0.05)
        self.assertIsNone(s['robot'])

    def test_contact_sim_plays_the_robot_limited_swing(self):
        s = pg.simulate(self.raw, self.params)
        self.assertTrue(s['held_until_open'])
        self.assertTrue(s['robot']['limited'])
        self.assertAlmostEqual(s['distance_m'], 1.22, delta=0.05)

    def test_save_writes_a_loadable_config_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pg, 'CONFIG_DIR', Path(tmp) / 'a' / 'b' / 'config'):
            pg.CONFIG_DIR.mkdir(parents=True)
            rel = pg.save(pg.DEFAULT_CONFIG, self.raw, dict(self.params, speed_m_s=4.6), 'slower')
            saved = Path(tmp) / rel
            plan, _ = load_whip(saved)
            base, _ = load_whip(pg.DEFAULT_CONFIG)
            np.testing.assert_allclose(plan.qd_release, base.qd_release * 4.6 / 5.057024, rtol=1e-5)
            with self.assertRaises(ConfigError):
                pg.save(pg.DEFAULT_CONFIG, self.raw, self.params, 'slower')
            with self.assertRaises(ConfigError):
                pg.save(pg.DEFAULT_CONFIG, self.raw, dict(self.params, elevation_deg=55.0), 'refused')

    def test_release_slider_moves_the_landing_and_refuses_outside_the_region(self):
        early = pg.evaluate(self.raw, dict(self.params, release_offset_s=-0.04), pg.SCENE)
        self.assertTrue(early['ok'], early['errors'])
        self.assertEqual(early['swing_path']['offset_s'], -0.04)
        late = pg.evaluate(self.raw, dict(self.params, release_offset_s=0.08), pg.SCENE)
        self.assertFalse(late['ok'])
        self.assertTrue(late['offset_refused'])
        self.assertIn('outside the release region', late['errors'][0])
        self.assertAlmostEqual(pg.simulate(self.raw, dict(self.unlimited, release_offset_s=-0.04))['distance_m'], 2.70, delta=0.05)


if __name__ == '__main__':
    unittest.main()
