"""The robot flange-speed model (robot_limits.py) against the 2026-11-21 robot runs."""
import copy
from pathlib import Path

import numpy as np
import pytest
import yaml

from ur7e_throw.fitted_trajectory import ConfigError, execution_fingerprint
from ur7e_throw.robot_limits import (
    MEASURED, PLAN_MARGIN, LimitedPlayback, fit_speed_to_limit, parse_robot_limits, peak_tool_speed)
from ur7e_throw.whip import load_whip, load_whip_raw

V4 = Path(__file__).resolve().parents[1] / 'config/Nov21/throw_2p5m_release_params_v4.yaml'


@pytest.fixture(scope='module')
def v4():
    return load_whip(V4)


def test_missing_section_means_the_measured_cap_and_enabled_false_switches_it_off():
    assert parse_robot_limits(None) == MEASURED
    assert parse_robot_limits({'enabled': False}) is None
    assert parse_robot_limits({'tool_speed_m_s': 4.0})['tool_speed_m_s'] == 4.0
    with pytest.raises(ConfigError):
        parse_robot_limits({'tool_speed': 4.0})
    with pytest.raises(ConfigError):
        parse_robot_limits({'tool_speed_m_s': -1})


def test_v4_playback_matches_the_measured_robot_run(v4):
    # data/run1.csv and run_heavy.csv, slider 100 %: from 0.01 rad of motion the swing took 1.14 s,
    # the jaw command went out 0.371 s in at 33 % speed, and the ball left at 1.59 m/s, 54.5 deg.
    plan, settings = v4
    real = LimitedPlayback(plan, settings['robot_limits'], settings['opening_delay_seconds'])
    q0 = plan.state(0.0)[0]
    grid = np.arange(0.0, real.duration, 0.001)
    onset = grid[np.argmax([np.max(np.abs(real.state(t)[0] - q0)) > 0.01 for t in grid])]
    s = real.summary()
    assert real.command_time - onset == pytest.approx(0.371, abs=0.01)
    assert real.rate(real.command_time) == pytest.approx(0.33, abs=0.015)
    assert s['min_speed_scaling'] == pytest.approx(0.304, abs=0.01)
    assert s['ball_speed_m_s'] == pytest.approx(1.59, abs=0.05)
    assert s['ball_elevation_deg'] == pytest.approx(54.5, abs=1.5)
    end = plan.state(plan.duration)[0]
    stop = grid[np.argmax([np.max(np.abs(real.state(t)[0] - end)) < 1e-3 for t in grid])]
    assert stop - onset == pytest.approx(1.14, abs=0.03)


def test_playback_follows_the_planned_path_and_never_passes_the_cap(v4):
    plan, settings = v4
    real = LimitedPlayback(plan, settings['robot_limits'], settings['opening_delay_seconds'])
    from ur7e_throw.robot_limits import tool_point_velocity
    for t in np.linspace(0.0, real.duration, 200):
        q, qd, _ = real.state(t)
        assert np.linalg.norm(tool_point_velocity(q, qd)) <= MEASURED['tool_speed_m_s'] + 1e-3
        # Same joint path: the position is the plan's at some plan time.
        assert np.allclose(q, plan.state(real.plan_time(t))[0])


def test_a_raised_cap_plays_the_plan_unchanged(v4):
    plan, settings = v4
    real = LimitedPlayback(plan, dict(MEASURED, tool_speed_m_s=10.0), settings['opening_delay_seconds'])
    assert not real.limited
    assert real.duration == pytest.approx(plan.duration, abs=1e-9)
    assert real.release_time == pytest.approx(plan.release_time, abs=1e-6)
    np.testing.assert_allclose(real.state(0.3)[1], plan.state(0.3)[1], atol=1e-9)


def test_speed_fit_puts_the_flange_just_under_the_cap():
    raw = yaml.safe_load(V4.read_text())
    speed, peak = fit_speed_to_limit(raw)
    assert peak == pytest.approx(PLAN_MARGIN * MEASURED['tool_speed_m_s'], rel=1e-3)
    raw['release']['speed_m_s'] = speed
    plan, settings = load_whip_raw(raw)
    assert peak_tool_speed(plan) < MEASURED['tool_speed_m_s']
    assert not LimitedPlayback(plan, settings['robot_limits'], settings['opening_delay_seconds']).limited


def test_robot_limits_do_not_change_what_is_sent_to_the_robot(v4):
    plan, settings = v4
    raw = yaml.safe_load(V4.read_text())
    off = copy.deepcopy(raw)
    off['robot_limits'] = {'enabled': False}
    plan_off, settings_off = load_whip_raw(off)
    assert settings_off['robot_limits'] is None
    assert execution_fingerprint(plan, settings) == execution_fingerprint(plan_off, settings_off)


V6 = Path(__file__).resolve().parents[1] / 'config/Nov21/throw_within_cap_v6_elev32.yaml'


def test_throw_level_at_full_fraction_reproduces_v6_and_lower_fraction_keeps_the_path():
    raw = yaml.safe_load(V6.read_text())
    plan, _ = load_whip_raw(raw)
    full, settings = load_whip_raw(dict(raw, throw_level={'reach_m': raw['release']['point_m'][0], 'speed_fraction': 1.0}))
    assert settings['throw_level']['speed_m_s'] == pytest.approx(raw['release']['speed_m_s'], abs=1e-3)
    np.testing.assert_allclose(full.qd_release, plan.qd_release, rtol=1e-3)
    half, _ = load_whip_raw(dict(raw, throw_level={'speed_fraction': 0.5}))
    np.testing.assert_allclose(half.qd_release, 0.5 * full.qd_release, rtol=1e-6)
    np.testing.assert_allclose(half.state(0.0)[0], full.state(0.0)[0], atol=1e-6)
    np.testing.assert_allclose(half.state(half.duration)[0], full.state(full.duration)[0], atol=1e-6)


def test_throw_level_reach_moves_the_release_and_stays_under_the_cap():
    raw = yaml.safe_load(V6.read_text())
    plan, settings = load_whip_raw(dict(raw, throw_level={'reach_m': 0.65, 'speed_fraction': 1.0}))
    from ur7e_throw.fitted_trajectory import forward
    assert forward(plan.q_release, plan.tcp)[0][0] == pytest.approx(0.65, abs=1e-6)
    assert peak_tool_speed(plan) < MEASURED['tool_speed_m_s']
    with pytest.raises(ConfigError):
        load_whip_raw(dict(raw, throw_level={'speed_fraction': 1.2}))
    with pytest.raises(ConfigError):
        load_whip_raw(dict(raw, throw_level={'reach_m': 0.7}))


RANGES = Path(__file__).resolve().parents[1] / 'config/Nov24/throw_range_v6_0p8_to_1p7m.yaml'


def test_one_range_config_picks_rows_interpolates_between_them_and_refuses_outside():
    from ur7e_throw.whip import load_whip
    raw = yaml.safe_load(RANGES.read_text())
    rows = {r['range_m']: r for r in raw['throw_ranges']['table']}
    _, at_row = load_whip(RANGES, 1.2)
    assert at_row['throw_level']['table_row']
    assert at_row['throw_level']['speed_fraction'] == pytest.approx(rows[1.2]['speed_fraction'])
    _, default = load_whip(RANGES)
    assert default['throw_level']['range_m'] == raw['throw_ranges']['default_m']
    _, mid = load_whip(RANGES, 1.25)
    assert not mid['throw_level']['table_row']
    assert mid['throw_level']['reach_m'] == pytest.approx(0.5 * (rows[1.2]['reach_m'] + rows[1.3]['reach_m']), abs=1e-6)
    with pytest.raises(ConfigError, match='outside'):
        load_whip(RANGES, 1.9)
    with pytest.raises(ConfigError, match='throw_ranges'):
        load_whip(V6, 1.2)


def test_every_range_row_fits_under_the_cap():
    from ur7e_throw.whip import load_whip
    raw = yaml.safe_load(RANGES.read_text())
    for row in raw['throw_ranges']['table']:
        plan, _ = load_whip(RANGES, row['range_m'])
        assert peak_tool_speed(plan) < MEASURED['tool_speed_m_s']
