import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ur7e_throw.fitted_trajectory import (
    FittedTrajectory, ConfigError, check_start,
    execution_fingerprint, forward, load_settings, release_summary, validate,
)
from ur7e_throw.fitted_throw import export

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT/'data/tossingbot_v4.json'
CONFIG = ROOT/'config/fitted_throw.yaml'


@pytest.fixture
def plan():
    return FittedTrajectory(PROFILE)


@pytest.fixture
def settings():
    return load_settings(CONFIG)


def test_golden_port_matches_actual_web_implementation(plan):
    golden = json.loads((Path(__file__).parent/'v4_golden.json').read_text())
    assert plan.duration == pytest.approx(golden['duration'])
    for row in golden['states']:
        q, v, a = plan.state(row['t'])
        pos, jac, _, _ = forward(q)
        for actual, expected in [(q,row['q']), (v,row['qd']), (a,row['qdd']), (pos,row['tcp']), (jac[:3]@v,row['velocity'])]:
            np.testing.assert_allclose(actual, expected, atol=1e-10)


def test_c2_all_knots_and_stopped_endpoints(plan):
    for i in range(24):
        t = i*plan.dt
        a, b = plan.state(t-1e-8), plan.state(t+1e-8)
        for x, y in zip(a, b):
            np.testing.assert_allclose(x, y, atol=1e-6)
        np.testing.assert_allclose(plan.state(t)[0],plan.q[i],atol=1e-12)
    for t in [-1, plan.duration+1]:
        assert not plan.state(t)[1].any()
        assert not plan.state(t)[2].any()


def test_retime_scales_derivatives(plan):
    slow = FittedTrajectory(PROFILE, plan.duration*2)
    for t in [0, 1.23, plan.release_time, plan.duration]:
        a, b = plan.state(t), slow.state(t*2)
        for n in range(3):
            np.testing.assert_allclose(a[n],b[n]*2**n,atol=1e-10)


def test_geometric_jacobian(plan):
    q, _, _ = plan.state(plan.release_time)
    _, j, _, _ = forward(q)
    for i in range(6):
        dq=np.eye(6)[i]*1e-6
        np.testing.assert_allclose((forward(q+dq)[0]-forward(q-dq)[0])/2e-6,j[:3,i],atol=1e-9)


def test_extrema_bound_dense_samples(plan, settings):
    lo, hi, peaks=plan.extrema()
    for t in np.linspace(0,plan.duration,3501):
        q,v,a=plan.state(t)
        assert np.all(q>=lo-1e-10) and np.all(q<=hi+1e-10)
        assert np.all(abs(v)<=peaks[0]+1e-10)
        assert np.all(abs(a)<=peaks[1]+1e-10)
    validate(plan,settings)


def test_fast_motion_rejected(settings):
    with pytest.raises(ConfigError,match='peak speed'):
        validate(FittedTrajectory(PROFILE,duration=1),settings)


def test_interpolated_position_limits_checked(plan,settings):
    settings['position_max_rad'][3]=-2.0
    with pytest.raises(ConfigError,match='position exceeds'):
        validate(plan,settings)


def test_release_and_return(plan,settings):
    r=release_summary(plan,settings)
    assert r['nominal_separation_seconds']==pytest.approx(8.1)
    assert r['planned_open_command_seconds']==pytest.approx(8.01)
    assert r['elevation_deg']==pytest.approx(79.711052694,abs=1e-6)
    assert r['speed_m_s']==pytest.approx(.3125951937)
    assert forward(plan.state(plan.duration)[0])[0][2] < forward(plan.state(18*plan.dt)[0])[0][2]-.3




@pytest.mark.parametrize('duration',[0,-1,float('nan'),float('inf'),True])
def test_bad_duration(duration):
    with pytest.raises(ConfigError):
        FittedTrajectory(PROFILE,duration)


def test_bad_profile(tmp_path):
    p=tmp_path/'bad.json';p.write_text('{"q":[[true]],"frames":[]}')
    with pytest.raises(ConfigError):FittedTrajectory(p)


def test_delay_and_floor_rejected(plan,settings):
    settings['opening_delay_seconds']=20
    with pytest.raises(ConfigError,match='precede'):validate(plan,settings)
    settings['opening_delay_seconds']=.09
    settings['mount_height_m']=.1
    with pytest.raises(ConfigError,match='floor'):validate(plan,settings)


def test_start_branch_and_velocity(plan):
    check_start(plan.q[0],np.zeros(6),plan.q[0],.05)
    for q,v in [(plan.q[0]+2*np.pi,np.zeros(6)),(plan.q[0],np.ones(6)),([float('nan')]*6,np.zeros(6)),(plan.q[0],[])]:
        with pytest.raises(ConfigError):check_start(q,v,plan.q[0],.05)


def test_export_endpoint_order_and_release(plan,settings,tmp_path):
    d=export(plan,settings,validate(plan,settings),tmp_path)
    ts=[s['t'] for s in d['samples']]
    assert ts[0]==0 and ts[-1]==plan.duration and plan.release_time in ts
    assert all(b>a for a,b in zip(ts,ts[1:]))
    assert d['release']['event_is_diagnostic_only']
    assert (tmp_path/'trajectory.csv').exists()


def test_offline_cli_does_not_import_ros():
    code="import sys; from ur7e_throw.fitted_throw import main; main([]); assert 'rclpy' not in sys.modules"
    r=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True)
    assert r.returncode==0,r.stderr
    assert 'OFFLINE PREVIEW ONLY' in r.stdout


@pytest.mark.parametrize('argv, message', [
    (['--execute'], 'no-ball'),
    (['--speed', '50'], 'needs --execute'),
    (['--execute', '--no-ball', '--speed', '0'], 'between 1 and 100'),
    (['--execute', '--no-ball', '--speed', '150'], 'between 1 and 100'),
])
def test_command_flags_match_dry_throw(argv, message, capsys):
    from ur7e_throw.fitted_throw import main
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_generated_swing_previews_offline(capsys):
    from ur7e_throw.fitted_throw import main
    main(['--config', str(Path(__file__).resolve().parents[1] / 'config' / 'throw_2p5m.yaml')])
    out = capsys.readouterr().out
    assert 'OFFLINE PREVIEW ONLY' in out and 'ros2 run ur7e_throw fitted_throw' in out
    assert 'rclpy' not in sys.modules


def test_start_frame_skips_lift_and_fold():
    from ur7e_throw.fitted_trajectory import FittedTrajectory, release_summary
    profile = Path(__file__).resolve().parents[1] / 'data/tossingbot_v4.json'
    full = FittedTrajectory(profile, 13.8)
    cut = FittedTrajectory(profile, 9.0, start_frame=56)
    assert cut.segments == 15 and cut.dt == pytest.approx(full.dt)
    q0, qd0, qdd0 = cut.state(0.0)
    np.testing.assert_allclose(q0, full.q[8])           # starts at frame 56's pose
    np.testing.assert_allclose(qd0, 0, atol=1e-12)      # from rest
    np.testing.assert_allclose(qdd0, 0, atol=1e-12)
    assert cut.release_time == pytest.approx(full.release_time - 8*full.dt)
    for k in range(2, 16):                              # later poses are unchanged
        np.testing.assert_allclose(cut.state(k*cut.dt)[0], full.q[8+k], atol=1e-9)
    with pytest.raises(ConfigError):
        FittedTrajectory(profile, 9.0, start_frame=62)


def test_full_path_hash_unchanged_by_start_frame_support():
    from ur7e_throw.fitted_trajectory import execution_fingerprint, load_settings, FittedTrajectory
    root = Path(__file__).resolve().parents[1]
    s = load_settings(root / 'config/fitted_throw.yaml')
    plan = FittedTrajectory(root / 'data/tossingbot_v4.json', s['duration_seconds'], s['tcp_offset_m'], s['yaw_rad'])
    assert execution_fingerprint(plan, s) == 'e0147ed73f3afe58087f02ee5b9462bd52782419694a4b62403aa49b677da5a0'
