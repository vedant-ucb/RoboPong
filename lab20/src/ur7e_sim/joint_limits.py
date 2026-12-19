"""Shared CLI and validation for trajectory joint-speed caps (rad/s)."""
import numpy as np

NOMINAL_SPEEDS = np.full(6,np.pi)
JOINT_ORDER = ('shoulder_pan','shoulder_lift','elbow','wrist_1','wrist_2','wrist_3')


def validate_limits(values):
    limits=np.asarray(values,dtype=float)
    if limits.shape != (6,) or not np.isfinite(limits).all() or np.any(limits <= 0) or np.any(limits > NOMINAL_SPEEDS+1e-12):
        raise ValueError('Provide six positive finite joint-speed limits, each <= pi rad/s')
    return limits


def add_speed_arguments(parser):
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--joint-speed-scale',type=float,help='Fraction of nominal pi rad/s limit, e.g. 0.3 = 54 deg/s per joint')
    group.add_argument('--max-joint-speed',type=float,help='Same physical trajectory speed cap for all six joints, rad/s')
    group.add_argument('--max-joint-speeds',type=float,nargs=6,metavar=('PAN','LIFT','ELBOW','W1','W2','W3'),help='Individual physical trajectory caps, rad/s')


def limits_from_args(args):
    if args.joint_speed_scale is not None:
        return validate_limits(NOMINAL_SPEEDS*args.joint_speed_scale)
    if args.max_joint_speed is not None:
        return validate_limits(np.full(6,args.max_joint_speed))
    if args.max_joint_speeds is not None:
        return validate_limits(args.max_joint_speeds)
    return None


def reference_peaks(home,end,duration):
    return 1.875*np.abs(np.asarray(end)-home)/duration


def retime_plan(plan, limits):
    """Slow an existing path under requested caps; hitting the target is not assumed."""
    from copy import deepcopy
    limits=validate_limits(limits)
    result=deepcopy(plan)
    stretch=max(1.,float(np.max(reference_peaks(plan['home'],plan['end'],plan['duration'])/limits))*1.02)
    result['duration']=plan['duration']*stretch
    # Preserve estimated ball-departure phase; the gripper latency itself is not scaled.
    departure=plan['release_time']+plan['release_delay']+.014
    result['release_time']=1+(departure-1)*stretch-plan['release_delay']-.014
    result['max_joint_speeds']=limits.tolist()
    result['mode']='retimed trial; target success not assumed'
    result['time_stretch']=stretch
    for key in ('physical_rim_miss_m','settled_in_bin','release_height_m','measured_peak_joint_speeds_rad_s'):
        result.pop(key,None)
    return result
