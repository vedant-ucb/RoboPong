"""Move from tuck to a swing's start pose with MoveIt, one checked stage at a time.

Stages: raise the arm upright, turn the base, turn the wrists, lower to the start. The base
only turns while the arm is upright, where its reach is smallest. MoveIt plans each stage
around the obstacles in the scene file, and every plan is checked again here before the
operator is asked to run it. Nothing here can avoid an obstacle missing from that file.

ROS messages are imported inside the functions that use them, so the offline check runs
without ROS.
"""
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import yaml

from .fitted_trajectory import ConfigError, JOINT_NAMES
from .fitted_transit import TUCK, _segment_points, approach_moves, body_frames, parse_transit, require_near_tuck

GROUP = 'ur_manipulator'
PLANNER = 'RRTConnectkConfigDefault'
GOAL_TOLERANCE_RAD = .005
ARRIVAL_TOLERANCE_RAD = .05
SAMPLES_PER_STAGE = 61
SWING_SAMPLES = 181
SERVICE_TIMEOUT_S = 5.0
PREVIEW_TOPIC = '/display_planned_path'
PREVIEW_RATE_HZ = 20.0
PREVIEW_SWING_SLOWDOWN = 5.0
PREVIEW_PAUSE_S = 2.0
MOVEIT_HELP = ('MoveIt is not running. Start it in another terminal and wait until it is ready:\n'
               '  ros2 launch ur_moveit_config ur_moveit.launch.py ur_type:=ur7e launch_rviz:=true')


@dataclass(frozen=True)
class Scene:
    frame_id: str
    world: tuple
    attached: tuple
    margin: float
    radius: float
    velocity_scaling: float
    acceleration_scaling: float
    planning_time: float
    plan_attempts: int
    corridor: float


def _box(raw, where):
    try:
        size, center = [float(v) for v in raw['size']], [float(v) for v in raw['center']]
        name = str(raw['id'])
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f'{where}: each box needs id, size and center') from exc
    if len(size) != 3 or len(center) != 3 or not np.isfinite(size+center).all() or min(size) <= 0:
        raise ConfigError(f'{where}: box {name} needs three positive sizes and a three-value center')
    return {**raw, 'id': name, 'size': size, 'center': center}


def load_scene(path):
    try:
        raw = yaml.safe_load(Path(path).read_text())
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f'Cannot read the MoveIt scene: {exc}') from exc
    if not isinstance(raw, dict) or not raw.get('world_obstacles'):
        raise ConfigError('The MoveIt scene needs a world_obstacles list')
    try:
        scene = Scene(str(raw.get('frame_id', 'base_link')),
                      tuple(_box(b, 'world_obstacles') for b in raw['world_obstacles']),
                      tuple(_box(b, 'attached_obstacles') for b in raw.get('attached_obstacles') or ()),
                      float(raw.get('clearance_margin_m', .03)), float(raw.get('body_radius_m', .06)),
                      float(raw.get('velocity_scaling', .15)), float(raw.get('acceleration_scaling', .15)),
                      float(raw.get('planning_time_s', 5.0)), int(raw.get('plan_attempts', 5)),
                      float(raw.get('corridor_rad', .25)))
    except (TypeError, ValueError) as exc:
        raise ConfigError(f'Invalid MoveIt scene setting: {exc}') from exc
    if scene.frame_id != 'base_link':
        raise ConfigError('The clearance check assumes obstacles are given in base_link')
    if not (0 < scene.velocity_scaling <= .5 and 0 < scene.acceleration_scaling <= .5):
        raise ConfigError('velocity_scaling and acceleration_scaling must be above 0 and at most 0.5')
    if scene.margin < 0 or scene.radius <= 0 or scene.planning_time <= 0 or scene.plan_attempts < 1 or scene.corridor <= 0:
        raise ConfigError('Scene margins, planning time, attempts and corridor must be positive')
    return scene


def body_points(q, tcp):
    frames = body_frames(q, tcp)
    return np.array([p for a, b in zip(frames, frames[1:]) for p in _segment_points(a, b)])


def tightest_gap(q, tcp, scene):
    """Smallest gap in metres from the arm's surface to any obstacle, and that obstacle's id."""
    points = body_points(q, tcp)
    best, name = np.inf, None
    for box in scene.world:
        outside = np.maximum(np.abs(points-box['center'])-np.array(box['size'])/2, 0.0)
        gap = float(np.min(np.linalg.norm(outside, axis=1))) - scene.radius
        if gap < best:
            best, name = gap, box['id']
    return best, name


def _check_poses(label, poses, settings, scene):
    """Worst gap over these poses. Raises if any pose breaks a joint limit or the margin."""
    low, high = settings['position_min_rad'], settings['position_max_rad']
    worst, name = np.inf, None
    for q in poses:
        if np.any(q < low) or np.any(q > high):
            raise ConfigError(f'{label}: outside the joint position limits')
        gap, box = tightest_gap(q, settings['tcp_offset_m'], scene)
        if gap < worst:
            worst, name = gap, box
    if worst < scene.margin:
        raise ConfigError(f'{label}: only {worst*100:.1f} cm from "{name}", and {scene.margin*100:.1f} cm is '
                          'required (negative means the arm would be inside it). Measure that obstacle '
                          'in the cell and correct the scene file, or change the swing.')
    return worst, name


def stages(start_pose, first=TUCK):
    return approach_moves(start_pose, parse_transit({}), first)


def preflight(plan, settings, scene):
    """Check the whole route and the swing against the scene before anything moves."""
    report = []
    for move in stages(plan.q[0]):
        poses = [move.pose(k/(SAMPLES_PER_STAGE-1)) for k in range(SAMPLES_PER_STAGE)]
        report.append((move.name, *_check_poses(move.name, poses, settings, scene)))
    poses = [plan.state(t)[0] for t in np.linspace(0.0, plan.duration, SWING_SAMPLES)]
    report.append(('Play the swing', *_check_poses('Play the swing', poses, settings, scene)))
    return report


def ordered_positions(names, points):
    index = [list(names).index(n) if n in names else None for n in JOINT_NAMES]
    if None in index:
        raise ConfigError('MoveIt returned a plan without all six arm joints')
    return np.array([[p.positions[i] for i in index] for p in points], dtype=float)


def check_plan(label, path, start, end, settings, scene):
    """Reject a plan that wanders, misses its goal, or gets too close to an obstacle."""
    path, start, end = np.asarray(path, dtype=float), np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    if len(path) < 2:
        raise ConfigError(f'{label}: MoveIt returned an empty plan')
    if np.max(np.abs(path[0]-start)) > ARRIVAL_TOLERANCE_RAD:
        raise ConfigError(f'{label}: the plan does not begin at the arm\'s current pose')
    if np.max(np.abs(path[-1]-end)) > ARRIVAL_TOLERANCE_RAD:
        raise ConfigError(f'{label}: the plan does not end at the stage goal')
    low, high = np.minimum(start, end)-scene.corridor, np.maximum(start, end)+scene.corridor
    if np.any(path < low) or np.any(path > high):
        raise ConfigError(f'{label}: the plan leaves the expected joint range')
    between = [a+(b-a)*k/4 for a, b in zip(path, path[1:]) for k in range(4)]+[path[-1]]
    return _check_poses(label, between, settings, scene)


def preview_path(plan, first=TUCK):
    """Times and poses of the nominal route from tuck, followed by the slowed swing."""
    times, poses, clock = [0.0], [np.array(first, dtype=float)], 0.0
    for move in stages(plan.q[0], first):
        count = max(2, int(move.seconds*PREVIEW_RATE_HZ))
        for k in range(1, count+1):
            times.append(clock+move.seconds*k/count)
            poses.append(move.pose(k/count))
        clock += move.seconds
    seconds = plan.duration*PREVIEW_SWING_SLOWDOWN
    count = max(2, int(seconds*PREVIEW_RATE_HZ))
    for k in range(1, count+1):
        times.append(clock+seconds*k/count)
        poses.append(plan.state(plan.duration*k/count)[0])
    return np.array(times), np.array(poses)


def display_message(plan):
    from builtin_interfaces.msg import Duration
    from moveit_msgs.msg import DisplayTrajectory, RobotTrajectory
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    times, poses = preview_path(plan)
    trajectory = JointTrajectory(joint_names=list(JOINT_NAMES))
    for t, q in zip(times, poses):
        sec, nanosec = divmod(round(float(t)*1e9), 1000000000)
        trajectory.points.append(JointTrajectoryPoint(positions=[float(x) for x in q],
                                                      time_from_start=Duration(sec=sec, nanosec=nanosec)))
    message = DisplayTrajectory()
    message.trajectory_start.joint_state.name = list(JOINT_NAMES)
    message.trajectory_start.joint_state.position = [float(x) for x in poses[0]]
    message.trajectory.append(RobotTrajectory(joint_trajectory=trajectory))
    return message, float(times[-1])


def run_rviz_preview(plan, scene):
    """Show the route and swing in RViz. This only talks to MoveIt, never to a controller."""
    import rclpy
    from moveit_msgs.msg import DisplayTrajectory
    rclpy.init()
    node = rclpy.create_node('throwbot_rviz_preview')
    try:
        apply_scene(node, scene)
        publisher = node.create_publisher(DisplayTrajectory, PREVIEW_TOPIC, 10)
        message, seconds = display_message(plan)
        print(f'\nRViz preview only: the robot will not move. Showing {seconds:.0f} s from tuck, '
              f'with the swing {PREVIEW_SWING_SLOWDOWN:g}x slower than full speed. Ctrl+C to stop.')
        while rclpy.ok():
            publisher.publish(message)
            until = time.monotonic()+seconds+PREVIEW_PAUSE_S
            while rclpy.ok() and time.monotonic() < until:
                rclpy.spin_once(node, timeout_sec=.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def _wait(node, future, timeout, label):
    import rclpy
    until = time.monotonic()+timeout
    while rclpy.ok() and not future.done():
        rclpy.spin_once(node, timeout_sec=.02)
        if time.monotonic() > until:
            raise ConfigError(f'{label}: MoveIt did not answer in time')
    if not future.done() or future.result() is None:
        raise ConfigError(f'{label}: MoveIt gave no answer')
    return future.result()


def _collision_object(box, frame):
    from geometry_msgs.msg import Pose
    from moveit_msgs.msg import CollisionObject
    from shape_msgs.msg import SolidPrimitive
    item = CollisionObject()
    item.id = box['id']
    item.header.frame_id = frame
    item.operation = CollisionObject.ADD
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = box['center']
    pose.orientation.w = 1.0
    item.primitives.append(SolidPrimitive(type=SolidPrimitive.BOX, dimensions=box['size']))
    item.primitive_poses.append(pose)
    return item


def apply_scene(node, scene):
    from moveit_msgs.msg import AttachedCollisionObject, PlanningScene
    from moveit_msgs.srv import ApplyPlanningScene
    client = node.create_client(ApplyPlanningScene, '/apply_planning_scene')
    if not client.wait_for_service(timeout_sec=SERVICE_TIMEOUT_S):
        raise ConfigError(MOVEIT_HELP)
    message = PlanningScene(is_diff=True)
    message.robot_state.is_diff = True
    message.world.collision_objects = [_collision_object(b, scene.frame_id) for b in scene.world]
    for box in scene.attached:
        link = box['link_name']
        message.robot_state.attached_collision_objects.append(AttachedCollisionObject(
            link_name=link, object=_collision_object(box, link),
            touch_links=list(box.get('touch_links', [link]))))
    answer = _wait(node, client.call_async(ApplyPlanningScene.Request(scene=message)),
                   SERVICE_TIMEOUT_S, 'Loading the obstacles')
    if not answer.success:
        raise ConfigError('MoveIt refused the obstacle scene')


def request_plan(node, client, target, scene, label):
    from moveit_msgs.msg import Constraints, JointConstraint
    from moveit_msgs.srv import GetMotionPlan
    request = GetMotionPlan.Request()
    motion = request.motion_plan_request
    motion.group_name, motion.planner_id = GROUP, PLANNER
    motion.num_planning_attempts = 1
    motion.allowed_planning_time = scene.planning_time
    motion.max_velocity_scaling_factor = scene.velocity_scaling
    motion.max_acceleration_scaling_factor = scene.acceleration_scaling
    motion.start_state.is_diff = True
    goal = Constraints()
    goal.joint_constraints = [JointConstraint(joint_name=name, position=float(value), tolerance_above=GOAL_TOLERANCE_RAD,
                                              tolerance_below=GOAL_TOLERANCE_RAD, weight=1.0)
                              for name, value in zip(JOINT_NAMES, target)]
    motion.goal_constraints.append(goal)
    response = _wait(node, client.call_async(request), scene.planning_time+SERVICE_TIMEOUT_S, label).motion_plan_response
    if response.error_code.val != 1:
        raise ConfigError(f'{label}: MoveIt could not plan (error_code={response.error_code.val})')
    return response.trajectory.joint_trajectory


def plan_stage(node, client, move, start, settings, scene):
    """Keep planning until one plan passes every check."""
    failure = None
    for _ in range(scene.plan_attempts):
        try:
            trajectory = request_plan(node, client, move.end, scene, move.name)
            path = ordered_positions(trajectory.joint_names, trajectory.points)
            gap, name = check_plan(move.name, path, start, move.end, settings, scene)
            return trajectory, gap, name
        except ConfigError as exc:
            failure = exc
    raise ConfigError(f'No safe plan after {scene.plan_attempts} tries. Last problem: {failure}')


def run_approach(node, plan, settings, scene):
    """Plan and play each stage from tuck, waiting for the operator before each one."""
    from moveit_msgs.srv import GetMotionPlan
    transit = parse_transit({})
    node.refresh_state()
    require_near_tuck(node.positions, transit)
    client = node.create_client(GetMotionPlan, '/plan_kinematic_path')
    if not client.wait_for_service(timeout_sec=SERVICE_TIMEOUT_S):
        raise ConfigError(MOVEIT_HELP)
    apply_scene(node, scene)
    moves = stages(plan.q[0], node.positions)
    print('\nMoveIt approach from tuck. Keep the emergency stop in hand; Ctrl+C cancels the current move.')
    for number, move in enumerate(moves, 1):
        node.refresh_state()
        trajectory, gap, name = plan_stage(node, client, move, node.positions, settings, scene)
        last = trajectory.points[-1].time_from_start
        seconds = last.sec+last.nanosec*1e-9
        input(f'\nStage {number} of {len(moves)}: {move.name}\n  closest obstacle: {name}, {gap*100:.0f} cm\n'
              f'  {seconds:.0f} s before the speed slider. Press ENTER to move (Ctrl+C to cancel): ')
        node.refresh_state()
        if np.max(np.abs(np.array(node.positions)-ordered_positions(trajectory.joint_names, trajectory.points[:1])[0])) > ARRIVAL_TOLERANCE_RAD:
            raise ConfigError(f'{move.name}: the arm moved after this stage was planned')
        node.follow_trajectory(trajectory, seconds, move.name)
        node.refresh_state()
        if np.max(np.abs(np.array(node.positions)-np.array(move.end))) > ARRIVAL_TOLERANCE_RAD:
            raise ConfigError(f'{move.name}: the arm did not reach the end of this stage')
