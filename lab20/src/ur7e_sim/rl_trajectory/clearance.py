"""Conservative sampled clearance checks for commanded simulation paths."""
import numpy as np

from cell_scene import PEDESTAL_HEIGHT_M, PEDESTAL_RADIUS_M
from rl_trajectory.scene import CAMERA_SIZE_M, obstacle_elements

BODY_RADIUS = 0.06
DEFAULT_BUFFER = 0.05
FLOOR_MARGIN = 0.15
SELF_MARGIN = 0.10
# Sample spacing along a 0.425 m link is at most 1.8 cm.
SEGMENT_FRACTIONS = np.linspace(0, 1, 25)[None, None, :, None]
SPATIAL_SLACK = 0.009
BASE_FLIP = np.array([-1.0, -1.0, 1.0])
MOUNT = np.array([0.0, 0.0, PEDESTAL_HEIGHT_M])


def cell_boxes():
    return np.array([np.fromstring(geom.attrib['pos'] + ' ' + geom.attrib['size'], sep=' ')
                     for geom in obstacle_elements() if geom.attrib['type'] == 'box'])


CELL_BOXES = cell_boxes()


def _distance(points, start, end):
    segment = end - start
    offset = points - start[:, None]
    t = np.sum(offset * segment[:, None], axis=-1) / np.maximum(
        np.sum(segment**2, axis=-1)[:, None], 1e-12)
    return np.linalg.norm(offset - np.clip(t, 0, 1)[..., None] * segment[:, None], axis=-1)


def _world_clearance(points, boxes, padding):
    floor = float(points[..., 2].min()) - padding - FLOOR_MARGIN
    # Coordinate-major storage keeps distances along each axis contiguous.
    coordinates = np.ascontiguousarray(points.reshape(-1, 3).T)
    x, y, z = coordinates
    radial = np.maximum(np.sqrt(x*x + y*y) - PEDESTAL_RADIUS_M, 0)
    vertical = np.maximum(np.abs(z - PEDESTAL_HEIGHT_M / 2) - PEDESTAL_HEIGHT_M / 2, 0)
    best = min((floor + padding)**2, float(np.min(radial**2 + vertical**2))) if floor >= -padding else 0
    # Cull a box when the entire sample cloud is farther away than the best
    # known distance. Every remaining box uses all the original samples.
    gap = np.maximum(np.maximum(coordinates.min(axis=1) - (boxes[:, :3] + boxes[:, 3:]),
                                (boxes[:, :3] - boxes[:, 3:]) - coordinates.max(axis=1)), 0)
    for box, lower_bound in zip(boxes, np.sum(gap**2, axis=1)):
        if lower_bound < best:
            dx, dy, dz = np.maximum(np.abs(coordinates - box[:3, None]) - box[3:, None], 0)
            best = min(best, float(np.min(dx*dx + dy*dy + dz*dz)))
    return min(floor, float(np.sqrt(best)) - padding)


def clearance(origins, wrist_axis, tool, extra_boxes, buffer, temporal_slack):
    """Minimum signed margin for the arm, held ball and attached camera."""
    flange = tool[:, :3, 3]
    tip = flange + 0.165 * tool[:, :3, 2]
    frames = np.concatenate((origins[:, 1:], flange[:, None], tip[:, None]), axis=1)
    frames = frames * BASE_FLIP + MOUNT
    segments = np.diff(frames, axis=1)
    points = (frames[:, :-1, None] + SEGMENT_FRACTIONS * segments[:, :, None]).reshape(len(frames), -1, 3)
    padding = buffer + SPATIAL_SLACK + temporal_slack
    boxes = np.vstack((CELL_BOXES, extra_boxes))
    arm_world = _world_clearance(points, boxes, BODY_RADIUS + padding)
    width, thickness, length = CAMERA_SIZE_M
    camera_radius = np.hypot(width, thickness) / 2
    camera = origins[:, -1, None] - length * SEGMENT_FRACTIONS[0] * wrist_axis[:, None]
    camera = camera * BASE_FLIP + MOUNT
    camera_world = _world_clearance(camera, boxes, camera_radius + padding)

    shoulder, elbow, wrist = frames[:, :3].transpose(1, 0, 2)
    forearm = wrist - elbow
    wrist = elbow + forearm * np.maximum(
        0, 1 - 0.15 / np.maximum(np.linalg.norm(forearm, axis=1), 1e-9))[:, None]
    end_tool = frames[:, -2:]  # Only the outer gripper can fold into the arm.
    fingers = end_tool[:, :1] + np.linspace(0.4, 1, 13)[None, :, None] * np.diff(end_tool, axis=1)
    axis_start = np.zeros_like(shoulder)
    axis_end = axis_start.copy()
    axis_end[:, 2] = shoulder[:, 2]
    links = ((shoulder, elbow), (elbow, wrist), (axis_start, axis_end))
    arm = min(_distance(fingers, a, b).min() for a, b in links)
    arm -= 2 * BODY_RADIUS + SELF_MARGIN + buffer + SPATIAL_SLACK + 2 * temporal_slack
    camera_self = min(_distance(camera, a, b).min() for a, b in links)
    camera_self -= BODY_RADIUS + camera_radius + buffer + SPATIAL_SLACK + 2 * temporal_slack
    return float(min(arm_world, camera_world, arm, camera_self))
