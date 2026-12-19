"""The lab cell around the UR7e.

+x is the throw. The walls stand parallel to that plane, one behind the arm and one in
front of it, so the ball flies between them. The base centre is the origin and the floor
is z = 0. The arm's mount stays at z = 0.90 m, the top of the pedestal.

* pedestal: cylinder, 0.90 m tall, 0.30 m diameter
* rear cabinet: 0.75 m tall, 0.45 m wide, 0.35 m deep, from the back edge of the pedestal
  toward the rear wall
* rear wall: inner face 0.70 m behind the base centre (y = -0.70)
* front wall: inner face 0.85 m in front of the base centre (y = +0.85)
* table: top at 0.75 m, near edge 0.30 m in front of the base, far edge against the front
  wall, 1.50 m long along the throw
"""
import mujoco

from hande_model import scene_xml

PEDESTAL_HEIGHT_M = 0.90
PEDESTAL_RADIUS_M = 0.15
CABINET_HEIGHT_M = 0.75
CABINET_WIDTH_M = 0.45
CABINET_DEPTH_M = 0.35
REAR_WALL_M = 0.70
FRONT_WALL_M = 0.85
TABLE_NEAR_M = 0.30
TABLE_HEIGHT_M = 0.75
TABLE_LENGTH_M = 1.50
WALL_HEIGHT_M = 1.80
WALL_LENGTH_M = 3.20  # along the throw, so the flight stays beside the walls
WALL_THICKNESS_M = 0.04


def _box(name, center, half, rgba):
    x, y, z = center
    hx, hy, hz = half
    return (
        f'<geom name="{name}" type="box" pos="{x:.4f} {y:.4f} {z:.4f}" '
        f'size="{hx:.4f} {hy:.4f} {hz:.4f}" rgba="{rgba}" '
        f'condim="3" friction="0.8 0.005 0.0001" contype="1" conaffinity="1"/>'
    )


def obstacle_xml():
    """Static geoms. Box sizes are half-extents, so the numbers here are the full sizes.

    The throw is along +x at y near 0. The walls, the cabinet and the table are offset in y,
    parallel to that plane.
    """
    cabinet_y = -(PEDESTAL_RADIUS_M + CABINET_DEPTH_M / 2.0)
    table_y = (TABLE_NEAR_M + FRONT_WALL_M) / 2.0
    table_width = FRONT_WALL_M - TABLE_NEAR_M
    rear_face = -(REAR_WALL_M + WALL_THICKNESS_M / 2.0)
    front_face = FRONT_WALL_M + WALL_THICKNESS_M / 2.0
    wall_center_x = 0.60
    wall_half = (WALL_LENGTH_M / 2.0, WALL_THICKNESS_M / 2.0, WALL_HEIGHT_M / 2.0)
    return '\n'.join([
        f'<geom name="pedestal" type="cylinder" pos="0 0 {PEDESTAL_HEIGHT_M / 2:.4f}" '
        f'size="{PEDESTAL_RADIUS_M:.4f} {PEDESTAL_HEIGHT_M / 2:.4f}" rgba="0.35 0.36 0.38 1" '
        f'condim="3" friction="0.8 0.005 0.0001" contype="1" conaffinity="1"/>',
        _box('rear_cabinet', (0.0, cabinet_y, CABINET_HEIGHT_M / 2.0),
             (CABINET_WIDTH_M / 2.0, CABINET_DEPTH_M / 2.0, CABINET_HEIGHT_M / 2.0),
             '0.25 0.32 0.42 1'),
        _box('rear_wall', (wall_center_x, rear_face, WALL_HEIGHT_M / 2.0), wall_half, '0.75 0.75 0.72 1'),
        _box('front_wall', (wall_center_x, front_face, WALL_HEIGHT_M / 2.0), wall_half, '0.82 0.80 0.74 1'),
        _box('table', (0.25, table_y, TABLE_HEIGHT_M / 2.0),
             (TABLE_LENGTH_M / 2.0, table_width / 2.0, TABLE_HEIGHT_M / 2.0),
             '0.55 0.40 0.28 1'),
    ])


def cell_xml(grasp_m=None):
    xml = scene_xml(grasp_m)
    return xml.replace('</worldbody>', obstacle_xml() + '\n  </worldbody>', 1)


def load_cell_scene(grasp_m=None):
    model = mujoco.MjModel.from_xml_string(cell_xml(grasp_m))
    data = mujoco.MjData(model)
    return model, data
