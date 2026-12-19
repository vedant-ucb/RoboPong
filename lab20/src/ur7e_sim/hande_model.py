"""UR7e plus the Hand-E that the sim's gripper builder attached to wrist 3.

The finger geometry is the one recovered from ``scripts/add_gripper.py``:
opposing slide joints, 25 mm each, pads centred on ``grasp_center``. Two changes
make the grip a parallel-jaw pinch instead of two independent sliders:

* one equality locks the finger travels together, which is how the Hand-E
  lead screw actually moves them;
* pad friction uses a rubber-on-celluloid sliding coefficient of 0.5 and a
  Hertz patch radius of 4.5 mm (0.5 mm squeeze into a 20 mm ball) for both
  torsion and rolling, with condim 6 so those moments are active.

The old pads were ``friction="0.8 0.005 0.0001"`` and ``condim="4"``: sliding
friction only, plus MuJoCo's default 5 mm torsion and essentially no rolling.
"""
import json
import math
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent
ARM_MESHES = ROOT / 'assets' / 'ur7e' / 'collision'
HAND_VISUALS = ROOT / 'assets' / 'hand_e' / 'visual' / 'manifest.json'
# Official UR7e visual_parameters.yaml offsets. UR7e reuses the UR5e meshes.
# Base and shoulder yaw by pi; the arm links use the e-series mesh origin.
ARM_VISUAL = {
    'ur_base': ('base.stl', (0, 0, 0), (0, 0, math.pi)),
    'shoulder_link': ('shoulder.stl', (0, 0, 0), (0, 0, math.pi)),
    'upper_arm_link': ('upperarm.stl', (0, 0, 0.138), (math.pi / 2, 0, -math.pi / 2)),
    'forearm_link': ('forearm.stl', (0, 0, 0.007), (math.pi / 2, 0, -math.pi / 2)),
    'wrist_1_link': ('wrist1.stl', (0, 0, -0.127), (math.pi / 2, 0, 0)),
    'wrist_2_link': ('wrist2.stl', (0, 0, -0.0997), (0, 0, 0)),
    'wrist_3_link': ('wrist3.stl', (0, -0.0005, -0.0989), (math.pi / 2, 0, 0)),
}

JOINTS = (
    'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
    'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint')
EFFORT_LIMITS = np.array([150.0, 150.0, 150.0, 28.0, 28.0, 28.0])
# Official UR7e physical_parameters.yaml: mass, centre of mass in the link
# frame, inertial-frame rpy, and the tensor (ixx iyy izz ixy ixz iyz) in that frame.
LINK_INERTIA = {
    'shoulder_link': (3.761, (0, -0.00193, -0.02561), (math.pi / 2, 0, 0),
                      (0.00700210, 0.00648091, 0.00657286, 0.00000073, -0.00001053, 0.00049994)),
    'upper_arm_link': (8.058, (-0.2125, 0, 0.11336), (0, 0, 0),
                       (0.01505885, 0.33388086, 0.33247207, -0.00005400, 0.00000563, -0.00000181)),
    'forearm_link': (2.846, (-0.2422, 0, 0.0265), (0, 0, 0),
                     (0.00399632, 0.07879254, 0.07848510, -0.00001365, 0.00137272, -0.00000660)),
    'wrist_1_link': (1.37, (0, -0.01634, -0.0018), (math.pi / 2, 0, 0),
                     (0.00165491, 0.00135962, 0.00126279, -0.00000282, -0.00000438, 0.00010157)),
    'wrist_2_link': (1.3, (0, 0.01634, -0.0018), (-math.pi / 2, 0, 0),
                     (0.00135617, 0.00127827, 0.00096614, -0.00000274, 0.00000444, -0.00005048)),
    'wrist_3_link': (0.365, (0, 0, -0.001159), (0, 0, 0),
                     (0.00018694, 0.00018908, 0.00025756, 0.00000006, -0.00000017, -0.00000092)),
}
LINKS = (
    ('shoulder_link', (0, 0, 0.1625), (0, 0, 0)),
    ('upper_arm_link', (0, 0, 0), (math.pi / 2, 0, 0)),
    ('forearm_link', (-0.425, 0, 0), (0, 0, 0)),
    ('wrist_1_link', (-0.3922, 0, 0.1333), (0, 0, 0)),
    ('wrist_2_link', (0, -0.0997, 0), (math.pi / 2, 0, 0)),
    ('wrist_3_link', (0, 0.0996, 0), (math.pi / 2, math.pi, math.pi)),
)
# 0.5 mm radial indentation of a 20 mm ball: a = sqrt(R^2 - (R-d)^2).
PATCH_RADIUS_M = math.sqrt(0.02 ** 2 - (0.02 - 0.0005) ** 2)
PAD_FRICTION = f'0.5 {PATCH_RADIUS_M:.6f} {PATCH_RADIUS_M:.6f}'
GRIP_TARGET_M = 0.0195  # per finger; opening 39 mm on a 40 mm ball
OPEN_TARGET_M = 0.025
HANDE_GRASP_M = 0.1425  # flange to grasp_center on the stock Hand-E


def _rotation(rpy):
    x, y, z = rpy
    cx, sx, cy, sy, cz, sz = (math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z))
    return np.array([
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ])


def _quat(rpy):
    """Same fixed-axis XYZ rotation the fitted trajectory uses for link frames."""
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, _rotation(rpy).reshape(9))
    return ' '.join(f'{v:.8f}' for v in quat)


def _inertial(body):
    mass, com, rpy, (ixx, iyy, izz, ixy, ixz, iyz) = LINK_INERTIA[body]
    tensor = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
    rotation = _rotation(rpy)
    tensor = rotation @ tensor @ rotation.T
    full = (tensor[0, 0], tensor[1, 1], tensor[2, 2], tensor[0, 1], tensor[0, 2], tensor[1, 2])
    return (f'<inertial pos="{com[0]:.6f} {com[1]:.6f} {com[2]:.6f}" mass="{mass}" '
            f'fullinertia="{" ".join(f"{v:.9f}" for v in full)}"/>')


def _use_meshes():
    return ARM_MESHES.is_dir() and HAND_VISUALS.is_file() and all(
        (ARM_MESHES / spec[0]).is_file() for spec in ARM_VISUAL.values())


def _mesh_assets():
    lines = []
    for body, (filename, _, _) in ARM_VISUAL.items():
        lines.append(f'<mesh name="arm_{body}" file="{(ARM_MESHES / filename).resolve()}"/>')
    manifest = json.loads(HAND_VISUALS.read_text())
    for component, parts in manifest.items():
        for index, part in enumerate(parts):
            path = (HAND_VISUALS.parent / part['file']).resolve()
            lines.append(f'<mesh name="hande_visual_{component}_{index}" file="{path}"/>')
    return '\n'.join(lines), manifest


def _arm_geom(body):
    if not _use_meshes():
        return '<geom type="capsule" size="0.045 0.04" mass="0" contype="0" conaffinity="0" rgba="0.45 0.65 0.8 1" group="2"/>'
    _, pos, rpy = ARM_VISUAL[body]
    px, py, pz = pos
    return (
        f'<geom type="mesh" mesh="arm_{body}" pos="{px:.6f} {py:.6f} {pz:.6f}" quat="{_quat(rpy)}" '
        f'mass="0" contype="0" conaffinity="0" rgba="0.4 0.65 0.8 1" group="2"/>'
    )


def _hand_geoms(manifest, component):
    geoms = []
    for index, part in enumerate(manifest.get(component, [])):
        rgba = ' '.join(f'{channel:.4f}' for channel in part['rgba'])
        geoms.append(
            f'<geom name="hande_visual_{component}_{index}" type="mesh" mesh="hande_visual_{component}_{index}" '
            f'contype="0" conaffinity="0" group="2" rgba="{rgba}"/>'
        )
    return '\n'.join(geoms)


def scene_xml(grasp_m=None):
    """MuJoCo XML. Mount height is the sim's 0.9 m, not the 0.72 m lab note.

    grasp_m: flange-to-ball distance of a longer custom gripper. The pads and grasp_center move
    out by the difference from the stock Hand-E; masses and pad shape are unchanged.
    """
    extra = 0.0 if grasp_m is None else float(grasp_m) - HANDE_GRASP_M
    extension = '' if extra <= 0 else (
        f'<geom name="gripper_extension" type="box" pos="0 0 {0.099 + extra / 2:.5f}" size="0.03 0.015 {extra / 2:.5f}" '
        'mass="0" contype="0" conaffinity="0" group="2" rgba="0.25 0.25 0.28 1"/>')
    meshes, manifest = _mesh_assets() if _use_meshes() else ('', {})
    links = []
    joint_names = JOINTS
    for (name, pos, rpy), joint in zip(LINKS, joint_names):
        px, py, pz = pos
        links.append(
            f'<body name="{name}" pos="{px:.6f} {py:.6f} {pz:.6f}" quat="{_quat(rpy)}">'
            f'<joint name="{joint}" type="hinge" axis="0 0 1" damping="0.2"/>'
            f'{_inertial(name)}'
            f'{_arm_geom(name)}'
        )
    open_links = '\n'.join(links)
    close_links = '</body>' * len(LINKS)
    base_quat = _quat((0, 0, math.pi))
    base_visual = _arm_geom('ur_base') if manifest else ''
    coupling_rgba = '0 0 0 0' if manifest else '0.3 0.3 0.32 1'
    hand_base = _hand_geoms(manifest, 'base')
    hand_left = _hand_geoms(manifest, 'left')
    hand_right = _hand_geoms(manifest, 'right')
    return f'''<mujoco model="ur7e_fitted_throw">
  <option timestep="0.001" cone="elliptic" integrator="implicitfast" gravity="0 0 -9.81"/>
  <compiler angle="radian"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
  </visual>
  <default>
    <geom solref="0.003 1" solimp="0.95 0.99 0.001" friction="{PAD_FRICTION}" condim="6"/>
  </default>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512" rgb1="0.9 0.9 0.88" rgb2="0.8 0.8 0.78"/>
    <material name="floor" texture="grid" texrepeat="8 8"/>
    {meshes}
  </asset>
  <worldbody>
    <light pos="0 -1 2.2" dir="0 0.3 -1" diffuse="0.8 0.8 0.8"/>
    <light pos="1.2 1 1.8" dir="-0.4 -0.3 -1" diffuse="0.5 0.5 0.5"/>
    <geom name="floor" type="plane" size="3 3 0.01" material="floor" friction="0.8 0.005 0.0001" condim="3"/>
    <body name="robot_mount" pos="0 0 0.9">
      <body name="ur_base" quat="{base_quat}">
        {base_visual}
        {open_links}
        <body name="gripper">
          <geom name="hande_coupling" type="cylinder" pos="0 0 0.005" size="0.031 0.005" mass="0.12613" rgba="{coupling_rgba}" contype="0" conaffinity="0"/>
          <body name="hande_base" pos="0 0 0.01">
            <inertial pos="0 0 0.04607" mass="0.86387" fullinertia="0.001017560 0.001028041 0.000489810 0 0.000002235 0"/>
            {hand_base}
            <geom name="hande_housing_collision" type="cylinder" pos="0 0 0.04695" size="0.0375 0.05205" rgba="0 0 0 0" group="3" contype="0" conaffinity="0"/>
            {extension}
            <site name="grasp_center" pos="0 0 {0.1325 + extra:.5f}" size="0.003" rgba="0 1 0 0.3"/>
            <body name="left_finger" pos="0 0 {0.099 + extra:.5f}">
              <joint name="left_jaw" type="slide" axis="-1 0 0" range="0 0.025" damping="2"/>
              <inertial pos="-0.003 0 0.016" mass="0.04" diaginertia="0.0000135 0.0000123 0.0000015"/>
              {hand_left}
              <geom name="left_pad" type="box" pos="-0.003 0 0.0335" size="0.003 0.0105 0.0135" rgba="0 0 0 0" group="3" friction="{PAD_FRICTION}" condim="6" solref="0.003 1" solimp="0.95 0.99 0.001" priority="1"/>
            </body>
            <body name="right_finger" pos="0 0 {0.099 + extra:.5f}">
              <joint name="right_jaw" type="slide" axis="1 0 0" range="0 0.025" damping="2"/>
              <inertial pos="0.003 0 0.016" mass="0.04" diaginertia="0.0000135 0.0000123 0.0000015"/>
              {hand_right}
              <geom name="right_pad" type="box" pos="0.003 0 0.0335" size="0.003 0.0105 0.0135" rgba="0 0 0 0" group="3" friction="{PAD_FRICTION}" condim="6" solref="0.003 1" solimp="0.95 0.99 0.001" priority="1"/>
            </body>
          </body>
        </body>
        {close_links}
      </body>
    </body>
    <body name="ping_pong_ball" pos="0 0 1">
      <freejoint name="ball_free"/>
      <inertial pos="0 0 0" mass="0.0027" diaginertia="7.2e-7 7.2e-7 7.2e-7"/>
      <geom name="ball" type="sphere" size="0.02" mass="0" rgba="0.95 0.55 0.15 1" friction="{PAD_FRICTION}" condim="6" solref="0.003 1" solimp="0.95 0.99 0.001"/>
    </body>
  </worldbody>
  <equality>
    <joint name="parallel_jaws" joint1="left_jaw" joint2="right_jaw" polycoef="0 1 0 0 0" solref="0.002 1" solimp="0.99 0.999 0.0001"/>
  </equality>
  <actuator>
    <motor name="shoulder_pan_joint_servo" joint="shoulder_pan_joint" gear="1" ctrlrange="-150 150" forcerange="-150 150"/>
    <motor name="shoulder_lift_joint_servo" joint="shoulder_lift_joint" gear="1" ctrlrange="-150 150" forcerange="-150 150"/>
    <motor name="elbow_joint_servo" joint="elbow_joint" gear="1" ctrlrange="-150 150" forcerange="-150 150"/>
    <motor name="wrist_1_joint_servo" joint="wrist_1_joint" gear="1" ctrlrange="-28 28" forcerange="-28 28"/>
    <motor name="wrist_2_joint_servo" joint="wrist_2_joint" gear="1" ctrlrange="-28 28" forcerange="-28 28"/>
    <motor name="wrist_3_joint_servo" joint="wrist_3_joint" gear="1" ctrlrange="-28 28" forcerange="-28 28"/>
    <position name="left_jaw_servo" joint="left_jaw" kp="2000" kv="10" ctrlrange="0 0.025" forcerange="-20 20"/>
    <position name="right_jaw_servo" joint="right_jaw" kp="2000" kv="10" ctrlrange="0 0.025" forcerange="-20 20"/>
  </actuator>
</mujoco>'''


def load_scene(grasp_m=None):
    model = mujoco.MjModel.from_xml_string(scene_xml(grasp_m))
    data = mujoco.MjData(model)
    return model, data
