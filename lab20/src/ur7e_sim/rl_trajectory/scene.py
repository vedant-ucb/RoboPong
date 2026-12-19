"""Obstacle cell with optional user-supplied keep-out geometry."""
from xml.etree import ElementTree

import mujoco

from cell_scene import obstacle_xml
from hande_model import scene_xml
from play_fitted import _ids
from rl.watch import BIN_XML

REAR_CABINET_HEIGHT_M = 0.72
CAMERA_SIZE_M = (0.08, 0.06, 0.20)


def obstacle_elements():
    """Use the lab cell layout with the measured rear cabinet height."""
    geoms = ElementTree.fromstring(f'<cell>{obstacle_xml()}</cell>')
    cabinet = geoms.find("./geom[@name='rear_cabinet']")
    half_height = f'{REAR_CABINET_HEIGHT_M / 2:g}'
    for attribute in ('pos', 'size'):
        values = cabinet.attrib[attribute].split()
        values[2] = half_height
        cabinet.set(attribute, ' '.join(values))
    return geoms


def load_scene(extra_boxes=(), *, show_bin=False):
    geoms = obstacle_elements()
    for index, box in enumerate(extra_boxes):
        geom = ElementTree.Element(
            'geom', name=f'keepout_{index}', type='box', rgba='0.6 0.25 0.76 0.65',
            pos=' '.join(map(str, box[:3])), size=' '.join(map(str, box[3:])))
        geoms.append(geom)
    extras = [ElementTree.tostring(geom, encoding='unicode') for geom in geoms]
    if show_bin:
        extras.append(BIN_XML)
    xml = ElementTree.fromstring(scene_xml().replace('</worldbody>', '\n'.join(extras) + '\n</worldbody>', 1))
    wrist = xml.find(".//body[@name='wrist_3_link']")
    half_size = tuple(size / 2 for size in CAMERA_SIZE_M)
    ElementTree.SubElement(
        wrist, 'geom', name='wrist_camera', type='box', pos=f'0 0 {-half_size[2]:g}',
        size=' '.join(f'{size:g}' for size in half_size),
        rgba='0.55 0.30 0.72 1', mass='0', contype='0', conaffinity='0')
    model = mujoco.MjModel.from_xml_string(ElementTree.tostring(xml, encoding='unicode'))
    return model, mujoco.MjData(model), _ids(model)
