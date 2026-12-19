"""Render a close-up of the real gripper attachment at several jaw openings."""
from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as E
import mujoco
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1]

def make_model():
    original=E.parse(ROOT/'assets/ur7e/ur7e.xml').getroot()
    r=E.Element('mujoco')
    E.SubElement(r,'compiler',angle='radian')
    visual=E.SubElement(r,'visual');E.SubElement(visual,'global',offwidth='640',offheight='720')
    a=deepcopy(original.find('asset'))
    for mesh in a.findall('mesh'):
        mesh.set('file',str((ROOT/'assets/ur7e'/mesh.get('file')).resolve()))
    E.SubElement(a,'texture',type='skybox',builtin='gradient',rgb1='0.82 0.87 0.92',rgb2='0.96 0.97 0.98',width='512',height='3072')
    r.append(a)
    w=E.SubElement(r,'worldbody')
    E.SubElement(w,'light',pos='0 -0.2 0.4',diffuse='0.8 0.8 0.8')
    E.SubElement(w,'light',pos='0.2 0.2 0.3',diffuse='0.6 0.6 0.6')
    w.append(deepcopy(original.find(".//body[@name='gripper']")))
    return mujoco.MjModel.from_xml_string(E.tostring(r,encoding='unicode'))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'outputs/gripper_closeup.png');a=p.parse_args()
    m=make_model();d=mujoco.MjData(m)
    c=mujoco.MjvCamera();mujoco.mjv_defaultCamera(c)
    c.lookat[:]=[0,0,.088];c.distance=.29;c.azimuth=90;c.elevation=-18
    panels=[]
    with mujoco.Renderer(m,height=720,width=640) as renderer:
        for gap in [0.,.04,.05]:
            for side in ('left','right'):
                d.qpos[m.jnt_qposadr[m.joint(side+'_jaw').id]]=gap/2
            mujoco.mj_forward(m,d)
            renderer.update_scene(d,camera=c)
            im=Image.fromarray(renderer.render());draw=ImageDraw.Draw(im)
            draw.text((20,20),f'Hand-E: {gap*1000:.0f} mm opening',fill='black',font=ImageFont.load_default(size=22))
            panels.append(im)
    combined=Image.new('RGB',(1920,720))
    for i,im in enumerate(panels):combined.paste(im,(640*i,0))
    a.output.parent.mkdir(parents=True,exist_ok=True);combined.save(a.output)
    print(a.output)
