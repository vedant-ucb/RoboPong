"""Convert official Hand-E Collada visuals to MuJoCo-compatible mesh parts."""
from pathlib import Path
import json
import shutil
import sys
import trimesh

ROOT=Path(__file__).resolve().parents[1]
source=Path(sys.argv[1])/'grippers/robotiq_description/meshes/visual/hand_e'
out=ROOT/'assets/hand_e/visual'
out.mkdir(parents=True,exist_ok=True)
manifest={}
for name,filename in [('base','hand-e.dae'),('left','left_finger.dae'),('right','right_finger.dae')]:
    scene=trimesh.load(source/filename,force='scene')
    parts=[]
    for index,node in enumerate(scene.graph.nodes_geometry):
        transform,geometry=scene.graph[node]
        mesh=scene.geometry[geometry].copy()
        mesh.apply_transform(transform)
        material=getattr(mesh.visual,'material',None)
        color=getattr(material,'baseColorFactor',None)
        rgba=[.12,.13,.15,1.] if name=='base' else ([.68,.7,.74,1.] if color is None else (color/255).tolist())
        path=f'{name}_{index}.stl'
        mesh.export(out/path)
        parts.append({'file':path,'rgba':rgba})
    manifest[name]=parts
(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('Converted',sum(map(len,manifest.values())),'visual parts')
