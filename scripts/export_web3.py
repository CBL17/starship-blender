"""W3 scene -> viewer/w3.glb + viewer/w3.json (no textures: the viewer's shader adds the surface variation).

blender -b work/scene_w3.blend --python scripts/export_web3.py"""

import json
import os
import sys

import bpy

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, R + "/scripts/models3")
import materials  # noqa: E402 - needs the path above
import sky  # noqa: E402
from kit import COL  # noqa: E402

fx = bpy.data.objects.get("GRP_effects")  # glTF has no volumes; the boxes that hold them must not show up
for o in [*fx.children_recursive, fx] if fx else ():
    bpy.data.objects.remove(o)
used = [m for m in bpy.data.materials if m.name in COL]
c = json.load(open(R + "/work/w3/cams.json"))["1"]
json.dump(
    {
        "materials": materials.web([m.name for m in used], COL),
        "light": materials.LIGHT,
        "clouds": sky.CLOUDS,
        "cam1": {"Rt": c["Rt"], "f": c["f"], "cx": 480, "cy": 270, "w": 960, "h": 540},
    },
    open(R + "/viewer/w3.json", "w"),
)
for m in used:
    materials.flatten(m)
bpy.ops.export_scene.gltf(
    filepath=R + "/viewer/w3.glb",
    export_format="GLB",
    export_yup=True,
    export_animations=False,
    export_cameras=False,
    export_lights=False,
    export_texcoords=False,
    export_attributes=True,
    export_materials="EXPORT",
)
print("WEB", os.path.getsize(R + "/viewer/w3.glb") >> 20, "MB")
