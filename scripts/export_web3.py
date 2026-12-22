"""W3 scene -> viewer/w3.glb + viewer/w3.json (textures: only those drawn by textures.py).

blender -b work/scene_w3.blend --python scripts/export_web3.py"""

import json
import os

import bpy

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
c = json.load(open(R + "/work/w3/cams.json"))["1"]
json.dump(
    {
        "atlases": [],
        "ground": {"X0": 0, "X1": 1, "Y0": 0, "Y1": 1},
        "far": {"S0": 0, "S1": 1, "Wn": 1, "Wf": 0},
        "wide": {"X0": 0, "X1": 1, "Y0": 0, "Y1": 1},
        "sky": {"AZ0": 0, "AZ1": 1, "EL0": 89, "EL1": 90},
        "sun": {"az": -112.3, "el": 23.2, "color": [1, 0.96, 0.9]},
        "cam1": {"Rt": c["Rt"], "f": c["f"], "cx": 480, "cy": 270, "w": 960, "h": 540},
    },
    open(R + "/viewer/w3.json", "w"),
)
bpy.ops.export_scene.gltf(
    filepath=R + "/viewer/w3.glb",
    export_format="GLB",
    export_yup=True,
    export_animations=False,
    export_cameras=False,
    export_lights=False,
    export_texcoords=True,
    export_image_format="JPEG",
    export_image_quality=82,
    export_materials="EXPORT",
)
print("WEB", os.path.getsize(R + "/viewer/w3.glb") >> 20, "MB")
