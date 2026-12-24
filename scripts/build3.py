"""Build the W3 scene: uv run --no-sync python scripts/build3.py -- out.blend [module ...]"""

import importlib
import json
import os
import sys

import bpy
from mathutils import Matrix

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, R + "/scripts/models3")
a = sys.argv[sys.argv.index("--") + 1 :]
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
for m in a[1:] or [
    "tower",
    "mount",
    "booster",
    "farm",
    "rackfield",
    "farm1",
    "leftside",
    "buildings",
    "tower1",
    "apron",
    "ground",
    "pad1",
    "works1",
    "hopper",
    "asu",
    "production",
    "buildyard",
    "buildlot",
    "starfactory",
    "gigabay",
    "megabays",
    "highway",
    "village",
    "frontage",
    "shore",
    "dunes",
]:
    importlib.import_module(m).build()
C = json.load(open(R + "/work/w3/cams.json"))
cd = bpy.data.cameras.new("PlateCam")
cam = bpy.data.objects.new("PlateCam", cd)
sc.collection.objects.link(cam)
sc.camera = cam
cd.sensor_width = 36
cd.lens = C["1"]["f"] * 36 / 960
cd.clip_start, cd.clip_end = 1, 80000
cam.rotation_mode = "QUATERNION"
q0 = None
for f in range(1, 747):
    if str(f) not in C:
        continue
    M = Matrix(C[str(f)]["Rt"]).inverted()
    q = M.to_quaternion()
    if q0 and q.dot(q0) < 0:
        q.negate()
    q0 = q
    cam.location = M.to_translation()
    cam.rotation_quaternion = q
    cam.keyframe_insert("location", frame=f)
    cam.keyframe_insert("rotation_quaternion", frame=f)
sc.frame_end = 746
sc.render.fps = 24
sc.render.fps_base = 24 / 23.976
sc.render.resolution_x, sc.render.resolution_y = 3840, 2160
w = bpy.data.worlds.new("w")
sc.world = w
w.color = (0.55, 0.68, 0.82)
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a[0]))
print("SAVED", a[0])
