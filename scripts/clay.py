"""Clay (untextured, cavity-shaded Workbench) renders from free viewpoints, for judging geometry.
uv run --no-sync python scripts/clay.py -- work/scene_w3.blend out_dir view ...
view = name:x,y,z,tx,ty,tz,fov[:GRP_a+GRP_b]
name:frame=N renders the video camera at frame N. Optional last field shows only those groups (+ terrain)."""

import math
import os
import sys

import bpy
from mathutils import Vector

a = sys.argv[sys.argv.index("--") + 1 :]
if a[0].endswith(".blend"):
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(a.pop(0)))
out = a[0]
os.makedirs(out, exist_ok=True)
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sh = sc.display.shading
sh.light = "STUDIO"
sh.color_type = "OBJECT"
sh.show_cavity = True
sh.cavity_type = "BOTH"
sh.show_shadows = True
sh.shadow_intensity = 0.45
sh.show_object_outline = False
sc.display.render_aa = "8"
sc.render.use_compositing = False
sc.render.use_sequencer = False
sc.view_settings.view_transform = "Standard"
sc.view_settings.exposure = float(os.environ.get("CLAY_EV", 0.9))
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 1600, 1000, 100
sc.render.image_settings.file_format = "JPEG"
sc.render.image_settings.quality = 90


def grp(o):
    g = None
    while o:
        if o.name.startswith("GRP_"):
            g = o.name
        o = o.parent
    return g


G = {o.name: grp(o) for o in bpy.data.objects}
hid = {o.name: o.hide_render for o in bpy.data.objects}
cam0 = sc.camera
cd = bpy.data.cameras.new("clay")
cam = bpy.data.objects.new("clay", cd)
sc.collection.objects.link(cam)
cd.clip_start, cd.clip_end = 0.5, 20000
for s in a[1:]:
    p = s.split(":")
    only = set(p[2].split("+")) if len(p) > 2 else None
    for o in bpy.data.objects:
        if o.type != "MESH":
            continue
        g = G.get(o.name)
        h = hid.get(o.name, False) or g == "GRP_effects"
        if only and g not in only and g != "GRP_terrain":
            h = True
        o.hide_render = h
    if p[1].startswith("frame="):
        sc.camera = cam0
        sc.frame_set(int(p[1][6:]))
        sc.render.resolution_y = 900
    else:
        v = [float(x) for x in p[1].split(",")]
        sc.render.resolution_y = 1000
        sc.camera = cam
        cam.location = v[:3]
        cam.rotation_euler = (Vector(v[3:6]) - Vector(v[:3])).to_track_quat("-Z", "Y").to_euler()
        cd.angle = math.radians(v[6])
    sc.render.filepath = os.path.abspath(os.path.join(out, p[0] + ".jpg"))
    bpy.ops.render.render(write_still=True)
