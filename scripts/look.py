"""Material renders in daylight (EEVEE, the viewer's sun and sky), to judge surfaces; clay.py is for geometry.
uv run --no-sync python scripts/look.py -- work/scene_w3.blend out_dir view ...
view = name:frame=N or name:x,y,z,tx,ty,tz,fov
Frame views line up with the video and have the effects of that frame (effects.py); LOOK_FX=0 leaves them out.
LOOK_SIZE=960x540 sets the image size."""

import math
import os
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "models3"))
import effects  # noqa: E402 - needs the path above
import sky  # noqa: E402
from materials import LIGHT  # noqa: E402

a = sys.argv[sys.argv.index("--") + 1 :]
if a[0].endswith(".blend"):
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(a.pop(0)))
sc = bpy.context.scene
sc.render.engine = "BLENDER_EEVEE"
sc.eevee.taa_render_samples = 32
sc.view_settings.view_transform = "Standard"
sc.render.resolution_x, sc.render.resolution_y = map(int, os.environ.get("LOOK_SIZE", "960x540").split("x"))
sc.render.image_settings.file_format = "PNG"

light = bpy.data.lights.new("look_sun", "SUN")
light.energy, light.color, light.angle = LIGHT["strength"], LIGHT["color"], math.radians(0.53)
sun = bpy.data.objects.new("look_sun", light)
az, el = math.radians(LIGHT["az"]), math.radians(LIGHT["el"])
to_sun = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
sun.rotation_euler = to_sun.to_track_quat("Z", "Y").to_euler()
sc.collection.objects.link(sun)

sky.build(sc.world)

video = sc.camera
fx = None
if os.environ.get("LOOK_FX", "1") != "0" and any("frame=" in view for view in a[1:]):
    fx = bpy.data.objects.get("GRP_effects") or effects.build()
free = bpy.data.objects.new("look", bpy.data.cameras.new("look"))
free.data.clip_start, free.data.clip_end = 0.5, 80000
sc.collection.objects.link(free)
for view in a[1:]:
    name, spec = view.split(":")
    for ob in fx.children if fx else ():
        ob.hide_render = not spec.startswith("frame=")
    if spec.startswith("frame="):
        sc.camera = video
        sc.frame_set(int(spec[6:]))
        if fx:
            effects.eevee(sc, light, video.matrix_world.translation.length)
    else:
        v = [float(x) for x in spec.split(",")]
        sc.camera = free
        free.location = v[:3]
        free.rotation_euler = (Vector(v[3:6]) - Vector(v[:3])).to_track_quat("-Z", "Y").to_euler()
        free.data.angle = math.radians(v[6])
    sc.render.filepath = os.path.abspath(os.path.join(a[0], name + ".png"))
    bpy.ops.render.render(write_still=True)
