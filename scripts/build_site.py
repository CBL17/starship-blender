"""Build the scene and the static website into _site/ (this is what CI runs).
uv run --no-sync python scripts/build_site.py   (run scripts/setup.sh once first)"""

import os
import runpy
import shutil
import sys

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(R)
GROUPS = [
    "tower",
    "mount",
    "booster",
    "farm",
    "rackfield",
    "leftside",
    "tower1",
    "site",
    "pad1",
    "production",
    "buildyard",
    "starfactory",
    "gigabay",
    "megabays",
    "highway",
]
sys.argv = ["build3.py", "--", "work/scene_w3.blend"]
runpy.run_path("scripts/build3.py", run_name="__main__")
import bpy  # noqa: E402 - build3 must run first: it resets Blender

for g in GROUPS:
    o = bpy.data.objects.get("GRP_" + g)
    if not o or not any(len(c.data.polygons) for c in o.children_recursive if c.type == "MESH"):
        raise SystemExit(f"GRP_{g} is missing or empty")
runpy.run_path("scripts/export_web3.py", run_name="__main__")
mb = os.path.getsize("viewer/w3.glb") / 1e6
if mb > 60:
    raise SystemExit(f"w3.glb is {mb:.0f} MB; keep it under 60 MB so the viewer loads quickly")
shutil.rmtree("_site", ignore_errors=True)
os.makedirs("_site")
for f in ("index.html", "fly.js", "w3.glb", "w3.json"):
    shutil.copy("viewer/" + f, "_site/")
T = "node_modules/three/"
shutil.copytree("viewer/" + T + "build", "_site/" + T + "build")
for d in ("controls", "loaders", "utils"):
    shutil.copytree(f"viewer/{T}examples/jsm/{d}", f"_site/{T}examples/jsm/{d}")
shutil.copy("viewer/" + T + "LICENSE", "_site/" + T)
print(f"SITE ok, model {mb:.1f} MB")
