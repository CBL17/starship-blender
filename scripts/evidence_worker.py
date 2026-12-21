"""The parts of evidence.py that run inside Blender, each in its own process.

build REPO OUT VIEW...    build one checkout's scene, record its geometry, render the views
render OUT VIEW...        render more views of a scene built earlier
aim OUT AREAS.json        choose a camera for each changed area, using the scene in OUT
"""

import hashlib
import json
import math
import os
import runpy
import sys

import bpy
import numpy as np
from mathutils import Vector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOV = 40


def record(out):
    """Save faces, size and a fingerprint of every GRP_* model, plus one row per face for locating changes."""
    stats, rows = {}, {}
    for root in sorted((o for o in bpy.data.objects if o.name.startswith("GRP_")), key=lambda o: o.name):
        points, faces, digest = [], [], hashlib.sha256()
        for o in sorted((c for c in root.children_recursive if c.type == "MESH"), key=lambda o: o.name):
            mesh, n = o.data, len(o.data.polygons)
            co = np.empty(len(mesh.vertices) * 3, "f")
            mesh.vertices.foreach_get("co", co)
            loops = np.empty(len(mesh.loops), "i")
            mesh.loops.foreach_get("vertex_index", loops)
            starts = np.empty(n, "i")
            mesh.polygons.foreach_get("loop_start", starts)
            center, normal, area = np.empty(n * 3, "f"), np.empty(n * 3, "f"), np.empty(n, "f")
            mesh.polygons.foreach_get("center", center)
            mesh.polygons.foreach_get("normal", normal)
            mesh.polygons.foreach_get("area", area)
            matrix, color = np.array(o.matrix_world, "f"), np.array(o.color, "f")
            for part in (co, loops, starts, matrix, color):
                digest.update(part.tobytes())
            points.append(co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3])
            center = center.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
            normal = normal.reshape(-1, 3) @ matrix[:3, :3].T
            faces.append(np.c_[center, normal, area, np.tile(color, (n, 1))].astype("f"))
        if points:
            points, name = np.concatenate(points), root.name[4:]
            rows[name] = np.concatenate(faces)
            size = " × ".join(f"{x:.2f}" for x in points.max(0) - points.min(0))
            stats[name] = {"faces": len(rows[name]), "size": size, "hash": digest.hexdigest()}
    np.savez(f"{out}/faces.npz", **rows)
    with open(f"{out}/stats.json", "w") as f:
        json.dump(stats, f)


def render(out, views):
    sys.argv = ["clay.py", "--", out, *views]
    runpy.run_path(f"{ROOT}/scripts/clay.py", run_name="__main__")


def aim(areas):
    """Pick the direction from which most sample points of each area can be seen."""
    scene, graph = bpy.context.scene, bpy.context.evaluated_depsgraph_get()
    result = []
    for area in areas:
        target, points = Vector(area["center"]), [Vector(p) for p in area["points"]]
        distance = 1.3 * max(area["radius"], 3) / math.sin(math.radians(FOV / 2))
        best = (-1, None)
        for elevation in (25, 50, 8, -20):
            for azimuth in range(-90, 270, 30):  # starts at the drone's side of the scene
                e, a = math.radians(elevation), math.radians(azimuth)
                offset = Vector((math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)))
                eye = target + offset * distance
                if eye.z < 1:
                    continue
                seen = 0
                for p in points:
                    ray = p - eye
                    hit, where, *_ = scene.ray_cast(graph, eye, ray.normalized(), distance=ray.length)
                    seen += not hit or (where - p).length < 0.05
                if seen > best[0]:
                    best = (seen, eye)
        seen, eye = best
        numbers = ",".join(f"{x:.2f}" for x in (*eye, *target, FOV))
        result.append({"view": numbers, "seen": seen / len(points)})
    return result


def main():
    mode, args = sys.argv[1], sys.argv[2:]
    if mode == "build":
        repo, out, *views = args
        os.chdir(repo)
        sys.argv = ["build3.py", "--", f"{out}/scene.blend"]
        runpy.run_path("scripts/build3.py", run_name="__main__")
        record(out)
        render(out, views)
        return
    out = args[0]
    bpy.ops.wm.open_mainfile(filepath=f"{out}/scene.blend")
    if mode == "render":
        render(out, args[1:])
    elif mode == "aim":
        with open(args[1]) as f:
            areas = json.load(f)
        with open(f"{out}/aimed.json", "w") as f:
            json.dump(aim(areas), f)


main()
