"""The parts of evidence.py that run inside Blender, each in its own process.

build REPO OUT            build one checkout's scene and record everything in it
render SCENE OUT VIEW...  render views of a scene built earlier
aim SCENE OUT             choose a camera for each changed area in OUT/areas.json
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
REST = "everything else"


# How to read each kind of mesh attribute: field name, numbers per element, number type
ATTRIBUTES = {
    "FLOAT": ("value", 1, "f"),
    "INT": ("value", 1, "i"),
    "INT8": ("value", 1, "i"),
    "BOOLEAN": ("value", 1, "?"),
    "FLOAT2": ("vector", 2, "f"),
    "FLOAT_VECTOR": ("vector", 3, "f"),
    "FLOAT_COLOR": ("color", 4, "f"),
    "BYTE_COLOR": ("color", 4, "f"),
    "INT16_2D": ("value", 2, "i"),
    "INT32_2D": ("value", 2, "i"),
    "QUATERNION": ("value", 4, "f"),
    "FLOAT4X4": ("value", 16, "f"),
}


def read(items, field, width, kind):
    values = np.empty(len(items) * width, kind)
    items.foreach_get(field, values)
    return values


def settings(x):
    """The type and every editable setting of a Blender object, as text.

    Read-only values are skipped: they include internal IDs that change whenever an earlier model does.
    """
    result = [x.bl_rna.identifier]
    for p in x.bl_rna.properties:
        if (
            not p.is_readonly
            and p.type in {"BOOLEAN", "INT", "FLOAT", "STRING", "ENUM"}
            and p.identifier != "filepath"
        ):
            value = getattr(x, p.identifier)
            result.append((p.identifier, list(value) if getattr(p, "is_array", False) else value))
    return repr(result)


def describe_nodes(tree):
    text = []
    for node in tree.nodes:
        text.append(settings(node))
        text += [settings(s) for s in (*node.inputs, *node.outputs)]
        image = getattr(node, "image", None)
        if image:
            pixels = np.empty(len(image.pixels), "f")
            image.pixels.foreach_get(pixels)
            text.append(image.name + hashlib.sha256(pixels.tobytes()).hexdigest())
        if getattr(node, "node_tree", None):
            text.append(describe_nodes(node.node_tree))
    for link in tree.links:
        ends = (
            link.from_node.name,
            link.from_socket.identifier,
            link.to_node.name,
            link.to_socket.identifier,
        )
        text.append(repr(ends))
    return "\n".join(text)


def describe(x):
    """Settings and nodes of a material, light, world or object."""
    text = [x.name, settings(x)]
    if getattr(x, "node_tree", None):
        text.append(describe_nodes(x.node_tree))
    return "\n".join(text)


def model_of(o):
    while o:
        if o.name.startswith("GRP_"):
            return o.name[4:]
        o = o.parent
    return REST


def record(out):
    """Save faces, size and a fingerprint of every model, plus one row per face for locating changes.

    Whatever is not part of a GRP_* model (world, lights, stray objects) goes under REST.
    The camera is left out on purpose: its path is an extra, not part of the scene we review.
    """
    scene, graph = bpy.context.scene, bpy.context.evaluated_depsgraph_get()
    digests, rows, points = {}, {}, {}
    materials = {m.name: describe(m).encode() for m in bpy.data.materials}
    rest = digests.setdefault(REST, hashlib.sha256())
    if scene.world:
        rest.update(describe(scene.world).encode())
    for o in sorted(scene.objects, key=lambda o: o.name):
        if o.type == "CAMERA":
            continue
        group = model_of(o)
        digest = digests.setdefault(group, hashlib.sha256())
        matrix = np.array(o.matrix_world, "f")
        digest.update(describe(o).encode() + matrix.tobytes())
        if o.type not in {"MESH", "CURVE", "SURFACE", "FONT", "META"}:
            if o.data:
                digest.update(describe(o.data).encode())
            continue
        shape = o.evaluated_get(graph)  # with modifiers applied
        mesh = shape.to_mesh()
        n = len(mesh.polygons)
        digest.update(read(mesh.loops, "vertex_index", 1, "i").tobytes())
        digest.update(read(mesh.polygons, "loop_start", 1, "i").tobytes())
        for attribute in sorted(mesh.attributes, key=lambda x: x.name):
            if attribute.data_type not in ATTRIBUTES:
                sys.exit(f"{o.name}: teach evidence_worker.py about {attribute.data_type} attributes")
            digest.update(attribute.name.encode())
            digest.update(read(attribute.data, *ATTRIBUTES[attribute.data_type]).tobytes())
        look = [materials[s.material.name] if s.material else b"" for s in shape.material_slots] or [b""]
        for text in look:
            digest.update(text)
        codes = np.array([int(hashlib.sha256(t).hexdigest()[:6], 16) for t in look], "f")
        slot = np.minimum(read(mesh.polygons, "material_index", 1, "i"), len(look) - 1)
        turn = matrix[:3, :3].T
        center = read(mesh.polygons, "center", 3, "f").reshape(-1, 3) @ turn + matrix[:3, 3]
        normal = read(mesh.polygons, "normal", 3, "f").reshape(-1, 3) @ turn
        area = read(mesh.polygons, "area", 1, "f")
        smooth = read(mesh.polygons, "use_smooth", 1, "?")
        color = np.tile(np.array(o.color, "f"), (n, 1))
        rows.setdefault(group, []).append(np.c_[center, normal, area, color, codes[slot], smooth].astype("f"))
        points.setdefault(group, []).append(
            read(mesh.vertices, "co", 3, "f").reshape(-1, 3) @ turn + matrix[:3, 3]
        )
        shape.to_mesh_clear()
    rows = {g: np.concatenate(r) for g, r in rows.items()}
    stats = {}
    for group, digest in digests.items():
        size = "-"
        if group in points and group != REST:
            p = np.concatenate(points[group])
            size = " × ".join(f"{x:.2f}" for x in p.max(0) - p.min(0))
        stats[group] = {"faces": len(rows.get(group, ())), "size": size, "hash": digest.hexdigest()}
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
    mode, first, out, *views = sys.argv[1:]
    if mode == "build":
        os.chdir(first)
        sys.argv = ["build3.py", "--", f"{out}/scene.blend"]
        runpy.run_path("scripts/build3.py", run_name="__main__")
        record(out)
        return
    bpy.ops.wm.open_mainfile(filepath=first)
    if mode == "render":
        render(out, views)
    elif mode == "aim":
        with open(f"{out}/areas.json") as f:
            areas = json.load(f)
        with open(f"{out}/aimed.json", "w") as f:
            json.dump(aim(areas), f)


main()
