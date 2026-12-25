"""Grass and low shrubs on the dunes by the beach and on the open ground round the pads.

Build this last: plants only stand where the terrain of ground.py is the highest surface, so they keep
clear of roads, slabs and buildings. Where each one stands, its size and its shape are made up; the video
shows clumps of low, dry growth in front of the pad."""

import functools
import math

import bpy
import numpy as np

from coast import Coast, noise
from ground import load
from kit import LIBRARY, Kit

# per kind of ground: (plants per 100 m2 in the dunes, elsewhere); clumps, with open sand between
DENSITY = {
    "scrub": (34.0, 1.3),
    "grass": (36.0, 1.6),
    "sand": (13.0, 0.08),
    "beach": (15.0, 0.0),
    "soil": (10.0, 0.9),
}
# material; height (m), blades, width of a blade and how far it leans out, as parts of the height
KINDS = {
    "tall grass": ("duneGrass", 0.75, 20, 0.013, 1.0),
    "tall straw": ("duneStraw", 0.80, 17, 0.011, 0.9),
    "shrub": ("duneLeaf", 0.40, 20, 0.07, 1.4),
    "low straw": ("duneStraw", 0.34, 10, 0.024, 1.2),
    "low leaves": ("duneLeaf", 0.28, 11, 0.08, 1.4),
}
SHAPES = 12  # different clumps of each kind; each stands in many places, turned and scaled
REACH = 250.0  # metres round the two pads
PADS = ((0, -40), (330, 60))


def spread(coast, turn, g):
    """Places for plants, as rows of x, y, z, how much growth there is (0..1), in the dunes or not"""
    out = []
    for o in bpy.data.objects:
        if o.type != "MESH" or not o.parent or o.parent.name != "GRP_site":
            continue
        name = o.data.materials[0].name
        if name not in DENSITY:
            continue
        me = o.data
        me.calc_loop_triangles()
        v = np.empty(len(me.vertices) * 3, "f")
        me.vertices.foreach_get("co", v)
        t = np.empty(len(me.loop_triangles) * 3, "i")
        me.loop_triangles.foreach_get("vertices", t)
        corners = v.reshape(-1, 3)[t.reshape(-1, 3)].astype(float)
        middle = corners.mean(1)[:, :2]
        belt = belt_at(coast, middle @ turn)
        close = np.min([np.hypot(*(middle - p).T) for p in PADS], 0) < REACH
        area = abs(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])[:, 2]) / 2
        in_dunes, elsewhere = DENSITY[name]
        many = g.poisson(area / 100 * np.maximum(in_dunes * belt, elsewhere * close) * 2)
        k = np.repeat(np.arange(len(area)), many)
        a, b = g.random((2, len(k)))
        over = a + b > 1
        a[over], b[over] = 1 - a[over], 1 - b[over]
        c = corners[k]
        p = c[:, 0] + (c[:, 1] - c[:, 0]) * a[:, None] + (c[:, 2] - c[:, 0]) * b[:, None]
        growth = 0.5 + 0.5 * noise(p[:, :2], 14, 21) + 0.35 * noise(p[:, :2], 4, 22)
        keep = g.random(len(p)) < np.clip(growth, 0, 1)
        out.append(np.c_[p, growth, belt[k]][keep])
    return np.concatenate(out) if out else np.empty((0, 5))


def belt_at(coast, p):
    """The dunes, with a few plants on the first metres of the beach"""
    e, n = p.T
    d = coast.toe(n)[0] - e
    return np.interp(d, (-14, -3, 0, 70, 95), (0, 0.6, 1, 1, 0)) * np.interp(
        abs(n - 20), (0, 160, 420), (1, 0.6, 0)
    )


@functools.cache
def clump(kind, shape):
    """Blades that rise from one spot and bend outwards: vertices, faces, normals, tone"""
    _, size, blades, wide, lean = KINDS[kind]
    g = np.random.default_rng([list(KINDS).index(kind), shape])
    a = g.random(blades) * 2 * math.pi
    out = np.c_[np.cos(a), np.sin(a), a * 0]
    side = np.c_[-np.sin(a), np.cos(a), a * 0]
    tall = size * g.uniform(0.55, 1.1, blades)
    reach = tall * lean * g.uniform(0.2, 1.1, blades)
    foot = np.array([0, 0, -0.03]) + out * (size * 0.22 * g.random(blades))[:, None]
    half = side * (wide * size * g.uniform(0.6, 1.2, blades))[:, None]
    up = np.array([0, 0, 1.0])
    bend = foot + out * (reach * 0.4)[:, None] + up * (tall * 0.6)[:, None]
    tip = foot + out * reach[:, None] + up * (tall * (1 - 0.3 * lean))[:, None]
    v = np.stack([foot, bend + half, bend - half, tip], 1).reshape(-1, 3)
    i = np.arange(blades)[:, None] * 4
    faces = np.concatenate([i + (0, 1, 2), i + (2, 1, 3)])
    normal = np.repeat(out * 0.3 + up, 4, 0)
    tone = np.tile((0.10, 0.60, 0.60, 0.90), blades) + g.uniform(-0.12, 0.12)
    return v, faces, normal / np.linalg.norm(normal, axis=1)[:, None], np.clip(tone, 0, 1)


def plant(K, kind, shape):
    v, faces, _, tone = clump(kind, shape)
    K.mat(KINDS[kind][0]).add(v, faces.tolist(), tone.tolist())


def light(me, kind, shape):
    """Light a clump as a whole, not blade by blade"""
    if "sharp_edge" in me.attributes:
        me.attributes.remove(me.attributes["sharp_edge"])
    me.normals_split_custom_set_from_vertices(clump(kind, shape)[2])


def build():
    K = Kit("GRP_dunes")
    g = np.random.default_rng(7)
    v, chains, names, turn = load()
    coast = Coast(v, chains, names, turn)
    scene = bpy.context.scene
    bpy.context.view_layer.update()
    view = bpy.context.evaluated_depsgraph_get()
    drawn = []
    for x, y, z, growth, belt in spread(coast, turn, g).tolist():
        hit, at, *_, o, _ = scene.ray_cast(view, (x, y, 400), (0, 0, -1))
        if not hit or abs(at.z - z) > 0.05 or o.parent.name != "GRP_site":
            continue
        choice, a = g.random(), g.random() * 2 * math.pi
        size = g.uniform(0.75, 1.25) * (0.75 + 0.5 * min(growth, 1))
        if belt > 0.05:
            kind = "tall grass" if choice < 0.45 else "tall straw" if choice < 0.75 else "shrub"
        else:
            kind = "low straw" if choice < 0.6 else "low leaves"
        shape = int(g.integers(SHAPES))
        look = {"kind": kind, "shape": shape}
        K.place(
            plant,
            look,
            (x, y, z),
            (math.cos(a), math.sin(a), 0),
            (0, 0, 1),
            size,
        )
        drawn.append((kind, shape))
    print("PLANTS", len(drawn))
    root = K.done()
    for kind, shape in set(drawn):
        _, meshes = LIBRARY[f"dunes_plant_kind={kind}_shape={shape}"]  # the key that Kit.done() gives a part
        for _, me in meshes:
            light(me, kind, shape)
    return root
