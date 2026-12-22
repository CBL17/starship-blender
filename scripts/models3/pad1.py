"""Ground of Pad 1: the raised yard, its concrete lots, the new flame trench and the blast wall behind it.

State of July to October 2026. The launch mount, the flame deflector, vehicles and stored parts are left out.
Measured from photos and satellite images: see the pull request that added this file.
Marked "guess" below = not measured. Build this after ground.py: it opens the terrain for the trench."""

import math

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

from kit import Kit, V, unit

YARD = 0.3  # ground level round the tower; public lidar puts it about 1.7 m above the tidal flat
FLAT = -1.7  # just below the terrain sheet
YAW = -12.0  # the trench and the tower are parallel

# top edge of the yard: x, y, width of the slope outside it
EDGE = [
    (175, -148, 5),
    (250, -117, 5),
    (322, -86, 5),
    (352, -163, 5),
    (430, -134, 5),
    (392, -82, 5),
    (372, -52, 6),
    (395, -41, 6),
    (420, -28, 6),
    (440, -20, 6),
    (470, -6, 6),
    (500, 8, 6),
    (534, 22, 6),
    (538, 30, 5),
    (518, 62, 4),
    (505, 86, 4),
    (487, 122, 4),
    (470, 160, 4),
    (464, 225, 4),
    (456, 260.3, 2),  # along the road, see site_plan.py
    (420, 252.7, 2),
    (260, 219, 2),
    (239, 214.6, 2),
    (239, 111, 2),  # joins the Pad 2 slab
    (182, 99.5, 2),
    (172, 86, 20),
    (168, 0, 20),
]
# surfaces other than graded sand
LOTS = {
    "pad": [
        # visitor building and its car park
        [
            (181, 36),
            (196, 36),
            (194, 23),
            (204, 21),
            (207, 26),
            (221, 18),
            (243, 22.5),
            (246, 34),
            (258, 38),
            (262, 62),
            (268, 86),
            (256, 92),
            (224, 81),
            (212, 66),
            (183, 53),
        ],
        [(398, 189), (403, 215), (424, 224), (452, 222), (456, 190), (443, 182), (424, 187), (408, 184)],
        [
            (378, 17),
            (384, 20),
            (437, 12),
            (441, 3),
            (436, -8),
            (420, -22),
            (401, -27),
            (398, -12),
            (383, -8),
        ],
        [(477, 40), (484, 48), (518, 56), (533, 30), (522, 19), (472, -4), (466, -5), (472, 20)],
    ],
    "tan": [  # compacted clay
        [(172, 80), (186, 81), (189, 62), (182, 55), (171, 57)],
        [(258, 20), (262, 32), (283, 34), (299, 30), (322, 12), (316, 5), (290, 1), (262, 2)],
        [(384, 50), (384, 98), (410, 100), (411, 70), (432, 60), (430, 50)],
    ],
}

# All of Pad 1 moved in one piece (tower1.py too), except where the yard meets the road and the Pad 2 slab.
# Its place beside the storage tanks of rackfield.py: the tower base in the public aerial of early 2026 and
# the trench in aerial photos of 7 and 13 December 2026, both measured from the tanks. They differ by 4 m;
# this is between them.
MOVE = (-6.5, 3.0)
EDGE[:19] = [(x + MOVE[0], y + MOVE[1], width) for x, y, width in EDGE[:19]]
LOTS = {m: [[(x + MOVE[0], y + MOVE[1]) for x, y in p] for p in polys] for m, polys in LOTS.items()}

# Trench frame: origin = south-west corner of the pit, x' across it to the east, y' along it to the north
TRENCH = (332.5, 43.3)
LENGTH, WIDTH = 91.5, 23.1  # between the sheet piles
FOOT_S, FOOT_N = 29.7, 57.9  # where the south and north ramps reach the floor
DEPTH = -9.0  # guess: same as the Pad 2 trench
WALLS = ((4.0, 6.6), (19.9, 22.4))  # the two concrete side walls
FOOTING = [(23.1, 20.6), (32.2, 34.4), (32.2, 55.8), (23.1, 70.4)]  # slab east of the trench
GRAVEL = [(33.5, 35), (33.5, 58.5), (42, 59), (44, 52), (54, 50), (54, 44), (42, 35)]
# timber mats, by corners
MATS = [
    [(24.7, 73.1), (24.7, 78.2), (29.9, 78.2), (29.9, 73.1)],
    [(29.7, 73.6), (29.7, 79.1), (37.4, 79.1), (37.4, 73.6)],
    [(26.9, 79.2), (26.9, 84.9), (37.0, 84.9), (37.0, 79.2)],
    [(31.8, 63.7), (29.0, 67.7), (36.8, 73.1), (39.6, 69.2)],
    [(30.5, 20.2), (30.5, 25.0), (38.1, 25.0), (38.1, 20.2)],
    [(-10.2, 52.2), (-10.2, 62.4), (-5.3, 62.4), (-5.3, 52.2)],
]


def smooth(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def height(x, y):
    """Yard surface: highest round the tower, level with the Pad 2 slab and the road at their edges."""
    west = smooth((x - 242) / 50)
    road = smooth((214.6 + (x - 239) * 0.2107 - y) / 30)
    south = 0.35 + 0.65 * smooth((y + 60) / 70)  # guess: the filled south half drains to the flat
    return -0.12 + (YARD + 0.12) * west * road * south


def to_world(points):
    c, s = math.cos(math.radians(YAW)), math.sin(math.radians(YAW))
    return [(TRENCH[0] + c * u - s * v, TRENCH[1] + s * u + c * v) for u, v in points]


def inside(p, poly):
    hit = False
    for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1]):
        if (y0 > p[1]) != (y1 > p[1]) and p[0] < x0 + (p[1] - y0) * (x1 - x0) / (y1 - y0):
            hit = not hit
    return hit


def pit():
    return to_world([(-0.3, -0.9), (WIDTH + 0.3, -0.9), (WIDTH + 0.3, LENGTH + 0.9), (-0.3, LENGTH + 0.9)])


def yard(K):
    """One sheet for the whole yard, so that no surface lies on top of another; then the slope round it."""
    outline = [(x, y) for x, y, _ in EDGE]
    hole = pit()
    areas = [(m, p) for m, polys in LOTS.items() for p in polys]
    areas += [("conc", to_world(FOOTING)), ("pad", to_world(GRAVEL))]
    points, edges = [], []
    for poly in [outline, hole] + [p for _, p in areas]:
        n = len(points)
        edges += [(n + i, n + (i + 1) % len(poly)) for i in range(len(poly))]
        points += poly
    points += [
        (x, y)
        for x in np.arange(175, 540, 12.0).tolist()
        for y in np.arange(-160, 250, 12.0).tolist()
        if inside((x, y), outline)
    ]
    out, _, tris, *_rest = delaunay_2d_cdt([Vector(p) for p in points], edges, [], 0, 1e-3)
    verts = [(p.x, p.y, height(p.x, p.y)) for p in out]
    faces = {}
    for t in tris:
        middle = sum((out[i] for i in t), Vector((0, 0))) / len(t)
        if not inside(middle, outline) or inside(middle, hole):
            continue
        name = next((m for m, p in reversed(areas) if inside(middle, p)), "sand")
        faces.setdefault(name, []).append(tuple(t))
    for name, tri in faces.items():
        used = sorted({i for t in tri for i in t})
        new = {i: k for k, i in enumerate(used)}
        K.mat(name).add([verts[i] for i in used], [tuple(new[i] for i in t) for t in tri])

    n = len(EDGE)
    toe = []
    for i, (x, y, width) in enumerate(EDGE):
        before, after = V(*outline[i - 1]), V(*outline[(i + 1) % n])
        a, b = unit(V(x, y) - before), unit(after - V(x, y))
        na, nb = V(a[1], -a[0]), V(b[1], -b[0])
        out_ = unit(na + nb)
        toe.append(V(x, y) + out_ * width / max(out_ @ na, 0.4))
    K.mat("sand").add(
        [(x, y, height(x, y)) for x, y in outline] + [(*p, FLAT) for p in toe],
        [(i, i + n, (i + 1) % n + n, (i + 1) % n) for i in range(n)],
    )
    # silt fence along the toe of the south-east slope
    K.mat("black")
    for a, b in zip(toe[6:13], toe[7:13]):
        K.beam((*a, FLAT + 0.6), (*b, FLAT + 0.6), 0.05, 0.9)


def sheet_piles(K, u, v0, v1, top, bottom, along=True):
    """Corrugated steel wall on the line x' = u (or y' = u when not `along`)."""
    pitch, deep = 1.22, 0.42  # pitch of one pair of piles
    line = []
    for k in range(math.ceil((v1 - v0) / pitch)):
        start = v0 + k * pitch
        for t, d in ((0, 0), (0.34, 0), (0.5, 1), (0.84, 1)):
            if start + t * pitch < v1:
                line.append((u + (d - 0.5) * deep, start + t * pitch))
    line.append((line[-1][0], v1))
    if not along:
        line = [(b, a) for a, b in line]
    K.mat("rust")
    for (x0, y0), (x1, y1) in zip(line, line[1:]):
        K.beam((x0, y0, (top + bottom) / 2), (x1, y1, (top + bottom) / 2), 0.05, top - bottom)


def trench(K):
    top = YARD
    lip = top - 0.3
    K.frame((*TRENCH, 0), YAW)
    # floor and ramps: one bent slab. The south ramp has its stainless surface (December 2026)
    bends = [(0, lip), (FOOT_S, DEPTH), (FOOT_N, DEPTH), (LENGTH, lip)]
    K.mat("concD").extr(
        bends + [(v, z - 0.8) for v, z in bends[::-1]],
        0,
        WIDTH,
        "x",
    )
    west, east = WALLS[0][1], WALLS[1][0]
    K.mat("steel")
    n = 12
    for i in range(n):
        a, b = (i + 0.02) / n, (i + 0.98) / n
        p = [(FOOT_S * t, lip + (DEPTH - lip) * t + 0.06) for t in (a, b)]
        q = [(west, *p[0]), (east, *p[0]), (east, *p[1]), (west, *p[1])]
        K.slab(q, 0.05)
    # concrete side walls, cast along the full length
    for u0, u1 in WALLS:
        wall = [(0, top), (LENGTH, top)] + [(v, z - 0.1) for v, z in bends[::-1]]
        K.mat("conc").extr(wall, u0, u1, "x")
        K.mat("concD")
        for v in np.arange(3.05, LENGTH, 3.05):  # joints between the wall sections
            K.box((u0 - 0.02, v - 0.04, top), (u1 + 0.02, v + 0.04, top + 0.02))
    sheet_piles(K, 0, -0.6, LENGTH + 0.6, top + 0.35, DEPTH - 1)
    sheet_piles(K, WIDTH, -0.6, LENGTH + 0.6, top + 0.35, DEPTH - 1)
    sheet_piles(K, 28.0, 11.0, 20.4, top + 0.3, top - 1)
    sheet_piles(K, 20.4, WIDTH, 28.0, top + 0.3, top - 1, along=False)
    K.mat("rust").ibeam((0.45, 9.8, top - 0.3), (0.45, 38.3, top - 0.3), 0.4, 0.5)  # waler
    for v0, v1 in ((-1.2, 0), (LENGTH, LENGTH + 1.2)):
        K.mat("concL").box((-0.3, v0, top - 1.8), (WIDTH + 0.3, v1, top + 0.03))
    # timber mats for the cranes: rows of beams
    K.mat("pipeB")
    for a, b, c, d in MATS:
        a, b, c, d = V(*a), V(*b), V(*c), V(*d)
        rows = max(1, round(np.linalg.norm(d - a) / 1.2))
        for i in range(rows):
            p, q = a + (d - a) * (i + 0.5) / rows, b + (c - b) * (i + 0.5) / rows
            K.beam((*p, top + 0.07), (*q, top + 0.07), 1.12, 0.2)
    K.frame()


def walls(K):
    K.frame((*MOVE, 0))
    # blast wall in front of the road entrance, and what is left of the old pad's kerb
    line = [(406, 176.5), (423.5, 180.5), (441, 165.5)]
    for a, b in zip(line, line[1:]):
        z = height(*a)
        K.mat("concL").beam((*a, z + 2.4), (*b, z + 2.4), 0.6, 5.0)
        length = math.dist(a, b)
        K.mat("concD")
        for t in np.arange(3, length, 3):
            p = V(*a) + (V(*b) - V(*a)) * t / length
            side = unit(V(*b) - V(*a)) * 0.05
            K.beam((*(p - side), z + 2.4), (*(p + side), z + 2.4), 0.63, 4.96)
    kerb = [(282, 34), (299, 31), (322, 15)]
    for a, b in zip(kerb, kerb[1:]):
        K.mat("concL").beam((*a, height(*a) + 0.2), (*b, height(*b) + 0.2), 0.5, 0.7)
    K.frame()


def open_terrain():
    """Remove the terrain sheet where the trench is dug, if ground.py has been built."""
    hole = pit()
    sides = [(V(*a), V(*b)) for a, b in zip(hole, hole[1:] + hole[:1])]
    low, high = np.min(hole, 0), np.max(hole, 0)
    for o in list(bpy.data.objects):
        if o.type != "MESH" or not o.parent or o.parent.name != "GRP_site":
            continue
        bm = bmesh.new()
        bm.from_mesh(o.data)

        def near(f):
            x, y = [v.co.x for v in f.verts], [v.co.y for v in f.verts]
            return max(x) > low[0] and min(x) < high[0] and max(y) > low[1] and min(y) < high[1]

        if any(near(f) for f in bm.faces):
            for a, b in sides:
                d = unit(b - a)
                faces = [f for f in bm.faces if near(f)]
                parts = {e for f in faces for e in f.edges} | {v for f in faces for v in f.verts}
                bmesh.ops.bisect_plane(
                    bm, geom=faces + list(parts), plane_co=(*a, 0), plane_no=(d[1], -d[0], 0)
                )
            gone = [f for f in bm.faces if near(f) and inside(f.calc_center_median(), hole)]
            bmesh.ops.delete(bm, geom=gone, context="FACES")
            bm.to_mesh(o.data)
        bm.free()


def build():
    K = Kit("GRP_pad1")
    yard(K)
    trench(K)
    walls(K)
    open_terrain()
    return K.done()
