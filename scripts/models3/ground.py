"""Pad slab, kerbs, bollards, road, terrain, sea (Earth curvature)."""

import json
import math
import os

import numpy as np

from kit import Kit, V, unit

R_ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


BOLLARD_X = (-18.1, -16.2, -14.1, -12.1, -9.6, -6.6, -3.5, -0.5, 2.5, 5.6, 8.7, 11.0, 13.2, 15.3, 17.5)
BOLLARD_Y = (
    -59.9,
    -56.9,
    -53.8,
    -51.3,
    -49.8,
    -49.7,
    -49.7,
    -49.7,
    -49.5,
    -49.2,
    -49.1,
    -51.0,
    -53.9,
    -56.7,
    -59.0,
)

# where the kerbs really meet the walls of the storm basin (video frame 200): outline point -> measured point
MOVED = {(-36.3, -43): (-36.3, -35), (-24, -61): (-18.9, -61.4), (18, -58): (18.3, -60.5)}


def moved(x, y):
    return MOVED.get((round(float(x), 1), round(float(y), 1)), (x, y))


def build():
    K = Kit("GRP_site")
    up = V(0, 0, 1)
    pad = [
        (-113, 109),
        (-98.6, 49),
        (-80.5, 20),
        (-66.5, 4),
        (-53.5, -14),
        (-36.3, -43),
        (-24, -61),
        (-19, -56.2),
        (-12.5, -49),
        (-4, -46.6),
        (5.4, -47.2),
        (14.4, -52.2),
        (18, -58),
        (25.8, -50.5),
        (39, -35.8),
        (49, -20),
        (58.3, -12),
        (71.8, 6),
        (93, 44),
        (115, 76),
        (140, 88),
        (180, 98),
        (240, 110),
        (240, 196),
        (100, 178),
        (41, 167.5),
        (-24, 154),
        (-107, 108),
    ]
    # slab with the flame-trench cut-out (built as strips round the hole)
    c, s = math.cos(math.radians(-7.5)), math.sin(math.radians(-7.5))
    H = [(c * x - s * y, s * x + c * y) for x, y in ((-42.3, -7.6), (38.6, -7.6), (38.6, 6.6), (-42.3, 6.6))]
    import bmesh
    from mathutils import Vector
    from mathutils.geometry import delaunay_2d_cdt

    vs, _, fs, *_r = delaunay_2d_cdt(
        [Vector(p) for p in pad + H],
        [],
        [list(range(len(pad))), list(range(len(pad), len(pad) + 4))],
        1,
        1e-4,
    )
    orig = _r[-1]
    K.mat("pad").add(
        [(*moved(v.x, v.y), -0.02) for v in vs], [tuple(f) for f, o in zip(fs, orig) if 0 in o and 1 not in o]
    )
    for a, b in [
        (pad[i], pad[i + 1]) for i in (1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17, 18)
    ]:  # retaining kerb with precast joints
        a, b = V(*a, 0), V(*b, 0)
        a, b = V(*moved(*a[:2]), 0), V(*moved(*b[:2]), 0)
        L = np.linalg.norm(b - a)
        d = unit(b - a)
        K.mat("concL").beam(a - up * 0.75, b - up * 0.75, 0.6, 1.5)
        K.beam(a + up * 0.12, b + up * 0.12, 0.35, 0.3)
        o = V(d[1], -d[0], 0) * 0.31
        K.mat("concD")
        for t in np.arange(1.5, L, 3):
            K.beam(a + d * t + o - up * 1.5, a + d * t + o, 0.06)
    # ramp through the kerb, between the walls of the storm basin (apron.py) and down under its water
    lip = [
        (-18.9, -61.4),
        (-19, -56.2),
        (-12.5, -49),
        (-4, -46.6),
        (5.4, -47.2),
        (14.4, -52.2),
        (18.3, -60.5),
    ]
    bot = [(x, -68) for x in (-14.8, -11, -6, -0.3, 5, 10, 14.2)]
    K.mat("concL").add(
        [(*(V(*p) + (V(*q) - V(*p)) * t / 8), -0.02 - 0.16 * t) for t in range(9) for p, q in zip(lip, bot)],
        [(i, i + 7, i + 8, i + 1) for i in range(56) if i % 7 < 6],
    )
    # bollards along the lip, measured in video frame 200; two carry a small box
    for i, p in enumerate(zip(BOLLARD_X, BOLLARD_Y)):
        p = V(*p, 0)
        K.mat("concL").tube(p - up * 0.4, p + up * 1.25, 0.13, 10)  # the outer ones stand on the ramp
        if i in (5, 10):
            K.mat("dark").cbox(p + up * 1.25, (0.3, 0.3, 0.3))
    # road
    rd = [(-420, -95), (-230, 58), (-130, 118), (-20, 170), (95, 196), (260, 224), (420, 250), (900, 340)]
    K.mat("asphalt")
    for a, b in zip(rd, rd[1:]):
        a, b = V(*a, 0), V(*b, 0)
        d = unit(b - a)
        n = V(-d[1], d[0], 0)
        K.add(
            [a - n * 6 - up * 0.1, b - n * 6 - up * 0.1, b + n * 6 - up * 0.1, a + n * 6 - up * 0.1],
            [(0, 1, 2, 3)],
        )
    # terrain sheet and sea: coast from the satellite, moved to this frame
    co = np.array(json.load(open(R_ + "/work/sat/coast.json"))["pts"]) * 1.02727 - [-0.514, 10.992]
    co = co[np.argsort(co[:, 1])][::6]

    def drop(x, y):
        return -(x * x + y * y) / (2 * 6.371e6)

    far = [-60000, -25000, -9000, -4000] + list(np.linspace(-2500, 3500, 25)) + [5000, 10000, 25000, 60000]
    lo, hi = co[0], co[-1]
    sl = np.polyfit(co[:, 1], co[:, 0], 1)

    def xc(y):
        return np.interp(y, co[:, 1], co[:, 0]) if lo[1] <= y <= hi[1] else sl[0] * y + sl[1]

    ys = sorted(set(far) | set(co[:, 1].round(1)))
    L = []

    def sheet(m, off, z, x0, x1, n):
        v = []
        f = []
        W = n + 1
        for y in ys:
            b = xc(y)
            a0 = max(-60000, min(60000, b))
            for i in range(W):
                t = (i / n) ** 3
                x = a0 + off + (x1 - a0 - off) * t
                v.append((x, y, z + drop(x, y)))
        for j in range(len(ys) - 1):
            f += [(j * W + i, j * W + i + 1, (j + 1) * W + i + 1, (j + 1) * W + i) for i in range(n)]
        K.mat(m).add(v, f)

    sheet("sea", 0, -2.2, 0, 60000, 60)
    sheet("beach", -70, -1.75, 0, -60000, 1) if 0 else None
    v = []
    f = []
    for y in ys:
        b = max(-59000, min(59000, xc(y)))
        v += [(b + 12, y, -2.4 + drop(b, y)), (b - 70, y, -1.35 + drop(b, y))]
    f = [(2 * j, 2 * j + 2, 2 * j + 3, 2 * j + 1) for j in range(len(ys) - 1)]
    K.mat("beach").add(v, f)
    v = []
    f = []
    n = 50
    for y in ys:
        b = max(-59000, min(59000, xc(y))) - 70
        for i in range(n + 1):
            t = (i / n) ** 3
            x = b + (-60000 - b) * t
            v.append((x, y, -1.4 + drop(x, y)))
    f = [
        (j * (n + 1) + i, (j + 1) * (n + 1) + i, (j + 1) * (n + 1) + i + 1, j * (n + 1) + i + 1)
        for j in range(len(ys) - 1)
        for i in range(n)
    ]
    K.mat("soil").add(v, f)

    # standing water, silt fence, spoil berm, foam patch and north service lot (plan traced from f1/f150/f300)
    def blob(m, c, r, z, n=28, seed=0, sq=(1, 1), yaw=0):
        g = np.random.default_rng(seed)
        ph = g.random(4) * 6.28
        cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        P = []
        for i in range(n):
            a = 2 * math.pi * i / n
            q = r * (
                1
                + 0.22 * math.sin(2 * a + ph[0])
                + 0.14 * math.sin(3 * a + ph[1])
                + 0.08 * math.sin(5 * a + ph[2])
            )
            x, y = q * math.cos(a) * sq[0], q * math.sin(a) * sq[1]
            P.append((c[0] + x * cy - y * sy, c[1] + x * sy + y * cy, z))
        K.mat(m).add(P + [(*c, z)], [(i, (i + 1) % n, n) for i in range(n)])

    blob("water", (-104, 18), 30, -1.34, seed=1, sq=(0.8, 1.3), yaw=20)
    blob("water", (101, 27), 13, -1.34, seed=2, sq=(0.6, 1.6), yaw=-35)
    blob("water", (2, -128), 16, -1.34, seed=3, sq=(1.8, 0.5))
    blob("water", (-75, 250), 26, -1.34, seed=4, sq=(1.6, 0.7), yaw=20)
    blob("foam", (-22, -24), 9.5, 0.005, seed=5, sq=(0.8, 1.5), yaw=-25)
    F = [(1.6, -104), (13, -119), (25, -137), (37.5, -154), (47, -169), (60, -190)]
    K.mat("black")
    for a, b in zip(F, F[1:]):
        K.beam((*a, -1), (*b, -1), 0.05, 0.9)
        K.beam((*a, -1.4), (*a, 0.1), 0.09)
    K.mat("sand").add(
        [
            (26, -52, -1.3),
            (60, -14, -1.25),
            (130, 60, -1.25),
            (150, -20, -1.3),
            (90, -120, -1.3),
            (30, -112, -1.3),
            (52, -52, -0.5),
            (88, -8, -0.4),
            (108, -14, -0.4),
            (72, -74, -0.5),
        ],
        [
            (0, 1, 6),
            (1, 7, 6),
            (1, 2, 7),
            (2, 8, 7),
            (2, 3, 8),
            (3, 4, 8),
            (4, 9, 8),
            (4, 5, 9),
            (5, 0, 9),
            (0, 6, 9),
            (6, 7, 8, 9),
        ],
    )
    K.mat("pad").prism(
        [(-66, 206), (-55, 183), (-40, 178), (2, 190), (18, 206), (6, 232), (-54, 216)], -1.3, -0.03
    )
    root = K.done()
    # open the terrain sheet where the flame trench is dug
    o = next(c for c in root.children if c.name.startswith("site_soil"))
    bm = bmesh.new()
    bm.from_mesh(o.data)
    ax = Vector((c, s, 0))
    ay = Vector((-s, c, 0))
    for n, d in ((ax, -42.3), (ax, 38.6), (ay, -7.6), (ay, 6.6)):
        bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=n * d, plane_no=n)
    bmesh.ops.delete(
        bm,
        geom=[
            f
            for f in bm.faces
            if -42.3 < f.calc_center_median().dot(ax) < 38.6 and -7.6 < f.calc_center_median().dot(ay) < 6.6
        ],
        context="FACES",
    )
    bm.to_mesh(o.data)
    bm.free()
    return root
