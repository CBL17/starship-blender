"""Pad slab, kerbs, bollards, road, terrain, sea (Earth curvature).

The terrain is work/sat/terrain.npz, which scripts/make_terrain.py derives from public lidar and imagery."""

import math
import os

import bmesh
import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

from kit import COL, Kit, V, unit
from site_plan import FENCE, KERBED, LOT, PAD, ROAD

R_ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TERRAIN = {"sea", "beach", "sand", "soil", "scrub", "grass", "mud", "pond", "fill", "foam"}
# colours the kit does not have, read off the video next to the concrete slab
COL.update(
    mud=(0.17, 0.165, 0.16),  # dark wet tidal flat
    pond=(0.18, 0.27, 0.37),  # shallow water that mirrors the sky
    scrub=(0.33, 0.31, 0.22),  # brown-green marsh ridges and dune belt
    fill=(0.66, 0.61, 0.53),  # pale graded sand around the pad
)


def terrain(K, hole):
    """Land, water and sea as one sheet; `hole` (4 corners) is left open for the flame trench."""
    data = np.load(R_ + "/work/sat/terrain.npz")
    names = [str(c) for c in data["classes"]]
    v = np.cumsum(data["verts"], 0) * (0.1, 0.1, 0.01)  # east, north, height
    xy = v[:, :2] @ data["rotation"].T
    runs = np.cumsum(data["runs"])
    edges, sides = [], []  # class borders, and the class on the left and right of each piece
    i = 0
    for n, left, right in data["borders"].tolist():
        r = runs[i : i + n].tolist()
        i += n
        edges += zip(r, r[1:])
        sides += [(left, right)] * (n - 1)
    n = len(xy)
    P, out_edges, tris, from_vert, from_edge, _ = delaunay_2d_cdt(
        [Vector(p) for p in np.concatenate([xy, hole]).tolist()],
        edges + [(n + k, n + (k + 1) % 4) for k in range(4)],
        [],
        0,
        1e-3,
    )
    P = np.array([p[:] for p in P])
    tris = np.array(tris)
    a, b, c = P[tris].transpose(1, 0, 2)
    flip = np.cross(np.c_[b - a, a[:, 0] * 0], np.c_[c - a, a[:, 0] * 0])[:, 2] < 0
    tris[flip] = tris[flip][:, ::-1]

    # heights; corners that the triangulation added take the mean of their neighbours
    known = np.concatenate([v[:, 2], np.full(4, -1.4)])
    z = np.array([known[o[0]] if o else np.nan for o in from_vert])
    for k in np.nonzero(np.isnan(z))[0]:
        z[k] = np.nanmean(z[tris[(tris == k).any(1)]])
    z -= (P**2).sum(1) / (2 * 6.371e6)

    # a triangle beside a border knows its class; the others share it with their neighbours
    border = {tuple(sorted(e)): o[0] for e, o in zip(out_edges, from_edge) if o}
    group = list(range(len(tris)))

    def find(t):
        while group[t] != t:
            group[t] = group[group[t]]
            t = group[t]
        return t

    votes, seen = [], {}
    for t, (i, j, k) in enumerate(tris.tolist()):
        for e in ((i, j), (j, k), (k, i)):
            key = tuple(sorted(e))
            src = border.get(key)
            if src is None:
                if key in seen:
                    group[find(t)] = find(seen[key])
                seen[key] = t
            elif src < len(edges):
                p, q = edges[src]
                along = (P[e[1]] - P[e[0]]) @ (xy[q] - xy[p])
                votes.append((t, sides[src][0 if along > 0 else 1], abs(along) ** 0.5))
    tally = np.zeros((len(tris), len(names)))
    for t, cls, w in votes:
        tally[find(t), cls] += w
    cls = tally.argmax(1)[[find(t) for t in range(len(tris))]]

    # leave the trench open
    hx, hy = unit(V(*hole[1]) - V(*hole[0])), unit(V(*hole[3]) - V(*hole[0]))
    mid = P[tris].mean(1) - hole[0]
    inside = (mid @ hx > 0) & (mid @ hx < math.dist(hole[0], hole[1]))
    inside &= (mid @ hy > 0) & (mid @ hy < math.dist(hole[0], hole[3]))
    for m, name in enumerate(names):
        t = tris[(cls == m) & ~inside]
        used, idx = np.unique(t, return_inverse=True)
        K.mat(name).add(np.c_[P[used], z[used]], idx.reshape(-1, 3).tolist())


def build():
    K = Kit("GRP_site")
    up = V(0, 0, 1)
    # slab with the flame-trench cut-out (built as strips round the hole)
    c, s = math.cos(math.radians(-7.5)), math.sin(math.radians(-7.5))
    H = [(c * x - s * y, s * x + c * y) for x, y in ((-42.3, -7.6), (38.6, -7.6), (38.6, 6.6), (-42.3, 6.6))]
    vs, _, fs, *_r = delaunay_2d_cdt(
        [Vector(p) for p in PAD + H],
        [],
        [list(range(len(PAD))), list(range(len(PAD), len(PAD) + 4))],
        1,
        1e-4,
    )
    orig = _r[-1]
    K.mat("pad").add(
        [(v.x, v.y, -0.02) for v in vs], [tuple(f) for f, o in zip(fs, orig) if 0 in o and 1 not in o]
    )
    for a, b in [(PAD[i], PAD[i + 1]) for i in KERBED]:  # retaining kerb with precast joints
        a, b = V(*a, 0), V(*b, 0)
        L = np.linalg.norm(b - a)
        d = unit(b - a)
        K.mat("concL").beam(a - up * 0.75, b - up * 0.75, 0.6, 1.5)
        K.beam(a + up * 0.12, b + up * 0.12, 0.35, 0.3)
        o = V(d[1], -d[0], 0) * 0.31
        K.mat("concD")
        for t in np.arange(1.5, L, 3):
            K.beam(a + d * t + o - up * 1.5, a + d * t + o, 0.06)
    # drive-down ramp through the kerb, bollards along its lip, low front wall with utility boxes
    lip = [(-24, -61), (-19, -56.2), (-12.5, -49), (-4, -46.6), (5.4, -47.2), (14.4, -52.2), (18, -58)]
    bot = [(-24, -68), (-17, -68.5), (-10, -69), (-3, -69), (5, -69), (12, -68.5), (18, -68)]
    K.mat("concL").add(
        [(*p, -0.02) for p in lip] + [(*p, -1.3) for p in bot], [(i, i + 7, i + 8, i + 1) for i in range(6)]
    )
    for a, b in (((-24, -61.3), (-3, -70.5)), ((-3, -70.5), (18.5, -63))):
        K.mat("concL").beam((*a, -0.7), (*b, -0.7), 0.5, 1.4)
        K.mat("steelD").beam((a[0], a[1] - 0.35, -0.2), (b[0], b[1] - 0.35, -0.2), 0.16)
    for t in (0.62, 0.8, 0.97):
        K.mat("steelD").cbox((-24 + 21 * t, -61.6 - 9.2 * t, -0.2), (1.4, 0.8, 1.3))
    K.cbox((15.5, -64.6, 0), (1.6, 0.9, 1.6))
    L = [0]
    for a, b in zip(lip, lip[1:]):
        L.append(L[-1] + math.dist(a, b))
    for i in range(14):
        t = L[-1] * (i + 0.3) / 13.6
        j = max(k for k in range(6) if L[k] <= t)
        u = (t - L[j]) / (L[j + 1] - L[j])
        p = V(*lip[j], 0) * (1 - u) + V(*lip[j + 1], 0) * u
        K.mat("concL").tube(p, p + up * 1.25, 0.13, 10)
        K.mat("yellow").tube(p + up * 0.95, p + up * 1.1, 0.14, 10)
    # expansion joints
    K.mat("concD")
    for x in range(-60, 60, 15):
        K.beam((x, -15 - abs(x) * 0.02, 0), (x + 2, -34, 0), 0.06, 0.02)
    # road
    K.mat("asphalt")
    for a, b in zip(ROAD, ROAD[1:]):
        a, b = V(*a, 0), V(*b, 0)
        d = unit(b - a)
        n = V(-d[1], d[0], 0)
        K.add(
            [a - n * 6 - up * 0.1, b - n * 6 - up * 0.1, b + n * 6 - up * 0.1, a + n * 6 - up * 0.1],
            [(0, 1, 2, 3)],
        )
    terrain(K, H)

    # silt fence, spoil berm, foam patch and north service lot (plan traced from f1/f150/f300)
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

    blob("foam", (-22, -24), 9.5, 0.005, seed=5, sq=(0.8, 1.5), yaw=-25)
    K.mat("black")
    for a, b in zip(FENCE, FENCE[1:]):
        K.beam((*a, -1), (*b, -1), 0.05, 0.9)
        K.beam((*a, -1.4), (*a, 0.1), 0.09)
    K.mat("fill").add(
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
    K.mat("pad").prism(LOT, -1.3, -0.03)
    root = K.done()
    # open sheets have no inside, so make their normals point up
    for o in root.children:
        if o.data.materials[0].name in TERRAIN:
            bm = bmesh.new()
            bm.from_mesh(o.data)
            bmesh.ops.reverse_faces(bm, faces=[f for f in bm.faces if f.normal.z < 0])
            bm.to_mesh(o.data)
            bm.free()
    return root
