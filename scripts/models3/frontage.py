"""Frontage of the Starfactory and the office: San Martin Boulevard, the side streets, the front lawn, the
promenade along the glass side and the verge down to Highway 4.

Plan: OpenStreetMap ((c) OpenStreetMap contributors, ODbL) for lawns, medians, footways, crossings and the
fence; kerb lines, planters, palms, trees, lamps and drains were read off the satellite image of 10
November 2025 (0.34 m, good to about 0.5 m). What each surface is comes from RGV Aerial Photography's
picture of 12 June 2026. Palm and tree heights: length of their shadows against the Starfactory's shadow.
Guesses: kerb, shrub, fence and lamp heights, the dip of the verge, the parking bays and everything west of
the office. Its south and east sides were a building site in both pictures and are drawn finished.

The ground is one sheet cut into its surfaces, so no layer lies on another. Street coordinates (s, u):
s runs west along the boulevard from the highway, u is the distance north of its south kerb."""

import math

import bpy
import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

from kit import COL, Kit, V, unit
from production_plan import COLOURS, FRONTAGE_CUT, GROUND, frontage_edge
from starfactory import EAST_SIDE
from village import BASE, TILE, tree, within

COL.update(COLOURS)
COL.update(
    {
        "frRoad": (0.60, 0.585, 0.565),
        "frAsphalt": (0.47, 0.46, 0.47),
        "frWalk": (0.73, 0.70, 0.65),
        "frKerb": (0.78, 0.76, 0.72),
        "frBed": (0.30, 0.26, 0.19),
        "frLawn": (0.34, 0.39, 0.22),
        "frVerge": (0.33, 0.36, 0.22),
        "frShingle": (0.70, 0.70, 0.69),
        "frShrub": (0.23, 0.30, 0.15),
        "frGrassy": (0.37, 0.36, 0.20),
        "frFrond": (0.24, 0.32, 0.16),
        "frTrunk": (0.38, 0.32, 0.25),
        "frScreen": (0.10, 0.105, 0.11),
    }
)
KERB = 0.15
ORIGIN = np.array([-1905.0, -1801.0])
ALONG = np.array([-350.0, -111.0]) / math.hypot(350, 111)
NORTH = np.array([ALONG[1], -ALONG[0]])
SKEW = 0.0128  # the kerbs turn this much from the line ORIGIN + s ALONG
HIGHWAY_Z = 0.45  # pavement of highway.py along the site

# Edge shared with the village, east to west
VILLAGE_EDGE = [
    (-1905.5, -1774.9),
    (-2102.7, -1835.5),
    (-2103.8, -1833.9),
    (-2097.0, -1746.0),
    (-2278.0, -1804.0),
    (-2262.1, -1895.5),
]
# OpenStreetMap outlines, as (s, distance along NORTH)
LAWN = [(95.6, -23.7), (85.1, -52.9), (63.1, -64.2), (33.7, -6.8), (57.8, -6.8), (70.0, -12.3)]
SHRUBS_WEST = [(95.6, -23.7), (96.6, -13.8), (101.7, -6.9), (81.2, -6.9), (76.6, -12.3), (70.0, -12.3)]
SHRUBS_SOUTH = [(84.5, -54.5), (78.2, -63.3), (65.6, -66.6), (73.5, -84.5)]
SHINGLE = [(81.2, -6.9), (80.0, -11.0), (76.6, -13.8), (70.0, -12.3), (57.8, -6.9)]
VERGE_CORNER = [(29.1, -0.6), (24.9, -1.3), (20.8, -3.2), (18.2, -5.9), (15.7, -10.0), (14.4, -14.8)]
VERGE_CORNER += [(14.3, -18.5), (15.4, -22.7)]
FENCE = [(101.7, -6.9), (57.8, -6.8), (33.7, -6.8), (63.1, -64.2), (63.7, -65.2), (73.5, -84.5)]
FENCE += [(72.7, -87.4), (123.9, -182.7), (134.1, -200.2), (152.2, -228.1), (290.8, -416.6)]
FENCE_END = -2281.0

# Strips along the boulevard: s from, s to
MEDIANS = [(29, 89.5), (118.5, 192), (222, 301), (308.5, 342)]
SOUTH_PLANTERS = [(33.5, 101), (129, 180), (204, 322)]
SOUTH_WALKS = [(31, 104.5), (122, 180.5), (204, 322)]
NORTH_PLANTERS = [(22, 85), (111, 137), (166, 194), (222, 246), (256, 300), (311, 345)]
NORTH_WALKS = [(19, 88.5), (108, 134), (165, 195)]
CROSSINGS = [  # ends of the centre lines, (s, u)
    ((21.5, 19.4), (31.5, 0.4)),
    ((88.0, 19.4), (99.5, 0.4)),
    ((110.5, 19.4), (121.0, 0.4)),
    ((195.0, 19.4), (195.0, 0.4)),
    ((220.0, 19.4), (220.0, 0.4)),
    ((361.5, 19.4), (361.5, -3.0)),
    ((89.5, 23.2), (107.0, 23.2)),
    ((196.0, 24.0), (214.0, 24.0)),
]
STOP_LINES = [(33.5, 12.2, 19.3), (85.5, 12.2, 19.3), (190.6, 12.2, 19.3), (347.0, 12.2, 19.3)]
STOP_LINES += [(123.8, 0.3, 6.9), (200.0, 0.3, 6.9), (225.0, 0.3, 6.9), (35.6, 0.3, 6.9)]
PALMS = [34.5, 45, 54, 63.5, 74.5, 84, 123, 136.5, 151, 172.5, 187.5]
PALMS += [228, 238, 247, 257, 267, 278, 288, 297, 316.5, 326, 336]
MEDIAN_TREES = [40, 50, 68, 79, 130, 145.5, 164, 180, 233, 252, 272.5, 292, 321]
SOUTH_TREES = [35.5, 48.5, 61.5, 74.5, 86.5, 98.5, 137, 149.5, 162.5, 175.5]
SOUTH_TREES += [212, 224, 236.5, 249, 261, 273, 285, 297, 309]
NORTH_TREES = [26, 38, 50, 62, 73, 84, 114, 126, 172, 184, 230, 242, 260, 272, 284, 296, 318, 330, 342]
LAMPS = [30.5, 58.5, 118.8, 156, 191, 224, 262, 300]
DRAINS = [(-1933.7, -1825.3), (-1920.8, -1855.3), (-1928.5, -1900.0), (-1935.8, -1944.2)]
DRAINS += [(-1943.3, -1988.5), (-1951.2, -2026.3), (-1959.0, -2062.3), (-1970.2, -2099.3)]
DOOR_PATHS = [-1957, -1985, -2010, -2045, -2065, -2091, -2111, -2146, -2173, -2202, -2229, -2258]


def osm(s, t):
    return ORIGIN + ALONG * s + NORTH * t


def street(s, u):
    return osm(s, u - SKEW * (s - 60))


def strip(s0, s1, u0, u1, round_ends=False):
    """Outline of a strip along the boulevard."""
    if not round_ends:
        return [street(*p) for p in ((s0, u0), (s1, u0), (s1, u1), (s0, u1))]
    r, c = (u1 - u0) / 2, (u0 + u1) / 2
    turn = np.linspace(-math.pi / 2, math.pi / 2, 7)
    east = [street(s0 + r - r * math.cos(a), c - r * math.sin(a)) for a in turn]
    return east + [street(s1 - r + r * math.cos(a), c + r * math.sin(a)) for a in turn]


def sideways(line, d):
    """An open line moved d metres to its right, with mitred corners. line: from south to north here."""
    p = np.array(line, float)
    n = np.array([unit(b - a) for a, b in zip(p, p[1:])]) @ np.array([[0, -1], [1, 0]])
    out = [p[0] + n[0] * d]
    for i in range(1, len(p) - 1):
        m = unit(n[i - 1] + n[i])
        out.append(p[i] + m * d / (m @ n[i]))
    return [*out, p[-1] + n[-1] * d]


def cut_south(line):
    """The part of a line from north to south that lies north of the end of the frontage."""
    out = []
    for a, b in zip(line, line[1:]):
        out.append(a)
        if b[1] < FENCE_END:
            t = (a[1] - FENCE_END) / (a[1] - b[1])
            return [*out, np.asarray(a) + (np.asarray(b) - a) * t]
    return [*out, line[-1]]


FENCE_LINE = cut_south([osm(*p) for p in FENCE])
HEDGE = FENCE_LINE[6:]  # the fence along the promenade, north to south; the hedge is on its right
FACADE = EAST_SIDE[1:-1]  # foot of the glass side, south to north


def between(near, far):
    """Band along the Starfactory's glass side, from `near` to `far` metres off the wall."""
    return sideways(FACADE, near) + sideways(FACADE, far)[::-1]


def outline():
    """The sheet: down the highway, back through the inside of the buildings, along the village."""
    return frontage_edge() + FRONTAGE_CUT + VILLAGE_EDGE[::-1]


def covers():
    """(material, height above the road, outline); later ones win."""
    gravel = np.array(frontage_edge()[2:])  # paved edge of the highway, from the corner of the verge south
    shoulder = [tuple(p) for p in sideways(gravel, 2.6)]
    corner = [osm(*p) for p in VERGE_CORNER]
    south = [p for p in shoulder if p[1] < corner[-1][1] - 2]
    out = [
        # east and south of the office: footway, then beds against the walls
        ("frWalk", KERB, [street(222, 21.8), street(349, 21.8), osm(349, 101), osm(178, 101), osm(212, 27)]),
        ("frAsphalt", 0, [*VILLAGE_EDGE[3:5], osm(351, 101), osm(345.5, 103.5), osm(181, 105.5)]),
        ("frBed", KERB, [osm(224, 23.6), osm(249, 23.5), osm(249, 27), osm(224, 27)]),
        ("frBed", KERB, [osm(253, 23.5), osm(303, 23), osm(303, 27), osm(253, 27)]),
        ("frBed", KERB, [osm(307, 23), osm(343, 22.6), osm(343, 27), osm(307, 27)]),
        # driveways into the office's garage
        ("frRoad", 0, strip(247.5, 254.5, 19, 27.5)),
        ("frRoad", 0, strip(301.5, 308.5, 19, 28.5)),
        ("paving", 0, [osm(367, 19), osm(372, -8), osm(408, -8), osm(371, 20)]),
        ("gravel", 0, [tuple(p) for p in gravel] + shoulder[::-1]),
        ("frVerge", 0, [*corner, *south, *FENCE_LINE[::-1][: len(FENCE_LINE) - 2]]),
        ("frWalk", KERB, [osm(*p) for p in FENCE[:3]] + [*FENCE_LINE[3:]] + sideways(FACADE, -1)),
        # the wall of the hall that faces the corner stands on this piece
        ("frWalk", KERB, [osm(101.7, -6.9), osm(73, -84), osm(90, -84), osm(126, -19), osm(110.5, -6.9)]),
        ("frBed", KERB, between(0, 1.5)),
        ("frLawn", KERB, between(1.5, 3.2)),
        ("frBed", KERB, sideways(HEDGE, 0.15) + sideways(HEDGE, 2.0)[::-1]),
    ]
    out += [("frLawn", KERB, inset(LAWN, 0.9)), ("frBed", KERB, inset(SHRUBS_WEST, 0.5))]
    out += [("frShingle", KERB, inset(SHINGLE, 0.5)), ("frBed", KERB, [osm(*p) for p in SHRUBS_SOUTH])]
    # drop-off loop south of the boulevard
    out += [("frBed", KERB, strip(131, 178, -8.6, -6.6))]
    out += [("frLawn", KERB, [osm(124, -10.5), osm(130, -10.0), osm(130.5, -14.5), osm(128.5, -14.5)])]
    out += [("frLawn", KERB, [osm(177, -10), osm(180.5, -10.5), osm(180, -15), osm(177, -15)])]
    out += [("frWalk", KERB, strip(a, b, -6.6, 0)) for a, b in SOUTH_WALKS]
    out += [("frBed", KERB, strip(a, b, -2.7, -0.25)) for a, b in SOUTH_PLANTERS]
    out += [("frWalk", KERB, strip(a, b, 19.6, 25.0)) for a, b in NORTH_WALKS]
    out += [("frWalk", KERB, strip(134, 165, 22.4, 26.0))]  # behind the bus bay
    out += [("frWalk", KERB, strip(a - 1, b + 1, 19.6, 21.9)) for a, b in NORTH_PLANTERS[3:]]
    out += [("frBed", KERB, strip(a, b, 19.85, 21.5)) for a, b in NORTH_PLANTERS]
    out += [("frBed", KERB, strip(a, b, 7.2, 11.8, True)) for a, b in MEDIANS]
    return out


def inset(points, d):
    """An outline of street coordinates pulled in by d metres; works for either direction."""
    p = np.array([osm(*q) for q in points])
    n = len(p)
    area = sum(p[i][0] * p[(i + 1) % n][1] - p[(i + 1) % n][0] * p[i][1] for i in range(n))
    out = []
    for i in range(n):
        a, b = unit(p[i] - p[i - 1]), unit(p[(i + 1) % n] - p[i])
        na, nb = (np.array([-v[1], v[0]]) * np.sign(area) for v in (a, b))
        m = unit(na + nb)
        out.append(p[i] + m * min(d / max(m @ na, 0.35), 2 * d))
    return out


def to_line(p, line):
    """Distance of points from a polyline."""
    best = np.full(len(p), 1e9)
    for a, b in zip(np.array(line)[:-1], np.array(line)[1:]):
        t = np.clip(((p - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
        best = np.minimum(best, np.hypot(*(p - a - t[:, None] * (b - a)).T))
    return best


def road_level(p):
    """Level of the road surface: GROUND, eased to the highway and to the village where they meet."""
    p = np.atleast_2d(np.asarray(p, float))
    near = 1 - np.clip(to_line(p, frontage_edge()) / 15, 0, 1)
    home = 1 - np.clip(to_line(p, VILLAGE_EDGE) / 8, 0, 1)
    home *= 1 - near
    return GROUND + near * (HIGHWAY_Z - GROUND) + home * (BASE - GROUND)


class Sheet:
    """The ground, cut into triangles that each belong to one cover."""

    def __init__(s):
        rim = [tuple(p) for p in outline()]
        s.covers = covers()
        points, edges = [], []
        for ring in [rim] + [r for _, _, r in s.covers]:
            n = len(points)
            edges += [(n + i, n + (i + 1) % len(ring)) for i in range(len(ring))]
            points += [tuple(p) for p in ring]
        low, high = np.min(rim, 0), np.max(rim, 0)
        g = np.stack(np.meshgrid(np.arange(low[0], high[0], 6), np.arange(low[1], high[1], 6)), -1)
        g = g.reshape(-1, 2) + 0.37
        points += [tuple(p) for p in g[within(g, [rim])]]
        out, _, tris, *_rest = delaunay_2d_cdt([Vector(p) for p in points], edges, [], 0, 1e-3)
        s.xy, s.rim = np.array([p[:] for p in out]), rim
        tris = np.array(tris)
        s.tris = tris[within(s.xy[tris].mean(1), [rim])]
        s.kind = s.which(s.xy[s.tris].mean(1))
        s.z = road_level(s.xy)
        # the verge is a shallow swale between the shoulder and the fence
        depth = np.minimum(to_line(s.xy, frontage_edge()) - 2.6, to_line(s.xy, FENCE_LINE) - 0.5)
        verge = {i for i, (m, _, _) in enumerate(s.covers) if m == "frVerge"}
        inside = np.zeros(len(s.xy), bool)
        inside[s.tris[[k in verge for k in s.kind]]] = True
        inside[s.tris[[k not in verge for k in s.kind]]] = False
        s.z[inside] -= 0.4 * np.clip(depth[inside] / 7, 0, 1) ** 1.5

    def which(s, p):
        """Number of the cover at each point, -1 on the road."""
        kind = np.full(len(p), -1)
        for i, (_, _, ring) in enumerate(s.covers):
            kind[within(p, [[tuple(q) for q in ring]])] = i
        return kind

    def material(s, k):
        return s.covers[k][0] if k >= 0 else "frRoad"

    def rise(s, k):
        return s.covers[k][1] if k >= 0 else 0.0

    def top(s, x, y):
        """Height of the ground at a point outside the verge."""
        return float(road_level((x, y))[0]) + s.rise(int(s.which(np.array([[x, y]]))[0]))

    def draw(s, ground, K):
        """The surfaces go into one kit, the kerb stones into the other."""
        names = np.array([s.material(k) for k in s.kind])
        rises = np.array([s.rise(k) for k in s.kind])
        for m in sorted(set(names)):
            for h in sorted(set(rises[names == m])):
                used, index = np.unique(s.tris[(names == m) & (rises == h)], return_inverse=True)
                ground.mat(m).add(np.c_[s.xy[used], s.z[used] + h], index.reshape(-1, 3).tolist())
        # kerb stones wherever the level changes
        sides = {}
        for t, tri in enumerate(s.tris):
            for a, b in zip(tri, np.roll(tri, -1)):
                sides.setdefault((min(a, b), max(a, b)), []).append(t)
        K.mat("frKerb")
        for (a, b), t in sides.items():
            if len(t) == 2 and rises[t[0]] == rises[t[1]] or len(t) == 1 and not rises[t[0]]:
                continue
            high = t[int(np.argmax(rises[t]))]
            p, q = V(*s.xy[a], s.z[a] + rises[high]), V(*s.xy[b], s.z[b] + rises[high])
            middle = V(*s.xy[s.tris[high]].mean(0), 0)
            side = unit(V(-(q - p)[1], (q - p)[0], 0))
            side = side if side @ (middle - V(p[0], p[1], 0)) > 0 else -side
            down = V(0, 0, -0.16)
            K.beam(p + side * 0.08 + down, q + side * 0.08 + down, 0.18, 0.38)


def markings(K, sheet):
    """Crossings and stop lines, painted on the road only."""
    K.mat("white")

    def paint(a, b, width):
        a, b = np.asarray(a), np.asarray(b)
        across = unit(np.array([-(b - a)[1], (b - a)[0]])) * (width / 2 + 0.1)
        corners = np.array([a - across, a + across, b - across, b + across, (a + b) / 2])
        if (sheet.which(corners) >= 0).any():
            return
        p, q = V(*a, road_level(a)[0] + 0.02), V(*b, road_level(b)[0] + 0.02)
        K.beam(p, q, width, 0.03)

    for a, b in CROSSINGS:
        a, b = street(*a), street(*b)
        length = np.linalg.norm(b - a)
        walk = (b - a) / length
        # bars lie along the traffic, also where people cross at a slant
        traffic = ALONG if abs(walk @ NORTH) > 0.6 else NORTH
        for t in np.arange(0.8, length - 0.4, 1.45 / abs(np.cross(walk, traffic))):
            paint(a + walk * t - traffic * 1.4, a + walk * t + traffic * 1.4, 0.6)
    for s, u0, u1 in STOP_LINES:
        paint(street(s, u0), street(s, u1), 0.45)
    for s in np.arange(134, 176, 2.8):  # parking bays at the drop-off, a guess
        paint(osm(s, -11.4), osm(s, -16.2), 0.12)
    for i in range(6):  # hatched corner towards the highway
        paint(osm(10.5 + 1.5 * i, 1.5 - 1.2 * i), osm(7.0 + 1.2 * i, -3.0 - 1.7 * i), 0.14)


def palm(K, x, y, z, g):
    """Median palm: ringed trunk and arching fronds. Crown 6.5 m above the ground (length of its shadow)."""
    h = 5.7 + 0.6 * g.random()
    lean = V(*g.uniform(-0.25, 0.25, 2), 0)
    foot, top = V(x, y, z - 0.2), V(x, y, z + h) + lean
    K.mat("frTrunk").tube(foot, foot + (top - foot) * 0.12, 0.30, 8, 0.21, cap=False)
    K.tube(foot + (top - foot) * 0.12, top, 0.21, 8, 0.17, cap=False)
    K.tube(top - V(0, 0, 0.7), top + V(0, 0, 0.1), 0.19, 8, 0.32)  # old leaf bases
    K.mat("frFrond")
    n = 26
    for i in range(n):
        turn = 2 * math.pi * (i + 0.5 * g.random()) / n
        pitch = (1.05, 0.55, 0.1)[i % 3] + g.uniform(-0.1, 0.1)
        out, side = V(math.cos(turn), math.sin(turn), 0), V(-math.sin(turn), math.cos(turn), 0)
        length = 2.5 * g.uniform(0.9, 1.1)
        rib, p = [top.copy()], top.copy()
        for _ in range(4):
            p = p + (out * math.cos(pitch) + V(0, 0, math.sin(pitch))) * length / 4
            rib.append(p)
            pitch -= 0.45
        verts, faces = [], []
        for q, w in zip(rib, (0.06, 0.24, 0.30, 0.22, 0.02)):  # leaflets hang from both sides of the rib
            verts += [q - side * w - V(0, 0, 0.55 * w), q, q + side * w - V(0, 0, 0.55 * w)]
        for j in range(4):
            a = 3 * j
            faces += [(a, a + 1, a + 4, a + 3), (a + 1, a + 2, a + 5, a + 4)]
        K.add(verts, faces)


def leaves(K, centre, size, n, g, long=0.22):
    """Leaf sprays that stand out from an ellipsoid, so that a bush does not end in a smooth line."""
    verts = []
    for _ in range(n):
        d = g.normal(size=3)
        d[2] = abs(d[2]) if g.random() < 0.8 else d[2]
        d = unit(d)
        p = centre + size * d * g.uniform(0.75, 1.0)
        across = unit(np.cross(d, g.normal(size=3))) * long * g.uniform(0.35, 0.6)
        verts += [p - across, p + across, p + (d + g.normal(size=3) * 0.35) * long * g.uniform(0.5, 1.0)]
    K.add(verts, [(i, i + 1, i + 2) for i in range(0, 3 * n, 3)])


def bush(K, x, y, z, r, h, g):
    """Low shrub: a rough dome with leaf sprays."""
    n, turn = 6, g.random() * 6.3
    verts = []
    for ring, (w, up) in enumerate(((0.8, 0.0), (0.9, 0.45), (0.55, 0.8))):
        for k in range(n):
            a = turn + 2 * math.pi * (k + 0.5 * ring) / n
            s = r * w * g.uniform(0.8, 1.2)
            top = z - 0.05 + h * up * g.uniform(0.85, 1.15)
            verts.append((x + s * math.cos(a), y + s * math.sin(a), top))
    verts.append((x, y, z + h * 0.92))
    faces = [(j + k, j + (k + 1) % n, j + n + (k + 1) % n, j + n + k) for j in (0, n) for k in range(n)]
    K.add(verts, faces + [(2 * n + k, 2 * n + (k + 1) % n, 3 * n) for k in range(n)])
    leaves(K, V(x, y, z), V(r, r, h), 26, g, 0.18)


def tuft(K, x, y, z, r, h, g):
    """Ornamental grass: blades that rise and arch outwards."""
    verts, faces = [], []
    for k in range(18):
        a = 2 * math.pi * (k + g.random()) / 18
        out, side = V(math.cos(a), math.sin(a), 0), V(-math.sin(a), math.cos(a), 0)
        reach, up = r * g.uniform(0.35, 1.25), h * g.uniform(0.9, 1.4)
        foot = V(x, y, z) + out * r * 0.12
        bend = foot + out * reach * 0.45 + V(0, 0, up)
        tip = foot + out * reach + V(0, 0, up * g.uniform(0.55, 0.95))
        i = len(verts)
        verts += [foot - side * 0.07, foot + side * 0.07, bend + side * 0.06, bend - side * 0.06, tip]
        faces += [(i, i + 1, i + 2, i + 3), (i + 3, i + 2, i + 4)]
    K.add(verts, faces)


def clump(K, x, y, z, r, h, g, kind):
    (tuft if kind == "frGrassy" else bush)(K.mat(kind), x, y, z, r, h, g)


def planting(K, sheet, g):
    def row(a, b, pitch, r, h, mats=("frShrub", "frShrub", "frGrassy")):
        a, b = np.asarray(a), np.asarray(b)
        length = np.linalg.norm(b - a)
        for t in np.arange(pitch / 2, length, pitch):
            x, y = a + (b - a) * t / length + g.uniform(-0.15, 0.15, 2)
            kind = mats[g.integers(len(mats))]
            r1, h1 = r * g.uniform(0.85, 1.15), h * g.uniform(0.75, 1.25)
            clump(K, x, y, sheet.top(x, y), r1, h1, g, kind)

    for a, b in MEDIANS:
        for u, trim in ((8.2, 1.6), (9.5, 0.9), (10.8, 1.6)):
            row(street(a + trim, u), street(b - trim, u), 1.35, 0.72, 0.65)
    for a, b in SOUTH_PLANTERS:
        for u in (-0.95, -2.0):
            row(street(a + 0.6, u), street(b - 0.6, u), 1.3, 0.62, 0.6)
    for a, b in NORTH_PLANTERS:
        row(street(a + 0.6, 20.7), street(b - 0.6, 20.7), 1.2, 0.66, 0.6)
    row(street(131.6, -7.6), street(177.4, -7.6), 1.2, 0.75, 0.9, ("frShrub",))
    for a, b in ((224.7, 248.3), (253.7, 302.3), (307.7, 342.3)):
        row(osm(a, 24.4), osm(b, 23.6), 1.4, 0.72, 0.8)
    for line, pitch, h in ((sideways(HEDGE, 1.05), 1.15, 1.1), (sideways(FACADE, 0.75), 1.5, 0.6)):
        for a, b in zip(line, line[1:]):
            row(a, b, pitch, 0.7, h, ("frShrub",))
    for area in (SHRUBS_WEST, SHRUBS_SOUTH):
        ring = [osm(*p) for p in area]
        low, high = np.min(ring, 0), np.max(ring, 0)
        for x in np.arange(low[0], high[0], 1.7):
            for y in np.arange(low[1], high[1], 1.7):
                p = np.array([[x, y]]) + g.uniform(-0.5, 0.5, 2)
                if sheet.material(int(sheet.which(p)[0])) == "frBed":
                    kind = ("frShrub", "frGrassy")[g.integers(2)]
                    clump(K, *p[0], sheet.top(*p[0]), g.uniform(0.6, 1.0), g.uniform(0.5, 1.0), g, kind)

    def small_tree(x, y, height):
        r, height, z = 0.95 * g.uniform(0.85, 1.15), height * g.uniform(0.9, 1.1), sheet.top(x, y)
        tree(K, x, y, z, r, height, g)
        leaves(K, V(x, y, z + height * 0.6), V(r * 0.95, r * 0.95, height * 0.38), 130, g, 0.2)

    for s in PALMS:
        x, y = street(s, 9.5)
        palm(K, x, y, sheet.top(x, y), g)
    for places, u in ((MEDIAN_TREES, 9.5), (SOUTH_TREES, -1.5), (NORTH_TREES, 20.7)):
        for s in places:
            small_tree(*street(s, u), 3.0)
    for x, y in (osm(112, -9.5), osm(108.5, -18), osm(103, -27)):  # at the corner of the glass wall
        palm(K, x, y, sheet.top(x, y), g)
    line = np.array(sideways(HEDGE, 1.05))  # pairs of young trees in the hedge, every 15.5 m
    for y in np.arange(-1927, FENCE_END + 6, -15.5):
        for v in (y, y - 5):
            small_tree(float(np.interp(-v, -line[:, 1], line[:, 0])), v, 3.2)


def furniture(K, sheet):
    """Fences, lamps, drains and the footbridges from the promenade to the doors."""

    def screen(line, height):
        for a, b in zip(line, line[1:]):
            a, b = V(*a, sheet.top(*a)), V(*b, sheet.top(*b))
            up = V(0, 0, height)
            K.mat("frScreen").beam(a + up * 0.52, b + up * 0.52, 0.05, height * 0.92)
            for t in np.linspace(0, 1, max(2, round(np.linalg.norm(b - a) / 3) + 1)):
                p = a + (b - a) * t
                K.beam(p - V(0, 0, 0.3), p + up * 1.03, 0.09)

    screen(FENCE_LINE, 1.8)
    screen([street(s, -6.9) for s in (204, 263, 322, 360)], 2.2)
    for s in LAMPS:
        x, y = street(s, 9.5)
        z = sheet.top(x, y)
        K.mat("frWalk").tube((x, y, z - 0.2), (x, y, z + 0.5), 0.28, 10)
        K.mat("frScreen").tube((x, y, z + 0.5), (x, y, z + 7.5), 0.09, 8, 0.06)
        for side in (-1, 1):
            tip = V(x, y, z + 7.5) + V(*NORTH, 0) * side * 1.7
            K.beam((x, y, z + 7.4), tip, 0.08)
            K.beam(tip - V(*NORTH, 0) * side * 0.4, tip + V(*NORTH, 0) * side * 0.4, 0.3, 0.09)
    for x, y in DRAINS:
        z = float(road_level((x, y))[0]) - 0.02
        K.frame((x, y, z), 80)
        K.mat("frWalk").box((-1.25, -1.25, -0.6), (1.25, 1.25, 0.05))
        K.mat("frScreen").box((-0.5, -0.5, 0.0), (0.5, 0.5, 0.09))
    K.frame()
    line = np.array(FACADE)
    for y in DOOR_PATHS:  # slabs over the planted strip
        x = float(np.interp(y, line[:, 1], line[:, 0]))
        k = int(np.clip(np.searchsorted(line[:, 1], y), 1, len(line) - 1))
        d = unit(line[k] - line[k - 1])
        out = V(d[1], -d[0], 0)
        p = V(x, y, GROUND + KERB)
        K.mat("frWalk").beam(p, p + out * 3.3, 1.8, 0.2)


def tiles(name, K, ground=False):
    """Finish a kit in tiles: the web export only packs meshes under 300 m wide. ground: all faces look up."""
    parts = {}
    for m, (v, f, tone) in K.d.items():
        v, tone = np.array(v).reshape(-1, 3), np.array(tone)
        groups = {}
        for q in f:
            groups.setdefault(tuple((v[q[0], :2] // TILE).astype(int)), []).append(q)
        for key, faces in groups.items():
            used, index = np.unique(np.concatenate(faces), return_inverse=True)
            ends = np.cumsum([len(q) for q in faces])[:-1]
            part = parts.setdefault(key, Kit(f"{name}{key[0]}{key[1]}"))
            part.mat(m).add(v[used], [q.tolist() for q in np.split(index, ends)], tone[used].tolist())
    objects = []
    for part in parts.values():
        group = part.done()
        objects += group.children
        bpy.data.objects.remove(group)
    for o in objects if ground else ():
        # Kit.done() cannot tell up from down on loose flat pieces
        for p in o.data.polygons:
            if p.normal.z < 0:
                p.flip()
        o.data.update()
    return objects


def build():
    g = np.random.default_rng(31)
    sheet = Sheet()
    ground, K = Kit("ground"), Kit("rest")
    sheet.draw(ground, K)
    markings(K, sheet)
    planting(K, sheet, g)
    furniture(K, sheet)
    objects = tiles("GRP_frontage_ground", ground, True) + tiles("GRP_frontage", K)
    root = Kit("GRP_frontage").done()
    for o in objects:
        o.parent = root
    return root
