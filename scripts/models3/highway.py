"""Highway 4 (Boca Chica Boulevard) from the pad to the production site and 1.8 km beyond.

Route: OpenStreetMap. Heights: public lidar. Pavement 12 m wide, 10 m where it meets the road at the pad,
15 m with a turning lane along the production site (satellite). Lane widths and the gravel shoulders are
estimates."""

import math

import numpy as np
from mathutils.bvhtree import BVHTree

import ground
from kit import COL, Kit
from production_plan import COLOURS, FRONTAGE, highway, offset

COL.update(COLOURS)
LIFT = 0.12  # pavement above the lidar surface, so that it clears the site's paving
CLEAR = 0.2  # and above the simplified terrain, which can lie higher than the lidar under the road
SHOULDER = 2.5
BANK = 6.0


def half_width(x, y):
    """Half the pavement: narrower at the pad, wider along the production site, with tapers."""
    if x > -1700:
        return 6.0 - min(max((x + 290) / 145, 0), 1)
    t = min((-1760 + 60 - y) / 60, (y + 2560 + 60) / 60)
    return 6.0 + 1.5 * min(max(t, 0), 1)


def land():
    """Function that gives the height of the terrain of ground.py at a point."""
    sheet = Kit("land")
    ground.terrain(sheet, [(0, 0), (1, 0), (1, 1), (0, 1)])
    verts, faces = [], []
    for v, f, _ in sheet.d.values():
        n = len(verts)
        verts += v
        faces += [tuple(i + n for i in q) for q in f]
    tree = BVHTree.FromPolygons(verts, faces)
    return lambda x, y: tree.ray_cast((x, y, 500), (0, 0, -1))[0].z


def clear_of(height, line, z, reach):
    """Raise z where needed, so that pavement and shoulders stay above the terrain between the points too."""
    lift = np.zeros(len(line))
    sides = [np.array(offset(line, reach * t)) for t in np.linspace(-1, 1, 7)]
    for i in range(len(line) - 1):
        for t in np.linspace(0, 1, 13):
            top = max(height(*(p[i] * (1 - t) + p[i + 1] * t)) for p in sides)
            need = top + CLEAR - (z[i] * (1 - t) + z[i + 1] * t)
            lift[i : i + 2] = np.maximum(lift[i : i + 2], need)
    return z + lift


def ribbon(K, line, a, b, za, zb, part=None):
    """Strip between two sideways offsets; za and zb are heights per point. part: first and last point."""
    left, right = offset(line, a), offset(line, b)
    n = len(line)
    K.add(
        [(*p, z) for p, z in zip(left, za)] + [(*p, z) for p, z in zip(right, zb)],
        [(i, i + n, i + n + 1, i + 1) for i in range(*(part or (0, n - 1)))],
    )


def at(line, z, y):
    """Point of the centre line at a given y (it always falls towards the west)."""
    p = np.array(line)[::-1]
    return [float(np.interp(y, p[:, 1], v)) for v in (p[:, 0], p[:, 1], z[::-1])]


def dashes(K, line, z, side, on=3.05, gap=9.15, width=0.14):
    """Broken lane line. side: offset per point."""
    p = np.array(offset(line, side))
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    for t in np.arange(0, s[-1] - on, on + gap):
        ends = [[np.interp(u, s, v) for v in (p[:, 0], p[:, 1], z)] for u in (t, t + on)]
        d = np.array(ends[1][:2]) - ends[0][:2]
        n = np.array([-d[1], d[0]]) / np.hypot(*d) * width / 2
        K.add(
            [(*(np.array(e[:2]) + k * n), e[2]) for e, k in zip((*ends, *ends[::-1]), (-1, -1, 1, 1))],
            [(0, 1, 2, 3)],
        )


def build():
    K = Kit("GRP_highway")
    line = highway()
    z = np.array([p[2] for p in line]) + LIFT
    h = np.array([half_width(p[0], p[1]) for p in line])
    height = land()
    z = clear_of(height, line, z, h + SHOULDER)
    # the pavement is paler here than in the stretch traced from the video: blend over the first 600 m
    travelled = np.r_[0, np.cumsum([math.dist(a[:2], b[:2]) for a, b in zip(line, line[1:])])]
    steps = 8
    for i in range(steps + 1):
        name = "asphalt" if i == 0 else "road" if i == steps else f"road{i}"
        COL[name] = tuple(a + (b - a) * i / steps for a, b in zip(COL["asphalt"], COLOURS["road"]))
        lo = np.searchsorted(travelled, i * 600 / steps)
        hi = np.searchsorted(travelled, (i + 1) * 600 / steps) if i < steps else len(line) - 1
        K.mat(name)
        ribbon(K, line, h, -h, z, z, (lo, hi))
    # shoulders and banks; along the Starfactory frontage.py draws the ground up to the pavement
    track = [(p[0], p[1], top) for p, top in zip(line, z)]
    first, last = (next(i for i, p in enumerate(line) if p[0] < -1880 and p[1] < y) for y in FRONTAGE)
    ends = [np.array(at(line, z, y)) for y in FRONTAGE]
    for side, part in ((1, track), (-1, [*track[:first], ends[0]]), (-1, [ends[1], *track[last:]])):
        pz = np.array([p[2] for p in part])
        ph = np.array([half_width(p[0], p[1]) for p in part])
        K.mat("gravel")
        ribbon(K, part, side * ph, side * (ph + SHOULDER), pz, pz - 0.06)
        K.mat("verge")
        toe = offset(part, side * (ph + SHOULDER + BANK))
        ribbon(
            K,
            part,
            side * (ph + SHOULDER),
            side * (ph + SHOULDER + BANK),
            pz - 0.06,
            np.array([height(*p) - 0.2 for p in toe]),
        )
    K.mat("white")
    for side, part in ((1, (0, len(line) - 1)), (-1, (0, first)), (-1, (first + 1, len(line) - 1))):
        # the line at the edge stops at the mouth of San Martin Boulevard
        ribbon(K, line, side * (h - 1.9), side * (h - 2.05), z + 0.03, z + 0.03, part)
    # centre: a double yellow line that opens round the turning lane
    turning = np.maximum(h - 6.0, 0) / 1.5 * 1.85
    K.mat("yellow")
    for side in (1, -1):
        ribbon(K, line, side * (turning + 0.1), side * (turning + 0.25), z + 0.03, z + 0.03)
    wide = [i for i, t in enumerate(turning) if t > 1.8]
    part = slice(wide[0], wide[-1] + 1)
    for side in (1, -1):
        dashes(K, line[part], z[part] + 0.03, side * (turning[part] - 0.2))
    for i in range(12):  # hatching at the end of the turning lane by the Gigabay
        c = np.array(at(line, z, -2300 - 6 * i))
        K.mat("yellow").beam(c + [-1.4, -1.0, 0.03], c + [1.4, 1.4, 0.03], 0.3, 0.02)
    # paved lay-by opposite the Gigabay
    stretch = [p for p in line if -2520 < p[1] < -2265 and p[0] < -1950]
    k = np.linspace(0, 1, len(stretch))
    inner = [half_width(p[0], p[1]) + SHOULDER - 0.3 for p in stretch]
    outer = [w + 13 * min(1, 4 * t, 5 * (1 - t)) for w, t in zip(inner, k)]
    rim = offset(stretch, inner) + offset(stretch, outer)[::-1]
    tops = [at(line, z, p[1])[2] - 0.05 for p in stretch]
    K.mat("layby").prism(rim, -3.0, tops + tops[::-1])
    # reflector posts
    for side in (1, -1):
        for x, y in offset(line, side * (h + SHOULDER - 0.4))[::2]:
            if side < 0 and FRONTAGE[0] - 45 < y < FRONTAGE[0] and x < -1880:
                continue  # mouth of San Martin Boulevard
            top = at(line, z, y)[2]
            K.mat("white").beam((x, y, top - 0.3), (x, y, top + 1.0), 0.1)
            K.mat("yellow").beam((x, y, top + 0.8), (x, y, top + 0.95), 0.12)
    length = sum(math.dist(a, b) for a, b in zip(line, line[1:]))
    print(f"highway {length:.0f} m")
    return K.done()
