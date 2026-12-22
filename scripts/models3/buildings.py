"""Buildings of Pad 2 between the tank farm, the west yard and the highway wall: the white-panel hall with
its window bay, the long black building, the low control building, the open shelters and small houses beside
it, and the block building with the wash bay.

Plans and heights come from aerial photos of 7 and 13 December 2026 and earlier flyovers, solved together with
frames 300, 500 and 700 of the video. The ground is the tank farm's (z = 2.1 in the west, 1.4 at the hall)."""

import math

import numpy as np

from farm import GRADE, UP, YARD, crate, ground
from kit import COL, Kit, V, unit

COL["hallB"] = (0.17, 0.175, 0.185)  # dark cladding band and dark painted north face of the hall
COL["hallW"] = (0.80, 0.79, 0.775)  # its concrete wall panels, smooth and nearly white
COL["flash"] = (0.40, 0.40, 0.385)  # weathered gutters and flashings of the dark buildings
COL["glassE"] = (0.50, 0.54, 0.57)  # its eastern windows, which mirror the bright sky in the video
COL["hallJ"] = (0.33, 0.33, 0.32)  # joints between the hall's wall panels
HALL = ((45.53, 146.12, 0), 12.35)  # south-west corner and direction of the south face
HALL_BAY = ((12.1, 0), (17.3, 3.55), (32.7, 3.65), (37.7, 0))  # corners of the window bay in that frame


def wall(a, b):
    """Point function of a wall from a to b (x, y): distance along it, distance in front of it, height.
    The outside is on the right hand when walking from a to b."""
    a, b = V(*a, 0), V(*b, 0)
    d = unit(b - a)
    n = V(d[1], -d[0], 0)
    return lambda s, o, z: a + d * s + n * o + UP * z


def plate(K, P, s0, s1, z0, z1, o, t):
    """Upright plate on a wall: from s0 to s1 and z0 to z1, its face o in front of the wall, t thick."""
    K.slab([P(s0, o, z0), P(s1, o, z0), P(s1, o, z1), P(s0, o, z1)], t)


def fan(K, c, n, r, blades=5):
    """Fan in a round frame: c = middle of the frame, n = unit vector out of the wall or roof it sits in."""
    c, n = V(*c), unit(V(*n))
    _, a, b = K._fr(c, c + n)
    K.mat("black").lathe(c, c + n * 0.05, [(0, r), (1, r), (1, r * 0.86), (0.2, r * 0.86)], 18, False)
    K.tube(c + n * 0.004, c + n * 0.012, r * 0.88, 18)
    K.mat("dark").lathe(c + n * 0.01, c + n * 0.06, [(0, r * 0.26), (1, r * 0.2)], 10)
    for i in range(blades):
        t = 2 * math.pi * i / blades + 0.3
        d, e = a * math.cos(t) + b * math.sin(t), b * math.cos(t) - a * math.sin(t)
        p, q = c + d * r * 0.24 + n * 0.02, c + d * r * 0.84 + n * 0.02
        K.slab(
            [p - e * r * 0.1, q - e * r * 0.2, q + e * r * 0.2 + n * 0.03, p + e * r * 0.1 + n * 0.03], 0.008
        )


def yard(K):
    """Paved ground round the hall, level with the tank farm's; it goes down to the pad on the east side.
    The height comes from the foot of the hall's walls in the aerial photos, the outer edges are a guess."""
    edge = (
        ((46.3, 141.0), (46.3, 141.0)),
        ((76.5, 142.4), (76.5, 142.4)),
        ((90.0, 146.0), (104.0, 136.0)),
        ((100.0, 152.0), (116.0, 152.0)),
        ((96.0, 177.5), (108.0, 180.0)),
        ((41.0, 166.8), (40.0, 170.0)),
        ((31.0, 163.4), (30.2, 167.8)),
        ((31.5, 161.0), (31.5, 161.0)),
        ((41.6, 160.0), (41.6, 160.0)),
        ((41.6, 146.6), (41.6, 146.6)),
    )
    n = len(edge)
    z = GRADE + 0.012
    rings = []
    for t in (0, 0.25, 0.5, 0.75, 1):  # rounded at the top and at the foot
        h = (1 + math.cos(math.pi * t)) / 2
        rings += [(*(V(*p) + (V(*q) - V(*p)) * t), (z + 0.04) * h - 0.04) for p, q in edge]
    side = [
        (j * n + i, j * n + n + i, j * n + n + (i + 1) % n, j * n + (i + 1) % n)
        for j in range(4)
        for i in range(n)
        if i in range(1, 6)
    ]
    K.mat("pad").add(rings, [tuple(range(n)), *side])


def markings(K):
    """Hatching painted on the yard round the long black building: white lines at 45 degrees, 2.17 m apart
    along the building, inside a border. Measured in the photos of 7 and 13 December 2026; the ground
    of the farm falls from 2.1 to 1.4 m there, between x = 4 and 16."""
    o, a = V(16.5, 155.4), math.radians(11.2)
    e, n = V(math.cos(a), math.sin(a)), V(-math.sin(a), math.cos(a))
    P = [(-23.7, -14.6), (-23.7, -9.2), (-17.7, -9.2), (-17.7, -9.65), (17.4, -9.65), (18.6, -4), (18.6, 3)]
    P += [(22.6, 3), (24.7, -14.6), (23.2, -20.8), (8, -18.4), (-11.4, -14.4), (-13, -14.6)]

    def line(p, q):
        p, q = o + e * p[0] + n * p[1], o + e * q[0] + n * q[1]
        m = max(1, math.ceil(math.dist(p, q) / 1.5))
        d = unit(q - p)
        w = V(-d[1], d[0]) * 0.055
        v = []
        for i in range(m + 1):
            r = p + (q - p) * i / m
            for x, y in (r - w, r + w):
                v.append((x, y, np.interp(x, [4, 10, 16], [YARD, 1.867, GRADE]) + 0.014))
        K.add(v, [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(m)])

    K.mat("white")
    for i in (0, 1, 2, 7, 8, 9):
        line(P[i], P[(i + 1) % len(P)])
    for k in range(-14, 26):
        c = -3.33 + 2.17 * k + 9.65  # the line u - v = c
        t = []
        for (u0, v0), (u1, v1) in zip(P, P[1:] + P[:1]):
            f, g = u0 - v0 - c, u1 - v1 - c
            if (f > 0) != (g > 0):
                t.append(v0 + (v1 - v0) * f / (f - g))
        t.sort()
        for a0, b0 in zip(t[::2], t[1::2]):
            if b0 - a0 > 0.5:
                line((c + a0, a0), (c + b0, b0))


def hall_walls(K):
    """Body of the hall with the terrace, the open loading door, panel joints, parapet and roof vents."""
    L, B, G = 50.35, 19.4, GRADE
    full = [(0, 0), (L, 0), (L + 0.2, B + 0.05), (0.25, B - 0.1)]
    up = [(0, 0), *HALL_BAY, *full[1:]]

    def top(v):
        return 10.43 - 0.3 * v / B

    door = [(18.5, 0), (18.5, 3.2), (24.5, 3.2), (24.5, 0)]
    K.mat("hallW").prism([full[0], *door, *full[1:]], G - 0.6, 4.5)
    K.prism(full, 4.5, 5.7)
    K.mat("concL").prism([HALL_BAY[0], HALL_BAY[3], HALL_BAY[2], HALL_BAY[1]], 5.69, 5.72)
    K.mat("hallW").prism(up, 5.7, [top(p[1]) - 0.12 for p in up])
    K.mat("white").prism(up, [top(p[1]) - 0.13 for p in up], [top(p[1]) - 0.04 for p in up])
    K.mat("dark").box((18.45, 3.0, G - 0.1), (24.55, 3.3, 4.52))
    K.mat("concD").box((18.5, 0.0, G - 0.1), (24.5, 3.1, G + 0.03))
    K.mat("white")
    for a, b in zip(up, up[1:] + up[:1]):  # parapet flashing
        d = unit(V(*b, 0) - V(*a, 0))
        n = V(-d[1], d[0], 0) * 0.11
        p, q = V(*a, top(a[1])) + n - d * 0.04, V(*b, top(b[1])) + n + d * 0.04
        K.beam(p, q, 0.28, 0.13)
    K.mat("hallJ")
    S, W = wall(full[0], full[1]), wall(full[3], full[0])
    E, N = wall(full[1], full[2]), wall(full[2], full[3])
    for i in range(1, 24):
        s = i * L / 24
        z1 = 5.95 if HALL_BAY[0][0] < s < HALL_BAY[3][0] else 10.3
        z0 = 4.5 if 18.5 < s < 24.5 else G
        plate(K, S, s - 0.014, s + 0.014, z0, z1, 0.006, 0.05)
    for P in (W, E):
        for i in range(1, 8):
            plate(K, P, i * B / 8 - 0.014, i * B / 8 + 0.014, G, 10.05, 0.006, 0.05)
    P = [wall(a, b) for a, b in zip(HALL_BAY, HALL_BAY[1:])]
    for k, ss in ((0, (2.1, 4.2)), (1, (2.0, 4.1, 6.2, 8.3, 10.4, 12.5)), (2, (2.1, 4.2))):
        for s in ss:
            plate(K, P[k], s - 0.014, s + 0.014, 8.2, 10.3, 0.006, 0.05)
    K.mat("dark")
    for i in range(1, 12):  # slots near the top of the low wall's panels
        s = HALL_BAY[0][0] + (i + 0.5) * 2.098
        if s < 37:
            plate(K, S, s - 0.27, s + 0.27, 5.44, 5.475, 0.008, 0.05)
    # north face: painted dark, with a long recess between slanted ends; seen in the shade only
    K.mat("hallB")
    plate(K, N, 0.0, L, G, 6.15, 0.03, 0.05)
    plate(K, N, 0.0, L, 8.1, 9.98, 0.03, 0.05)
    n = 0.03
    K.slab([N(0, n, 6.15), N(9.9, n, 6.15), N(7.4, n, 8.1), N(0, n, 8.1)], 0.05)
    K.slab([N(40.5, n, 6.15), N(L, n, 6.15), N(L, n, 8.1), N(42.9, n, 8.1)], 0.05)
    K.mat("dark")
    plate(K, N, 9.9, 40.5, 6.15, 8.1, 0.012, 0.05)
    K.mat("hallB").beam(N(9.7, 0.06, 6.15), N(40.7, 0.06, 6.15), 0.14, 0.08)
    for s in (18.1, 25.7, 33.4):
        plate(K, N, s - 0.12, s + 0.12, 6.15, 8.1, 0.05, 0.04)
    K.mat("steelD")
    for s in (0.8, 1.9, 28.6, 29.6):
        plate(K, N, 9.9 + s, 10.4 + s, 6.15, 8.1, 0.03, 0.03)
    for x, y in ((0.95, B - 2.4), (46.4, B - 3.8)):  # roof vents
        z = top(y) - 0.1
        K.mat("steel").tube((x, y, z), (x, y, z + 0.42), 0.09, 10)
        K.lathe((x, y, z + 0.38), (x, y, z + 0.56), [(0, 0.17), (0.35, 0.17), (1, 0.03)], 12)
        K.mat("white").lathe((x, y, z), (x, y, z + 0.12), [(0, 0.3), (0.4, 0.16), (1, 0.1)], 12)


def hall_band(K):
    """Dark cladding band with the windows round the terrace, running on into the south face on both sides."""
    P = [wall(a, b) for a, b in zip(HALL_BAY, HALL_BAY[1:])]
    S = wall((0, 0), (50.35, 0))
    W = [math.dist(a, b) for a, b in zip(HALL_BAY, HALL_BAY[1:])]
    z0, z1, zs, zh = 6.5, 8.2, 6.72, 8.02  # lower and upper edge, sill and head of the glass
    back = [2.05 + 1.33 * i for i in range(4)] + [8.75 + 1.33 * i for i in range(5)]
    glass = (
        [(0.95, 1.95), (2.55, 3.55), (4.15, 5.15)],
        [(s - 0.36, s + 0.36) for s in back],
        [(0.65, 1.5), (2.2, 3.0), (3.6, 4.4)],
    )
    for k in range(3):
        K.mat("hallB")
        plate(K, P[k], -0.05, W[k] + 0.05, z0, z1, 0.02, 0.05)
        a = [-0.03] + [t for g in glass[k] for t in g] + [W[k] + 0.03]
        if k == 1:
            a[0] = 1.5  # the open door is west of this
            plate(K, P[1], -0.03, 0.4, 5.72, z1, 0.1, 0.09)
            plate(K, P[1], 0.4, 1.5, 8.02, z1, 0.1, 0.09)
        for s, t in zip(a[::2], a[1::2]):  # piers between the windows
            plate(K, P[k], s, t, z0, z1, 0.1, 0.09)
        for s, t in glass[k]:
            K.mat("hallB")
            plate(K, P[k], s, t, z0, zs, 0.1, 0.09)
            plate(K, P[k], s, t, zh, z1, 0.1, 0.09)
            K.mat("glassE" if k == 2 else "glass")
            plate(K, P[k], s, t, zs, zh, 0.04, 0.02)
            K.mat("black")
            for u in (s + 0.02, t - 0.02):
                plate(K, P[k], u - 0.025, u + 0.025, zs, zh, 0.07, 0.04)
            for z in (zs + 0.02, zh - 0.02):
                plate(K, P[k], s, t, z - 0.025, z + 0.025, 0.07, 0.04)
        # flashing where the walls stand on the terrace
        K.mat("black")
        plate(K, P[k], 0, W[k], 5.72, 5.86, 0.03, 0.04)
    K.mat("hallB")
    t = 0.09
    K.slab([S(10.1, 0.1, z0), S(12.14, 0.1, z0), S(12.14, 0.1, z1), S(8.5, 0.1, z1)], t)
    K.slab([S(37.66, 0.1, z0), S(39.9, 0.1, z0), S(41.5, 0.1, z1), S(37.66, 0.1, z1)], t)
    # door to the terrace: opening, frame and the leaf standing open at a right angle
    K.mat("black")
    plate(K, P[1], 0.4, 1.5, 5.74, 8.02, 0.03, 0.02)
    K.mat("hallB")
    for s in (0.43, 1.47):
        plate(K, P[1], s - 0.04, s + 0.04, 5.74, 8.02, 0.12, 0.1)
    K.box(P[1](0.42, 1.1, 5.76), P[1](0.48, 0.1, 7.98))
    K.mat("steel").tube(P[1](0.36, 1.0, 6.8), P[1](0.54, 1.0, 6.8), 0.03, 8)
    # pairs of lamps with sloping tops on the upper edge of the band
    for s in (0.6, 7.5, 14.2):
        for d in (-0.28, 0.28):
            a = [(0.0, 8.2), (0.36, 8.2), (0.36, 8.32), (0.0, 8.52)]
            b = [P[1](s + d + e, o, z) for e in (-0.2, 0.2) for o, z in a]
            K.mat("black").hexa([b[0], b[1], b[5], b[4], b[3], b[2], b[6], b[7]])
    K.pipe([P[1](7.0, 0.03, 8.5), P[1](7.0, 0.3, 9.1), P[1](7.25, 0.3, 9.35), P[1](7.5, 0.04, 9.3)], 0.035, 8)
    K.mat("white").box(P[1](8.15, 0.16, 8.5), P[1](8.45, 0.0, 8.8))
    K.mat("steelD").beam(P[1](8.3, 0.1, 8.8), P[1](8.3, 0.1, 9.3), 0.03)


def hall_details(K):
    """Terrace edge, loading door with its canopy, and the fittings on the hall's walls."""
    S, W = wall((0, 0), (50.35, 0)), wall((0.25, 19.3), (0, 0))
    a, b = HALL_BAY[0][0], HALL_BAY[3][0]
    K.mat("hallW").box((a - 0.02, -0.04, 5.6), (b + 0.02, 0.22, 5.98))
    K.mat("black").box((a, -0.07, 5.96), (b, 0.25, 6.03))
    n = 25
    for i in range(n + 1):
        s = a + 0.05 + (b - a - 0.1) * i / n
        K.beam((s, 0.1, 6.0), (s, 0.1, 6.36), 0.05)
    K.beam((a, 0.1, 6.36), (b, 0.1, 6.36), 0.07)
    K.mat("white").box((33.95, 1.8, 5.72), (34.5, 2.25, 6.5))
    K.mat("black").box((33.92, 1.77, 6.5), (34.53, 2.28, 6.56))
    # loading door: frame, one leaf pushed to the west, track and canopy with standing seams
    K.mat("black")
    for s in (18.52, 24.42):
        K.box((s - 0.09, -0.1, GRADE), (s + 0.09, 0.12, 4.56))
    K.box((18.4, -0.16, 4.42), (24.6, 0.05, 4.62))
    K.mat("hallB").box((18.62, -0.14, GRADE + 0.05), (21.72, -0.06, 4.46))
    K.mat("black")
    for z in (GRADE + 0.06, 2.9, 4.4):
        K.box((18.62, -0.16, z), (21.72, -0.05, z + 0.06))
    K.box((21.6, -0.17, GRADE + 0.05), (21.74, -0.04, 4.46))
    d, zb, zf = 0.95, 5.84, 5.05
    c = [(17.8, -d, zf), (24.8, -d, zf), (24.8, 0.02, zb), (17.8, 0.02, zb)]
    K.mat("hallB").slab(c, 0.06)
    for i in range(12):
        x = 17.83 + 6.94 * i / 11
        K.beam((x, -d, zf + 0.03), (x, 0.0, zb + 0.03), 0.035, 0.07)
    K.box((17.8, -d - 0.02, zf - 0.22), (24.8, -d + 0.03, zf + 0.01))
    for x in (17.86, 24.74):  # cheeks and the arms below
        K.prism([(x - 0.03, -d), (x + 0.03, -d), (x + 0.03, 0), (x - 0.03, 0)], zf - 0.22, [zf, zf, zb, zb])
        K.mat("black").beam((x, -d + 0.1, zf - 0.2), (x, -0.02, zf - 0.75), 0.06)
        K.mat("hallB")
    # bin with a sloping lid, switch box, lamps
    K.mat("dark").extr([(-1.35, GRADE), (-0.55, GRADE), (-0.55, 2.7), (-1.35, 2.35)], 31.15, 32.15)
    K.mat("black").slab(
        [(31.1, -1.4, 2.36), (32.2, -1.4, 2.36), (32.2, -0.5, 2.76), (31.1, -0.5, 2.76)], 0.05
    )
    K.mat("grey").box((42.8, -0.42, GRADE + 0.05), (43.9, 0, 2.4))
    K.mat("steelD").box((42.76, -0.46, 2.38), (43.94, 0, 2.43))
    for s in (43.08, 43.62):
        K.box((s - 0.2, -0.44, 1.6), (s + 0.2, -0.4, 2.25))
    for P, s, z in ((S, 1.2, 4.2), (S, 49.5, 4.2), (S, 2.5, 9.2), (S, 49.7, 8.7), (W, 9.2, 4.7)):
        r = 0.17 if z < 5 else 0.07
        K.mat("white").box(P(s - r, 0.2 * r / 0.17, z - r * 0.7), P(s + r, 0, z + r * 0.7))
        K.mat("steelD").box(P(s - r * 0.7, 0.03, z - r * 1.3), P(s + r * 0.7, 0, z - r * 0.7))
    # folded brackets of the camera arms near the corners
    K.mat("black")
    for P, s in ((S, 0.75), (S, 49.4), (W, 18.2)):
        for e in (-1, 1):
            K.beam(P(s - 0.16 * e, 0.12, 9.0), P(s + 0.16 * e, 0.12, 10.15), 0.07)
        K.beam(P(s - 0.2, 0.06, 9.45), P(s + 0.2, 0.06, 9.45), 0.06)
        K.box(P(s - 0.12, 0.3, 8.92), P(s + 0.12, 0.05, 9.12))


def hall_west(K):
    """West side of the hall: rain pipe, conduits, wall condensers, and the cooling units on the ground."""
    W = wall((0.25, 19.3), (0, 0))
    K.mat("black").pipe([W(3.75, 0.12, 8.85), W(3.75, 0.12, 3.4)], 0.085, 10)
    K.box(W(3.6, 0.24, 8.78), W(3.9, 0.0, 9.02))
    for z in (4.5, 6.2, 7.9):
        K.box(W(3.62, 0.13, z), W(3.88, 0.0, z + 0.05))
    K.mat("grey").tube(W(1.8, 0.04, 2.6), W(1.8, 0.04, 8.6), 0.03, 6)
    for s in (4.05, 4.22, 4.39):
        K.pipe([W(s, 0.02, 5.7), W(s, 0.14, 5.7), W(s, 0.14, 3.4)], 0.05, 8)
    for s in (0.6, 2.7, 5.1, 6.5):  # condensers on a shelf
        K.mat("white").box(W(s, 0.55, 3.2), W(s + 1.05, 0.15, 4.2))
        c = W(s + 0.42, 0.55, 3.7)
        n = W(0, 1, 0) - W(0, 0, 0)
        K.mat("black").tube(c, c + n * 0.015, 0.36, 18)
        K.mat("steelD").lathe(c + n * 0.01, c + n * 0.05, [(0, 0.12), (1, 0.1)], 12)
        for i in range(5):
            r = 0.14 + 0.055 * i
            q = [
                c + n * 0.04 + V(0, 0, 1) * r * math.sin(t) + (W(1, 0, 0) - W(0, 0, 0)) * r * math.cos(t)
                for t in np.linspace(0, 2 * math.pi, 17)
            ]
            for g, h in zip(q, q[1:]):
                K.beam(g, h, 0.012)
        K.mat("grey").box(W(s + 0.86, 0.56, 3.3), W(s + 1.0, 0.5, 4.0))
    K.mat("steelD")
    for z in (3.06,):
        for o in (0.18, 0.6):
            K.beam(W(0.4, o, z), W(7.8, o, z), 0.08, 0.1)
        for s in (0.5, 2.3, 4.1, 5.9, 7.7):
            K.beam(W(s, 0, z), W(s, 0.62, z), 0.06, 0.1)
            K.beam(W(s, 0.6, z), W(s, 0.02, z - 0.6), 0.05)
    # tall black sheet with two round lids behind it
    K.mat("black").prism(
        [tuple(W(11.4, o, 0)[:2]) for o in (0, 0.05)] + [tuple(W(13.8, o, 0)[:2]) for o in (0.05, 0)],
        GRADE,
        3.6,
    )
    for s in (12.75, 13.25):
        K.lathe(W(s, 0.3, 3.55), W(s, 0.3, 3.85), [(0, 0.22), (0.6, 0.24), (1, 0.08)], 14)
    g = GRADE
    for v0 in (8.0, 14.1):  # narrow coolers with a row of six fans each
        x0, x1, v1, z = -2.45, -1.6, v0 + 4.15, 3.3
        K.mat("steelD").box((x0, v0, g), (x1, v1, g + 0.2))
        K.mat("dark").box((x0 + 0.05, v0 + 0.05, g + 0.2), (x1 - 0.05, v1 - 0.05, z - 0.14))
        K.mat("grey").box((x0 - 0.03, v0 - 0.03, z - 0.14), (x1 + 0.03, v1 + 0.03, z))
        for i in range(4):
            y = v0 + (v1 - v0) * i / 3
            for x in (x0, x1):
                K.box((x - 0.04, y - 0.05, g + 0.2), (x + 0.04, y + 0.05, z - 0.14))
        for i in range(12):
            h = g + 0.32 + 0.12 * i
            K.mat("steelD").box((x0 + 0.03, v0, h), (x1 - 0.03, v1, h + 0.03))
        for i in range(6):
            c = V((x0 + x1) / 2, v0 + 0.36 + 0.686 * i, z)
            K.mat("grey").lathe(c, c + UP * 0.12, [(0, 0.36), (1, 0.33), (1, 0.29), (0.1, 0.29)], 16, False)
            fan(K, c + UP * 0.05, UP, 0.28, 4)
    K.mat("grey").pipe([(-1.6, 12.6, 2.2), (-0.9, 12.6, 2.2), (-0.9, 12.6, 3.0), (-0.05, 12.6, 3.0)], 0.06, 8)
    K.pipe([(-1.6, 13.6, 2.4), (-0.7, 13.6, 2.4), (-0.7, 13.6, 3.1), (-0.05, 13.6, 3.1)], 0.06, 8)
    for a, b in (
        ((-3.05, 11.8), (-3.05, 7.5)),
        ((-3.05, 7.5), (-1.55, 7.5)),
    ):  # screen round the southern one
        P, ln = wall(a, b), math.dist(a, b)
        K.mat("black")
        plate(K, P, 0, ln, g, 3.0, 0, 0.05)
        for i in range(round(ln / 0.9) + 1):
            s = ln * i / round(ln / 0.9)
            K.beam(P(s, -0.09, g), P(s, -0.09, 3.0), 0.08)
        K.mat("flash").beam(P(0, -0.02, 3.01), P(ln, -0.02, 3.01), 0.07, 0.03)


def hall(K):
    """Hall of white wall panels with a terrace in front of its chamfered window bay. Plan, heights, panel
    joints, windows and door are measured in aerial photos of 7 and 13 December 2026 and earlier ones;
    the north face was seen in the shade only and the east face not at all."""
    K.frame(*HALL)
    hall_walls(K)
    hall_band(K)
    hall_details(K)
    hall_west(K)
    K.frame()


def black_building(K):
    """Dark gabled shed with AC units along both sides."""
    K.frame((16.5, 155.4, 0), 11.2)
    L, w = 17.2, 5.3
    K.mat("dark").extr([(-w, 0), (w, 0), (w, 5.6), (0, 7.9), (-w, 5.6)], -L, L)
    K.mat("roof")
    for s in (-1, 1):
        for i in range(34):
            x = -L + 0.5 + i * (2 * L - 1) / 33
            K.beam((x, 0, 8.0), (x, s * (w + 0.35), 5.52), 0.12, 0.1)
        K.slab(
            [
                (-L - 0.3, s * (w + 0.4), 5.5),
                (L + 0.3, s * (w + 0.4), 5.5),
                (L + 0.3, 0, 7.98),
                (-L - 0.3, 0, 7.98),
            ]
            if s < 0
            else [(L + 0.3, w + 0.4, 5.5), (-L - 0.3, w + 0.4, 5.5), (-L - 0.3, 0, 7.98), (L + 0.3, 0, 7.98)],
            0.08,
        )
        for i in range(7):
            x = -L + 2.2 + i * (2 * L - 4.4) / 6
            K.mat("steelD").cbox((x, s * (w + 0.8), 2.6), (2.7, 1.5, 2.6))
            K.mat("black").cbox((x, s * (w + 1.58), 2.8), (1.9, 0.06, 1.6))
            K.tube((x, s * (w + 0.8), 3.9), (x, s * (w + 0.8), 4.0), 0.6, 14)
            K.mat("roof")


def control_building(K):
    """Low grey-roofed building with parapet rail, black transformer cubes."""
    K.frame((26.2, 131.9, 0), 6)
    K.mat("steelD").box((-18.3, -4.9, 0), (18.3, 4.9, 4.2))
    K.mat("roof").box((-18.6, -5.2, 4.2), (18.6, 5.2, 4.45))
    K.mat("white").rail(
        [(-18.4, -5, 4.45), (18.4, -5, 4.45), (18.4, 5, 4.45), (-18.4, 5, 4.45), (-18.4, -5, 4.45)],
        1.1,
        0.04,
        1.8,
    )
    for x in (-6, 2, 9, 14):
        K.mat("steel").cbox((x, 1.5, 5.1), (2.2, 1.8, 1.3))
        K.mat("dark").tube((x, 1.5, 5.75), (x, 1.5, 5.85), 0.7, 14)
    for x in (-14, -9, -3, 11, 16):
        K.mat("dark").box((x - 0.6, -5.0, GRADE), (x + 0.6, -4.85, GRADE + 2.3))
    for x in (0.5, 6.7):
        K.mat("black").box((x - 2.3, -7.6, 0), (x + 2.3, -5.4, 3.4))
        K.mat("steelD").box((x - 2.1, -7.7, 0.4), (x + 2.1, -7.55, 3))
    K.frame()


def equipment_cubes(K):
    for c, d in (
        ((1, 136.6), (6, 3.4, 3.6)),
        ((1.2, 132.2), (3.5, 3, 3.2)),
        ((-7, 137), (8, 6, 4.6)),
        ((-6, 127.8), (8.5, 6.2, 4.6)),
        ((-7.5, 150.5), (4.5, 9, 4.2)),
    ):
        crate(K, c, d, 0, "black" if d[2] < 4.3 else "roof", 8, False)
        K.mat("steelD").cbox((c[0], c[1], d[2] + 0.35), (2, 1.6, 0.6))


def bollards(K):
    """Bollards by the hall's east corner, set to frames 300 and 700 of the video, and the white posts west of
    the long black building, from the aerial photos."""
    for x, y, z in (
        (89.4, 150.1, 1.4),
        (90.1, 146.8, 1.4),
        (90.8, 144.4, 1.3),
        (91.7, 142.4, 1.1),
        (92.6, 140.9, 0.9),
    ):
        K.mat("dark").tube((x, y, z - 0.4), (x, y, z + 1.3), 0.16, 8)
    for x, y in ((95.4, 145.4), (96.4, 146.0), (97.3, 145.9)):
        K.mat("white").tube((x, y, 0.8), (x, y, 2.5), 0.18, 8)
    for x, y in (
        (-6.58, 145.65),
        (-6.33, 144.56),
        (-4.94, 146.05),
        (-4.52, 146.2),
        (-5.97, 143.62),
        (-4.9, 143.68),
        (-3.75, 143.85),
        (-2.61, 144.06),
    ):
        z = ground(x, y)
        K.tube((x, y, z - 0.1), (x, y, z + 1.05), 0.085, 12)
        K.lathe((x, y, z + 1.05), (x, y, z + 1.1), [(0, 0.085), (0.6, 0.06), (1, 0.01)], 12)


def building_and_wash_bay(K):
    """Block building with a flat lid; on its west side the truck wash slab with a sump trough."""
    K.frame((-50.1, 116.5, 0), 10.5)
    K.mat("concL").box((0, 0, 0), (5.8, 13.6, 3.45))
    K.mat("dark").box((-0.08, -0.08, 3.4), (5.88, 13.68, 3.6))
    K.mat("steel").box((0.04, 0.04, 3.5), (5.76, 13.56, 3.63))
    K.mat("concL").box((-8.8, 0, 0), (0, 18.2, 0.05))
    K.mat("concD").box((-8.75, 5.95, 0), (0, 6.03, 0.06))
    K.mat("concL")
    K.box((-11.5, 6.0, 0), (-11.2, 18.5, 0.6))
    K.box((-11.2, 18.2, 0), (-0.8, 18.5, 0.6))
    K.box((-9.05, 0.4, 0), (-8.75, 10.2, 0.6))
    K.box((-9.05, 11.9, 0), (-8.75, 18.2, 0.6))
    K.mat("dark").box((-11.2, 6.4, 0), (-9.05, 18.2, 0.04))
    K.mat("concD").box((-11.2, 5.4, 0), (-9.05, 6.4, 0.03))
    K.frame()


def build():
    K = Kit("GRP_buildings")
    yard(K)
    markings(K)
    hall(K)
    bollards(K)
    black_building(K)
    control_building(K)
    equipment_cubes(K)
    building_and_wash_bay(K)
    return K.done()
