"""Buildings of Pad 2 between the tank farm, the west yard and the highway wall: the white-panel hall with
its window bay, the long black building, the low control building, the open shelters and small houses beside
it, and the block building with the wash bay.

Plans and heights come from aerial photos of 7 and 13 December 2026 and earlier flyovers, solved together with
frames 300, 500 and 700 of the video. The ground is the tank farm's (z = 2.1 in the west, 1.4 at the hall)."""

import math

import numpy as np

from farm import GRADE, UP, YARD, ground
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


COL["shed"] = (0.20, 0.203, 0.205)  # charcoal paint of the long building and its wall units
COL["roofB"] = (0.27, 0.215, 0.18)  # brown, rusty roof of the small house west of it
COL["shedR"] = (0.265, 0.27, 0.277)  # its roofing felt
SHED = ((2.59, 143.13, 0), 12.8)  # south-west corner and direction of the south face
SHED_L, SHED_B = 32.75, 10.04


def wall_unit(K, P, s, w, z):
    """Big cooling unit hung on a wall: sloping top with two fans, louvred front, connection box below.
    P = the wall, s = its near side, w = width, z = height of its bottom."""
    prof = [(0, z - 0.05), (1.5, z + 0.05), (1.5, z + 1.85), (0.62, z + 2.42), (0, z + 2.6)]
    K.mat("shed").add(
        [P(s, *p) for p in prof] + [P(s + w, *p) for p in prof],
        [
            tuple(range(5)),
            tuple(range(9, 4, -1)),
            *((i + 5, (i + 1) % 5 + 5, (i + 1) % 5, i) for i in range(5)),
        ],
    )
    u = P(1, 0, 0) - P(0, 0, 0)
    K.mat("black")
    plate(K, P, s + 0.03, s + w - 0.03, z + 0.9, z + 1.86, 1.506, 0.01)
    K.mat("shed")
    for i in range(6):  # louvres, each a sloping blade
        h = z + 0.95 + 0.155 * i
        K.slab(
            [
                P(s + 0.02, 1.62, h),
                P(s + w - 0.02, 1.62, h),
                P(s + w - 0.02, 1.5, h + 0.1),
                P(s + 0.02, 1.5, h + 0.1),
            ],
            0.02,
        )
    for e in (0.0, w - 0.05):
        K.hexa(
            [
                P(s + e + d, y, h)
                for h in (z + 0.9, z + 1.86)
                for d, y in ((0, 1.62), (0.05, 1.62), (0.05, 1.48), (0, 1.48))
            ]
        )
    K.hexa(
        [
            P(s - 0.03 + d, y, h)
            for h in (z, z + 0.82)
            for d, y in ((0, 1.66), (w + 0.06, 1.66), (w + 0.06, 1.45), (0, 1.45))
        ]
    )
    K.mat("shedR")
    for a, b in ((0.06, 0.4), (0.44, 0.76), (0.8, 0.96)):  # doors of the connection box
        plate(K, P, s + w * a, s + w * b, z + 0.08, z + 0.74, 1.675, 0.03)
    K.mat("alu")
    for a in (0.5, 0.62, 0.7):
        K.tube(P(s + w * a, 1.67, z + 0.42), P(s + w * a, 1.76, z + 0.42), 0.035, 8)
    K.pipe(
        [P(s + w * 0.5, 1.75, z + 0.42), P(s + w * 0.5, 1.8, z + 0.2), P(s + w * 0.5, 1.6, z - 0.04)],
        0.025,
        6,
    )
    K.mat("shedR").beam(P(s - 0.06, 1.68, z - 0.02), P(s + w + 0.06, 1.68, z - 0.02), 0.05, 0.05)
    p, q = P(0, 1.5, z + 1.85), P(0, 0.62, z + 2.42)
    n = unit(np.cross(u, unit(q - p)))
    n = n if n[2] > 0 else -n
    for a in (0.27, 0.74):
        m = p + (q - p) * 0.62 + u * (s + w * a) + n * 0.006
        fan(K, m, n, 0.36 * w / 2.2)


def black_building(K):
    """Long charcoal building with a very low gable: six cooling units on the south wall, ten on the north
    wall, a door with a landing and a stair at the west end. Plan, eaves, units, joints and pipes are measured
    in the aerial photos of November and December 2026, the doors behind the landings are a guess."""
    K.frame(*SHED)
    L, B = SHED_L, SHED_B
    K.mat("shed").extr([(0, 0.6), (B, 0.6), (B, 8.0), (B / 2, 8.3), (0, 8.0)], 0, L)
    S, N = wall((0, 0), (L, 0)), wall((L, B), (0, B))
    W, E = wall((0, B), (0, 0)), wall((L, 0), (L, B))
    K.mat("shedR")
    for s in (0, 1):
        q = [(-0.18, B / 2, 8.4), (L + 0.18, B / 2, 8.4), (L + 0.18, s * (B + 0.5) - 0.25, 8.08)]
        q.append((-0.18, q[2][1], 8.08))
        K.slab(q if s else q[::-1], 0.07)
        for y in (1.7, 3.3) if not s else (B - 1.7, B - 3.3):  # welded laps
            z = 8.4 - 0.32 * abs(y - B / 2) / (B / 2 + 0.25)
            K.slab(
                [
                    (-0.18, y - 0.05, z + 0.006),
                    (L + 0.18, y - 0.05, z + 0.006),
                    (L + 0.18, y + 0.05, z + 0.01),
                    (-0.18, y + 0.05, z + 0.01),
                ],
                0.004,
            )
        for x in (8.9, 20.9):
            a = V(x, B / 2, 8.4), V(x, q[2][1], 8.08)
            K.beam(a[0], a[1], 0.1, 0.02)
    K.beam((-0.18, B / 2, 8.4), (L + 0.18, B / 2, 8.4), 0.3, 0.04)
    K.mat("flash")  # gutters
    for y in (-0.27, B + 0.27):
        K.box((-0.2, y - 0.08, 7.93), (L + 0.2, y + 0.08, 8.09))
        for i in range(1, 11):
            K.box((L * i / 11 - 0.03, y - 0.09, 7.91), (L * i / 11 + 0.03, y + 0.09, 8.1))
    # base course with its flashing, joints and small round fittings
    K.mat("shed")
    for P, ln in ((S, L), (N, L), (W, B), (E, B)):
        plate(K, P, 0, ln, 0.8, 3.05, 0.05, 0.06)
    K.mat("flash")
    for P, ln in ((S, L), (N, L), (W, B), (E, B)):
        plate(K, P, 0, ln, 3.04, 3.075, 0.07, 0.08)
    K.mat("black")
    for s in (3.9, 12.2, 20.4, 28.6):
        plate(K, S, s - 0.015, s + 0.015, 1.2, 3.04, 0.056, 0.02)
    for s in (9.6, 13.8, 14.6, 17.9, 21.9, 23.1, 26.1, 27.1):
        K.tube(S(s, 0.05, 2.25), S(s, 0.09, 2.25), 0.06, 10)
    for P, ss in ((S, (0.12, 15.1, L - 0.14)), (N, (0.14, L - 0.14))):  # rain pipes with their heads
        for s in ss:
            K.pipe([P(s, 0.2, 7.95), P(s, 0.2, 7.75), P(s, 0.12, 7.55), P(s, 0.12, 1.5)], 0.075, 8)
            K.box(P(s - 0.13, 0.24, 7.7), P(s + 0.13, 0.02, 7.92))
            for z in (3.4, 5.0, 6.6):
                K.box(P(s - 0.11, 0.2, z), P(s + 0.11, 0.0, z + 0.05))
    K.mat("shedR")
    for P, s in ((S, 0.42), (S, L - 0.45)):
        plate(K, P, s - 0.09, s + 0.09, 1.2, 7.9, 0.06, 0.06)
    for i in range(6):
        wall_unit(K, S, 2.3 + 4.68 * i, 2.2, 5.05)
    for i in range(10):
        wall_unit(K, N, 0.95 + 3.17 * i, 2.25, 5.15)
    # west end: double door, landing on braced legs, stair down to the north, lamp and thin mast
    z = 3.35
    K.mat("black")
    plate(K, W, 5.95, 8.15, z, z + 2.1, 0.03, 0.04)
    K.mat("dark")
    for a, b in ((6.02, 7.03), (7.07, 8.08)):
        plate(K, W, a, b, z + 0.03, z + 2.04, 0.06, 0.03)
    for s in (6.95, 7.15):
        K.mat("steel").tube(W(s, 0.12, z + 0.9), W(s, 0.12, z + 1.2), 0.02, 6)
    K.mat("rust").box(W(5.8, 0.12, z + 2.14), W(8.3, 0.0, z + 2.24))
    K.mat("flash").box(W(6.0, 0.09, z + 2.5), W(8.2, 0.0, z + 2.68))
    K.mat("white").box(W(7.2, 0.16, 6.1), W(7.7, 0.0, 6.26))
    K.box(W(8.62, 0.14, z + 1.25), W(8.9, 0.0, z + 1.5))
    K.mat("steel").tube(W(9.4, 0.12, 3.35), W(9.4, 0.12, 8.8), 0.03, 8)
    for h in (3.6, 5.4, 7.4):
        K.box(W(9.35, 0.12, h), W(9.45, 0.0, h + 0.05))
    s0, s1, d = 6.0, 8.3, 1.55
    K.mat("steelD")
    for i in range(34):  # grating of the landing
        s = s0 + 0.06 + (s1 - s0 - 0.12) * i / 33
        K.beam(W(s, 0.02, z - 0.02), W(s, d, z - 0.02), 0.018, 0.04)
    for p, q in (((s0, 0.0), (s0, d)), ((s0, d), (s1, d)), ((s1, d), (s1, 0.0))):
        K.beam(W(*p, z - 0.1), W(*q, z - 0.1), 0.08, 0.18)
    for o in (0.4, 0.8, 1.2):
        K.beam(W(s0, o, z - 0.03), W(s1, o, z - 0.03), 0.03, 0.04)
    for s in (s0 + 0.05, s1 - 0.05):
        K.beam(W(s, d - 0.05, 1.9), W(s, d - 0.05, z), 0.1)
        K.beam(W(s, d - 0.05, 2.2), W(s, 0.02, z - 0.2), 0.07)
        K.box(W(s - 0.13, d + 0.08, 2.08), W(s + 0.13, d - 0.18, 2.13))
    K.beam(W(s0 + 0.05, d - 0.05, 2.3), W((s0 + s1) / 2, d - 0.05, z - 0.15), 0.07)
    K.beam(W(s1 - 0.05, d - 0.05, 2.3), W((s0 + s1) / 2, d - 0.05, z - 0.15), 0.07)
    K.rail([W(s0, 1.05, z), W(s0, d, z), W(s1, d, z), W(s1, 0.05, z)], 1.05, 0.025, 1.2)
    a, b = W(s0 - 2.25, 0.55, 2.15), W(s0, 0.55, z)
    K.stair(a, b, 0.95)
    for o in (0.08, 1.02):
        K.beam(W(s0 - 2.25, o, 2.1), W(s0 - 2.25, o, 3.12), 0.05)
    east_stair(K, E)
    K.frame()
    white_cabinet(K)
    pump_house(K)


def east_stair(K, E):
    """Landing in front of a door in the east wall and the stair down from it to the south, along the wall."""
    z, s0, s1, d = 3.35, 5.9, 9.4, 1.25
    K.mat("black")
    plate(K, E, 7.2, 8.4, z, z + 2.1, 0.03, 0.04)
    K.mat("steelD")
    plate(K, E, 7.26, 8.34, z + 0.03, z + 2.05, 0.06, 0.03)
    for i in range(50):
        s = s0 + 0.06 + (s1 - s0 - 0.12) * i / 49
        K.beam(E(s, 0.02, z - 0.02), E(s, d, z - 0.02), 0.018, 0.04)
    for o in (0.05, d - 0.03):
        K.beam(E(s0, o, z - 0.1), E(s1, o, z - 0.1), 0.07, 0.18)
        for s in (s0 + 0.06, s1 - 0.06):
            K.beam(E(s, o, GRADE), E(s, o, z - 0.1), 0.09)
    K.rail([E(s1, 0.05, z), E(s1, d, z), E(s0, d, z)], 1.05, 0.022, 1.2)
    K.stair(E(s0 - 2.9, d / 2, GRADE + 0.05), E(s0, d / 2, z), 1.0)


def white_cabinet(K):
    """White two-door cabinet with a raised lid in front of the south wall."""
    K.frame(*SHED)
    x0, x1, y0, y1, z0, z1 = 2.75, 5.05, -2.75, -1.65, ground(6, 142) - 0.05, 3.42
    K.mat("steelD").box((x0 + 0.05, y0 + 0.05, z0), (x1 - 0.05, y1 - 0.05, z0 + 0.16))
    K.mat("white").box((x0, y0, z0 + 0.14), (x1, y1, z1))
    K.box((x0 + 0.75, y0 + 0.3, z1), (x1 - 0.55, y1 - 0.1, z1 + 0.3))
    P = wall((x0, y0), (x1, y0))
    K.mat("grey")
    for a, b in ((0.28, 1.1), (1.25, 2.07)):
        plate(K, P, a, b, z0 + 0.32, z1 - 0.14, 0.02, 0.03)
    K.mat("black")
    for s in (1.05, 1.3):
        K.box(P(s - 0.02, 0.06, z0 + 0.8), P(s + 0.02, 0.01, z0 + 1.0))
    for a in (0.45, 1.42):
        for i in range(4):
            K.box(P(a, 0.03, z1 - 0.42 + 0.05 * i), P(a + 0.45, 0.015, z1 - 0.395 + 0.05 * i))
    K.frame()


def pump_house(K):
    """Small dark house with a rusty flat roof west of the building; its north side is open below the roof."""
    q = [V(-4.39, 147.71, 0), V(-0.98, 148.45, 0), V(-1.39, 150.95, 0), V(-4.9, 150.07, 0)]
    z0, z1 = 2.05, 3.7
    c = sum(q) / 4
    K.mat("roofB").prism([tuple(p[:2]) for p in q], z1 - 0.07, z1)
    K.mat("shed")
    q = [c + (p - c) * 0.965 for p in q]
    for a, b, h in ((0, 1, z0), (1, 2, z0), (3, 0, z0), (2, 3, z0 + 1.0)):
        P = wall(q[a][:2], q[b][:2])
        ln = math.dist(q[a], q[b])
        plate(K, P, 0, ln, h, z1 - 0.07, 0, 0.05)
        m = round(ln / 0.3)
        for i in range(m + 1):
            K.beam(P(ln * i / m, 0.02, h), P(ln * i / m, 0.02, z1 - 0.07), 0.07, 0.05)
    for p in q:
        K.beam(p + UP * z0, p + UP * (z1 - 0.07), 0.12)
        K.cbox(p + UP * (z0 + 0.07), (0.3, 0.3, 0.03))


COL["ctlW"] = (0.135, 0.155, 0.155)  # green-grey paint of the control building
COL["ctlP"] = (0.55, 0.53, 0.50)  # its concrete, on the bare part of the roof and at the foot of the wall
COL["ctlR"] = (0.40, 0.425, 0.425)  # its roofing between the rails
COL["roofR"] = (0.125, 0.118, 0.118)  # flat steel roofs of the shelters
COL["roofS"] = (0.24, 0.165, 0.125)  # rust running over them
CTRL = ((7.71, 127.27, 0), 2.13)  # south-west corner and direction of the south face


def lattice(K, x, y, z0, z1, w=0.34):
    """Square lattice mast with a cross arm, two lamps and two aerials at the top."""
    K.mat("grey")
    c = [(x - w / 2, y - w / 2), (x + w / 2, y - w / 2), (x + w / 2, y + w / 2), (x - w / 2, y + w / 2)]
    for p in c:
        K.tube((*p, z0), (*p, z1), 0.028, 6)
    n = round((z1 - z0) / 0.45)
    for i in range(n):
        a, b = z0 + (z1 - z0) * i / n, z0 + (z1 - z0) * (i + 1) / n
        for j in range(4):
            p, q = c[j], c[(j + 1) % 4]
            K.beam((*(p if (i + j) % 2 else q), a), (*(q if (i + j) % 2 else p), b), 0.022)
            K.beam((*p, b), (*q, b), 0.022)
    K.cbox((x, y, z0 + 0.03), (0.75, 0.75, 0.06))
    K.beam((x - 0.75, y, z1 - 1.5), (x + 0.75, y, z1 - 1.5), 0.07)
    K.beam((x, y - 0.6, z1 - 1.3), (x, y + 0.6, z1 - 1.3), 0.06)
    for s in (-1, 1):
        K.mat("steelD").cbox((x + s * 0.72, y - 0.12, z1 - 1.36), (0.44, 0.3, 0.26))
        K.mat("white").cbox((x + s * 0.72, y - 0.28, z1 - 1.36), (0.38, 0.03, 0.2))
    K.mat("grey").tube((x + 0.12, y, z1 - 0.2), (x + 0.12, y, z1 + 0.9), 0.018, 6)
    K.tube((x - 0.12, y + 0.1, z1 - 0.2), (x - 0.12, y + 0.1, z1 + 0.5), 0.022, 6)
    K.cbox((x - 0.12, y + 0.1, z1 + 0.5), (0.1, 0.1, 0.2))


def roof_rail(K, pts):
    """Rail of flat posts on foot plates with a strut behind each, two bars."""
    K.mat("black")
    for (ax, ay, ix, iy), (bx, by, _, _) in zip(pts, pts[1:]):
        ln = math.dist((ax, ay), (bx, by))
        n = max(1, round(ln / 2.12))
        for h in (0.55, 1.05):
            K.beam((ax, ay, 5.5 + h), (bx, by, 5.5 + h), 0.05, 0.06)
        for i in range(n + 1):
            x, y = ax + (bx - ax) * i / n, ay + (by - ay) * i / n
            K.beam((x, y, 5.5), (x, y, 6.6), 0.09, 0.09)
            K.beam((x + ix * 0.5, y + iy * 0.5, 5.53), (x, y, 5.95), 0.05)
            K.box(
                (x - 0.1 - abs(ix) * 0.2, y - 0.1 - abs(iy) * 0.2, 5.5),
                (x + 0.1 + abs(ix) * 0.2, y + 0.1 + abs(iy) * 0.2, 5.54),
            )


def table(K, x, y, z):
    """Black picnic table with two benches, long side along x."""
    K.mat("black")
    for i in range(5):
        K.cbox((x, y - 0.32 + 0.16 * i, z + 0.76), (1.85, 0.145, 0.04))
    for s in (-1, 1):
        for i in (-0.07, 0.07):
            K.cbox((x, y + s * 0.74 + i, z + 0.45), (1.85, 0.13, 0.04))
        for e in (-0.65, 0.65):
            K.beam((x + e, y + s * 0.12, z + 0.72), (x + e, y + s * 0.7, z), 0.07, 0.05)
    for e in (-0.65, 0.65):
        K.beam((x + e, y - 0.85, z + 0.41), (x + e, y + 0.85, z + 0.41), 0.06, 0.05)


def control_building(K):
    """Low dark building with a railed roof: two picnic tables, a screen round the lattice mast, two upright
    panels at the bare west end, and two black houses against its south wall. Plan, roof height, rail, stem
    wall, flashings and the houses are measured in the aerial photos; the heads of the mast are a guess."""
    K.frame(*CTRL)
    L, B, z = 35.8, 9.4, 5.42
    K.mat("ctlW").box((0, 0, 0.8), (L, B, z))
    K.mat("grey")
    for a, b in (((-0.06, -0.06), (L + 0.06, 0.32)), ((-0.06, B - 0.32), (L + 0.06, B + 0.06))):
        K.box((*a, z), (*b, z + 0.13))
    for a, b in (((-0.06, 0.3), (0.32, B - 0.3)), ((L - 0.32, 0.3), (L + 0.06, B - 0.3))):
        K.box((*a, z), (*b, z + 0.13))
    K.mat("ctlP").box((0.3, 0.3, z), (6.9, B - 0.3, z + 0.08))
    K.box((6.9, 7.75, z), (L - 0.3, B - 0.3, z + 0.08))
    K.mat("ctlR").box((6.9, 0.3, z), (L - 0.3, 7.75, z + 0.1))
    K.mat("steelD")
    for i in range(12):  # joints of the concrete strip along the north edge
        K.box((9 + 2.2 * i, 7.8, z + 0.07), (9.03 + 2.2 * i, B - 0.32, z + 0.085))
    S, N = wall((0, 0), (L, 0)), wall((L, B), (0, B))
    W, E = wall((0, B), (0, 0)), wall((L, 0), (L, B))
    K.mat("flash")  # flashing lines
    for P, ln, zz in ((S, L, (5.05, 3.98)), (W, B, (5.05,)), (N, L, (4.6,)), (E, B, (5.05,))):
        for h in zz:
            plate(K, P, -0.02, ln + 0.02, h - 0.018, h + 0.018, 0.03, 0.04)
    K.mat("ctlP")  # stem wall, showing where the ground was cut
    K.slab([S(0.3, 0.05, 1.2), S(L, 0.05, 1.2), S(L, 0.05, 3.2), S(3.0, 0.05, 3.2)], 0.06)
    K.mat("grey")
    for s in (0.75, 8.35, 9.6, 17.0):
        plate(K, S, s - 0.2, s + 0.2, 3.1, 3.5, 0.07, 0.07)
    K.mat("steelD")
    for s, h, w in ((3.4, 2.85, 0.8), (9.0, 3.45, 0.42), (12.2, 3.75, 0.8), (12.2, 3.05, 0.8)):
        plate(K, N, s - w, s + w, h - 0.17, h + 0.17, 0.04, 0.04)
    for P, s, h in ((S, 1.4, 5.25), (S, 13.3, 5.25), (S, 30.4, 5.25), (W, 3.9, 5.2)):
        K.mat("steelD").box(P(s - 0.16, 0.24, h - 0.02), P(s + 0.16, 0.0, h + 0.08))
        K.mat("white").box(P(s - 0.13, 0.22, h - 0.06), P(s + 0.13, 0.04, h - 0.02))
    # door in the west wall
    K.mat("black")
    plate(K, W, 7.6, 8.75, 1.9, 4.0, 0.04, 0.05)
    K.mat("steelD")
    plate(K, W, 7.7, 8.65, 1.95, 3.92, 0.06, 0.04)
    K.mat("black")
    plate(K, W, 7.88, 8.47, 3.0, 3.72, 0.07, 0.02)
    K.mat("steel").tube(W(7.8, 0.12, 2.95), W(7.8, 0.12, 3.15), 0.018, 6)
    # rails round the roofed part
    e = L - 0.35
    roof_rail(K, [(7.0, 7.65, 0, -1), (7.0, 0.42, 0, 0)])
    roof_rail(K, [(7.0, 0.42, 0, 1), (24.2, 0.42, 0, 1)])
    roof_rail(K, [(7.0, 7.65, 0, 1), (e, 7.65, 0, 1)])
    roof_rail(K, [(e, 7.65, -1, 0), (e, 1.6, -1, 0)])
    roof_rail(K, [(31.6, 0.42, 0, 1), (e, 0.42, 0, 1)])
    K.mat("grey")  # conduits lying along the feet of the posts
    for d in (0.14, 0.22):
        K.tube((7.1, 7.65 + d + 0.35, z + 0.14), (e, 7.65 + d + 0.35, z + 0.14), 0.025, 6)
        K.tube((7.1, 0.75 + d, z + 0.15), (24.0, 0.75 + d, z + 0.15), 0.025, 6)
    # screen round the mast
    K.mat("black")
    for a, b in (((24.3, 0.4), (31.5, 0.4)), ((24.3, 0.4), (24.3, 1.9)), ((31.5, 0.4), (31.5, 1.9))):
        a, b = V(*a, 0), V(*b, 0)
        K.beam(a + UP * (z + 0.63), b + UP * (z + 0.63), 0.05, 1.02)
        m = round(math.dist(a, b) / 1.2)
        for i in range(m + 1):
            p = a + (b - a) * i / m
            K.beam(p + UP * (z + 0.1), p + UP * (z + 1.2), 0.1)
        K.beam(a + UP * (z + 1.16), b + UP * (z + 1.16), 0.1, 0.06)
    lattice(K, 26.45, 2.25, z + 0.1, 14.2)
    for x in (2.7, 3.95):  # upright panels on angle feet
        K.mat("black").box((x, 6.6, z + 0.16), (x + 1.1, 6.68, z + 1.42))
        for d in (0.06, 1.04):
            K.beam((x + d, 6.25, z + 0.11), (x + d, 7.05, z + 0.11), 0.07, 0.05)
            K.beam((x + d, 6.3, z + 0.12), (x + d, 6.62, z + 0.9), 0.05)
    K.mat("grey").tube((18.0, 5.55, z + 0.1), (18.0, 5.55, z + 1.0), 0.04, 8)  # lamp post
    K.mat("steelD").cbox((18.0, 5.55, z + 0.12), (0.3, 0.3, 0.04))
    K.mat("white").cbox((18.0, 5.5, z + 1.05), (0.26, 0.2, 0.26))
    K.mat("steel").tube((1.4, 8.3, z + 0.1), (1.4, 8.3, z + 0.62), 0.04, 8)  # vent pipe
    K.cbox((1.4, 8.3, z + 0.64), (0.22, 0.1, 0.08))
    for y in (3.1, 6.0):
        table(K, 33.7, y, z + 0.1)
    # black houses against the south wall
    for x0, x1, y0, h in ((17.45, 20.8, -2.6, 5.35), (23.35, 26.7, -2.45, 5.25)):
        g = 1.3
        K.mat("shed").box((x0, y0, g), (x1, 0, h))
        K.mat("shedR").box((x0 - 0.05, y0 - 0.06, h), (x1 + 0.05, 0, h + 0.05))
        K.mat("black")
        P = wall((x0, y0), (x1, y0))
        w = x1 - x0
        for s in (0.02, w * 0.5, w - 0.02):
            plate(K, P, s - 0.03, s + 0.03, g, h, 0.03, 0.04)
        for h1 in (g + 0.9, h - 0.12):
            plate(K, P, 0, w, h1 - 0.03, h1 + 0.03, 0.03, 0.04)
        for ww in (wall((x0, 0), (x0, y0)), wall((x1, y0), (x1, 0))):
            for s in (0.03, -y0 / 2, -y0 - 0.03):
                plate(K, ww, s - 0.03, s + 0.03, g, h, 0.03, 0.04)
        K.mat("steelD").box((x0 + 0.5, y0 + 0.4, h + 0.05), (x0 + 1.0, y0 + 0.7, h + 0.12))
        K.mat("concD").box((x0 - 0.12, y0 - 0.12, g - 0.3), (x1 + 0.12, 0, g + 0.32))
    # condensers and their posts along the north wall
    for s in (3.0, 4.5, 6.1, 8.8):
        condenser(K, N, s, 0.55)
    K.mat("white")
    for s in (2.2, 4.3, 6.3, 7.9, 8.9, 11.5, 13.0, 14.7, 26.0, 33.8):
        K.tube(N(s, 2.3, 1.2), N(s, 2.3, 2.45), 0.08, 10)
        K.lathe(N(s, 2.3, 2.45), N(s, 2.3, 2.5), [(0, 0.08), (0.6, 0.06), (1, 0.01)], 10)
    K.frame()


def condenser(K, P, s, o):
    """Condenser on the ground in front of a wall: louvred sides, fan in the top."""
    z, w, d, h = 1.42, 0.95, 0.85, 1.05
    K.mat("concD").box(P(s - 0.08, o + d + 0.08, z - 0.3), P(s + w + 0.08, o - 0.08, z + 0.06))
    K.mat("steelD").box(P(s + 0.03, o + d - 0.03, z + 0.06), P(s + w - 0.03, o + 0.03, z + h - 0.06))
    K.mat("grey")
    K.box(P(s, o + d, z + h - 0.09), P(s + w, o, z + h))
    for a in (0, w - 0.06):
        for b in (0, d - 0.06):
            K.box(P(s + a, o + b + 0.06, z + 0.06), P(s + a + 0.06, o + b, z + h - 0.05))
    for i in range(7):
        h1 = z + 0.14 + 0.115 * i
        K.box(P(s, o + d, h1), P(s + w, o + d - 0.015, h1 + 0.05))
        K.box(P(s, o + d, h1), P(s + 0.015, o, h1 + 0.05))
        K.box(P(s + w - 0.015, o + d, h1), P(s + w, o, h1 + 0.05))
    fan(K, P(s + w / 2, o + d / 2, z + h), UP, 0.36, 4)


SHELTERS = (  # roof corners SW, SE, NE, NW and height of the roof's upper face
    (((-6.97, 120.08), (-1.98, 121.13), (-2.97, 126.2), (-8.0, 125.16)), 5.6),
    (((-8.5, 128.76), (-3.55, 129.89), (-4.67, 134.82), (-9.61, 133.79)), 5.55),
    (((-16.97, 127.11), (-11.98, 128.09), (-12.97, 133.32), (-17.93, 132.33)), 5.5),
)
HOUSES = (  # the same for the three small houses
    (((0.98, 126.62), (4.15, 126.87), (3.45, 129.84), (0.61, 129.52)), 4.05),
    (((-0.05, 130.46), (2.4, 130.77), (1.75, 133.98), (-0.55, 133.48)), 4.0),
    (((2.91, 130.9), (5.45, 131.34), (4.86, 134.48), (2.31, 134.0)), 4.05),
)


def ribbed(K, P, ln, z0, z1, pitch=0.28):
    """Sheet wall with upright ribs from z0 to z1 along a wall of length ln."""
    plate(K, P, 0, ln, z0, z1, 0, 0.03)
    n = max(2, round(ln / pitch))
    for i in range(n + 1):
        s = ln * i / n
        K.hexa(
            [
                P(s + a, o, z)
                for z in (z0, z1)
                for a, o in ((-0.06, 0), (0.06, 0), (0.035, 0.035), (-0.035, 0.035))
            ]
        )


def shelter(K, q, top):
    """Open steel shelter: flat rusty roof on four columns with base plates and knee braces, only the south
    side clad, girts on the east side, and a switchboard with two cabinets inside. The switchboard's size is
    measured, how its inside is wired is a guess."""
    q = [V(*p, 0) for p in q]
    c = sum(q) / 4
    z0 = YARD
    K.mat("roofR").prism([tuple(p[:2]) for p in q], top - 0.05, top)
    K.mat("black").prism([tuple(p[:2]) for p in q], top - 0.13, top - 0.05)
    rg = np.random.default_rng(round(abs(q[0][0]) * 100))
    K.mat("roofS")
    for _ in range(16):  # rust stains, drawn out along the fall of the roof; their places are a guess
        a, b, h, w = (
            rg.uniform(0.06, 0.94),
            rg.uniform(0.08, 0.6),
            rg.uniform(0.05, 0.34),
            rg.uniform(0.004, 0.02),
        )
        s = [(a - w, b), (a, b - 0.03), (a + w, b), (a + w * 0.6, b + h), (a - w * 0.7, b + h * 0.9)]
        s = [q[0] + (q[1] - q[0]) * x + (q[3] - q[0]) * y + UP * (top + 0.003) for x, y in s]
        K.add(s, [(0, 1, 2, 3, 4)])
    p = [c + (a - c) * 0.94 for a in q]
    K.mat("black")
    for a, b in zip(p, p[1:] + p[:1]):
        K.ibeam(a + UP * (top - 0.26), b + UP * (top - 0.26), 0.14, 0.24)
    for t in (0.25, 0.5, 0.75):  # joists
        K.ibeam(
            p[0] + (p[3] - p[0]) * t + UP * (top - 0.24),
            p[1] + (p[2] - p[1]) * t + UP * (top - 0.24),
            0.1,
            0.18,
        )
    u, v = unit(p[1] - p[0]), unit(p[3] - p[0])
    for i, a in enumerate(p):
        K.mat("black").ibeam(a + UP * (z0 + 0.05), a + UP * (top - 0.14), 0.26, 0.26)
        K.box(a - V(0.27, 0.27, 0) + UP * z0, a + V(0.27, 0.27, 0) + UP * (z0 + 0.04))
        for x, y in ((-0.2, -0.2), (0.2, -0.2), (0.2, 0.2), (-0.2, 0.2)):
            K.tube(a + V(x, y, z0 + 0.03), a + V(x, y, z0 + 0.13), 0.022, 6)
        for b in (p[(i + 1) % 4], p[i - 1]):  # knee braces
            d = unit(b - a)
            K.beam(a + UP * (top - 1.35) + d * 0.1, a + UP * (top - 0.32) + d * 1.15, 0.1)
    S = wall(p[0][:2], p[1][:2])
    E = wall(p[1][:2], p[2][:2])
    ln = math.dist(p[0], p[1])
    ribbed(K, lambda s, o, z: S(s, o + 0.16, z), ln, z0 + 0.12, top - 0.14)
    for h in (z0 + 0.9, z0 + 2.0):
        K.beam(S(0, 0, h), S(ln, 0, h), 0.08, 0.14)
        K.beam(E(0, 0.05, h), E(ln, 0.05, h), 0.07, 0.12)
    for t in (0.36, 0.68):
        K.beam(E(ln * t, 0.05, z0), E(ln * t, 0.05, top - 0.2), 0.1)

    def at(x, y, z):  # metres from the south-west column along the south and the west side
        return p[0] + u * x + v * y + UP * (z0 + z)

    def block(x0, y0, z1, x1, y1, z2):
        K.hexa([at(x, y, z) for z in (z1, z2) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])

    K.mat("steelD")  # two cabinets on a skid near the open west side
    block(0.75, 0.55, 0.0, 3.6, 1.75, 0.14)
    for x0, x1, h in ((0.85, 2.05, 1.75), (2.35, 3.45, 1.5)):
        K.mat("grey")
        block(x0, 0.7, 0.14, x1, 1.55, h)
        K.mat("alu")
        block(x0 - 0.04, 0.64, h, x1 + 0.04, 1.61, h + 0.05)
        for s in (0.04, (x1 - x0) / 2 + 0.02):
            block(x0 + s, 1.55, 0.22, x0 + s + (x1 - x0) / 2 - 0.06, 1.575, h - 0.08)
        K.mat("black")
        block((x0 + x1) / 2 - 0.09, 1.575, 0.85, (x0 + x1) / 2 - 0.06, 1.61, 1.1)
        for i in range(4):
            block(x0 - 0.015, 0.85, h - 0.5 + 0.09 * i, x0, 1.4, h - 0.46 + 0.09 * i)
        K.mat("grey").pipe(
            [at(x0 + 0.3, 1.0, h), at(x0 + 0.3, 1.0, top - z0 - 0.45), at(x0 + 0.3, 0.1, top - z0 - 0.45)],
            0.045,
            8,
        )
    K.mat("grey")  # switchboard on two posts, facing the open north side
    for x in (1.55, 2.75):
        K.beam(at(x, 3.0, 0), at(x, 3.0, 2.0), 0.08)
    block(1.4, 3.0, 0.85, 2.9, 3.18, 1.8)
    K.mat("alu")
    for x0, x1, a, b in ((1.46, 2.12, 0.92, 1.73), (2.18, 2.84, 1.32, 1.73), (2.18, 2.84, 0.92, 1.26)):
        block(x0, 3.18, a, x1, 3.2, b)
    K.mat("black").tube(at(1.8, 3.2, 1.35), at(1.8, 3.25, 1.35), 0.05, 8)
    K.mat("grey")
    for x in (1.7, 2.1, 2.5):
        K.pipe([at(x, 3.09, 0.85), at(x, 3.09, 0.12), at(x, 1.7, 0.12)], 0.03, 6)
    K.mat("white").box(
        at(2.5, 3.0, top - z0 - 0.52) - V(0.3, 0.06, 0.05), at(2.5, 3.0, top - z0 - 0.52) + V(0.3, 0.06, 0.05)
    )


def small_house(K, q, top, kind):
    """Black steel house of the pump group: ribbed walls, flat lid; the second has a folded roof hatch and a
    door on its west side, the third is open to the west."""
    q = [V(*p, 0) for p in q]
    c = sum(q) / 4
    K.mat("shed").prism([tuple(p[:2]) for p in q], top - 0.08, top)
    p = [c + (a - c) * 0.96 for a in q]
    z0 = YARD - 0.05
    for i in range(4):
        P, ln = wall(p[i][:2], p[(i + 1) % 4][:2]), math.dist(p[i], p[(i + 1) % 4])
        K.mat("shed")
        if kind == 2 and i == 3:
            K.mat("black")
            plate(K, P, 0, ln, top - 0.4, top - 0.08, 0, 0.05)
            continue
        ribbed(K, P, ln, z0 + 0.1, top - 0.08, 0.34)
        K.mat("concD").beam(P(0, -0.02, z0 + 0.06), P(ln, -0.02, z0 + 0.06), 0.18, 0.14)
        if kind == 1 and i == 3:
            K.mat("black")
            plate(K, P, 0.45, 1.75, z0 + 0.12, top - 0.2, 0.05, 0.06)
            K.mat("steelD")
            for a in (0.5, 1.13):
                plate(K, P, a, a + 0.58, z0 + 0.16, top - 0.24, 0.07, 0.03)
    K.mat("black")
    for a in p:
        K.beam(a + UP * z0, a + UP * (top - 0.08), 0.12)
    u, v = q[1] - q[0], q[3] - q[0]
    if kind == 1:  # two bars across the lid, with the hatch between them
        for t in (0.36, 0.74):
            a = q[0] + v * t
            K.mat("black").beam(a + UP * (top + 0.1), a + u + UP * (top + 0.1), 0.28, 0.2)
        a, b = q[0] + v * 0.4 + u * 0.2, q[0] + v * 0.7 + u * 0.8
        K.mat("shedR").hexa(
            [
                V(*x, top + z)
                for z in (0, 0.07)
                for x in ((a[0], a[1]), (b[0], a[1]), (b[0], b[1]), (a[0], b[1]))
            ]
        )
    if kind == 2:  # pump seen through the open side
        m = c + UP * (z0 + 0.62)
        d = unit(u)
        n = unit(v)
        K.mat("concD").cbox(c + UP * (z0 + 0.1), (1.5, 1.5, 0.22))
        K.mat("steelD").tube(m - n * 0.9, m + n * 0.1, 0.26, 16)
        K.mat("alu").lathe(
            m + n * 0.1, m + n * 0.7, [(0, 0.12), (0.2, 0.14), (0.3, 0.33), (0.8, 0.33), (1, 0.14)], 18
        )
        K.pipe(
            [m + n * 0.7, m + n * 0.95, m + n * 0.95 - d * 0.7, m + n * 0.95 - d * 0.7 - UP * 0.7], 0.09, 10
        )


def equipment(K):
    """The open shelters and small houses west of the control building, with the kerb wall north of them.
    Corners and heights are measured in the aerial photos of November and December 2026."""
    for q, top in SHELTERS:
        shelter(K, q, top)
    for i, (q, top) in enumerate(HOUSES):
        small_house(K, q, top, i)
    K.mat("concL")
    k = [(3.2, 136.7), (-3.2, 136.75), (-20.9, 133.2), (-20.2, 126.5)]
    for a, b in zip(k, k[1:]):
        a, b = V(*a, 0), V(*b, 0)
        n = max(1, round(math.dist(a, b) / 6))
        for i in range(n):
            p, r = a + (b - a) * (i / n + 0.001), a + (b - a) * ((i + 1) / n - 0.001)
            K.beam(p + UP * (YARD + 0.1), r + UP * (YARD + 0.1), 0.26, 0.6)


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


COL["blockW"] = (0.66, 0.65, 0.61)  # concrete blocks


def hose(K, P, s, z, r=0.3):
    """Hose hung up in loops on a wall, with its end hanging down to the ground."""
    u = P(1, 0, 0) - P(0, 0, 0)
    K.mat("steelD").beam(P(s, 0, z + r * 0.7), P(s, 0.28, z + r * 0.7), 0.06)
    K.mat("black")
    for i in range(3):
        c = P(s + 0.03 * i, 0.08 + 0.06 * i, z)
        k = [
            c + (u * math.cos(t) * 0.8 + UP * math.sin(t)) * (r + 0.03 * i)
            for t in np.linspace(0, 2 * math.pi, 15)
        ]
        K.pipe(k, 0.02, 6, 0.5)
    K.pipe(
        [
            P(s + r, 0.14, z),
            P(s + r + 0.06, 0.12, z - 0.7),
            P(s + r - 0.15, 0.4, 0.09),
            P(s - 0.3, 0.75, 0.08),
        ],
        0.02,
        6,
    )


def building_and_wash_bay(K):
    """Block building with a flat white roof, a door in its north wall and hoses on its west wall; beside it
    the truck wash slab with a sump trough. Plan and height fit frame 700 of the video, the openings, lamps
    and hoses are from the aerial photos."""
    K.frame((-50.1, 116.5, 0), 10.5)
    X, Y, h = 5.8, 13.6, 3.45
    K.mat("blockW").box((0, 0, 0), (X, Y, h))
    S, N = wall((0, 0), (X, 0)), wall((X, Y), (0, Y))
    W, E = wall((0, Y), (0, 0)), wall((X, 0), (X, Y))
    K.mat("hallJ")  # courses of the concrete blocks
    for P, ln in ((S, X), (N, X), (W, Y), (E, Y)):
        for i in range(1, 17):
            K.slab(
                [
                    P(0, 0.002, 0.203 * i),
                    P(ln, 0.002, 0.203 * i),
                    P(ln, 0.002, 0.203 * i + 0.008),
                    P(0, 0.002, 0.203 * i + 0.008),
                ],
                0.004,
            )
    K.mat("dark").box((-0.1, -0.1, h - 0.06), (X + 0.1, Y + 0.1, h + 0.14))
    K.mat("white").box((0.02, 0.02, h), (X - 0.02, Y - 0.02, h + 0.17))
    # double door in the north wall
    K.mat("black")
    plate(K, N, 1.7, 3.8, 0, 2.3, 0.02, 0.05)
    K.mat("steelD")
    for a, b in ((1.76, 2.73), (2.77, 3.74)):
        plate(K, N, a, b, 0.04, 2.24, 0.045, 0.03)
    for a, b, c, d in ((1.62, 1.7, 0, 2.38), (3.8, 3.88, 0, 2.38), (1.62, 3.88, 2.3, 2.38)):
        plate(K, N, a, b, c, d, 0.06, 0.06)
    K.mat("concL").box((1.8, Y, 0), (4.3, Y + 0.9, 0.05))
    for P, s in ((W, 1.6), (W, 6.5), (W, 12.2), (N, 2.75)):  # lamps under the roof edge
        K.mat("steelD").box(P(s - 0.05, 0.2, h - 0.3), P(s + 0.05, 0, h - 0.22))
        K.mat("white").box(P(s - 0.15, 0.32, h - 0.42), P(s + 0.15, 0.16, h - 0.22))
    for s, r in ((1.5, 0.3), (4.2, 0.34), (7.1, 0.3), (11.2, 0.32)):
        hose(K, W, s, 1.35, r)
    K.mat("grey").pipe([W(9.0, 0.06, 0.05), W(9.0, 0.06, 1.0), W(9.0, 0.22, 1.0)], 0.03, 8)
    K.mat("red").tube(W(9.0, 0.14, 1.03), W(9.0, 0.14, 1.09), 0.06, 10)
    # wash slab, trough and kerbs
    K.mat("concL").box((-8.8, 0, 0), (0, 18.2, 0.05))
    K.mat("concD").box((-8.75, 5.95, 0), (0, 6.03, 0.06))
    K.mat("concL")
    K.box((-11.5, 6.0, 0), (-11.2, 18.5, 0.6))
    K.box((-11.2, 18.2, 0), (-0.8, 18.5, 0.6))
    K.box((-9.05, 0.4, 0), (-8.75, 10.2, 0.6))
    K.box((-9.05, 11.9, 0), (-8.75, 18.2, 0.6))
    K.box((-0.8, 13.6, 0), (-0.55, 18.5, 0.3))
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
    equipment(K)
    building_and_wash_bay(K)
    return K.done()
