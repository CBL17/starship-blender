"""Two pump/valve skids + horizontal tank rows + vaporizers + pipe corridors east of the building.

Plan: satellite minus lean; detail: RGV photo + f300."""

import math

import numpy as np

from farm import crate, vtank
from kit import Kit, V, unit


def skid(K, o, yaw, n, pitch, seed, off, mr, mh):
    """One skid. Local: x along the row, y across 0..17.6.

    South half raised deck, centre ridge of vertical motors, north half low deck.
    """
    K.frame((*o, 1.3), yaw)
    np.random.default_rng(seed)
    L = n * pitch + off
    V(0, 0, 1)
    zs, zn = 5.2, 2.4
    bk, dk = "black", "steelD"

    def deck(y0, y1, z, m=4):
        K.mat(bk)
        for y in np.linspace(y0, y1, m):
            K.ibeam((0, y, z - 0.2), (L, y, z - 0.2), 0.22, 0.4)
        for x in np.linspace(0, L, n * 2 + 1):
            K.ibeam((x, y0, z - 0.45), (x, y1, z - 0.45), 0.2, 0.35)
        for x in np.linspace(0, L, n + 1):
            for y in (y0, (y0 + y1) / 2, y1):
                K.beam((x, y, 0), (x, y, z - 0.3), 0.26)
        for i in range(n):
            x0, x1 = L * i / n, L * (i + 1) / n
            for y in (y0, y1):
                K.beam((x0, y, 0.2), (x1, y, z - 0.6), 0.15)
                K.beam((x1, y, 0.2), (x0, y, z - 0.6), 0.15)
            if i % 2 == 0:
                K.beam((x0, y0, 0.2), (x0, y1, z - 0.6), 0.14)
                K.beam((x0, y1, 0.2), (x0, y0, z - 0.6), 0.14)
        K.mat(dk)
        for y in np.arange(y0 + 0.2, y1, 0.55):
            K.beam((0, y, z), (L, y, z), 0.3, 0.05)

    deck(0, 7.4, zs)
    deck(10.6, 17.4, zn)
    K.mat(bk).rail([(0, 0, zs), (L, 0, zs)], 1.1, 0.035, 1.9)
    K.rail([(0, 17.4, zn), (L, 17.4, zn), (L, 10.8, zn)], 1.1, 0.035, 1.9)
    K.rail([(0, 17.4, zn), (0, 10.8, zn)], 1.1, 0.035, 1.7)
    K.rail([(0, 0, zs), (0, 7.2, zs)], 1.1, 0.035, 1.7)
    K.beam((0, 9, zs + 0.4), (L, 9, zs + 0.4), 0.5, 0.5)
    for i in range(3):
        K.mat("white" if i else dk).pipe(
            [(-0.8, 1.4 + i * 2.1, zs - 1.2), (L + 1.5, 1.4 + i * 2.1, zs - 1.2)], 0.3 - 0.05 * i, 10
        )
        K.pipe([(-0.8, 12 + i * 1.9, zn - 1.1), (L + 1.5, 12 + i * 1.9, zn - 1.1)], 0.26, 10)
    for i in range(n):
        x = off + i * pitch
        # vertical motor-pump on a can, with lamp post beside it
        zb = zs + 4.4 - mh
        K.mat("white").tube((x, 9, zs - 3.4), (x, 9, zb - 0.2), 0.42, 14)
        K.mat("steel").tube((x, 9, zb - 0.3), (x, 9, zb), mr * 0.85, 14)
        K.mat("steelD").lathe(
            (x, 9, zb),
            (x, 9, zb + mh),
            [
                (0, mr * 0.82),
                (0.05, mr),
                (0.78, mr * 0.97),
                (0.8, mr * 1.06),
                (0.9, mr * 1.04),
                (0.93, mr * 0.85),
                (1, mr * 0.8),
            ],
            20,
        )
        for k in range(12):
            a = k * math.pi / 6
            K.beam(
                (x + mr * 1.01 * math.cos(a), 9 + mr * 1.01 * math.sin(a), zb + 0.3),
                (x + mr * 1.01 * math.cos(a), 9 + mr * 1.01 * math.sin(a), zb + mh * 0.72),
                0.05,
                0.07,
            )
        K.cbox((x + mr + 0.15, 8.8, zb + mh * 0.45), (0.4, 0.6, 0.8))
        xp = x + pitch * 0.62
        K.mat(bk).beam((xp, 8.6, zs), (xp, 8.6, zs + 4.75), 0.15)
        K.mat("white").cbox((xp, 8.6, zs + 4.8), (1.7, 0.4, 0.16))
        K.mat(bk).beam((x - 0.8, 8.2, zs), (x - 0.8, 8.2, zb), 0.14)
        K.beam((x - 0.8, 9.8, zs), (x - 0.8, 9.8, zb), 0.14)
        K.beam((x - 0.8, 8.2, zb), (x - 0.8, 9.8, zb), 0.14)
        # south lane: insulated line with valve + red actuator, elbow dropping through the deck
        z = zs + 0.75
        K.mat("white").pipe(
            [(x, 8.2, z + 0.2), (x, 6.6, z), (x, 1.2, z), (x, 0.4, z), (x, 0.4, zs - 1.4)], 0.29, 12
        )
        K.tube((x, 3.4, z), (x, 4.5, z), 0.44, 14)
        K.tube((x, 1.4, z), (x, 1.9, z), 0.42, 14)
        K.mat("steel")
        [K.tube((x, y - 0.07, z), (x, y + 0.07, z), 0.47, 14) for y in (2.7, 5.3, 6.2)]
        K.mat("steelD").tube((x, 5.75, z), (x, 5.75, z + 1.0), 0.14, 8)
        K.mat("red").tube((x - 0.75, 5.75, z + 1.15), (x + 0.45, 5.75, z + 1.15), 0.24, 12)
        K.cbox((x + 0.1, 5.75, z + 1.15), (0.5, 0.5, 0.6))
        K.mat("white").pipe([(x + 0.95, 7.6, z), (x + 0.95, 2.2, z), (x + 0.2, 1.5, z)], 0.13, 8)
        K.mat("tan").pipe(
            [(x - 0.9, 7.2, z - 0.3), (x - 0.9, 0.7, z - 0.3), (x - 0.9, 0.7, zs - 1.5)], 0.08, 6
        )
        K.mat("steelD").cbox((x - 1.2, 3, z + 0.1), (0.4, 0.5, 1))
        # north lane
        z = zn + 0.8
        K.mat("white").pipe(
            [
                (x, 9.6, z + 1.2),
                (x, 10.8, z + 0.9),
                (x, 11.5, z),
                (x, 16, z),
                (x, 16.6, z - 0.4),
                (x, 16.6, zn - 1.3),
            ],
            0.29,
            12,
        )
        K.tube((x, 12.3, z), (x, 13.2, z), 0.43, 14)
        K.mat("steel")
        [K.tube((x, y - 0.07, z), (x, y + 0.07, z), 0.47, 14) for y in (11.8, 14, 15.6)]
        K.mat("steelD").tube((x, 14.8, z), (x, 14.8, z + 0.95), 0.14, 8)
        K.mat("red").tube((x - 0.8, 14.8, z + 1.1), (x + 0.5, 14.8, z + 1.1), 0.25, 12)
        K.cbox((x + 0.1, 14.8, z + 1.1), (0.5, 0.5, 0.62))
        if i % 2:
            K.mat("white").pipe([(x + 0.9, 10.8, z), (x + 0.9, 16, z), (x + 0.9, 16.2, zn - 1)], 0.14, 8)
        for y in (2.2, 6.4, 11.6, 15.9):
            K.mat(bk).beam(
                (x - 0.45, y, (zs if y < 9 else zn)), (x - 0.45, y, (zs if y < 9 else zn) + 0.5), 0.1
            )
            K.beam((x + 0.45, y, (zs if y < 9 else zn)), (x + 0.45, y, (zs if y < 9 else zn) + 0.5), 0.1)
            K.beam(
                (x - 0.45, y, (zs if y < 9 else zn) + 0.45), (x + 0.45, y, (zs if y < 9 else zn) + 0.45), 0.12
            )
    # west end: valve box, stair, bridge frame between the halves
    K.mat(bk).beam((-0.6, 7.6, 0), (-0.6, 7.6, zs + 3), 0.4)
    K.beam((-0.6, 10.4, 0), (-0.6, 10.4, zs + 3), 0.4)
    K.beam((-0.6, 7.6, zs + 3), (-0.6, 10.4, zs + 3), 0.4)
    for z in (1, 3, 5):
        K.beam((-0.6, 7.6, z), (-0.6, 10.4, z + 1.6), 0.16)
        K.beam((-0.6, 10.4, z), (-0.6, 7.6, z + 1.6), 0.16)
    K.mat(dk).box((-2.6, 11, 0.4), (-0.3, 17, zn - 0.6))
    K.mat("white").tube((-2.7, 12.2, 1.5), (-2.5, 12.2, 1.5), 0.55, 16)
    K.tank((-1.9, 13.4, 1.6), (-1.9, 16.6, 1.6), 0.38, 0.5, 12)
    K.mat("red").tube((-2.4, 13.5, zn + 1.2), (-1, 13.5, zn + 1.2), 0.28, 12)
    K.mat("steelD").tube((-1.7, 13.5, 1), (-1.7, 13.5, zn + 1), 0.16, 8)
    K.stair((L + 5, 14, -1.3), (L + 0.2, 14, zn))
    K.frame()


def build():
    K = Kit("GRP_rackfield")
    np.random.default_rng(11)
    up = V(0, 0, 1)
    g = [(101.5, 107.5), (166, 121), (158, 180), (94, 167)]
    o = [(96, 101), (171, 115), (163, 186), (88, 173)]
    K.mat("pad").add(
        [(*p, 1.3) for p in g] + [(*p, -0.03) for p in o],
        [(0, 1, 2, 3)] + [(i, i + 4, (i + 1) % 4 + 4, (i + 1) % 4) for i in range(4)],
    )
    skid(K, (109, 150.6), 11.6, 9, 3.78, 1, 2.2, 0.88, 2.9)
    skid(K, (112, 117), 11.6, 8, 3.98, 2, 1.2, 0.6, 2.5)
    # pipe corridors: N-S spine, two feeders, wall-side run
    K.mat("black")
    K.rack((163.5, 168.5, 0), (174.4, 113.6, 0), 4.6, [3.4, 6.2], 5.5, 0.34, 7, 0.42, 21)
    K.rack((141.5, 161.6, 0), (163.5, 166.4, 0), 4.6, [3.4, 6.2], 5.2, 0.34, 6, 0.4, 22)
    K.rack((143, 122.4, 0), (170, 128.6, 0), 4, [3.4, 6.2], 5.4, 0.34, 6, 0.4, 23)
    K.rack((130, 104.3, 0), (176, 113, 0), 3.6, [3.0, 5.6], 5.4, 0.34, 6, 0.4, 24)
    K.rack((163.5, 168.5, 0), (192, 175, 0), 4.2, [3.4, 6.2], 5.4, 0.34, 6, 0.4, 25)
    # blast wall, west return leg
    W = [(110, 101.8), (111.6, 98.2), (114.2, 97.8), (177, 110.8), (205, 114)]
    K.mat("conc")
    for a, b in zip(W, W[1:]):
        a, b = V(*a, 0), V(*b, 0)
        L = np.linalg.norm(b - a)
        d = unit(b - a)
        o = V(d[1], -d[0], 0)
        K.beam(a + up * 4.15, b + up * 4.15, 0.7, 8.3)
        K.mat("concL").panels(
            [
                a + o * 0.36 + up * 0.1,
                b + o * 0.36 + up * 0.1,
                b + o * 0.36 + up * 8.32,
                a + o * 0.36 + up * 8.32,
            ],
            1,
            max(1, round(L / 3)),
            0.1,
            0.035,
            0.03,
            3,
        )
        K.mat("conc")
    # ambient vaporizers: finned towers; vertical tanks; vent stacks
    for x, y in ((149.6, 172.2), (149.0, 176.0), (153.6, 173.1), (153.0, 176.9)):
        K.mat("steelD")
        for a in (-1.5, 1.5):
            for b in (-1.5, 1.5):
                K.beam((x + a, y + b, 0), (x + a, y + b, 12.6), 0.14)
        for z in (1, 4.8, 8.6, 12.4):
            for p, q in (
                ((-1.5, -1.5), (1.5, -1.5)),
                ((1.5, -1.5), (1.5, 1.5)),
                ((1.5, 1.5), (-1.5, 1.5)),
                ((-1.5, 1.5), (-1.5, -1.5)),
            ):
                K.beam((x + p[0], y + p[1], z), (x + q[0], y + q[1], z), 0.1)
                if z < 12:
                    K.beam((x + p[0], y + p[1], z), (x + q[0], y + q[1], z + 3.8), 0.07)
        K.mat("white")
        for a in np.arange(-1.2, 1.3, 0.6):
            for b in np.arange(-1.2, 1.3, 0.6):
                K.box((x + a - 0.22, y + b - 0.02, 1), (x + a + 0.22, y + b + 0.02, 12.2))
                K.box((x + a - 0.02, y + b - 0.22, 1), (x + a + 0.02, y + b + 0.22, 12.2))
        K.pipe([(x - 1.2, y, 12.5), (x + 1.2, y, 12.5)], 0.14, 8)
    for x, y, t, r in (
        (152.6, 111.6, 19.5, 1.7),
        (157.6, 112.4, 19.5, 1.7),
        (171, 174, 22, 1.9),
        (186.5, 177, 22, 1.9),
    ):
        vtank(K, x, y, t, r)
    for x, y in ((152.6, 111.6), (157.6, 112.4)):
        K.mat("white").pipe(
            [(x, y, 19.4), (x, y, 21.4), (x + 2, y + 0.4, 21.4), (x + 2, y + 0.4, 18.5)], 0.22, 10
        )
        K.mat("steelD").rail(
            [(x + 1.5 * math.cos(a), y + 1.5 * math.sin(a), 19.1) for a in np.linspace(0, 2 * math.pi, 9)],
            1.1,
            0.035,
            3,
        )
    # rows of big horizontal storage tanks (far east)
    for i in range(8):
        p, q = V(171.6 + i * 6.25, 160.4 + i * 1.35, 3.7), V(180.8 + i * 6.25, 113.6 + i * 1.35, 3.7)
        K.mat("white" if i < 5 else "tan").tank(p, q, 2.85, 0.5, 32)
        d = unit(q - p)
        for t in np.arange(3, 46, 4.2):
            K.lathe(p + d * (t - 0.06), p + d * (t + 0.06), [(0, 2.9), (1, 2.9)], 32, False)
        for t in np.linspace(5, 42, 6):
            c = p + d * t
            K.mat("concD").box((c[0] - 2.2, c[1] - 0.35, 0), (c[0] + 2.2, c[1] + 0.35, 1.9))
        K.mat("white").pipe([p - up * 1.5, p - d * 2 - up * 1.5, p - d * 2 - up * 3.2], 0.25, 8)
        K.mat("steel").tube(p + d * 8 + up * 2.7, p + d * 8 + up * 3.4, 0.3, 10)
    # process pads between the feeders: exchangers, tube bundles, elbows
    for x0, y0, w, h, s in (
        (142, 146.6, 18, 12, 1),
        (146, 131.4, 17, 8, 2),
        (116, 103.6, 14, 6, 3),
        (133, 107.8, 9, 5, 4),
    ):
        K.frame((x0, y0, 1.3), 11.6)
        K.mat("concL").box((0, 0, 0), (w, h, 0.3))
        r2 = np.random.default_rng(s)
        for i in range(int(w / 1.9)):
            u = 1 + i * 1.9
            r = 0.3 + 0.3 * r2.random()
            z = 1 + r2.random() * 1.2
            if r2.random() < 0.55:
                K.mat("white" if r2.random() < 0.6 else "tan").tank((u, 0.8, z), (u, h - 0.8, z), r, 0.5, 14)
                K.mat("steelD").cbox((u, 2, z / 2), (0.6, 0.25, z))
                K.cbox((u, h - 2, z / 2), (0.6, 0.25, z))
            else:
                K.mat("white").pipe(
                    [
                        (u, 0.7, 0.4),
                        (u, 0.7, z + 1),
                        (u, h * 0.6, z + 1),
                        (u + 1.2, h * 0.6, z + 1),
                        (u + 1.2, h - 0.8, z + 0.5),
                        (u + 1.2, h - 0.8, 0.3),
                    ],
                    0.2,
                    10,
                )
            if r2.random() < 0.5:
                K.mat("steelD").cbox((u + 0.9, h * r2.random() * 0.8 + 0.5, 1), (0.8, 0.8, 1.8))
                K.mat("red").tube((u + 0.5, h * 0.45, z + 1.5), (u + 1.2, h * 0.45, z + 1.5), 0.2, 10)
        K.mat("black").rail([(0, 0, 0.3), (w, 0, 0.3)], 1.1, 0.035, 2)
        K.frame()
    crate(K, (106.2, 140), (5.6, 2.3, 1.9), 1.3, "white", 10)
    crate(K, (131, 145), (6.5, 2.4, 2.2), 1.3, "white", 12)
    for x, y, m, w in (
        (97.5, 174.5, "red", 1.8),
        (100, 175.4, "dark", 1.6),
        (102.4, 175.6, "blue", 2.2),
        (105, 176.2, "dark", 1.6),
        (108, 175.6, "red", 2.6),
    ):
        K.mat(m).cbox((x, y, 1.5), (w, 1.5, 1.1))
        K.beam((x - w / 2, y - 0.8, 1.9), (x + w / 2 + 0.8, y - 0.8, 2.7), 0.25)
        K.mat("black")
        [K.tube((x + d, y - 0.85, 1.2), (x + d, y + 0.85, 1.2), 0.42, 12) for d in (-0.6, 0.6)]
    a, b = V(90.8, 179.5, 0), V(150, 190, 0)
    K.mat("concL").beam(a + up * 2.6, b + up * 2.6, 0.5, 5.6)
    crate(K, (162, 186), (30, 7, 5), 0, "roof", 10, False)
    return K.done()
