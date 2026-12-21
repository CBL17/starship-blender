"""Tank farm + horizontal-tank pit + buildings between the pad and the road.

Plan from the satellite (lean removed), heights from the video."""

import math

import numpy as np

from kit import Kit, V, unit


def vtank(K, x, y, top, r, z0=0.9, legs=True, gn=False, m="white"):
    K.mat(m).tank((x, y, z0), (x, y, top), r, 0.45, 32)
    K.mat("steelD")
    for z in np.arange(z0 + 3, top - 2, 3.05):
        K.lathe((x, y, z - 0.03), (x, y, z + 0.03), [(0, r + 0.015), (1, r + 0.015)], 32, False)
    if legs:
        for i in range(4):
            a = math.pi / 4 + i * math.pi / 2
            K.mat("concD").beam(
                (x + r * 0.8 * math.cos(a), y + r * 0.8 * math.sin(a), 0),
                (x + r * 0.8 * math.cos(a), y + r * 0.8 * math.sin(a), z0 + 1.2),
                0.3,
            )
    K.mat("concL").box((x - r - 0.5, y - r - 0.5, 0), (x + r + 0.5, y + r + 0.5, 0.35))
    K.mat("steel").tube((x, y, top - 0.1), (x, y, top + 0.35), 0.22, 8)
    K.pipe([(x + r + 0.18, y, 0.8), (x + r + 0.18, y, top - 1.2), (x + 0.3, y, top + 0.25)], 0.09, 6)


def crate(K, c, d, z=0, m="white", yaw=0, ribs=True):
    T = K.T.copy()
    K.frame((c[0], c[1], z), yaw)
    K.mat(m).box((-d[0] / 2, -d[1] / 2, 0.12), (d[0] / 2, d[1] / 2, d[2]))
    K.mat("steelD")
    for x in (-d[0] / 2, d[0] / 2):
        for y in (-d[1] / 2, d[1] / 2):
            K.box((x - 0.08, y - 0.08, 0), (x + 0.08, y + 0.08, d[2] + 0.05))
    if ribs:
        K.mat(m)
        n = int(d[0] / 0.32)
        for i in range(n):
            x = -d[0] / 2 + 0.16 + (d[0] - 0.32) * i / max(1, n - 1)
            K.box((x - 0.07, -d[1] / 2 - 0.05, 0.25), (x + 0.07, d[1] / 2 + 0.05, d[2] - 0.15))
    K.T = T


def car(K, x, y, yaw, m="dark", truck=False):
    T = K.T.copy()
    K.frame((x, y, 0), yaw)
    L = 5.6 if truck else 4.6
    prof = [
        (-L / 2, 0.45),
        (L / 2, 0.45),
        (L / 2, 1.0),
        (L / 2 - 1.2, 1.12),
        (L / 2 - 1.9, 1.75),
        (L / 2 - 3.2, 1.8),
    ] + ([(L / 2 - 3.5, 1.1), (-L / 2, 1.1)] if truck else [(-L / 2 + 0.4, 1.6), (-L / 2, 1.0)])
    K.mat(m).extr(prof, -0.92, 0.92, "y")
    K.mat("glass").extr(
        [(L / 2 - 1.25, 1.16), (L / 2 - 1.88, 1.7), (L / 2 - 3.1, 1.74), (L / 2 - 3.1, 1.16)],
        -0.94,
        0.94,
        "y",
    )
    K.mat("black")
    for a in (-L / 2 + 1, L / 2 - 1):
        for s in (-0.8, 0.8):
            K.tube((a, s - 0.12, 0.36), (a, s + 0.12, 0.36), 0.36, 12)
    K.T = T


def build():
    K = Kit("GRP_farm")
    rg = np.random.default_rng(7)
    up = V(0, 0, 1)
    for x, y, t, r in (
        (32.0, 121.4, 22.8, 1.72),
        (37.4, 121.4, 22.8, 1.72),
        (51.0, 123.4, 17.3, 1.42),
        (55.6, 123.5, 17.3, 1.42),
    ):
        vtank(K, x, y, t, r)
    # pit: 5 + 6 horizontal tanks on saddles, ring stiffeners, vent pipework above, 7.8 m blast wall
    A = [
        ((18.6, 68.2), (11.6, 107)),
        ((22.4, 68.8), (15.3, 107.7)),
        ((26.1, 69.5), (19.1, 108.4)),
        ((29.9, 70.2), (22.9, 109.1)),
        ((33.6, 71), (26.7, 109.9)),
    ]
    B = [
        ((43.9, 79.2), (39.2, 103.2)),
        ((47.9, 79.9), (43.2, 104.0)),
        ((51.8, 80.5), (47.1, 104.7)),
        ((55.6, 81.2), (50.9, 105.5)),
        ((59.6, 82), (54.7, 106.3)),
        ((63.3, 82.7), (58.5, 107)),
    ]
    for n, (p, q) in enumerate(A + B):
        r, zc = 1.72, 3.5
        p, q = V(*p, zc), V(*q, zc)
        d = unit(q - p)
        L = np.linalg.norm(q - p)
        a = V(-d[1], d[0], 0)
        K.mat("white").tank(p, q, r, 0.55, 30)
        K.mat("concL")
        for t in np.arange(2.2, L - 1, 3.0):
            K.lathe(p + d * (t - 0.05), p + d * (t + 0.05), [(0, r + 0.04), (1, r + 0.04)], 30, False)
        for t in np.linspace(4, L - 4, 5 if n < 5 else 4):
            c = p + d * t
            K.mat("concD").hexa(
                [
                    c + a * 1.6 - d * 0.3 - up * zc,
                    c - a * 1.6 - d * 0.3 - up * zc,
                    c - a * 1.6 + d * 0.3 - up * zc,
                    c + a * 1.6 + d * 0.3 - up * zc,
                    c + a * 1.5 - d * 0.3 - up * 0.7,
                    c - a * 1.5 - d * 0.3 - up * 0.7,
                    c - a * 1.5 + d * 0.3 - up * 0.7,
                    c + a * 1.5 + d * 0.3 - up * 0.7,
                ]
            )
        o = a * -1.85
        K.mat("pipeB").pipe(
            [
                p + d * 3 + o + up * 1.2,
                p + d * 3 + o + up * 2.5,
                q - d * 1 + o + up * 2.5,
                q + d * 2.2 + o + up * 2.5,
                q + d * 2.6 + o + up * 0.2,
            ],
            0.3,
            10,
        )
        for t in np.linspace(4, L - 2.5, 6):
            c = p + d * t
            K.mat("pipeB").beam(c + o - up * 3.4, c + o + up * 2.9, 0.2)
            K.beam(c + o + up * 2.2, c + a * 0.1 + up * 1.68, 0.14)
            K.mat("steel").tube(c + up * 1.6, c + up * 2.1, 0.2, 8)
            K.cbox(c + o * 0.45 + up * 2.15, (0.35, 0.35, 0.4))
            K.mat("pipeB").pipe([c + up * 2.05, c + o * 0.55 + up * 2.5, c + o + up * 2.5], 0.09, 6)
        K.mat("white").pipe(
            [q - d * 0.2 - up * 0.6, q + d * 1.2 - up * 0.6, q + d * 1.2 - up * 2.6, q + d * 3.2 - up * 2.6],
            0.24,
            8,
        )
        K.mat("red").cbox(q + d * 1.2 - up * 1.5, (0.4, 0.4, 0.5))
    W = [(-9.5, 65.5), (-5.8, 61.8), (68.6, 73.6)]
    K.mat("conc")
    for a, b in zip(W, W[1:]):
        a, b = V(*a, 0), V(*b, 0)
        d = unit(b - a)
        o = V(d[1], -d[0], 0)
        L = np.linalg.norm(b - a)
        K.beam(a + up * 4.1 - o * -0.0, b + up * 4.1, 0.7, 8.2)
        K.beam(a + o * 0.55 + up * 1.2, b + o * 0.55 + up * 1.2, 0.4, 2.4)
        n = max(1, round(L / 3))
        K.mat("concL").panels(
            [
                a + o * 0.36 + up * 2.45,
                b + o * 0.36 + up * 2.45,
                b + o * 0.36 + up * 8.3,
                a + o * 0.36 + up * 8.3,
            ],
            2,
            n,
            0.1,
            0.035,
            0.02,
            2,
        )
        K.mat("conc")
        for i in range(n + 1):
            c = a + (b - a) * i / n - o * 0.7
            K.beam(c, c + up * 7, 0.35, 0.9)
    # white arcs (vapour return) between the banks
    for x, h in ((37.2, 7.4), (39.4, 7.4)):
        K.mat("white").pipe(
            [
                (x + 1.2, 73.8, 0.6),
                (x + 1.0, 74.6, h - 1),
                (x, 77.5, h),
                (x - 0.8, 82, h - 0.8),
                (x - 1.0, 84, 1),
            ],
            0.62,
            14,
            6,
        )
    # E-W main rack + pump skids behind the pit, N-S racks west of the pit
    K.mat("black")
    K.rack((23, 113.6, 0), (63.5, 119.8, 0), 4.2, [3.4, 5.5], 5.2, 0.32, 6, 0.34, 1, ("black", "dark"))
    K.rack((27, 111, 0), (27.5, 104.5, 0), 3.4, [4.2], 3.3, 0.3, 4, 0.25, 2)
    K.rack((-6.3, 75, 0), (-8.6, 113, 0), 6.4, [3.2, 5.9, 8.4], 5.4, 0.36, 7, 0.42, 3)
    for x, y, w, h in ((33, 110, 11.5, 7.2), (44.5, 112.5, 5.6, 5.2), (58.5, 116, 8, 8)):
        K.mat("steelD").box((x - w / 2, y - h / 2, 0.1), (x + w / 2, y + h / 2, 0.5))
        for i in range(int(w / 1.5)):
            u = x - w / 2 + 0.9 + i * 1.5
            for j in range(int(h / 2.2)):
                v = y - h / 2 + 1.1 + j * 2.2
                k = rg.integers(4)
                z = 1.1 + rg.random() * 1.4
                if k == 0:
                    K.mat("dark").tube((u - 0.5, v, 1.1), (u + 0.5, v, 1.1), 0.42, 12)
                    K.mat("steel").tube((u + 0.5, v, 1.1), (u + 0.9, v, 1.1), 0.25, 10)
                elif k == 1:
                    K.mat("white").pipe(
                        [(u, v - 1, 0.8), (u, v - 1, z), (u, v + 1, z), (u, v + 1, 0.6)], 0.17, 8
                    )
                elif k == 2:
                    K.mat("grey").cbox((u, v, 1.2), (0.9, 1.1, 1.5))
                else:
                    K.mat("steel").tank((u, v, 0.5), (u, v, 2.2 + z), 0.4, 0.6, 14)
        K.mat("black").rail(
            [(x - w / 2, y - h / 2, 0.5), (x + w / 2, y - h / 2, 0.5), (x + w / 2, y + h / 2, 0.5)],
            1.1,
            0.035,
            1.6,
        )
    # white-panel building with the recessed, chamfered window bay
    lo = [(42.3, 151.7), (56.6, 153.8), (86.4, 158.1), (94.3, 159.3), (90.6, 179.4), (42.3, 169.4)]
    hi = [
        (42.3, 151.7),
        (56.2, 153.25),
        (60.3, 157.9),
        (79.6, 160.9),
        (85.8, 158.05),
        (94.3, 159.3),
        (90.6, 179.4),
        (42.3, 169.4),
    ]
    K.mat("concL").prism(lo, 0, 5.4)
    K.prism(hi, 5.4, 8.15)
    K.prism(lo, 8.15, 10.1)
    K.mat("white").prism(
        [(x + (0.15 if x < 60 else -0.15), y + (0.15 if y < 165 else -0.15)) for x, y in lo], 10.1, 10.25
    )
    for a, b in zip(lo, lo[1:] + lo[:1]):
        K.mat("white").beam((*a, 10.3), (*b, 10.3), 0.35, 0.45)
    K.mat("glass")
    G = [(56.5, 153.6), (60.4, 157.75), (79.6, 160.75), (85.7, 157.95)]
    for a, b in zip(G, G[1:]):
        K.slab([(*a, 5.5), (*b, 5.5), (*b, 8.1), (*a, 8.1)], 0.15)
    a, b = V(*G[2], 0), V(*G[3], 0)
    o = V(-0.1, -0.25, 0)
    K.mat("concL").add(
        [a + o + up * 5.4, b + o + up * 5.4, b + o + up * 8.15, a + up * 5.4, b + up * 5.4, b + up * 8.15],
        [(0, 1, 2), (5, 4, 3), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)],
    )
    K.mat("black")
    for i in range(18):
        t = i / 17
        p = V(60.4, 157.7, 0) * (1 - t) + V(80, 160.7, 0) * t
        K.beam(p + up * 5.4, p + up * 8.15, 0.32, 0.2)
    K.mat("white").rail([(57, 153.95, 5.4), (82, 157.55, 5.4)], 1.1, 0.05, 1.6, 3)
    K.mat("dark").slab([(58, 153.3, 0), (66, 154.55, 0), (66, 154.55, 3.5), (58, 153.3, 3.5)], 0.3)
    K.beam((57.5, 152.9, 3.7), (66.5, 154.3, 3.7), 1.2, 0.35)
    K.box((73.5, 155.6, 0.6), (75, 156.1, 2.0))
    K.mat("grey").box((86.4, 157.7, 0.8), (87.6, 158.3, 2.0))
    K.box((59, 153, 0), (62, 153.7, 3.2))

    def P(a, b, n):
        return [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(n + 1)]

    for p in P((44, 151.9), (55, 153.1), 6) + P((82, 157.2), (94, 159.2), 6):
        K.mat("conc").beam((p[0], p[1] - 0.02, 0), (p[0], p[1] - 0.02, 10), 0.05)
    # dark gabled shed with AC units along both sides
    K.frame((14.8, 155.4, 0), 11.2)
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
    # low grey-roofed control building with parapet rail, black transformer cubes
    K.frame((24.8, 136.4, 0), 1.2)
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
        K.mat("dark").box((x - 0.6, -5.0, 0), (x + 0.6, -4.85, 2.3))
    for x in (0.5, 6.7):
        K.mat("black").box((x - 2.3, -7.6, 0), (x + 2.3, -5.4, 3.4))
        K.mat("steelD").box((x - 2.1, -7.7, 0.4), (x + 2.1, -7.55, 3))
    K.frame()
    for c, d in (
        ((1, 136.6), (6, 3.4, 3.6)),
        ((1.2, 132.2), (3.5, 3, 3.2)),
        ((-7, 137), (8, 6, 4.6)),
        ((-6, 127.8), (8.5, 6.2, 4.6)),
        ((-7.5, 150.5), (4.5, 9, 4.2)),
    ):
        crate(K, c, d, 0, "black" if d[2] < 4.3 else "roof", 8, False)
        K.mat("steelD").cbox((c[0], c[1], d[2] + 0.35), (2, 1.6, 0.6))
    for c in ((17.6, 119.8), (18.4, 116.4)):
        crate(K, c, (12.4, 2.9, 3.6), 0, "white", 10)
    crate(K, (65.2, 126.2), (12.2, 2.6, 3.2), 0.9, "white", 9)
    for c, d, m, yaw in (((84.4, 103), (9, 4.5, 0.05), "concD", 9), ((72, 104), (8, 5, 0.05), "concD", 9)):
        K.frame((*c, 0), yaw)
        K.mat(m).box((-d[0] / 2, -d[1] / 2, 0), (d[0] / 2, d[1] / 2, d[2]))
        K.frame()
    for x, y, a, m, t in (
        (46.4, 139, 85, "white", 1),
        (49.6, 138.6, 85, "white", 1),
        (38.4, 156.4, 95, "dark", 0),
    ):
        car(K, x, y, a, m, t)
    for i in range(5):
        K.mat("dark").tube((85 + i * 1.9, 155.2 - i * 1.5, 0), (85 + i * 1.9, 155.2 - i * 1.5, 1.3), 0.16, 8)
    for x, y in ((93.5, 155.5 - 3), (95, 152), (96.3, 151.6)):
        K.mat("white").tube((x, y, 0), (x, y, 1.4), 0.18, 8)
    return K.done()
