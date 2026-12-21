"""West side of the pad: black sign/blast wall, white test stand, huts, containers, ramps, yard."""

import math

import numpy as np

from farm import car, crate
from kit import Kit, V, unit


def build():
    K = Kit("GRP_leftside")
    up = V(0, 0, 1)
    W = [(-107.2, 107.4), (-29, 149.5), (-21, 153.4), (-4, 158.0), (38, 167.0), (42.3, 168.2)]
    for i, (a, b) in enumerate(zip(W, W[1:])):
        a, b = V(*a, 0), V(*b, 0)
        d = unit(b - a)
        o = V(d[1], -d[0], 0)
        L = np.linalg.norm(b - a)
        h0 = 6.2 if i < 1 else 4.4
        h1 = 4.4
        K.mat("black").hexa(
            [
                a + o * 0.22,
                b + o * 0.22,
                b - o * 0.22,
                a - o * 0.22,
                a + o * 0.22 + up * h0,
                b + o * 0.22 + up * h1,
                b - o * 0.22 + up * h1,
                a - o * 0.22 + up * h0,
            ]
        )
        n = max(1, round(L / 4.9))
        for j in range(n + 1):
            c = a + (b - a) * j / n
            h = h0 + (h1 - h0) * j / n
            K.beam(c - o * 0.4, c - o * 0.4 + up * h, 0.35, 0.3)
            K.beam(c - o * 2.2, c - o * 0.4 + up * h * 0.75, 0.2)
        K.mat("dark").beam(a + up * (h0 + 0.06), b + up * (h1 + 0.06), 0.6, 0.12)
        K.mat("conc").beam(a + up * 0.25, b + up * 0.25, 0.9, 0.5)
    K.mat("black").prism(
        [(-107.6, 107.6), (-107.1, 107.8), (-102.7, 101.6), (-103.2, 101.4)], 0, [6.2, 6.2, 0.3, 0.3]
    )
    K.beam((-99.5, 51, 2.7), (-126, 74, 2.7), 0.45, 5.4)
    K.prism([(-99.7, 51.3), (-99.3, 50.8), (-95, 56.5), (-95.4, 56.8)], 0, [5.4, 5.4, 0.3, 0.3])
    # test stand: two-tier ring frame, star of trusses, access tower
    c = V(-73.2, 122, 0)

    def A(a, r, z):
        return c + V(r * math.cos(a), r * math.sin(a), z)

    N = 14
    K.mat("white")
    for r, z0, z1, n in ((5.7, 0.9, 4.7, N), (4.1, 0.9, 9.0, 8)):
        for i in range(n):
            a, b = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
            K.tube(A(a, r, z0), A(a, r, z1), 0.12, 8)
            for z in np.linspace(z0, z1, 3 if r > 5 else 4):
                K.beam(A(a, r, z), A(b, r, z), 0.16)
            K.beam(A(a, r, z0), A(b, r, (z0 + z1) / 2), 0.08) if i % 2 else K.beam(
                A(b, r, z0), A(a, r, (z0 + z1) / 2), 0.08
            )
            if r > 5:
                K.beam(A(a, r, z0 + 0.2), A(a, 4.1, z0 + 0.2), 0.14)
                K.beam(A(a, r, z1), A(a, 4.1, z1), 0.14)
                K.tube(A(a, r - 0.9, z0 + 0.3), A(a, r - 0.9, z1 - 0.4), 0.22, 8)
        K.rail([A(2 * math.pi * i / n, r, z1) for i in range(n + 1)], 1.1, 0.04, 2)
    K.mat("steelD").lathe(A(0, 0, 8.95), A(0, 0, 9.05), [(0, 4.1), (1, 4.1)], 8)
    K.mat("white")
    for a in (2.9, 3.3):
        K.truss(
            (A(a, 4, 9), A(3.1, 8, 8.4)),
            (A(a + 0.25, 4, 9), A(3.15, 8, 8.4)),
            (A(a, 4, 7), A(3.1, 8, 7.9)),
            (A(a + 0.25, 4, 7), A(3.15, 8, 7.9)),
            4,
            0.16,
            0.1,
        )
    for i in range(6):
        a = i * math.pi / 3
        K.truss(
            (A(a, 4, 9), A(a, 0.4, 9.6)),
            (A(a + 0.12, 4, 9), A(a + 0.3, 0.4, 9.6)),
            (A(a, 4, 8.2), A(a, 0.4, 8.4)),
            (A(a + 0.12, 4, 8.2), A(a + 0.3, 0.4, 8.4)),
            3,
            0.14,
            0.09,
        )
    K.stair(c + V(2, -6.6, 0.9), c + V(5.6, -3.6, 4.9))
    K.stair(c + V(5.6, 1.6, 4.9), c + V(3.2, 4.6, 9))
    K.rail([c + V(4, 1, 9), c + V(6, 1, 9), c + V(6, 3, 9)], 1.1, 0.04, 1.2)
    for x, y in ((6, 0.8), (6, 3)):
        K.tube(c + V(x, y, 0.3), c + V(x, y, 10), 0.09, 6)
    K.mat("steelD")
    for i in range(6):
        a = i * math.pi / 3 + 0.3
        K.cbox(A(a, 5, 0.45), (1.4, 1.4, 0.9))
    # hut (pitched lid), ramps, two containers, slanted gate panel, spare yard items
    K.frame((-48.6, 118.4, 0), 27)
    K.mat("concL").box((-3.2, -3.6, 0), (3.2, 3.6, 4.2))
    K.mat("steel").add(
        [
            (-3.4, -3.8, 4.2),
            (3.4, -3.8, 4.2),
            (3.4, 3.8, 4.7),
            (-3.4, 3.8, 4.7),
            (-3.4, -3.8, 4.4),
            (3.4, -3.8, 4.4),
            (3.4, 3.8, 4.9),
            (-3.4, 3.8, 4.9),
        ],
        [(4, 5, 6, 7), (3, 2, 1, 0), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)],
    )
    K.mat("steelD").box((3.2, -1, 0), (3.28, 1, 2.4))
    K.frame()
    K.frame((-57.4, 120, 0), 27)
    K.mat("concL").box((-6, -4.2, 0), (3.6, 4.2, 0.5))
    K.mat("conc").box((-6.4, -4.5, 0), (-5.6, 4.5, 1.6))
    K.box((-9.6, -4.5, 0), (-8.9, 4.5, 1.6))
    K.mat("concD").box((-8.9, -4.2, 0), (-6.4, 4.2, 0.1))
    K.frame()
    crate(K, (-44.2, 135), (7.2, 2.5, 2.9), 0, "tan", 27)
    crate(K, (-37.5, 138.6), (7.2, 2.5, 2.9), 0, "tan", 27)
    K.mat("white").slab([(-63.8, 203, 0), (-55, 190.8, 0), (-54.7, 190.6, 3.9), (-63.6, 202.8, 4.7)], 0.4)
    for t in np.linspace(0.05, 0.95, 7):
        p = V(-63.8, 203, 0) * (1 - t) + V(-55, 190.8, 0) * t
        K.mat("steelD").beam(p + V(2.2, 1.6, 0), p + V(0.3, 0.2, 3), 0.15)
    K.mat("white")
    [K.tube((-28 + i * 1.2, 176, 0), (-25.5 + i * 0.5, 176, 13.5), 0.35, 8) for i in range(2)]
    K.tube((-28, 176, 4.5), (-26, 176, 6), 0.18, 6)
    for x, y, a, m, t in ((-31.6, 205, 20, "dark", 1),):
        car(K, x, y, a, m, t)
    K.mat("blue").cbox((-97.5, 104.5, 0.9), (2.2, 1.4, 1.0))
    K.beam((-98, 104, 1.2), (-95.6, 104.6, 1.9), 0.2)
    K.mat("concL").beam((-54, 216, 0.6), (-12, 226, 0.6), 0.5, 1.4)
    K.mat("concD").box((-41, 56, 0.0), (-25, 65, 0.05))
    return K.done()
