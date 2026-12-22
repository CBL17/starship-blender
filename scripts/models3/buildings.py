"""Buildings of Pad 2 between the tank farm, the west yard and the highway wall: the white-panel hall with
its window bay, the long black building, the low control building, the equipment cubes, and the block building
with the wash bay beside it.

The hall's window side was fitted to frames 300, 500 and 700 of the video."""

import numpy as np

from farm import GRADE, UP, crate
from kit import Kit, V, unit


def hall(K):
    """White-panel building with the recessed, chamfered window bay, fitted to frames 300, 500, 700."""
    K.T = np.array([[0.98, 0, 0, 1.9], [0, 1, 0, -4.0], [0, 0, 1, 0.7], [0, 0, 0, 1.0]])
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
    # the wall above the windows steps back as well, 2 m against 4 m
    top = [*hi[:2], (59.4, 156.2), (78.2, 158.9), *hi[4:]]
    K.mat("concL").prism(lo, -0.7, 5.4)
    K.prism(hi, 5.4, 7.65)
    K.prism(top, 7.65, 10.1)
    K.mat("white").prism(
        [(x + (0.15 if x < 60 else -0.15), y + (0.15 if y < 165 else -0.15)) for x, y in top], 10.1, 10.25
    )
    for a, b in zip(top, top[1:] + top[:1]):
        K.mat("white").beam((*a, 10.3), (*b, 10.3), 0.35, 0.45)
    K.mat("glass")
    G = [(56.5, 153.6), (60.4, 157.75), (79.6, 160.75), (85.7, 157.95)]
    for a, b in zip(G, G[1:]):
        K.slab([(*a, 5.5), (*b, 5.5), (*b, 7.6), (*a, 7.6)], 0.15)
    a, b = V(*G[2], 0), V(*G[3], 0)
    o = V(-0.12, -0.27, 0)
    K.mat("white")  # three lit panels at the start of the slanted end
    for u, v in ((0.05, 0.13), (0.2, 0.28), (0.35, 0.43)):
        c, d = a + (b - a) * u + o, a + (b - a) * v + o
        K.slab([c + UP * 5.5, d + UP * 5.5, d + UP * 7.6, c + UP * 7.6], 0.05)
    K.mat("black")
    for i in range(18):
        t = i / 17
        p = V(60.4, 157.7, 0) * (1 - t) + V(80, 160.7, 0) * t
        K.beam(p + UP * 5.4, p + UP * 7.65, 0.32, 0.2)
    # terrace slab in front of the windows, standing out over the door, with brackets along its edge
    F = V(63.4, 154.78, 0)
    g = unit(V(29.8, 4.3, 0))
    n = V(g[1], -g[0], 0)

    def at(s, o, z):
        return F + g * s + n * o + UP * z

    K.mat("white").hexa(
        [at(s, o, z) for z in (4.66, 5.5) for s, o in ((0, 0.9), (19, 0.12), (19, -0.5), (0, -0.5))]
    )
    for i in range(23):
        s = 0.4 + 0.82 * i
        K.mat("dark").cbox(at(s, 0.8 - 0.041 * s, 5.6), (0.14, 0.14, 0.24))
    # door under the slab's west end, and a beam over it that is always in shade
    K.mat("dark").hexa(
        [at(s, o, z) for z in (-0.7, 4.0) for s, o in ((3.3, 0.06), (6.6, 0.06), (6.6, -0.3), (3.3, -0.3))]
    )
    K.mat("steelD")
    for i in range(7):
        K.beam(at(3.35, 0.08, 0.2 + 0.55 * i), at(6.55, 0.08, 0.2 + 0.55 * i), 0.03, 0.04)
    K.mat("black").beam(at(0.1, 0.3, 4.35), at(6.7, 0.3, 4.35), 0.6, 0.6)
    s = 13.7  # exhaust and switch box
    K.mat("dark").tube(at(s, -0.1, 0.77), at(s, 0.12, 0.77), 0.6, 8)
    K.mat("black").tube(at(s, 0.1, 0.77), at(s, 0.14, 0.77), 0.46, 8)
    K.mat("grey").box((87.8, 158.0, 0.75), (88.75, 158.6, 1.75))
    K.box((59, 153, -0.7), (62, 153.7, 3.2))

    def P(a, b, n):
        return [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(n + 1)]

    for p in P((44, 151.9), (55, 153.1), 6) + P((82, 157.2), (94, 159.2), 6):
        K.mat("conc").beam((p[0], p[1] - 0.02, -0.7), (p[0], p[1] - 0.02, 10), 0.05)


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
    """Bollards by the hall's east corner."""
    for x, y in ((90.6, 156.0), (91.3, 152.5), (91.9, 149.6), (92.6, 147.1), (93.4, 145.2)):
        K.mat("dark").tube((x, y, 0), (x, y, 1.3), 0.16, 8)
    for x, y in ((96.6, 150.4), (97.6, 151.0), (98.5, 150.9)):
        K.mat("white").tube((x, y, 0), (x, y, 1.4), 0.18, 8)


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
    hall(K)
    bollards(K)
    black_building(K)
    control_building(K)
    equipment_cubes(K)
    building_and_wash_bay(K)
    return K.done()
