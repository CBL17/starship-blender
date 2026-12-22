"""Air separation plant north-east of Pad 1: it makes liquid oxygen and nitrogen from air.

Sources, in order of trust:
- NOAA aerial, early 2026 (public domain): outline of the walled pad, the slabs and the roundabout
- RGV Aerial Photography flyovers, used for measuring only: youtube.com/watch?v=KzbZcDtawsE (June 2026),
  mtHQz3vWBh8 and aMT5ist9H6s (October 2026), Rt7zBN98VUQ and krYBoA7eAMc (November and December 2026)
Four of their pictures were solved together against the aerial, which was itself matched to the USDA aerial
of 2024 at 333 ground patches (median 0.65 m). State of October to December 2026, without cranes, vehicles
and scaffolds. Marked "guess" below = not measured."""

import math

import numpy as np

from kit import Kit, V, unit

PAD = 0.9  # top of the walled pad; guess: just above the highest lidar point inside the wall
BELOW = -1.6
SPUR = -22.8  # direction of the western arm with the cooling tower
COLD = 11.5  # direction of the cold boxes, steel frames and pipe rack
# concrete wall round the pad, from the entrance over the western arm to the bend in the north-east
WALL = [
    (445.2, 288.5),
    (368.5, 320.2),
    (375.8, 340.0),
    (417.9, 324.1),
    (439.1, 312.2),
    (446.0, 309.0),
    (449.7, 308.7),
    (453.7, 314.2),
    (462.3, 338.1),
    (453.7, 343.1),
    (461.9, 364.8),
    (508.8, 346.8),
]
# guard rail round the eastern end
RAIL = [
    (508.8, 346.8),
    (525.5, 351.2),
    (534.2, 349.5),
    (540.7, 343.7),
    (544.6, 334.8),
    (543.9, 323.2),
    (541.3, 313.9),
    (534.3, 307.4),
    (518.4, 303.0),
    (504.1, 300.3),
]


def flange(K, p, d, r, n=None):
    """Bolted flange pair with hexagonal nuts, on a pipe of radius r that runs along d."""
    p, d = V(*p), unit(V(*d))
    for s in (-1, 1):
        K.lathe(p + d * s * 0.01, p + d * s * 0.07, [(0, r * 1.38), (1, r * 1.38)], 20)
    K.bolts(p, d, r * 1.22, n or max(8, 4 * round(r * 11)), 0.07, min(0.07, r * 0.22))


def blind(K, p, d, r):
    """Bolted cover on the end of a pipe; d points away from the pipe."""
    p, d = V(*p), unit(V(*d))
    K.lathe(p - d * 0.06, p + d * 0.05, [(0, r * 1.3), (1, r * 1.3)], 24)
    K.bolts(p, d, r * 1.17, max(8, 4 * round(r * 10)), 0.05, 0.06)


def span(K, p, q):
    """Box between any two opposite corners."""
    K.box([min(a, b) for a, b in zip(p, q)], [max(a, b) for a, b in zip(p, q)])


def valve(K, p, d, up, r, lift=0.9):
    """Control valve in a pipe along d: bolted body, yoke and a white actuator on the side `up`."""
    p, d, up = V(*p), unit(V(*d)), unit(V(*up))
    K.mat("steel").lathe(
        p - d * r * 2.2, p + d * r * 2.2, [(0, r), (0.3, r * 1.5), (0.7, r * 1.5), (1, r)], 16
    )
    for s in (-1, 1):
        flange(K, p + d * s * r * 2.3, d, r)
    a = p + up * r * 1.2
    K.mat("steelD").tube(a, a + up * lift * 0.45, r * 0.45, 12)
    for s in (-1, 1):
        q = a + d * s * r * 0.6 + up * lift * 0.4
        K.beam(q, q + up * lift * 0.3, 0.035)
    a = p + up * (r * 1.2 + lift * 0.62)
    k = max(0.13, r * 1.1)
    K.mat("white").tank(a, a + up * max(0.32, k * 2.3), k, 0.35, 18)
    K.mat("steelD").lathe(a + up * 0.03, a + up * 0.07, [(0, k * 1.1), (1, k * 1.1)], 18)


def caged_ladder(K, x, y, z0, z1, out=(0, -1), cage=2.2, w=0.46):
    """Ladder up a wall with a safety cage; `out` points from the wall to the climber."""
    o, t, up = V(*out, 0), V(-out[1], out[0], 0), V(0, 0, 1)
    p = V(x, y, 0) + o * 0.2
    for s in (-1, 1):
        q = p + t * s * w / 2
        K.beam(q + up * z0, q + up * (z1 + 1.1), 0.07, 0.03)
        for z in np.arange(z0 + 0.6, z1, 2.4):
            K.beam(q + up * z, q - o * 0.2 + up * z, 0.05, 0.03)
    for z in np.arange(z0 + 0.3, z1 + 0.1, 0.3):
        K.beam(p - t * w / 2 + up * z, p + t * w / 2 + up * z, 0.028)
    if z1 - z0 < cage + 1:
        return
    ring = [(math.cos(a) * 0.36, math.sin(a) * 0.62) for a in np.linspace(0, math.pi, 8)]
    hoops = np.linspace(z0 + cage, z1 + 1.0, max(2, round((z1 + 1.0 - z0 - cage) / 1.1) + 1))
    for z in hoops:
        pts = [p + t * a + o * b + up * z for a, b in ring]
        for a, b in zip(pts, pts[1:]):
            K.beam(a, b, 0.012, 0.07)
    for a, b in ring[1:-1]:
        q = p + t * a + o * b
        K.beam(q + up * hoops[0], q + up * hoops[-1], 0.045, 0.012, up=o)
        K.beam(
            q + up * hoops[0], q + (t * a + o * (b - 0.3)) * 0.45 + up * (hoops[0] - 0.45), 0.045, 0.012, up=o
        )


def handrail(K, pts, h=1.1, post=1.0, foot=0.28):
    """Two-rail handrail whose posts are bolted to the outside of the platform's edge channel."""
    up = V(0, 0, 1)
    for a, b in zip(pts, pts[1:]):
        a, b = V(*a), V(*b)
        for k in (0.5, 1.0):
            K.beam(a + up * h * k, b + up * h * k, 0.045)
        n = max(1, round(np.linalg.norm(b - a) / post))
        for i in range(n + 1):
            p = a + (b - a) * i / n
            K.beam(p - up * foot, p + up * h, 0.05, 0.03)


def deck(K, x0, x1, y0, y1, z, rail, mat="white", holes=()):
    """Grating platform in a channel frame with toe plates; rail = points of the handrail."""
    K.mat("steelD").box((x0 + 0.02, y0 + 0.02, z - 0.05), (x1 - 0.02, y1 - 0.02, z - 0.01))
    K.mat(mat)
    c = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    for a, b in zip(c, c[1:] + c[:1]):
        K.ibeam((*a, z - 0.17), (*b, z - 0.17), 0.1, 0.3)
    for a, b in zip(rail, rail[1:]):
        K.beam((*a, z + 0.06), (*b, z + 0.06), 0.015, 0.12)
    n = max(1, round((x1 - x0) / 1.3))
    for i in range(1, n):  # joists under the grating
        t = x0 + (x1 - x0) * i / n
        K.beam((t, y0, z - 0.13), (t, y1, z - 0.13), 0.06, 0.16)
    handrail(K, [(*p, z) for p in rail])


def walls(K, at, u0, u1, z1, holes, t=0.3):
    """Concrete wall with openings (u0, u1, z0, z1); at(u, out, z) is the point `out` metres off the face."""
    us = sorted({u0, u1, *(h[0] for h in holes), *(h[1] for h in holes)})
    for a, b in zip(us, us[1:]):
        z = 0.0
        for h in sorted((h for h in holes if h[0] <= a and h[1] >= b), key=lambda h: h[2]):
            if h[2] > z:
                span(K, at(a, 0, z), at(b, -t, h[2]))
            z = h[3]
        if z < z1:
            span(K, at(a, 0, z), at(b, -t, z1))


def ground(K):
    K.frame()
    K.mat("asphalt").prism((WALL + RAIL[1:])[::-1], BELOW, PAD)
    # ramp down to the roundabout
    a, b, c, d = WALL[0], RAIL[-1], (481.0, 270.6), (452.5, 271.3)
    K.hexa([(*p, BELOW) for p in (d, c, b, a)] + [(*d, -0.12), (*c, -0.12), (*b, PAD), (*a, PAD)])
    K.mat("pad").prism([(497.8, 338.4), (506.4, 305.5), (537.9, 313.8), (530.3, 345.9)], PAD, PAD + 0.12)
    K.mat("concL")
    for a, b in zip(WALL, WALL[1:]):
        K.beam((*a, (PAD + BELOW) / 2 + 0.5), (*b, (PAD + BELOW) / 2 + 0.5), 0.4, PAD - BELOW + 1.0)
    K.mat("concD")
    for a, b in zip(WALL, WALL[1:]):  # joints between the cast sections
        a, b = V(*a, 0), V(*b, 0)
        length = np.linalg.norm(b - a)
        for t in np.arange(6, length - 1, 6):
            p = a + (b - a) * t / length
            K.beam(p + V(0, 0, BELOW), p + V(0, 0, PAD + 1.02), 0.12, 0.43)
    K.mat("steelD")
    K.beam((*RAIL[0], PAD + 0.1), (*RAIL[0], PAD + 1), 0.15)
    for a, b in zip(RAIL, RAIL[1:]):
        for z in (0.55, 0.95):
            K.beam((*a, PAD + z), (*b, PAD + z), 0.06, 0.22)
        a, b = V(*a, PAD), V(*b, PAD)
        n = max(1, round(np.linalg.norm(b - a) / 2))
        for i in range(1, n + 1):
            p = a + (b - a) * i / n
            K.beam(p, p + V(0, 0, 1), 0.12)


def louvre(K, at, hole, bays, pitch=0.36):
    """Weather louvre: sloping blades between mullions in a wall opening."""
    u0, u1, z0, z1 = hole
    K.mat("dark")
    n = round((z1 - z0) / pitch)
    for i in range(n):
        z = z0 + (z1 - z0) * i / n
        h = (z1 - z0) / n
        K.slab(
            [at(u0, -0.02, z + 0.02), at(u1, -0.02, z + 0.02), at(u1, -0.2, z + h), at(u0, -0.2, z + h)], 0.03
        )
    for i in range(bays + 1):
        u = u0 + (u1 - u0) * i / bays
        span(K, at(u - 0.035, 0.01, z0), at(u + 0.035, -0.2, z1))
    for z in (z0, z1):
        span(K, at(u0, 0.03, z - 0.04), at(u1, -0.25, z + 0.04))


def intake(K, x, side):
    """Air intake of a compressor: filter house on legs with rows of weather hoods and a duct to the hall."""
    y0, y1, z0, z1 = 15.65, 17.7, 2.3, 5.5
    K.mat("grey").box((x - 1.85, y0, z0), (x + 1.85, y1, z1))
    K.prism([(x - 1.95, y0), (x + 1.95, y0), (x + 1.95, y1 + 0.1), (x - 1.95, y1 + 0.1)], z1, z1 + 0.1)
    K.mat("steel")
    for i in range(4):  # hoods
        z = z0 + 0.05 + i * 0.8
        K.extr(
            [(y1, z + 0.78), (y1 + 0.62, z + 0.36), (y1 + 0.62, z + 0.2), (y1, z + 0.3)], x - 1.85, x + 1.85
        )
    K.mat("steelD")
    for t in (-1.85, -0.6, 0.6, 1.85):  # wall stiffeners
        for z in np.arange(z0 + 0.4, z1, 0.8):
            K.beam((x + t, y0 - 0.03, z), (x + t, y1, z), 0.05)
    for a in (-1.7, 1.7):
        for b in (y0 + 0.15, y1 - 0.15):
            K.ibeam((x + a, b, 0), (x + a, b, z0), 0.16, 0.16)
            K.cbox((x + a, b, 0.02), (0.35, 0.35, 0.04))
        K.beam((x + a, y0 + 0.15, 0.2), (x + a, y1 - 0.15, z0 - 0.1), 0.08)
        K.beam((x + a, y1 - 0.15, 0.2), (x + a, y0 + 0.15, z0 - 0.1), 0.08)
    # transition and duct into the wall of the hall
    K.mat("grey")
    a, b, c = (1.7, 2.5, 5.3), (1.2, 2.2, 4.6), (1.2, 2.2, 4.6)
    for (w0, l0, h0), (w1, l1, h1), p, q in ((a, b, y0, 14.2), (b, c, 14.2, 11.2)):
        K.hexa(
            [(x - w0, p, l0), (x + w0, p, l0), (x + w1, q, l1), (x - w1, q, l1)]
            + [(x - w0, p, h0), (x + w0, p, h0), (x + w1, q, h1), (x - w1, q, h1)]
        )
    K.mat("steelD")
    for y in (14.2, 13.45, 12.7, 11.95):
        for z in (2.2, 4.6):
            K.beam((x - 1.26, y, z), (x + 1.26, y, z), 0.09)
        for s in (-1.23, 1.23):
            K.beam((x + s, y, 2.2), (x + s, y, 4.6), 0.09)
    K.mat("steel")
    s = side * 1.85
    span(K, (x + s, y0 + 0.4, z0 - 0.05), (x + s + side * 0.9, y0 + 1.4, z0))
    handrail(
        K, [(x + s, y0 + 1.4, z0), (x + s + side * 0.9, y0 + 1.4, z0), (x + s + side * 0.9, y0 + 0.4, z0)]
    )
    for y in (y0 + 0.4, y0 + 1.4):
        K.beam((x + s + side * 0.85, y, 0), (x + s + side * 0.85, y, z0), 0.08)
    caged_ladder(K, x + s + side * 0.5, y0 + 0.4, 0, z0, (0, -1), 1.6)


def container(K, p, yaw, length, mat, office=False, opened=False):
    """Shipping container with corrugated sides, corner posts and door gear, or a site office with windows."""
    K.frame((*p, PAD), yaw)
    x, y, h = length / 2, 1.22, 2.6
    K.mat(mat).box((-x + 0.05, -y + 0.05, 0.15), (x - 0.05, y - 0.05, h - 0.03))
    for s in (-1, 1):
        for t in np.arange(-x + 0.3, x - 0.2, 0.28):
            K.cbox((t, s * (y - 0.03), h / 2 + 0.05), (0.14, 0.05, h - 0.3))
        for z in (0.12, h - 0.06):
            K.beam((-x, s * y, z), (x, s * y, z), 0.1, 0.12)
        for t in (-x, x):
            K.beam((t, s * y, 0.05), (t, s * y, h), 0.12)
    for z in (0.12, h - 0.06):
        for t in (-x, x):
            K.beam((t, -y, z), (t, y, z), 0.1, 0.12)
    for t in np.arange(-x + 0.4, x - 0.3, 0.45):
        K.cbox((t, 0, h - 0.02), (0.2, 2 * y - 0.2, 0.03))
    K.mat("steelD")
    for t in (-0.75, -0.25, 0.25, 0.75):  # locking bars
        K.tube((x + 0.05, t, 0.25), (x + 0.05, t, h - 0.15), 0.02, 8)
        K.cbox((x + 0.06, t + 0.1, 1.1), (0.04, 0.25, 0.05))
    if office:
        for t in (-1.6, 1.6):
            K.mat("white").cbox((t, -y - 0.01, 1.6), (1.0, 0.06, 0.9))
            K.mat("glass").cbox((t, -y - 0.03, 1.6), (0.84, 0.06, 0.74))
        K.mat("steel").cbox((0, -y - 0.01, 1.2), (0.95, 0.06, 2.05))
    if opened:  # hatches on the roof and an open door, as on every picture since November
        K.mat("roof")
        for t in (-4.2, -1.6):
            K.cbox((t, 0, h + 0.05), (2.0, 1.9, 0.08))
        K.mat(mat).cbox((x + 0.6, -y, h / 2 + 0.05), (1.2, 0.05, h - 0.3))


def compressor_hall(K):
    """29 x 22.5 m concrete hall. Local x runs north, the pipe rack enters its -y side.

    Openings, panel joints, eaves (8.9 m), parapet (10.5 m), vents and intakes are measured in the aerial photos
    of 7 and 13 December 2026. The slope of the roof and what lies on the north side are guesses."""
    K.frame((482.9, 334.4, PAD), 70.0)
    x, y, eave, top = 14.45, 11.2, 8.85, 10.45

    def south(u, out, z):
        return (-x - out, u, z)

    def east(u, out, z):
        return (u, -y - out, z)

    doors = [(-10.27, -6.84, 0, 4.3), (6.35, 9.8, 0, 4.3)]
    lou_s = [(-10.23, -4.75, 5.35, 8.0), (4.4, 9.9, 5.35, 8.0)]
    lou_e = [(-11.9, -6.3, 2.2, 7.4), (6.1, 11.8, 2.2, 7.5)]
    mouth = (-1.8, 4.5, 0, 6.15)  # the large pipes leave the hall here
    K.mat("black").box((-x + 0.32, -y + 0.32, 0.02), (x - 0.32, y - 0.32, eave - 0.4))
    K.mat("concL")
    walls(K, south, -y, y, top, doors + lou_s)
    walls(K, east, -x + 0.3, x - 0.3, eave, [*lou_e, mouth])
    K.box((-x, y - 0.3, 0), (x, y, top))
    K.box((x - 0.3, -y, 0), (x, y, top))
    K.mat("white").hexa(
        [(-x + 0.3, -y, eave - 0.4), (x - 0.3, -y, eave - 0.4), (x - 0.3, y - 0.3, eave - 0.4)]
        + [(-x + 0.3, y - 0.3, eave - 0.4), (-x + 0.3, -y, eave + 0.02), (x - 0.3, -y, eave + 0.02)]
        + [(x - 0.3, y - 0.3, eave + 0.5), (-x + 0.3, y - 0.3, eave + 0.5)]
    )
    K.mat("steel")  # coping of the parapet, gutter and downpipes
    for a, b in (((-x, -y - 0.04), (-x, y)), ((-x, y), (x, y)), ((x, y), (x, -y - 0.04))):
        K.beam((*a, top + 0.05), (*b, top + 0.05), 0.4 if a[0] != b[0] else 0.42, 0.14)
    K.box((-x + 0.02, -y - 0.2, eave - 0.1), (x - 0.02, -y, eave + 0.08))
    for t in (-13.1, 13.4):
        K.cbox((t, -y - 0.07, eave / 2), (0.12, 0.12, eave - 0.1))
        for z in (1.0, 3.6, 6.2):
            K.cbox((t, -y - 0.05, z), (0.22, 0.12, 0.05))
    for s in (-1, 1):  # plates over the panel joints inside the parapet
        for t in (-3.4, 3.7):
            K.cbox((s * (x - 0.33), t, top - 0.45), (0.05, 0.35, 0.8))
    K.mat("concD")  # joints between the precast panels
    for a, b, c, d in (
        *((t, t, 0, top) for t in (-10.95, -3.5, 3.5, 10.6)),
        *((u, v, 8.12, 8.12) for u, v in ((-10.95, -3.5), (3.5, 10.6))),
        *((u, v, 5.2, 5.2) for u, v in ((-10.95, -3.5), (3.5, 10.6))),
        *((u, u, 0, 5.2) for u in (-6.7, 6.2)),
        (-3.5, 3.5, 6.9, 6.9),
        (-3.5, 3.5, 3.2, 3.2),
    ):
        K.beam(south(a, 0, c), south(b, 0, d), 0.03)
    for a, b, c, d in (
        *((t, t, 0, eave - 0.1) for t in (-12.06, -6.2, -4.46, 5.9, 12.0)),
        *((t, t, 6.15, eave - 0.1) for t in (-1.84, 3.76)),
        (-12.06, -6.2, 7.5, 7.5),
        (5.9, 12.0, 7.6, 7.6),
        (-x, -12.06, 5.2, 5.2),
        (-4.46, -1.84, 5.2, 5.2),
    ):
        K.beam(east(a, 0, c), east(b, 0, d), 0.03)
    for t in np.linspace(-x, x, 7)[1:-1]:
        K.cbox((t, y, top / 2), (0.04, 0.03, top))
    for t in np.linspace(-y, y, 6)[1:-1]:
        K.cbox((x, t, top / 2), (0.03, 0.04, top))
    for h in lou_s:
        louvre(K, south, h, 4)
    for h in lou_e:
        louvre(K, east, h, 4)
    for a, b, _, h in doors:  # roller shutters, a third of the way down
        K.mat("steel")
        for i in range(9):
            span(K, south(a, -0.1, h - 0.16 * i - 0.15), south(b, -0.16, h - 0.16 * i))
        for t in (a, b):
            span(K, south(t - 0.05, 0.02, 0), south(t + 0.05, -0.2, h))
    K.mat("glass")  # north end, from the older flyovers: roller door, window bands and a door
    for c, d in (
        ((-9.1, 1.85), (3.8, 3.7)),
        ((-8.4, 5.4), (5.7, 1.5)),
        ((7.3, 6.8), (5.8, 1.8)),
        ((9.9, 1.1), (1, 2.2)),
    ):
        K.cbox((x, *c), (0.08, *d))
    # railing along the eaves, with a yellow gate at the head of the ladder
    K.mat("steel")
    for a, b in ((-x + 0.3, -3.4), (-2.6, x - 0.3)):
        for z in (0.12, 1.05):
            K.beam((a, -y + 0.05, eave + z), (b, -y + 0.05, eave + z), 0.05)
        n = round((b - a) / 0.12)
        for i in range(n + 1):
            t = a + (b - a) * i / n
            thick = 0.05 if i % 10 == 0 else 0.018
            K.beam((t, -y + 0.05, eave + (0 if i % 10 == 0 else 0.12)), (t, -y + 0.05, eave + 1.05), thick)
    K.mat("steelD")
    for t in (-3.28, -2.72):  # ladder with walk-through side rails
        K.beam((t, -y - 0.45, 0.3), (t, -y - 0.45, eave + 1.2), 0.07, 0.04)
        K.beam((t, -y - 0.45, eave + 1.2), (t, -y + 0.1, eave + 1.2), 0.05)
        K.beam((t, -y + 0.1, eave + 1.2), (t, -y + 0.1, eave), 0.05)
        for z in (1.5, 3.9, 6.3, 8.4):
            K.beam((t, -y - 0.45, z), (t, -y, z), 0.05)
    for z in np.arange(0.5, eave + 0.1, 0.3):
        K.beam((-3.28, -y - 0.45, z), (-2.72, -y - 0.45, z), 0.03)
    K.cbox((-3.0, -y - 0.17, eave + 0.1), (0.62, 0.5, 0.05))
    K.mat("yellow")
    for z in (0.55, 1.0):
        K.beam((-3.3, -y + 0.12, eave + z), (-2.7, -y + 0.12, eave + z), 0.05)
    # five tall exhaust stacks with a bar across the mouth, and two ribbed hatches
    for a, b in ((2.25, 7.05), (2.2, 2.27), (2.2, -2.41), (-2.05, 2.25), (-2.0, -2.47)):
        z = eave + 0.02 + (b + y) / (2 * y) * 0.48
        p = V(a, b, z)
        K.mat("steel").cbox(p + V(0, 0, 0.12), (1.55, 1.55, 0.26))
        K.lathe(
            p,
            p + V(0, 0, 3.2),
            [(0.05, 0.6), (0.78, 0.6), (0.8, 0.67), (1, 0.67), (1, 0.62), (0.82, 0.58)],
            28,
            False,
        )
        for h in (0.7, 1.35, 2.0, 2.5):
            K.lathe(p + V(0, 0, h), p + V(0, 0, h + 0.06), [(0, 0.635), (1, 0.635)], 28)
        K.mat("black").tube(p + V(0, 0, 2.62), p + V(0, 0, 2.66), 0.58, 28)
        K.mat("steelD").beam(p + V(-0.44, -0.44, 3.0), p + V(0.44, 0.44, 3.0), 0.05, 0.3)
    arc = [(math.cos(a) * 1.05, 0.12 + math.sin(a) * 0.5) for a in np.linspace(0, math.pi, 9)]
    for a, b in ((6.75, -6.0), (-6.5, -6.0)):
        z = eave + 0.1
        K.mat("steel").box((a - 1.2, b - 1.1, z - 0.1), (a + 1.2, b + 1.1, z + 0.12))
        K.mat("grey").extr([(b + u, z + w) for u, w in arc], a - 1.15, a + 1.15)
        K.mat("steel")
        for t in np.linspace(a - 1.12, a + 1.12, 6):
            K.extr([(b + u * 1.03, z + w * 1.05) for u, w in arc], t - 0.03, t + 0.03)
    # low annex and the two air intakes on the west side
    K.mat("concL").box((8.7, y, 0), (x, 18.1, 3.8))
    K.mat("white").box((8.9, y, 3.8), (x - 0.2, 17.9, 3.9))
    K.mat("concL")
    for a, b in (((8.7, y), (8.7, 18.1)), ((8.7, 18.1), (x, 18.1)), ((x, 18.1), (x, y))):
        K.beam((*a, 4.0), (*b, 4.0), 0.25, 0.5)
    intake(K, -7.6, -1)
    intake(K, 5.9, -1)
    # manholes in the yard behind the hall
    for a, b in ((-1.8, 25.6), (2.6, 22.4), (4.9, 20.6)):
        K.mat("concL").box((a - 1.5, b - 1.3, 0), (a + 1.5, b + 1.3, 0.3))
        K.mat("rust").tube((a, b, 0.3), (a, b, 0.36), 0.5, 24)
    container(K, (459.1, 349.7), 69.3, 6.06, "grey")
    container(K, (463.3, 360.6), 69.3, 7.3, "grey", office=True)
    container(K, (467.4, 319.2), -20.0, 12.19, "beach", opened=True)


def ribbed_box(K, w, d, h, ribs, mat="white"):
    """White insulated casing with horizontal stiffeners."""
    K.mat("white").box((-w / 2, -d / 2, 0), (w / 2, d / 2, h))
    K.mat(mat)
    for z in ribs:
        K.box((-w / 2 - 0.15, -d / 2 - 0.15, z - 0.09), (w / 2 + 0.15, d / 2 + 0.15, z + 0.09))


def cold_boxes(K):
    # distillation column casing, 46 m tall
    K.frame((504.8, 317.8, PAD), COLD - 0.6)
    w, d, h = 4.9, 5.2, 45.8
    ribbed_box(K, w, d, h, np.arange(2.0, h - 1, 2.0))
    K.mat("steelD")
    levels = [5.0, 9.9, 14.8, 19.7, 24.3, 28.8, 33.0, 37.2, 41.4]
    for i, z in enumerate(levels):  # platforms on the south side; their heights are spread evenly, guess
        y0, y1 = -d / 2 - 1.2, -d / 2
        K.mat("grey").box((-w / 2 - 0.9, y0, z - 0.1), (w / 2, y1, z))
        K.mat("steel").rail(
            [(w / 2, y1, z), (w / 2, y0, z), (-w / 2 - 0.9, y0, z), (-w / 2 - 0.9, y1, z)], 1.1, 0.03, 2
        )
        for t in (-w / 2, w / 2 - 0.2):
            K.beam((t, y0 + 0.1, z - 0.12), (t, y1, z - 1.2), 0.1)
        up = (levels + [h])[i + 1] - z
        K.ladder((-0.9 if i % 2 else 0.9, y1 - 0.25, z), up + 1)
    K.ladder((0.9, -d / 2 - 0.25, 0), levels[0] + 1)
    top = [
        (-w / 2, -d / 2, h),
        (w / 2, -d / 2, h),
        (w / 2, d / 2, h),
        (-w / 2, d / 2, h),
        (-w / 2, -d / 2, h),
    ]
    K.rail(top, 1.1, 0.03, 2)
    K.mat("steelD").tube((-w / 2 + 0.55, -d / 2 + 0.55, h), (-w / 2 + 0.55, -d / 2 + 0.55, h + 1.2), 0.34, 12)
    # second cold box, 20 m
    K.frame((517.8, 313.3, PAD), COLD + 0.3)
    w, d, h = 7.4, 6.8, 19.6
    ribbed_box(K, w, d, h, [2.4, 5.0, 7.5, 10.1, 12.5, 14.9], "concL")
    K.mat("steelD")
    for x, y in ((-2.0, -0.8), (1.8, 2.1), (1.8, 0.3)):
        K.tube((x, y, h), (x, y, h + 0.4), 0.27, 12)
    K.mat("steel").tube((-w / 2, 1.1, 17.2), (-w / 2 - 1.4, 1.1, 17.2), 0.3, 12)
    flange(K, (-w / 2 - 1.4, 1.1, 17.2), (1, 0, 0), 0.3)
    # lower casing behind it with an open steel top and the large pale pipe
    K.mat("white").box((-2.9, d / 2, 0), (3.35, d / 2 + 4.9, 9.9))
    K.box((-3.02, d / 2, 6.25), (3.47, d / 2 + 5.02, 6.4))
    y0, y1 = d / 2 + 0.25, d / 2 + 4.75
    for x in (-2.75, 0.25, 3.2):
        for y in (y0, y1):
            K.beam((x, y, 9.9), (x, y, 14.5), 0.23)
        K.beam((x, y0, 14.5), (x, y1, 14.5), 0.23)
    for y in (y0, y1):
        for z in (12.2, 14.5):
            K.beam((-2.75, y, z), (3.2, y, z), 0.23)
        K.beam((-2.75, y, 9.9), (0.25, y, 12.2), 0.14)
        K.beam((3.2, y, 9.9), (0.25, y, 12.2), 0.14)
    K.mat("grey").box((-2.75, y0, 12.1), (3.2, y1, 12.2))
    K.mat("steel").rail(
        [(3.2, y0, 12.2), (3.2, y1, 12.2), (-2.75, y1, 12.2), (-2.75, y0, 12.2)], 1.1, 0.03, 2
    )
    K.mat("concL").pipe(
        [(-1.8, y1 - 0.8, 9.9), (-1.8, y1 - 0.8, 15.7), (-0.4, y0 + 0.8, 15.7), (1.1, y0 + 0.8, 13)],
        0.42,
        14,
        1.6,
    )
    K.frame()
    # braces from the column to the second box and to the steel frame, all measured
    K.mat("white")
    box, tie, frame = (514.7, 309.6, 20.6), (513.7, 315.9, 20.6), (511.0, 332.3, 11.5)
    for a, b, r in (
        ((507.7, 315.8, 27.9), box, 0.29),
        ((506.7, 320.8, 27.9), frame, 0.29),
        ((507.7, 315.8, 23.3), tie, 0.17),
        (tie, (509.1, 326.6, 20.4), 0.15),
        ((506.7, 320.8, 23.3), (509.1, 326.6, 20.4), 0.15),
        (box, (507.6, 315.9, 13.6), 0.15),
    ):
        K.tube(a, b, r, 12)
        for p in (a, b):
            K.cbox(p, (0.5, 0.5, 0.7))
    # liquid tank and the finned vaporizer beside the column
    x, y = 506.7, 309.2
    K.mat("white").tank((x, y, PAD + 0.7), (x, y, PAD + 11.2), 1.55, 0.45, 24)
    for a in (45, 135, 225, 315):
        q = V(x + 1.3 * math.cos(math.radians(a)), y + 1.3 * math.sin(math.radians(a)), PAD)
        K.beam(q, q + V(0, 0, 1.7), 0.23)
    K.mat("steel")
    for i in range(3):
        for j in range(4):
            x, y = 510.8 + i * 0.65, 306.8 + j * 0.65
            K.cbox((x, y, PAD + 3.4), (0.53, 0.05, 5.5))
            K.cbox((x, y, PAD + 3.4), (0.05, 0.53, 5.5))
    for z in (0.55, 6.2):
        K.mat("steelD").cbox((511.45, 307.8, PAD + z), (2.1, 2.75, 0.15))


def frame_bay(K, w, d, h, nx, ny, w0=0.32):
    """White braced steel frame, open on top."""
    xs, ys = np.linspace(-w / 2, w / 2, nx + 1), np.linspace(-d / 2, d / 2, ny + 1)
    K.mat("white")
    for x in xs:
        for y in (ys[0], ys[-1]):
            K.ibeam((x, y, 0), (x, y, h), w0, w0)
    for y in ys[1:-1]:
        for x in (xs[0], xs[-1]):
            K.ibeam((x, y, 0), (x, y, h), w0, w0)
    for x in xs:
        K.ibeam((x, ys[0], h), (x, ys[-1], h), 0.27, 0.38)
    for y in ys:
        K.ibeam((xs[0], y, h), (xs[-1], y, h), 0.27, 0.38)
    for a, b in ((0, 1), (-1, -2)):  # plan bracing in the end bays
        K.beam((xs[a], ys[0], h), (xs[b], ys[-1], h), 0.17)
        K.beam((xs[b], ys[0], h), (xs[a], ys[-1], h), 0.17)
    for y in (ys[0], ys[-1]):
        K.beam((xs[0], y, h / 2), (xs[-1], y, h / 2), 0.21)
        for a, b in ((0, 1), (-1, -2)):
            K.beam((xs[a], y, 0.2), (xs[b], y, h / 2), 0.18)
            K.beam((xs[b], y, h / 2), (xs[a], y, h), 0.18)
    for x in (xs[0], xs[-1]):
        K.beam((x, ys[0], h / 2), (x, ys[-1], h / 2), 0.21)
        K.beam((x, ys[0], 0.2), (x, ys[1], h / 2), 0.18)
        K.beam((x, ys[-1], 0.2), (x, ys[-2], h / 2), 0.18)


def frames(K):
    """The two white steel frames. Their outlines are measured, the equipment inside is a guess."""
    K.frame((513.6, 327.8, PAD), COLD)
    w, d, h = 12.0, 10.4, 10.3
    frame_bay(K, w, d, h, 3, 3)
    for z in (3.5, 7.0):
        K.mat("grey").box((-w / 2 + 0.2, d / 2 - 2.4, z - 0.1), (w / 2 - 0.2, d / 2 - 0.2, z))
        K.box((-w / 2 + 0.2, -d / 2 + 0.2, z - 0.1), (-w / 2 + 2.4, d / 2 - 2.4, z))
        y = d / 2 + 0.1
        K.mat("steel").rail([(-w / 2, y, z), (w / 2, y, z)], 1.1, 0.03, 2)
    for x in (-w / 2 + 0.5, w / 2 - 1.1):
        K.ladder((x, d / 2 + 0.35, 0), 8.1)
    K.mat("white")
    for x, r, top in ((-3.5, 0.77, 8.8), (-0.45, 0.95, 9.4), (3.2, 0.7, 8.1)):
        K.tank((x, -1.2, 0.5), (x, -1.2, top), r, 0.5, 20)
    K.mat("concL")
    for pts in (
        [(-3.5, -1.2, 8.7), (-3.5, -1.2, 9.8), (-0.45, -1.2, 9.8), (-0.45, 2.8, 9.8), (-0.45, 2.8, 3.8)],
        [(3.2, -1.2, 8.0), (3.2, -1.2, 9.5), (3.2, 3.1, 9.5), (3.2, 3.1, 2.3)],
        [(-4.9, -3.5, 4.4), (-4.9, 1.5, 4.4), (4.9, 1.5, 4.4), (4.9, -3.5, 4.4)],
    ):
        K.pipe(pts, 0.3, 14, 1.6)
    K.mat("steelD")
    for i in range(4):
        K.tank((-4.3 + i * 2.75, -4.3, 1.1), (-2.5 + i * 2.75, -4.3, 1.1), 0.53, 0.5, 16)
    # valve frame between the two purifiers
    K.frame((528.6, 328.5, PAD), COLD)
    frame_bay(K, 6.1, 14.3, 5.6, 1, 4, 0.26)
    for y in (-5.3, -1.75, 1.75, 5.3):
        K.mat("white").pipe([(-2.3, y, 1.2), (-2.3, y, 4.7), (2.3, y, 4.7), (2.3, y, 1.2)], 0.26, 12, 1.6)
        K.mat("steelD").tube((0, y, 4.3), (0, y, 5.15), 0.38, 12)
        K.mat("steel")
        flange(K, (-1.1, y, 4.7), (1, 0, 0), 0.26)
        flange(K, (1.1, y, 4.7), (1, 0, 0), 0.26)
    K.mat("concL")
    for x in (-1.7, 1.7):
        K.tube((x, -6.9, 1.7), (x, 6.9, 1.7), 0.34, 14)
    K.mat("white")
    for x, y, z in ((-6.7, -7.0, 10.3), (-5.8, -4.1, 8.4), (-6.7, 4.4, 9.6)):  # silencers
        K.tube((x, y, 0), (x, y, z - 3), 0.21, 12)
        K.tube((x, y, z - 3), (x, y, z), 0.38, 14)
    K.frame()


def absorbers(K):
    """Two insulated air purifiers with their top and bottom pipes."""
    for (x, y), top, s in (((527.4, 338.4), 9.8, 1), ((531.6, 318.2), 9.2, -1)):
        z0, z1, r = PAD + 0.9, PAD + top, 2.0
        K.mat("grey").tank((x, y, z0), (x, y, z1), r, 0.42, 32)
        K.mat("steelD").lathe((x, y, PAD), (x, y, z0 + 0.9), [(0, r * 0.98), (1, r * 0.98)], 32, False)
        for z in (2.6, 5.0, 7.5):
            K.lathe((x, y, PAD + z), (x, y, PAD + z + 0.07), [(0, r * 1.012), (1, r * 1.012)], 32, False)
        K.mat("white").tube((x, y, z1 - 0.05), (x, y, z1 + 0.1), 0.57, 20)
        K.mat("steel")
        a, b = V(x, y, z1), V(x - 2.6, y - s * 2.5, z1 + 1)
        K.pipe([a, a + V(0, 0, 1), b, V(b[0], b[1], PAD + 2.3)], 0.38, 16, 1.7)
        flange(K, (x, y, z1 + 0.3), (0, 0, 1), 0.38)
        z = PAD + 1.45
        K.pipe(
            [(x + 1.5, y, z), (x + 4.1, y, z), (x + 4.1, y - s * 4.6, z), (x + 2.0, y - s * 4.6, z)],
            0.46,
            16,
            1.7,
        )
        flange(K, (x + 2.3, y, z), (1, 0, 0), 0.46)
    # wide duct over the frames to the lower casing
    z = PAD + 12.6
    K.pipe(
        [(515.6, 323.4, z), (515.4, 326.3, z), (525.1, 326.0, z), (525.1, 326.0, PAD + 1.9)], 0.46, 16, 1.7
    )


def rack(K):
    """Galvanised pipe rack from the compressor hall along the north side of the frames."""
    K.frame((510.1, 335.4, PAD), COLD)
    w, h = 3.5, 5.8
    K.mat("steel")
    for x in np.linspace(-10.5, 10.5, 6):
        for y in (-w / 2, w / 2):
            K.ibeam((x, y, 0), (x, y, h), 0.25, 0.25)
            K.cbox((x, y, 0.04), (0.5, 0.5, 0.08))
        for z in (3.8, h):
            K.ibeam((x, -w / 2, z), (x, w / 2, z), 0.22, 0.27)
    for y, z, r, x1 in (
        (-1.3, h, 0.34, 9.2),
        (-0.4, h, 0.18, 11.8),
        (0.3, h, 0.23, 11.8),
        (1.05, h, 0.25, 9.9),
        (1.5, h, 0.07, 11.8),
        (-1.1, 3.8, 0.29, 6.1),
        (-0.1, 3.8, 0.17, 11.5),
        (0.85, 3.8, 0.21, 11.5),
    ):
        zc, x0 = z + 0.14 + r, -16.5 + 0.61 * y  # ends just inside the wall of the hall
        K.mat("grey").tube((x0, y, zc), (x1, y, zc), r, 14)
        for t in np.arange(x0 + 4, x1, 4.6):
            K.lathe((t - 0.04, y, zc), (t + 0.04, y, zc), [(0, r * 1.06), (1, r * 1.06)], 14, False)
        flange(K, (x1, y, zc), (1, 0, 0), r)
    # drops into the frame on one side and to the ground vessel on the other
    for x, r in ((-6.9, 0.23), (-2.3, 0.27), (3.1, 0.23)):
        K.pipe([(x, -0.2, h + 0.4), (x, -3.4, h + 0.4), (x, -3.4, 2.3)], r, 14, 1.6)
    for x in (-4.4, 0.6):
        K.pipe([(x, 0.3, h + 0.4), (x, 3.2, h + 0.4), (x, 3.2, 1.3)], 0.18, 12, 1.6)
    K.mat("white").tank((-5.1, 3.2, 0.95), (1.3, 3.2, 0.95), 0.47, 0.4, 20)
    K.mat("steelD")
    for x in (-3.8, 0.0):
        K.cbox((x, 3.2, 0.28), (0.25, 0.8, 0.56))


def electrical(K):
    """Dark electrical building on the western arm, its transformers and the new concrete building."""
    K.frame((417.6, 306.2, PAD), -24.2)
    x, y, h = 10.4, 4.0, 3.9
    K.mat("dark").box((-x, -y, 0.4), (x, y, h - 0.2))
    K.mat("roof").box((-x - 0.12, -y - 0.12, h - 0.2), (x + 0.12, y + 0.12, h))
    K.mat("concD").box((-x, -y, 0), (x, y, 0.4))
    K.mat("black")
    for t in np.arange(-x + 1.7, x, 1.7):
        for s in (-1, 1):
            K.cbox((t, s * y, 2.0), (0.04, 0.04, 3.2))
    for t in (-7, 6.2):
        K.mat("grey").cbox((t, y, 1.5), (1.0, 0.06, 2.1))
    K.mat("steel").stair((x + 2.3, -2.0, 0), (x + 0.15, -2.0, 0.8))
    K.mat("concL").box((-5.0, y + 0.9, 0), (7.3, y + 4.3, 0.15))
    for t in (-2.9, 1.1, 5.1):  # three transformers with radiators
        c = y + 2.6
        K.mat("dark").box((t - 0.85, c - 0.75, 0.2), (t + 0.85, c + 0.75, 1.9))
        for i in np.linspace(-0.7, 0.7, 7):
            for s in (-1, 1):
                K.cbox((t + i, c + s * 1.02, 1.1), (0.05, 0.46, 1.3))
        K.mat("grey")
        for i in (-0.45, 0, 0.45):
            K.tube((t + i, c, 1.9), (t + i, c, 2.4), 0.08, 8)
    # concrete building finished in November, seen from the ground and from above; size is a guess
    K.frame((432.4, 301.3, PAD), -24.2)
    a, b, h = 3.8, 3.7, 4.3
    K.mat("concL").box((-a, -b, 0), (a, b, h))
    for p, q in (((-a, -b), (a, -b)), ((a, -b), (a, b)), ((a, b), (-a, b)), ((-a, b), (-a, -b))):
        K.beam((*p, h + 0.25), (*q, h + 0.25), 0.25, 0.6)
    K.mat("glass")
    for t in (-1.6, 0.6, 2.6):
        K.cbox((t, b, 2.4), (1.2, 0.08, 0.9))
        K.cbox((a, t - 0.4, 2.4), (0.08, 1.2, 0.9))
    K.cbox((-3.0, b, 1.05), (0.9, 0.08, 2.1))


def fan_unit(K, x, y, z):
    """Factory-made cooler, 11 m long, with two rows of eight fans."""
    w, d, h = 10.9, 2.9, 3.3
    K.mat("dark").box((x - w / 2, y - d / 2 + 0.27, z + 0.7), (x + w / 2, y + d / 2 - 0.27, z + h - 0.27))
    K.mat("steelD").box((x - w / 2, y - d / 2, z + h - 0.27), (x + w / 2, y + d / 2, z + h))
    pitch = w / 8
    for i in range(9):
        t = x - w / 2 + i * pitch
        for s in (-1, 1):
            K.beam((t, y + s * d / 2, z), (t, y + s * d / 2, z + 1.5), 0.1)
            K.beam((t, y + s * d / 2, z + 1.5), (t, y + s * (d / 2 - 0.23), z + h - 0.27), 0.08)
    for s in (-1, 1):
        K.beam((x - w / 2, y + s * d / 2, z + 1.5), (x + w / 2, y + s * d / 2, z + 1.5), 0.1)
    for i in range(8):
        for s in (-1, 1):
            p = V(x - w / 2 + (i + 0.5) * pitch, y + s * 0.67, z + h)
            K.mat("steel").lathe(
                p, p + V(0, 0, 0.23), [(0, 0.63), (1, 0.61), (1, 0.54), (0.1, 0.52)], 16, False
            )
            K.mat("black").tube(p + V(0, 0, 0.02), p + V(0, 0, 0.05), 0.54, 16)
            K.tube(p + V(0, 0, 0.05), p + V(0, 0, 0.17), 0.12, 8)


def cooling_tower(K):
    """Raised concrete deck with four fan coolers behind tall walls. Local x runs south-east."""
    K.frame((389.9, 322.3, PAD), SPUR)
    x, y, deck, top = 12.5, 7.5, 3.9, 7.4
    K.mat("concL").box((-x, -y, deck - 0.4), (x, y, deck))
    K.box((-x, -y, 0), (x, y, 0.12))
    K.mat("steel")
    xs = np.linspace(-x, x, 7)
    for t in xs:
        for s in (-1, 0, 1):
            K.ibeam((t, s * (y - 0.25), 0), (t, s * (y - 0.25), deck - 0.4), 0.27, 0.27)
        K.ibeam((t, -y, deck - 0.6), (t, y, deck - 0.6), 0.23, 0.38)
    # south-west side: precast panels between posts, the two northern bays open below the deck
    for i, (a, b) in enumerate(zip(xs, xs[1:])):
        z0 = 2.8 if i < 2 else 0.0
        n = 2 if i < 2 else 4
        for k in range(n):
            u, v = z0 + (top - z0) * k / n, z0 + (top - z0) * (k + 1) / n
            K.mat("dark" if i < 2 else "conc" if k < 2 else "concD")
            K.box((a + 0.12, -y - 0.23, u + 0.02), (b - 0.12, -y - 0.08, v - 0.02))
    K.mat("concL")
    for t in xs:
        K.cbox((t, -y - 0.15, top / 2 + 0.08), (0.25, 0.32, top + 0.16))
    # south-east side: dark ribbed sheet in two lifts
    for z0, z1 in ((0.1, deck - 0.1), (deck + 0.1, top)):
        K.mat("dark").box((x + 0.08, -y, z0), (x + 0.2, y, z1))
        K.mat("black")
        for t in np.arange(-y + 0.3, y, 0.46):
            K.cbox((x + 0.21, t, (z0 + z1) / 2), (0.04, 0.1, z1 - z0))
    K.mat("white").cbox((x + 0.2, 0, deck), (0.12, 2 * y, 0.13))
    K.mat("steel").stair((x + 1.0, y - 4.6, 0), (x + 1.0, y + 0.4, deck))
    K.rail([(-x, -y, deck), (-x, y, deck), (x, y, deck)], 1.1, 0.03, 2)
    for a, b in ((-6.9, -3.4), (5.3, -3.5), (-6.8, 4.6), (5.6, 4.5)):
        fan_unit(K, a, b, deck)
    # supply and return headers under the deck; route is a guess
    K.mat("steel")
    for s in (-0.8, 0.8):
        K.pipe([(x - 1.5, s, deck - 1.2), (-x - 0.9, s, deck - 1.2), (-x - 0.9, s, 0.3)], 0.3, 14, 1.6)


def build():
    K = Kit("GRP_asu")
    ground(K)
    compressor_hall(K)
    cold_boxes(K)
    frames(K)
    absorbers(K)
    rack(K)
    electrical(K)
    cooling_tower(K)
    K.frame()
    return K.done()
