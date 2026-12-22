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


def caged_ladder(K, x, y, z0, z1, out=(0, -1), cage=2.2, w=0.46, gap=0.2):
    """Ladder up a wall with a safety cage; `out` points from the wall to the climber."""
    o, t, up = V(*out, 0), V(-out[1], out[0], 0), V(0, 0, 1)
    p = V(x, y, 0) + o * gap
    for s in (-1, 1):
        q = p + t * s * w / 2
        K.beam(q + up * z0, q + up * (z1 + 1.1), 0.07, 0.03)
        for z in np.arange(z0 + 0.6, z1, 2.4):
            K.beam(q + up * z, q - o * gap + up * z, 0.05, 0.03)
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


def deck(K, x0, x1, y0, y1, z, rail, mat="white", hole=None):
    """Grating platform in a channel frame with toe plates; rail = points of the handrail.

    hole = x of the ladder that comes up through it along the y1 side."""
    K.mat("steelD")
    parts = [(x0 + 0.02, x1 - 0.02, y1 - 0.02)]
    if hole is not None:
        parts = [(x0 + 0.02, hole - 0.42, y1 - 0.02), (hole - 0.42, hole + 0.42, y1 - 1.08)]
        parts.append((hole + 0.42, x1 - 0.02, y1 - 0.02))
    for a, b, c in parts:
        if b > a:
            K.box((a, y0 + 0.02, z - 0.05), (b, c, z - 0.01))
    K.mat(mat)
    c = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    for a, b in zip(c, c[1:] + c[:1]):
        K.ibeam((*a, z - 0.17), (*b, z - 0.17), 0.1, 0.3)
    for a, b in zip(rail, rail[1:]):
        K.beam((*a, z + 0.06), (*b, z + 0.06), 0.015, 0.12)
    n = max(1, round((x1 - x0) / 1.3))
    for i in range(1, n):  # joists under the grating
        t = x0 + (x1 - x0) * i / n
        if hole is not None and abs(t - hole) < 0.45:
            t = hole + math.copysign(0.45, t - hole)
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

    Openings, panel joints, eaves (8.9 m), parapet (10.5 m), vents and intakes are measured in the aerial
    photos of 7 and 13 December 2026. The slope of the roof and what lies on the north side are guesses."""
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


def cut_pipe(K, p, d, r, long, short, up=(0, 0, 1), n=24):
    """Open pipe stub from p along d with a slanted mouth: `long` on the side of `up`, `short` opposite."""
    p, d = V(*p), unit(V(*d))
    a = unit(V(*up) - d * (V(*up) @ d))
    b = np.cross(d, a)
    pts, inner = [], []
    for i in range(n):
        t = 2 * math.pi * i / n
        e = a * math.cos(t) + b * math.sin(t)
        reach = (long + short) / 2 + (long - short) / 2 * math.cos(t)
        pts += [p + e * r, p + e * r + d * reach]
        inner += [p + e * r * 0.94 + d * reach, p + e * r * 0.94 + d * reach * 0.3]
    ring = [(2 * i, 2 * ((i + 1) % n), 2 * ((i + 1) % n) + 1, 2 * i + 1) for i in range(n)]
    rim = [(2 * i + 1, 2 * ((i + 1) % n) + 1, 2 * n + 2 * ((i + 1) % n), 2 * n + 2 * i) for i in range(n)]
    K.add(pts + inner, ring + rim)
    K.mat("black").add(inner, [*ring, tuple(2 * i + 1 for i in range(n))])


def relief(K, p, r, turn):
    """Safety valve on a vertical nozzle, with a bonnet and an exhaust elbow cut at a slant towards `turn`."""
    p, up, turn = V(*p), V(0, 0, 1), unit(V(*turn))
    K.mat("steel").tube(p, p + up * r * 6, r * 0.7, 14)
    flange(K, p + up * r * 2, up, r * 0.7, 8)
    body = p + up * r * 4
    K.tube(body, body + turn * r * 2.4, r, 16)
    flange(K, body + turn * r * 2.2, turn, r, 8)
    K.mat("steelD").lathe(
        p + up * r * 5, p + up * r * 9.5, [(0, r * 1.1), (0.1, r * 1.1), (0.12, r * 0.75), (1, r * 0.55)], 14
    )
    K.mat("steel").pipe(
        [body + turn * r * 2.4, body + turn * r * 4.6, body + turn * r * 5.4 + up * r * 3], r, 16, 1.4
    )
    cut_pipe(K, body + turn * r * 5.4 + up * r * 3, turn * 0.26 + up, r, r * 3.4, r * 1.6, -turn, 16)


def casing(K, w, d, z0, h, ribs, deep=0.22, high=0.32, seams=()):
    """White welded steel casing: channel stiffeners all round and thin weld seams between the wall sheets."""
    x, y = w / 2, d / 2
    K.mat("white").box((-x, -y, z0), (x, y, h))
    for z in ribs:
        k = high / 2
        K.box((-x - deep * 0.7, -y - deep * 0.7, z - k), (x + deep * 0.7, y + deep * 0.7, z + k))
        for s in (-1, 1):
            t = z + s * (k - 0.025)
            K.box((-x - deep, -y - deep, t - 0.025), (x + deep, y + deep, t + 0.025))
    for z in seams:
        K.box((-x - 0.012, -y - 0.012, z - 0.03), (x + 0.012, y + 0.012, z + 0.03))


def panel(K, x, y, z, w, h):
    """Instrument panel on two legs in front of the wall: gauges, small valves and their tubing."""
    K.mat("steel")
    for s in (-1, 1):
        K.beam((x + s * w / 2, y, z), (x + s * w / 2, y, z + 0.6 + h), 0.05)
    K.mat("grey").cbox((x, y - 0.03, z + 0.6 + h / 2), (w, 0.03, h))
    n = max(2, round(w / 0.28))
    for i in range(n):
        t = x - w / 2 + (i + 0.5) * w / n
        K.mat("white").tube((t, y - 0.04, z + 0.4 + h), (t, y - 0.12, z + 0.4 + h), 0.07, 12)
        K.mat("steelD").cbox((t, y - 0.09, z + 0.72 + h * 0.2), (0.07, 0.1, 0.1))
        K.beam((t, y - 0.09, z + 0.1), (t, y - 0.09, z + 0.4 + h), 0.018)


def column(K):
    """Distillation column in its white casing, 46.5 m tall.

    Stiffeners, platforms, ladders, conduit and the insulated box are measured in the aerial photos of 7 and
    13 December 2026. The valves stand where the photos show some, but their make-up is simplified."""
    K.frame((504.8, 317.8, PAD), COLD - 0.6)
    w, d, h = 5.02, 4.81, 46.53
    ribs = [2.95, 6.15, 9.2, 12.9, 15.0, 18.5, 22.05, 25.6, 28.77, 32.4, 36.0, 38.25, 41.53, 44.72]
    casing(K, w, d, 0.35, h, ribs, seams=[(a + b) / 2 for a, b in zip(ribs, ribs[1:])])
    K.mat("concD").box((-w / 2 - 0.35, -d / 2 - 0.35, 0), (w / 2 + 0.35, d / 2 + 0.35, 0.35))
    face, front = -d / 2, -3.75
    decks = [4.1, 10.9, 16.85, 22.4, 27.3, 34.5, 39.8]
    climb = [2.05, -0.15, 2.0, 0.75, 1.8, 0.75, -1.75, 0.0]  # ladders, from the ground up to the roof
    for i, z in enumerate(decks):
        x0, x1 = -2.55, 3.1 if i == 0 else 2.58
        rail = [(x1, face, 0), (x1, front, 0), (x0, front, 0), (x0, face, 0)]
        deck(K, x0, x1, front, face, z, [p[:2] for p in rail], hole=climb[i])
        K.mat("white")
        for t in (x0 + 0.1, 2.48):  # knee braces
            K.beam((t, front + 0.12, z - 0.3), (t, face, z - 1.75), 0.12)
            K.cbox((t, face - 0.02, z - 1.75), (0.3, 0.04, 0.4))
    K.mat("steel")
    for x, a, b in zip(climb, [0.05, *decks], [*decks, h]):
        caged_ladder(K, x, face, a, b, gap=0.38)
    # insulated box on the south face, above the second platform from the top
    K.mat("white").box((-2.0, face - 1.0, 29.5), (0.0, face, 33.7))
    for z in np.linspace(29.6, 33.6, 5):
        K.box((-2.08, face - 1.08, z - 0.06), (0.08, face, z + 0.06))
    # cable conduit down the west face, round the corner and under the lowest platform
    K.mat("grey")
    route = [(-w / 2 - 0.32, -2.15, 41.5), (-w / 2 - 0.32, -2.15, 5.3), (-w / 2 - 0.32, -2.8, 3.5)]
    route += [(1.3, -2.8, 3.5), (1.3, -2.8, 0.6)]
    for a, b in zip(route, route[1:]):
        K.beam(a, b, 0.22, 0.14)
    for z in np.arange(6.5, 41, 2.3):
        K.cbox((-w / 2 - 0.25, -2.15, z), (0.32, 0.34, 0.06))
    for a in (-0.12, 0.12):  # cable tray across the south face, with drops
        K.beam((-2.4, face - 0.42 + a, 13.3), (2.4, face - 0.42 + a, 13.3), 0.03, 0.1)
    for t in np.arange(-2.3, 2.4, 0.3):
        K.beam((t, face - 0.54, 13.27), (t, face - 0.3, 13.27), 0.03)
    K.mat("black")
    for t in (-1.6, -0.9, 0.9):
        K.tube((t, face - 0.35, 11.6), (t, face - 0.35, 13.3), 0.025, 8)
    K.mat("rust").pipe(
        [(2.25, face - 0.3, 39.2), (2.25, face - 0.3, 1.2), (2.25, face - 1.1, 1.2)], 0.045, 12, 3
    )
    # valves and panels on the lower platforms
    z = decks[1]
    relief(K, (-1.7, face - 0.55, z), 0.13, (-0.5, -1, 0))
    K.mat("white").tube((-0.95, face, z + 0.9), (-0.95, face - 0.5, z + 0.9), 0.17, 16)
    blind(K, (-0.95, face - 0.5, z + 0.9), (0, -1, 0), 0.17)
    K.mat("white").pipe(
        [
            (1.55, face, z + 0.7),
            (1.55, face - 0.55, z + 0.7),
            (0.55, face - 0.55, z + 0.7),
            (0.55, face, z + 0.7),
        ],
        0.09,
        14,
        1.6,
    )
    valve(K, (1.05, face - 0.55, z + 0.7), (1, 0, 0), (-0.25, -0.35, 1), 0.09, 0.8)
    z = decks[0]
    panel(K, -1.55, front + 0.35, z, 1.2, 0.8)
    for t in (0.95, 2.0):
        K.mat("white").pipe(
            [
                (t - 0.42, face, z + 0.8),
                (t - 0.42, face - 0.5, z + 0.8),
                (t + 0.42, face - 0.5, z + 0.8),
                (t + 0.42, face, z + 0.8),
            ],
            0.08,
            14,
            1.6,
        )
        valve(K, (t, face - 0.5, z + 0.8), (1, 0, 0), (0.2, -0.45, 1), 0.08, 0.75)
    z = decks[2]
    panel(K, -1.3, front + 0.35, z, 0.9, 0.7)
    K.mat("white").pipe(
        [
            (-0.6, face, z + 0.8),
            (-0.6, face - 0.5, z + 0.8),
            (0.3, face - 0.5, z + 0.8),
            (0.3, face, z + 0.8),
        ],
        0.08,
        14,
        1.6,
    )
    valve(K, (-0.15, face - 0.5, z + 0.8), (1, 0, 0), (0, -0.3, 1), 0.08, 0.75)
    panel(K, -1.2, face - 0.9, 0, 1.4, 0.9)
    K.mat("steel").box((-0.1, face - 0.75, 0.35), (0.8, face - 0.2, 2.1))
    # roof
    K.mat("steel")
    x, y = w / 2 - 0.05, d / 2 - 0.05
    handrail(
        K, [(-0.35, -y, h), (-x, -y, h), (-x, y, h), (x, y, h), (x, -y, h), (0.35, -y, h)], post=1.25, foot=0
    )
    K.mat("white").box((-0.1, 0.4, h), (1.0, 1.5, h + 0.28))
    K.mat("steelD").box((-0.15, 0.35, h + 0.28), (1.05, 1.55, h + 0.33))
    K.mat("steel")
    for a, b in ((-1.6, 0.6), (-0.9, 0.6), (-1.6, 1.3), (-0.9, 1.3)):
        K.beam((a, b, h), (a, b, h + 0.8), 0.06)
    K.cbox((-1.25, 0.95, h + 0.8), (0.9, 0.9, 0.05))
    a, b = -x + 0.15, -y + 0.15  # dish lamp in the south-west corner
    K.tube((a, b, h), (a, b, h + 1.9), 0.04, 12)
    K.lathe((a, b, h + 1.75), (a - 0.12, b - 0.12, h + 2.05), [(0, 0.05), (0.6, 0.3), (1, 0.33)], 20)
    a, b = x - 0.3, y - 0.3  # mast with a camera in the north-east corner
    for s, t in ((-0.3, -0.3), (0.3, -0.3), (0.3, 0.3), (-0.3, 0.3)):
        K.tube((a + s, b + t, h), (a + s * 0.5, b + t * 0.5, h + 2.6), 0.03, 8)
    for k in (0.9, 1.8, 2.6):
        q = 0.3 * (1 - k / 5.2)
        for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            K.beam((a + s * q, b + t * q, h + k), (a - t * q, b + s * q, h + k), 0.04)
    K.mat("white").cbox((a, b, h + 2.8), (0.22, 0.34, 0.24))


def cold_box(K):
    """Second cold box, 20 m, and the lower casing with a steel frame on its roof.

    Everything on the outside is measured in the aerial photos of 7 and 13 December 2026."""
    K.frame((517.8, 313.3, PAD), COLD + 0.3)
    w, d, h = 7.46, 6.69, 20.03
    x, y = w / 2, d / 2
    casing(K, w, d, 0.5, h, [2.72, 6.45, 10.35, 13.7], 0.24, 0.325, seams=[4.6, 8.4, 12.0, 16.9])
    K.mat("concD").box((-x + 0.3, -y + 0.3, 0), (x - 0.3, y - 0.3, 0.5))
    for s in (-1, 1):
        for t in (-1, 1):
            K.mat("concL").cbox((s * (x - 0.25), t * (y - 0.25), 0.2), (0.8, 0.8, 0.4))
            K.mat("white").cbox((s * (x - 0.25), t * (y - 0.25), 0.45), (0.6, 0.6, 0.12))
        for z0, z1 in ((0.5, 2.5), (2.95, 6.25), (6.7, 10.1), (10.6, 13.5), (13.95, 19.9)):  # corner plates
            for t in (-1, 1):
                K.mat("white").cbox((s * (x + 0.02), t * (y - 0.18), (z0 + z1) / 2), (0.05, 0.36, z1 - z0))
        K.mat("yellow")
        for z in (5.6, 12.6):  # lifting lugs
            K.lathe((s * (x - 0.1), -y - 0.02, z), (s * (x - 0.1), -y - 0.07, z), [(0, 0.09), (1, 0.09)], 12)
    K.mat("white")
    for a, b, p, q in (
        (-3.53, 8.64, -3.81, 6.95), (-3.27, 7.05, -0.64, 7.67), (0.48, 7.81, 3.5, 8.43),
        (-3.54, 6.3, -0.61, 5.83), (-3.57, 5.05, 3.49, 6.33), (0.52, 5.55, 3.74, 4.99),
        (-3.68, 4.8, 3.88, 3.4), (-3.54, 3.54, -0.63, 3.99), (0.49, 4.16, 3.52, 4.74),
        (-3.69, 2.62, -0.45, 0.63), (0.34, 0.65, 3.79, 2.64),
    ):  # fmt: skip
        if a == -3.53:
            continue
        a, p = max(a, -x + 0.12), min(p, x - 0.12)
        K.beam((a, -y - 0.09, b), (p, -y - 0.09, q), 0.18, 0.16)
        for u, v in ((a, b), (p, q)):
            K.cbox((u, -y - 0.05, v), (0.24, 0.1, 0.3))
    K.beam((-x - 0.09, -y + 0.15, 2.4), (-x - 0.09, -0.6, 0.7), 0.18, 0.16)
    # hatch, nozzle and the opening with the large safety valve in the south face
    K.box((-0.62, -y - 0.05, 0.84), (0.62, -y, 1.98))
    K.mat("dark").box((-0.53, -y - 0.07, 0.92), (0.53, -y, 1.9))
    K.mat("white").tube((0, -y, 15.15), (0, -y - 0.25, 15.15), 0.35, 24)
    blind(K, (0, -y - 0.25, 15.15), (0, -1, 0), 0.32)
    K.mat("steel").tube((0, -y - 0.3, 15.15), (0, -y - 0.6, 15.15), 0.06, 12)
    K.mat("white").box((-0.83, -y - 0.03, 18.06), (0.72, -y, 19.42))
    K.mat("black").box((-0.75, -y - 0.045, 18.14), (0.64, -y, 19.34))
    p = V(-0.02, -y, 18.73)
    K.mat("steel").lathe(p, p + V(0, -0.8, 0), [(0, 0.42), (0.3, 0.42), (1, 0.33)], 28)
    flange(K, p + V(0, -0.15, 0), (0, -1, 0), 0.42, 24)
    flange(K, p + V(0, -0.88, 0), (0, -1, 0), 0.33, 16)
    K.mat("steel").tube(p + V(0, -0.95, 0), p + V(0, -1.1, 0), 0.44, 28)
    flange(K, p + V(0, -1.17, 0), (0, -1, 0), 0.33, 16)
    K.mat("steel")
    cut_pipe(K, p + V(0, -1.2, 0), (0, -1, 0), 0.31, 0.75, 0.3)
    q = p + V(0, -1.02, 0.4)
    K.mat("steelD").lathe(q, q + V(0, 0, 0.42), [(0, 0.16), (0.45, 0.16), (0.5, 0.11), (1, 0.11)], 14)
    K.mat("steel").tank(q + V(-0.36, 0, 0.52), q + V(0.3, 0, 0.52), 0.15, 0.4, 18)
    K.lathe(q + V(-0.05, 0, 0.52), q + V(0.02, 0, 0.52), [(0, 0.18), (1, 0.18)], 18)
    for t in (-0.42, 0.53):  # hoist frame over the opening
        K.ibeam((t, -y - 0.35, h + 1.0), (t, -y - 0.35, h - 0.1), 0.12, 0.12)
        K.beam((t, -y - 0.35, h + 0.95), (t, -y + 0.75, h + 0.05), 0.1)
        K.beam((t, -y - 0.45, h - 0.12), (t, -y + 0.8, h + 0.04), 0.12)
    K.ibeam((-0.5, -y - 0.35, h + 1.02), (0.61, -y - 0.35, h + 1.02), 0.12, 0.14)
    K.beam((-0.95, -y - 0.35, h - 0.12), (0.61, -y - 0.35, h - 0.12), 0.12, 0.14)
    K.tube((0.05, -y - 0.35, h + 0.9), (0.05, -y - 0.4, 19.2), 0.015, 8)
    K.mat("yellow").tube((-0.05, -y - 0.35, h + 0.3), (0.15, -y - 0.35, h + 0.3), 0.1, 14)
    K.mat("steel")
    for t in (0.09, 0.14):
        K.tube((t, -y - 0.37, h + 0.25), (t, -y - 0.37, 16.2), 0.012, 6)
    K.mat("black")
    for t in (-2.6, -0.4, 1.7):
        K.cbox((x, t, 15.3), (0.03, 0.3, 0.3))
    # roof: capped nozzles, grating over the four corners and the gooseneck
    for a, b in ((-1.81, -1.09), (2.19, 2.56), (3.05, 0.76)):
        K.mat("white").tube((a, b, h), (a, b, h + 0.35), 0.22, 20)
        K.mat("steelD")
        blind(K, (a, b, h + 0.4), (0, 0, 1), 0.21)
    for s in (-1, 1):
        for t in (-1, 1):
            tri = [(s * x, t * y), (s * (x - 1.0), t * y), (s * x, t * (y - 1.0))]
            K.mat("steelD").prism(tri if s * t > 0 else tri[::-1], h, h + 0.02)
            K.mat("white")
            for a, b in zip(tri, tri[1:] + tri[:1]):
                K.beam((*a, h + 0.02), (*b, h + 0.02), 0.07)
    K.mat("taupe").pipe([(3.08, 3.98, 13.9), (3.08, 3.98, 20.9), (4.45, 3.86, 20.9)], 0.3, 20, 1.6)
    flange(K, (3.08, 3.98, 18.9), (0, 0, 1), 0.3, 12)
    K.mat("taupe")
    cut_pipe(K, (4.4, 3.865, 20.9), (1, -0.07, 0), 0.3, 0.6, 0.2, (0, 0, 1), 20)
    # lower casing behind the box
    top = 10.6
    K.mat("white").box((-0.6, y, 0.4), (3.4, 4.95, top - 0.35))
    x0, x1, y0, y1 = -3.6, 3.65, 4.9, 9.85
    K.box((x0, y0, 0.4), (x1, y1, top))
    for z in (2.8, 6.15, 8.8):
        for k, t in ((0.0, 0.16), (0.135, 0.22), (-0.135, 0.22)):
            hi = 0.16 if k == 0 else 0.025
            K.box((x0 - t, y0 - t, z + k - hi), (x1 + t, y1 + t, z + k + hi))
    for z in (4.5, 7.5):
        K.box((x0 - 0.012, y0 - 0.012, z - 0.03), (x1 + 0.012, y1 + 0.012, z + 0.03))
    K.mat("concD").box((x0 + 0.2, y + 0.2, 0), (x1 - 0.2, y1 - 0.2, 0.4))
    casing_top(K, top)


def casing_top(K, z0):
    """Braced steel frame on the roof of the lower casing, with two floors, a ladder and the large valves."""
    xs, ys, mid, top = (-3.4, 0.05, 3.5), (5.1, 9.7), 13.8, 16.6
    K.mat("white")
    for x in xs:
        for y in ys:
            K.ibeam((x, y, z0), (x, y, top), 0.22, 0.22)
        for z in (mid, top):
            K.ibeam((x, ys[0], z - 0.13), (x, ys[1], z - 0.13), 0.18, 0.25)
    for y in ys:
        for z in (mid, top):
            K.ibeam((xs[0], y, z - 0.13), (xs[2], y, z - 0.13), 0.18, 0.25)
        for a in (xs[0], xs[2]):
            K.beam((a, y, z0 + 0.1), (xs[1], y, mid - 0.2), 0.13)
            K.beam((a, y, top - 0.2), (xs[1], y, mid + 0.05), 0.13)
    for x in (xs[0], xs[2]):
        c = (ys[0] + ys[1]) / 2
        for y in ys:
            K.beam((x, y, z0 + 0.1), (x, c, mid - 0.2), 0.13)
            K.beam((x, y, top - 0.2), (x, c, mid + 0.05), 0.13)
    ring = [(xs[0], ys[0]), (xs[2], ys[0]), (xs[2], ys[1]), (xs[0], ys[1]), (xs[0], ys[0])]
    for z in (mid, top):
        K.mat("steelD").box((xs[0], ys[0], z - 0.03), (xs[2] - (1.4 if z == top else 0), ys[1], z + 0.01))
        K.mat("steel")
        handrail(K, [(*p, z) for p in ring], foot=0.1, post=1.2)
    K.mat("steel")
    caged_ladder(K, xs[0], 6.2, z0, mid, (-1, 0), gap=0.25)
    caged_ladder(K, xs[0], 8.4, mid, top, (-1, 0), gap=0.25)
    # flanged pipes through the floors and the valve skid with its blue actuator
    for x, y, r, z in ((-1.9, 6.4, 0.3, 15.4), (1.6, 8.3, 0.26, 15.0)):
        K.mat("white").tube((x, y, z0), (x, y, z), r, 20)
        for t in (z0 + 0.5, mid + 0.4):
            flange(K, (x, y, t), (0, 0, 1), r)
        K.mat("white")
        blind(K, (x, y, z), (0, 0, 1), r)
    K.mat("white").pipe([(-1.9, 6.4, 12.0), (1.6, 6.4, 12.0), (1.6, 8.3, 12.0)], 0.22, 18, 1.6)
    flange(K, (0.6, 6.4, 12.0), (1, 0, 0), 0.22)
    K.mat("steelD").lathe(
        (-0.7, 6.4, 12.0), (0.1, 6.4, 12.0), [(0, 0.23), (0.3, 0.36), (0.7, 0.36), (1, 0.23)], 18
    )
    K.tube((-0.3, 6.4, 12.3), (-0.3, 6.4, 12.75), 0.09, 12)
    K.mat("blue").tank((-0.75, 6.4, 12.9), (0.15, 6.4, 12.9), 0.17, 0.4, 18)
    K.mat("steel")
    for z in (mid + 0.05,):
        for a, b in ((-1.0, 7.4), (0.6, 7.4), (0.6, 9.0), (-1.0, 9.0)):
            K.beam((a, b, z), (a, b, z + 1.3), 0.08)
        for a, b in (
            ((-1.0, 7.4), (0.6, 7.4)),
            ((0.6, 7.4), (0.6, 9.0)),
            ((0.6, 9.0), (-1.0, 9.0)),
            ((-1.0, 9.0), (-1.0, 7.4)),
        ):
            K.beam((*a, z + 1.3), (*b, z + 1.3), 0.08)
        K.mat("white").pipe([(-0.9, 8.2, z + 0.7), (0.9, 8.2, z + 0.7), (0.9, 8.2, z + 0.05)], 0.12, 16, 1.6)
        valve(K, (-0.2, 8.2, z + 0.7), (1, 0, 0), (0, 0, 1), 0.12, 0.7)
    # pipe down the east side and away along the ground vessels
    K.mat("taupe").pipe(
        [(3.6, 5.7, 14.0), (4.05, 5.7, 14.0), (4.05, 5.7, 6.3), (4.05, 9.3, 6.3), (8.0, 9.3, 6.3)],
        0.115,
        16,
        1.7,
    )
    for z in (12.6, 9.6, 7.2):
        flange(K, (4.05, 5.7, z), (0, 0, 1), 0.115)


def cold_boxes(K):
    column(K)
    cold_box(K)
    K.frame()
    # braces from the column to the second box and to the steel frame, all measured
    box, tie, frame = (514.7, 309.6, 20.6), (513.7, 315.9, 20.6), (511.0, 332.3, 11.5)
    for a, b, r in (
        ((507.7, 315.8, 27.9), box, 0.29),
        ((506.7, 320.8, 27.9), frame, 0.29),
        ((507.7, 315.8, 23.3), tie, 0.17),
        (tie, (509.1, 326.6, 20.4), 0.15),
        ((506.7, 320.8, 23.3), (509.1, 326.6, 20.4), 0.15),
        (box, (507.6, 315.9, 13.6), 0.15),
    ):
        K.mat("white").tube(a, b, r, 20)
        t = unit(V(*b) - V(*a))
        for p, s in ((V(*a), 1), (V(*b), -1)):  # end plates and a fork at each end
            K.lathe(p + t * s * 0.5, p + t * s * 0.6, [(0, r * 1.3), (1, r * 1.3)], 20)
            K.beam(p - t * s * 0.1, p + t * s * 0.6, 0.06, r * 2.4)
            K.cbox(p, (0.5, 0.5, 0.55))
    liquid_tank(K)
    vaporizers(K)


def liquid_tank(K):
    """White upright tank in front of the column, with its feet, gooseneck and valves."""
    K.frame((506.7, 309.2, PAD), COLD)
    r, top = 1.47, 10.7
    K.mat("white").lathe(
        (0, 0, 0.9), (0, 0, top),
        [(0, 0.4), (0.02, 1.0), (0.05, r), (0.955, r), (0.975, r * 0.93), (0.99, r * 0.7), (1, 0.05)], 40,
    )  # fmt: skip
    for z in (3.2, 6.3, 9.4):
        K.lathe((0, 0, z), (0, 0, z + 0.05), [(0, r + 0.012), (1, r + 0.012)], 40)
    for a in (45, 135, 225, 315):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        K.mat("white").beam((c * 1.28, s * 1.28, 0.04), (c * 1.28, s * 1.28, 2.0), 0.2)
        K.cbox((c * 1.28, s * 1.28, 0.03), (0.45, 0.45, 0.06))
        K.cbox((c * (r - 0.05), s * (r - 0.05), top - 0.4), (0.16, 0.16, 0.4))
    K.mat("steel").pipe(
        [(r + 0.2, 0.2, 1.2), (r + 0.2, 0.2, 11.6), (r + 0.55, 0.2, 11.6), (r + 0.55, 0.2, 11.2)], 0.05, 14, 3
    )
    for z in (3.0, 6.0, 9.0):
        K.cbox((r + 0.1, 0.2, z), (0.3, 0.12, 0.05))
    K.tube((0, 0, top - 0.05), (0, 0, top + 0.25), 0.09, 14)
    K.pipe([(0.3, 0, 1.0), (0.3, 0, 0.45), (r + 0.9, -0.5, 0.45), (r + 0.9, -0.5, 1.1)], 0.05, 14, 3)
    valve(K, (1.4, -0.32, 0.45), (1.37, -0.5, 0), (0, 0, 1), 0.05, 0.6)
    K.mat("white").pipe([(-0.4, -0.3, 1.0), (-0.4, -0.3, 0.5), (-0.6, -2.0, 0.5)], 0.06, 14, 3)
    K.mat("steel")
    flange(K, (-0.5, -1.15, 0.5), (-0.2, -1.7, 0), 0.06, 6)


def vaporizers(K):
    """Two ambient vaporizers: bundles of finned aluminium tubes under a wire mesh shroud."""
    K.frame((517.8, 313.3, PAD), COLD + 0.3)
    x0, w = -6.4, 1.55
    for y0 in (-2.95, -0.95):
        cx, cy, n = x0 + w / 2, y0 + w / 2, 6
        K.mat("alu")
        for i in range(n):
            for j in range(n):
                a, b = x0 + (i + 0.5) * w / n, y0 + (j + 0.5) * w / n
                for c, s in ((0.115, 0), (0, 0.115), (0.08, 0.08), (0.08, -0.08)):
                    K.beam((a - c, b - s, 4.35), (a + c, b + s, 4.35), 0.012, 6.3)
        K.mat("steel")
        for z in (1.25, 4.25, 7.45):
            for s in (-1, 1):
                k = s * (w / 2 + 0.03)
                K.cbox((cx, cy + k, z), (w + 0.12, 0.05, 0.1))
                K.cbox((cx + k, cy, z), (0.05, w + 0.12, 0.1))
                for t in np.linspace(-0.65, 0.65, 6):
                    K.tube((cx + t, cy + k, z), (cx + t, cy + k + s * 0.045, z), 0.014, 6)
                    K.tube((cx + k, cy + t, z), (cx + k + s * 0.045, cy + t, z), 0.014, 6)
        # shroud: angle frame with mesh, and a narrower one on top
        for half, a, b in ((0.82, 7.5, 8.5), (0.5, 8.5, 9.1)):
            c = [(cx + s * half, cy + t * half) for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            K.mat("steel")
            for p, q in zip(c, c[1:] + c[:1]):
                K.beam((*p, a), (*p, b), 0.07)
                for z in (a, b):
                    K.beam((*p, z), (*q, z), 0.07)
            K.mat("steelD")
            for p, q in zip(c, c[1:] + c[:1]):
                p, q = V(*p, 0), V(*q, 0)
                for t in np.linspace(0, 1, 15)[1:-1]:
                    K.beam(p + (q - p) * t + V(0, 0, a), p + (q - p) * t + V(0, 0, b), 0.012)
                for z in np.linspace(a, b, 9)[1:-1]:
                    K.beam(p + V(0, 0, z), q + V(0, 0, z), 0.012)
        for s in (-1, 1):  # legs and manifolds
            for t in (-1, 1):
                K.mat("steel").beam((cx + s * 0.7, cy + t * 0.7, 0), (cx + s * 0.7, cy + t * 0.7, 1.25), 0.1)
                K.cbox((cx + s * 0.7, cy + t * 0.7, 0.02), (0.28, 0.28, 0.04))
            K.tube((cx + s * 0.5, cy - 0.85, 0.95), (cx + s * 0.5, cy + 0.85, 0.95), 0.045, 14)
            flange(K, (cx + s * 0.5, cy - 0.85, 0.95), (0, 1, 0), 0.045, 6)
        K.mat("steel").pipe([(cx - 0.5, cy, 0.95), (cx - 0.5, cy, 0.55), (cx - 1.4, cy, 0.55)], 0.045, 14, 3)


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
