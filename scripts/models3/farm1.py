"""The tank farm beside Pad 1: everything round the long tanks that rackfield.py does not build.

Loading yard with its filling stations at the east end, fittings of the two wide tanks, the low rack and the
risers beside them, valve skids in the concrete gap, the lane and the walls along the road.

Frame: that of the south pump row in rackfield.py (x east along the tank row, y north towards the road), so
the two files move together. Source: aerial photos of 7 and 13 December 2026. The cameras of three of them,
from the south-west and from the north-east, were solved from the long tanks (about 0.2 m left over); points
seen from both sides agree within 0.3 m. Heights are less sure, about 0.4 m, because the ground lies 0.5 m
lower against the tanks there than our slab does. What is a guess is marked as such at the function."""

import math

import numpy as np

from kit import COL, Kit, V, unit
from rackfield import (
    AXIS,
    FLOOR,
    SOUTH,
    STORAGE,
    YAW,
    actuated_valve,
    blind,
    flange,
    hand_valve,
    instrument_stand,
    swept,
)

COL.update({"faded": (0.17, 0.235, 0.33)})  # weathered blue of the containers
LANE = 0.02  # top of the concrete lane between the rack and the road wall
WIDE = ((264.1, -1), (272.6, 1))  # wide tanks: middle, side on which the vent pipe comes down
WIDE_R, WIDE_Z = 3.9, AXIS + 1.8  # radius and height of their middle line
STATIONS = (25.8, 20.3, 14.8, 9.3, 3.8, -1.7, -7.2, -12.7)  # filling stations, one per bay of the yard


def posts(K, points, z0, z1, w=0.14, foot=0.0):
    """Square steel posts at plan points, with bolted foot plates if foot is their size."""
    for x, y in points:
        K.beam((x, y, z0), (x, y, z1), w)
        if foot:
            K.cbox((x, y, z0 + 0.02), (foot, foot, 0.04))
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                K.tube(
                    (x + a * foot * 0.36, y + b * foot * 0.36, z0),
                    (x + a * foot * 0.36, y + b * foot * 0.36, z0 + 0.09),
                    0.025,
                    6,
                )


def frame_box(K, x0, x1, y0, y1, levels, w=0.14):
    """Open steel frame: four posts and a ring of beams at each level."""
    c = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    posts(K, c, levels[0], levels[-1], w)
    for z in levels:
        for a, b in zip(c, c[1:] + c[:1]):
            K.beam((*a, z), (*b, z), w)


def barrier(K, a, b, h=0.85):
    """Precast traffic barriers from a to b, in pieces of about 3 m."""
    a, b = V(*a), V(*b)
    n = max(1, round(np.linalg.norm(b - a) / 3.05))
    d = unit(b - a)
    s = V(-d[1], d[0])
    prof = [
        (-0.3, 0),
        (0.3, 0),
        (0.3, 0.08),
        (0.12, 0.33),
        (0.075, h),
        (-0.075, h),
        (-0.12, 0.33),
        (-0.3, 0.08),
    ]
    for i in range(n):
        p, q = a + (b - a) * (i + 0.012) / n, a + (b - a) * (i + 0.988) / n
        m = len(prof)
        v = [(*(e + s * u), LANE + z) for e in (p, q) for u, z in prof]
        f = [tuple(range(m)), tuple(range(2 * m - 1, m - 1, -1))]
        K.add(v, f + [(k, k + m, (k + 1) % m + m, (k + 1) % m) for k in range(m)])


# ---- loading yard --------------------------------------------------------------------------------


def station(K, x, y, east=False):
    """Filling station: a black frame with a valve panel, hose couplings and a tall post with hose hooks.

    Outline and heights from both photos; the piping on the panel is a guess."""
    z = FLOOR

    def at(u, v, h):  # u along the frame, v towards the trailers
        return (x + v, y + u, z + h) if east else (x + u, y - v, z + h)

    K.mat("black")
    for u, h in ((0, 1.9), (1.5, 1.9), (1.62, 2.6)):
        K.beam(at(u, 0, 0), at(u, 0, h), 0.1)
    for h in (0.45, 1.15, 1.75):
        K.beam(at(0, 0, h), at(1.5, 0, h), 0.08)
    for u in (0, 1.5):
        K.beam(at(u, -0.35, 0.04), at(u, 0.35, 0.04), 0.1, 0.06)
        K.beam(at(u, -0.32, 0.06), at(u, 0, 0.6), 0.06)
    for h in (1.95, 2.15, 2.35, 2.55):  # hooks for the hoses
        K.beam(at(1.62, -0.14, h), at(1.62, 0.14, h), 0.05)
    a, b = V(*at(0.08, 0.02, 0.5)), V(*at(1.42, 0.05, 1.12))
    K.mat("dark").box(np.minimum(a, b), np.maximum(a, b) + V(0.02, 0.02, 0))
    for k, u in enumerate((0.3, 0.75, 1.2)):
        K.mat("steel").pipe(
            [at(u, -0.55, 0.25), at(u, -0.55, 1.4), at(u, 0.12, 1.4), at(u, 0.12, 0.95)], 0.035, 10
        )
        K.tube(at(u, 0.12, 0.95), at(u, 0.12, 0.8), 0.055, 12)
        K.mat("red" if k == 1 else "steelD").tube(at(u, 0.12, 1.4), at(u, 0.12, 1.56), 0.02, 8)
        K.tube(at(u, 0.12, 1.56), at(u, 0.12, 1.59), 0.075, 12)
        K.mat("steel").tube(at(u - 0.18, -0.02, 1.62), at(u - 0.18, 0.05, 1.62), 0.06, 14)  # gauge


def tube_trailer(K, x0, x1, y, rows=3):
    """Gas trailer: a bundle of long cylinders between two white end frames on a chassis."""
    z, w = FLOOR, 1.22
    K.mat("steelD")
    for v in (-0.55, 0.55):
        K.ibeam((x0 + 0.2, y + v, z + 1.12), (x1 - 0.2, y + v, z + 1.12), 0.16, 0.3)
    for x in np.linspace(x0 + 0.6, x1 - 0.6, 7):
        K.beam((x, y - w, z + 1.3), (x, y + w, z + 1.3), 0.12)
    K.mat("black")
    for x in (x0 + 1.5, x0 + 2.8):  # axles at the station end
        K.tube((x, y - 1.0, z + 0.5), (x, y + 1.0, z + 0.5), 0.09, 12)
        for v in (-1.0, 1.0):
            for e in (-0.16, 0.16):
                K.mat("black").lathe(
                    (x, y + v + e - 0.13, z + 0.5),
                    (x, y + v + e + 0.13, z + 0.5),
                    [(0, 0.42), (0.15, 0.5), (0.85, 0.5), (1, 0.42)],
                    20,
                )
                K.mat("alu").tube((x, y + v + e - 0.14, z + 0.5), (x, y + v + e + 0.14, z + 0.5), 0.27, 16)
    K.mat("steelD")
    for v in (-0.8, 0.8):  # landing legs
        K.beam((x1 - 2.6, y + v, z + 0.06), (x1 - 2.6, y + v, z + 1.1), 0.13)
        K.cbox((x1 - 2.6, y + v, z + 0.04), (0.35, 0.3, 0.05))
    K.mat("white")
    r = 0.285
    for i in range(4):
        for j in range(rows):
            c = (y - 0.9 + 0.6 * i, z + 1.7 + 0.6 * j)
            K.tank((x0 + 0.55, *c), (x1 - 0.2, *c), r, 0.8, 16)
    top = z + 1.7 + 0.6 * (rows - 1) + 0.36
    for x in (x0 + 0.75, x1 - 0.45):
        for v in (-w, w):
            K.beam((x, y + v, z + 1.3), (x, y + v, top), 0.12, 0.2)
        for h in (z + 1.33, top):
            K.beam((x, y - w, h), (x, y + w, h), 0.2, 0.1)
        for h in np.arange(z + 2.0, top - 0.1, 0.6):
            K.beam((x, y - w, h), (x, y + w, h), 0.14, 0.05)
    K.box((x0, y - w, z + 1.25), (x0 + 0.06, y + w, top))  # open valve cabinet towards the stations
    for v in (-w, w - 0.05):
        K.box((x0, y + v, z + 1.25), (x0 + 0.7, y + v + 0.05, top))
    K.mat("steel")
    for i in range(4):
        v = y - 0.9 + 0.6 * i
        K.tube((x0 + 0.35, v, z + 1.6), (x0 + 0.35, v, top - 0.3), 0.03, 10)
    K.tube((x0 + 0.35, y - 1.0, z + 1.6), (x0 + 0.35, y + 1.0, z + 1.6), 0.04, 12)


def loading_yard(K):
    """Concrete yard for gas trailers with a row of filling stations along its west edge.

    Edges, painted lines, posts, trench covers and trailers are measured. The far north edge, north of
    y = 33, and the number of thin pipes behind the posts (four to six) are a guess."""
    edge = [(289, -18.6), (302.3, -18.4), (311.4, -18.4), (323.5, -16.0), (330.9, -11.7), (334.7, -3.9)]
    edge += [(339.6, 15.4), (341.2, 32.8), (340.5, 46), (330, 56), (314, 58.5), (289, 58.9)]
    K.mat("pad").prism(edge, -1.5, FLOOR)
    K.box((284.2, -18.6, -1.5), (289, 2, FLOOR))
    K.mat("white")
    for i in range(9):
        y = 32.9 - 5.45 * i
        K.box((290.2, y - 0.06, FLOOR), (306.5 if y > -4 else 304.0, y + 0.06, FLOOR + 0.006))
    # trench covers: dark ribbed grating in lengths of 1.5 m
    for a, b in (((284.75, -18.3), (285.9, 44.0)), ((286.95, 40.45), (299.2, 41.3))):
        K.mat("dark").box((*a, FLOOR), (*b, FLOOR + 0.02))
        k = 1 if b[1] - a[1] > 3 else 0
        K.mat("steelD")
        for t in np.arange(a[k] + 0.1, b[k], 0.13):
            p, q = [a[0] + 0.05, a[1] + 0.05], [b[0] - 0.05, b[1] - 0.05]
            p[k], q[k] = t - 0.02, t + 0.02
            K.box((*p, FLOOR + 0.02), (*q, FLOOR + 0.032))
        K.mat("black")
        for t in np.arange(a[k], b[k], 1.5):
            p, q = [*a], [*b]
            p[k], q[k] = t - 0.02, t + 0.02
            K.box((*p, FLOOR + 0.02), (*q, FLOOR + 0.036))
    K.mat("concL").box((284.2, -18.6, FLOOR), (284.55, 24, FLOOR + 0.12))
    # pipes on low sleepers between the trench and the posts
    lines = [
        (286.35, 0.11),
        (286.62, 0.045),
        (286.8, 0.045),
        (286.98, 0.045),
        (287.16, 0.045),
        (287.42, 0.075),
    ]
    K.mat("black")
    for y in np.arange(-17.2, 43.5, 2.9):
        K.beam((286.15, y, FLOOR + 0.08), (287.6, y, FLOOR + 0.08), 0.12, 0.16)
    for x, r in lines:
        z = FLOOR + 0.17 + r
        swept(K, [(x, -17.6, z), (x, 43.2, z), (x, 43.2, 4.6)], r, 0.3, 14, 5)
        K.mat("steel")
        for y in np.arange(-14.8, 42, 8.7):
            K.lathe((x, y, z), (x, y + 0.14, z), [(0, r * 1.18), (1, r * 1.18)], 14, False)
        K.mat("black")
    for y in STATIONS:
        station(K, 287.5, y)
        K.mat("black")
        for k, u in enumerate((0.3, 0.75, 1.2)):  # branches from the pipes to the panel
            x, r = lines[1 + k]
            z = FLOOR + 0.17 + 0.045
            swept(
                K,
                [
                    (x, y + 0.55, z),
                    (x, y + 0.55, z + 0.3 + 0.07 * k),
                    (287.5 + u, y + 0.55, z + 0.3 + 0.07 * k),
                    (287.5 + u, y + 0.55, FLOOR + 0.25),
                ],
                0.04,
                0.12,
                10,
                4,
            )
        hand_valve(K, (286.35, y + 1.6, FLOOR + 0.28), (0, 1, 0), 0.11)
    station(K, 289.5, 38.4)
    # yellow posts, three between every two stations and four at the north end
    K.mat("yellow")
    rows = [37.8, 36.35, 34.85, 33.45] + [
        s + d for s in (30.25, 24.6, 19.5, 13.8, 7.9, 2.3, -2.7, -8.9, -14.8) for d in (0, -1.45, -2.9)
    ]
    for y in rows:
        K.lathe(
            (288.15, y, FLOOR),
            (288.15, y, FLOOR + 1.17),
            [(0, 0.105), (0.96, 0.105), (0.99, 0.07), (1, 0.01)],
            16,
        )
    # one filling pipe runs out into the yard, with two more stations
    K.mat("black").tube((288.0, 31.65, FLOOR + 0.42), (303.0, 31.95, FLOOR + 0.42), 0.11, 14)
    for x in np.arange(290, 303, 2.6):
        y = 31.65 + 0.02 * (x - 288)
        K.beam((x, y - 0.3, FLOOR + 0.05), (x, y + 0.3, FLOOR + 0.05), 0.14, 0.1)
        K.beam((x, y, FLOOR), (x, y, FLOOR + 0.32), 0.1)
    blind(K, (303.0, 31.95, FLOOR + 0.42), (1, 0, 0), 0.11)
    for x in (288.7, 294.0, 300.3):
        station(K, x, 31.9, True)
    K.mat("concL").box((289.6, 29.65, FLOOR), (299.2, 29.98, FLOOR + 0.95))
    K.mat("steelD").beam((299.4, 29.9, FLOOR + 0.15), (302.0, 30.1, FLOOR + 0.15), 0.3)
    # small booth: only in the photo of 13 December
    K.mat("steelD").box((288.95, 34.4, FLOOR), (290.95, 37.2, FLOOR + 2.3))
    K.mat("dark").box((290.93, 35.0, FLOOR + 0.1), (290.97, 35.9, FLOOR + 2.0))
    K.mat("white").box((288.65, 34.15, FLOOR + 2.3), (291.2, 37.45, FLOOR + 2.38))
    for y in (-16.7, -12.75, -8.95):
        tube_trailer(K, 290.4, 302.7, y)


def precast(K):
    """Stock of hollow concrete blocks, open at the top, in four rows beside the rack's end.

    Rows, height and the zigzag of their side walls are measured, the thickness of the walls is a guess."""
    z, h, t, w = FLOOR, 1.85, 0.11, 0.75
    K.mat("concL")
    for x0, n, y0, y1 in (
        (288.7, 12, 44.3, 46.1),
        (290.1, 12, 47.4, 49.5),
        (290.1, 13, 50.1, 52.2),
        (291.6, 14, 55.7, 57.9),
    ):
        for i in range(n):
            a = x0 + w * i
            if x0 == 291.6 and 5 < i < 8:
                continue  # two are missing from the last row
            f, b = (y0, y1) if i % 2 else (y1, y0)  # wide end alternately south and north
            s = 1 if b > f else -1
            m = a + w / 2
            K.box((m - 0.56, min(f, f + s * t), z), (m + 0.56, max(f, f + s * t), z + h))
            K.box((m - 0.2, min(b, b - s * t), z), (m + 0.2, max(b, b - s * t), z + h))
            for e in (-1, 1):
                K.beam((m + e * 0.5, (f + s * t), z + h / 2), (m + e * 0.14, b - s * t, z + h / 2), t, h)
    K.mat("concL")
    barrier(K, (288.9, 42.95), (300.0, 42.95))


def container(K, x0, x1, y0, y1, h, colour, base=0.05):
    """Plain shipping container with corrugated sides, no lettering."""
    K.mat(colour).box((x0 + 0.05, y0 + 0.05, base + 0.1), (x1 - 0.05, y1 - 0.05, base + h - 0.06))
    for x in (x0 + 0.08, x1 - 0.08):
        for y in (y0 + 0.08, y1 - 0.08):
            K.cbox((x, y, base + h / 2), (0.16, 0.16, h))
    for z in (base + 0.08, base + h - 0.08):
        for a, b in (((x0, y0), (x1, y0)), ((x0, y1), (x1, y1)), ((x0, y0), (x0, y1)), ((x1, y0), (x1, y1))):
            K.beam((*a, z), (*b, z), 0.12)
    for x in np.arange(x0 + 0.35, x1 - 0.2, 0.28):
        for y in (y0 + 0.03, y1 - 0.03):
            K.cbox((x, y, base + h / 2), (0.13, 0.05, h - 0.3))
        K.cbox((x, (y0 + y1) / 2, base + h - 0.05), (0.13, y1 - y0 - 0.2, 0.03))
    for y in np.arange(y0 + 0.35, y1 - 0.2, 0.28):
        for x in (x0 + 0.03, x1 - 0.03):
            K.cbox((x, y, base + h / 2), (0.05, 0.13, h - 0.3))


def store(K):
    """Containers on the bare ground south of the wide tanks; heights are the usual ones."""
    container(K, 254.1, 256.9, -8.4, 6.3, 3.9, "faded")
    container(K, 257.4, 269.4, 1.5, 3.95, 2.6, "dark")
    container(K, 257.4, 269.5, -1.6, 0.6, 2.6, "grey")
    container(K, 257.3, 263.1, -5.1, -2.5, 2.6, "white")
    container(K, 269.9, 272.6, -3.3, 1.4, 2.6, "faded")


# ---- wide tanks, low rack and risers -------------------------------------------------------------


def wide_fittings(K):
    """Manholes, vent pipes, lugs and weld plates on the two wide tanks, and what stands beside them.

    Built for a radius of 3.9 and a middle line 1.8 m above that of the long tanks, as measured from both
    sides."""

    def on(x, a, y, lift=0.0):  # point on the tank: angle from the top, positive to the east
        a = math.radians(a)
        return V(x + (WIDE_R + lift) * math.sin(a), y, WIDE_Z + (WIDE_R + lift) * math.cos(a))

    def out(a):
        return V(math.sin(math.radians(a)), 0, math.cos(math.radians(a)))

    for x, side in WIDE:
        top = WIDE_Z + WIDE_R
        K.mat("steelD").lathe(
            (x, 20.0, top - 0.9),
            (x, 20.0, top + 0.62),
            [(0, 0.56), (0.86, 0.56), (0.86, 0.64), (1, 0.64)],
            28,
        )
        K.bolts((x, 20.0, top + 0.56), (0, 0, 1), 0.6, 20, 0.07, 0.06)
        K.mat("rust").lathe((x, 20.0, top - 0.3), (x, 20.0, top + 0.03), [(0, 0.72), (1, 0.72)], 28)
        # vent: neck, bend, sloping jacketed pipe over the side and straight down to the ground
        y, r = 21.55, 0.16
        K.mat("steel").tube((x, y, top - 0.6), (x, y, top + 0.5), r, 16)
        flange(K, (x, y, top + 0.42), (x, y, top + 0.6), r, 16)
        far = x + side * (WIDE_R + 0.32)
        swept(K, [(x, y, top + 0.55), (x, y, top + 1.45), (x + side * 0.9, y, top + 1.2)], r, 0.36, 16, 7)
        K.mat("black")
        swept(
            K, [(x + side * 0.75, y, top + 1.25), (far, y, WIDE_Z + 1.3), (far, y, 1.0)], r + 0.04, 0.5, 16, 6
        )
        K.mat("steel").tube((far, y, WIDE_Z + 0.4), (far, y, WIDE_Z + 0.65), r + 0.06, 16)
        flange(K, (far, y, 1.25), (far, y, 1.05), r + 0.02, 16)
        K.tube((far, y, FLOOR), (far, y, 1.06), 0.1, 12)
        K.mat("white")
        for y in (33.5, 31.2, 28.9, 27.3, 25.1, 22.6, 16.2, 14.0, 12.5, 10.3, 8.0, 6.0):  # square pads
            for a in (-27, 0) if y != 22.6 else (0,):
                p, n = on(x, a, y), out(a)
                K.beam(p - n * 0.05, p + n * 0.05, 0.17, 0.17, up=(0, 1, 0))
        for y in (33.5, 31.2, 28.9, 27.3, 25.0):  # curved plates over the top
            for a in range(-15, 15, 5):
                p, q = on(x, a, y, 0.004), on(x, a + 5, y, 0.004)
                K.beam(p, q, 0.4, 0.03, up=out(a + 2.5))
        for y, a in ((27.7, -42), (13.1, -44), (27.7, 38), (13.1, 38)):  # round plates, the east ones a guess
            p, n = on(x, a, y), out(a)
            K.tube(p - n * 0.06, p + n * 0.025, 0.36, 24)
        for y in (15.3, 21.0, 29.7):  # weld seams
            K.lathe(
                (x, y - 0.03, WIDE_Z),
                (x, y + 0.03, WIDE_Z),
                [(0, WIDE_R + 0.012), (1, WIDE_R + 0.012)],
                44,
                False,
            )
        K.mat("steel").tube(
            (x - 0.3, 6.0, WIDE_Z + 2.4), (x - 0.3, 4.95, WIDE_Z + 2.4), 0.11, 14
        )  # nozzle in the south head
        blind(K, (x - 0.3, 4.95, WIDE_Z + 2.4), (0, -1, 0), 0.11)
    # free-standing vent between the two
    K.mat("steel").tube((268.35, 27.7, FLOOR), (268.35, 27.7, 9.9), 0.13, 16)
    K.lathe((268.35, 27.7, 9.85), (268.35, 27.7, 10.2), [(0, 0.13), (0.2, 0.21), (0.8, 0.21), (1, 0.13)], 16)
    K.mat("black").cbox((268.35, 27.7, FLOOR + 0.03), (0.6, 0.6, 0.06))
    # small tank: straps, lugs, relief valve and pad
    x, z, r = 281.9, 2.3, 1.62
    K.mat("steelD")
    for y in (23.8, 14.6):
        K.lathe((x, y - 0.05, z), (x, y + 0.05, z), [(0, r + 0.02), (1, r + 0.02)], 32, False)
        for e in (-1, 1):
            p = V(x + e * 0.85, y, z + 1.4)
            K.mat("white").beam(p, p + V(e * 0.22, 0, 0.34), 0.3, 0.04, up=(0, 1, 0))
            K.mat("steelD")
    K.mat("steel").tube((x, 22.6, z + r - 0.1), (x, 22.6, z + r + 0.16), 0.17, 18)
    K.tube((x, 22.6, z + r + 0.16), (x, 22.6, z + r + 0.22), 0.24, 18)
    K.bolts((x, 22.6, z + r + 0.19), (0, 0, 1), 0.2, 8, 0.05, 0.05)


def low_rack(K):
    """Low pipe rack between the long tanks and the wide ones, from the main rack south to y = 15.

    Legs, both heights, the bundle of conduits and the four cold pipes are measured; which valve each of the
    cold pipes ends at is a guess."""
    x0, x1 = 254.4, 257.6
    low, high = 3.5, 4.8
    legs = [(15.2, low), (19.75, low), (25.6, high), (29.9, high), (35.2, high), (40.2, high)]
    K.mat("black")
    for y, z in legs:
        posts(K, ((x0, y), (x1, y)), FLOOR, z + 0.45, 0.22, 0.5)
        K.ibeam((x0, y, z - 0.12), (x1, y, z - 0.12), 0.16, 0.24)
    for a, b, z in ((15.2, 25.6, low), (25.6, 44.0, high)):
        for x in (x0, x1):
            K.ibeam((x, a, z - 0.12), (x, b, z - 0.12), 0.16, 0.24)
        for y in np.arange(a + 1.5, b - 0.5, 1.55):
            K.beam((x0, y, z - 0.1), (x1, y, z - 0.1), 0.09)
    # conduits: five bright ones on a tray along the west side, ending in a bundle that hangs down
    K.mat("steelD").beam((255.0, 15.1, low + 0.03), (255.0, 44.0, low + 0.03), 0.62, 0.03)
    K.mat("alu")
    for i in range(5):
        x = 254.78 + 0.11 * i
        swept(
            K,
            [
                (x, 44.0, low + 0.09),
                (x, 14.7 - 0.05 * i, low + 0.09),
                (x + 0.1, 14.5 - 0.05 * i, 1.4 + 0.12 * i),
            ],
            0.04,
            0.25,
            10,
            5,
        )
    K.mat("steel")
    for x, y, r in (
        (255.6, 17.5, 0.035),
        (255.85, 15.4, 0.035),
        (256.15, 15.4, 0.03),
        (256.5, 18.9, 0.045),
        (256.9, 15.4, 0.03),
        (257.2, 20.4, 0.035),
    ):
        K.tube((x, y, low + 0.05 + r), (x, 43.8, low + 0.05 + r), r, 12)
    # cold pipes: two turn west and drop beside the rack, two go straight on to the valves by the tank
    r, z = 0.15, high + 0.18
    for x, y, u in ((255.4, 34.3, 253.75), (256.0, 32.4, 253.6)):
        K.mat("black").tube((x, 44.6, z), (x, y + 0.6, z), r, 16)
        K.mat("steel")
        swept(K, [(x, y + 0.65, z), (x, y, z), (u, y - 0.1, z), (u, y - 0.1, z - 0.9)], 0.12, 0.3, 16, 6)
        flange(K, ((x + u) / 2 - 0.09, y - 0.05, z), ((x + u) / 2 + 0.09, y - 0.05, z), 0.12, 14)
        K.mat("black").tube((u, y - 0.1, z - 0.85), (u, y - 0.1, 0.95), r, 16)
        K.mat("steel").tube((u, y - 0.1, FLOOR + 0.35), (u, y - 0.1, 1.0), 0.12, 14)
        K.tube((u, y - 0.4, FLOOR + 0.4), (u, y + 0.9, FLOOR + 0.4), 0.12, 14)
        hand_valve(K, (u, y + 0.45, FLOOR + 0.4), (0, 1, 0), 0.12)
    for x, y in ((256.65, 27.3), (257.15, 26.5)):
        K.mat("black").tube((x, 44.6, z), (x, y + 0.5, z), r, 16)
        K.mat("steel")
        swept(
            K,
            [(x, y + 0.55, z), (x, y, z), (x + 1.7, y - 0.4, z - 0.1), (x + 1.7, y - 0.4, 1.0)],
            0.12,
            0.3,
            16,
            6,
        )
        flange(K, (x, y + 1.6, z), (x, y + 1.42, z), 0.12, 14)
        hand_valve(K, (x + 1.7, y - 1.0, 1.0), (0, 1, 0), 0.12)
        K.tube((x + 1.7, y - 0.4, 1.0), (x + 1.7, y - 1.7, 1.0), 0.12, 14)
        K.mat("black").beam((x + 1.7, y - 0.8, FLOOR), (x + 1.7, y - 0.8, 0.88), 0.12)
    # kerb wall along the west side
    K.mat("concL").box((253.35, 13, FLOOR), (253.6, 43.8, FLOOR + 0.5))
    for y in (17.4, 23.2):  # cross pipes to the wide tank
        K.mat("alu").tube((257.6, y, 1.0), (260.4, y, 1.0), 0.11, 14)
        K.mat("black").beam((259.0, y, FLOOR), (259.0, y, 0.9), 0.1)


def risers(K):
    """Cold pipes that come down from the rack's end to the valves of the small tank, and those valves.

    Bends, risers, the two tall posts and the outline of the valve frames are measured. The frames are packed
    with small parts; what is in them is a plausible filling, not a copy."""
    big = 0.27
    K.mat("steel")
    swept(K, [(277.7, 44.8, 5.2), (277.7, 40.5, 5.2), (279.0, 40.5, 5.2)], big, 0.6, 18, 8)
    K.mat("black").tube((278.7, 40.5, 5.2), (280.4, 40.5, 5.2), big + 0.04, 18)
    K.mat("steel").tube((280.4, 40.5, 5.2), (280.7, 40.5, 5.2), big + 0.07, 18)
    r = 0.19
    for x, top, y in ((280.6, 7.0, 35.1), (281.35, 6.4, 32.6), (280.0, 6.0, 33.6)):
        low = 5.3 if top == 7.0 else 5.1
        K.mat("steel")
        swept(K, [(x, 45.0, top - 0.4), (x, 44.4, top), (x, 41.8, top), (x, 40.4, low + 0.5)], r, 0.4, 16, 6)
        K.mat("black").tube(
            (x, 41.0, low + 0.5 + (top - low - 0.5) * 0.43), (x, y + 0.7, low + 0.05), r + 0.035, 16
        )
        K.mat("steel")
        swept(K, [(x, y + 0.8, low + 0.06), (x, y, low), (x, y, low - 1.0)], r, 0.4, 16, 7)
        K.mat("black").tube((x, y, low - 0.9), (x, y, 1.35), r + 0.035, 16)
        K.mat("steel").tube((x, y, 0.95), (x, y, 1.4), r, 16)
        flange(K, (x, y, 1.5), (x, y, 1.3), r, 16)
    K.mat("black")
    posts(K, ((282.45, 31.1), (282.8, 31.6)), FLOOR, 5.7, 0.2, 0.5)
    K.beam((282.8, 31.6, 5.7), (282.8, 31.6, 6.4), 0.14)
    for z in (3.0, 3.25, 3.5):  # thin lines from the posts across to the filling stations
        K.mat("steel").tube((282.6, 31.3, z), (286.5, 31.9, z - 0.15), 0.022, 8)
    # valve frames
    rng = np.random.default_rng(41)
    for a0, a1, b0, b1, h in ((278.0, 281.9, 32.9, 38.6, 2.1), (278.2, 283.2, 26.0, 29.4, 1.9)):
        K.mat("black")
        frame_box(K, a0, a1, b0, b1, (FLOOR + 0.1, 1.15, h), 0.12)
        for y in np.linspace(b0, b1, 5)[1:-1]:
            posts(K, ((a0, y), (a1, y)), FLOOR, h, 0.1, 0.24)
            K.beam((a0, y, h), (a1, y, h), 0.1)
        for i, x in enumerate(np.linspace(a0 + 0.45, a1 - 0.45, 5)):
            z, q = 0.8 + 0.42 * (i % 3), (0.09, 0.13, 0.07)[i % 3]
            K.mat("steel" if i % 2 else "black").tube((x, b0 - 0.3, z), (x, b1 + 0.3, z), q, 14)
            for y in np.linspace(b0 + 0.6, b1 - 0.6, 4 if b1 - b0 > 4 else 3):
                if rng.random() < 0.7:
                    hand_valve(K, (x, y, z), (0, 1, 0), q)
                else:
                    flange(K, (x, y - 0.08, z), (x, y + 0.08, z), q, 12)
        for y in np.linspace(b0 + 0.4, b1 - 0.4, 6):  # bent tubes over the top
            z = h + 0.1 + 0.25 * rng.random()
            u, v = sorted(rng.uniform(a0 + 0.2, a1 - 0.2, 2))
            K.mat("steel")
            swept(K, [(u, y, 1.0), (u, y, z), (v + 0.4, y, z), (v + 0.4, y + 0.3, 1.0)], 0.035, 0.12, 10, 4)
        actuated_valve(K, ((a0 + a1) / 2, b0 + 1.0, 1.5), (0, 1, 0), 0.16, 1.1, 0.12, 0.0, 0.6)
        for y in (b0 + 0.3, b1 - 0.3):
            instrument_stand(K, (a1 + 0.35, y, FLOOR), [(a1 - 0.45, y, 1.2), (a1 - 0.9, y + 0.1, 1.3)])
    # pipes from the south frame into the small tank
    K.mat("steel")
    for x, z in ((281.2, 1.6), (281.9, 1.2), (282.5, 1.7)):
        K.tube((x, 26.2, z), (x, 24.2, z), 0.07, 14)
        flange(K, (x, 25.45, z), (x, 25.3, z), 0.07, 12)


def rack_end(K):
    """Braced tower under the end of the main rack; its feet are measured."""
    K.mat("black")
    c = [(284.4, 42.6), (286.4, 42.6), (286.4, 46.3), (284.4, 46.3)]
    for i, (p, q) in enumerate(zip(c, c[1:] + c[:1])):
        for z0, z1 in ((FLOOR, 2.3), (2.3, 4.1)):
            K.beam((*p, z0), (*q, z1), 0.09)
            K.beam((*q, z0), (*p, z1), 0.09)
        K.beam((*p, 2.3), (*q, 2.3), 0.14)
        K.beam((*p, FLOOR), (*p, 7.4), 0.2)
        if i % 2:
            K.beam((*p, 7.4), (*q, 7.4), 0.14)


# ---- concrete gap in the tank row ----------------------------------------------------------------


def gap_skids(K):
    """Two valve skids in the gap between the long tanks, each with two silencers and two bright cabinets.

    Frames, silencers and cabinets are measured, the piping between them is a guess."""
    x0, x1 = 162.0, 164.55
    for y0, y1 in ((3.1, 7.85), (9.2, 13.75)):
        L = y1 - y0
        K.mat("black")
        frame_box(K, x0, x1, y0, y1, (FLOOR + 0.12, FLOOR + 2.4), 0.13)
        for y in (y0 + L * 0.33, y1 - 0.75):
            posts(K, ((x0, y), (x1, y)), FLOOR, FLOOR + 2.4, 0.1)
        for x in (x0 + 0.85, x1 - 0.85):
            K.beam((x, y0, FLOOR + 2.4), (x, y1, FLOOR + 2.4), 0.09)
        K.beam((x0, y1 - 0.75, FLOOR + 2.4), (x1, y1 - 0.75, FLOOR + 2.4), 0.1)
        for y in np.arange(y0 + 0.4, y1, 0.75):
            K.beam((x0, y, FLOOR + 0.12), (x1, y, FLOOR + 0.12), 0.12)
        for x, y in ((x0 + 0.75, y0 + 1.95), (x0 + 0.15, y0 + 4.05)):  # finned silencers
            K.mat("steel").tube((x, y, 1.0), (x, y, 2.3), 0.16, 16)
            K.lathe((x, y, 2.25), (x, y, 2.95), [(0, 0.16), (0.15, 0.27), (0.85, 0.27), (1, 0.2)], 20)
            for a in np.linspace(0, 2 * math.pi, 16, False):
                o = V(math.cos(a), math.sin(a), 0)
                K.beam(V(x, y, 2.36) + o * 0.28, V(x, y, 2.86) + o * 0.28, 0.025, 0.09, up=o)
        for x in (x0 + 0.65, x1 - 0.65):  # cabinets at the north end
            K.mat("alu").box((x - 0.42, y1 - 0.62, 1.05), (x + 0.42, y1 - 0.2, 1.95))
            K.mat("steelD").box((x - 0.36, y1 - 0.2, 1.12), (x + 0.36, y1 - 0.185, 1.88))
        # two process lines along the skid, with drives and valves
        for x, z, r in ((x0 + 0.75, 1.05, 0.16), (x1 - 0.7, 1.0, 0.13)):
            K.mat("steel").tube((x, y0 - 0.25, z), (x, y1 - 0.85, z), r, 16)
            blind(K, (x, y0 - 0.25, z), (0, -1, 0), r)
            for y in np.arange(y0 + 0.5, y1 - 1.0, 1.1):
                flange(K, (x, y - 0.08, z), (x, y + 0.08, z), r, 14)
                K.mat("black").beam((x, y + 0.4, FLOOR + 0.15), (x, y + 0.4, z - r), 0.1)
        actuated_valve(K, (x1 - 0.7, y0 + 1.7, 1.0), (0, 1, 0), 0.13, 1.0, 0.12, 0.0, 0.62)
        actuated_valve(K, (x0 + 0.75, y0 + 3.0, 1.05), (0, 1, 0), 0.16, 1.0, 0.12, 0.0, 0.66)
        hand_valve(K, (x1 - 0.7, y0 + 2.9, 1.0), (0, 1, 0), 0.13)
        hand_valve(K, (x0 + 0.75, y0 + 0.9, 1.05), (0, 1, 0), 0.13)
        K.mat("steel")
        for k, y in enumerate((y0 + 0.8, y0 + 1.5, y0 + 2.4, y0 + 3.2)):
            swept(
                K,
                [
                    (x0 + 0.75, y, 1.1),
                    (x0 + 0.75, y, 1.8 + 0.1 * k),
                    (x1 - 0.7, y, 1.8 + 0.1 * k),
                    (x1 - 0.7, y, 1.1),
                ],
                0.03,
                0.12,
                10,
                4,
            )
        for x, y in ((x1 + 0.0, y0 + 0.9), (x0, y0 + 2.7)):
            K.mat("steelD").cbox((x, y, 1.6), (0.18, 0.42, 0.55))
    # pipes along the kerb wall in the north, on short brackets
    K.mat("steel")
    for z in (1.32, 1.42):
        K.tube((158.6, 19.75, z), (181.4, 19.75, z), 0.03, 10)
    for x in np.arange(159.5, 181.4, 2.4):
        K.beam((x, 19.75, 1.18), (x, 19.75, 1.46), 0.05)


# ---- ends of the west tanks ----------------------------------------------------------------------


def tank_ends(K):
    """Second and third pipe, vent post and capped nozzles at the north end of the long tanks x = 104 to 146.

    Places from the photo of 13 December for these seven; the tanks further west are out of it and get none.
    The height of the pipes is a guess, about that of the rack's lower pipes."""
    for x in STORAGE[5:12]:
        for off, r in ((0.95, 0.11), (-0.85, 0.14)):
            K.mat("steel")
            swept(K, [(x + off, 35.0, 5.35), (x + off, 29.0, 5.35), (x + off, 29.0, 1.2)], r, 0.32, 14, 6)
            flange(K, (x + off, 31.2, 5.35), (x + off, 31.04, 5.35), r, 14)
            flange(K, (x + off, 29.0, 2.6), (x + off, 29.0, 2.44), r, 14)
            hand_valve(K, (x + off, 29.35, 1.2), (0, 1, 0), r)
            K.tube((x + off, 28.7, 1.2), (x + off, 29.9, 1.2), r, 14)
        K.mat("steelD")
        frame_box(K, x - 1.6, x + 1.6, 28.45, 30.3, (0.1, 2.05), 0.1)
        # vent post beside the head, held by a bracket
        K.mat("steelD").tube((x - 2.15, 28.2, 0), (x - 2.15, 28.2, 7.3), 0.09, 14)
        K.mat("steel").lathe(
            (x - 2.15, 28.2, 7.25),
            (x - 2.15, 28.2, 7.75),
            [(0, 0.09), (0.2, 0.17), (0.85, 0.17), (1, 0.1)],
            14,
        )
        K.mat("steelD").beam((x - 2.15, 28.2, 3.4), (x - 1.6, 28.45, 2.05), 0.06)
        K.cbox((x - 2.15, 28.2, 0.03), (0.4, 0.4, 0.05))
        K.mat("white")
        for k in range(5):  # capped nozzles in an arc on the upper half of the head
            u = -1.2 + 0.6 * k
            v = math.sqrt(2.05**2 - u * u)
            K.tube((x + u, 26.7, 5.0 + v), (x + u, 27.06, 5.0 + v), 0.13, 16)
            K.mat("steelD").tube((x + u, 27.06, 5.0 + v), (x + u, 27.09, 5.0 + v), 0.1, 16)
            K.mat("white")
    for x in (128.1, 141.0):  # two walkways between the tanks
        z = 1.5
        K.mat("steelD").box((x - 0.8, 25.7, z - 0.05), (x + 0.8, 30.4, z))
        for y in np.arange(25.75, 30.4, 0.16):
            K.box((x - 0.8, y, z), (x + 0.8, y + 0.03, z + 0.012))
        K.mat("black")
        posts(K, [(x + e, y) for e in (-0.75, 0.75) for y in (25.8, 28.0, 30.3)], 0, z - 0.05, 0.09, 0.25)
        K.mat("steelD").rail(
            [(x - 0.8, 30.4, z), (x - 0.8, 25.7, z), (x + 0.8, 25.7, z), (x + 0.8, 30.4, z)], 1.1, 0.022, 1.6
        )
        K.stair((x, 32.2, 0.05), (x, 30.45, z), 0.9)
    # vent post between the second and the third tank with an arm
    K.mat("black").tube((235.05, 34.6, FLOOR), (235.05, 34.6, 7.2), 0.11, 14)
    K.mat("steel").lathe(
        (235.05, 34.6, 7.15), (235.05, 34.6, 7.6), [(0, 0.11), (0.2, 0.17), (0.85, 0.17), (1, 0.1)], 14
    )
    K.mat("steelD").cbox((235.05, 34.6, FLOOR + 0.03), (0.45, 0.45, 0.06))


# ---- lane and walls along the road ---------------------------------------------------------------


def panel_wall(K, a, b, y, h, t=0.3, pitch=3.0, caps=False):
    """Precast wall along x from a to b with open joints; caps: pale coping."""
    n = max(1, round((b - a) / pitch))
    for i in range(n):
        x0, x1 = a + (b - a) * i / n, a + (b - a) * (i + 1) / n
        K.mat("concL").box((x0 + 0.015, y - t / 2, -0.3), (x1 - 0.015, y + t / 2, h))
        K.mat("concD").box((x0 - 0.02, y - t / 2 + 0.05, -0.3), (x0 + 0.02, y + t / 2 - 0.05, h - 0.02))
    if caps:
        K.mat("white").box((a, y - t / 2 - 0.02, h), (b, y + t / 2 + 0.02, h + 0.04))


def road_bay(K):
    """Lane and lay-by between the rack and the road wall, with the low wall, a lamp and the crossing.

    All lines are measured in the photo of 13 December from the north."""
    K.mat("pad").box((62.0, 46.6, -1.5), (128, 64.2, LANE))
    K.box((128, 58.9, -1.5), (289, 64.2, LANE))
    K.mat("concL").box((28, 64.2, -1.5), (209, 67.8, LANE + 0.13))  # pavement along the road
    K.mat("concD")
    for x in np.arange(30, 209, 3.0):
        K.box((x - 0.015, 64.2, LANE + 0.13), (x + 0.015, 67.8, LANE + 0.134))
    for a, b, y in ((99.8, 112.05, 46.3), (112.05, 143.5, 45.2), (143.5, 172.2, 46.1), (174.9, 180.0, 46.3)):
        panel_wall(K, a, b, y, 2.9, 0.28, 3.1, True)
    for x, y0, y1 in ((112.05, 45.2, 46.3), (143.5, 45.2, 46.1)):
        K.mat("concL").box((x - 0.14, y0, -0.3), (x + 0.14, y1, 2.9))
    # wall across the lay-by's west end, from the low wall to the road wall
    n = 5
    for i in range(n):
        a, b = (99.9 - 0.22 * i, 46.3 + 3.15 * i), (99.9 - 0.22 * (i + 1), 46.3 + 3.15 * (i + 1) - 0.03)
        K.mat("concL").beam((*a, 1.35), (*b, 1.35), 0.28, 3.3)
    K.mat("white")
    for i in range(9):  # painted crossing over the open bay in the road wall
        x = 101.6 + 2.35 * i
        K.box((x - 0.35, 64.5, LANE + 0.13), (x + 0.35, 66.6, LANE + 0.137))
    for y in (49.6, 57.6):  # thin drains across the lane
        K.mat("dark").box((123.5, y - 0.03, LANE), (209, y + 0.03, LANE + 0.006))
    K.mat("yellow")
    for x, y in ((140.4, 46.3), (142.0, 46.3), (170.5, 47.0), (172.6, 47.3), (174.4, 47.3)):
        K.lathe((x, y, LANE), (x, y, LANE + 1.15), [(0, 0.1), (0.96, 0.1), (1, 0.02)], 16)
    # pipes and valves in the gap of the low wall
    K.mat("black")
    frame_box(K, 172.4, 174.7, 45.9, 46.7, (0.1, 1.0, 1.9), 0.1)
    for k, x in enumerate((172.8, 173.3, 173.8, 174.3)):
        K.mat("steel" if k % 2 else "black").pipe([(x, 45.7, 4.4), (x, 45.7, 0.9), (x, 46.9, 0.9)], 0.06, 12)
        hand_valve(K, (x, 46.55, 0.9), (0, 1, 0), 0.06)
    # lamp against the low wall: twin heads
    K.mat("steelD").tube((112.5, 46.5, LANE), (112.5, 46.5, 7.4), 0.08, 14, 0.05)
    K.cbox((112.5, 46.5, LANE + 0.02), (0.4, 0.4, 0.04))
    K.bolts((112.5, 46.5, LANE + 0.05), (0, 0, 1), 0.2, 4, 0.05, 0.05)
    K.beam((112.0, 46.5, 7.4), (113.0, 46.5, 7.4), 0.07)
    for x in (111.9, 113.1):
        K.mat("steelD").cbox((x, 46.65, 7.4), (0.36, 0.62, 0.1))
        K.mat("white").cbox((x, 46.65, 7.345), (0.28, 0.5, 0.02))
    # switchgear and transformer in the yard west of the lay-by
    for x0, x1, y0, y1, h in (
        (94.7, 97.9, 53.9, 56.3, 2.5),
        (94.8, 98.4, 57.4, 59.6, 2.5),
        (90.8, 93.9, 56.8, 59.2, 2.5),
        (91.1, 92.3, 53.7, 55.6, 1.9),
    ):
        K.mat("steelD" if h > 2 else "grey").box((x0, y0, LANE), (x1, y1, h))
        K.mat("roof").box((x0 - 0.08, y0 - 0.08, h), (x1 + 0.08, y1 + 0.08, h + 0.07))
        K.mat("dark")
        for x in np.arange(x0 + 0.5, x1 - 0.2, 0.8):
            K.box((x - 0.01, y1, LANE + 0.1), (x + 0.01, y1 + 0.012, h - 0.1))
            K.box((x + 0.2, y1, h - 0.75), (x + 0.5, y1 + 0.015, h - 0.4))
    K.mat("steelD").stair((89.3, 56.8, LANE), (87.2, 56.8, 1.6), 1.0)
    K.box((86.6, 52.2, 1.52), (87.6, 57.4, 1.6))
    posts(K, ((87.5, 52.3), (87.5, 54.6), (87.5, 56.2)), LANE, 1.55, 0.09, 0.25)
    K.rail([(87.6, 56.2, 1.6), (87.6, 52.2, 1.6), (86.8, 52.2, 1.6)], 1.1, 0.022, 1.5)


def new_wall(K):
    """Road wall under construction east of x = 244: propped panels, the ribbed footing and traffic barriers.

    Line, length and footing are measured; the height is taken as that of the finished wall."""
    y, h = 64.05, 4.3
    panel_wall(K, 244.0, 280.4, y, h, 0.3, 3.03)
    K.mat("concD")
    for z in np.arange(0.35, h, 0.42):  # marks of the formwork on the road side
        K.box((244.02, y + 0.15, z - 0.01), (280.38, y + 0.158, z + 0.01))
    for i in range(12):  # props on the yard side
        x = 245.5 + 3.03 * i
        a, b = (x, y - 0.17, 3.1), (x, y - 3.1, 0.14)
        K.mat("steelD").tube(a, b, 0.045, 12)
        K.tube((x, y - 1.4, 1.875 - 0.06), (x, y - 1.9, 1.366 - 0.03), 0.065, 12)
        K.cbox((x, y - 3.15, LANE + 0.05), (0.3, 0.45, 0.1))
        K.beam((x, y - 0.16, 2.9), (x, y - 0.16, 3.3), 0.2, 0.04, up=(0, 1, 0))
    K.mat("concD").box((209.1, 64.25, -1.5), (281.2, 68.1, 0.06))
    K.mat("concL")
    for x in np.arange(209.6, 281, 0.74):
        K.box((x - 0.16, 64.6, 0.06), (x + 0.16, 67.8, 0.13))
    for x0, x1 in ((210.5, 238.0), (241.0, 280.5)):
        barrier(K, (x0, 69.2), (x1, 69.2))
    K.mat("rust")
    for x in np.arange(209.8, 243.6, 0.37):  # starter bars where the wall still has to come
        for e in (-0.1, 0.1):
            K.beam((x, y + e + 0.4, 0.1), (x, y + e + 0.4, 0.75), 0.025)


def build():
    K = Kit("GRP_farm1")
    K.frame((*SOUTH, 0), YAW)
    loading_yard(K)
    precast(K)
    store(K)
    wide_fittings(K)
    low_rack(K)
    risers(K)
    rack_end(K)
    gap_skids(K)
    tank_ends(K)
    road_bay(K)
    new_wall(K)
    return K.done()
