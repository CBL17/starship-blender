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
# All coordinates below are read straight off the aerial. In the model the plant lies this much further west
# and south, measured at the pump farm (rackfield.py; +-5 m out here); build() moves everything at the end.
MOVE = (-15.4, -0.6)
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


def flange(K, p, d, r):
    p, d = V(*p), unit(V(*d))
    K.lathe(p - d * 0.08, p + d * 0.08, [(0, r * 1.35), (1, r * 1.35)], 14)


def ground(K):
    K.frame()
    K.mat("asphalt").prism((WALL + RAIL[1:])[::-1], BELOW, PAD)
    # ramp down to the roundabout
    a, b, c, d = WALL[0], RAIL[-1], (481.0, 273.3), (452.5, 267.3)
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


def louvre(K, x, y, w, z0, z1, axis):
    """Dark louvred opening on a wall whose outside is at x (axis 'x') or y (axis 'y')."""
    n = max(3, int((z1 - z0) / 0.45))
    for i in range(n):
        z = z0 + (z1 - z0) * (i + 0.5) / n
        c, d = ((x, y, z), (0.16, w, 0.3)) if axis == "x" else ((x, y, z), (w, 0.16, 0.3))
        K.cbox(c, d)


def compressor_hall(K):
    """29 x 23 x 11 m concrete hall. Local x runs north, the pipe rack enters its -y side."""
    K.frame((482.9, 334.4, PAD), 70.0)
    x, y, h = 14.4, 11.5, 11.2
    K.mat("concL").box((-x, -y, 0), (x, y, h - 0.6))
    for a, b in (((-x, -y), (x, -y)), ((x, -y), (x, y)), ((x, y), (-x, y)), ((-x, y), (-x, -y))):
        K.beam((*a, h - 0.4), (*b, h - 0.4), 0.25, 0.8)
    K.mat("white").box((-x + 0.2, -y + 0.2, h - 0.65), (x - 0.2, y - 0.2, h - 0.5))
    K.mat("concD")  # joints between the tilt-up panels
    for t in np.linspace(-x, x, 7)[1:-1]:
        for s in (-1, 1):
            K.cbox((t, s * y, h / 2), (0.05, 0.05, h))
    for t in np.linspace(-y, y, 6)[1:-1]:
        for s in (-1, 1):
            K.cbox((s * x, t, h / 2), (0.05, 0.05, h))
    K.mat("glass")
    # north end: roller door with a window band above, a second band and a door
    K.cbox((x, -9.1, 1.85), (0.08, 3.8, 3.7))
    K.cbox((x, -8.4, 5.4), (0.08, 5.7, 1.5))
    K.cbox((x, 7.3, 6.8), (0.08, 5.8, 1.8))
    K.cbox((x, 10.2, 1.1), (0.08, 1.0, 2.2))
    # south end
    K.cbox((-x, -8.8, 1.85), (0.08, 3.8, 3.7))
    K.cbox((-x, -4.6, 4.2), (0.08, 2.3, 1.5))
    K.mat("dark")
    louvre(K, -x - 0.02, 7.3, 5.7, 2.3, 5.7, "x")
    louvre(K, -9.5, -y - 0.02, 5.3, 3.4, 7.3, "y")
    louvre(K, 6.9, -y - 0.02, 6.1, 3.0, 6.1, "y")
    # five round roof vents and two smoke hatches
    for a, b in ((-0.9, -2.5), (-1.1, 2.3), (3.1, -2.6), (3.0, 2.3), (3.0, 7.3)):
        p = V(a, b, h - 0.5)
        K.mat("steel").lathe(p, p + V(0, 0, 2.0), [(0, 0.57), (1, 0.57), (1, 0.45), (0.4, 0.45)], 16)
        K.mat("grey").cbox(p + V(0, 0, 0.1), (1.5, 1.5, 0.2))
    for a, b in ((-5.8, -6.4), (7.6, -6.5)):
        K.mat("grey").cbox((a, b, h - 0.3), (2.0, 1.45, 0.4))
    K.mat("steelD").rail([(-x, -y, h), (x, -y, h)], 1.1, 0.03, 2)
    # low annex and the coolers on the west side
    K.mat("concL").box((8.7, y, 0), (x, 18.3, 3.8))
    K.mat("white").box((8.9, y, 3.8), (x - 0.2, 18.1, 3.9))
    for a, b in ((-6.1, 18.7), (6.4, 19.6)):
        K.mat("dark").box((a - 1.7, b - 1.1, 0.4), (a + 1.7, b + 1.1, 2.7))
        K.mat("steelD")
        for i in (-0.85, 0.85):
            K.lathe((a + i, b, 2.7), (a + i, b, 2.95), [(0, 0.65), (1, 0.65), (1, 0.54), (0, 0.54)], 14)
    K.mat("grey")
    for p in ((459.1, 349.7), (463.3, 360.6)):  # storage containers beside the wall
        K.frame((*p, PAD), 69.3)
        K.box((-3.03, -1.22, 0.1), (3.03, 1.22, 2.7))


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
    for verts, _, _ in K.d.values():
        verts[:] = [(x + MOVE[0], y + MOVE[1], z) for x, y, z in verts]
    return K.done()
