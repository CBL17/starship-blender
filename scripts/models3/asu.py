"""Air separation plant north-east of Pad 1: it makes liquid oxygen and nitrogen from air.

Sources, in order of trust:
- NOAA aerial, early 2026 (public domain): outline of the walled pad, the slabs and the roundabout
- RGV Aerial Photography flyovers, used for measuring only: youtube.com/watch?v=KzbZcDtawsE (June 2026),
  mtHQz3vWBh8 and aMT5ist9H6s (October 2026), Rt7zBN98VUQ and krYBoA7eAMc (November and December 2026)
Four of their pictures were solved together against the aerial. Box corners agree within about 15 px in a
3840 px wide frame, roughly 0.5 m. State of October to December 2026, without cranes, vehicles and scaffolds.
Marked "guess" below = not measured."""

import math

import bpy
import numpy as np

from kit import Kit, V, unit

PAD = 2.0  # top of the raised pad; guess, the lidar is older than the plant
BELOW = -1.8
SPUR = -25.7  # direction of the western arm with the cooling tower
COLD = 3.7  # direction of the cold boxes and steel frames
# concrete wall round the pad, from the western arm to the bend in the east
WALL = [
    (552.0, 201.0),
    (458.5, 245.8),
    (471.9, 269.2),
    (523.3, 246.7),
    (548.6, 230.5),
    (557.0, 226.0),
    (561.8, 225.4),
    (568.1, 231.8),
    (583.8, 260.2),
    (573.5, 267.0),
    (588.3, 292.6),
    (646.3, 267.1),
]
# guard rail round the eastern end
RAIL = [
    (646.3, 267.1),
    (669.1, 271.2),
    (680.3, 268.4),
    (687.9, 260.8),
    (691.4, 249.6),
    (688.4, 235.6),
    (683.4, 224.3),
    (673.0, 216.9),
    (651.1, 212.8),
    (631.7, 210.6),
]


def flange(K, p, d, r):
    p, d = V(*p), unit(V(*d))
    K.lathe(p - d * 0.08, p + d * 0.08, [(0, r * 1.35), (1, r * 1.35)], 14)


def ground(K):
    K.frame()
    K.mat("asphalt").prism((WALL + RAIL[1:])[::-1], BELOW, PAD)
    # ramp down to the roundabout
    a, b, c, d = (552.0, 201.0), (631.7, 210.6), (597, 172), (560, 176)
    K.hexa([(*p, BELOW) for p in (d, c, b, a)] + [(*d, -0.45), (*c, -0.45), (*b, PAD), (*a, PAD)])
    K.mat("pad").prism([(630.4, 257.8), (635.6, 216.9), (678.8, 224.4), (674.5, 264.4)], PAD, PAD + 0.12)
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
    """38 x 30 x 14 m concrete hall. Local x runs north-west, the pipe rack enters its -y side."""
    K.frame((609.6, 254.5, PAD), 62.9)
    x, y, h = 19.0, 15.1, 14.2
    K.mat("concL").box((-x, -y, 0), (x, y, h - 0.6))
    for a, b in (((-x, -y), (x, -y)), ((x, -y), (x, y)), ((x, y), (-x, y)), ((-x, y), (-x, -y))):
        K.beam((*a, h - 0.5), (*b, h - 0.5), 0.3, 1.0)
    K.mat("white").box((-x + 0.2, -y + 0.2, h - 0.65), (x - 0.2, y - 0.2, h - 0.5))
    K.mat("concD")  # joints between the tilt-up panels
    for t in np.arange(-x + 6.33, x - 1, 6.33):
        for s in (-1, 1):
            K.cbox((t, s * y, h / 2), (0.06, 0.05, h))
    for t in np.arange(-y + 6.04, y - 1, 6.04):
        for s in (-1, 1):
            K.cbox((s * x, t, h / 2), (0.05, 0.06, h))
    K.mat("glass")
    # north-east end: roller door with a window band above, a second band and a door
    K.cbox((x, -12.0, 2.4), (0.08, 5.0, 4.8))
    K.cbox((x, -11.0, 7.0), (0.08, 7.4, 1.9))
    K.cbox((x, 9.5, 8.8), (0.08, 7.6, 2.4))
    K.cbox((x, 13.3, 1.15), (0.08, 1.1, 2.3))
    # south-west end and the side of the cold boxes
    K.cbox((-x, -11.5, 2.4), (0.08, 5.0, 4.8))
    K.cbox((-x, -6.0, 5.5), (0.08, 3.0, 2.0))
    K.mat("dark")
    louvre(K, -x - 0.02, 9.5, 7.5, 3.0, 7.5, "x")
    louvre(K, -12.5, -y - 0.02, 7.0, 4.5, 9.5, "y")
    louvre(K, 9.0, -y - 0.02, 8.0, 4.0, 8.0, "y")
    # five round roof vents and two smoke hatches
    for a, b in ((0.531, 0.392), (0.537, 0.602), (0.392, 0.389), (0.395, 0.601), (0.397, 0.818)):
        p = V(x - 2 * x * a, -y + 2 * y * b, h - 0.5)
        K.mat("steel").lathe(p, p + V(0, 0, 2.6), [(0, 0.75), (1, 0.75), (1, 0.6), (0.4, 0.6)], 16)
        K.mat("grey").cbox(p + V(0, 0, 0.12), (2.0, 2.0, 0.25))
    for a, b in ((0.703, 0.221), (0.236, 0.216)):
        K.mat("grey").cbox((x - 2 * x * a, -y + 2 * y * b, h - 0.25), (2.6, 1.9, 0.5))
    K.mat("steelD").rail([(-x, -y, h), (x, -y, h)], 1.1, 0.03, 2)
    # low annex and the coolers along the north-west side
    K.mat("concL").box((11.5, y, 0), (19, y + 8.5, 5.0))
    K.mat("white").box((11.7, y, 5.0), (18.8, y + 8.3, 5.1))
    for t in (-14.5, 4.0):
        K.mat("dark").box((t - 2.2, y + 0.5, 0.6), (t + 2.2, y + 3.4, 3.6))
        K.mat("steelD")
        for i in (-1.1, 1.1):
            K.lathe(
                (t + i, y + 1.95, 3.6), (t + i, y + 1.95, 3.9), [(0, 0.85), (1, 0.85), (1, 0.7), (0, 0.7)], 14
            )
    K.mat("grey")
    for x0, y0, t in ((580.5, 277.3, -27), (585.0, 288.5, -27)):
        K.frame((x0, y0, PAD), t)
        K.box((-3, -1.25, 0.2), (3, 1.25, 2.8))


def ribbed_box(K, w, d, h, ribs, mat="white"):
    """White insulated casing with horizontal stiffeners."""
    K.mat("white").box((-w / 2, -d / 2, 0), (w / 2, d / 2, h))
    K.mat(mat)
    for z in ribs:
        K.box((-w / 2 - 0.2, -d / 2 - 0.2, z - 0.12), (w / 2 + 0.2, d / 2 + 0.2, z + 0.12))


def cold_boxes(K):
    # distillation column casing, 60.7 m tall
    K.frame((636.0, 230.3, PAD), 3.3)
    w, d, h = 6.4, 6.7, 60.7
    ribbed_box(K, w, d, h, np.arange(2.6, h - 1, 2.63))
    K.mat("steelD")
    levels = [6.5, 13.0, 19.5, 26.0, 32.0, 38.0, 43.5, 49.0, 54.5]
    for i, z in enumerate(levels):  # platforms on the south side; their heights are spread evenly, guess
        y0, y1 = -d / 2 - 1.5, -d / 2
        K.mat("grey").box((-w / 2 - 1.2, y0, z - 0.12), (w / 2, y1, z))
        K.mat("steel").rail(
            [(w / 2, y1, z), (w / 2, y0, z), (-w / 2 - 1.2, y0, z), (-w / 2 - 1.2, y1, z)], 1.1, 0.035, 2
        )
        for t in (-w / 2, w / 2 - 0.3):
            K.beam((t, y0 + 0.1, z - 0.15), (t, y1, z - 1.5), 0.12)
        up = (levels + [h])[i + 1] - z
        K.ladder((-1.2 if i % 2 else 1.2, y1 - 0.25, z), up + 1)
    K.ladder((1.2, -d / 2 - 0.25, 0), levels[0] + 1)
    top = [
        (-w / 2, -d / 2, h),
        (w / 2, -d / 2, h),
        (w / 2, d / 2, h),
        (-w / 2, d / 2, h),
        (-w / 2, -d / 2, h),
    ]
    K.rail(top, 1.1, 0.035, 2)
    K.mat("steelD").tube((-w / 2 + 0.7, -d / 2 + 0.7, h), (-w / 2 + 0.7, -d / 2 + 0.7, h + 1.6), 0.45, 12)
    # second cold box, 26 m
    K.frame((652.0, 221.9, PAD), 4.1)
    w, d, h = 9.7, 9.0, 26.0
    ribbed_box(K, w, d, h, [3.2, 6.6, 10.0, 13.4, 16.6, 19.8], "concL")
    K.mat("steelD")
    for x, y in ((-2.6, -1.0), (2.3, 2.7), (2.4, 0.4)):
        K.tube((x, y, h), (x, y, h + 0.5), 0.35, 12)
    K.mat("steel").tube((-w / 2, 1.5, 22.8), (-w / 2 - 1.8, 1.5, 22.8), 0.4, 12)
    flange(K, (-w / 2 - 1.8, 1.5, 22.8), (1, 0, 0), 0.4)
    # lower casing behind it with an open steel top and the large pale pipe
    K.mat("white").box((-3.8, d / 2, 0), (4.4, d / 2 + 6.4, 13.0))
    K.box((-3.95, d / 2, 8.2), (4.55, d / 2 + 6.55, 8.4))
    y0, y1 = d / 2 + 0.3, d / 2 + 6.2
    for x in (-3.6, 0.3, 4.2):
        for y in (y0, y1):
            K.beam((x, y, 13), (x, y, 19), 0.3)
        K.beam((x, y0, 19), (x, y1, 19), 0.3)
    for y in (y0, y1):
        for z in (16, 19):
            K.beam((-3.6, y, z), (4.2, y, z), 0.3)
        K.beam((-3.6, y, 13), (0.3, y, 16), 0.18)
        K.beam((4.2, y, 13), (0.3, y, 16), 0.18)
    K.mat("grey").box((-3.6, y0, 15.9), (4.2, y1, 16.0))
    K.mat("steel").rail([(4.2, y0, 16), (4.2, y1, 16), (-3.6, y1, 16), (-3.6, y0, 16)], 1.1, 0.035, 2)
    K.mat("concL").pipe(
        [(-2.4, y1 - 1, 13), (-2.4, y1 - 1, 20.5), (-0.5, y0 + 1, 20.5), (1.4, y0 + 1, 17)], 0.55, 14, 1.6
    )
    K.frame()
    # braces from the column to the second box and to the steel frame, all measured
    K.mat("white")
    for a, b, r in (
        ((639.4, 227.2, 37.5), (647.2, 217.5, 27.2), 0.38),
        ((639.1, 233.8, 37.7), (646.6, 247.7, 16.3), 0.38),
        ((639.4, 227.2, 31.0), (647.0, 226.0, 27.2), 0.22),
        ((647.0, 226.0, 27.2), (642.9, 240.8, 27.0), 0.2),
        ((639.1, 233.8, 31.0), (642.9, 240.8, 27.0), 0.2),
        ((647.2, 217.5, 27.2), (639.4, 227.0, 18.0), 0.2),
    ):
        K.tube(a, b, r, 12)
        for p in (a, b):
            K.cbox(p, (0.7, 0.7, 0.9))
    # liquid tank and the finned vaporizer beside the column
    K.mat("white").tank((636.8, 218.4, PAD + 0.9), (636.8, 218.4, PAD + 14.9), 2.0, 0.45, 24)
    for a in (45, 135, 225, 315):
        q = V(636.8 + 1.7 * math.cos(math.radians(a)), 218.4 + 1.7 * math.sin(math.radians(a)), PAD)
        K.beam(q, q + V(0, 0, 2.2), 0.3)
    K.mat("steel")
    for i in range(3):
        for j in range(4):
            x, y = 642.6 + i * 0.85, 215.3 + j * 0.85
            K.cbox((x, y, PAD + 4.4), (0.7, 0.06, 7.2))
            K.cbox((x, y, PAD + 4.4), (0.06, 0.7, 7.2))
    for z in (0.7, 8.1):
        K.mat("steelD").cbox((643.45, 216.6, PAD + z), (2.8, 3.6, 0.2))


def frame_bay(K, w, d, h, nx, ny, w0=0.42):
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
        K.ibeam((x, ys[0], h), (x, ys[-1], h), 0.35, 0.5)
    for y in ys:
        K.ibeam((xs[0], y, h), (xs[-1], y, h), 0.35, 0.5)
    for a, b in ((0, 1), (-1, -2)):  # plan bracing in the end bays
        K.beam((xs[a], ys[0], h), (xs[b], ys[-1], h), 0.22)
        K.beam((xs[b], ys[0], h), (xs[a], ys[-1], h), 0.22)
    for y in (ys[0], ys[-1]):
        K.beam((xs[0], y, h / 2), (xs[-1], y, h / 2), 0.28)
        for a, b in ((0, 1), (-1, -2)):
            K.beam((xs[a], y, 0.2), (xs[b], y, h / 2), 0.24)
            K.beam((xs[b], y, h / 2), (xs[a], y, h), 0.24)
    for x in (xs[0], xs[-1]):
        K.beam((x, ys[0], h / 2), (x, ys[-1], h / 2), 0.28)
        K.beam((x, ys[0], 0.2), (x, ys[1], h / 2), 0.24)
        K.beam((x, ys[-1], 0.2), (x, ys[-2], h / 2), 0.24)


def frames(K):
    """The two white steel frames. Their outlines are measured, the equipment inside is a guess."""
    K.frame((649.1, 241.4, PAD), COLD)
    w, d, h = 15.6, 13.6, 14.0
    frame_bay(K, w, d, h, 3, 3)
    for z in (4.6, 9.2):
        K.mat("grey").box((-w / 2 + 0.3, d / 2 - 3.2, z - 0.1), (w / 2 - 0.3, d / 2 - 0.3, z))
        K.box((-w / 2 + 0.3, -d / 2 + 0.3, z - 0.1), (-w / 2 + 3.2, d / 2 - 3.2, z))
        y = d / 2 + 0.1
        K.mat("steel").rail([(-w / 2, y, z), (w / 2, y, z)], 1.1, 0.035, 2)
    for x in (-w / 2 + 0.6, w / 2 - 1.4):
        K.ladder((x, d / 2 + 0.35, 0), 10.2)
    K.mat("white")
    for x, r, top in ((-4.6, 1.0, 11.5), (-0.6, 1.25, 12.4), (4.2, 0.9, 10.6)):
        K.tank((x, -1.6, 0.6), (x, -1.6, top), r, 0.5, 20)
    K.mat("concL")
    for pts in (
        [(-4.6, -1.6, 11.4), (-4.6, -1.6, 13.0), (-0.6, -1.6, 13.0), (-0.6, 3.6, 13.0), (-0.6, 3.6, 5.0)],
        [(4.2, -1.6, 10.5), (4.2, -1.6, 12.6), (4.2, 4.0, 12.6), (4.2, 4.0, 3.0)],
        [(-6.4, -4.6, 5.8), (-6.4, 2.0, 5.8), (6.4, 2.0, 5.8), (6.4, -4.6, 5.8)],
    ):
        K.pipe(pts, 0.4, 14, 1.6)
    K.mat("steelD")
    for i in range(4):
        K.tank((-5.6 + i * 3.6, -5.6, 1.4), (-3.2 + i * 3.6, -5.6, 1.4), 0.7, 0.5, 16)
    # valve frame between the two absorbers
    K.frame((668.8, 239.4, PAD), COLD)
    frame_bay(K, 8.0, 18.6, 7.6, 1, 4, 0.34)
    for y in (-6.9, -2.3, 2.3, 6.9):
        K.mat("white").pipe([(-3.0, y, 1.6), (-3.0, y, 6.4), (3.0, y, 6.4), (3.0, y, 1.6)], 0.34, 12, 1.6)
        K.mat("steelD").tube((0, y, 5.9), (0, y, 7.0), 0.5, 12)
        K.mat("steel")
        flange(K, (-1.4, y, 6.4), (1, 0, 0), 0.34)
        flange(K, (1.4, y, 6.4), (1, 0, 0), 0.34)
    K.mat("concL")
    for x in (-2.2, 2.2):
        K.tube((x, -9, 2.2), (x, 9, 2.2), 0.45, 14)
    K.mat("white")
    for x, y, z in ((-5.3, -7.2, 13.5), (-4.6, -3.0, 11.0), (-4.9, 5.6, 12.5)):  # silencers
        K.tube((x, y, 0), (x, y, z - 4), 0.28, 12)
        K.tube((x, y, z - 4), (x, y, z), 0.5, 14)
    K.frame()


def absorbers(K):
    """Two insulated air purifiers with their top and bottom pipes."""
    for (x, y), s in (((668.4, 252.8), 1), ((670.2, 226.0), -1)):
        z0, z1, r = PAD + 1.2, PAD + 12.4, 2.6
        K.mat("grey").tank((x, y, z0), (x, y, z1), r, 0.42, 32)
        K.mat("steelD").lathe((x, y, PAD), (x, y, z0 + 1.2), [(0, r * 0.98), (1, r * 0.98)], 32, False)
        for z in (3.4, 6.6, 9.8):
            K.lathe((x, y, PAD + z), (x, y, PAD + z + 0.08), [(0, r * 1.012), (1, r * 1.012)], 32, False)
        K.mat("white").tube((x, y, z1 - 0.05), (x, y, z1 + 0.12), 0.75, 20)
        K.mat("steel")
        K.pipe(
            [(x, y, z1), (x, y, z1 + 1.3), (x - 3.4, y - s * 3.2, z1 + 1.3), (x - 3.4, y - s * 3.2, PAD + 3)],
            0.5,
            16,
            1.7,
        )
        flange(K, (x, y, z1 + 0.35), (0, 0, 1), 0.5)
        K.pipe(
            [
                (x + 1.9, y, PAD + 1.9),
                (x + 5.4, y, PAD + 1.9),
                (x + 5.4, y - s * 6.0, PAD + 1.9),
                (x + 2.6, y - s * 6.0, PAD + 1.9),
            ],
            0.6,
            16,
            1.7,
        )
        flange(K, (x + 3.0, y, PAD + 1.9), (1, 0, 0), 0.6)
    # wide duct over the frames to the lower casing
    K.pipe(
        [
            (651.0, 236.5, PAD + 16.5),
            (651.0, 240.0, PAD + 16.5),
            (663.6, 238.0, PAD + 16.5),
            (663.6, 238.0, PAD + 2.5),
        ],
        0.6,
        16,
        1.7,
    )


def rack(K):
    """Galvanised pipe rack from the compressor hall along the north side of the frames."""
    K.frame((646.0, 251.6, PAD), 4.0)
    w, h = 4.6, 7.6
    K.mat("steel")
    for x in np.linspace(-15, 14, 7):
        for y in (-w / 2, w / 2):
            K.ibeam((x, y, 0), (x, y, h), 0.3, 0.3)
            K.cbox((x, y, 0.04), (0.6, 0.6, 0.08))
        for z in (5.0, h):
            K.ibeam((x, -w / 2, z), (x, w / 2, z), 0.28, 0.35)
    for y, z, r, x0, x1 in (
        (-1.7, h, 0.45, -22.0, 12.0),
        (-0.5, h, 0.24, -20.5, 15.5),
        (0.4, h, 0.3, -21.0, 15.5),
        (1.4, h, 0.33, -21.5, 13.0),
        (2.0, h, 0.09, -18.0, 15.5),
        (-1.4, 5.0, 0.38, -21.5, 8.0),
        (-0.1, 5.0, 0.22, -20.0, 15.0),
        (1.1, 5.0, 0.28, -20.0, 15.0),
    ):
        zc = z + 0.18 + r
        K.mat("grey").tube((x0, y, zc), (x1, y, zc), r, 14)
        for t in np.arange(x0 + 5.5, x1, 6.0):
            K.lathe((t - 0.05, y, zc), (t + 0.05, y, zc), [(0, r * 1.06), (1, r * 1.06)], 14, False)
        flange(K, (x1, y, zc), (1, 0, 0), r)
    # drops into the frame on one side and to the ground vessel on the other
    for x, r in ((-9, 0.3), (-3, 0.36), (4, 0.3)):
        K.pipe([(x, -0.2, h + 0.5), (x, -4.4, h + 0.5), (x, -4.4, 3.0)], r, 14, 1.6)
    for x, r in ((-7.5, 0.24), (0.0, 0.24)):
        K.pipe([(x, 0.4, h + 0.5), (x, 3.9, h + 0.5), (x, 3.9, 2.2)], r, 12, 1.6)
    K.mat("white").tank((-8.4, 3.9, 1.6), (0.9, 3.9, 1.6), 0.62, 0.4, 20)
    K.mat("steelD")
    for x in (-6.6, -0.9):
        K.cbox((x, 3.9, 0.5), (0.3, 1.1, 1.0))


def electrical(K):
    """Dark electrical building on the western arm, its transformers and the new concrete building."""
    K.frame((519.3, 228.0, PAD), -28.5)
    x, y, h = 13.3, 5.4, 5.0
    K.mat("dark").box((-x, -y, 0.5), (x, y, h - 0.25))
    K.mat("roof").box((-x - 0.15, -y - 0.15, h - 0.25), (x + 0.15, y + 0.15, h))
    K.mat("concD").box((-x, -y, 0), (x, y, 0.5))
    K.mat("black")
    for t in np.arange(-x + 2.2, x, 2.2):
        for s in (-1, 1):
            K.cbox((t, s * y, 2.6), (0.05, 0.05, 4.2))
    for t in (-9, 8):
        K.mat("grey").cbox((t, y, 1.7), (1.0, 0.06, 2.2))
    K.mat("steel").stair((x + 3.0, -2.6, 0), (x + 0.2, -2.6, 0.9))
    K.mat("concL").box((-6.5, y + 1.2, 0), (9.5, y + 5.6, 0.2))
    for t in (-3.8, 1.4, 6.6):  # three transformers with radiators
        c = y + 3.4
        K.mat("dark").box((t - 1.1, c - 1.0, 0.3), (t + 1.1, c + 1.0, 2.5))
        for i in np.linspace(-0.9, 0.9, 7):
            K.cbox((t + i, c + 1.35, 1.4), (0.07, 0.6, 1.7))
            K.cbox((t + i, c - 1.35, 1.4), (0.07, 0.6, 1.7))
        K.mat("grey")
        for i in (-0.6, 0, 0.6):
            K.tube((t + i, c, 2.5), (t + i, c, 3.1), 0.11, 8)
    # concrete building finished in November, seen from the ground and from above; size is a guess
    K.frame((538.8, 216.6, PAD), -28.5)
    K.mat("concL").box((-5, -4.8, 0), (5, 4.8, 5.6))
    for a, b in (
        ((-5, -4.8), (5, -4.8)),
        ((5, -4.8), (5, 4.8)),
        ((5, 4.8), (-5, 4.8)),
        ((-5, 4.8), (-5, -4.8)),
    ):
        K.beam((*a, 5.9), (*b, 5.9), 0.3, 0.8)
    K.mat("glass")
    for t in (-3, 0, 3):
        K.cbox((t, 4.8, 2.9), (1.5, 0.08, 1.0))
        K.cbox((5, t, 2.9), (0.08, 1.5, 1.0))
    K.cbox((-4.2, 4.8, 1.1), (0.95, 0.08, 2.2))


def fan_unit(K, x, y, z):
    """Factory-made cooler, 14.2 m long, with two rows of eight fans."""
    w, d, h = 14.2, 3.8, 4.3
    K.mat("dark").box((x - w / 2, y - d / 2 + 0.35, z + 0.9), (x + w / 2, y + d / 2 - 0.35, z + h - 0.35))
    K.mat("steelD").box((x - w / 2, y - d / 2, z + h - 0.35), (x + w / 2, y + d / 2, z + h))
    pitch = w / 8
    for i in range(9):
        t = x - w / 2 + i * pitch
        for s in (-1, 1):
            K.beam((t, y + s * d / 2, z), (t, y + s * d / 2, z + 2.0), 0.12)
            K.beam((t, y + s * d / 2, z + 2.0), (t, y + s * (d / 2 - 0.3), z + h - 0.35), 0.1)
    for s in (-1, 1):
        K.beam((x - w / 2, y + s * d / 2, z + 2.0), (x + w / 2, y + s * d / 2, z + 2.0), 0.12)
    for i in range(8):
        for s in (-1, 1):
            p = V(x - w / 2 + (i + 0.5) * pitch, y + s * 0.88, z + h)
            K.mat("steel").lathe(p, p + V(0, 0, 0.3), [(0, 0.82), (1, 0.8), (1, 0.7), (0.1, 0.68)], 16, False)
            K.mat("black").tube(p + V(0, 0, 0.02), p + V(0, 0, 0.05), 0.7, 16)
            K.tube(p + V(0, 0, 0.05), p + V(0, 0, 0.22), 0.16, 8)


def cooling_tower(K):
    """Raised concrete deck with four fan coolers behind tall walls. Local x runs south-east."""
    K.frame((486.2, 246.8, PAD), SPUR)
    x, y, deck, top = 16.1, 9.6, 5.0, 9.5
    K.mat("concL").box((-x, -y, deck - 0.5), (x, y, deck))
    K.box((-x, -y, 0), (x, y, 0.15))
    K.mat("steel")
    xs = np.linspace(-x, x, 7)
    for t in xs:
        for s in (-1, 0, 1):
            K.ibeam((t, s * (y - 0.3), 0), (t, s * (y - 0.3), deck - 0.5), 0.35, 0.35)
        K.ibeam((t, -y, deck - 0.75), (t, y, deck - 0.75), 0.3, 0.5)
    # south-west side: precast panels between posts, the two northern bays open below the deck
    for i, (a, b) in enumerate(zip(xs, xs[1:])):
        z0 = 3.6 if i < 2 else 0.0
        n = 2 if i < 2 else 4
        for k in range(n):
            u, v = z0 + (top - z0) * k / n, z0 + (top - z0) * (k + 1) / n
            K.mat("dark" if i < 2 else "conc" if k < 2 else "concD")
            K.box((a + 0.16, -y - 0.3, u + 0.03), (b - 0.16, -y - 0.1, v - 0.03))
    K.mat("concL")
    for t in xs:
        K.cbox((t, -y - 0.2, top / 2 + 0.1), (0.32, 0.42, top + 0.2))
    # south-east side: dark ribbed sheet in two lifts
    for z0, z1 in ((0.1, deck - 0.1), (deck + 0.1, top)):
        K.mat("dark").box((x + 0.1, -y, z0), (x + 0.25, y, z1))
        K.mat("black")
        for t in np.arange(-y + 0.4, y, 0.6):
            K.cbox((x + 0.27, t, (z0 + z1) / 2), (0.05, 0.12, z1 - z0))
    K.mat("white").cbox((x + 0.25, 0, deck), (0.14, 2 * y, 0.16))
    K.mat("steel").stair((x + 1.2, y - 5.5, 0), (x + 1.2, y + 0.6, deck))
    K.rail([(-x, -y, deck), (-x, y, deck), (x, y, deck)], 1.1, 0.035, 2)
    for a, b in ((-9.0, -3.7), (7.0, -3.8), (-8.8, 6.3), (7.4, 6.2)):
        fan_unit(K, a, b, deck)
    # supply and return headers under the deck; route is a guess
    K.mat("steel")
    for s in (-1.0, 1.0):
        K.pipe([(x - 2, s, deck - 1.5), (-x - 1.2, s, deck - 1.5), (-x - 1.2, s, 0.4)], 0.4, 14, 1.6)


def level_dunes():
    """Press terrain points under the pad below its surface: the lidar still has the old dunes."""
    ring = WALL + RAIL[1:]

    def inside(x, y):
        hit = False
        for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1]):
            if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
                hit = not hit
        return hit

    for o in bpy.data.objects:
        if o.type == "MESH" and o.parent and o.parent.name == "GRP_site":
            for v in o.data.vertices:
                if v.co.z > PAD - 0.4 and 450 < v.co.x < 700 and inside(v.co.x, v.co.y):
                    v.co.z = PAD - 0.4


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
    level_dunes()
    K.frame()
    return K.done()
