"""Raptor 3, sea level, as it flies on the booster. Heights and radii read off SpaceX's side-by-side photo of
Raptor 1, 2 and 3 (August 2024), scaled to the published 1.3 m nozzle exit (+-0.02 m). Pipe routes, the cover
over the methane pump and the markings are from a photo of a V3 booster with its engines (+-0.05 m).

Frame: z up from the nozzle exit, chamber axis at x = y = 0, methane pump at -x, main methane pipe at +y."""

import math

import bpy
import numpy as np

from kit import Kit, V, unit

PUMP_X = -0.55
EXIT_R = 0.648
# where the feed lines enter the booster's bulkhead: x and radius of the oxygen and the methane line
OXYGEN_LINE, METHANE_LINE = (0.0, 0.12), (PUMP_X, 0.075)

LUGS, LUG_R, LUG_Z = (-38, 38), 0.255, 2.115  # eyes for the steering actuators

# outer walls as (height, radius); smooth() rounds them, a repeated height is a step
BELL = (
    (0, EXIT_R),
    (0.1, 0.637),
    (0.25, 0.612),
    (0.45, 0.57),
    (0.65, 0.518),
    (0.85, 0.455),
    (1.02, 0.39),
    (1.06, 0.373),
)
BELL_INSIDE = (
    (0, EXIT_R - 0.02), (0.25, 0.592), (0.45, 0.55), (0.65, 0.498), (0.85, 0.435), (1.05, 0.355),
    (1.2, 0.285),
    (1.35, 0.205), (1.46, 0.145), (1.53, 0.122), (1.6, 0.14), (1.68, 0.17), (1.85, 0.17),
)  # fmt: skip
CONE = (
    (1.06, 0.365),
    (1.1, 0.352),
    (1.145, 0.345),
    (1.19, 0.335),
    (1.225, 0.3),
    (1.31, 0.258),
    (1.4, 0.21),
    (1.46, 0.185),
)
THROAT = (
    (1.46, 0.165),
    (1.51, 0.135),
    (1.545, 0.13),
    (1.58, 0.138),
    (1.61, 0.16),
    (1.625, 0.17),
    (1.64, 0.18),
    (1.67, 0.19),
)
BARREL = ((1.67, 0.2), (1.7, 0.207), (1.75, 0.209), (1.81, 0.209), (1.85, 0.215))
NECK = ((1.85, 0.225), (1.885, 0.245), (1.93, 0.25))
METHANE_OUTLET = (
    (1.925, 0.172), (1.9, 0.15), (1.875, 0.124), (1.85, 0.121), (1.83, 0.125), (1.8, 0.118), (1.765, 0.108),
    (1.73, 0.11), (1.69, 0.123), (1.66, 0.127), (1.63, 0.121), (1.61, 0.11), (1.585, 0.105),
)  # fmt: skip
# cover over the methane pump and its valves: height, share of the full outline
PUMP_COVER = (
    (2.03, 0.72), (2.05, 0.82), (2.1, 0.93), (2.17, 0.98), (2.235, 1), (2.235, 1.05), (2.247, 1.05),
    (2.247, 0.99),
    (2.28, 0.86), (2.32, 0.6), (2.345, 0.42), (2.36, 0.37),
)  # fmt: skip
# strokes of the stencilled markings, as (across, up) in a box 0.6 wide and 1 high, with the stencil's gaps
STROKES = {
    "0": (((0.24, 0), (0.08, 0.12), (0, 0.3), (0, 0.7), (0.08, 0.88), (0.24, 1)),
          ((0.36, 0), (0.52, 0.12), (0.6, 0.3), (0.6, 0.7), (0.52, 0.88), (0.36, 1))),
    "1": (((0.1, 0.8), (0.3, 1), (0.3, 0.56)), ((0.3, 0.46), (0.3, 0))),
    "2": (((0, 0.74), (0.08, 0.93), (0.3, 1), (0.54, 0.9), (0.58, 0.7), (0.4, 0.44)), ((0.33, 0.36),
          (0, 0), (0.6, 0))),
    "3": (((0.02, 0.86), (0.22, 1), (0.48, 0.94), (0.55, 0.74), (0.45, 0.58), (0.24, 0.53)),
          ((0.45, 0.48), (0.6, 0.28), (0.5, 0.06), (0.26, 0), (0, 0.14))),
    "4": (((0.42, 0), (0.42, 0.2)), ((0.6, 0.27), (0, 0.27), (0.42, 1), (0.42, 0.37))),
    "5": (((0.56, 1), (0.08, 1), (0.05, 0.56)), ((0.12, 0.58), (0.36, 0.64), (0.58, 0.48), (0.58, 0.18),
          (0.4, 0), (0, 0.06))),
    "6": (((0.5, 0.95), (0.3, 1), (0.08, 0.8), (0, 0.45), (0.04, 0.14), (0.24, 0)),
          ((0.36, 0), (0.56, 0.12), (0.58, 0.42), (0.38, 0.58), (0.12, 0.5))),
    "7": (((0, 1), (0.6, 1), (0.42, 0.55)), ((0.38, 0.45), (0.22, 0))),
    "8": (((0.25, 0.54), (0.05, 0.7), (0.1, 0.95), (0.25, 1)), ((0.35, 1), (0.5, 0.95), (0.55, 0.7),
          (0.35, 0.54)),
          ((0.25, 0.46), (0, 0.28), (0.06, 0.05), (0.25, 0)), ((0.35, 0), (0.54, 0.05), (0.6, 0.28),
          (0.35, 0.46))),
    "9": (((0.1, 0.05), (0.3, 0), (0.52, 0.2), (0.6, 0.55), (0.56, 0.86), (0.36, 1)),
          ((0.24, 1), (0.04, 0.88), (0.02, 0.58), (0.22, 0.42), (0.48, 0.5))),
    "T": (((0, 1), (0.6, 1)), ((0.3, 0.9), (0.3, 0))),
    "C": (((0.6, 0.85), (0.35, 1), (0.08, 0.86), (0, 0.5), (0.08, 0.14), (0.35, 0), (0.6, 0.15)),),
    "A": (((0, 0), (0.3, 1), (0.6, 0)), ((0.18, 0.3), (0.42, 0.3))),
    "S": (((0.56, 0.86), (0.3, 1), (0.04, 0.84), (0.08, 0.6), (0.5, 0.42), (0.58, 0.16), (0.3, 0),
          (0, 0.14)),),
    "N": (((0, 0), (0, 1), (0.6, 0), (0.6, 1)),),
}  # fmt: skip


def smooth(profile, steps=2):
    """Catmull-Rom curve through the points of a profile or path."""
    p = np.array(profile, float)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for a, b, c, d in zip(p, p[1:], p[2:], p[3:]):
        for u in np.arange(steps) / steps:
            out.append(b + 0.5 * u * (c - a + u * (2 * a - 5 * b + 4 * c - d + u * (3 * (b - c) + d - a))))
    return [*out, p[-2]]


def turned(K, profile, n, x=0.0, y=0.0):
    """Open body of revolution about the vertical through (x, y); profile = (height, radius)."""
    z0, z1 = profile[0][0], profile[-1][0]
    K.lathe((x, y, z0), (x, y, z1), [((z - z0) / (z1 - z0), r) for z, r in profile], n, False)


def torus(K, x, z, r, tube, n=28, m=11):
    """Horizontal ring pipe round (x, 0)."""
    angles = [2 * math.pi * k / m for k in range(m + 1)]
    profile = [(0.5 + 0.5 * math.sin(a), r + tube * math.cos(a)) for a in angles]
    K.lathe((x, 0, z - tube), (x, 0, z + tube), profile, n, False)


def swept(K, path, r, n=10, steps=3):
    """Smooth pipe through the points; r: one radius, or one per point."""
    radii = [r] * len(path) if np.isscalar(r) else r
    pts = np.array(smooth([(*p, q) for p, q in zip(path, radii)], steps))
    v = []
    a = None
    for i, p in enumerate(pts):
        t = unit(pts[min(i + 1, len(pts) - 1)][:3] - pts[max(i - 1, 0)][:3])
        if a is None:
            a = np.cross(t, V(0, 0, 1) if abs(t[2]) < 0.9 else V(1, 0, 0))
        a = unit(a - t * (a @ t))
        b = np.cross(t, a)
        for k in range(n):
            c = 2 * math.pi * k / n
            v.append(p[:3] + (a * math.cos(c) + b * math.sin(c)) * p[3])
    m = len(pts)
    K.add(
        v,
        [
            (j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i)
            for j in range(m - 1)
            for i in range(n)
        ]
        + [tuple(range(n)), tuple((m - 1) * n + i for i in range(n))],
    )


def squarish(K, sections, n=32, turn=0.0):
    """Closed body with rounded-square sections (height, half width, power): power 2 is a circle."""
    v = []
    for z, r, power in sections:
        for k in range(n):
            a = 2 * math.pi * k / n
            c, s = math.cos(a), math.sin(a)
            q = r / (abs(c) ** power + abs(s) ** power) ** (1 / power)
            v.append((q * math.cos(a + turn), q * math.sin(a + turn), z))
    m = len(sections)
    f = [
        (j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i)
        for j in range(m - 1)
        for i in range(n)
    ]
    K.add(v, [*f, tuple(range(n)), tuple((m - 1) * n + i for i in range(n))])


def squarish_along(K, p, d, length, half):
    """Box with rounded edges from p along the horizontal direction d."""
    t = V(-d[1], d[0], 0)
    v = []
    for u, k in ((0, 0.8), (0.08, 1), (0.92, 1), (1, 0.8)):
        for a in np.radians(np.arange(16) * 22.5):
            c, q = math.cos(a), math.sin(a)
            w = half * k / (c**4 + q**4) ** 0.25
            v.append(p + d * length * u + t * w * c + V(0, 0, w * q))
    f = [
        (16 * j + i, 16 * j + (i + 1) % 16, 16 * j + 16 + (i + 1) % 16, 16 * j + 16 + i)
        for j in range(3)
        for i in range(16)
    ]
    K.add(v, [*f, tuple(range(16)), tuple(range(48, 64))])


def studs(K, c, d, r, n, length, w, first=0.0):
    """n studs of the given length on a bolt circle round c, each with a hexagonal nut at its foot."""
    c, d = V(*c), unit(V(*d))
    _, a, b = K._fr(c, c + d)
    foot = [(0, w * 0.58, 6), (w, w * 0.58, 6)]
    pin = [(w, w * 0.32, 4), (length, w * 0.32, 4)]
    for i in range(n):
        t = first + 2 * math.pi * i / n
        p = c + (a * math.cos(t) + b * math.sin(t)) * r
        for ends in (foot, pin) if length > w else (foot,):
            m = ends[0][2]
            turns = [2 * math.pi * k / m for k in range(m)]
            v = [p + d * h + (a * math.cos(k) + b * math.sin(k)) * q for h, q, _ in ends for k in turns]
            K.add(v, [tuple(range(m, 2 * m)), *[(k, (k + 1) % m, m + (k + 1) % m, m + k) for k in range(m)]])


def plate_outline(grow=0.0, n=18):
    """Plate that carries both pumps: a large and a small disc joined by hollow flanks."""
    big, small = 0.292 + grow, 0.236 + grow
    a0, b0 = math.radians(128), math.radians(62)
    front = [(big * math.cos(a), big * math.sin(a)) for a in np.linspace(-a0, a0, n)]
    back = [
        (PUMP_X + small * math.cos(a), small * math.sin(a)) for a in np.linspace(b0, 2 * math.pi - b0, n - 6)
    ]
    waist = (-0.315, 0.206 + grow)
    flank = smooth([front[-1], waist, back[0]], 4)[1:-1]
    return [*front, *flank, *back, *[(x, -y) for x, y in flank[::-1]]]


def nozzle_and_chamber(K):
    K.mat("engine")
    turned(K, smooth(BELL), 40)
    K.lathe((0, 0, 0), (0, 0, 0.01), [(0, EXIT_R), (0, EXIT_R - 0.02)], 40, False)  # lip
    turned(K, [(1.055, 0.374), (1.055, 0.366), (1.063, 0.366)], 40)  # joint line above the bell
    turned(K, smooth(CONE), 32)
    turned(K, smooth(THROAT), 24)
    turned(K, [(1.6, 0.13), (1.6, 0.168), (1.632, 0.168), (1.632, 0.15)], 24)
    turned(K, BARREL, 28)
    turned(K, NECK, 28)
    torus(K, 0, 1.183, 0.365, 0.038, 40)  # lower and upper methane manifold
    torus(K, 0, 1.458, 0.183, 0.057, 32, 12)
    torus(K, 0, 1.672, 0.192, 0.034)
    torus(K, 0, 1.848, 0.24, 0.047, 32)
    for z, r, turns in (
        (1.183, 0.403, (20, 75, 128, 250)),
        (1.458, 0.24, (55, 118, 300)),
        (1.672, 0.226, (115, 10)),
    ):
        for a in turns:  # sensor bosses
            e = V(math.cos(math.radians(a)), math.sin(math.radians(a)), 0)
            K.tube(e * (r - 0.01) + V(0, 0, z), e * (r + 0.014) + V(0, 0, z), 0.012, 6)
    K.mat("inconel")
    turned(K, BELL_INSIDE, 40)
    K.lathe((0, 0, 1.85), (0, 0, 1.86), [(0, 0.17), (0, 0.001)], 24, False)  # injector face


def pump_plate(K):
    """Two flanges bolted face to face, with a groove between them and lugs on the rim."""
    K.mat("engine")
    for z0, z1, grow in ((1.922, 1.968, 0), (1.968, 1.982, -0.008), (1.982, 2.03, 0)):
        K.prism(plate_outline(grow), z0, z1)
    for x, a in ((0, -70), (0, 25), (0, 95), (PUMP_X, 120), (PUMP_X, 180), (PUMP_X, 240)):
        r = 0.292 if x == 0 else 0.236
        e = V(math.cos(math.radians(a)), math.sin(math.radians(a)), 0)
        for z in (1.94, 2.008):
            K.beam(V(x, 0, z) + e * (r - 0.01), V(x, 0, z) + e * (r + 0.018), 0.045, 0.024)


def oxygen_pump(K):
    """Pump and preburner on the chamber axis, up to the oxygen inlet."""
    K.mat("steelD")
    studs(K, (0, 0, 2.03), (0, 0, 1), 0.245, 30, 0.05, 0.03)
    K.mat("taupe")
    turned(K, [(2.03, 0.215), (2.05, 0.215), (2.055, 0.205), (2.11, 0.2), (2.2, 0.168), (2.2, 0.15)], 32)
    K.mat("alu")
    turned(K, [(2.2, 0.15), (2.2, 0.163), (2.225, 0.163), (2.225, 0.15)], 32)
    for a in LUGS:  # pairs of lugs for the steering actuators
        e = V(math.cos(math.radians(a)), math.sin(math.radians(a)), 0)
        t = V(-e[1], e[0], 0)
        for q in (-0.03, 0.03):
            hole = e * LUG_R + t * q + V(0, 0, LUG_Z)
            K.beam(e * 0.17 + t * q + V(0, 0, LUG_Z), hole, 0.016, 0.076)
            K.tube(hole - t * 0.008, hole + t * 0.008, 0.038, 12)
        K.tube(hole - t * 0.075, hole + t * 0.015, 0.016, 8)
    K.mat("inconel")
    body = smooth(
        [
            (2.225, 0.158, 2), (2.27, 0.163, 2), (2.31, 0.172, 2), (2.335, 0.185, 2.1), (2.36, 0.178, 2.2),
            (2.39, 0.188, 2.6), (2.42, 0.196, 3.2), (2.47, 0.2, 3.8), (2.556, 0.204, 4),
        ],
        2,
    )  # fmt: skip
    squarish(K, body)
    for a in range(0, 360, 45):  # injectors round the preburner; the two towards the methane pump feed pipes
        e = V(math.cos(math.radians(a + 22.5)), math.sin(math.radians(a + 22.5)), 0)
        c = V(0, 0, 2.477)
        pipe = a in (135, 180)
        K.mat("inconel").lathe(
            c + e * 0.17, c + e * 0.25, [(0, 0.05), (0.9, 0.044), (1, 0.041), (1, 0.001)], 14, False
        )
        K.mat("alu" if pipe else "steelD")
        studs(K, c + e * 0.25, e, 0.032, 8, 0.008, 0.011)
        if not pipe:
            K.mat("alu").lathe(c + e * 0.25, c + e * 0.268, [(0, 0.027), (0.8, 0.024), (1, 0.001)], 8, False)
    K.mat("alu")
    squarish(K, [(2.556, 0.21, 4), (2.6, 0.212, 4)])
    K.mat("inconel")
    squarish(K, [(2.6, 0.222, 3), (2.622, 0.222, 3)])
    turned(K, [(2.62, 0.125), (2.645, 0.133), (2.7, 0.134), (2.77, 0.13), (2.77, OXYGEN_LINE[1])], 32)
    K.mat("steelD")
    studs(K, (0, 0, 2.622), (0, 0, 1), 0.182, 18, 0.075, 0.02)


def methane_pump(K):
    K.mat("engine")
    turned(K, smooth(METHANE_OUTLET[::-1]), 20, PUMP_X)
    turned(K, [(1.585, 0.105), (1.588, 0.1), (1.594, 0.1)], 20, PUMP_X)
    # outlet elbow: swings out behind, narrows, and feeds the cone below the upper manifold
    path = [(PUMP_X, 0, 1.6), (-0.555, -0.01, 1.53), (-0.545, -0.045, 1.45), (-0.49, -0.085, 1.4)]
    swept(
        K,
        [*path, (-0.4, -0.095, 1.385), (-0.3, -0.08, 1.385), (-0.17, -0.05, 1.385)],
        [0.102, 0.104, 0.1, 0.088, 0.066, 0.052, 0.05],
        16,
        2,
    )
    for p, q in (
        ((-0.655, 0.02, 1.52), (-0.668, 0.022, 1.52)),
        ((-0.51, 0.09, 1.55), (-0.507, 0.103, 1.55)),
        ((-0.59, -0.1, 1.36), (-0.6, -0.12, 1.345)),
    ):
        K.tube(p, q, 0.022, 10)
    K.mat("dark")
    # drawn round the pump and, towards the chamber, round the valves
    ends = ((PUMP_X, 0, 0.2, 75, 285), (-0.37, 0.05, 0.16, -75, 75))
    outline = [
        (x + q * math.cos(a), y + q * math.sin(a))
        for x, y, q, a0, a1 in ends
        for a in np.radians(np.linspace(a0, a1, 14))
    ]
    n = len(outline)
    v = [(PUMP_X + (x - PUMP_X) * k, y * k, z) for z, k in PUMP_COVER for x, y in outline]
    rows = range(len(PUMP_COVER) - 1)
    K.add(
        v,
        [
            (j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i)
            for j in rows
            for i in range(n)
        ],
    )
    # box over the pump's outlet joint
    d = unit(V(0.12, 0.45, 0))
    squarish_along(K, V(-0.62, 0.17, 2.12), d, 0.2, 0.075)
    K.mat("taupe")
    turned(K, [(2.35, METHANE_LINE[1]), (2.76, METHANE_LINE[1])], 16, PUMP_X)
    # main methane pipe: out past the plate, straight down and round into the upper manifold
    K.mat("engine")
    path = [
        (-0.6, 0.3, 2.13),
        (-0.56, 0.44, 2.13),
        (-0.48, 0.545, 2.06),
        (-0.42, 0.575, 1.9),
        (-0.35, 0.565, 1.72),
    ]
    swept(K, [*path, (-0.25, 0.48, 1.55), (-0.13, 0.32, 1.475), (0.0, 0.185, 1.458)], 0.057, 14)
    K.tube((-0.135, 0.327, 1.478), (-0.12, 0.306, 1.472), 0.0605, 18)


def small_pipes(K):
    K.mat("engine")
    # valve block to methane outlet; plate to the chamber's ring pipe; methane outlet to lower manifold
    swept(
        K,
        [
            (-0.33, 0.27, 2.08),
            (-0.33, 0.272, 1.95),
            (-0.34, 0.265, 1.86),
            (-0.4, 0.2, 1.76),
            (-0.49, 0.09, 1.67),
        ],
        0.0155,
        8,
    )
    swept(
        K,
        [
            (-0.27, 0.15, 1.93),
            (-0.27, 0.15, 1.75),
            (-0.2, 0.17, 1.62),
            (-0.1, 0.19, 1.545),
            (0.0, 0.2, 1.555),
            (0.03, 0.205, 1.65),
        ],
        0.012,
        8,
    )
    swept(K, [(-0.48, 0.06, 1.6), (-0.41, 0.115, 1.54), (-0.36, 0.125, 1.44), (-0.35, 0.125, 1.27)], 0.017, 8)
    turned(
        K,
        [(1.29, 0.017), (1.29, 0.021), (1.265, 0.021), (1.24, 0.02), (1.21, 0.032), (1.18, 0.045)][::-1],
        10,
        -0.35,
        0.125,
    )
    # big pipe on the other side: chamber's top ring to the lower manifold, narrower below a joint
    swept(
        K, [(0.1, -0.2, 1.848), (0.09, -0.31, 1.825), (0.08, -0.415, 1.71), (0.08, -0.45, 1.585)], 0.042, 12
    )
    swept(K, [(0.08, -0.45, 1.6), (0.08, -0.435, 1.48), (0.07, -0.395, 1.32), (0.06, -0.36, 1.19)], 0.034, 12)
    K.tube((0.08, -0.452, 1.605), (0.08, -0.45, 1.575), 0.045, 12)
    for y in (-0.2, 0.2):  # short loops under the ring round the chamber
        swept(K, [(0.08, y, 1.66), (0.085, y * 1.04, 1.59), (0.07, y * 0.97, 1.5)], 0.011, 6)
    swept(K, [(-0.2, -0.16, 1.93), (-0.23, -0.18, 1.78), (-0.19, -0.13, 1.68)], 0.012, 8)
    K.mat("alu")
    # igniter and spin-start lines arching from the preburner to the valves
    for a, end in ((157.5, (-0.335, 0.2, 2.3)), (202.5, (-0.38, -0.12, 2.3))):
        e = V(math.cos(math.radians(a)), math.sin(math.radians(a)), 0)
        p = e * 0.25 + V(0, 0, 2.477)
        x, y, z = end
        swept(K, [p, p + e * 0.05, (0.75 * x + 0.25 * p[0], y, 2.49), (x, y, 2.44), (x, y, z)], 0.017, 10)
        K.tube((x, y, z), (x, y, z + 0.03), 0.026, 10)


def surface(profile, z):
    """Radius of a turned profile at height z."""
    zs, radii = zip(*profile)
    return float(np.interp(z, zs, radii))


def stencil(K, text, profile, azimuth, z, height, width=0.2):
    """White stencilled text wrapped round a turned part, read from outside; (azimuth, z) is its centre."""
    K.mat("white")
    step = 0.85
    start = -(step * (len(text) - 1) + 0.6) / 2
    middle = surface(profile, z)
    for i, letter in enumerate(text):
        for stroke in STROKES.get(letter, ()):
            pts = [V(start + step * i + x, y - 0.5, 0) for x, y in stroke]
            v = []
            for k, p in enumerate(pts):
                before = unit(p - pts[k - 1]) if k else None
                after = unit(pts[k + 1] - p) if k < len(pts) - 1 else None
                d = unit(before + after) if k and after is not None else (after if before is None else before)
                miter = 1 / max(0.6, d @ (after if before is None else before))
                side = V(-d[1], d[0], 0) * width / 2 * miter
                for q in (p - side, p + side):
                    up = z + q[1] * height
                    a = math.radians(azimuth) + q[0] * height / middle
                    radius = surface(profile, up) + 0.004
                    v.append((radius * math.cos(a), radius * math.sin(a), up))
            K.add(v, [(2 * k, 2 * k + 1, 2 * k + 3, 2 * k + 2) for k in range(len(pts) - 1)], [0.5] * len(v))


def markings(K, number):
    """Serial number twice on the bell and once, small, on the chamber."""
    for azimuth in (-62, 62):
        stencil(K, str(number), BELL, azimuth, 0.9, 0.15)
    stencil(K, f"TCA SN {number}", BARREL, 8, 1.76, 0.034)


def actuators(K, top):
    """The two steering actuators of an engine that gimbals, from its lugs to the bulkhead at height top."""
    for a in LUGS:
        e = V(math.cos(math.radians(a)), math.sin(math.radians(a)), 0)
        p, q = e * LUG_R + V(0, 0, LUG_Z), e * 0.58 + V(0, 0, top)
        K.mat("alu").tube(p, p + (q - p) * 0.35, 0.022, 10)
        K.mat("black").tube(p + (q - p) * 0.3, q, 0.045, 14)


def build_raptor():
    """One engine at the origin, as an empty GRP_raptor with one object per material."""
    K = Kit("GRP_raptor")
    nozzle_and_chamber(K)
    pump_plate(K)
    oxygen_pump(K)
    methane_pump(K)
    small_pipes(K)
    return K.done()


def place(root, frames):
    """Copies of one engine under root that share its meshes. frames: (exit centre, azimuth off the pump)."""
    master = build_raptor()
    parts = list(master.children)
    for o, yaw in frames:
        for part in parts:
            copy = part.copy()
            copy.parent = root
            copy.location = o
            copy.rotation_euler = (0, 0, math.radians(yaw))
            bpy.context.scene.collection.objects.link(copy)
    for ob in (*parts, master):
        bpy.data.objects.remove(ob)
