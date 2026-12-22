"""West side of Pad 2: painted highway wall, OLM service structure, wash bay, block building, lift
station, containers, gate wall and the north yard across the highway.

Shapes come from RGV Aerial Photography flyovers of 19-26 October and 25 November 2026, positions from
frames 1, 150, 300 and 700 of the target video with the ground at z = 0."""

import math

import numpy as np

from farm import crate
from kit import Kit, V, unit

UP = V(0, 0, 1)


def polar(c, deg, r, z):
    a = math.radians(deg)
    return V(c[0] + r * math.cos(a), c[1] + r * math.sin(a), z)


def sector(K, c, r0, r1, z0, z1, a0=0.0, a1=360.0, n=40):
    """Flat plate between two radii and two angles (degrees), z0 to z1; r0 = 0 gives a pie slice."""
    full = a1 - a0 >= 359.9
    m = n if full else n + 1
    v = []
    for i in range(m):
        a = a0 + (a1 - a0) * i / n
        v += [polar(c, a, r, z) for r, z in ((r0, z0), (r1, z0), (r1, z1), (r0, z1))]
    f = []
    for i in range(n):
        p, q = i * 4, (i + 1) % m * 4
        f += [(p + k, q + k, q + (k + 1) % 4, p + (k + 1) % 4) for k in range(3 if r0 == 0 else 4)]
    if not full:
        f += [(0, 1, 2, 3), (4 * m - 1, 4 * m - 2, 4 * m - 3, 4 * m - 4)]
    K.add(v, f)


def wall(K, pts, t=0.4, z0=0.0):
    """Cast wall along (x, y, top height) points, one smooth ribbon with closed ends."""
    P = [V(*p[:2], 0) for p in pts]
    v = []
    for i, p in enumerate(P):
        d = unit(P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)])
        o = V(-d[1], d[0], 0) * t / 2
        v += [p - o + UP * z0, p + o + UP * z0, p + o + UP * pts[i][2], p - o + UP * pts[i][2]]
    n = len(P)
    f = [
        (4 * i + k, 4 * i + 4 + k, 4 * i + 4 + (k + 1) % 4, 4 * i + (k + 1) % 4)
        for i in range(n - 1)
        for k in range(4)
    ]
    K.add(v, f + [(0, 1, 2, 3), (4 * n - 1, 4 * n - 2, 4 * n - 3, 4 * n - 4)])


def service_structure(K, c, yaw):
    """The steel tower that stands inside the launch ring for engine access, parked on black feet.

    A lower ring deck with 20 clamp bays, a middle deck, and an upper deck with a 120 degree gap, carried by
    10 posts and a two-chord ring. Three arms, 120 degrees apart: `yaw` is the arm with the turned stair."""
    low, mid, r0, r1, top = 1.35, 4.7, 7.35, 8.65, 8.8  # deck and ring heights

    def deg(k):
        return yaw + k

    def A(k, r, z):
        return polar(c, deg(k), r, z)

    K.mat("dark")
    for k in range(8):
        K.beam(A(45 * k + 10, 4.7, 0), A(45 * k + 10, 4.7, low - 0.2), 0.32)
        K.cbox(A(45 * k + 10, 4.7, 0.03), (0.6, 0.6, 0.06))
    K.mat("steel")
    sector(K, c, 3.3, 5.5, low - 0.06, low)
    sector(K, c, 2.2, 4.13, mid - 0.06, mid, deg(0), deg(360), 10)
    sector(K, c, 0, 3.5, top - 0.06, top, deg(-7), deg(236), 28)
    K.mat("white")
    sector(K, c, 5.36, 5.5, low - 0.26, low - 0.06)
    sector(K, c, 3.3, 3.42, low - 0.26, low - 0.06, n=20)
    sector(K, c, 4.0, 4.13, mid - 0.3, mid - 0.06, deg(0), deg(360), 10)
    sector(K, c, 2.2, 2.32, mid - 0.3, mid - 0.06, deg(0), deg(360), 10)
    for z in (r0, r1):
        sector(K, c, 3.32, 3.5, z - 0.1, z + 0.1)
    # clamp bays: a pair of slim posts and a finger plate back to the middle deck
    for k in range(20):
        a = deg(9 + 18 * k)
        out, side = polar((0, 0), a, 1, 0), polar((0, 0), a + 90, 1, 0)
        p = V(*c, 0) + out * 5.38
        for s in (-0.13, 0.13):
            K.beam(p + side * s + UP * low, p + side * s + UP * (mid - 0.4), 0.13, up=out)
        K.beam(V(*c, mid - 0.36) + out * 4.0, V(*c, mid - 0.36) + out * 5.46, 0.36, 0.1)
        K.beam(V(*c, mid - 0.36) + out * 4.0, V(*c, mid - 1.1) + out * 5.38, 0.06)
        K.beam(V(*c, low - 0.16) + out * 3.4, V(*c, low - 0.16) + out * 5.4, 0.12, 0.2)
    # main posts, ring bracing
    for k in range(10):
        K.tube(A(36 * k, 3.4, low), A(36 * k, 3.4, r1), 0.1, 10)
        a, b = (0, 36) if k % 2 else (36, 0)
        K.beam(A(36 * k + a, 3.4, r0), A(36 * k + b, 3.4, r1), 0.1)
        K.beam(A(36 * k, 3.4, mid - 0.18), A(36 * k, 2.3, mid - 0.18), 0.12, 0.2)
        if 0 < k < 7:
            K.beam(A(36 * k, 3.4, top - 0.14), A(36 * k, 0.3, top - 0.14), 0.12, 0.16)
    # arms: a box truss that slopes 0.65 m down to its end post
    for k in (0, 120, 240):
        out, side = polar((0, 0), deg(k), 1, 0), polar((0, 0), deg(k + 90), 1, 0)
        q = [
            (V(*c, z0) + out * 3.45 + side * s, V(*c, z0 - 0.65) + out * 6.75 + side * s)
            for z0 in (r1, r0)
            for s in (-0.36, 0.36)
        ]
        K.truss(*q, 3, 0.13, 0.08)
    # gangways: arm 0 turns left into its stair, arm 120 runs straight into it
    out, side = polar((0, 0), deg(0), 1, 0), polar((0, 0), deg(90), 1, 0)
    o = V(*c, top)
    K.mat("steel").beam(o + out * 3.4 - UP * 0.05, o + out * 7.1 - UP * 0.05, 1.15, 0.1)
    s0 = o + out * 6.55 + side * 0.55
    K.mat("white").stair(s0, s0 + side * 3.1 - UP * 2.4, 0.95)
    K.beam(s0 + side * 3.1 - UP * 2.4, V(*c, r0 - 0.7) + out * 6.7, 0.1)
    K.rail([o + out * 3.5 - side * 0.55, o + out * 7.1 - side * 0.55, o + out * 7.1 + side * 0.55], 1.1, 0.03)
    K.rail([o + out * 3.5 + side * 0.55, o + out * 6.0 + side * 0.55], 1.1, 0.03)
    out, side = polar((0, 0), deg(120), 1, 0), polar((0, 0), deg(210), 1, 0)
    K.mat("steel").beam(o + out * 3.4 - UP * 0.05, o + out * 5.6 - UP * 0.05, 1.15, 0.1)
    K.mat("white").stair(o + out * 5.6, o + out * 8.2 - UP * 2.2, 0.95)
    for s in (-0.55, 0.55):
        K.rail([o + out * 3.5 + side * s, o + out * 5.6 + side * s], 1.1, 0.03)
    # rails: round the upper deck, along its two open edges, and round the hole in the lower deck
    K.rail([A(k, 3.42, top) for k in np.linspace(12, 108, 7)], 1.1, 0.03)
    K.rail([A(k, 3.42, top) for k in np.linspace(132, 230, 7)], 1.1, 0.03)
    K.rail([A(-6, 3.3, top), A(-6, 0.3, top), A(235, 3.3, top)], 1.1, 0.03)
    K.rail([A(k, 3.4, low) for k in np.linspace(0, 360, 21)], 0.5, 0.025, 3, 1)
    # two caged hatches with ladders, red davit
    for x, y in ((-1.54, 0.24), (-0.83, -1.67)):
        r, a = math.hypot(x, y), math.degrees(math.atan2(y, x)) - 95
        h = A(a, r, top)
        u, w = (A(a - 5, r, 0) - A(a + 5, r, 0)), out * 0.5
        u = unit(u) * 0.5
        w = V(-u[1], u[0], 0)
        K.mat("dark").beam(h - u + UP * 0.02, h + u + UP * 0.02, 1.0, 0.04)
        K.mat("white").rail([h - u - w, h + u - w, h + u + w, h - u + w, h - u - w], 1.1, 0.03, 1)
        K.ladder(V(h[0], h[1], mid if r < 1.6 else low), 4.1 if r < 1.6 else 7.4, 0.5, (u[0] * 2, u[1] * 2))
    h = A(math.degrees(math.atan2(0.24, -0.35)) - 95, 0.42, top)
    K.mat("red").tube(h, h + UP * 1.5, 0.08, 8)
    K.beam(h + UP * 1.45, h + UP * 1.75 - out * 0.9, 0.1)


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


def lift_station(K):
    """Blue pump set on a round slab by the gate, with four manholes behind it."""
    K.frame((-102.1, 109.7, 0), 10.5)
    K.mat("concL").tube((0.9, 0.4, 0), (0.9, 0.4, 0.05), 2.1, 28)
    K.mat("steelD").box((-1.25, -0.6, 0.05), (1.25, 0.6, 0.22))
    K.mat("blue")
    for x in (-0.55, 0.55):
        K.lathe(
            (x, 0, 0.22), (x, 0, 1.3), [(0, 0.34), (0.45, 0.34), (0.45, 0.24), (0.95, 0.24), (1, 0.12)], 14
        )
    K.tube((-1.2, 0, 0.55), (1.2, 0, 0.55), 0.16, 10)
    for x in (-1.2, 0, 1.2):
        K.tube((x - 0.05, 0, 0.55), (x + 0.05, 0, 0.55), 0.26, 12)
    K.mat("black")
    K.pipe([(-1.2, 0, 0.5), (-1.7, -0.3, 0.35), (-2.2, -0.9, 0.14)], 0.14, 8)
    K.pipe([(-0.5, -0.3, 0.45), (-0.9, -0.9, 0.3), (-1.5, -1.6, 0.14)], 0.14, 8)
    K.mat("dark")
    for i in range(4):
        x, y = -0.5 + 1.65 * i, 4.6 - 0.57 * i
        K.tube((x, y, 0), (x, y, 0.03), 0.55, 18)
    K.frame()


def build():
    K = Kit("GRP_leftside")
    # concrete wall along the highway, painted black, with a return wing that ramps down at the gate
    K.mat("black")
    line = [(-107.9, 110.2), (-103, 114.6), (-98, 117.8), (-92, 120.7), (-86, 122.8), (-80, 125.1)]
    line += [(-74, 128.3), (-68, 131.9), (-62, 135.1), (-56, 138.2), (-50, 141.2), (-44, 143.9)]
    line += [
        (-38, 146.5),
        (-32, 148.9),
        (-26, 151),
        (-20, 153),
        (-12, 155.4),
        (-4, 157.9),
        (38, 167),
        (42.3, 168.2),
    ]

    def top(x):
        return float(np.interp(x, [-80, -65, -50, -35, -20, -4, 38], [5.4, 5.3, 5.1, 4.9, 4.7, 4.4, 4.4]))

    wing = [(-105.4, 102.9, 1.0), (-106.4, 106.0, 5.3), (-107.4, 109.0, 5.4), (-107.75, 109.75, 5.4)]
    wall(K, wing + [(x, y, top(x)) for x, y in line])
    # paving between the edge of the slab in ground.py and the foot of the wall
    foot = [(x, y) for x, y in line if x <= -38]
    K.mat("pad").prism([(-107, 108), (-36.3, 147.2), *foot[::-1], (-109, 108.33)], -0.6, -0.02)
    # low cast kerb at the foot of the wall behind the wash bay and the containers
    K.mat("concL")
    kerb = [V(x, y, 0.21) for x, y in line if -57 < x < -31]
    for a, b in zip(kerb, kerb[1:]):
        d = unit(b - a)
        o = V(d[1], -d[0], 0) * 0.6
        K.beam(a + o, b + o, 0.8, 0.46)
    # matching wall on the other side of the gate; only its ramped end is in frame
    K.mat("black")
    wall(K, [(-99.2, 50, 1.05), (-102.6, 53.2, 4.2), (-126, 75.4, 4.2)], 0.45, -1.3)
    service_structure(K, (-73.3, 120.0), -57)
    building_and_wash_bay(K)
    lift_station(K)
    # two open-top containers with corner posts
    for x, y in ((-44.1, 140.9), (-37.75, 143.6)):
        d, n = polar((0, 0), 21, 1, 0), polar((0, 0), 111, 1, 0)
        p = V(x, y, 0) + d * 3.03 + n * 1.22
        crate(K, p, (6.06, 2.44, 2.55), 0, "tan", 21)
        K.mat("concL")
        for i in (-1, 1):
            for j in (-1, 1):
                q = p + d * 2.95 * i + n * 1.14 * j
                K.beam(q, q + UP * 2.85, 0.2)
    # steel-framed cover in the paving
    q = [V(-40.1, 78.3, 0), V(-29.9, 76.6, 0), V(-30.8, 69.8, 0), V(-41.7, 71.4, 0)]
    K.mat("concD").prism([p[:2] for p in q[::-1]], -0.02, 0.04)
    K.mat("steelD")
    for a, b in zip(q, q[1:] + q[:1]):
        K.beam(a, b, 0.3, 0.08)
    for t in (0.33, 0.67):
        K.beam(q[0] * (1 - t) + q[1] * t, q[3] * (1 - t) + q[2] * t, 0.15, 0.07)
    north_yard(K)
    return K.done()


def north_yard(K):
    """Edges of the paved Starhopper lot across the highway: precast wall, parapets, wheel stops.

    Plan and heights from an aerial photo of 7 December 2026 (about 0.5 m); the lean of the wall is within
    0.3 m, the depth of the loose pieces a guess. The slab is LOT in site_plan.py, the rest in hopper.py."""

    def run(points, step, gap, build):
        """Equal pieces along a polyline"""
        points = [V(*p, 0) for p in points]
        length = np.cumsum([0] + [np.linalg.norm(q - p) for p, q in zip(points, points[1:])])
        n = max(1, round(length[-1] / step))
        ends = [
            V(*(np.interp(length[-1] * i / n, length, [p[k] for p in points]) for k in range(3)))
            for i in range(n + 1)
        ]
        for p, q in zip(ends, ends[1:]):
            build(p, q - unit(q - p) * gap)
        return ends[-1]

    def leaning(p, q):
        inwards = V(*unit(np.cross(UP, q - p))[:2], 0)
        top = inwards * 0.75 + UP * 2.7
        K.slab([p, q, q + top, p + top], 0.18)

    K.mat("concL")
    run([(-67.1, 212.5), (-65.9, 208.5)], 1.95, 0.05, leaning)
    end = run([(-65.6, 207.8), (-63.2, 203.7), (-60.9, 201.2), (-57.2, 195.5)], 1.66, 0.04, leaning)
    # open end of the wall: raking prop on a sill, and two bent conduits on the outside
    n = V(0.84, 0.54, 0)
    K.beam(end + n * 1.55 + UP * 0.06, end + n * 0.8 + UP * 2.5, 0.12)
    K.beam(end + n * 1.6 + UP * 0.06, end + n * 0.1 + UP * 0.06, 0.12)
    K.beam(end + n * 1.25 + UP * 1.0, end + n * 0.35 + UP * 1.0, 0.1)
    for t in (0.35, 0.95):
        foot = end + V(-0.54, 0.84, 0) * t - n * 0.12
        K.pipe([foot, foot + UP * 0.7 + n * 0.12, foot + UP * 1.7 + n * 0.45 + V(-0.2, 0.3, 0)], 0.05, 8, 4)

    def upright(height, width):
        return lambda p, q: K.beam(p + UP * height / 2, q + UP * height / 2, width, height)

    run([(-63.7, 224.8), (-58.6, 227.4), (-48.7, 232.8), (-39.0, 237.8)], 6.0, 0.03, upright(1.15, 0.35))
    run([(-36.9, 238.3), (-32.1, 237.95)], 6.0, 0, upright(1.35, 0.5))
    # loose lengths of parapet along the curve in the west
    run([(-64.1, 224.8), (-64.3, 222.8), (-65.7, 219.5), (-67.0, 215.2)], 3.5, 0.03, upright(1.1, 0.38))
    run([(-64.9, 218.9), (-65.2, 216.6), (-65.8, 212.6)], 3.2, 0.03, upright(1.1, 0.3))
    # wheel stops on the pond side, and the low kerb between the wall and the cabinets
    run(
        [(-30.6, 236.5), (-27.2, 232.1), (-25.1, 229.8), (-22.7, 226.9), (-21.0, 224.7)],
        2.4,
        0.12,
        upright(0.2, 0.2),
    )
    run([(-55.4, 196.2), (-48.1, 186.3)], 4.0, 0.02, upright(0.14, 0.28))
