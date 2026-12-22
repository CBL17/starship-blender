"""Pad 2 tower.

Local frame: origin (-16.7,17.8,0), yaw -7.5, square to the launch mount (south face y'=0, x' -6.35..6.35,
north +y'). Fitted to 320 panel-joint points and 142 column edges in video f1, f150, f300, f500 and f700
(0.5 px). The dark strip east of the tower in the video is the shaded east face, not a cable tray.
Quick-disconnect arm: deck and gallery lines fitted in the same five frames, shape from a SpaceX still of
11 Dec 2026, top side from RGV Aerial (25 Nov 2026). East face, risers, plinth, carriage and catch arms:
RGV Aerial (25 Nov and 16 Dec 2026). Height of the carriage: its shadow on the flats in f700.
"""

import numpy as np

from kit import Kit, V, unit

W, DP, P0, PITCH, CW = 6.35, 12.4, 13.14, 5.383, 2.0
ORIGIN, YAW = (-16.7, 17.8, 0), -7.5
SW, SE = -4.2, 4.05  # south opening between the columns
ES, EN = 2.23, 10.44  # east opening
PANEL = 1.165  # width of a cladding panel
CLAD_S = {9: -2.45, 10: -1.29, 11: -0.14}  # stair-stepped top: level -> x' of the west edge
CLAD_E = {9: 8.7, 10: 7.3, 11: 6.15, 12: 5.0}  # level -> y' of the north edge


def railing(K, pts, h=1.05, post=1.3, r=0.03):
    K.rail(pts, h, r, post, 2)


def bolt_heads(K, points, n, w=0.055):
    """Hexagonal bolt heads standing on a plate. n = outward normal of the plate."""
    n = unit(V(*n))
    for p in points:
        K.tube(V(*p), V(*p) + n * 0.7 * w, w / 2 * 1.15, 6)


def brace(K, p, q, n):
    """Wide-flange brace from p to q, flanges parallel to the face with normal n."""
    for s in (-1, 1):
        K.beam(p + n * 0.15 * s, q + n * 0.15 * s, 0.42, 0.035, up=n)
    K.beam(p, q, 0.03, 0.28, up=n)


def cladding(K, k, a, b, z0, z1, s0, s1):
    """One level of south or east cladding: panels, backing sheet, dark clips along the joint."""
    n = max(1, round((s1 - s0) / PANEL))
    out = V(*b) - V(*a)
    out = V(out[1], -out[0], 0)

    def P(t, o, z):
        c = V(*a, 0) + (V(*b, 0) - V(*a, 0)) * t + out * o
        return (c[0], c[1], z)

    K.mat("steel" if k % 3 else "grey").panels(
        [P(s0, 0, z0 + 0.08), P(s1, 0, z0 + 0.08), P(s1, 0, z1 - 0.05), P(s0, 0, z1 - 0.05)],
        1,
        n,
        0.12,
        0.035,
        0.05,
        seed=k + 9,
    )
    K.mat("grey").beam(
        P(s0 + 0.05, -0.22, (z0 + z1) / 2), P(s1 - 0.05, -0.22, (z0 + z1) / 2), 0.16, z1 - z0 - 0.1
    )
    K.mat("dark")
    for t in np.arange(s0 + 0.25, s1, 0.573):
        K.beam(P(t - 0.13, 0.09, z0 - 0.03), P(t + 0.13, 0.09, z0 - 0.03), 0.14, 0.26)


def carriage(K, dz):
    """Catch-arm carriage and arms, parked pointing east. Plan and shape: RGV stills of 16 Dec 2026 with the
    carriage lowered (lower ring z 13.8); dz lifts it to where its shadow falls in video f700."""
    mid = -1.5  # y' of the line between the arms
    lo, up = 13.8 + dz, 30.4 + dz
    # two C-shaped truss rings with walkways
    inner = [(3.6, -1.2), (7.1, -1.2), (7.1, 11.4), (5.0, 13.5)]
    outer = [(3.6, -2.6), (8.5, -2.6), (8.5, 12.0), (6.0, 14.5)]
    for z in (lo, up):
        for i, n in ((0, 3), (1, 9), (2, 2)):
            K.mat("black").truss(
                ((*outer[i], z + 0.6), (*outer[i + 1], z + 0.6)),
                ((*inner[i], z + 0.6), (*inner[i + 1], z + 0.6)),
                ((*outer[i], z - 0.6), (*outer[i + 1], z - 0.6)),
                ((*inner[i], z - 0.6), (*inner[i + 1], z - 0.6)),
                n,
                0.24,
                0.14,
            )
            K.mat("steelD").add(
                [(*p, z + 0.76) for p in (outer[i], outer[i + 1], inner[i + 1], inner[i])], [(0, 1, 2, 3)]
            )
        K.mat("steelD")
        railing(K, [(*p, z + 0.76) for p in outer])
        K.mat("black")
        for y in (1.88, 11.17):  # rollers on the east rails
            K.box((W + 0.2, y - 0.3, z - 0.7), (7.15, y + 0.3, z + 0.7))
        K.box((3.9, -1.3, z - 0.7), (4.4, -0.2, z + 0.7))
    # long finned unit on the upper walkway
    K.mat("steelD").box((7.45, 0.7, up + 0.8), (8.35, 5.6, up + 1.6))
    K.mat("tan")
    for y in np.arange(0.9, 5.6, 0.42):
        K.box((7.4, y - 0.05, up + 0.75), (8.4, y + 0.05, up + 1.66))
    # tube frame between the two hinges
    head, foot = V(8.2, -1.6, up + 0.4), V(8.2, -1.9, lo + 0.3)
    hinge = {s: (V(8.8, mid + s * 6.4, lo), V(8.8, mid + s * 6.4, up + 0.8)) for s in (-1, 1)}
    south = V(6.8, -9.1, lo + 0.4)
    K.mat("black")
    for a, b, r in (
        (head, hinge[-1][1] - V(0, 0, 0.6), 0.42),
        (head, hinge[1][1] - V(0, 0, 0.6), 0.42),
        (foot, south, 0.42),
        (head, south, 0.42),
        (foot, hinge[-1][1] - V(0, 0, 0.8), 0.42),
        (head - V(0, 0.8, 0), foot - V(0, 0.5, 0), 0.4),
        (head + V(0, 0.9, 0), foot + V(0, 0.6, 0), 0.4),
        (south, hinge[-1][0] + V(0, 0, 0.6), 0.4),
    ):
        K.tube(a, b, r, 12)
    for s in (-1, 1):
        K.tube(*hinge[s], 0.5, 14)
        for z in (lo, up - 0.4):
            K.cbox((8.5, mid + s * 6.4, z), (1.5, 1.4, 1.3))
        # swing actuator
        a, b = V(9.4, mid + s * 0.8, up - 0.5), V(14.7, mid + s * 4.6, up - 0.5)
        K.mat("black").tube(a, a + (b - a) * 0.6, 0.36, 12)
        K.mat("steelD").tube(a + (b - a) * 0.6, b, 0.22, 10)
        K.mat("black").tube((9.4, mid, up - 0.5), a, 0.36, 12)
    # hoist block and the short run of cables to the top sheaves
    K.mat("black").tube((5.2, -2.3, up + 2.8), (6.6, -2.3, up + 2.8), 0.95, 18)
    K.cbox((5.9, -2.2, up + 1.5), (1.5, 0.7, 2.2))
    for y in (-3.1, -2.9, -1.6, -1.4):
        for x in (5.6, 6.2):
            K.beam((x, y, up + 2.8), (x, y, 144), 0.055)
    # arms
    for s in (-1, 1):

        def P(x, off, z):
            return (x, mid + s * off, z + dz)

        K.mat("black")
        foot_out, tip = P(27, 6.6, 24.9), P(32.8, 5.3, 30.3)
        K.tube(P(8.8, 5.4, 30.4), tip, 0.4, 12)
        K.pipe([P(9.2, 6.0, 30.4), P(13.8, 7.9, 30.4), P(26.7, 7.9, 30.4), tip], 0.38, 12)
        K.pipe([P(8.8, 6.4, 15.2), foot_out, tip], 0.42, 12)
        low = [
            V(*P(8.8, 6.4, 15.2)) + (V(*foot_out) - V(*P(8.8, 6.4, 15.2))) * t
            for t in (0, 0.25, 0.5, 0.75, 1)
        ]
        for i, b in enumerate(low[1:]):
            for off in (5.4, 7.9):
                for x in (12.4 + 4.1 * i, 16.5 + 4.1 * i):
                    if off == 5.4 or x < 27:
                        K.tube(b, P(x, off, 30.3), 0.21, 8, cap=False)
        for x in np.arange(12.4, 27, 2.05):
            K.beam(P(x, 5.4, 30.5), P(x, 8.4, 30.5), 0.24)
        # catch rail along the inner edge, 9.1 m clear between the two
        K.beam(P(16.4, 4.95, 30.95), P(32.4, 4.95, 30.95), 0.75, 1.0)
        K.beam(P(31.6, 4.95, 30.4), P(32.4, 4.95, 30.4), 0.9, 1.5)
        K.mat("steelD").beam(P(16.4, 4.95, 31.49), P(32.4, 4.95, 31.49), 0.6, 0.08)
        # grating walkway, timber boards, outer walkway with close-set posts
        K.mat("steel").beam(P(12.4, 5.75, 31.5), P(26, 5.75, 31.5), 0.75, 0.1)
        for x in np.arange(13.4, 25, 0.3):
            K.mat("tan").beam(P(x - 0.13, 6.65, 31.58), P(x + 0.13, 6.65, 31.58), 0.92, 0.08)
        K.beam(P(25.5, 5.5, 31.58), P(25.5, 8.4, 31.58), 0.9, 0.08)
        edge = [P(10.4, 4.7, 31.3), P(14.2, 8.2, 31.3), P(26.8, 8.5, 31.3)]
        K.mat("steelD")
        for a, b in zip(edge, edge[1:]):
            K.beam(a, b, 0.9, 0.08)
        railing(K, [(x, y + s * 0.42, z) for x, y, z in edge], 1.1, 0.95)
        K.mat("steel")
        for x in (16.4, 21.8):
            K.cbox(P(x, 7.5, 31.8), (1.1, 0.8, 0.8))


ARM_W, ARM_L, ARM_D = -0.7, 17.25, 3.9  # u of the west and east ends, depth
ARM_O, ARM_YAW = (-8.4, -5.79), -11.4  # front west corner and yaw in the tower frame


def arm_point(u, v, z):
    """point of the arm frame in the tower frame"""
    c, s = np.cos(np.radians(ARM_YAW)), np.sin(np.radians(ARM_YAW))
    return V(ARM_O[0] + c * u - s * v, ARM_O[1] + s * u + c * v, z)


def tower_to_world(p):
    c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
    return V(ORIGIN[0] + c * p[0] - s * p[1], ORIGIN[1] + s * p[0] + c * p[1], p[2])


def arm_truss(K):
    """Main truss in its own frame: u along it to the east, v = 0 the front face."""
    L, D, zt = ARM_L, ARM_D, 83.07

    def za(u):  # upper bottom chord
        return 75.65 + 0.267 * u

    posts = (ARM_W, 5.9, 11.75, 17.0)
    knee = {5.9: (7.6, 76.0), 11.75: (13.1, 77.7)}  # joints on the lower chord
    K.mat("black")
    for v in (0, D):
        K.beam((ARM_W, v, zt), (L, v, zt), 0.42)
        K.beam((ARM_W, v, za(0)), (L, v, za(L)), 0.42)
        K.beam((ARM_W, v, 74.1), (ARM_W, v, zt), 0.45)
        for a, b in zip(posts, posts[1:]):
            K.beam((b, v, za(b)), (b, v, zt), 0.36)
            u, z = knee.get(b, (b, za(b)))
            K.beam((a, v, zt), (u, v, z), 0.34)
        low = [(ARM_W, 75.65), (3.2, 74.75), knee[5.9], knee[11.75], (L, za(L))]
        for (a, z0), (b, z1) in zip(low, low[1:]):
            K.beam((a, v, z0), (b, v, z1), 0.36)
        for (a, z0), b in ((low[1], 5.9), (knee[5.9], 11.75), (knee[11.75], 17.0)):
            K.beam((a, v, z0), (b, v, za(b)), 0.24)
        K.beam((ARM_W, v, 74.1), (3.2, v, 74.75), 0.3)
    for u in np.linspace(ARM_W, L, 7):
        K.beam((u, 0, zt), (u, D, zt), 0.28)
        K.beam((u, 0, za(u)), (u, D, za(u)), 0.28)
        K.beam((u, 0, zt), (u, D, za(u)), 0.18)
    # front walkway: white toe beam and railing, grating behind
    K.mat("white").box((0.1, -0.3, 83.3), (L + 0.1, -0.12, 83.7))
    railing(K, [(0.1, -0.21, 83.7), (L + 0.1, -0.21, 83.7)], 1.0, 1.32, 0.045)
    K.mat("steelD").box((0.1, -0.12, 83.32), (L + 0.1, 0.85, 83.42))
    # open top: light rungs between two rails over the hoses, railing along the back
    K.mat("white")
    for v in (1.0, 3.6):
        K.beam((0.3, v, 83.4), (L, v, 83.4), 0.14, 0.24)
    for u in np.arange(0.9, L, 1.33):
        K.beam((u, 1.0, 83.42), (u, 3.6, 83.42), 0.16, 0.12)
    railing(K, [(0.3, D, 83.35), (L, D, 83.35)], 1.0, 1.6)
    for i in range(4):
        K.mat("black").pipe([(-0.6, 1.4 + 0.55 * i, 82.5), (L + 0.3, 1.4 + 0.55 * i, 82.5)], 0.18, 10)
    K.mat("steel")
    for i in range(3):
        K.pipe([(0, 1.66 + 0.55 * i, 82.75), (L, 1.66 + 0.55 * i, 82.75)], 0.06, 10)
    # utility gallery hung inside the front face: white beam, rail, cable ladders, cabinets
    g = 0.95
    K.mat("white").beam((0, g, 80.5), (L - 0.6, g, 80.5), 0.3, 0.4)
    K.beam((0, g, 81.75), (L - 0.6, g, 81.75), 0.09, 0.14)
    K.beam((0, g, 82.75), (L - 0.6, g, 82.75), 0.09, 0.14)
    for a, b, n in (
        (1.15, 1.85, 6),
        (2.1, 2.7, 4),
        (2.7, 3.35, 5),
        (3.85, 4.6, 6),
        (6.8, 7.7, 4),
        (8.0, 9.1, 6),
        (12.3, 13.0, 4),
        (13.0, 13.8, 4),
        (14.1, 14.7, 5),
        (15.2, 15.9, 4),
        (15.9, 16.6, 4),
    ):
        for u in (a, b):
            K.beam((u, g, 80.6), (u, g, 82.8), 0.13)
        for i in range(n):
            z = 80.85 + 1.85 * i / (n - 1)
            K.beam((a, g, z), (b, g, z), 0.09)
    K.box((5.0, g - 0.1, 81.2), (5.65, g + 0.5, 82.75))
    K.box((8.15, g + 0.05, 80.9), (8.95, g + 0.4, 82.5))
    K.box((9.7, g - 0.15, 80.4), (11.4, g + 0.6, 82.75))
    K.mat("dark")
    for u in (9.9, 10.4, 10.9):
        for z in (80.75, 81.75):
            K.box((u, g - 0.19, z), (u + 0.34, g - 0.14, z + 0.75))
    K.mat("grey").box((12.3, g + 0.1, 80.9), (13.8, g + 0.45, 82.0))
    K.box((15.2, g + 0.1, 80.9), (16.6, g + 0.45, 82.0))
    K.mat("white").tube((ARM_W - 0.3, 0, 75.2), (ARM_W - 0.3, 0, 82.2), 0.07, 10)


def connector(K, P, L, zd):
    """What stands on the end of the arm: connector plate, hose loops, the frame that carries them and the
    cage behind it. Places from RGV's view of 25 Nov 2026, scaled with the deck's edges; height of the
    frame checked in a SpaceX still of the static fire. P(u, v, z): u along the deck, v to the north."""

    def bar(a, b, w, h=None):
        K.beam(P(a[0], a[1], zd + a[2]), P(b[0], b[1], zd + b[2]), w, h)

    def rod(a, b, r, n=10):
        K.tube(P(a[0], a[1], zd + a[2]), P(b[0], b[1], zd + b[2]), r, n)

    # carriage rails and the plate, with couplings towards the booster
    K.mat("dark")
    for v in (-1.05, 0.55):
        bar((L - 3.4, v, 0.16), (L - 0.2, v, 0.16), 0.16, 0.22)
        for u in (L - 1.15, L - 0.35):
            rod((u, v - 0.13, 0.32), (u, v + 0.13, 0.32), 0.1, 12)
    bar((L - 1.0, -0.25, 0.42), (L - 0.3, -0.25, 0.42), 1.75, 0.14)
    K.mat("black")
    bar((L - 0.45, -1.1, 0.86), (L - 0.45, 0.6, 0.86), 0.12, 0.86)
    for z in (0.44, 1.28):
        bar((L - 0.4, -1.16, z), (L - 0.4, 0.66, z), 0.24, 0.1)
    for v in (-1.12, -0.25, 0.62):
        bar((L - 0.4, v, 0.44), (L - 0.4, v, 1.28), 0.24, 0.1)
        bar((L - 0.55, v, 1.2), (L - 1.0, v, 0.45), 0.1)
    for i in range(5):
        for j, z in enumerate((0.68, 1.04)):
            v = -0.93 + 0.34 * i
            r = 0.075 if (i + j) % 3 else 0.055
            K.mat("steelD").lathe(
                P(L - 0.42, v, zd + z),
                P(L - 0.2, v, zd + z),
                [(0, r * 1.35), (0.3, r * 1.35), (0.31, r), (0.8, r), (0.81, r * 1.2), (1, r * 1.2)],
                14,
            )
            K.mat("tan")
            rod((L - 0.2, v, z), (L - 0.17, v, z), r * 0.8, 12)
    K.mat("steelD")
    for v in (-1.2, 0.72):  # guide pins
        rod((L - 0.7, v, 0.95), (L - 0.12, v, 0.95), 0.05)
        rod((L - 0.12, v, 0.95), (L - 0.02, v, 0.95), 0.03)
    K.mat("dark")
    for u, v, z, w in (
        (L - 0.75, -1.45, 0.95, 0.3),
        (L - 1.1, -1.35, 0.6, 0.24),
        (L - 0.8, 1.05, 0.35, 0.34),
    ):
        K.cbox(P(u, v, zd + z), (w, w, w * 0.8))
    # frame that carries the loops
    K.mat("black")
    top = 1.95
    for z in (top, top - 0.36):
        bar((L - 3.2, -0.65, z), (L - 3.2, 1.3, z), 0.18, 0.14)
    for v, foot in ((-0.55, -0.7), (1.18, 1.53)):
        bar((L - 2.4, foot, 0), (L - 3.2, v, top), 0.24)
        bar((L - 4.0, v, 0), (L - 3.25, v, top - 0.4), 0.14)
        bar((L - 3.65, v, 0.85), (L - 2.75, (v + foot) / 2, 0.85), 0.1)
    rod((L - 2.17, -1.64, 0.16), (L - 2.7, -1.05, 1.15), 0.13, 14)  # strut to the south
    K.mat("steelD")
    rod((L - 2.7, -1.05, 1.15), (L - 3.1, -0.6, top - 0.1), 0.075)
    rod((L - 3.3, 0.55, top - 0.12), (L - 5.7, 0.8, 1.75), 0.07)
    K.mat("steel")
    for i in range(4):  # clamp bars over the hoses
        bar((L - 3.07, -0.6, top + 0.06 - 0.1 * i), (L - 3.07, 1.25, top + 0.06 - 0.1 * i), 0.05, 0.04)
    K.mat("white").lathe(
        P(L - 2.3, 1.2, zd + 0.08),
        P(L - 2.3, 1.2, zd + 1.25),
        [(0, 0.12), (0.06, 0.17), (0.9, 0.17), (1, 0.08)],
        16,
    )
    K.mat("steelD")
    for z in (0.35, 0.95):
        rod((L - 2.3, 1.2, z), (L - 2.3, 1.2, z + 0.05), 0.185, 16)
    # hoses: over the frame, down in loops that swing north, into the back of the plate
    rg = np.random.default_rng(11)
    mats = (
        "black",
        "steelD",
        "red",
        "black",
        "tan",
        "black",
        "red",
        "steelD",
        "black",
        "black",
        "tan",
        "red",
    )
    mats += ("black", "steelD", "black", "black", "tan", "black", "black")
    size = {"black": 0.075, "red": 0.085, "steelD": 0.04, "tan": 0.032}
    for i, m in enumerate(mats):
        f = i / (len(mats) - 1)
        v = -0.55 + 1.75 * f + rg.uniform(-0.06, 0.06)
        end, z = -0.95 + 0.34 * (i % 5), 0.62 + 0.36 * (i % 2)
        c = -0.95 + 1.6 * (f * 0.7 + 0.3 * round(f * 3) / 3)  # leaves the cage in four bundles
        swing = v + 0.45 * f + rg.uniform(-0.18, 0.18)
        r = size[m] * rg.uniform(0.85, 1.2)
        K.mat(m).pipe(
            [
                P(L - 6.0, c, zd + 1.4 - 0.25 * (i % 3)),
                P(L - 5.3, c, zd + 1.35 - 0.25 * (i % 3)),
                P(L - 4.5, (c + v) / 2, zd + rg.uniform(0.55, 0.95)),
                P(L - 3.75, v, zd + rg.uniform(1.3, 1.6)),
                P(L - 3.4, v, zd + top + 0.1 + r),
                P(L - 2.95, v, zd + top + 0.08 + r),
                P(L - 2.45, swing, zd + rg.uniform(1.35, 1.75)),
                P(L - 1.75, (swing + end) / 2 + 0.25 * f, zd + rg.uniform(0.35, 0.95)),
                P(L - 1.15, end + 0.1 * f, zd + z - rg.uniform(0, 0.15)),
                P(L - 0.55, end, zd + z),
            ],
            r,
            10,
            3,
        )
        K.mat("steel")
        rod((L - 0.72, end, z), (L - 0.5, end, z), r * 1.25, 12)
        rod((L - 6.0, c, 1.4 - 0.25 * (i % 3)), (L - 5.8, c, 1.4 - 0.25 * (i % 3)), r * 1.25, 12)
    K.mat("red").pipe(
        [
            P(L - 2.1, 1.75, zd + 0.1),
            P(L - 1.5, 1.7, zd + 0.55),
            P(L - 1.0, 1.4, zd + 0.5),
            P(L - 0.85, 1.05, zd + 0.4),
        ],
        0.07,
        10,
        4,
    )
    # cage with racks of tubes and small cabinets
    u0, u1, v0, v1, h = L - 7.4, L - 5.75, -1.25, 0.95, 1.9
    K.mat("steel")
    for u in (u0, (u0 + u1) / 2, u1):
        for v in (v0, v1):
            bar((u, v, 0), (u, v, h), 0.09)
        bar((u, v0, h), (u, v1, h), 0.09)
    for v in (v0, v1):
        for z in (0.5, 1.2, h):
            bar((u0, v, z), (u1, v, z), 0.07)
        for u in np.linspace(u0 + 0.12, u1 - 0.12, 11):
            bar((u, v, 0.5), (u, v, h), 0.03)
    for u in np.linspace(u0 + 0.2, u1 - 0.2, 6):
        bar((u, v0, h + 0.03), (u, v1, h + 0.03), 0.05)
    K.mat("dark")
    bar((u1 + 0.05, v0, h - 0.12), (u1 + 0.05, v1, h - 0.12), 0.06, 0.22)
    K.mat("steelD")
    for v in np.arange(v0 + 0.08, v1, 0.11):  # upper rack of short tubes
        rod((u0 + 0.35, v, h + 0.06), (u0 + 0.35, v, h + 0.42), 0.032, 8)
    K.mat("steel")
    for z in (h + 0.12, h + 0.42):
        bar((u0 + 0.35, v0, z), (u0 + 0.35, v1, z), 0.07)
    for i, v in enumerate((-0.95, -0.35, 0.25)):
        K.mat("grey").cbox(P(u0 + 0.65, v + 0.1, zd + 0.7), (0.5, 0.5, 1.2 - 0.15 * i))
    # raised walkways beside the cage, steps down to the deck, inner handrails
    for v in (-1.75, 1.6):
        w = 0.7 if v < 0 else 0.95
        K.mat("steelD")
        bar((0.1, v, 0.4), (L - 6.35, v, 0.4), w, 0.06)
        K.mat("white")
        for i in range(2):
            bar(
                (L - 6.2 + 0.3 * i, v - w / 2, 0.28 - 0.13 * i),
                (L - 6.2 + 0.3 * i, v + w / 2, 0.28 - 0.13 * i),
                0.26,
                0.05,
            )
    K.mat("steel")
    for v, a, b in ((1.2, L - 3.9, L - 5.65), (-1.4, L - 4.3, L - 5.65)):
        railing(K, [P(a, v, zd), P(b, v, zd)], 1.05, 0.9)
    # hoses from the arm's truss into the cage
    for i, m in enumerate(("black", "red", "black", "steel", "black", "black", "red", "black", "steel")):
        v = -1.05 + 0.23 * i
        s = tower_to_world(arm_point(ARM_L - 0.2, 1.3 + 0.24 * i, 82.6))
        K.mat(m).pipe(
            [
                s,
                P(0.45, v, zd + 0.35),
                P(0.95, v, zd + 0.9 + 0.12 * (i % 3)),
                P(1.7, v, zd + 0.95 + 0.12 * (i % 3)),
            ],
            0.11 if m == "black" else 0.08,
            10,
            4,
        )


def boom(K):
    """End of the arm, beside the booster's top ring (world frame). x of its corners from f500 and f700;
    y from the ring hiding it in f1."""
    a, b = V(-8.3, 8.6, 0), V(-2.6, 2.2, 0)
    q, up = unit(b - a), V(0, 0, 1)
    n = V(-q[1], q[0], 0)  # to the north-east
    L = np.linalg.norm(b - a)

    def P(u, v, z):
        return a + q * u + n * v + up * z

    zd = 82.88
    K.mat("black").truss(
        (P(0, -1.5, zd - 0.3), P(L - 1.4, -1.5, zd - 0.3)),
        (P(0, 1.5, zd - 0.3), P(L - 1.4, 1.5, zd - 0.3)),
        (P(0, -1.5, 79.5), P(L - 2.9, -1.5, 80.5)),
        (P(0, 1.5, 79.5), P(L - 2.9, 1.5, 80.5)),
        4,
        0.32,
        0.2,
    )
    # hood of the connector: open box on four legs under the tip
    for v in (-1.55, 1.55):
        for u in (L - 2.9, L - 1.5):
            K.beam(P(u, v, 80.6), P(u, v, zd - 0.2), 0.22)
        K.beam(P(L - 2.9, v, 80.6), P(L - 1.5, v, 80.6), 0.2)
    K.beam(P(L - 2.85, -1.5, 81.7), P(L - 2.85, 1.5, 81.7), 0.12, 1.8)
    K.mat("dark").beam(P(L - 1.55, -1.6, 81.0), P(L - 1.55, 1.6, 81.0), 0.16, 0.5)
    K.beam(P(L - 2.2, -0.9, 81.7), P(L - 2.2, 0.9, 81.7), 1.1, 1.4)
    # ladder from the truss end down to the lower chord
    c, d = tower_to_world(arm_point(ARM_L + 0.3, -0.1, 83.2)), P(2.2, -1.6, 80.0)
    K.mat("black")
    for o in (-0.22, 0.22):
        K.beam(c + n * o, d + n * o, 0.08)
    for i in range(1, 10):
        p = c + (d - c) * i / 10
        K.beam(p - n * 0.22, p + n * 0.22, 0.05)
    # deck, wider than the truss, and a plate that joins it to the truss end
    K.mat("steelD").slab([P(0, -2.0, zd), P(L, -2.15, zd), P(L, 2.15, zd), P(0, 2.0, zd)], 0.1)
    e = [tower_to_world(arm_point(ARM_L, v, zd + 0.3)) for v in (0, ARM_D)]
    K.add([e[0], P(0.4, -2.0, zd), P(0.4, 2.0, zd), e[1]], [(0, 1, 2, 3)])
    K.mat("steel")
    for v in (-2.1, 2.1):
        K.beam(P(0, v, zd), P(L, v, zd), 0.1, 0.24)
        railing(K, [P(0, v, zd), P(L - 0.1, v, zd)], 1.1, 1.25, 0.035)
    # tip railing leans outwards on light brackets
    foot = [P(L, v, zd) for v in np.linspace(-2.1, 2.1, 6)]
    head = [p + q * 0.55 + up * 1.1 for p in foot]
    for p, h in zip(foot, head):
        K.beam(p, h, 0.08)
        K.beam(p - up * 0.6 - q * 0.5, p + q * 0.35 + up * 0.35, 0.08)
    K.beam(head[0], head[-1], 0.08)
    K.beam(foot[0] - up * 0.05, foot[-1] - up * 0.05, 0.12, 0.26)
    for i in range(5):
        m = (foot[i] + foot[i + 1]) / 2
        K.beam(head[i], m, 0.055)
        K.beam(m, head[i + 1], 0.055)
    for i, k in ((0, 1), (5, 4)):
        side = foot[i] - q * 0.75 + up * 1.1
        for h in (0.42, 0.85):
            K.beam(head[i] + up * h, head[k] + up * h, 0.06)
            K.beam(head[i] + up * h, side + up * h, 0.06)
        for p in (head[i], head[k], side):
            K.beam(p, p + up * 0.85, 0.07)
    # hose tray under the deck, a small white box beside it
    K.mat("dark").beam(P(0.7, 0.2, 82.0), P(L - 3.2, 0.2, 82.0), 1.9, 1.3)
    K.mat("white").cbox(P(1.55, -1.7, 82.25), (0.3, 0.3, 0.55))
    connector(K, P, L, zd)


def qd_arm(K):
    # hinge frame along the west side, lower towards the back (nodes from video f1, f500 and f700)
    K.mat("black")
    y = (-5.65, -1.3, 3.1, 7.5)
    low = (74.1, 73.5, 72.7, 71.8)
    for x0, x1 in ((-9.0, -8.6), (-7.1, -7.0)):
        p = [V(x0 + (x1 - x0) * i / 3, y[i], 0) for i in range(4)]
        up = V(0, 0, 1)
        for i in range(4):
            if x0 < -8 or i:
                K.beam(p[i] + up * low[i], p[i] + up * 83.07, 0.36)
        for i in range(3):
            if x0 < -8 or i:
                K.beam(p[i] + up * 83.07, p[i + 1] + up * 83.07, 0.4)
                K.beam(p[i] + up * low[i], p[i + 1] + up * low[i + 1], 0.4)
                a, b = (low[i], 83.07) if i % 2 else (83.07, low[i + 1])
                K.beam(p[i] + up * a, p[i + 1] + up * b, 0.3)
    for i in range(1, 4):
        for z in (low[i], 83.07):
            K.beam((-8.9, y[i], z), (-7.0, y[i], z), 0.3)
    for z in (74.2, 82.4):  # lugs on the south-west column
        K.cbox((-6.7, 1.0, z), (0.9, 1.1, 0.9))
    # flexible hoses from the tower across the hinge
    for i in range(4):
        end = arm_point(-0.5, 1.4 + 0.55 * i, 82.5)
        K.pipe(
            [(-6.4, 2.6 + 0.5 * i, 79.4), (-9.0 - 0.15 * i, 1.6 + 0.4 * i, 79.2), (-9.6, -2.6, 81.6), end],
            0.18,
            10,
            5,
        )
    o = tower_to_world(V(*ARM_O, 0))
    K.frame(o, YAW + ARM_YAW)
    arm_truss(K)
    K.frame()
    boom(K)
    K.frame(ORIGIN, YAW)


def plinth(K, base):
    """Concrete base: straight walls south and east, sloping shoulders to low eaves west and north
    (north block and east joints: RGV stills of 16 Dec 2026)."""
    x0, x1, y0, top = -W - 0.4, W + 0.4, -0.5, base - 0.1
    ring = [(x0, y0, top), (x1, y0, top), (x1, 12.4, top), (x0, 12.9, top)]
    eave = [(-10.95, 4, 7.3), (-10.95, 16.2, 7.2), (-8.7, 18.9, 7.0), (5.3, 17.6, 6.9), (x1, 16, 6.9)]
    v = ring + eave + [(x, y, 0) for x, y, _ in ring[:2] + eave]
    # 0-3 top, 4-8 eaves, 9-10 ground south, 11-15 ground under the eaves
    K.mat("conc").add(
        v,
        [
            (0, 1, 2, 3),
            (0, 3, 5, 4),
            (3, 6, 5),
            (3, 2, 7, 6),
            (0, 9, 10, 1),
            (0, 4, 11, 9),
            (4, 5, 12, 11),
            (5, 6, 13, 12),
            (6, 7, 14, 13),
            (7, 8, 15, 14),
            (1, 10, 15, 8, 2),
        ],
    )
    K.mat("steel").add([ring[2], eave[4], eave[3]], [(0, 1, 2)])  # pale plate on the north-east hip
    K.mat("concL")
    K.panels(
        [(x0, -0.55, 0), (x1, -0.55, 0), (x1, -0.55, base - 0.2), (x0, -0.55, base - 0.2)],
        3,
        4,
        0.12,
        0.04,
        0.02,
        1,
    )
    xe = x1 + 0.05
    rows = (0, 2.3, 4.6, 7.6, base - 0.2)
    for ya, yb in ((y0, 0.9), (0.9, 2.2), (2.2, 9.7), (9.7, 11.0), (11.0, 11.8)):
        for za, zb in zip(rows, rows[1:]):
            K.slab(
                [
                    (xe, ya + 0.02, za + 0.02),
                    (xe, yb - 0.02, za + 0.02),
                    (xe, yb - 0.02, zb - 0.02),
                    (xe, ya + 0.02, zb - 0.02),
                ],
                0.1,
            )
    K.mat("concD")
    for z, yb in ((2.3, 16), (4.6, 16), (7.6, 15.4)):  # joints north of the last column
        K.box((x1, 11.82, z - 0.025), (x1 + 0.02, yb, z + 0.025))
    for x in np.linspace(-6, 3, 4):  # pour joints of the north wall
        f = (x + 8.7) / 14.0
        K.box((x - 0.03, 18.9 - 1.3 * f - 0.1, 0), (x + 0.03, 18.9 - 1.3 * f + 0.03, 6.9))

    # hatch in the north slope
    def slope(x, y):
        return top + (6.95 - top) * (y - 12.6) / 5.7

    c = [(-0.3, 14.3), (1.9, 14.3), (1.9, 15.3), (-0.3, 15.3)]
    K.mat("dark").add([(x, y, slope(x, y) + 0.05) for x, y in c], [(0, 1, 2, 3)])
    K.mat("steelD")
    for a, b in zip(c, c[1:] + c[:1]):
        K.beam((*a, slope(*a) + 0.08), (*b, slope(*b) + 0.08), 0.12)


def build():
    K = Kit("GRP_tower")
    K.frame(ORIGIN, YAW)
    np.random.default_rng(3)
    top = 144.6
    base = 12.55
    lev = [P0 + PITCH * i for i in range(25)]
    # columns (box sections with splice plates)
    for x in (-W, W - CW):
        for y in (0, DP - CW):
            K.mat("column").box((x, y, base), (x + CW, y + CW, top - 0.6))
            K.mat("steelD")
            for z in lev[2::3]:
                K.box((x - 0.04, y - 0.04, z + 1.2), (x + CW + 0.04, y + CW + 0.04, z + 1.5))
                for i in range(9):  # bolts of the splice, on the two outer sides
                    u = 0.2 + 0.2 * i
                    for h in (1.27, 1.43):
                        o, ny = (y - 0.04, -1) if y == 0 else (y + CW + 0.04, 1)
                        bolt_heads(K, [(x + u, o, z + h)], (0, ny, 0))
                        o, nx = (x - 0.04, -1) if x < 0 else (x + CW + 0.04, 1)
                        bolt_heads(K, [(o, y + u, z + h)], (nx, 0, 0))
            K.box((x - 0.25, y - 0.25, base - 0.05), (x + CW + 0.25, y + CW + 0.25, base + 0.35))
    # carriage rails: rust strips on the south and east faces, a dark recess beside the south ones,
    # white shims at every joint
    for x0, x1, xd in ((-5.52, -5.04, -4.56), (4.1, 4.6, 5.0)):
        K.mat("rust").box((x0, -0.25, base + 0.2), (x1, 0.3, 136))
        K.mat("dark").box((x1, -0.06, base + 0.2), (xd, 0.3, 136))
    K.mat("steel").box((W - 0.1, 10.44, base + 0.2), (W + 0.1, 11.92, 136))
    for y in (1.88, 11.17):
        K.mat("rust").box((W - 0.1, y - 0.22, base + 0.2), (W + 0.25, y + 0.22, 136))
    K.mat("white")
    for z in lev[:23]:
        for x in (-4.38, 4.55):
            K.box((x - 0.09, -0.12, z - 1.3), (x + 0.09, 0.05, z + 0.35))

    def face(a, b, z0, z1, k, inner):
        """V bracing with gussets between plan points a,b"""
        a, b = V(*a, 0), V(*b, 0)
        d = unit(b - a)
        n = V(d[1], -d[0], 0)
        m = (a + b) / 2
        up = V(0, 0, 1)
        t = n * 0.12
        K.mat("steel").ibeam(a + up * z1, b + up * z1, 0.45, 0.62)
        for e, s in ((a, 1), (b, -1)):
            p, q = e + d * s * 0.55 + up * (z1 - 1.0), m - d * s * 0.35 + up * (z0 + 0.75)
            brace(K, p, q, n)
            # splice plates over both ends of the brace, with their bolts, on the outer side
            c = unit(q - p)
            w = np.cross(n, c)
            for g, far in ((p + c * 0.55, 0.95), (q - c * 0.75, 0.85)):
                K.beam(g - c * far / 2 + n * 0.185, g + c * far / 2 + n * 0.185, 0.36, 0.03, up=n)
                rows = [
                    g + c * (i - 2) * far / 5.4 + w * j * 0.11 + n * 0.2 for i in range(5) for j in (-1, 1)
                ]
                bolt_heads(K, rows, n)
            K.mat("white")
            q = [
                e + up * (z1 - 0.3),
                e + d * s * 0.95 + up * (z1 - 0.3),
                e + d * s * 0.95 + up * (z1 - 1.35),
                e + d * s * 0.45 + up * (z1 - 2.1),
                e + up * (z1 - 2.1),
            ]
            K.add(
                [p + t for p in q] + [p - t for p in q],
                [(0, 1, 2, 3, 4), (9, 8, 7, 6, 5)]
                + [(i, i + 5, (i + 1) % 5 + 5, (i + 1) % 5) for i in range(5)],
            )
            # bolts of the gusset: a column beside the tower column and a row under the floor beam
            rows = [e + d * s * 0.12 + up * (z1 - 0.75 - 0.2 * i) + t for i in range(7)]
            rows += [e + d * s * (0.3 + 0.16 * i) + up * (z1 - 0.42) + t for i in range(4)]
            bolt_heads(K, rows, n)
            K.mat("steel")
        K.mat("white")
        q = [
            m - d * 1.3 + up * (z0 + 0.3),
            m + d * 1.3 + up * (z0 + 0.3),
            m + d * 0.6 + up * (z0 + 1.3),
            m - d * 0.6 + up * (z0 + 1.3),
        ]
        K.add(
            [p + t for p in q] + [p - t for p in q],
            [(0, 1, 2, 3), (7, 6, 5, 4)] + [(i, i + 4, (i + 1) % 4 + 4, (i + 1) % 4) for i in range(4)],
        )
        bolt_heads(K, [m + d * (i - 6) * 0.19 + up * (z0 + 0.42) + t for i in range(13)], n)
        K.mat("steel")

    def edge(a, b, z):
        """Handrail along an open side of a floor, and the upright tabs on its edge beam (RGV, 25 Nov)"""
        a, b = V(*a, z), V(*b, z)
        d = unit(b - a)
        n = V(d[1], -d[0], 0)
        K.mat("steel")
        railing(K, [a - n * 0.5 + V(0, 0, 0.33), b - n * 0.5 + V(0, 0, 0.33)], post=1.45)
        for s in np.arange(0.3, np.linalg.norm(b - a) - 0.1, 0.573):
            c = a + d * s + n * 0.12
            K.beam(c + V(0, 0, 0.28), c + V(0, 0, 0.6), 0.14, 0.03, up=d)

    for k in range(0, 24):
        z0 = base if k < 0 else lev[k]
        z1 = lev[k + 1]
        if k >= 0:
            if k >= 9:
                face((SW, 0.45), (SE, 0.45), z0, z1, k, 0)
                edge((SW, 0.45), (CLAD_S.get(k, SE), 0.45), z0)
            if k >= 9:
                face((W - 0.45, ES), (W - 0.45, EN), z0, z1, k, 1)
                edge((W - 0.45, CLAD_E.get(k, ES)), (W - 0.45, EN), z0)
            face((-W + 0.5, DP - CW), (-W + 0.5, CW), z0, z1, k, 1)
            face((W - CW, DP - 0.5), (-W + CW, DP - 0.5), z0, z1, k, 1)
        if k < 9 or k in CLAD_S:
            cladding(K, k, (0, 0), (1, 0), z0, z1, CLAD_S.get(k, SW), SE)
        if k < 9 or k in CLAD_E:
            cladding(K, k, (W, 0), (W, 1), z0, z1, ES, CLAD_E.get(k, EN))
        # floors: grating ring with an open middle, interior railing, stairs
        if k >= 0:
            z = z0 + 0.33
            K.mat("steelD")
            for a, b in (
                ((-W + 0.6, 0.9), (-2.6, DP - 0.6)),
                ((3.2, 0.9), (W - 0.6, DP - 0.6)),
                ((-2.6, 8.6), (3.2, DP - 0.6)),
            ):
                K.box((*a, z - 0.08), (*b, z))
                for x0, y0, x1, y1 in ((*a, a[0], b[1]), (b[0], a[1], *b)):  # toe boards
                    K.beam((x0, y0, z + 0.08), (x1, y1, z + 0.08), 0.02, 0.16)
            for y in (3.1, 6.2, 9.3):
                K.ibeam((-W + 0.6, y, z - 0.3), (W - 0.6, y, z - 0.3), 0.25, 0.4)
            K.mat("white" if k % 3 == 0 else "steel").rail(
                [(-2.5, 0.9, z), (-2.5, 8.5, z), (3.1, 8.5, z), (3.1, 0.9, z)], 1.1, 0.035, 2
            )
            if k < 23:
                s = 1 if k % 2 else -1
                K.mat("steel").stair(
                    (s * 2.2 + 0.3, 9.4 if s > 0 else 10.6, z),
                    (-s * 2.2 + 0.3, 9.4 if s > 0 else 10.6, z1 + 0.33),
                    0.9,
                )
        # half-level landing behind the east bracing (RGV, 25 Nov)
        if k >= 9:
            z = z0 + 2.7
            K.mat("steelD").box((3.7, 4.4, z - 0.08), (5.3, 7.9, z))
            K.mat("steel").box((5.24, 4.4, z - 0.3), (5.3, 7.9, z + 0.1))
            K.beam((5.2, 4.5, z), (5.2, 4.5, z1), 0.12)
            K.beam((5.2, 7.8, z), (5.2, 7.8, z1), 0.12)
            railing(K, [(3.7, 4.4, z), (5.27, 4.4, z), (5.27, 7.9, z), (3.7, 7.9, z)])
    # lattice mast in the middle of the tower (video f1, f300)
    K.mat("dark")
    for x in (-0.38, 0.38):
        for y in (4.62, 5.38):
            K.beam((x, y, base), (x, y, 136), 0.14)
    for z in np.arange(base + 0.8, 135, 1.35):
        for y in (4.62, 5.38):
            K.beam((-0.38, y, z), (0.38, y, z), 0.09)
            K.beam((-0.38, y, z), (0.38, y, z + 1.35), 0.07)
    # lift shaft, risers, cable trays
    K.mat("steelD")
    for x, y in ((3.4, 3), (3.4, 5.4), (5.6, 3), (5.6, 5.4)):
        K.beam((x, y, base), (x, y, 136), 0.18)
    for z in np.arange(base + 2, 136, 2.7):
        K.beam((3.4, 3, z), (5.6, 3, z), 0.1)
        K.beam((3.4, 5.4, z), (5.6, 5.4, z), 0.1)
        K.beam((3.4, 3, z), (3.4, 5.4, z + 2.7), 0.08)
    # two large insulated risers in the north-east corner, turning west to the arm's hinge near level 12
    # (RGV, 25 Nov; the run through the tower is a guess)
    for x, y, r, zr in ((4.5, 8.95, 0.31, 73.6), (4.3, 9.9, 0.36, 79.0)):
        K.mat("grey").pipe(
            [(x, y, base - 0.2), (x, y, zr), (-4.4, y, zr), (-4.4, 1.6, zr), (-6.9, 1.6, zr)], r, 14
        )
        K.mat("steelD")
        for z in lev[:12]:
            if z + 1 < zr:
                K.tube((x, y, z + 0.75), (x, y, z + 0.95), r + 0.07, 14)
                K.beam((x, y, z + 0.6), (W - 0.6, y, z + 0.6), 0.16)
    K.mat("white").tube((4.3, 9.9, lev[12] - 1.2), (4.3, 9.9, lev[12] - 0.4), 0.42, 14)
    # carriage drag chain on the north face: loop between a mid-height anchor and the carriage (length from
    # its position with the carriage lowered, 16 Dec; hidden in the video)
    K.mat("black")
    K.box((-2.6, DP + 0.5, 70.6), (-1.8, DP + 0.75, 129))
    K.box((-2.6, DP + 1.35, 70.6), (-1.8, DP + 1.6, 82))
    K.pipe(
        [(-2.2, DP + 0.62, 71), (-2.2, DP + 0.62, 69.6), (-2.2, DP + 1.48, 69.6), (-2.2, DP + 1.48, 71)],
        0.2,
        8,
    )
    K.mat("steelD").box((-2.7, DP - 0.1, 81.4), (-1.7, DP + 1.6, 82))
    # --- cap
    zc = top
    K.mat("steelD").box((-W - 1, -4, zc - 0.5), (W + 2, DP + 1, zc))
    K.mat("grey").box((-W - 0.9, -3.9, zc), (W + 1.9, DP + 0.9, zc + 0.08))
    K.mat("steel").panels(
        [(-W - 0.6, -3.8, 139), (W + 1.8, -3.8, 139), (W + 1.8, -3.8, zc - 0.5), (-W - 0.6, -3.8, zc - 0.5)],
        1,
        26,
        0.08,
        0.05,
        0.09,
        2,
    )
    K.panels(
        [(W + 1.8, -3.8, 139), (W + 1.8, 1, 139), (W + 1.8, 1, zc - 0.5), (W + 1.8, -3.8, zc - 0.5)],
        1,
        9,
        0.08,
        0.05,
        0.09,
        3,
    )
    K.mat("white").rail(
        [
            (-W - 0.9, -3.9, zc + 0.08),
            (W + 1.9, -3.9, zc + 0.08),
            (W + 1.9, DP + 0.9, zc + 0.08),
            (-W - 0.9, DP + 0.9, zc + 0.08),
            (-W - 0.9, -3.9, zc + 0.08),
        ],
        1.2,
        0.04,
        1.7,
    )
    for x in (-W + 1, 0, W - 1):
        K.mat("steel").ibeam((x, -3.6, 139.3), (x, 2, 139.3), 0.4, 0.6)
    K.mat("steelD").cbox((0, 6, zc + 0.7), (3, 2.4, 1.3))
    K.mat("dark").tube((W - 1, DP - 1, zc), (W - 1, DP - 1, zc + 6.5), 0.06, 10)
    carriage(K, 99.4)
    qd_arm(K)
    plinth(K, base)
    return K.done()
