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
XE = 5.62  # x' of the east cladding, set back between the corner posts
WS, WN, NW, NE = 1.2, 9.65, -3.6, 4.95  # west opening (y') and north opening (x')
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
        for o in (-0.085, 0.085):
            K.beam(P(t + o - 0.03, 0.05, z0 - 0.03), P(t + o + 0.03, 0.05, z0 - 0.03), 0.07, 0.34)
    for t in np.arange(s0 + 0.55, s1 - 0.2, 1.165):  # lifting lugs above the joint
        lug = [
            P(t - 0.09, 0.05, z0 + 0.42),
            P(t + 0.09, 0.05, z0 + 0.42),
            P(t, 0.05, z0 + 0.62),
            P(t, 0.17, z0 + 0.42),
        ]
        K.add(lug, [(0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0)])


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
            K.beam((x, y, up + 2.8), (x, y, 136.6), 0.055)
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


def hung_panel(K, o, d, w, z0, z1, t=0.45):
    """Galvanised box panel hung on the outside of a wall: bevelled head and foot, two lifting lugs.
    o = its first corner on the wall (plan), d = direction along the wall; it stands out to the right of d."""
    d = unit(V(*d, 0))
    n = V(d[1], -d[0], 0)
    a, b = V(*o, 0), V(*o, 0) + d * w
    prof = [(0, z0), (t, z0 + 0.4), (t, z1 - 0.4), (0, z1)]
    v = [c + n * u + V(0, 0, z) for c in (a, b) for u, z in prof]
    K.mat("grey").add(
        v, [(3, 2, 1, 0), (4, 5, 6, 7)] + [(i, (i + 1) % 4, (i + 1) % 4 + 4, i + 4) for i in range(4)]
    )
    for u in (0.25, w - 0.25):
        c = a + d * u + n * (t * 0.55)
        K.beam(c + V(0, 0, z1 - 0.3), c + V(0, 0, z1 - 0.02), 0.12, 0.03, up=n)


def hung_row(K, o, d, n, w, z0, z1, narrow=0.0):
    """n panels of width w side by side, then a narrow one"""
    d = unit(V(*d))
    o = V(*o)
    for i in range(n + (narrow > 0)):
        hung_panel(K, o + d * w * i, d, (w if i < n else narrow) - 0.03, z0, z1)


def base_building(K):
    """Two-storey steel building the tower stands on, measured in aerial photos of 7 and 13
    December 2026: symmetric about the diagonal through the tower, plate walls to the south and east, roofs
    falling from the tower's foot to eaves 8.2 m high in the west and north, galvanised panels hung in front
    of the open west and north sides. A guess: the thickness of walls and roof, the columns behind the
    panels, the inner walls, and that everything reaches down to z 0 (the ground there is higher than the
    pad)."""
    top, eave, floor = 12.4, 8.2, 5.4

    def m(p):  # mirror image about the diagonal
        return (5.6 - p[1], 5.6 - p[0], *p[2:])

    p1, p2 = (-11.84, 0.38), (-10.42, -1.13)
    r1, r2 = (-6.9, 0.4), (-5.4, -1.13)  # ends of the hip at the tower
    s1, e1 = (4.83, -1.13), (6.73, 0.77)  # chamfer in the south-east
    n1, n2 = (-11.84, 16.5), (-10.95, 17.44)
    ridge = (-6.9, 12.5)
    # plate walls: south, south-east, east, and the two short diagonal ends
    K.mat("conc")
    ring = [
        (*p1, eave),
        (*p2, eave),
        (*r2, top),
        (*s1, top),
        (*e1, top),
        m((*r2, top)),
        m((*p2, eave)),
        m((*p1, eave)),
    ]
    for a, b in zip(ring, ring[1:]):
        a, b = V(*a), V(*b)
        g0, g1 = V(a[0], a[1], 0), V(b[0], b[1], 0)
        n = unit(np.cross(b - a, V(0, 0, 1)))
        K.add(
            [g0, g1, b, a, g0 - n * 0.3, g1 - n * 0.3, b - n * 0.3, a - n * 0.3],
            [(0, 1, 2, 3), (7, 6, 5, 4), (2, 6, 7, 3), (0, 3, 7, 4), (1, 5, 6, 2)],
        )
    # joints of the wall plates, a hand's breadth of shadow, with bolts beside the upright ones
    K.mat("concD")
    y = p2[1] - 0.012
    rows = (4.0, 6.25, 8.53, 10.7)

    def left(z):  # x' where the sloping edge of the south wall is at height z
        return p2[0] + max(0, (z - eave) / (top - eave)) * (r2[0] - p2[0])

    def joint(a, b):
        for q in ((a, b), (m(a), m(b))):
            K.beam(*q, 0.035, 0.03)

    for z in rows:
        joint((left(z), y, z), (s1[0], y, z))
        K.beam((*s1, z), (*e1, z), 0.05, 0.03)
    for x in (-6.2, -5.5, -4.13, 3.5):
        joint((x, y, 0), (x, y, min(top, eave + (x - p2[0]) / (r2[0] - p2[0]) * (top - eave))))
    K.beam((e1[0] + 0.012, 6.9, 0), (e1[0] + 0.012, 6.9, top), 0.035, 0.03)
    # roofs
    K.mat("concD")
    q = [(*p1, eave), (*r1, top), (*ridge, top), (*n1, eave)]
    faces = [
        [(*n1, eave), (*p1, eave), (*r1, top), (*ridge, top)],
        [m((*p1, eave)), (*n2, eave), (*ridge, top), m((*r1, top))],
        [(*p1, eave), (*p2, eave), (*r2, top), (*r1, top)],
        [m((*p2, eave)), m((*p1, eave)), m((*r1, top)), m((*r2, top))],
    ]
    for q in faces:
        K.slab(q, 0.22)
    K.add([(*n1, eave), (*ridge, top), (*n2, eave)], [(0, 2, 1)])
    deck = [r1, r2, s1, e1, m(r2), m(r1), ridge]
    K.prism(deck, top - 0.22, top)
    # folded edge along the eaves and capping along the hips, with bolts in pairs
    K.beam((*p1, eave - 0.05), (*n1, eave - 0.05), 0.16, 0.26)
    K.beam((*n1, eave - 0.05), (*n2, eave - 0.05), 0.16, 0.26)
    K.beam((*n2, eave - 0.05), m((*p1, eave - 0.05)), 0.16, 0.26)
    K.mat("steelD")
    hips = [
        ((*p1, eave), (*r1, top)),
        ((*p2, eave), (*r2, top)),
        ((*n1, eave), (*ridge, top)),
        ((*n2, eave), (*ridge, top)),
    ]
    hips += [(m(a), m(b)) for a, b in hips[:2]]
    for a, b in hips:
        a, b = V(*a), V(*b)
        c = unit(b - a)
        w = unit(np.cross(c, V(0, 0, 1)))
        for i in range(1, 6):
            q = a + (b - a) * i / 6
            bolt_heads(K, [q + w * o + V(0, 0, 0.01) for o in (-0.16, 0.16)], (0, 0, 1), 0.09)
    for i in range(4):  # rows of paired bolts on the west and north roofs
        for f in (0.25, 0.7):
            a = V(*p1, eave) * (1 - f) + V(*r1, top) * f
            q = a + V(0, 2.0 + 3.7 * i, 0)
            for o in (-0.14, 0.14):
                for c in (q + V(0, o, 0), V(*m(q + V(0, o, 0)))):
                    if c[0] > -10:
                        bolt_heads(K, [c + V(0, 0, 0.01)], (0, 0, 1), 0.08)
    # west side: panels, the open upper bay with its railing, columns and floor edge
    K.mat("conc")
    for y0, y1, z1 in ((0.4, 0.75, eave), (5.0, 6.0, 7.75), (15.9, 16.4, eave)):
        K.box((-11.6, y0, 0 if y1 - y0 < 0.9 else floor), (-11.2, y1, z1 - 0.2))
    K.box((-11.7, 0.4, 7.72), (-11.15, 16.4, eave - 0.12))
    K.box((-11.7, 0.4, floor - 0.9), (-7, 16.6, floor))
    K.box((-11.0, 12.6, floor - 0.9), (5.1, 17.2, floor))
    hung_row(K, (-11.72, 16.4), (0, -1), 7, 1.13, 4.3, 8.2, 0.58)
    hung_row(K, (-11.72, 5.65), (0, -1), 4, 1.12, 0, 4.2, 0.47)
    K.mat("white")
    railing(K, [(-11.5, 7.85, floor), (-11.5, 0.75, floor)], 1.0, 1.4)
    for y0 in (1.3, 2.9, 6.3):  # wooden crates on the upper floor
        K.mat("tan").box((-10.7, y0, floor + 0.1), (-9.4, y0 + 1.25, floor + 1.15))
        for o in (0.0, 0.58, 1.13):
            K.box((-10.74, y0 + o, floor), (-9.36, y0 + o + 0.12, floor + 1.2))
    # north side
    K.mat("conc")
    for x, y in ((-10.9, 16.75), (-5.6, 13), (-0.3, 13), (4.6, 16.75)):
        K.box((x, y, 0), (x + 0.4, y + 0.4, eave - 0.15))
    K.box((-10.9, 16.7, 7.72), (5.1, 17.2, eave - 0.12))
    hung_row(K, (4.95, 17.32), (-1, 0), 13, 1.22, 4.2, 8.2)
    hung_row(K, (4.9, 17.32), (-1, 0), 4, 1.26, 0, 4.15)
    # inner walls under the tower's own faces, dark behind the openings
    K.mat("concD").box((-6.7, 0.2, 0), (-6.4, 12.3, top - 0.25))
    K.box((-6.7, 12.0, 0), (6.4, 12.3, top - 0.25))
    # roof fittings: hatch frames, hose, nozzle at the eave

    def west(x):  # height of the west roof
        return top + (x - r1[0]) / (r1[0] - p1[0]) * (top - eave)

    def frame(c, material):
        z = [V(*q) for q in c]
        K.mat(material).add([q + V(0, 0, 0.05) for q in z], [(0, 1, 2, 3)])
        K.mat("steelD")
        for a, b in zip(z, z[1:] + z[:1]):
            K.beam(a + V(0, 0, 0.08), b + V(0, 0, 0.08), 0.1)

    frame([(x, y, west(x)) for x, y in ((-10.35, 7.9), (-9.1, 7.9), (-9.1, 9.4), (-10.35, 9.4))], "concD")
    frame(
        [(x, y, west(5.6 - y)) for x, y in ((-1.55, 14.05), (1.2, 14.05), (1.2, 14.75), (-1.55, 14.75))],
        "dark",
    )
    K.mat("red").pipe(
        [
            (x, y, west(min(x, r1[0])) + 0.06)
            for x, y in ((-5.8, 4.6), (-6.9, 5.9), (-7.5, 7.2), (-8.6, 8.4), (-9.3, 8.3))
        ],
        0.045,
        12,
        5,
    )
    K.mat("steelD").tube((-11.7, 5.85, eave), (-12.15, 5.85, eave + 0.18), 0.07, 12)
    K.tube((-12.15, 5.85, eave + 0.18), (-12.25, 5.85, eave + 0.22), 0.11, 12)


DECK_Z = 143.4
DECK = [(-5.5, 0.7), (7.45, -3.15), (9.4, -1.28), (5.0, 11.0), (-5.5, 11.2)]  # SW, S, E, NE, NW


def top_deck(K):
    """Five-sided platform on top of the tower. Corners, plate joints, mast and hatches triangulated from
    aerial photos of 7 and 13 December 2026 (0.3 m); so is the sheeting below its
    south and east fronts."""
    up = V(0, 0, 1)
    c = [V(*p, 0) for p in DECK]
    K.mat("concD").prism(DECK, DECK_Z - 0.12, DECK_Z)
    # joints of the plates, dashed weld strips and square pads
    K.mat("concL")
    z = DECK_Z + 0.006

    def strip(a, b, w=0.035):
        K.beam((*a, z), (*b, z), w, 0.02)

    def east(y):  # x' of the deck's east edge
        return 9.4 + (y + 1.28) / 12.28 * (5.0 - 9.4)

    ys = [1.25 + 2.5 * i for i in range(4)]
    strip((-0.2, 1.25), (-0.2, 11.0))
    strip((4.95, -2.4), (4.95, 11.0))
    strip((4.95, 1.3), (8.2, 1.25), 0.22)
    strip((4.95, -2.4), (8.2, 1.25))
    strip((7.4, -2.9), (4.95, 1.3))
    for y in ys:
        strip((-5.4, y), (4.95 if y < 2 else east(y) - 0.1, y))
    for x in (-3.4, 1.0, 2.0, 3.0, 4.0):
        strip((x, 0.9 - (x + 5.5) * 0.297), (x, 1.2), 0.035)
    for y in ys:
        for o in (0.83, 1.66):
            for a, b in ((-5.2, -0.5), (0.1, 4.7), (5.3, east(y + o) - 0.4)):
                n = max(1, round((b - a) / 1.15))
                for i in range(n):
                    t = (b - a) / n
                    strip((a + t * i, y + o), (a + t * (i + 0.8), y + o), 0.05)
    rg = np.random.default_rng(5)
    for x, y in (
        (-3.0, 1.9),
        (-2.1, 4.6),
        (0.6, 3.4),
        (2.2, 2.1),
        (3.1, 6.6),
        (1.1, 8.1),
        (-3.6, 7.4),
        (6.0, 3.0),
        (6.3, 5.2),
        (5.6, -0.4),
        (2.4, 0.2),
        (3.4, -0.3),
        (0.9, 0.4),
        (-1.4, 9.7),
    ):
        K.cbox((x, y, z), (rg.uniform(0.25, 0.45), rg.uniform(0.25, 0.4), 0.02))
    # edge girders
    for a, b in zip(c, c[1:] + c[:1]):
        d = unit(b - a)
        n = V(d[1], -d[0], 0)
        K.mat("grey").ibeam(a - n * 0.2 + up * (DECK_Z - 0.67), b - n * 0.2 + up * (DECK_Z - 0.67), 0.4, 1.05)
        K.beam(a + up * (DECK_Z - 0.02), b + up * (DECK_Z - 0.02), 0.1, 0.2)
        for t in (1 / 3, 2 / 3):
            p = a + (b - a) * t + up * (DECK_Z - 0.67)
            K.beam(p - up * 0.46, p + up * 0.46, 0.38, 0.03, up=d)
    K.mat("steel")
    for i in range(5):  # joists
        y = 0.9 + 2.5 * i
        K.ibeam((-5.4, y, DECK_Z - 0.45), (east(y) - 0.2, y, DECK_Z - 0.45), 0.3, 0.62)
    # sheeting on the slanting south and east fronts and the narrow end between them
    z1, z0 = DECK_Z - 1.65, DECK_Z - 7.4

    def front(a, b, n, seed):
        d = unit(b - a)
        o = V(d[1], -d[0], 0) * -0.12
        a, b = a + o, b + o
        K.mat("grey").panels(
            [a + up * z0, b + up * z0, b + up * z1, a + up * z1], 1, n, 0.12, 0.05, 0.03, seed
        )
        w = np.linalg.norm(b - a)
        K.mat("steelD")
        for z in (z0, z1):
            K.beam(a - o * 0.5 + up * z, b - o * 0.5 + up * z, 0.14, 0.1)
            for s in np.arange(0.3, w, 0.55):  # upright angles at head and foot
                p = a + d * s - o * 1.25
                K.beam(p + up * (z - 0.17), p + up * (z + 0.17), 0.03, 0.26, up=V(-d[1], d[0], 0))
        K.mat("dark")
        for i in range(2 * n):  # lifting lugs
            p = a + d * w * (i + 0.35 + 0.3 * (i % 2)) / (2 * n) - o * 0.25 + up * (z1 - 0.75)
            K.beam(p, p + up * 0.14, 0.05, 0.14, up=d)
        return a, b, d, V(d[1], -d[0], 0)

    a, b, d, n = front(c[0] + unit(c[1] - c[0]) * 1.3, c[1], 4, 4)
    lamp = [(a - d * 0.35 + n * 0.25 + up * (z0 + 0.55), n)]
    front(c[2], c[3] - unit(c[3] - c[2]) * 0.6, 4, 6)
    d = unit(c[2] - c[1])
    n = V(d[1], -d[0], 0)
    a, b = c[1] - n * 0.12, c[2] - n * 0.12
    K.mat("white").panels(
        [a + up * z0, b + up * z0, b + up * (z1 + 0.55), a + up * (z1 + 0.55)], 3, 3, 0.1, 0.06, 0.03, 8
    )
    w = np.linalg.norm(b - a)
    K.mat("dark")
    for s in (0.3, w - 0.3):
        for z in (z1 - 1.05, z1 - 2.1):
            p = a + d * s + n * 0.03 + up * z
            K.beam(p - up * 0.25, p + up * 0.25, 0.42, 0.04, up=n)
            lamp.append((p + n * 0.05, n))
    for p, n in lamp:  # floodlights: round housing with cooling rings on a bracket
        q = p + n * 0.42 - up * 0.1
        K.mat("steel").lathe(
            p + n * 0.06,
            q,
            [
                (0, 0.09),
                (0.25, 0.15),
                (0.3, 0.19),
                (0.45, 0.19),
                (0.46, 0.15),
                (0.6, 0.15),
                (0.61, 0.2),
                (1, 0.21),
            ],
            16,
        )
        K.mat("white").tube(q, q + n * 0.02, 0.17, 16)
        K.mat("steelD").beam(p, p + n * 0.1, 0.1)
    # railing with every fourth post higher
    K.mat("white")
    inset = [p + unit(V(1.2, 4.5, 0) - p) * 0.1 for p in c]
    for a, b in zip(inset, inset[1:] + inset[:1]):
        railing(K, [a + up * DECK_Z, b + up * DECK_Z], 1.1, 1.0, 0.03)
        n = round(np.linalg.norm(b - a))
        for i in range(0, n, 4):
            p = a + (b - a) * i / n + up * DECK_Z
            K.beam(p, p + up * 1.55, 0.09)
    # small balconies outside the south-west and north-east corners, mirror images of each other
    zb = DECK_Z - 0.55
    for p, m in ((c[0], lambda a, b: (a, b)), (c[3], lambda a, b: (-b, -a))):
        for y0, y1, dz in ((-1.35, 0, -0.35), (0, 1.35, 0)):
            q = [(p + V(*m(x, y), 0))[:2] for x, y in ((0, y0), (0, y1), (-1.3, y1), (-1.3, y0))]
            q = q if m(1, 2) == (1, 2) else q[::-1]
            K.mat("steel").prism(q, zb + dz - 0.12, zb + dz)
            K.mat("white").rail([(*r, zb + dz) for r in q + q[:1]], 1.1, 0.03, 0.7, 2)
        r = p + V(*m(-1.15, -1.2), zb + 0.75)
        K.mat("steel").tube(r, r + up * 0.2, 0.08, 14)
        K.mat("orange").tube(r + up * 0.2, r + up * 0.34, 0.065, 14)
    # hatches: a railed one in the north-east, a small one with two round fittings in the south-west
    K.mat("black").box((2.3, 9.0, DECK_Z + 0.004), (4.6, 10.0, DECK_Z + 0.012))
    K.mat("white").rail(
        [(x, y, DECK_Z) for x, y in ((2.2, 8.9), (4.7, 8.9), (4.7, 10.1), (2.2, 10.1), (2.2, 8.9))],
        1.1,
        0.03,
        0.85,
    )
    K.mat("black").box((-5.1, 1.75, DECK_Z + 0.004), (-3.95, 2.35, DECK_Z + 0.012))
    for x in (-4.75, -4.3):
        K.mat("steelD").tube((x, 2.02, DECK_Z), (x, 2.02, DECK_Z + 0.2), 0.17, 16)
        K.mat("dark").tube((x, 2.02, DECK_Z + 0.2), (x, 2.02, DECK_Z + 0.22), 0.12, 16)
    K.mat("white").rail([(-5.1, 2.5, DECK_Z), (-3.95, 2.5, DECK_Z)], 1.0, 0.03, 1.2)
    K.box((-3.3, 1.85, DECK_Z), (-2.85, 2.5, DECK_Z + 0.02))
    # short mast
    K.cbox((-0.2, 6.27, DECK_Z + 0.05), (0.42, 0.42, 0.1))
    K.tube((-0.2, 6.27, DECK_Z), (-0.2, 6.27, DECK_Z + 1.65), 0.09, 14)
    K.cbox((-0.2, 6.27, DECK_Z + 1.68), (0.2, 0.28, 0.1))


def corner_posts(K, base, top, lev):
    """The four corner columns: heavy sections whose outer corner is a flat diagonal face, with a flange on
    either side of it. Edges triangulated in aerial photos of 7 and 13 December 2026; the outline from
    the south agrees with the video. The inner sides are guesses."""
    # plan of each post, anticlockwise from the start of its diagonal face
    posts = {
        "sw": [
            (-6.43, 0.31),
            (-5.39, -0.73),
            (-5.04, -0.73),
            (-5.04, -0.2),
            (-4.55, -0.2),
            (-4.55, 1.12),
            (-5.95, 1.12),
            (-5.95, 0.66),
            (-6.43, 0.66),
        ],
        "se": [
            (4.92, -0.73),
            (6.35, 0.72),
            (6.35, 1.66),
            (5.7, 1.66),
            (5.7, 2.15),
            (4.3, 2.15),
            (4.3, 0),
            (4.6, 0),
            (4.6, -0.73),
        ],
        "ne": [
            (6.35, 11.4),
            (5.3, 12.42),
            (4.95, 12.42),
            (4.95, 11.9),
            (4.3, 11.9),
            (4.3, 10.5),
            (5.6, 10.5),
            (5.6, 11.02),
            (6.35, 11.02),
        ],
        "nw": [
            (-6.43, 11.3),
            (-6.43, 9.65),
            (-5.4, 9.65),
            (-5.4, 10.4),
            (-3.6, 10.4),
            (-3.6, 11.72),
            (-6.1, 11.72),
            (-6.1, 11.3),
        ],
    }
    up = V(0, 0, 1)
    for q in posts.values():
        K.mat("column").prism(q, base, top)
        a, b = V(*q[0], 0), V(*q[1], 0)
        d = unit(b - a)
        n = V(d[1], -d[0], 0)
        w = np.linalg.norm(b - a)
        for z in np.arange(base + 1.6, top, 1.1):  # weld seams across the diagonal face
            K.beam(a + d * 0.03 + up * z, b - d * 0.03 + up * z, 0.02, 0.03)
        # splices: a joint with a row of bolts above and below it
        for i in (3, 6, 9, 12, 15, 18, 20, 22):
            z = lev[i] + 1.45
            K.mat("rust").beam(a + n * 0.004 + up * z, b + n * 0.004 + up * z, 0.03, 0.05)
            K.mat("steelD")
            m = round(w / 0.13)
            bolt_heads(
                K,
                [a + d * w * (j + 0.5) / m + up * (z + o) for j in range(m) for o in (-0.16, 0.16)],
                n,
                0.05,
            )
        # stepped foot with stiffeners
        c = sum((V(*p, 0) for p in q), V(0, 0, 0)) / len(q)
        K.mat("steelD")
        for f, h in ((1.22, 0.3), (1.1, 0.75)):
            K.prism([tuple((c + (V(*p, 0) - c) * f)[:2]) for p in q], base - 0.15, base + h)
        for t in (0.15, 0.5, 0.85):
            p = a + d * w * t + n * 0.12
            K.beam(p + up * (base + 0.2), p + up * (base + 1.35), 0.24, 0.05, up=d)
    # ladder in the open corner of the north-west post, a deep edge plate behind it
    K.mat("column").box((-6.1, 11.72, base), (-5.98, 12.4, top))
    K.mat("steel").ladder((-6.4, 11.78, base + 0.8), 128, 0.46, (0, 1))
    for z in lev[:24]:
        for y in (11.57, 11.99):
            K.beam((-6.38, y, z + 0.5), (-6.08, y, z + 0.5), 0.05)


def rails(K, base):
    """Rails of the catch-arm carriage beside the corner posts: dark brown plates about 1.9 m long, bolted
    on, with shadowed recesses next to the south ones (aerial photos of 7 and 13 December 2026)."""
    z0, z1 = base + 0.2, 136
    # plan of each rail: x0, x1, y0, y1 and its outward normal
    for x0, x1, y0, y1, n in (
        (-5.04, -4.7, -0.58, -0.2, (0, -1, 0)),
        (4.09, 4.6, -0.58, 0, (0, -1, 0)),
        (-6.12, -5.9, 0.66, 1.07, (-1, 0, 0)),
        (5.7, 6.2, 1.68, 2.19, (1, 0, 0)),
        (5.6, 5.95, 10.6, 11.02, (1, 0, 0)),
        (4.5, 4.93, 11.9, 12.06, (0, 1, 0)),
    ):
        K.mat("rust").box((x0, y0, z0), (x1, y1, z1))
        side = V(abs(n[1]), abs(n[0]), 0)
        c = V((x0 + x1) / 2, (y0 + y1) / 2, 0) + V(*n) * abs((x1 - x0) * n[0] + (y1 - y0) * n[1]) / 2
        h = abs((x1 - x0) * n[1] + (y1 - y0) * n[0]) / 2
        K.mat("dark")
        for z in np.arange(z0 + 1.9, z1, 1.9):
            K.beam(c - side * h + V(0, 0, z), c + side * h + V(0, 0, z), 0.02, 0.03)
            for o in (-0.25, 0.25):
                p = c + side * (h * 0.55) + V(0, 0, z + o)
                K.tube(p, p + V(*n) * 0.02, 0.035, 8)
    K.mat("dark").box((-4.7, -0.06, z0), (-4.2, 0.3, z1))


def cable_runs(K, lev):
    """Cables outside the frame, seen in aerial photos of 7 and 13 December 2026. West face: the carriage's
    drag chain beside the south-west post, its fixed half on a pale plate held by slanting arms. With the
    carriage lowered the loop hangs just below its upper ring; where it hangs with the carriage up follows
    from that. North face: a wide cable tray on the north-west post that turns into the tower at both ends."""
    x, y0, y1 = -6.36, 1.42, 3.0  # plane of the chain, its moving and fixed halves
    zl, fixed, ring = 79.2, 82.0, 129.9  # loop, upper end of the fixed half, end at the carriage
    r = (y1 - y0) / 2
    K.mat("grey")
    K.add(
        [
            (-6.02, y, z)
            for y, z in ((1.55, 28.9), (2.9, 28.9), (3.2, 29.7), (3.2, 82.4), (1.25, 82.4), (1.25, 29.7))
        ]
        + [
            (-6.06, y, z)
            for y, z in ((1.55, 28.9), (2.9, 28.9), (3.2, 29.7), (3.2, 82.4), (1.25, 82.4), (1.25, 29.7))
        ],
        [(0, 1, 2, 3, 4, 5), (11, 10, 9, 8, 7, 6)]
        + [(i, i + 6, (i + 1) % 6 + 6, (i + 1) % 6) for i in range(6)],
    )
    for z in lev[4:13]:  # joints of the plate and the arms that carry it
        K.mat("concD").beam((-6.065, 1.25, z + 0.2), (-6.065, 3.2, z + 0.2), 0.03, 0.03)
        K.mat("steel")
        for y in (1.5, 2.95):
            K.beam((-5.85, y, z - 0.6), (-6.04, y, z + 0.5), 0.14)
        K.beam((-6.12, 1.3, z + 0.5), (-6.12, 3.15, z + 0.5), 0.12)

    def chain(path):
        """links of a cable chain along path (y, z), each a dark box with a paler hinge"""
        for (ya, za), (yb, zb) in zip(path, path[1:]):
            a, b = V(x, ya, za), V(x, yb, zb)
            m = (b - a) * 0.06
            K.mat("black").beam(a + m, b - m, 0.36, 0.34, up=(1, 0, 0))
            K.mat("steelD").tube(b - V(0.2, 0, 0), b + V(0.2, 0, 0), 0.07, 8)

    step = 0.42
    up = [(y0, z) for z in np.arange(zl + r + 0.1, ring, step)]
    down = [(y1, z) for z in np.arange(zl + r + 0.1, fixed, step)]
    arc = [(y0 + r - r * np.cos(t), zl + r - r * np.sin(t)) for t in np.linspace(0, np.pi, 8)]
    chain(up[::-1] + arc[1:-1] + down)
    K.mat("steelD").box((-6.6, y1 - 0.4, fixed), (-6.0, y1 + 0.4, fixed + 0.35))
    K.beam((x, y0, ring), (x, y0, ring + 0.6), 0.5, 0.4)
    # thin pipes and two pale risers behind the west bracing
    for i in range(10):
        y = 1.35 + 0.29 * i
        K.mat("steel" if i % 3 else "taupe").tube((-5.35, y, 12.6), (-5.35, y, 74 + 3.1 * (i % 4)), 0.045, 12)
    for y in (4.5, 5.3):
        K.mat("grey").tube((-4.7, y, 12.6), (-4.7, y, 72.4), 0.24, 14)
    K.mat("steelD")
    for z in lev[:12]:
        K.beam((-5.42, 1.2, z + 1.2), (-5.42, 4.2, z + 1.2), 0.05, 0.1)
        K.beam((-5.0, 4.1, z + 1.2), (-5.0, 5.7, z + 1.2), 0.12)
        for y in (4.5, 5.3):
            K.tube((-4.7, y, z + 1.1), (-4.7, y, z + 1.3), 0.28, 14)
    # north tray: cables side by side between two flanges
    K.mat("steelD")
    for x0 in (-5.92, -5.08):
        K.box((x0 - 0.02, 11.72, 16.2), (x0 + 0.02, 12.1, 88))
    K.box((-5.92, 11.72, 16.2), (-5.08, 11.76, 88))
    K.mat("steel").box((-5.03, 11.72, 12.8), (-4.55, 12.16, 142))
    for i in range(7):
        x = -5.83 + 0.11 * i
        K.mat("black").pipe(
            [
                (x + 1.9, 11.2, 17.6 + 0.1 * i),
                (x + 0.8, 11.5, 16.2 + 0.07 * i),
                (x, 11.9, 17.4),
                (x, 11.9, 88),
            ],
            0.05,
            12,
            12,
        )
        if i > 3:  # the thinner upper band
            K.pipe(
                [
                    (x, 11.9, 88),
                    (x, 11.9, 95.2 + 0.1 * i),
                    (x + 0.8, 11.7, 97.2 + 0.1 * i),
                    (x + 2.6, 11.2, 97.6 + 0.1 * i),
                ],
                0.05,
                12,
                12,
            )
    K.mat("steelD")
    for z in np.arange(18, 88, 1.8):
        K.box((-5.94, 11.95, z), (-5.06, 11.99, z + 0.08))
    K.box((-6.0, 11.7, 15.3), (-4.5, 12.3, 15.5))


def build():
    K = Kit("GRP_tower")
    K.frame(ORIGIN, YAW)
    np.random.default_rng(3)
    top = 143.0
    base = 12.55
    lev = [P0 + PITCH * i for i in range(25)]
    corner_posts(K, base, top - 0.4, lev)
    rails(K, base)
    K.mat("white")
    for z in lev[:23]:
        for x, y in ((-4.38, -0.12), (4.35, -0.64)):
            K.box((x - 0.07, y, z - 0.45), (x + 0.07, y + 0.17, z + 0.3))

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
            if 9 <= k < 23:
                face((SW, 0.45), (SE, 0.45), z0, z1, k, 0)
                edge((SW, 0.45), (CLAD_S.get(k, SE), 0.45), z0)
            if 9 <= k < 23:
                face((XE - 0.42, ES), (XE - 0.42, EN), z0, z1, k, 1)
                edge((XE - 0.42, CLAD_E.get(k, ES)), (XE - 0.42, EN), z0)
            face((-W + 0.5, WN), (-W + 0.5, WS), z0, z1, k, 1)
            face((NE, DP - 0.45), (NW, DP - 0.45), z0, z1, k, 1)
        if k < 9 or k in CLAD_S:
            cladding(K, k, (0, 0), (1, 0), z0, z1, CLAD_S.get(k, SW), SE)
        if k < 9 or k in CLAD_E:
            cladding(K, k, (XE, 0), (XE, 1), z0, z1, ES, CLAD_E.get(k, EN))
        # floors: grating ring with an open middle, interior railing, stairs
        if k >= 0:
            z = z0 + 0.33
            K.mat("steelD")
            for a, b in (
                ((-W + 0.6, 0.9), (-2.6, DP - 0.6)),
                ((3.2, 0.9), (XE - 0.6, DP - 0.6)),
                ((-2.6, 8.6), (3.2, DP - 0.6)),
            ):
                K.box((*a, z - 0.08), (*b, z))
                for x0, y0, x1, y1 in ((*a, a[0], b[1]), (b[0], a[1], *b)):  # toe boards
                    K.beam((x0, y0, z + 0.08), (x1, y1, z + 0.08), 0.02, 0.16)
            for y in (3.1, 6.2, 9.3):
                K.ibeam((-W + 0.6, y, z - 0.3), (XE - 0.6, y, z - 0.3), 0.25, 0.4)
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
            K.mat("steelD").box((3.2, 4.4, z - 0.08), (4.8, 7.9, z))
            K.mat("steel").box((4.74, 4.4, z - 0.3), (4.8, 7.9, z + 0.1))
            K.beam((4.7, 4.5, z), (4.7, 4.5, z1), 0.12)
            K.beam((4.7, 7.8, z), (4.7, 7.8, z1), 0.12)
            railing(K, [(3.2, 4.4, z), (4.77, 4.4, z), (4.77, 7.9, z), (3.2, 7.9, z)])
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
    for x, y in ((2.8, 3), (2.8, 5.4), (4.9, 3), (4.9, 5.4)):
        K.beam((x, y, base), (x, y, 136), 0.18)
    for z in np.arange(base + 2, 136, 2.7):
        K.beam((2.8, 3, z), (4.9, 3, z), 0.1)
        K.beam((2.8, 5.4, z), (4.9, 5.4, z), 0.1)
        K.beam((2.8, 3, z), (2.8, 5.4, z + 2.7), 0.08)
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
                K.beam((x, y, z + 0.6), (XE - 0.5, y, z + 0.6), 0.16)
    K.mat("white").tube((4.3, 9.9, lev[12] - 1.2), (4.3, 9.9, lev[12] - 0.4), 0.42, 14)
    cable_runs(K, lev)
    carriage(K, 99.4)
    qd_arm(K)
    base_building(K)
    top_deck(K)
    return K.done()
