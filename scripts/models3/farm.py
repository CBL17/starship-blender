"""Tank farm + horizontal-tank pit + buildings between the pad and the road.

Positions come from one least-squares fit of the video (frames 300, 500, 700), the public-domain NOAA aerial
of early 2026 and an oblique aerial of November 2026. That fit puts the ground here about 1 m above the
launch pad (GRADE)."""

import math

import numpy as np

from kit import Kit, V, unit


def vtank(K, x, y, top, r, z0=0.9, legs=True, gn=False, m="white"):
    K.mat(m).tank((x, y, z0), (x, y, top), r, 0.45, 32)
    K.mat("steelD")
    for z in np.arange(z0 + 3, top - 2, 3.05):
        K.lathe((x, y, z - 0.03), (x, y, z + 0.03), [(0, r + 0.015), (1, r + 0.015)], 32, False)
    if legs:
        for i in range(4):
            a = math.pi / 4 + i * math.pi / 2
            K.mat("concD").beam(
                (x + r * 0.8 * math.cos(a), y + r * 0.8 * math.sin(a), 0),
                (x + r * 0.8 * math.cos(a), y + r * 0.8 * math.sin(a), z0 + 1.2),
                0.3,
            )
    K.mat("concL").box((x - r - 0.5, y - r - 0.5, 0), (x + r + 0.5, y + r + 0.5, 0.35))
    K.mat("steel").tube((x, y, top - 0.1), (x, y, top + 0.35), 0.22, 8)
    K.pipe([(x + r + 0.18, y, 0.8), (x + r + 0.18, y, top - 1.2), (x + 0.3, y, top + 0.25)], 0.09, 6)


def crate(K, c, d, z=0, m="white", yaw=0, ribs=True):
    T = K.T.copy()
    K.frame((c[0], c[1], z), yaw)
    K.mat(m).box((-d[0] / 2, -d[1] / 2, 0.12), (d[0] / 2, d[1] / 2, d[2]))
    K.mat("steelD")
    for x in (-d[0] / 2, d[0] / 2):
        for y in (-d[1] / 2, d[1] / 2):
            K.box((x - 0.08, y - 0.08, 0), (x + 0.08, y + 0.08, d[2] + 0.05))
    if ribs:
        K.mat(m)
        n = int(d[0] / 0.32)
        for i in range(n):
            x = -d[0] / 2 + 0.16 + (d[0] - 0.32) * i / max(1, n - 1)
            K.box((x - 0.07, -d[1] / 2 - 0.05, 0.25), (x + 0.07, d[1] / 2 + 0.05, d[2] - 0.15))
    K.T = T


def car(K, x, y, yaw, m="dark", truck=False):
    T = K.T.copy()
    K.frame((x, y, 0), yaw)
    L = 5.6 if truck else 4.6
    prof = [
        (-L / 2, 0.45),
        (L / 2, 0.45),
        (L / 2, 1.0),
        (L / 2 - 1.2, 1.12),
        (L / 2 - 1.9, 1.75),
        (L / 2 - 3.2, 1.8),
    ] + ([(L / 2 - 3.5, 1.1), (-L / 2, 1.1)] if truck else [(-L / 2 + 0.4, 1.6), (-L / 2, 1.0)])
    K.mat(m).extr(prof, -0.92, 0.92, "y")
    K.mat("glass").extr(
        [(L / 2 - 1.25, 1.16), (L / 2 - 1.88, 1.7), (L / 2 - 3.1, 1.74), (L / 2 - 3.1, 1.16)],
        -0.94,
        0.94,
        "y",
    )
    K.mat("black")
    for a in (-L / 2 + 1, L / 2 - 1):
        for s in (-0.8, 0.8):
            K.tube((a, s - 0.12, 0.36), (a, s + 0.12, 0.36), 0.36, 12)
    K.T = T


GRADE = 1.0  # ground level of the farm above the launch pad (z = 0)
WALL_FOOT = 1.7  # ground level along the south face of the blast wall
TANK_R, TANK_Z = 1.65, 4.47  # horizontal tanks: radius, axis height
HEADER_Z = 7.84  # brown header pipes, straight above the tank crowns
UP = V(0, 0, 1)


def horizontal_tank(K, cap, tee, south, north, stubs, saddles):
    """One tank and its header pipe. cap/tee = south/north end of the header.

    south/north = how far the tank runs past those ends; stubs = distances of the risers from the tee."""
    d = unit(tee - cap)
    a = V(-d[1], d[0], 0)
    p, q = cap - d * south + UP * TANK_Z, tee + d * north + UP * TANK_Z
    K.mat("white").tank(p, q, TANK_R, 0.55, 32)
    for t in np.linspace(3.2, np.linalg.norm(q - p) - 3.2, saddles):
        c = p + d * t
        c[2] = 0
        low = [c + a * i - d * j for i, j in ((1.5, 0.3), (-1.5, 0.3), (-1.5, -0.3), (1.5, -0.3))]
        K.mat("concD").hexa(low + [v + UP * (TANK_Z - 0.7) for v in low])
    top = UP * HEADER_Z
    K.mat("pipeB").tube(cap + top, tee + top, 0.34, 14)
    K.mat("steel").tube(cap + top - d * 0.1, cap + top + d * 0.12, 0.5, 16)
    K.tube(tee + top - d * 0.95, tee + top - d * 0.75, 0.48, 16)
    crown = TANK_Z + TANK_R
    for t in stubs:
        c = tee - d * t
        K.mat("pipeB").tube(c + UP * crown, c + top, 0.21, 10)
        K.tube(c + top - d * 0.45, c + top + d * 0.45, 0.4, 14)
        K.mat("steel").tube(c + UP * (crown - 0.06), c + UP * (crown + 0.14), 0.36, 12)


def shed(K, a, b, depth, seed):
    """Open-frame equipment shed, grey roof with black louvres along its south edge.

    a, b = north roof corners."""
    a, b = V(*a, 0), V(*b, 0)
    d = unit(b - a)
    south = V(d[1], -d[0], 0)
    L = np.linalg.norm(b - a)
    roof = 3.82

    def at(u, v, z):
        return a + d * u + south * v + UP * z

    solid = depth * 0.72
    K.mat("grey").slab([at(0, solid, roof), at(L, solid, roof), at(L, 0, roof), at(0, 0, roof)], 0.1)
    bays = max(2, round(L / 2.4))
    K.mat("concL")
    for i in range(1, bays):
        K.beam(at(L * i / bays, 0, roof + 0.02), at(L * i / bays, depth, roof + 0.02), 0.1, 0.06)
    K.mat("black")
    for v in (0, depth):
        K.beam(at(0, v, roof - 0.18), at(L, v, roof - 0.18), 0.16, 0.24)
        for i in range(bays + 1):
            K.beam(at(L * i / bays, v, 0), at(L * i / bays, v, roof - 0.1), 0.18)
    for u in (0, L):
        K.beam(at(u, 0, roof - 0.18), at(u, depth, roof - 0.18), 0.16, 0.24)
        K.beam(at(u, 0, roof - 0.3), at(u, depth, GRADE + 0.2), 0.08)
    for i in range(3):
        v = solid + 0.16 + i * (depth - solid - 0.2) / 3
        K.tube(at(-0.1, v, roof - 0.12), at(L + 0.1, v, roof - 0.12), 0.09, 8)
    # valve and pipe skids under the roof
    rg = np.random.default_rng(seed)
    K.mat("steelD").hexa(
        [
            at(u, v, z)
            for z in (GRADE, GRADE + 0.2)
            for u, v in ((0.2, depth), (L - 0.2, depth), (L - 0.2, 0.2), (0.2, 0.2))
        ]
    )
    n = int(L / 0.75)
    for i in range(n):
        u = 0.6 + (L - 1.2) * i / (n - 1)
        z = GRADE + 1.1 + rg.random() * 1.1
        K.mat(("steel", "dark", "steelD")[rg.integers(3)])
        K.pipe(
            [
                at(u, depth - 0.35, GRADE + 0.2),
                at(u, depth - 0.35, z),
                at(u, 0.5, z),
                at(u, 0.5, GRADE + 0.2),
            ],
            0.09,
            6,
        )
        K.mat("red" if i % 4 == 1 else "dark").tube(
            at(u, depth - 0.35, z - 0.15), at(u, depth - 0.35, z + 0.35), 0.17, 8
        )
    for v, z in ((0.8, 2.9), (depth - 0.6, 2.6)):
        K.mat("steelD").tube(at(0.3, v, z), at(L - 0.3, v, z), 0.13, 8)


def tube_rack(K, a, b, top, across, layers):
    """High-pressure gas tubes stacked on a frame. a, b = north corners, top = height of the highest tube."""
    a, b = V(*a, 0), V(*b, 0)
    d = unit(b - a)
    south = V(d[1], -d[0], 0)
    r = 0.29
    pitch = 2 * r + 0.05
    w = across * pitch
    low = top - layers * pitch
    for i in range(across):
        for j in range(layers):
            c = south * (i + 0.5) * pitch + UP * (top - r - j * pitch)
            K.mat("white").tank(a + c + d * 0.3, b + c - d * 0.3, r, 0.8, 10)
    L = np.linalg.norm(b - a)
    K.mat("concL")
    for t in np.linspace(0.8, L - 0.8, 4):
        for v in (0, w):
            K.beam(a + d * t + south * v, a + d * t + south * v + UP * top, 0.16)
        for z in (low, top + 0.05):
            K.beam(a + d * t + UP * z, a + d * t + south * w + UP * z, 0.16)
    for v in (0, w):
        K.beam(a + south * v + UP * low, b + south * v + UP * low, 0.18, 0.25)


def actuated_valve(K, x, y, yaw, m):
    """Pipe spool with a horizontal pneumatic actuator (the red and orange cylinders)."""
    K.frame((x, y, GRADE), yaw)
    K.mat(m).tube((-1.1, 0, 1.15), (0.15, 0, 1.15), 0.21, 12)
    K.cbox((0.45, 0, 1.15), (0.6, 0.5, 0.55))
    K.tube((0.75, 0, 1.15), (1.15, 0, 1.15), 0.27, 12)
    K.mat("steel").tube((0.45, 0, 0.2), (0.45, 0, 0.9), 0.24, 10)
    K.tube((0.45, -0.7, 0.55), (0.45, 0.7, 0.55), 0.2, 10)
    K.mat("pipeB").pipe([(0.45, 0.7, 0.55), (1.5, 0.7, 0.55), (1.5, 0.7, 1.4)], 0.17, 8)
    K.frame()


def pit(K):
    """5 + 6 horizontal tanks with their header pipes, manifolds, white return pipes and valve skids."""
    caps = [V(18.92 + 3.75 * k, 68.4 + 0.817 * k, 0) for k in range(5)]
    tees = [V(13.63 + 3.8 * k, 95.1 + 0.78 * k, 0) for k in range(5)]
    for c, t in zip(caps, tees):
        horizontal_tank(K, c, t, 5.3, 5.95, (0.8, 6.8, 13.1, 19.4, 25.7), 6)
    west = tees
    caps = [V(44.52 + 3.778 * k, 81.19 + 0.79 * k, 0) for k in range(6)]
    tees = [V(41.38 + 3.732 * k, 96.93 + 0.844 * k, 0) for k in range(6)]
    for k, (c, t) in enumerate(zip(caps, tees)):
        horizontal_tank(K, c, t, 7.2, 2.75, (1.0, 4.9, 10.2, 15.4) if k < 4 else (2.6, 5.2, 10.5, 15.6), 4)
    # north manifolds: bank A and B1-B3 drop to the skid between the banks, B4-B6 to the east skid
    h = HEADER_Z
    for end, drop, tap in (
        ((12.7, 94.9), (32.31, 98.5), west),
        ((49.68, 98.87), (38.31, 95.98), tees[:3]),
        ((52.25, 99.35), (63.19, 101.76), tees[3:]),
    ):
        e, g = V(*end, h), V(*drop, h)
        d = unit(g - e)
        K.mat("pipeB").pipe([e, g, V(*drop, GRADE + 0.5)], 0.37, 14, 3)
        K.mat("steel").tube(e - d * 0.1, e + d * 0.12, 0.54, 16)
        K.tube(V(*drop, GRADE + 0.8), V(*drop, GRADE + 1.0), 0.54, 16)
        K.tube(g - d * 1.7, g - d * 1.5, 0.52, 16)
        for t in tap:
            K.mat("pipeB").tube(t + UP * h - d * 0.55, t + UP * h + d * 0.55, 0.43, 14)
    # thin vapour lines across the crowns
    for a, b in (((44.0, 78.4), (64.6, 82.9)), ((12.2, 98.6), (28.9, 102.0))):
        a, b = V(*a, 6.95), V(*b, 6.95)
        K.mat("pipeB").tube(a, b, 0.09, 8)
        for i in range(6):
            c = a + (b - a) * (i + 0.24) / 5.45
            K.beam(c - UP * 0.95, c, 0.12)
    # white return pipes: two twins run low from the wall, arch over at about 8.7 m, then dive to a low run
    # under the nearest tank of each bank. Shape from two aerials, arch height and place from the video.
    K.mat("white")
    for east, north, dive, tank in (
        (0, 0, (34.75, 83.4, 1.8), (31.9, 82.6)),
        (1.8, 1.3, (36.9, 84.5, 2.7), (43.5, 86.2)),
    ):
        arch = [(39.7, 64.6, 2.3), (37.5, 72.2, 2.3), (36.7, 77.3, 8.7), (36.5, 77.9, 8.7)]
        arch = [(x + east, y + north, z) for x, y, z in arch]
        K.pipe([*arch, dive, (*tank, dive[2]), (*tank, 3.6)], 0.7, 20, 2.6)
    # third, thinner pipe: stays low beside the first tank of bank B and turns under it
    K.pipe([(44.8, 65.8, 2.25), (40.65, 82.6, 2.25), (43.6, 84.6, 2.25), (43.6, 84.6, 3.6)], 0.55, 16, 3)
    # valve skids and grey bottles
    for x, y, yaw, m in (
        (33.2, 97.0, 11, "red"),
        (33.6, 95.4, 11, "yellow"),
        (33.8, 94.4, 11, "yellow"),
        (33.0, 90.2, 78, "red"),
        (34.4, 90.6, 78, "red"),
        (36.9, 92.0, 78, "yellow"),
        (37.8, 92.3, 78, "red"),
        (64.3, 100.8, 11, "red"),
        (64.6, 99.4, 11, "red"),
        (64.9, 98.2, 11, "yellow"),
    ):
        actuated_valve(K, x, y, yaw, m)
    for x, y in ((32.5, 100.6), (35.7, 91.8), (65.4, 102.6)):
        K.mat("grey").tank((x, y, GRADE + 0.2), (x, y, GRADE + 2.6), 0.36, 0.7, 14)
    K.mat("pipeB").pipe([(34.8, 89.6, GRADE + 0.7), (40.4, 90.9, GRADE + 0.7), (42.4, 91.3, 3.2)], 0.3, 10)
    K.pipe([(64.4, 96.9, GRADE + 0.7), (62.6, 95.0, GRADE + 0.7), (61.6, 94.8, 3.2)], 0.3, 10)


def blast_wall(K):
    """Concrete wall south of the pit; its west end is chamfered."""
    top = 9.95
    W = [(-9.5, 59.0), (-5.8, 55.3), (67.8, 70.0)]
    for a, b in zip(W, W[1:]):
        a, b = V(*a, 0), V(*b, 0)
        d = unit(b - a)
        o = V(d[1], -d[0], 0)
        L = np.linalg.norm(b - a)
        K.mat("conc").beam(a + UP * (top - 0.1) / 2, b + UP * (top - 0.1) / 2, 0.7, top - 0.1)
        n = max(1, round(L / 3))
        K.mat("concL").panels(
            [
                a + o * 0.36 + UP * WALL_FOOT,
                b + o * 0.36 + UP * WALL_FOOT,
                b + o * 0.36 + UP * top,
                a + o * 0.36 + UP * top,
            ],
            2,
            n,
            0.1,
            0.035,
            0.02,
            2,
        )
        K.mat("conc")
        for i in range(n + 1):
            c = a + (b - a) * i / n - o * 0.7
            K.beam(c, c + UP * (top - 1.2), 0.35, 0.9)


def grade(K):
    """The farm's raised ground, sloping down to the pad on every side."""
    top = [
        (-6, 53.5, WALL_FOOT),
        (69, 68.5, WALL_FOOT),
        (74, 80, GRADE),
        (74, 127, GRADE),
        (4, 116, GRADE),
        (-2, 80, GRADE),
    ]
    foot = [(-9, 41), (74, 56), (86, 78), (86, 138), (0, 127), (-14, 80)]
    n = len(top)
    skirt = [(i, i + n, (i + 1) % n + n, (i + 1) % n) for i in range(n)]
    K.mat("pad").add(top + [(*p, -0.03) for p in foot], [(0, 1, 2, 5), (5, 2, 3, 4)] + skirt)


def main_rack(K):
    """Two-level east-west pipe rack behind the sheds.

    A black box truss with lagged pipes on top and a tier of small pipes in front."""
    a, b = V(29.8, 107.35, 0), V(63.8, 114.6, 0)
    d = unit(b - a)
    north = V(-d[1], d[0], 0)
    L = np.linalg.norm(b - a)
    low, high, w = 3.6, 5.6, 2.4

    def at(u, v, z):
        return a + d * u + north * v + UP * z

    K.mat("black").truss(
        (at(0, 0, high), at(L, 0, high)),
        (at(0, w, high), at(L, w, high)),
        (at(0, 0, low), at(L, 0, low)),
        (at(0, w, low), at(L, w, low)),
        15,
        0.24,
        0.14,
    )
    for u in (0.4, 5.6, 11.2, 18.6, 25.6, L - 0.4):
        for v in (-0.3, w):
            K.mat("black").beam(at(u, v, 0), at(u, v, low), 0.3)
            K.mat("concL").beam(at(u, v, GRADE - 0.1), at(u, v, GRADE + 0.12), 0.7)
    for z, pipes in (
        (high, ((0.3, 0.3, "black"), (0.95, 0.17, "pipeB"), (1.35, 0.14, "tan"), (2.0, 0.34, "black"))),
        (low, ((0.5, 0.24, "dark"), (1.1, 0.16, "pipeB"), (1.8, 0.28, "black"))),
    ):
        for v, r, m in pipes:
            z0 = z + 0.12 + r
            K.mat(m).tube(at(-0.6, v, z0), at(L + 0.4, v, z0), r, 12)
            for u in np.arange(2.0 + v, L - 1, 5.3):
                K.mat("pipeB" if m == "black" else "steelD").tube(
                    at(u, v, z0), at(u + 0.9, v, z0), r + 0.05, 12
                )
    for u in (17.5, 19.0, 23.0, 27.4, 31.2):  # white lagging on the big pipe
        K.mat("white").tube(at(u, 0.3, high + 0.42), at(u + 0.8, 0.3, high + 0.42), 0.36, 12)
    for v, z in ((-1.1, 3.75), (-0.8, 3.45)):
        K.mat("pipeB").tube(at(-0.6, v, z), at(L + 0.6, v, z), 0.11, 8)
    for i in range(16):
        K.mat("steelD").beam(at(L * i / 15, 0, 3.6), at(L * i / 15, -1.25, 3.6), 0.1)
    for u in np.arange(3.5, L, 6.2):  # expansion loops
        K.mat("tan").pipe(
            [at(u, -1.1, 3.8), at(u, -1.1, 4.7), at(u + 0.6, -1.1, 4.7), at(u + 0.6, -1.1, 3.8)], 0.07, 6
        )
    # feeds from the vertical tanks, pump skids and a finned panel north of the rack
    for x, y in ((36.96, 116.15), (55.72, 120.57)):
        p = V(x, y, 0) - north * 1.5
        K.mat("black").pipe(
            [p + UP * 2.2, p + UP * 6.9, p - north * 2.4 + UP * 6.9, p - north * 2.4 + UP * 6.1], 0.24, 10
        )
    for x, y in ((42.2, 116.7), (47.0, 117.7)):
        K.frame((x, y, GRADE), 11)
        K.mat("black")
        for s in (-1.5, 1.5):
            for t in (-1.2, 1.2):
                K.beam((s, t, 0), (s, t, 2.6), 0.14)
            K.beam((s, -1.2, 2.6), (s, 1.2, 2.6), 0.14)
            K.beam((s, -1.2, 0.2), (s, 1.2, 2.5), 0.1)
            K.beam((-1.5, s * 0.8, 2.6), (1.5, s * 0.8, 2.6), 0.14)
        K.mat("dark").tube((-2.1, -0.4, 0), (-2.1, -0.4, 3.6), 0.4, 14)
        for t in (-0.6, 0.5):
            K.mat("steel").tube((-0.9, t, 0.7), (0.9, t, 0.7), 0.3, 12)
            K.mat("pipeB").pipe([(0.9, t, 0.7), (1.2, t, 0.7), (1.2, t, 1.7), (-1.2, t, 1.7)], 0.13, 8)
        K.frame()
    K.mat("steelD").slab(
        [(58.0, 119.9, 1.2), (58.6, 122.7, 1.2), (58.6, 122.7, 3.6), (58.0, 119.9, 3.6)], 0.12
    )


def build():
    K = Kit("GRP_farm")
    up = UP
    grade(K)
    for x, y, t, r in (
        (31.68, 114.95, 22.8, 1.73),
        (36.96, 116.15, 22.8, 1.73),
        (51.1, 119.27, 17.2, 1.4),
        (55.72, 120.57, 17.2, 1.4),
    ):
        vtank(K, x, y, t, r, 1.5)
        K.mat("concL").box((x - r - 0.5, y - r - 0.5, 0), (x + r + 0.5, y + r + 0.5, GRADE + 0.3))
    pit(K)
    blast_wall(K)
    main_rack(K)
    shed(K, (29.69, 106.02), (39.04, 107.7), 3.45, 1)
    shed(K, (43.4, 108.77), (48.35, 109.67), 3.1, 2)
    shed(K, (57.43, 111.72), (64.37, 113.2), 3.4, 3)
    tube_rack(K, (14.7, 114.0), (25.8, 116.1), 6.7, 5, 3)
    tube_rack(K, (15.6, 109.9), (26.7, 112.0), 5.6, 5, 3)
    tube_rack(K, (62.1, 121.3), (73.3, 123.4), 5.4, 5, 3)
    # rack west of the pit
    K.mat("black").rack((-6.3, 75, 0), (-8.6, 113, 0), 6.4, [3.2, 5.9, 8.4], 5.4, 0.36, 7, 0.42, 3)
    # white-panel building with the recessed, chamfered window bay, fitted to frames 300, 500, 700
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
    K.mat("concL").prism(lo, -0.7, 5.4)
    K.prism(hi, 5.4, 8.15)
    K.prism(lo, 8.15, 10.1)
    K.mat("white").prism(
        [(x + (0.15 if x < 60 else -0.15), y + (0.15 if y < 165 else -0.15)) for x, y in lo], 10.1, 10.25
    )
    for a, b in zip(lo, lo[1:] + lo[:1]):
        K.mat("white").beam((*a, 10.3), (*b, 10.3), 0.35, 0.45)
    K.mat("glass")
    G = [(56.5, 153.6), (60.4, 157.75), (79.6, 160.75), (85.7, 157.95)]
    for a, b in zip(G, G[1:]):
        K.slab([(*a, 5.5), (*b, 5.5), (*b, 8.1), (*a, 8.1)], 0.15)
    a, b = V(*G[2], 0), V(*G[3], 0)
    o = V(-0.1, -0.25, 0)
    K.mat("concL").add(
        [a + o + up * 5.4, b + o + up * 5.4, b + o + up * 8.15, a + up * 5.4, b + up * 5.4, b + up * 8.15],
        [(0, 1, 2), (5, 4, 3), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)],
    )
    K.mat("black")
    for i in range(18):
        t = i / 17
        p = V(60.4, 157.7, 0) * (1 - t) + V(80, 160.7, 0) * t
        K.beam(p + up * 5.4, p + up * 8.15, 0.32, 0.2)
    K.mat("white").rail([(57, 153.95, 5.4), (82, 157.55, 5.4)], 1.1, 0.05, 1.6, 3)
    K.mat("dark").slab([(58, 153.3, -0.7), (66, 154.55, -0.7), (66, 154.55, 3.5), (58, 153.3, 3.5)], 0.3)
    K.beam((57.5, 152.9, 3.7), (66.5, 154.3, 3.7), 1.2, 0.35)
    K.box((73.5, 155.6, 0.6), (75, 156.1, 2.0))
    K.mat("grey").box((86.4, 157.7, 0.8), (87.6, 158.3, 2.0))
    K.box((59, 153, -0.7), (62, 153.7, 3.2))

    def P(a, b, n):
        return [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(n + 1)]

    for p in P((44, 151.9), (55, 153.1), 6) + P((82, 157.2), (94, 159.2), 6):
        K.mat("conc").beam((p[0], p[1] - 0.02, -0.7), (p[0], p[1] - 0.02, 10), 0.05)
    # dark gabled shed with AC units along both sides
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
    # low grey-roofed control building with parapet rail, black transformer cubes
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
        K.mat("dark").box((x - 0.6, -5.0, 0), (x + 0.6, -4.85, 2.3))
    for x in (0.5, 6.7):
        K.mat("black").box((x - 2.3, -7.6, 0), (x + 2.3, -5.4, 3.4))
        K.mat("steelD").box((x - 2.1, -7.7, 0.4), (x + 2.1, -7.55, 3))
    K.frame()
    for c, d in (
        ((1, 136.6), (6, 3.4, 3.6)),
        ((1.2, 132.2), (3.5, 3, 3.2)),
        ((-7, 137), (8, 6, 4.6)),
        ((-6, 127.8), (8.5, 6.2, 4.6)),
        ((-7.5, 150.5), (4.5, 9, 4.2)),
    ):
        crate(K, c, d, 0, "black" if d[2] < 4.3 else "roof", 8, False)
        K.mat("steelD").cbox((c[0], c[1], d[2] + 0.35), (2, 1.6, 0.6))
    # dark paving patches east of the pit, on the slope down from the farm
    for q in (
        ((74.7, 97.7), (84.9, 102.1), (84.0, 109.3), (74.1, 105.4)),
        ((84.6, 100.1), (97.3, 101.5), (97.6, 105.4), (84.4, 104.0)),
    ):
        K.mat("concD").slab(
            [(x, y, max(0.0, GRADE - (x - 74) / 12 * (GRADE + 0.03)) + 0.03) for x, y in q], 0.05
        )
    for x, y, a, m, t in (
        (46.4, 139, 85, "white", 1),
        (49.6, 138.6, 85, "white", 1),
        (38.4, 156.4, 95, "dark", 0),
    ):
        car(K, x, y, a, m, t)
    for i in range(5):  # bollards by the building's east corner
        x, y = 91.1 + 0.7 * i, 156.3 - 2.4 * i
        K.mat("dark").tube((x, y, 0), (x, y, 1.3), 0.16, 8)
    for x, y in ((96.6, 150.4), (97.6, 151.0), (98.5, 150.9)):
        K.mat("white").tube((x, y, 0), (x, y, 1.4), 0.18, 8)
    return K.done()
