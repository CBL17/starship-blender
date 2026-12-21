"""The propellant pump farm east of the building: two pump rows, pipes, heat exchangers and storage tanks.

Sources, in order of trust:
- target video, frames 1, 150 and 300 (12 Dec 2026): row direction, spacing, lamp posts, frosted units
- RGV flyover "Production Ramping QUICK!!" (youtube.com/watch?v=Rt7zBN98VUQ):
  1230 s and 1243 s show 30 Nov 2026, 1250 s shows 7 Dec 2026
- NOAA aerial, early 2026: plan position of the rows, vessels and valve skids
The camera of the 1230 s still was solved together with the other two; repeated parts agree within about
3 px in a 2912 px wide frame.

30 Nov: the nitrogen supply pipe of the booster heat exchanger was out and its exhaust manifold in pieces.
7 Dec: everything was back, with four new capped flanges on the manifold. That state is modelled here."""

import math

import numpy as np

from farm import crate, vtank
from kit import Kit, V, unit

PAD = 1.3  # top of the concrete pad
Z_HIGH, Z_LOW = 6.3, 4.2  # discharge (south) deck and suction (north) deck
Z_SUCTION, Z_DISCHARGE = 5.6, 7.1  # pipe centres


def flange(K, p, q, r, n=14):
    """Bolted flange pair where a pipe of radius r crosses from p to q (two points close together)."""
    p, q = V(*p), V(*q)
    for a, b in ((0, 0.42), (0.58, 1)):
        K.tube(p + (q - p) * a, p + (q - p) * b, r * 1.5, n)


def blind(K, p, d, r):
    """Capped pipe end at p; d points out of the pipe."""
    p, d = V(*p), unit(V(*d))
    K.tube(p - d * 0.16, p, r * 1.45, 16)
    K.tube(p + d * 0.02, p + d * 0.14, r * 1.45, 16)


def actuated_valve(K, c, d, r, length=2.3, ra=0.2, side=0.42, up=0.5, back=False):
    """Butterfly valve at c on a pipe along d; its red pneumatic cylinder lies beside and above the pipe."""
    c, d = V(*c), unit(V(*d))
    s = V(d[1], -d[0], 0)
    K.mat("steel").tube(c - d * 0.2, c + d * 0.2, r * 1.3, 14)
    for t in (-0.27, 0.27):
        K.tube(c + d * (t - 0.05), c + d * (t + 0.05), r * 1.6, 14)
    a = c + s * side + V(0, 0, up)
    K.mat("steelD").beam(c + V(0, 0, r), c + V(0, 0, up + 0.1), 0.14)
    K.beam(c + V(0, 0, up), a, 0.16)
    e = d if back else -d
    K.mat("red").beam(a - e * 0.32, a + e * 0.42, ra * 2.5, ra * 2.7)
    K.tube(a + e * 0.42, a + e * (length - 0.32), ra, 12)
    K.tube(a + e * (length - 0.4), a + e * (length - 0.28), ra * 1.18, 12)
    K.tube(a - e * 0.45, a - e * 0.32, ra * 0.9, 10)


def jacketed(K, pts, r, pitch=1.35, body="black"):
    """Black-jacketed cold pipe with bright clamp bands."""
    K.mat(body).pipe(pts, r, 14)
    K.mat("steel")
    for a, b in zip(pts, pts[1:]):
        a, b = V(*a), V(*b)
        length = np.linalg.norm(b - a)
        d = (b - a) / length
        for t in np.arange(0.7, length - 0.4, pitch):
            K.lathe(a + d * (t - 0.09), a + d * (t + 0.09), [(0, r * 1.07), (1, r * 1.07)], 14, False)


def deck(K, x0, x1, y0, y1, z, depth=0.4):
    """Steel deck of planks along y on a frame of beams; no supports."""
    K.mat("steelD")
    m = max(1, round((x1 - x0) / 0.62))
    w = (x1 - x0) / m
    for i in range(m):
        K.box((x0 + i * w + 0.02, y0, z - 0.06), (x0 + (i + 1) * w - 0.02, y1, z))
    K.mat("black")
    for y in (y0 + 0.1, (y0 + y1) / 2, y1 - 0.1):
        K.beam((x0, y, z - 0.06 - depth / 2), (x1, y, z - 0.06 - depth / 2), 0.2, depth)
    for x in np.linspace(x0 + 0.1, x1 - 0.1, max(2, round((x1 - x0) / 4) + 1)):
        K.beam((x, y0, z - 0.06 - depth / 2), (x, y1, z - 0.06 - depth / 2), 0.2, depth)


def cross(K, a, b, z0, z1, w=0.12):
    """X brace between two upright legs standing at a and b."""
    K.beam((*a, z0), (*b, z1), w)
    K.beam((*b, z0), (*a, z1), w)


def pump_unit(K, x, big, cold, light=False):
    """One pump and its lines. y = 0 at the motor; the suction side is +y (north), the discharge side is -y.

    big: wide grey motors (north row); the south row has thin black ones. cold: frosted in the video."""
    line = "frost" if cold else "steel"
    zs, zd = Z_SUCTION, Z_DISCHARGE
    # suction: up through the low deck, actuated valve, strainer, S-bend up to the pump
    K.mat("concL").tube((x, 8.5, Z_LOW), (x, 8.5, Z_LOW + 0.05), 0.52, 18)
    K.mat("steel").pipe([(x, 8.5, Z_LOW - 1.6), (x, 8.5, zs), (x, 5.8, zs)], 0.27, 12)
    flange(K, (x, 8.5, Z_LOW + 0.12), (x, 8.5, Z_LOW + 0.36), 0.27)
    actuated_valve(K, (x, 6.75, zs), (0, -1, 0), 0.27)
    flange(K, (x, 6.12, zs), (x, 5.96, zs), 0.27)
    K.mat("steel").lathe(
        (x, 5.4, Z_LOW + 0.25),
        (x, 5.4, Z_LOW + 1.95),
        [(0, 0.2), (0.12, 0.44), (0.8, 0.44), (0.8, 0.56), (0.92, 0.56), (0.92, 0.5), (1, 0.3)],
        18,
    )
    K.tube((x, 5.4, Z_LOW + 1.95), (x, 5.4, Z_LOW + 2.03), 0.1, 8)
    K.mat("black")
    for a in (-0.38, 0.38):
        for b in (-0.3, 0.3):
            K.beam((x + a, 5.4 + b, Z_LOW), (x + a, 5.4 + b, Z_LOW + 0.9), 0.08)
    K.mat("steel").pipe([(x, 5, 5.15), (x, 3.65, 5.15), (x, 3.65, zd), (x, 0.4, zd)], 0.27, 12)
    flange(K, (x, 4.72, 5.15), (x, 4.52, 5.15), 0.27)
    flange(K, (x, 1.05, zd), (x, 0.85, zd), 0.27)
    K.mat("black").tube((x, 3.65, 6.08), (x, 3.65, 6.26), 0.33, 12)
    K.cbox((x, 2.42, zd + 0.36), (1.0, 0.12, 0.1))
    for a in (-0.42, 0.42):
        K.beam((x + a, 2.3, Z_HIGH), (x + a, 2.42, zd + 0.36), 0.09)
    for y in (7.7, 5.0):
        K.beam((x, y, Z_LOW), (x, y, 5.2), 0.12)
    # pump: base plate over the opening in the deck, barrel, motor
    K.mat("rust").box((x - 0.9, -0.95, Z_HIGH), (x + 0.9, 0.95, Z_HIGH + 0.12))
    K.mat("black")
    K.rail([(x - 1.0, 1.05, Z_HIGH), (x - 1.0, -1.1, Z_HIGH)], 1.0, 0.03, 1.1)
    r, z0, z1 = (0.8, 8.55, 11.3) if big else (0.4, 8.5, 11.12)
    barrel = 0.52 if big else 0.36
    K.mat(line).tube((x, 0, Z_HIGH + 0.12), (x, 0, z0 - 0.1), barrel, 16)
    K.mat("steel")
    for z in (Z_HIGH + 0.2, zd + 0.62, z0 - 0.14):
        K.tube((x, 0, z - 0.07), (x, 0, z + 0.07), barrel * 1.35, 16)
    if big:
        for k in range(6):
            a = k * math.pi / 3 + 0.3
            K.beam(
                (x + 0.68 * math.cos(a), 0.68 * math.sin(a), Z_HIGH + 0.1),
                (x + 0.68 * math.cos(a), 0.68 * math.sin(a), z0),
                0.07,
            )
    body = "black" if not big else "grey" if light else "steelD"
    prof = [(0, 0.86), (0.03, 1), (0.7, 1), (0.7, 1.04), (0.73, 1.04), (0.73, 1), (0.95, 0.99), (1, 0.93)]
    K.mat(body).lathe((x, 0, z0), (x, 0, z1), [(u, r * v) for u, v in prof], 22)
    K.mat("steelD" if big else "steel").tube((x, 0, z1), (x, 0, z1 + 0.05), r * 0.88, 18)
    K.tube((x, 0, z1 + 0.05), (x, 0, z1 + 0.13), 0.07, 6)
    K.mat("dark").cbox((x + 0.25, -r - 0.14, z0 + 0.95), (0.5, 0.34, 0.9))
    K.pipe([(x + 0.25, -r - 0.14, z0 + 0.6), (x + 0.25, -r - 0.14, Z_HIGH)], 0.05, 6)
    # discharge: actuated valve, spool, check valve with a bolted cover, tee into the header
    K.mat(line).pipe([(x, -0.3, zd), (x, -6.2, zd)], 0.24, 12)
    K.tube((x, -3.4, zd), (x, -5.0, zd), 0.31, 14)
    flange(K, (x, -0.68, zd), (x, -0.86, zd), 0.24)
    actuated_valve(K, (x, -1.75, zd), (0, 1, 0), 0.24, 1.3, 0.17, 0.05, 0.92)
    K.mat("steel")
    flange(K, (x, -3.08, zd), (x, -3.28, zd), 0.25)
    flange(K, (x, -5.08, zd), (x, -5.26, zd), 0.25)
    K.tube((x, -5.74, zd - 0.42), (x, -5.74, zd + 0.3), 0.36, 14)
    K.tube((x, -5.74, zd + 0.3), (x, -5.74, zd + 0.42), 0.45, 18)
    for k in range(10):
        a = k * math.pi / 5
        K.cbox((x + 0.38 * math.cos(a), -5.74 + 0.38 * math.sin(a), zd + 0.46), (0.07, 0.07, 0.08))
    K.mat("black").tube((x, -6.2, zd), (x, -6.9, zd), 0.25, 12)
    K.mat(line).pipe(
        [(x + 0.5, -0.9, zd), (x + 0.62, -1.3, zd), (x + 0.62, -5.0, zd), (x + 0.2, -5.4, zd)], 0.09, 8
    )
    K.mat("steelD").pipe(
        [(x - 0.55, 0.6, zd + 0.3), (x - 0.55, -4.6, zd + 0.3), (x - 0.55, -4.6, Z_HIGH)], 0.04, 6
    )
    for y in (-2.6, -4.6):
        K.mat("black").beam((x, y, Z_HIGH), (x, y, zd - 0.2), 0.12)
        K.beam((x - 0.35, y, zd - 0.32), (x + 0.75, y, zd - 0.32), 0.1)
    # lamp post and the open frame beside it
    K.beam((x + 1.49, -1.76, Z_HIGH), (x + 1.49, -1.76, 11.9), 0.13)
    K.beam((x + 0.8, -1.76, 11.8), (x + 2.18, -1.76, 11.8), 0.07)
    K.beam((x + 1.49, -2.3, 11.6), (x + 1.49, -1.2, 11.6), 0.07)
    K.mat("white")
    for a in (-0.42, 0.42):
        K.cbox((x + 1.49 + a, -1.76, 11.92), (0.68, 0.42, 0.14))
    K.mat("black")
    for y in (-3.3, -4.5):
        K.beam((x + 1.7, y, Z_HIGH), (x + 1.7, y, Z_HIGH + 1.25), 0.09)
    K.beam((x + 1.7, -3.3, Z_HIGH + 1.25), (x + 1.7, -4.5, Z_HIGH + 1.25), 0.09)
    K.beam((x + 1.7, -3.3, Z_HIGH + 0.6), (x + 1.7, -4.5, Z_HIGH + 0.6), 0.09)


def pump_row(K, o, yaw, n, pitch, big):
    """One row of n pumps. o = motor of the west-most unit, x runs east along the row, z is absolute."""
    K.frame((*o, 0), yaw)
    xe = (n - 1) * pitch + 3.0
    mid = 3.5 * pitch  # units 0-3 feed the west header, the rest the east one
    deck(K, -1.7, xe, 2.0, 10.2, Z_LOW)
    deck(K, -1.4, xe, -2.1, 2.3, Z_HIGH)
    deck(K, -2.1, mid, -7.75, -2.1, Z_HIGH)
    deck(K, mid, xe, -8.5, -2.1, Z_HIGH)
    K.mat("black")
    K.rail([(-1.7, 2.6, Z_LOW), (-1.7, 10.15, Z_LOW), (xe, 10.15, Z_LOW), (xe, 2.6, Z_LOW)], 1.1, 0.03, 2)
    K.rail(
        [(xe, 2.25, Z_HIGH), (-1.35, 2.25, Z_HIGH), (-1.35, -2.1, Z_HIGH), (-2.05, -2.1, Z_HIGH)],
        1.1,
        0.03,
        2,
    )
    K.rail(
        [(-2.05, -2.1, Z_HIGH), (-2.05, -7.7, Z_HIGH), (mid, -7.7, Z_HIGH), (mid, -8.45, Z_HIGH)],
        1.1,
        0.03,
        2,
    )
    K.rail([(mid, -8.45, Z_HIGH), (xe, -8.45, Z_HIGH), (xe, 2.25, Z_HIGH)], 1.1, 0.03, 2)
    # discharge headers: the west one steps outside the east one, which starts with a blind flange
    zh = Z_DISCHARGE
    west = [(-1.3, -7.2, zh), (13.7, -7.2, zh), (16.6, -8.0, zh), (xe + 2, -8.0, zh)]
    jacketed(K, west, 0.3)
    jacketed(K, [(14.75, -6.9, zh), (xe + 2, -6.9, zh)], 0.3)
    K.mat("steel")
    blind(K, (-1.36, -7.2, zh), (-1, 0, 0), 0.3)
    blind(K, (14.7, -6.9, zh), (-1, 0, 0), 0.3)
    K.mat("black")
    for i in range(n):
        x = i * pitch
        pump_unit(K, x, big, i >= 4, big and i == 1)
        # trestle under the discharge deck: pairs of legs with X bracing, straight from the 1230 s still
        a, b = x - 1.37, x + 0.75
        K.mat("black")
        ys = (1.35, -0.75, -2.5, -7.5)
        top = Z_HIGH - 0.45
        for u in (a, b):
            for y in ys:
                K.beam((u, y, PAD), (u, y, top), 0.26 if y < 0 else 0.32)
                K.cbox((u, y, PAD + 0.04), (0.5, 0.5, 0.08))
        for y in (1.35, -7.5):
            cross(K, (a, y), (b, y), PAD + 0.3, top - 0.2, 0.13)
            K.beam((a, y, 3.75), (b, y, 3.75), 0.13)
        cross(K, (a, -2.5), (a, -7.5), PAD + 0.3, top - 0.2, 0.13)
        cross(K, (a, 1.35), (a, -0.75), PAD + 0.3, top - 0.2, 0.14)
        K.beam((a, -2.5, 3.75), (a, -7.5, 3.75), 0.13)
        if i < n - 1:
            cross(K, (b, -7.5), (b + pitch - 2.12, -7.5), PAD + 0.3, top - 0.2, 0.1)
        # low deck: legs and saddles
        for y in (9.2, 5.6):
            K.beam((x - 0.57, y, PAD), (x - 0.57, y, Z_LOW - 0.45), 0.24)
        cross(K, (x - 0.57, 9.2), (x - 0.57, 5.6), PAD + 0.2, Z_LOW - 0.5, 0.1)
        # suction branch from the header under the deck
        K.mat("steel").pipe([(x, 8.5, Z_LOW - 1.5), (x, 8.5, 2.3), (x, 2.6, 2.3)], 0.27, 10)
    K.mat("steel")
    for y, z, r in ((2.1, 2.2, 0.36), (3.4, 3.1, 0.3)):  # suction headers, blind ends seen at the west end
        K.pipe([(-1.3, y, z), (xe + 3, y, z)], r, 14)
        blind(K, (-1.35, y, z), (-1, 0, 0), r)
    K.frame()


def vessel(K, a, b, r, z, legs=(0.22, 0.78), mat="steel", nozzles=4, rn=0.14):
    """Horizontal pressure vessel from a to b (extreme ends, plan) with seams, saddles and top nozzles."""
    a, b = V(*a, z), V(*b, z)
    d = b - a
    K.mat(mat).tank(a, b, r, 0.55, 24)
    for t in np.linspace(0.12, 0.88, 4):
        K.lathe(a + d * (t - 0.004), a + d * (t + 0.004), [(0, r * 1.012), (1, r * 1.012)], 24, False)
    s = unit(V(-d[1], d[0], 0))
    for t in legs:
        c = a + d * t
        K.mat("black").beam(c - s * r * 0.8 - V(0, 0, z - PAD), c - s * r * 0.8, 0.26)
        K.beam(c + s * r * 0.8 - V(0, 0, z - PAD), c + s * r * 0.8, 0.26)
        K.beam(c - s * r * 0.8 - V(0, 0, r * 0.75), c + s * r * 0.8 - V(0, 0, r * 0.75), 0.24)
    out = []
    for t in np.linspace(0.2, 0.8, nozzles):
        c = a + d * t
        top = c + V(0, 0, r + 0.55)
        K.mat("steel").tube(c + V(0, 0, r * 0.9), top, rn, 10)
        K.tube(c + V(0, 0, r + 0.18), c + V(0, 0, r + 0.28), rn * 1.8, 10)
        out.append(top)
    return out


def tube_bank(K, first, step, length, n, z, r, yaw):
    """n parallel tan exchanger shells, each with its own top header pipe on four nozzles."""
    a = math.radians(yaw)
    d = V(-math.sin(a), math.cos(a)) * length
    for i in range(n):
        p = V(*first) + V(*step) * i
        tops = vessel(K, p, p + d, r, z, mat="tan")
        s, e = tops[0], tops[-1]
        u = unit(e - s)
        K.mat("steel").pipe([s - u * 1.1, e + u * 1.0, e + u * 1.0 - V(0, 0, 1.3)], 0.2, 10)
        blind(K, s - u * 1.12, -u, 0.2)
        for t in (0.35, 0.7):
            c = s + (e - s) * t
            flange(K, c - u * 0.1, c + u * 0.1, 0.2, 12)


def exchangers(K):
    """Heat exchangers east of the rows. Vessel ends come from the 1230 s still and the NOAA aerial."""
    yaw = 13.8
    tube_bank(K, (142.6, 166.3), (2.2, 0.55), 8.2, 4, 3.6, 0.85, yaw)
    tube_bank(K, (157.0, 134.1), (2.1, 0.53), 7.7, 4, 3.8, 0.9, yaw)
    # two grey vessels of the northern group
    big = vessel(K, (162.0, 150.9), (160.6, 161.2), 1.35, 4.8, mat="steel", nozzles=3, rn=0.22)
    vessel(K, (147.8, 150.9), (147.0, 157.8), 1.2, 4.4, mat="steel", nozzles=2)
    # 0.6 m vent line: along the top of the big vessel, over to the heater tower
    z = 8.4
    for t in big:
        K.mat("steel").tube(t - V(0, 0, 0.2), (t[0], t[1], z), 0.22, 10)
    run = [(159.4, 161.6, z), (160.6, 149.6, z), (145.0, 145.4, z), (143.6, 147.2, z), (143.2, 149.2, z)]
    K.mat("steel").pipe(run, 0.42, 16)
    blind(K, (159.4, 161.7, z), (0, 1, 0), 0.42)
    a, b = V(*run[1]), V(*run[2])
    for t in (0.06, 0.5, 0.94):
        c = a + (b - a) * t
        u = unit(b - a)
        K.mat("steel")
        flange(K, c - u * 0.12, c + u * 0.12, 0.42, 16)
    for t in (0.12, 0.45, 0.8):  # lattice towers under it
        c = a + (b - a) * t
        K.mat("black")
        for i, j in ((-0.8, -0.8), (0.8, -0.8), (0.8, 0.8), (-0.8, 0.8)):
            K.beam((c[0] + i, c[1] + j, PAD), (c[0] + i, c[1] + j, z - 0.5), 0.16)
        for lo, hi in ((PAD + 0.2, 4.4), (4.4, z - 0.6)):
            cross(K, (c[0] - 0.8, c[1] - 0.8), (c[0] + 0.8, c[1] - 0.8), lo, hi, 0.09)
            cross(K, (c[0] - 0.8, c[1] + 0.8), (c[0] + 0.8, c[1] + 0.8), lo, hi, 0.09)
            cross(K, (c[0] - 0.8, c[1] - 0.8), (c[0] - 0.8, c[1] + 0.8), lo, hi, 0.09)
        K.beam((c[0], c[1] - 0.9, z - 0.5), (c[0], c[1] + 0.9, z - 0.5), 0.2)
    # heater tower: louvred frame, blue fans on both sides, three open stacks
    K.frame((143.1, 150.8, 0), yaw)
    K.mat("black")
    for x in (-1.2, 1.2):
        for y in (-1.7, 1.7):
            K.beam((x, y, PAD), (x, y, 9.6), 0.24)
        for lo in (PAD, 5.4):
            cross(K, (x, -1.7), (x, 1.7), lo, lo + 4.1, 0.13)
    for z in (5.4, 9.5):
        for x in (-1.2, 1.2):
            K.beam((x, -1.7, z), (x, 1.7, z), 0.2)
        for y in (-1.7, 1.7):
            K.beam((-1.2, y, z), (1.2, y, z), 0.2)
    K.mat("tan").box((-1.0, -1.5, PAD + 0.3), (1.0, 1.5, 9.1))
    K.mat("dark")
    for z in np.arange(PAD + 0.8, 9.2, 0.85):
        for x in (-1.16, 1.16):
            K.box((x - 0.06, -1.55, z), (x + 0.06, 1.55, z + 0.3))
    for x, y in ((-0.5, 0.7), (0.5, 0.1), (-0.3, -0.9)):
        K.mat("steel").lathe((x, y, 8.8), (x, y, 11.0), [(0, 0.42), (1, 0.42), (1, 0.36), (0.3, 0.36)], 16)
    for s in (-1, 1):
        K.mat("blue").lathe(
            (0, s * 1.7, 4), (0, s * 4.1, 4), [(0, 0.8), (0.55, 0.95), (0.8, 1.25), (1, 1.3)], 20
        )
        K.mat("steelD").tube((0, s * 4.1, 4), (0, s * 4.3, 4), 0.55, 12)
        K.mat("black").cbox((0, s * 3.0, PAD + 0.7), (1.6, 1.8, 1.4))
    K.frame()
    # pipes and valves between the vessels: black cold lines on the upper level, bare lines with valves below
    for p, q, z, r in (
        ((148.1, 159.6), (150.1, 148.9), 6.0, 0.26),
        ((146.4, 157.0), (149.0, 146.6), 7.0, 0.26),
        ((156.4, 158.0), (152.8, 166.0), 6.0, 0.26),
        ((158.0, 158.4), (154.4, 166.6), 5.4, 0.22),
    ):
        jacketed(K, [(*p, z), (*q, z), (*q, z - 1.6)], r, 1.8)
        K.mat("black")
        for t in (0.15, 0.6):
            c = V(*p) + (V(*q) - V(*p)) * t
            K.beam((*c, PAD), (*c, z - r), 0.2)
    for i, (x, y) in enumerate(
        ((151.8, 157.9), (153.5, 158.4), (155.2, 158.8), (152.4, 154.6), (154.6, 155.2))
    ):
        K.mat("steel").pipe(
            [(x, y + 2.6, 2.2), (x, y + 2.6, 3.6), (x + 0.6, y - 2.2, 3.6), (x + 0.6, y - 2.2, 2.0)], 0.2, 10
        )
        d = unit(V(0.6, -4.8, 0))
        c = V(x, y + 2.6, 3.6) + d * 2.2
        actuated_valve(K, c, d, 0.2, 1.2, 0.16, 0.1, 0.6)
        K.mat("steel")
        flange(K, c + d * 1.1, c + d * 1.28, 0.2, 12)
        K.mat("black").beam((*(c - d * 0.9)[:2], PAD), (*(c - d * 0.9)[:2], 3.4), 0.12)
        if i % 2:
            K.mat("steel").tube((x + 1, y - 1, 2.0), (x + 1, y - 1, 3.4), 0.3, 12)


def booster_exchanger(K, o, yaw):
    """Booster heat exchanger, nitrogen supply pipe and exhaust pressure-control manifold, as on 7 Dec 2026.

    Source: 1250 s still (7 Dec), after the reinstallation; local frame of the south pump row."""
    K.frame((*o, 0), yaw)
    # shell, 7.7 m long, east of the row (30 Nov still + NOAA)
    zv, r = 4.5, 1.35
    p, q = V(42.7, -2.1, zv), V(43.2, 5.6, zv)
    K.mat("tan").tank(p, q, r, 0.55, 28)
    for t in (0.14, 0.4, 0.66, 0.88):
        c = p + (q - p) * t
        K.lathe(c - V(0, 0.04, 0), c + V(0, 0.04, 0), [(0, r * 1.015), (1, r * 1.015)], 28, False)
    K.mat("black")
    for t in (0.2, 0.8):
        c = p + (q - p) * t
        for a in (-1.05, 1.05):
            K.beam((c[0] + a, c[1], PAD), (c[0] + a, c[1], zv - 0.6), 0.28)
        K.beam((c[0] - 1.05, c[1], zv - 1.1), (c[0] + 1.05, c[1], zv - 1.1), 0.3)
    # exhaust: from the shell top, north along it, over the end and down into the manifold
    zt = 8.0
    ex = [
        (42.75, -1.0, zv + r),
        (42.75, -1.0, zt),
        (42.6, 5.6, zt),
        (39.9, 5.0, zt),
        (39.6, 3.2, 5.2),
        (38.4, 3.2, 5.2),
    ]
    K.mat("steel").pipe(ex, 0.4, 16, 1.7)
    flange(K, (42.75, -1.0, zv + r + 0.2), (42.75, -1.0, zv + r + 0.42), 0.4, 18)
    flange(K, (42.68, 2.0, zt), (42.67, 2.24, zt), 0.4, 18)
    flange(K, (41.2, 5.29, zt), (40.96, 5.24, zt), 0.4, 18)
    # manifold: two parallel 1 m lines with mid flanges and blind west ends; the new capped flanges on top
    for y, caps in ((5.4, (35.1, 36.7)), (3.2, (35.4, 37.0))):
        K.mat("steel").pipe([(31.9, y, 5.2), (38.6, y, 5.2)], 0.5, 18)
        blind(K, (31.8, y, 5.2), (-1, 0, 0), 0.5)
        flange(K, (33.2, y, 5.2), (33.44, y, 5.2), 0.5, 18)
        flange(K, (38.3, y, 5.2), (38.54, y, 5.2), 0.5, 18)
        for x in caps:
            K.tube((x, y, 5.5), (x, y, 6.05), 0.24, 12)
            blind(K, (x, y, 6.2), (0, 0, 1), 0.24)
        for x in (33.9, 34.4):  # small control valves on the side
            K.tube((x, y - 0.45, 5.2), (x, y - 1.0, 5.2), 0.16, 10)
            K.tube((x, y - 1.0, 4.95), (x, y - 1.0, 5.75), 0.2, 10)
        K.mat("black")
        for x in (32.6, 37.6):
            K.beam((x, y, PAD), (x, y, 4.75), 0.24)
            K.cbox((x, y, 4.72), (0.3, 1.0, 0.12))
    for x in (35.1, 36.7):
        K.mat("steel").pipe([(x, 5.4, 5.2), (x, 3.2, 5.2)], 0.22, 10)
    # open exhaust stack on the north line
    K.mat("steel").pipe([(38.6, 5.4, 5.2), (40.2, 5.9, 5.2), (40.2, 5.9, 7.8)], 0.45, 16, 1.7)
    K.lathe((40.2, 5.9, 7.8), (40.2, 5.9, 9.0), [(0, 0.45), (1, 0.45), (1, 0.39), (0.1, 0.39)], 16)
    # nitrogen supply pipe: from the rack south of the shell to the flange on its west side
    sup = [(38.6, -6.4, 6.6), (38.6, -4.4, 6.6), (38.6, -4.4, 4.5), (38.6, 1.4, 4.5), (41.7, 1.4, 4.5)]
    K.mat("steel").pipe(sup, 0.3, 14)
    flange(K, (38.6, -2.4, 4.5), (38.6, -2.2, 4.5), 0.3, 16)
    flange(K, (40.7, 1.4, 4.5), (40.9, 1.4, 4.5), 0.3, 16)
    K.mat("black")
    for y in (-3.4, 0.4):
        K.beam((38.6, y, PAD), (38.6, y, 4.2), 0.2)
    # small two-valve skid north of the shell
    valve_pair(K, (43.6, 9.6))
    K.frame()


def valve_pair(K, o):
    x, y = o
    K.mat("black").box((x - 2.2, y - 1.3, PAD + 0.1), (x + 2.2, y + 1.3, PAD + 0.35))
    for k in (-0.55, 0.55):
        K.mat("steel").pipe(
            [
                (x - 1.8, y + k, PAD + 0.4),
                (x - 1.8, y + k, 2.9),
                (x + 1.8, y + k, 2.9),
                (x + 1.8, y + k, PAD + 0.4),
            ],
            0.2,
            10,
        )
        actuated_valve(K, (x - 0.2, y + k, 2.9), (1, 0, 0), 0.2, 1.7, 0.17, 0.05, 0.6)


def valve_skid(K, o, yaw, w, h):
    """Valve skid by the blast wall: perimeter line, strainer, five red actuators, two risers up to the rack.

    Outline from NOAA; parts from the right edge of the 1230 s still."""
    K.frame((*o, 0), yaw)
    K.mat("black")
    for y in (0.3, h - 0.3):
        K.beam((0, y, PAD + 0.2), (w, y, PAD + 0.2), 0.3)
    for x in np.linspace(0.2, w - 0.2, 5):
        K.beam((x, 0.3, PAD + 0.2), (x, h - 0.3, PAD + 0.2), 0.24)
    z = 3.0
    loop = [
        (w - 1.2, h - 0.5, 6.3),
        (w - 1.2, h - 0.5, z),
        (0.6, h - 0.5, z),
        (0.6, 0.6, z),
        (w - 0.5, 0.6, z),
    ]
    K.mat("steel").pipe([(w - 1.2, -1.6, 6.3), *loop], 0.27, 14)
    for a, b in (
        ((0.6, 1.4), (0.6, 1.6)),
        ((0.6, h - 1.7), (0.6, h - 1.5)),
        ((w * 0.5, 0.6), (w * 0.5 + 0.2, 0.6)),
    ):
        flange(K, (*a, z), (*b, z), 0.27)
    jacketed(
        K,
        [(w - 0.3, -1.6, 5.6), (w - 0.3, h - 1.4, 5.6), (w - 0.3, h - 1.4, 2.4), (2.4, h - 1.4, 2.4)],
        0.24,
        1.6,
    )
    actuated_valve(K, (w * 0.42, h - 0.5, z), (1, 0, 0), 0.27, 1.9, 0.2, 0.1, 0.75)
    actuated_valve(K, (w * 0.42, h - 1.4, 2.4), (1, 0, 0), 0.24, 1.9, 0.2, 0.1, 0.8)
    K.mat("steel").tube((w * 0.58, h - 0.6, 2.2), (w * 0.58, h - 0.6, 3.7), 0.42, 16)
    for k, x in enumerate((w * 0.45, w * 0.58, w * 0.71)):
        K.mat("steel").pipe([(x, h - 1.4, 2.4), (x, 0.6, 2.4), (x, 0.6, z)], 0.18, 10)
        actuated_valve(K, (x, h * 0.42, 2.4), (0, 1, 0), 0.18, 1.5 - 0.2 * k, 0.17, 0.1, 0.65)
        K.mat("steel")
        flange(K, (x, h * 0.62, 2.4), (x, h * 0.62 + 0.18, 2.4), 0.18, 12)
    K.mat("black")
    for x, y in ((0.6, 0.6), (0.6, h - 0.5), (w * 0.3, h - 0.5), (w * 0.8, 0.6)):
        K.beam((x, y, PAD), (x, y, z - 0.25), 0.16)
    K.frame()


def build():
    K = Kit("GRP_rackfield")
    np.random.default_rng(11)
    up = V(0, 0, 1)
    g = [(101.5, 107.5), (166, 121), (158, 180), (94, 167)]
    o = [(96, 101), (171, 115), (163, 186), (88, 173)]
    K.mat("pad").add(
        [(*p, 1.3) for p in g] + [(*p, -0.03) for p in o],
        [(0, 1, 2, 3)] + [(i, i + 4, (i + 1) % 4 + 4, (i + 1) % 4) for i in range(4)],
    )
    north, south = (107.43, 154.77), (109.74, 121.21)  # motor of the west-most unit
    pump_row(K, north, 13.82, 9, 4.033, True)
    pump_row(K, south, 13.86, 8, 4.004, False)
    exchangers(K)
    booster_exchanger(K, south, 13.86)
    valve_skid(K, (116.1, 106.3), 13.8, 15.5, 4.2)
    valve_skid(K, (134.4, 110.6), 13.8, 9.5, 4.2)
    # pipe corridors: N-S spine, two feeders, wall-side run
    K.mat("black")
    K.rack((163.5, 168.5, 0), (174.4, 113.6, 0), 4.6, [3.4, 6.2], 5.5, 0.34, 7, 0.42, 21)
    K.rack((141.5, 161.6, 0), (163.5, 166.4, 0), 4.6, [3.4, 6.2], 5.2, 0.34, 6, 0.4, 22)
    K.rack((143, 122.4, 0), (170, 128.6, 0), 4, [3.4, 6.2], 5.4, 0.34, 6, 0.4, 23)
    K.rack((130, 104.3, 0), (176, 113, 0), 3.6, [3.0, 5.6], 5.4, 0.34, 6, 0.4, 24)
    K.rack((163.5, 168.5, 0), (192, 175, 0), 4.2, [3.4, 6.2], 5.4, 0.34, 6, 0.4, 25)
    # blast wall, west return leg
    W = [(110, 101.8), (111.6, 98.2), (114.2, 97.8), (177, 110.8), (205, 114)]
    K.mat("conc")
    for a, b in zip(W, W[1:]):
        a, b = V(*a, 0), V(*b, 0)
        L = np.linalg.norm(b - a)
        d = unit(b - a)
        o = V(d[1], -d[0], 0)
        K.beam(a + up * 4.15, b + up * 4.15, 0.7, 8.3)
        K.mat("concL").panels(
            [
                a + o * 0.36 + up * 0.1,
                b + o * 0.36 + up * 0.1,
                b + o * 0.36 + up * 8.32,
                a + o * 0.36 + up * 8.32,
            ],
            1,
            max(1, round(L / 3)),
            0.1,
            0.035,
            0.03,
            3,
        )
        K.mat("conc")
    # ambient vaporizers: finned towers; vertical tanks; vent stacks
    for x, y in ((155.2, 172.6), (154.4, 176.4), (159.1, 173.6), (158.3, 177.4)):
        K.mat("steelD")
        for a in (-1.5, 1.5):
            for b in (-1.5, 1.5):
                K.beam((x + a, y + b, 0), (x + a, y + b, 12.6), 0.14)
        for z in (1, 4.8, 8.6, 12.4):
            for p, q in (
                ((-1.5, -1.5), (1.5, -1.5)),
                ((1.5, -1.5), (1.5, 1.5)),
                ((1.5, 1.5), (-1.5, 1.5)),
                ((-1.5, 1.5), (-1.5, -1.5)),
            ):
                K.beam((x + p[0], y + p[1], z), (x + q[0], y + q[1], z), 0.1)
                if z < 12:
                    K.beam((x + p[0], y + p[1], z), (x + q[0], y + q[1], z + 3.8), 0.07)
        K.mat("white")
        for a in np.arange(-1.2, 1.3, 0.6):
            for b in np.arange(-1.2, 1.3, 0.6):
                K.box((x + a - 0.22, y + b - 0.02, 1), (x + a + 0.22, y + b + 0.02, 12.2))
                K.box((x + a - 0.02, y + b - 0.22, 1), (x + a + 0.02, y + b + 0.22, 12.2))
        K.pipe([(x - 1.2, y, 12.5), (x + 1.2, y, 12.5)], 0.14, 8)
    for x, y, t, r in (
        (152.6, 111.6, 19.5, 1.7),
        (157.6, 112.4, 19.5, 1.7),
        (171, 174, 22, 1.9),
        (186.5, 177, 22, 1.9),
    ):
        vtank(K, x, y, t, r)
    for x, y in ((152.6, 111.6), (157.6, 112.4)):
        K.mat("white").pipe(
            [(x, y, 19.4), (x, y, 21.4), (x + 2, y + 0.4, 21.4), (x + 2, y + 0.4, 18.5)], 0.22, 10
        )
        K.mat("steelD").rail(
            [(x + 1.5 * math.cos(a), y + 1.5 * math.sin(a), 19.1) for a in np.linspace(0, 2 * math.pi, 9)],
            1.1,
            0.035,
            3,
        )
    # rows of big horizontal storage tanks (far east)
    for i in range(8):
        p, q = V(171.6 + i * 6.25, 160.4 + i * 1.35, 3.7), V(180.8 + i * 6.25, 113.6 + i * 1.35, 3.7)
        K.mat("white" if i < 5 else "tan").tank(p, q, 2.85, 0.5, 32)
        d = unit(q - p)
        for t in np.arange(3, 46, 4.2):
            K.lathe(p + d * (t - 0.06), p + d * (t + 0.06), [(0, 2.9), (1, 2.9)], 32, False)
        for t in np.linspace(5, 42, 6):
            c = p + d * t
            K.mat("concD").box((c[0] - 2.2, c[1] - 0.35, 0), (c[0] + 2.2, c[1] + 0.35, 1.9))
        K.mat("white").pipe([p - up * 1.5, p - d * 2 - up * 1.5, p - d * 2 - up * 3.2], 0.25, 8)
        K.mat("steel").tube(p + d * 8 + up * 2.7, p + d * 8 + up * 3.4, 0.3, 10)
    crate(K, (106.2, 140), (5.6, 2.3, 1.9), 1.3, "white", 10)
    crate(K, (131, 145), (6.5, 2.4, 2.2), 1.3, "white", 12)
    for x, y, m, w in (
        (97.5, 174.5, "red", 1.8),
        (100, 175.4, "dark", 1.6),
        (102.4, 175.6, "blue", 2.2),
        (105, 176.2, "dark", 1.6),
        (108, 175.6, "red", 2.6),
    ):
        K.mat(m).cbox((x, y, 1.5), (w, 1.5, 1.1))
        K.beam((x - w / 2, y - 0.8, 1.9), (x + w / 2 + 0.8, y - 0.8, 2.7), 0.25)
        K.mat("black")
        [K.tube((x + d, y - 0.85, 1.2), (x + d, y + 0.85, 1.2), 0.42, 12) for d in (-0.6, 0.6)]
    a, b = V(90.8, 179.5, 0), V(150, 190, 0)
    K.mat("concL").beam(a + up * 2.6, b + up * 2.6, 0.5, 5.6)
    crate(K, (162, 186), (30, 7, 5), 0, "roof", 10, False)
    return K.done()
