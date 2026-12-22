"""Super Heavy V3 (Booster 23), 9.0 m diameter, on the ring. Heights read from f1 at the axis (+-0.1 m).

What the video cannot show comes from photos of Booster 19 (hot stage, aft end) and a flyover of Booster 22
(fin outline, dome plates, chines). The engine bay is from NASA's photo of Booster 24 without engines and a
photo of a V3 booster with them."""

import math

import numpy as np

from kit import Kit, V, unit
from raptor import METHANE_LINE, OXYGEN_LINE, actuators, markings, place, turned

Z0, ZT, ZR = 15.4, 79.75, 82.7
FIN_AZ = -64.2  # middle fin; the hull is symmetric about this axis. The 20 truss nodes line up with the fins


def AZ(a):
    return V(math.cos(math.radians(a)), math.sin(math.radians(a)), 0)


DOME_R, DOME_H = 4.42, 2.5
# plates on the forward dome: a point inside, then the outline (x, y), traced from the Booster 22 flyover
DOME_PLATES = (
    ((-1.0, -1.5), ((-0.7, -2.5), (-1.4, -2.3), (-2.0, -1.8), (-2.1, -1.2), (-1.5, -0.7), (-0.8, -0.6),
                    (-0.3, -0.8), (-0.1, -1.2), (-0.2, -1.9))),
    ((-2.8, 0.4), ((-3.0, -0.9), (-3.7, -0.5), (-4.1, 0.3), (-3.8, 1.3), (-3.1, 1.9), (-2.7, 1.5),
                   (-1.9, 1.0), (-1.6, 0.3), (-2.1, -0.5))),
    ((-0.8, 1.9), ((-0.5, 0.9), (-1.2, 1.1), (-1.8, 1.7), (-1.7, 2.4), (-0.8, 2.8), (-0.2, 2.4), (0.0, 1.6))),
    ((1.3, 2.0), ((1.65, 1.4), (1.0, 1.6), (0.45, 2.4), (0.4, 3.4), (1.0, 3.8), (1.9, 3.6), (2.0, 3.2),
                  (1.7, 2.4), (2.8, 2.5), (2.7, 1.9))),
    ((1.8, 0.0), ((2.2, -1.0), (1.2, -0.7), (0.9, 0.0), (1.1, 0.6), (2.1, 0.9), (2.6, 0.6), (2.6, -0.2))),
    ((0.9, -1.7), ((0.3, -3.5), (0.1, -2.7), (0.2, -1.7), (0.5, -1.0), (1.5, -1.2), (2.2, -1.7), (2.6, -2.3),
                   (1.8, -2.1), (1.0, -2.4), (0.6, -3.2))),
    ((0.0, 0.0), tuple((0.8 * math.cos(a), 0.8 * math.sin(a)) for a in np.linspace(0, 5.88, 16))),
)  # fmt: skip


def dome_z(x, y):
    return ZT + DOME_H * math.sqrt(max(0.0, 1 - (x * x + y * y) / DOME_R**2))


def dome_plate(K, centre, outline, thick=0.03):
    """Plate that follows the dome: rings from the centre to the outline, then a skirt into the dome."""
    n = len(outline)
    v = [(*centre, dome_z(*centre) + thick)]
    for u, lift in ((0.35, thick), (0.7, thick), (1.0, thick), (1.0, -0.02)):
        for x, y in outline:
            a, b = centre[0] + (x - centre[0]) * u, centre[1] + (y - centre[1]) * u
            v.append((a, b, dome_z(a, b) + lift))
    f = [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)]
    for j in range(3):
        a = 1 + j * n
        f += [(a + i, a + n + i, a + n + (i + 1) % n, a + (i + 1) % n) for i in range(n)]
    K.add(v, f)


def hoop(K, r, z, tube, n=72, m=6, a0=0.0, a1=360.0):
    """Horizontal ring pipe around the hull between azimuths a0 and a1; tube = pipe radius."""
    closed = a1 - a0 >= 360
    k = n if closed else n + 1
    up = V(0, 0, 1)
    v = []
    for i in range(k):
        e = AZ(a0 + (a1 - a0) * i / n)
        for q in range(m):
            b = 2 * math.pi * q / m
            v.append(e * (r + tube * math.cos(b)) + up * (z + tube * math.sin(b)))
    K.add(
        v,
        [
            (i * m + q, i * m + (q + 1) % m, (i + 1) % k * m + (q + 1) % m, (i + 1) % k * m + q)
            for i in range(n)
            for q in range(m)
        ],
    )


def scalloped(K, p, q, cusps, z, thick, depth=0.38, tooth=0.13):
    """Upright web from p to q: straight top edge, lower edge of arcs that meet in points at the cusps."""
    d = q - p
    length = np.linalg.norm(d)
    d = d / length
    n = V(-d[1], d[0], 0) * thick / 2
    up = V(0, 0, 1)
    cut = [0.0] + [c for c in cusps if 0.03 < c < length - 0.03] + [length]
    prof = []
    for a, b in zip(cut, cut[1:]):
        prof += [(a + (b - a) * u, tooth * (1 - 4 * u * (1 - u))) for u in (0, 0.25, 0.5, 0.75)]
    prof.append((length, tooth))
    v = []
    for u, drop in prof:
        c = p + d * u
        top, low = c + up * (z + depth / 2), c + up * (z - depth / 2 - drop)
        v += [top - n, top + n, low + n, low - n]
    f = [(3, 2, 1, 0), tuple(4 * (len(prof) - 1) + k for k in range(4))]
    for i in range(len(prof) - 1):
        f += [(4 * i + k, 4 * i + (k + 1) % 4, 4 * i + 4 + (k + 1) % 4, 4 * i + 4 + k) for k in range(4)]
    K.add(v, f)


def fin(K, az, z):
    """V3 grid fin. Outline from the flyover of Booster 22, azimuth, reach and thickness from the video."""
    e = AZ(az)
    t = V(-e[1], e[0], 0)
    up = V(0, 0, 1)
    pitch, beam_r = 0.45, 5.85

    def P(r, s):
        return e * r + t * s

    half = [(4.62, 0.5), (beam_r, 1.85), (7.87, 1.85), (8.5, 1.1)]
    out = [(r, -s) for r, s in half] + half[::-1]
    K.mat("black")
    for a, b in zip(out, out[1:] + out[:1]):
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        teeth = max(1, round(length / 0.6))
        scalloped(K, P(*a), P(*b), [length * i / teeth for i in range(1, teeth)], z, 0.09)
    K.beam(P(beam_r, -1.85) + up * z, P(beam_r, 1.85) + up * z, 0.16, 0.4)

    def clip(p, d):
        lo, hi = -99, 99
        for a, b in zip(out, out[1:] + out[:1]):
            nx, ny = b[1] - a[1], a[0] - b[0]
            den = nx * d[0] + ny * d[1]
            num = nx * (a[0] - p[0]) + ny * (a[1] - p[1])
            if abs(den) < 1e-9:
                if num < 0:
                    return 0, 0
                continue
            if den > 0:
                hi = min(hi, num / den)
            else:
                lo = max(lo, num / den)
        return lo, hi

    for d in ((0.7071, 0.7071), (0.7071, -0.7071)):
        for k in range(-8, 9):
            p = (6.6 - d[1] * k * pitch, d[0] * k * pitch)
            lo, hi = clip(p, d)
            if hi - lo > 0.15:
                cusps = [m * pitch - lo for m in range(-12, 13)]
                ends = [P(p[0] + d[0] * u, p[1] + d[1] * u) for u in (lo, hi)]
                scalloped(K, *ends, cusps, z, 0.035)
    # shaft, dark collar on the hull and the light bracket above the root
    K.mat("dark").tube(e * 4.4 + up * z, e * 4.58 + up * z, 0.7, 24)
    K.mat("steelD").tube(e * 4.4 + up * z, e * 4.78 + up * z, 0.36, 16)
    K.beam(P(4.66, -0.55) + up * (z + 0.3), P(4.66, 0.55) + up * (z + 0.3), 0.22, 0.12)


def chine(K, az, top):
    """Triangular strake: 1 m wide on the hull, ridge 1.15 m out, sloped top, blunt foot, beaded panels."""
    e = AZ(az)
    t = V(-e[1], e[0], 0) * 0.5
    up = V(0, 0, 1)
    root, ridge = e * 4.46, e * 5.65
    low, slope = Z0 + 1.9, 2.6
    v = [root - t + up * low, root + t + up * low, ridge + up * (low + 0.85)]
    v += [root - t + up * top, root + t + up * top, ridge + up * (top - slope)]
    v.append(e * 5.05 + up * low)  # the foot is cut off flat
    K.mat("steelD").add(v, [(0, 1, 6), (1, 2, 6), (2, 0, 6), (3, 5, 4), (0, 2, 5, 3), (1, 4, 5, 2)])
    for side in (-t, t):
        n = V(-(ridge - root - side)[1], (ridge - root - side)[0], 0)
        n = n / np.linalg.norm(n) * (0.015 if n @ side > 0 else -0.015)
        for z in np.arange(low + 1.0, top - slope, 0.37):
            K.beam(root + side + n + up * z, ridge + n + up * z, 0.05, 0.07)
    # framed opening at the head of the sloped top
    a = root * 0.86 + ridge * 0.14 + up * (top - slope * 0.14)
    d = unit(ridge - root - up * slope)
    out = unit(np.cross(t, d))
    out = out if out @ e > 0 else -out
    K.mat("steel").beam(a + d * 0.02 + out * 0.02, a + d * 0.52 + out * 0.02, 0.62, 0.05, up=out)
    K.mat("black").beam(a + d * 0.08 + out * 0.04, a + d * 0.46 + out * 0.04, 0.5, 0.05, up=out)


def port(K, az, z, collar, hole):
    e, c = AZ(az), V(0, 0, z)
    K.mat("steelD").tube(e * 4.4 + c, e * 4.53 + c, collar, 24)
    K.mat("black").tube(e * 4.4 + c, e * 4.55 + c, hole, 16)


# engines: how many, ring radius, azimuth of the first from the middle fin, height of the nozzle exit.
# Fitted to 26 nozzle rims in a photo of a V3 booster with its engines (rms 5 px at 147 px/m); the layout
# matches the photo of Booster 24. Every methane pump faces the axis. The mount hides all this in the video
ENGINES = ((3, 0.94, 0, Z0 - 3.26), (10, 2.57, 18, Z0 - 2.97), (20, 4.34, 9, Z0 - 2.72))
BULKHEAD_Z = Z0 + 0.04
# serial numbers in the order of ENGINES: 141, 47, 92, 72, 50 and 125 can be read in that photo, the rest are
# made up, with the digits that show where only part of a number does
SERIALS = (138, 109, 117, 83, 104, 96, 131, 88, 141, 122, 77, 135, 101)
SERIALS += (119, 58, 86, 107, 41, 129, 68, 115, 79, 112, 47, 92, 98, 63, 72, 50, 125, 32, 54, 94)
# black below, up to the top of the fairings; bare steel above it is a guess: the video shows only frost there
AFT_TOP = Z0 + 0.56
SHIELD_R = 2.68  # edge of the dark middle of the bulkhead
# round covers in the bulkhead: ring radius, azimuths from the middle fin
COVERS = ((3.08, [9 + 18 * i for i in range(20)]), (1.53, [-126, -90, -18, 18, 90, 126]))


def engine_frames():
    return [
        (n, AZ(FIN_AZ + first + 360 * i / n) * r + V(0, 0, z), FIN_AZ + first + 360 * i / n)
        for n, r, first, z in ENGINES
        for i in range(n)
    ]


def fairing(K, az):
    """Half-round cover on the hull over the inlet of an outer engine, on a bolted plate."""
    e = AZ(az)
    t = V(-e[1], e[0], 0)
    out = [(4.48 + 0.16 * math.cos(a), 0.28 * math.sin(a)) for a in np.linspace(-1.75, 1.75, 17)]
    K.mat("engine").prism([tuple((e * r + t * w)[:2]) for r, w in out], Z0 - 0.01, Z0 + 0.52)
    for s in (-1, 1):
        a = AZ(az + s * 4.5) * 4.51
        K.mat("black").beam(a + V(0, 0, Z0 + 0.02), a + V(0, 0, Z0 + 0.51), 0.13, 0.03, up=e)
        K.mat("dark")
        for z in (0.07, 0.2, 0.33, 0.46):
            c = AZ(az + s * 4.8) * 4.52 + V(0, 0, Z0 + z)
            K.tube(c, c + e * 0.016, 0.012, 6)


def disc(K, c, r, drop, n=24):
    """Flat round plate that hangs a little below the bulkhead."""
    K.lathe((*c[:2], BULKHEAD_Z - drop), (*c[:2], BULKHEAD_Z), [(1, r), (0, r), (0, 0.001)], n, False)


def bulkhead(K):
    """Underside of the booster round the engines: covers, wells, rivets, sockets and pipes."""
    low = BULKHEAD_Z
    K.mat("steelD").lathe((0, 0, low), (0, 0, low + 0.02), [(0, SHIELD_R), (0, 4.45), (1, 4.45)], 80, False)
    K.mat("black").lathe((0, 0, low), (0, 0, low + 0.02), [(1, 0.02), (0, SHIELD_R)], 80, False)
    taken = []  # discs that rivets keep clear of
    for r, azimuths in COVERS:
        for az in azimuths:
            c = AZ(FIN_AZ + az) * r
            taken.append((c, 0.3))
            K.mat("rust")
            disc(K, c, 0.292, 0.006)
            K.mat("steel")
            disc(K, c, 0.278, 0.014)
    for n, o, az in engine_frames():
        main, pump = (o + AZ(az) * x for x, _ in (OXYGEN_LINE, METHANE_LINE))
        well = 0.27 if n == 20 else 0.35
        taken += [(main, well + 0.03), (pump, 0.17)]
        K.mat("steel" if n == 20 else "rust")
        disc(K, main, well + 0.02, 0.012, 32)
        K.mat("black")
        disc(K, main, well, 0.016, 32)
        disc(K, pump, 0.15, 0.014)
        K.mat("alu")
        disc(K, main, 0.16, 0.03)
        disc(K, pump, 0.1, 0.03, 16)
    K.mat("alu")
    disc(K, V(0, 0, 0), 0.24, 0.05, 32)
    disc(K, V(0, 0, 0), 0.15, 0.1, 6)

    # hold-down sockets half way between the outer engines
    for i in range(20):
        e = AZ(FIN_AZ + 18 * i)
        K.mat("taupe").beam(e * 4.2 + V(0, 0, low - 0.03), e * 4.2 + V(0, 0, low), 0.17, 0.17, up=e)
        K.mat("alu")
        disc(K, e * 4.2, 0.062, 0.045, 14)

    # rivets on rings 0.23 m apart, and the rows of dark holes near the edge
    for k in range(18):
        r = 0.42 + 0.23 * k
        n = 20 * max(1, round(2 * math.pi * r / 20 / 0.24))
        hole = r > 3.95
        K.mat("black" if hole else "alu")
        for i in range(n):
            c = AZ(FIN_AZ + 360 * (i + 0.5 * (k % 2)) / n) * r
            if any(math.hypot(*(c - t)[:2]) < clear for t, clear in taken) or (hole and r > 4.3):
                continue
            ring = [c + 0.022 * AZ(60 * q) for q in range(6)]
            drop = 0.004 if hole else 0.016
            K.add(
                [(*p[:2], low - 0.001) for p in ring] + [(c[0], c[1], low - drop)],
                [(q, (q + 1) % 6, 6) for q in range(6)],
            )

    # pipes that meander past the engines: photo of Booster 24, simplified to regular loops
    K.mat("steel")
    z = low - 0.05

    def loop(n, first, near, between, tube):
        """Closed pipe at radius near by each of the n engines and radius between half way."""
        half = 180 / n
        path = []
        for i in range(n):
            a = FIN_AZ + first + 2 * half * i
            corners = ((-0.45, near), (0.45, near), (0.65, between), (1.35, between))
            path += [AZ(a + half * u) * r for u, r in corners]
        K.pipe([p + V(0, 0, z) for p in [*path, path[0]]], tube, 6, 3)

    loop(20, 9, 3.58, 3.42, 0.018)
    loop(10, 18, 1.86, 1.72, 0.018)
    for i in range(20):  # jumpers from engine to engine
        a = FIN_AZ + 9 + 18 * i
        path = [(2.6, 3.95), (6, 3.95), (7.5, 3.8), (10.5, 3.8), (12, 3.95), (15.4, 3.95)]
        K.pipe([AZ(a + u) * r + V(0, 0, z) for u, r in path], 0.016, 6, 3)
    for az in (36, 180, -36):  # runs from the middle to the outer loop
        path = [(az, 0.3), (az, 1.5), (az + 4, 1.72), (az, 2.0), (az, 2.9), (az - 1.5, 3.3)]
        K.pipe([AZ(FIN_AZ + a) * r + V(0, 0, z - 0.03) for a, r in path], 0.02, 6, 3)


def build():
    K = Kit("GRP_booster")
    up = V(0, 0, 1)
    R = 4.5
    seams = [Z0 + 1.83 * i for i in range(1, 36)]

    def shell(z0, z1, m, seam=True):
        zs = [z0] + [z for z in seams if z0 + 0.1 < z < z1 - 0.1] + [z1]
        pr = []
        for z in zs:

            def u(q):
                return (min(max(q, z0), z1) - z0) / (z1 - z0)

            pr += (
                [(u(z - 0.05), R), (u(z - 0.02), R + 0.022), (u(z + 0.02), R + 0.022), (u(z + 0.05), R)]
                if z not in (z0, z1) and seam
                else [(u(z), R)]
            )
        K.mat(m).lathe((0, 0, z0), (0, 0, z1), pr, 96, False)

    shell(Z0, AFT_TOP, "black")
    shell(AFT_TOP, 56.2, "stainless")
    shell(56.2, 58.2, "steelD", False)
    shell(58.2, ZT, "stainless")
    # intertank band: 100 stringers, counted in the Booster 23 photo
    for i in range(100):
        e = AZ(i * 3.6)
        K.mat("stainless" if i % 2 else "steel").beam(
            e * (R + 0.03) + up * 56.2, e * (R + 0.03) + up * 58.35, 0.1, 0.13
        )
    K.mat("dark")
    hoop(K, R + 0.13, 57.0, 0.05, 24, 6, -143, -61.4)  # line that turns into the raceway
    K.mat("steel")
    for az in (-122.8, -91.9, -60.8):
        e = AZ(az)
        K.beam(e * (R + 0.02) + up * 59.15, e * (R + 0.02) + up * 59.45, 0.34, 0.08)

    # aft end (Booster 19 photo): ports, ring pipes and box row; then the engine bay
    for i in range(20):
        e = AZ(FIN_AZ + i * 18)
        K.mat("black").beam(e * R + up * (Z0 + 0.16), e * R + up * (Z0 + 0.42), 0.16, 0.04)
    K.mat("stainless")
    for z, r, reach in ((0.7, 0.08, 0.2), (1.0, 0.08, 0.16), (1.65, 0.055, 0.12), (1.93, 0.055, 0.12)):
        hoop(K, R + reach, Z0 + z, r)
    for z in (1.12, 1.2, 1.28):
        hoop(K, R + 0.12, Z0 + z, 0.025, 72, 4)
    for i in range(40):
        e = AZ(i * 9 + 5.5)
        K.mat("stainless").beam(
            e * (R + 0.14) + up * (Z0 + 0.95), e * (R + 0.14) + up * (Z0 + 1.4), 0.24, 0.2
        )
        K.mat("stainless").beam(e * R + up * (Z0 + 1.65), e * (R + 0.12) + up * (Z0 + 1.65), 0.05)
    bulkhead(K)
    for (n, o, az), number in zip(engine_frames(), SERIALS):
        top = BULKHEAD_Z - o[2]
        K.frame(o, az)
        markings(K, number)
        if n == 20:  # fixed, with a boot below the fairing
            K.mat("dark")
            turned(K, [(2.59, 0.25), (2.6, 0.285), (2.7, 0.29), (2.74, 0.28)], 28)
        else:  # the inner 13 steer, and hang on longer feed lines
            actuators(K, top)
            K.mat("dark")
            turned(K, [(2.7, 0.15), (2.74, 0.16), (top, 0.16)], 24)
            K.mat("taupe")
            turned(K, [(2.74, METHANE_LINE[1]), (top, METHANE_LINE[1])], 16, METHANE_LINE[0])
        K.frame()
        if n == 20:
            fairing(K, az)
    # four chines, symmetric about the middle fin: short pair in front, tall pair on the tower side
    for off, top in ((58.5, 38.3), (156, 46.0)):
        for sign in (-1, 1):
            chine(K, FIN_AZ + sign * off, top)
    # two raceways with clips: front (video) and tower side (Booster 19 and 22 photos)
    for az, top, w in ((-61.4, 57.0, 0.16), (FIN_AZ + 180, 78.0, 0.3)):
        e = AZ(az)
        side = V(-e[1], e[0], 0) * (w / 2 + 0.1)
        K.mat("dark").beam(e * (R + 0.06) + up * (Z0 + 2.0), e * (R + 0.06) + up * top, w, 0.16)
        K.mat("steelD")
        for z in np.arange(Z0 + 2.6, top, 1.83):
            K.beam(e * (R + 0.05) - side + up * z, e * (R + 0.05) - side + up * (z + 0.24), 0.2, 0.14)
    e = AZ(FIN_AZ + 180)
    K.tube(e * (R - 0.1) + up * 78.0, e * (R + 0.2) + up * 78.0, 0.26, 16)  # head of the tower raceway
    # vent above the intertank band, a port above each fin, one more port and two boxes seen on Booster 19
    port(K, -63.5, 60.4, 0.5, 0.28)
    for az in (FIN_AZ, FIN_AZ + 90, FIN_AZ - 90, 133):
        port(K, az, ZT - 1.65, 0.3, 0.14)
    for az in (14, 36):
        e = AZ(az)
        K.mat("dark").beam(e * (R + 0.08) + up * 55.4, e * (R + 0.08) + up * 56.1, 0.5, 0.18)

    # integrated hot-stage: forward dome, flat rim, 20 nodes with a pair of tapered struts each
    dome = [(math.sin(a), max(DOME_R * math.cos(a), 0.02)) for a in np.linspace(0, math.pi / 2, 13)]
    K.mat("stainless").lathe(
        (0, 0, ZT),
        (0, 0, ZT + DOME_H),
        dome,
        80,
        False,
    )
    K.lathe((0, 0, ZT - 0.02), (0, 0, ZT + 0.02), [(0, R), (1, 4.4)], 96, False)
    K.lathe(
        (0, 0, ZR - 0.32),
        (0, 0, ZR + 0.03),
        [(0, 4.36), (0, 4.53), (1, 4.53), (1, 4.36), (0, 4.36)],
        96,
        False,
    )
    K.mat("grey")
    for centre, outline in DOME_PLATES:
        dome_plate(K, centre, outline)
    strut = [(0, 0.045), (0.05, 0.045), (0.13, 0.105), (0.87, 0.105), (0.95, 0.045), (1, 0.045)]
    for i in range(20):
        az = FIN_AZ + 18 * i
        for s in (-1, 1):
            K.mat("steel").lathe(
                AZ(az + s * 1.1) * 4.6 + up * (ZT + 0.05),
                AZ(az + s * 7.9) * 4.45 + up * (ZR - 0.3),
                strut,
                10,
                False,
            )
            strap = AZ(az + s * 1.25) * (R + 0.05)
            K.mat("black").beam(strap + up * (ZT - 1.0), strap + up * (ZT - 0.05), 0.1, 0.1)
        e = AZ(az) * (R + 0.08)
        K.mat("black").beam(e + up * (ZT - 0.3), e + up * (ZT + 0.05), 0.3, 0.2)
    for az in (FIN_AZ + 90, 81):  # small boxes on the rim
        K.mat("dark").beam(AZ(az) * 4.45 + up * ZR, AZ(az) * 4.45 + up * (ZR + 0.16), 0.24, 0.16)
    for turn in (0, 90, -90):
        fin(K, FIN_AZ + turn, 75.85)
    root = K.done()
    place(root, [(o, az) for _, o, az in engine_frames()])
    return root
