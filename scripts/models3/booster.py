"""Super Heavy V3 (Booster 23), 9.0 m diameter, on the ring. Heights read from f1 at the axis (+-0.1 m).

What the video cannot show comes from photos of Booster 19 (hot stage, aft end) and a flyover of Booster 22
(fin outline, dome plates, chines), two other V3 boosters."""

import math

import numpy as np

from kit import Kit, V, unit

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
    """Triangular strake: 1 m wide on the hull, ridge 1.15 m out, sloped top and bottom, beaded panels."""
    e = AZ(az)
    t = V(-e[1], e[0], 0) * 0.5
    up = V(0, 0, 1)
    root, ridge = e * 4.46, e * 5.65
    low, slope = Z0 + 1.9, 2.6
    v = [root - t + up * low, root + t + up * low, ridge + up * (low + 0.7)]
    v += [root - t + up * top, root + t + up * top, ridge + up * (top - slope)]
    K.mat("steelD").add(v, [(0, 1, 2), (3, 5, 4), (0, 2, 5, 3), (1, 4, 5, 2)])
    for side in (-t, t):
        n = V(-(ridge - root - side)[1], (ridge - root - side)[0], 0)
        n = n / np.linalg.norm(n) * (0.015 if n @ side > 0 else -0.015)
        for z in np.arange(low + 0.9, top - slope, 0.37):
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

    shell(Z0, 56.2, "frost")
    shell(56.2, 58.2, "steelD", False)
    shell(58.2, 60.5, "frost")
    shell(60.5, ZT, "stainless")
    # intertank band: 100 stringers, counted in the Booster 23 photo
    for i in range(100):
        e = AZ(i * 3.6)
        K.mat("frost" if i % 2 else "steel").beam(
            e * (R + 0.03) + up * 56.2, e * (R + 0.03) + up * 58.35, 0.1, 0.13
        )
    K.mat("dark")
    hoop(K, R + 0.13, 57.0, 0.05, 24, 6, -143, -61.4)  # line that turns into the raceway
    K.mat("steel")
    for az in (-122.8, -91.9, -60.8):
        e = AZ(az)
        K.beam(e * (R + 0.02) + up * 59.15, e * (R + 0.02) + up * 59.45, 0.34, 0.08)

    # aft end (Booster 19 photo): ports, ring pipes and box row; then 33 engines
    for i in range(20):
        e = AZ(i * 18 + 5.3)
        K.mat("black").beam(e * R + up * (Z0 + 0.12), e * R + up * (Z0 + 0.4), 0.2, 0.04)
    K.mat("steelD")
    for z, r, reach in ((0.7, 0.08, 0.2), (1.0, 0.08, 0.16), (1.65, 0.055, 0.12), (1.93, 0.055, 0.12)):
        hoop(K, R + reach, Z0 + z, r)
    for z in (1.12, 1.2, 1.28):
        hoop(K, R + 0.12, Z0 + z, 0.025, 72, 4)
    for i in range(40):
        e = AZ(i * 9 + 5.5)
        K.mat("steel").beam(e * (R + 0.14) + up * (Z0 + 0.95), e * (R + 0.14) + up * (Z0 + 1.4), 0.24, 0.2)
        K.mat("steelD").beam(e * R + up * (Z0 + 1.65), e * (R + 0.12) + up * (Z0 + 1.65), 0.05)
    K.lathe((0, 0, Z0 + 0.6), (0, 0, Z0 + 0.62), [(0, 0.02), (1, R - 0.05)], 64)
    for n, r, o in ((3, 0.95, 0), (10, 2.45, 9), (20, 3.85, 0)):
        for i in range(n):
            e = AZ(360 * i / n + o) * r
            K.mat("dark").lathe(
                e + up * (Z0 - 2.1),
                e + up * (Z0 + 0.6),
                [(0, 0.62), (0.25, 0.57), (0.5, 0.43), (0.66, 0.2), (0.72, 0.16), (0.78, 0.33), (1, 0.33)],
                16,
                False,
            )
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
    # vent beside the frost line, a port above each fin, one more port and two boxes seen on Booster 19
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
    return K.done()
