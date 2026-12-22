"""Super Heavy V3 (Booster 23), 9.0 m diameter, on the ring. Heights read from f1 at the axis (+-0.1 m)."""

import math

import numpy as np

from kit import Kit, V

Z0, ZT, ZR = 15.4, 79.75, 82.7


def AZ(a):
    return V(math.cos(math.radians(a)), math.sin(math.radians(a)), 0)


def fin(K, az, z):
    e = AZ(az)
    t = V(-e[1], e[0], 0)
    up = V(0, 0, 1)
    r0, r1, hw, c, H = 4.55, 8.85, 2.0, 0.95, 0.62

    def P(r, s):
        return e * r + t * s

    out = [
        (r0, -hw + c * 0.6),
        (r0 + c * 0.6, -hw),
        (r1 - c, -hw),
        (r1, -hw + c),
        (r1, hw - c),
        (r1 - c, hw),
        (r0 + c * 0.6, hw),
        (r0, hw - c * 0.6),
    ]
    K.mat("black")
    for a, b in zip(out, out[1:] + out[:1]):
        K.beam(P(*a) + up * z, P(*b) + up * z, 0.13, H)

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
        for k in np.arange(-8, 8.1, 0.56):
            p = ((r0 + r1) / 2 - d[1] * k, d[0] * k)
            lo, hi = clip(p, d)
            if hi - lo > 0.15:
                K.beam(
                    P(p[0] + d[0] * lo, p[1] + d[1] * lo) + up * z,
                    P(p[0] + d[0] * hi, p[1] + d[1] * hi) + up * z,
                    0.05,
                    H * 0.92,
                )
    n = 13  # scalloped outer edge
    for i in range(n):
        s = -hw + c + (2 * hw - 2 * c) * (i + 0.5) / n
        K.beam(P(r1, s) + up * (z - H / 2 - 0.1), P(r1, s) + up * (z + H / 2 + 0.02), 0.16, 0.1)
    K.mat("steelD").tube(e * 3.9 + up * z, e * 4.95 + up * z, 0.55, 16)
    K.beam(e * 4.45 - t * 0.95 + up * z, e * 4.45 + t * 0.95 + up * z, 0.35, 1.3)
    K.beam(e * 4.5 + up * z, e * 5.3 + up * z, 0.5, 0.5)


def build():
    K = Kit("GRP_booster")
    up = V(0, 0, 1)
    R = 4.5
    np.random.default_rng(4)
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
    for i in range(120):
        e = AZ(i * 3)
        K.mat("frost" if i % 2 else "steel").beam(
            e * (R + 0.03) + up * 56.25, e * (R + 0.03) + up * 58.15, 0.09, 0.12
        )
    K.mat("steelD").lathe((0, 0, 56.15), (0, 0, 56.35), [(0, R + 0.1), (1, R + 0.1)], 96)
    K.lathe((0, 0, 58.1), (0, 0, 58.3), [(0, R + 0.1), (1, R + 0.1)], 96)
    # aft skirt stringers, engine section and 33 engines
    for i in range(72):
        e = AZ(i * 5 + 1)
        K.mat("frost").beam(e * (R + 0.02) + up * 15.6, e * (R + 0.02) + up * 21, 0.07, 0.09)
    K.mat("steelD").lathe((0, 0, Z0 - 0.35), (0, 0, Z0 + 0.35), [(0, R + 0.12), (1, R + 0.12)], 96)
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
    # chines: long tapered-top fairings with slatted sides
    for az, w, pz, zt, zb in (
        (-130, 0.95, 0.55, 38.2, Z0),
        (-4, 0.95, 1.15, 38.4, Z0),
        (56, 0.95, 0.9, 38.3, Z0),
        (128, 0.95, 0.9, 38.3, Z0),
    ):
        e = AZ(az)
        t = V(-e[1], e[0], 0) * w / 2
        r0, r1 = R - 0.08, R + pz
        K.mat("steelD").add(
            [
                e * r0 - t + up * zb,
                e * r1 - t + up * zb,
                e * r1 - t + up * (zt - 2.6),
                e * r0 - t + up * zt,
                e * r0 + t + up * zb,
                e * r1 + t + up * zb,
                e * r1 + t + up * (zt - 2.6),
                e * r0 + t + up * zt,
            ],
            [(0, 1, 2, 3), (7, 6, 5, 4), (1, 5, 6, 2), (2, 6, 7, 3), (0, 4, 5, 1)],
        )
        K.mat("dark")
        for z in np.arange(zb + 0.4, zt - 3, 0.36):
            K.beam(e * (r1 + 0.02) - t * 0.86 + up * z, e * (r1 + 0.02) + t * 0.86 + up * z, 0.05, 0.16)
            K.beam(e * (r0 + 0.1) + t * 1.02 + up * z, e * (r1 - 0.03) + t * 1.02 + up * z, 0.05, 0.16)
            K.beam(e * (r0 + 0.1) - t * 1.02 + up * z, e * (r1 - 0.03) - t * 1.02 + up * z, 0.05, 0.16)
    # raceway with clips, vents, lift points
    e = AZ(-61)
    K.mat("dark").beam(e * (R + 0.05) + up * Z0, e * (R + 0.05) + up * 57.5, 0.16, 0.14)
    K.mat("steelD")
    for z in np.arange(Z0 + 1, 57, 1.83):
        K.beam(e * (R + 0.06) + up * z, e * (R + 0.06) + up * (z + 0.22), 0.42, 0.16)
    e = AZ(-63)
    K.tube(e * (R - 0.2) + up * 60.3, e * (R + 0.14) + up * 60.3, 0.42, 20)
    K.mat("black").tube(e * (R - 0.1) + up * 60.3, e * (R + 0.16) + up * 60.3, 0.27, 20)
    for az in (20, 110, 200, 290, 340):
        e = AZ(az)
        K.mat("dark").beam(e * (R + 0.03) + up * 78.6, e * (R + 0.03) + up * 79.6, 0.28, 0.14)
        K.mat("steelD").tube(e * (R - 0.1) + up * 77.6, e * (R + 0.1) + up * 77.6, 0.16, 12)
    for a, h in ((-95, 66), (-80, 69.5), (-40, 64), (-150, 72)):
        e = AZ(a)
        K.mat("steelD").beam(e * (R + 0.02) + up * h, e * (R + 0.02) + up * (h + 0.5), 0.7, 0.07)
    # integrated hot-stage: forward dome, 18 V struts, rim
    K.mat("stainless").lathe(
        (0, 0, ZT - 0.1),
        (0, 0, ZT + 1.7),
        [(0, R - 0.08), (0.35, 4.15), (0.65, 3.3), (0.88, 1.9), (1, 0.05)],
        72,
        False,
    )
    K.mat("steelD").lathe((0, 0, ZT - 0.15), (0, 0, ZT + 0.12), [(0, R + 0.05), (1, R + 0.05)], 96)
    for i in range(18):
        for s in (-1, 1):
            K.mat("steel").tube(
                AZ(i * 20) * 4.36 + up * (ZT + 0.05), AZ(i * 20 + s * 9.3) * 4.4 + up * (ZR - 0.2), 0.135, 8
            )
        K.mat("steelD").beam(
            AZ(i * 20) * 4.52 + up * (ZT - 1.0), AZ(i * 20) * 4.52 + up * (ZT + 0.15), 0.24, 0.1
        )
    th = [2 * math.pi * i / 72 for i in range(73)]
    K.mat("steel").pipe([(4.42 * math.cos(a), 4.42 * math.sin(a), ZR - 0.12) for a in th], 0.17, 8, 0.3)
    for a in (301.2, 31.2, 211.2):
        fin(K, a, 75.85)
    return K.done()
