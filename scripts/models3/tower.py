"""Pad 2 tower.

Local frame: origin (-16.6,17.4,0), yaw -2.3 (south face y'=0, x' -6.4..6.4, north +y').
Levels: 12 panel rows triangulated f1+f700, pitch 5.405 m."""

import numpy as np

from kit import Kit, V, unit

W, DP, P0, PITCH, CW = 6.4, 12.4, 12.94, 5.405, 2.0


def build():
    K = Kit("GRP_tower")
    K.frame((-16.6, 17.4, 0), -2.3)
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
            K.box((x - 0.25, y - 0.25, base - 0.05), (x + CW + 0.25, y + CW + 0.25, base + 0.35))
    # rust rails on the inner edges of the south columns, white shims at every joint
    for sx in (-1, 1):
        x = sx * (W - CW - 0.2)
        K.mat("rust").box((x - 0.22, -0.18, base + 0.2), (x + 0.22, 0.9, 136))
        K.box((x + sx * 0.3 - 0.06, -0.4, base + 0.2), (x + sx * 0.3 + 0.06, 0, 136))
        K.mat("white")
        for z in lev[:23]:
            K.box((x - sx * 0.32 - 0.09, -0.12, z - 1.3), (x - sx * 0.32 + 0.09, 0.05, z + 0.35))
    xi = W - CW - 0.42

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
            K.beam(e + d * s * 0.55 + up * (z1 - 1.0), m - d * s * 0.35 + up * (z0 + 0.75), 0.34, 0.34)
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
            K.mat("steel")
        K.mat("white")
        q = [
            m - d * 1.0 + up * (z0 + 0.3),
            m + d * 1.0 + up * (z0 + 0.3),
            m + d * 0.45 + up * (z0 + 1.3),
            m - d * 0.45 + up * (z0 + 1.3),
        ]
        K.add(
            [p + t for p in q] + [p - t for p in q],
            [(0, 1, 2, 3), (7, 6, 5, 4)] + [(i, i + 4, (i + 1) % 4 + 4, (i + 1) % 4) for i in range(4)],
        )
        K.mat("steel")

    clad = {
        9: -19.1,
        10: -17.95,
        11: -16.8,
    }  # stair-stepped top of the south cladding (world x of its left edge)
    for k in range(0, 24):
        z0 = base if k < 0 else lev[k]
        z1 = lev[k + 1]
        if k >= 0:
            if k >= 9:
                face((-xi, 0.45), (xi, 0.45), z0, z1, k, 0)
            face((-W + 0.5, DP - CW), (-W + 0.5, CW), z0, z1, k, 1)
            face((W - 0.5, CW), (W - 0.5, DP - CW), z0, z1, k, 1)
            face((W - CW, DP - 0.5), (-W + CW, DP - 0.5), z0, z1, k, 1)
        if k < 9 or k in clad:
            x0 = -xi if k < 9 else clad[k] + 16.6
            n = round((xi - x0) / 1.18)
            hi = z1 if k != 11 else z1 - 0.4
            K.mat("steel" if k % 3 else "grey").panels(
                [(x0, 0, z0 + 0.08), (xi, 0, z0 + 0.08), (xi, 0, hi - 0.05), (x0, 0, hi - 0.05)],
                1,
                n,
                0.12,
                0.035,
                0.05,
                seed=k + 9,
            )
            K.mat("grey").box((x0 + 0.05, 0.14, z0 + 0.05), (xi - 0.05, 0.3, hi - 0.05))
            K.mat("dark")
            for i in range(15):
                x = -xi + 0.25 + (2 * xi - 0.5) * i / 14
                if x > x0:
                    K.box((x - 0.13, -0.16, z0 - 0.16), (x + 0.13, -0.02, z0 + 0.1))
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
        K.mat("dark").cbox((0, 5, (z0 + z1) / 2), (0.5, 0.5, z1 - z0)) if k % 1 == 0 else None
    # lift shaft, risers, cable trays
    K.mat("steelD")
    for x, y in ((3.4, 3), (3.4, 5.4), (5.6, 3), (5.6, 5.4)):
        K.beam((x, y, base), (x, y, 136), 0.18)
    for z in np.arange(base + 2, 136, 2.7):
        K.beam((3.4, 3, z), (5.6, 3, z), 0.1)
        K.beam((3.4, 5.4, z), (5.6, 5.4, z), 0.1)
        K.beam((3.4, 3, z), (3.4, 5.4, z + 2.7), 0.08)
    for i, (m, r) in enumerate(
        (("white", 0.28), ("white", 0.22), ("dark", 0.3), ("white", 0.18), ("dark", 0.2), ("steel", 0.25))
    ):
        K.mat(m).pipe(
            [
                (-W + 1.1, 3 + i * 0.95, base - 3),
                (-W + 1.1, 3 + i * 0.95, 82 - i * 1.6),
                (-W - 0.9 if i < 4 else -2, 3 + i * 0.95, 82 - i * 1.6),
            ],
            r,
            10,
        )
    K.mat("white")
    for z in lev[:13]:
        for i in (0, 1, 3):
            K.tube((-W + 1.1, 3 + i * 0.95, z + 0.9), (-W + 1.1, 3 + i * 0.95, z + 1.5), 0.42, 10)
    K.mat("grey").panels(
        [(-W - 0.02, 4.0, base), (-W - 0.02, CW, base), (-W - 0.02, CW, lev[12]), (-W - 0.02, 4.0, lev[12])],
        13,
        1,
        0.08,
        0.12,
        0.04,
        5,
    )
    # black service tray / drag chain on the east side, black cables on the west side
    K.mat("black").box((W, 1.6, base + 0.4), (W + 1.25, 2.5, 134))
    K.box((W, 4.6, base + 0.4), (W + 0.8, 5.2, 134))
    K.box((-W - 0.2, 2.3, 70), (-W - 0.02, 2.75, 129))
    for z in np.arange(base + 2, 134, 2.7):
        K.box((W, 1.4, z), (W + 1.2, 5.4, z + 0.1))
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
    K.mat("dark").tube((W - 1, DP - 1, zc), (W - 1, DP - 1, zc + 6.5), 0.06, 6)
    # --- chopstick carriage: two collars + corner frames
    K.mat("black")
    for z in (113.2, 129.8):
        o = 1.1
        c = [(-W - o, -o - 0.6), (W + o, -o - 0.6), (W + o, DP * 0.72), (-W - o, DP * 0.72)]
        for a, b in ((0, 1), (1, 2), (3, 0)):
            a, b = c[a], c[b]
            e = unit(V(b[1] - a[1], a[0] - b[0], 0)) * 0.9

            def A(p, dz, k):
                return (p[0] + e[0] * k, p[1] + e[1] * k, z + dz)

            K.truss(
                (A(a, 0.8, 1), A(b, 0.8, 1)),
                (A(a, 0.8, 0), A(b, 0.8, 0)),
                (A(a, -0.8, 1), A(b, -0.8, 1)),
                (A(a, -0.8, 0), A(b, -0.8, 0)),
                7,
                0.28,
                0.16,
            )
        K.mat("steelD").rail(
            [
                (-W - o - 0.9, DP * 0.7, z + 1),
                (-W - o - 0.9, -o - 1.5, z + 1),
                (W + o + 0.9, -o - 1.5, z + 1),
                (W + o + 0.9, DP * 0.7, z + 1),
            ],
            1.1,
            0.035,
            2,
        )
        K.mat("black")
    for x in (-W - 1.1, -W + 1.5, W - 1.5, W + 1.1):
        K.beam((x, -1.7, 113.2), (x, -1.7, 129.8), 0.55)
    for a, b in ((-W - 1.1, -W + 1.5), (W - 1.5, W + 1.1)):
        for i in range(3):
            z = 113.2 + i * 5.53
            K.beam((a, -1.7, z), (b, -1.7, z + 5.53), 0.3)
    K.frame()
    # arms: hinged each side of the tower, straddling the stack (tip clear of the 9 m hull)
    d = unit(V(16.6, -23.4, 0))
    n = V(-d[1], d[0], 0)
    up = V(0, 0, 1)
    for s in (-1, 1):
        h = -d * 20.3 + n * s * 6.4
        t = d * 4.6 + n * s * 5.75
        L = np.linalg.norm(t - h)
        u = unit(t - h)
        w = V(-u[1], u[0], 0) * s * 1.15

        def at(a, z, k=0):
            return h + u * a + w * k + up * z

        K.mat("black").beam(at(0, 111.6), at(0, 131.4), 1.15)
        K.tube(at(0, 111), at(0, 132), 0.75, 14)
        zt, zb = 127.2, 120.6
        k0 = 7.0
        N = 6
        for k in (0, 1):
            o = k * 2
            K.beam(at(0, zt, o), at(L, zt, o), 0.6, 0.6)
            K.beam(at(k0, zb, o), at(L - 2.6, zb + 0.4, o), 0.5)
            K.beam(at(L - 2.6, zb + 0.4, o), at(L, zt, o), 0.4)
            K.beam(at(0, 113.4, o), at(k0, zb, o), 0.55)
            K.beam(at(0, zt, o), at(k0, zb, o), 0.4)
            K.beam(at(k0 * 0.5, 117, o), at(k0 * 0.5, zt, o), 0.35)
            K.beam(at(0, 113.4, o), at(k0 * 0.5, zt, o), 0.35)
            for i in range(N):
                a, b = k0 + (L - 2.6 - k0) * i / N, k0 + (L - 2.6 - k0) * (i + 1) / N
                K.beam(at(a, zb + 0.4 * i / N, o), at(a, zt, o), 0.32)
                K.beam(at(a, zb if i % 2 == 0 else zt, o), at(b, zt if i % 2 == 0 else zb + 0.3, o), 0.3)
        for i in range(12):
            a = L * i / 11
            K.beam(at(a, zt), at(a, zt, 2), 0.22)
            K.beam(at(a, zt), at(min(a + L / 11, L), zt, 2), 0.16)
        for i in range(7):
            a = k0 + (L - 2.6 - k0) * i / 6
            K.beam(at(a, zb + 0.2), at(a, zb + 0.2, 2), 0.22)
        K.mat("steelD").add(
            [at(0, zt + 0.34), at(L, zt + 0.34), at(L, zt + 0.34, 2), at(0, zt + 0.34, 2)], [(0, 1, 2, 3)]
        )
        K.rail([at(1, zt + 0.34, 2.2), at(L - 0.5, zt + 0.34, 2.2)], 1.1, 0.035, 2)
        # catch rail with white landing pads, plus actuator
        K.mat("steelD").beam(at(L - 13.5, zt + 0.75, -0.25), at(L - 0.3, zt + 0.75, -0.25), 0.75, 0.5)
        K.mat("white").beam(at(L - 13, zt + 1.1, -0.25), at(L - 1, zt + 1.1, -0.25), 0.6, 0.2)
        K.mat("steel").tube(at(-2.5, 122, 2.5), at(6.5, zb + 0.6, 1.8), 0.32, 12)
        K.tube(at(3, 121.3, 2.1), at(6.5, zb + 0.6, 1.8), 0.2, 10)
    # --- QD arm: truss along the south face, then the boom to the booster top (f1/f700/photo)
    F, B = 12.6, 16.6
    xl, xr = -26.3, -9.3

    def zb(x):
        return 76 + (x - xl) / (xr - xl) * 4.9

    K.mat("black")
    for y in (F, B):
        K.beam((xl, y, 83.1), (xr, y, 83.1), 0.42)
        K.beam((xl, y, zb(xl)), (xr, y, zb(xr)), 0.42)
        K.beam((xl, y, 75.6), (xl, y, 83.1), 0.45)
        K.beam((xl + 1.5, y, 75.2) if y == F else (xl + 2.6, y, 73.6), (-13, y, 79.2), 0.36)
        n = 4
        for i in range(n):
            a = xl + (xr - xl) * i / n
            b = xl + (xr - xl) * (i + 1) / n
            K.beam((a, y, 83.1), (b, y, zb(b)), 0.3)
            K.beam((b, y, 83.1), (b, y, zb(b)), 0.34)
    for x in np.linspace(xl, xr, 7):
        K.beam((x, F, 83.1), (x, B, 83.1), 0.28)
        K.beam((x, F, zb(x)), (x, B, zb(x)), 0.28)
        K.beam((x, F, 83.1), (x, B, zb(x)), 0.2)
    for x0, x1 in (
        (xl, xl + 0.4),
        (xl + 2.6, -23.4),
    ):  # west frame wrapping round the tower corner, dropping to the back
        K.beam((x0, F, 83.1), (x1, 24.5, 83.1), 0.4)
        zq = 74.4 if x0 == xl else 72.2
        K.beam((x0, F, 75.6), (x1, 24.5, zq), 0.42)
        K.beam((x1, 24.5, zq), (x1, 24.5, 83.1), 0.4)
        K.beam((x0, B + 2, 83.1), (x1, B + 2, 74.2), 0.3)
        K.beam((x0, F, 83.1), (x1, B + 2, 74.2), 0.28)
        K.beam((x0, B + 2, 83.1), (x1, 24.5, zq), 0.28)
    K.beam((xl + 0.4, 24.5, 74.4), (-23.4, 24.5, 72.2), 0.35)
    K.beam((xl + 0.4, 24.5, 83.1), (-23.4, 24.5, 72.2), 0.28)
    K.beam((xl + 0.4, 24.5, 74.4), (-23.4, 24.5, 79), 0.28)
    K.beam((xl + 0.4, 24.5, 83.1), (-23.4, 24.5, 83.1), 0.35)
    K.beam((xl, F, 75.6), (xl + 2.6, F, 75.2), 0.3)
    K.mat("steelD").box((xl - 0.3, F - 0.3, 83.3), (xr + 0.2, B + 0.2, 83.42))
    K.mat("white").box((xl + 1, F - 0.35, 83.25), (xr + 0.2, F - 0.25, 83.6))
    K.beam((xl + 0.8, F - 0.1, 80.45), (xr, F - 0.1, 80.95), 0.22, 0.3)
    K.rail([(xl + 1, F - 0.3, 83.4), (xr + 0.2, F - 0.3, 83.4)], 1.25, 0.045, 1.1, 3)
    K.rail([(xl + 1, B + 0.2, 83.4), (xr, B + 0.2, 83.4)], 1.25, 0.04, 1.6)
    for x in np.arange(xl + 1.4, xr - 0.6, 0.78):
        K.beam((x, F + 0.7, 80.6), (x, F + 0.7, 82.7), 0.1)
    for z in (81.2, 82, 82.7):
        K.beam((xl + 1.2, F + 0.7, z), (xr - 0.6, F + 0.7, z), 0.09)
    K.cbox((-16.3, F + 0.6, 81.8), (1.7, 0.9, 2.0))
    K.cbox((-11.6, F + 0.8, 81.9), (1.2, 0.8, 1.6))
    K.mat("dark").cbox((-16.3, F + 0.12, 81.8), (0.9, 0.06, 1.4))
    e0, e1 = V(xr, F + 1.6, 0), V(-4.6, 1.9, 0)
    e1 = V(-4.9, 2.6, 0)
    q = unit(e1 - e0)
    m = V(-q[1], q[0], 0) * 1.5
    K.mat("black").truss(
        (e0 - m + up * 83.1, e1 - m + up * 83.3),
        (e0 + m + up * 83.1, e1 + m + up * 83.3),
        (e0 - m + up * 80.7, e1 - m + up * 81.2),
        (e0 + m + up * 80.7, e1 + m + up * 81.2),
        6,
        0.34,
        0.2,
    )
    K.mat("steelD").add(
        [e0 - m + up * 83.5, e1 - m + up * 83.7, e1 + m + up * 83.7, e0 + m + up * 83.5], [(0, 1, 2, 3)]
    )
    K.mat("white").rail(
        [e0 - m + up * 83.5, e1 - m + up * 83.7, e1 + m + up * 83.7, e0 + m + up * 83.5], 1.2, 0.045, 1.2, 3
    )
    K.mat("steelD").add(
        [
            e1 - m * 0.9 + up * 83.75,
            e1 - m * 0.9 + q * 4.4 + up * 83.75,
            e1 + m * 0.9 + q * 4.4 + up * 83.75,
            e1 + m * 0.9 + up * 83.75,
        ],
        [(0, 1, 2, 3)],
    )
    K.mat("white").rail(
        [
            e1 - m * 0.9 + up * 83.75,
            e1 - m * 0.9 + q * 4.4 + up * 83.75,
            e1 + m * 0.9 + q * 4.4 + up * 83.75,
            e1 + m * 0.9 + up * 83.75,
        ],
        1.1,
        0.045,
        1.1,
        3,
    )
    K.mat("black").beam(e1 - m * 0.8 + up * 83.5, e1 - m * 0.8 + q * 4.4 + up * 83.5, 0.3)
    K.beam(e1 + m * 0.8 + up * 83.5, e1 + m * 0.8 + q * 4.4 + up * 83.5, 0.3)
    c = e1 + q * 1.4 - up * 0.9
    K.mat("dark").cbox(c + up * 84.8, (1.7, 1.5, 2))
    K.cbox(c + up * 86 + m * 0.4, (1.1, 1.4, 1.2))
    K.mat("steel").cbox(c - q * 2.6 + up * 84.6, (1.2, 1.2, 1.7))
    for i in range(4):
        o = m * (-0.6 + 0.4 * i)
        K.mat("dark" if i % 2 else "steel").pipe(
            [
                c - q * 5 + o + up * 84,
                c - q * 3 + o + up * (85.6 + 0.2 * i),
                c + o + up * (86.6 + 0.15 * i),
                c + q * 1.6 + o + up * 85.6,
                c + q * 1.8 + o + up * 84.3,
            ],
            0.13,
            8,
            5,
        )
    # --- plinth, stepped west ledge, north awning over an undercroft
    K.frame((-16.6, 17.4, 0), -2.3)
    K.mat("conc").prism(
        [(-W - 0.4, -0.5), (W + 0.4, -0.5), (W + 0.4, DP + 0.6), (-W - 0.4, DP + 0.6)], 0, base - 0.05
    )
    K.mat("concL").panels(
        [
            (-W - 0.4, -0.55, 0),
            (W + 0.4, -0.55, 0),
            (W + 0.4, -0.55, base - 0.2),
            (-W - 0.4, -0.55, base - 0.2),
        ],
        3,
        4,
        0.12,
        0.04,
        0.02,
        1,
    )
    K.panels(
        [
            (W + 0.45, -0.5, 0),
            (W + 0.45, DP + 0.6, 0),
            (W + 0.45, DP + 0.6, base - 0.2),
            (W + 0.45, -0.5, base - 0.2),
        ],
        3,
        4,
        0.12,
        0.04,
        0.02,
        2,
    )
    K.mat("conc").add(
        [
            (-W - 0.4, -0.5, base - 0.1),
            (-W - 0.4, DP + 0.6, base - 0.1),
            (-W - 4.6, DP + 0.6, 7.4),
            (-W - 4.6, 4, 7.4),
            (-W - 0.4, -0.5, 0),
            (-W - 4.6, 4, 0),
            (-W - 4.6, DP + 0.6, 0),
            (-W - 0.4, DP + 0.6, 0),
        ],
        [(0, 1, 2, 3), (0, 3, 5, 4), (3, 2, 6, 5), (1, 7, 6, 2)],
    )
    a, b = DP + 0.6, DP + 12
    K.mat("concL").add(
        [
            (-W - 4.6, a, 8.6),
            (W + 0.4, a, 11.4),
            (W + 0.4, b, 7.6),
            (-W - 4.6, b, 7.0),
            (-W - 4.6, a, 8.1),
            (W + 0.4, a, 10.9),
            (W + 0.4, b, 7.1),
            (-W - 4.6, b, 6.5),
        ],
        [(0, 1, 2, 3), (7, 6, 5, 4), (0, 3, 7, 4), (1, 5, 6, 2), (3, 2, 6, 7), (0, 4, 5, 1)],
    )
    K.mat("conc").box((-W - 4.4, a, 0), (W + 0.2, b - 0.4, 3.2))
    K.mat("concD").box((-W + 1, a, 3.2), (W - 0.5, b - 3, 6.8))
    K.mat("conc")
    for x in np.linspace(-W - 4.2, W, 5):
        K.box((x - 0.25, b - 0.8, 3.2), (x + 0.25, b - 0.3, 7))
    for y in np.linspace(a + 2, b - 2, 3):
        K.box((-W - 4.4, y - 0.25, 3.2), (-W - 3.9, y + 0.25, 7.2))
    K.mat("white").rail(
        [(-W - 4.4, a, 3.2), (-W - 4.4, b - 0.4, 3.2), (W + 0.2, b - 0.4, 3.2)], 1.1, 0.04, 1.6
    )
    K.mat("steel").stair((-W - 5.4, b - 6, 0), (-W - 5.4, b - 1, 3.2))
    return K.done()
