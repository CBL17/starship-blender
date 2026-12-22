"""Pad 2 launch mount: hollow truncated pyramid over an E-W flame trench.

Local frame: ring centre, yaw -7.5.
South face, wing tips and both hooded housings are triangulated in video f1 + f700. Aerial photos (Nov 2025,
Apr, Nov and Dec 2026) give the deck plan and hole rows, clamps, lip pipes, copings, kerbs, the north wall
pipes and the underside of the east housing.
Trench and flame deflector: SpaceX's docuseries episode of 10 July 2026, filmed in the west half. Two frames
(5:25 and 5:58) were solved together for camera and section, with the 14.2 m between the walls as scale;
heights are good to about 0.25 m. The east half is assumed to mirror it.
Open issues, both left alone here: measured from the ring, the photos put the south deck edge at y = -11, the
video at -12.9 (kept); and photos and video agree that mount and trench are turned about 2 degrees further
clockwise than -7.5 (SKEW below is part of it). ground.py cuts the trench at -7.5, so fix both together.
"""

import math

import numpy as np

from kit import Kit, V, unit

Z = 15.0
XW, XE = -9.9, 9.5
YS, YN = -12.9, 7.6
FS = -19.2  # foot of the south face
TS, TN = -7.6, 6.6  # tunnel walls
TIPW, TIPE = (-24.7, -9.2), (23.7, -12.2)  # ground ends of the south wings
NLW, NLE, NLY = -22.3, 22.8, 8.1  # ground ends and outer face of the north legs
FW, FE = -19.5, 18.2  # flat part of the trench floor
FZ = -7.3  # trench floor
ZL = 7.5  # underside of the portal lintels; a side-on photo of March 2026 gives 7.6
WE = -38.4  # west end of the trench
CUT = -42.3  # ground.py cuts the slab this far; build() closes the strip between
WEND, EEND = (-39.0, -39.7), (38.65, 39.45)  # crest and foot of the kerbs' sloped outer ends (video f1-f700)
RH = 5.9  # deck opening
SKEW = 0.042  # east and west deck edges lean this much (x per y): video f700 and all aerial photos


def ex(x, y):
    """x of a deck side edge at y"""
    return x + SKEW * (y - YS)


def clip(poly, tri):
    """convex polygon clipped to a counter-clockwise triangle (2D)"""
    for a, b in zip(tri, tri[1:] + tri[:1]):

        def side(p, a=a, b=b):
            return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])

        out = []
        for p, q in zip(poly, poly[1:] + poly[:1]):
            sp, sq = side(p), side(q)
            if sp >= 0:
                out.append(p)
            if sp * sq < 0:
                t = sp / (sp - sq)
                out.append((p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t))
        poly = out
        if not poly:
            break
    return poly


def deck(K):
    """flat border, then four shallow facets meeting on hips that rise to the round opening; steel plate with
    rows of water holes parallel to the edges (April 2026 photo: 0.295 m apart, rows 0.78 m apart)"""
    x0, x1, y0, y1 = XW + 0.8, XE - 0.5, YS + 2.1, YN - 0.4
    rise = 0.15

    def out(a):
        c, s = math.cos(a), math.sin(a)
        return min(
            (x1 if c > 0 else x0) / c if abs(c) > 1e-6 else 1e9,
            (y1 if s > 0 else y0) / s if abs(s) > 1e-6 else 1e9,
        )

    def top(p):
        """point of the facets above plan point p"""
        r = math.hypot(*p)
        k = (out(math.atan2(p[1], p[0])) - r) / (out(math.atan2(p[1], p[0])) - RH)
        return V(*p, Z + rise * k)

    hips = [math.atan2(y, x) % (2 * math.pi) for x in (x0, x1) for y in (y0, y1)]
    an = sorted({2 * math.pi * i / 64 for i in range(64)} | set(hips))
    m = len(an)
    inn = [(RH * math.cos(a), RH * math.sin(a)) for a in an]
    ou = [(out(a) * math.cos(a), out(a) * math.sin(a)) for a in an]
    v = [(*p, Z + rise) for p in inn] + [(*p, Z) for p in ou]
    K.mat("concD").add(v, [(i, i + m, (i + 1) % m + m, (i + 1) % m) for i in range(m)])
    A, B = [(XW, YS), (XE, YS), (ex(XE, YN), YN), (ex(XW, YN), YN)], [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    K.add([(*p, Z) for p in A + B], [(i, (i + 1) % 4, (i + 1) % 4 + 4, i + 4) for i in range(4)])
    K.mat("steelD").add(
        [(*p, z) for z in (Z, Z - 2.2) for p in A],
        [(i, i + 4, (i + 1) % 4 + 4, (i + 1) % 4) for i in range(4)],
    )
    # weld seams: hips, facet centre lines and the square ring of joints half way
    K.mat("steelD")
    for a in [*hips, 0, math.pi / 2, math.pi]:
        e, r = V(math.cos(a), math.sin(a), 0), out(a)
        K.beam(e * RH + V(0, 0, Z + rise), e * r + V(0, 0, Z), 0.1, 0.05)
    q = [(-6.4, -7.6), (6.5, -7.6), (6.5, 5.7), (-6.4, 5.7)]
    for a, b in zip(q, q[1:] + q[:1]):
        K.beam(top(a), top(b), 0.07, 0.03)
    K.beam((x0, y0, Z), (x1, y0, Z), 0.1, 0.05)
    # water holes
    K.mat("conc")
    for ax, edge, lo, hi in ((0, x0, y0, y1), (0, x1, y0, y1), (1, y0, x0, x1), (1, y1, x0, x1)):
        for d in (0.75, 1.5, 2.3, 3.1):
            c = edge - math.copysign(d, edge)
            for t in np.arange(lo + d, hi - d + 0.01, 0.295):
                p = (c, t) if ax == 0 else (t, c)
                if math.hypot(*p) < RH + 0.25:
                    continue
                h = top(p)
                K.tube(h - V(0, 0, 0.02), h + V(0, 0, 0.012), 0.055, 5)
    lips(K)


def lips(K):
    """segmented round nosings along the east, west and north deck edges, corner brackets"""

    def nosing(a, b, r, seg, stud=None):
        a, b = V(*a), V(*b)
        d, L = unit(b - a), np.linalg.norm(b - a)
        K.mat("concL").tube(a, b, r, 14)
        K.mat("steelD")
        for t in np.arange(seg, L - 0.3, seg):
            K.tube(a + d * (t - 0.02), a + d * (t + 0.02), r * 1.03, 14)
        for t in np.arange(0.5, L - 0.2, stud or 1e9):
            K.beam(a + d * t - V(0, 0, r + 0.12), a + d * t - V(0, 0, r - 0.05), 0.12)

    for x, sx in ((XW, -1), (XE, 1)):
        p, q = [(ex(x, y) + sx * 0.3, y, Z - 0.36) for y in (TS + 0.1, TN - 0.1)]
        nosing(p, q, 0.33, 2.5, 0.89)
        K.mat("conc").beam((ex(x, TS), TS, Z - 0.06), (ex(x, TN), TN, Z - 0.06), 0.35, 0.1)
    xw, xe = ex(XW, YN), ex(XE, YN)
    nosing((xw - 0.6, YN + 0.72, Z - 0.42), (xe - 2.3, YN + 0.72, Z - 0.42), 0.36, 1.0)
    K.mat("steelD")
    for x in np.arange(xw + 0.3, xe - 2.3, 2.0):
        K.beam((x, YN - 0.1, Z - 0.3), (x, YN + 0.5, Z - 0.42), 0.14)
    for x, sx in ((xe, 1), (xw, -1)):
        d = unit(V(sx, 0.9, 0))
        c, n = V(x - sx * 0.1, YN - 0.1, Z - 0.1), V(-d[1], d[0], 0)
        K.mat("concL").hexa(
            [
                c + d * s + n * w + V(0, 0, z)
                for z in (-0.35, 0)
                for s, w in ((0, -0.2), (1, -0.32), (1, 0.32), (0, 0.2))
            ]
        )
        K.tube(c + d * 0.95 - n * 0.5 - V(0, 0, 0.3), c + d * 0.95 + n * 0.5 - V(0, 0, 0.3), 0.3, 12)
        K.pipe(
            [
                c + d * 0.8 - V(0, 0, 0.3),
                c + d * 0.8 - V(0, 0, 1.0),
                (x - sx * 1.5, YN + 0.5, Z - 1.1),
                (x - sx * 2.6, YN + 0.55, Z - 0.6),
            ],
            0.1,
        )


def ring(K):
    """20 hold-down clamps inside the deck opening, open as for a stacked booster (25 Nov 2026 photo);
    the two service housings cover two of them"""
    up = V(0, 0, 1)
    K.mat("steelD")
    K.lathe((0, 0, Z - 4.8), (0, 0, Z + 0.16), [(0, RH), (1, RH)], 64, False)
    K.lathe((0, 0, Z - 3.7), (0, 0, Z - 3.69), [(0, 4.5), (0, RH), (1, RH)], 64, False)
    K.lathe((0, 0, Z - 4.8), (0, 0, Z - 3.7), [(0, 4.5), (1, 4.5)], 64, False)
    K.mat("rust")
    K.lathe((0, 0, Z + 0.1), (0, 0, Z + 0.19), [(0, RH), (0, RH + 0.09), (1, RH + 0.09), (1, RH)], 64, False)
    for i in range(20):
        a = math.radians(15 + 18 * i)

        def frame(a):
            e = V(math.cos(a), math.sin(a), 0)
            t = V(-e[1], e[0], 0)
            return lambda r, w, z: e * r + t * w + up * (Z + z)

        at = frame(a)
        K.mat("steelD").beam(at(5.42, 0, -3.7), at(5.42, 0, -0.35), 0.8, 0.7)
        K.mat("grey").beam(at(5.02, 0, -3.3), at(5.02, 0, -1.25), 0.72, 0.1, up=at(1, 0, 0) - at(0, 0, 0))
        K.mat("rust")
        for w in (-0.2, 0.2):
            K.beam(at(4.75, w, -3.72), at(5.0, w * 0.4, -3.15), 0.08)
        # jaw: two cheeks on a pin, gripping block and the cylinder that drives it
        K.mat("steel")
        for w in (-0.2, 0.2):
            K.slab([at(5.35, w, -1.1), at(4.7, w, -0.7), at(4.55, w, 0.18), at(5.05, w, 0.22)], 0.07)
        K.beam(at(4.98, 0, -0.18), at(4.35, 0, -0.1), 0.34, 0.26)
        K.beam(at(4.66, 0, 0), at(4.62, 0, 0.3), 0.46, 0.16)
        for r, z in ((5.0, -0.02), (5.05, -0.75)):
            K.tube(at(r, -0.31, z), at(r, 0.31, z), 0.07, 8)
        K.tube(at(5.05, 0, -1.15), at(4.85, 0, -0.45), 0.09, 8)
        # armour between the clamps
        bt = frame(a + math.radians(9))
        K.mat("concL").beam(bt(5.76, 0, -3.5), bt(5.76, 0, -0.12), 0.5, 0.16)
        K.mat("dark")
        for z in (-1.0, -1.45):
            K.beam(bt(5.67, 0, z), bt(5.67, 0, z + 0.1), 0.24, 0.04)
        if i in (14, 18):
            continue  # under the south and east housings
        # hood swung up and out: thick cap with clipped inner corners on two arms, 0.43 m above the deck
        lo = [(5.95, -0.64), (5.95, 0.64), (5.05, 0.64), (4.78, 0.4), (4.78, -0.4), (5.05, -0.64)]
        hi = [0.24, 0.24, 0.4, 0.43, 0.43, 0.4]
        K.mat("white" if i % 5 in (0, 2, 3) else "grey").add(
            [at(r, w, z - 0.14) for (r, w), z in zip(lo, hi)] + [at(*p, z) for p, z in zip(lo, hi)],
            [(0, 1, 2, 3, 4, 5), (6, 11, 10, 9, 8, 7)]
            + [(k, k + 6, (k + 1) % 6 + 6, (k + 1) % 6) for k in range(6)],
        )
        for w in (-0.58, 0.58):
            K.slab([at(5.86, w, -0.6), at(5.6, w, -0.6), at(5.15, w, 0.24), at(5.86, w, 0.12)], 0.06)


def housing(K, o, ang, back, roof, w, hood, wh, small, belly=None):
    """tan service box on the deck and its white hood over the edge, along an axis from o at angle ang.
    roof: (end of the box, height); hood: side profile (s, z) from the ridge; wh: half widths per hood point;
    small: inner end and half width of the quick-disconnect cover between box and booster;
    belly: closed lower part of the hood as sections (s, z, c0, c1)"""
    d = V(math.cos(math.radians(ang)), math.sin(math.radians(ang)), 0)
    t = V(-d[1], d[0], 0)

    def at(s, c, z):
        return V(*o, 0) + d * s + t * c + V(0, 0, z)

    def prof(q, c0, c1):
        """side profile q (s, z) closed between c0 and c1"""
        n = len(q)
        K.add(
            [at(s, c0, z) for s, z in q] + [at(s, c1, z) for s, z in q],
            [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))]
            + [(i, i + n, (i + 1) % n + n, (i + 1) % n) for i in range(n)],
        )

    s1, zr = roof
    # box; its inner end leans towards the ring (Dec 2026 photo)
    K.mat("concL")
    prof(
        [(back - 1.05, Z - 0.1), (s1, Z - 0.1), (s1, zr - 0.12), (back, zr - 0.12), (back - 0.7, zr - 2.3)],
        -w,
        w,
    )
    K.mat("tan")
    mid = (back + s1) / 2
    for a, b in ((back - 0.06, mid - 0.02), (mid + 0.02, s1 + 0.02)):
        prof([(a, zr - 0.12), (b, zr - 0.12), (b, zr), (a, zr)], -w - 0.06, w + 0.06)
        K.mat("steelD")
        for c in (-w * 0.55, w * 0.55):
            K.beam(at((a + b) / 2, c - 0.12, zr + 0.06), at((a + b) / 2, c + 0.12, zr + 0.06), 0.1, 0.16)
        K.mat("tan")
    K.mat("steelD")
    for c in (-w - 0.02, w + 0.02):
        K.beam(at(mid, c, Z), at(mid, c, zr - 0.15), 0.05, 0.04)
        K.beam(at(back - 0.35, c, Z + 2.1), at(s1, c, Z + 2.1), 0.04, 0.05)
    # access doors on both sides near the inner end
    for sg in (-1, 1):
        c = sg * (w + 0.03)
        a, b = back + 0.25, back + 1.2
        K.mat("concD").beam(at((a + b) / 2, c, Z + 0.05), at((a + b) / 2, c, Z + 2.2), 0.08, 1.12, d)
        K.mat("concL").beam(
            at((a + b) / 2, c + sg * 0.05, Z + 0.12), at((a + b) / 2, c + sg * 0.05, Z + 2.12), 0.06, 0.94, d
        )
        K.mat("dark").beam(at(b - 0.15, c + sg * 0.11, Z + 1.0), at(b - 0.15, c + sg * 0.11, Z + 1.25), 0.06)
    n = len(hood)
    v = [at(s, -c, z) for (s, z), c in zip(hood, wh)] + [at(s, c, z) for (s, z), c in zip(hood, wh)]
    k = 1 if belly else 2
    K.mat("white").add(
        v,
        [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))]
        + [(i, i + n, i + n + 1, i + 1) for i in range(k)],
    )
    if belly:
        m = len(belly)
        v = [at(s, c, z) for s, z, c, _ in belly] + [at(s, c, z) for s, z, _, c in belly]
        K.mat("grey").add(
            v,
            [tuple(range(m)), tuple(range(2 * m - 1, m - 1, -1))]
            + [(i, i + m, (i + 1) % m + m, (i + 1) % m) for i in range(m)],
        )
        K.mat("steelD").beam(v[2], v[2 + m], 0.12, 0.2)
    else:
        K.mat("grey").add([v[i] for i in (2, 3, 3 + n, 2 + n)], [(0, 1, 2, 3)])
        K.mat("concL").beam(at(hood[2][0], -wh[2], hood[2][1]), at(hood[2][0], wh[2], hood[2][1]), 0.1, 0.12)
    K.mat("concL").beam(
        at(hood[0][0], 0, hood[0][1] + 0.02), at(hood[1][0], 0, hood[1][1] + 0.02), 0.06, 0.05
    )
    # quick-disconnect cover: roof, cheeks above the hoses, open below; hoses run to the booster skirt
    sm, ws = small
    K.mat("steel").hexa(
        [
            at(s, c, z)
            for z in (0, 0.1)
            for s, c, z in (
                (sm, -ws - 0.1, Z + 2.0 + z),
                (back, -ws - 0.1, Z + 2.35 + z),
                (back, ws + 0.1, Z + 2.35 + z),
                (sm, ws + 0.1, Z + 2.0 + z),
            )
        ]
    )
    for c in (-ws, ws):
        K.slab(
            [
                at(sm, c, Z + 1.35),
                at(back - 0.6, c, Z + 0.2),
                at(back - 0.3, c, Z + 2.33),
                at(sm, c, Z + 2.0),
            ],
            0.08,
        )
        K.mat("steelD").beam(at(sm + 0.1, c, Z + 0.1), at(sm + 0.1, c, Z + 1.4), 0.12)
        K.mat("steel")
    K.mat("dark").beam(at(back - 0.8, 0, Z + 0.1), at(back - 0.8, 0, Z + 2.2), 2 * ws - 0.2, 0.2, d)
    for j, c in enumerate(np.linspace(-ws + 0.3, ws - 0.3, 5)):
        K.mat("white" if j % 2 else "steelD")
        z = Z + 0.75 + 0.35 * (j % 3)
        K.pipe(
            [
                at(back - 0.7, c, z - 0.35),
                at(back - 1.1, c, z - 0.3),
                at(sm + 0.15, c, z),
                at(sm - 0.3, c, z),
            ],
            0.1,
            8,
        )
        K.mat("steel").tube(at(sm - 0.12, c, z), at(sm - 0.02, c, z), 0.17, 10)
    return at


def wing(K, A, B, C, blocks, rg):
    """triangular flank A (deck corner), B (foot corner), C (tip) with rectangular slabs.
    blocks: (u0, u1, v0, v1, rows), u from B towards C and v up the slope, both in metres"""
    N = unit(np.cross(C - B, A - B))
    N = N if N[1] < 0 else -N
    eu = unit(C - B)
    ev = unit((A - B) - eu * ((A - B) @ eu))
    K.mat("concD").add(
        [A, B, C, A - N * 1.2, B - N * 1.2, C - N * 1.2],
        [(0, 1, 2), (5, 4, 3), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)],
    )
    tri = [(0, 0), ((C - B) @ eu, 0), ((A - B) @ eu, (A - B) @ ev)]
    for u0, u1, v0, v1, rows in blocks:
        for r in range(rows):
            a, b = v0 + (v1 - v0) * r / rows + 0.03, v0 + (v1 - v0) * (r + 1) / rows - 0.03
            q = clip([(u0 + 0.03, a), (u1 - 0.03, a), (u1 - 0.03, b), (u0 + 0.03, b)], tri)
            n = len(q)
            if n < 3:
                continue
            j = 0.02 + 0.12 * rg.random()
            q = [B + eu * u + ev * w + N * j for u, w in q]
            K.mat("conc" if rg.random() < 0.7 else "tan").add(
                q + [p - N * 0.4 for p in q],
                [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))]
                + [(i, i + n, (i + 1) % n + n, (i + 1) % n) for i in range(n)],
            )
    return N


# strips of a sloped coping: (from, to) across the width, height, joints down the slope, material
SOUTH = (
    (0.0, 0.31, 0.22, (0, 0.23, 0.37, 0.57, 0.79, 1), "concL"),
    (0.33, 0.66, 0.1, (0, 0.18, 0.36, 0.71, 1), "concL"),
    (0.68, 1.0, 0.1, (0, 0.1, 0.26, 0.35, 0.52, 0.69, 1), "conc"),
)
NORTH = ((0.0, 1.0, 0.12, tuple(i / 7 for i in range(8)), "concL"),)


def leg(K, xc, xf, yo0, yo1, yi, strips, hatch=False):
    """sloped coping from the deck corner (xc) to the ground (xf), outer edge yo0 -> yo1, inner edge yi"""
    sx = 1 if xf > xc else -1
    q = [(xc, yo0, Z - 0.1), (xf, yo1, 0), (xf + sx * 0.2, yo1, 0), (xc + sx * 0.2, yo0, Z - 0.1)]
    v = q + [(x, yi, z) for x, _, z in q]
    K.mat("concD").add(
        v, [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (3, 2, 6, 7), (0, 3, 7, 4), (1, 5, 6, 2)]
    )
    n = unit(V(sx * Z, 0, abs(xf - xc)))

    def Q(t, k, h=0):
        return (
            V(
                xc + (xf - xc) * t + sx * 0.2,
                (yo0 + (yo1 - yo0) * t) * (1 - k) + yi * k,
                (Z - 0.1) * (1 - t),
            )
            + n * h
        )

    def slab(t0, t1, k0, k1, h0, h1):
        q = [(t0, k0), (t0, k1), (t1, k1), (t1, k0)]
        K.hexa([Q(*p, h0) for p in q] + [Q(*p, h1) for p in q])

    for k0, k1, h, joints, m in strips:
        for a, b in zip(joints, joints[1:]):
            if hatch and k0 == 0.33 and b == 1:
                b = 0.86
            K.mat(m)
            slab(a + 0.0015, b - 0.0015, k0, k1, -0.2, h)
    if len(strips) > 1:
        K.mat("steelD").beam(Q(0, 0.32, 0.2), Q(1, 0.32, 0.2), 0.05, 0.3)
        K.mat("grey").hexa(
            [
                Q(t, k, h)
                for h in (0.2, 0.45)
                for t, k in ((0.63, 0.12), (0.63, 0.2), (0.645, 0.2), (0.645, 0.12))
            ]
        )
    if hatch:  # access hatch at the foot of the middle strip
        K.mat("steelD")
        slab(0.863, 0.985, 0.34, 0.65, -0.1, 0.06)
        K.mat("white")
        slab(0.87, 0.978, 0.36, 0.63, 0.06, 0.13)
        K.mat("dark").beam(Q(0.95, 0.45, 0.17), Q(0.95, 0.54, 0.17), 0.05)


def kerb(K, top, toe, xi, yi, s, h, dark=False):
    """low battered wall along the trench, from the wing at xi to a sloped end (crest at top, foot at toe);
    yi = trench face, s = outward direction, h = height. The south faces are dark up to a thin light rim
    (video f1, f300, f700)"""

    def out(z):
        return yi + s * (1.45 - 0.25 * z / h)

    def end(z):
        return toe + (top - toe) * z / h

    inner = [(xi, yi, 0), (toe, yi, 0), (top, yi, h), (xi, yi, h)]
    outer = [(x, out(z), z) for x, _, z in inner]
    K.mat("conc").hexa(outer + inner if (toe > xi) == (s > 0) else inner + outer)
    K.mat("concD")
    d = 1 if toe > xi else -1
    for x in np.arange(xi + 3 * d, top - d, 3.05 * d):  # joints across the crest
        K.beam((x, yi, h), (x, out(h), h), 0.04, 0.02)
    if dark:
        a, b = 0.02, h - 0.15
        q = [(xi, a), (end(a) - 0.15 * d, a), (end(b) - 0.15 * d, b), (xi, b)]
        q = [(x, out(z) + s * 0.02, z) for x, z in q]
        K.mat("black").slab(q if d > 0 else [q[1], q[0], q[3], q[2]], 0.03)


def north_wall(K):
    """pipes on the shaded north wall (Dec 2026 photo, brightened)"""
    K.mat("grey").tube((-8.0, NLY + 0.5, 0), (-8.0, NLY + 0.5, Z - 1.3), 0.42, 16)
    K.pipe([(-8.0, NLY + 0.5, Z - 1.5), (-8.0, NLY + 0.5, Z - 0.6), (-8.0, YN - 0.2, Z - 0.6)], 0.4, 16, 1.2)
    K.mat("steelD")
    for z in (0.1, 6.4, Z - 1.6):
        K.tube((-8.0, NLY + 0.5, z), (-8.0, NLY + 0.5, z + 0.12), 0.54, 16)
    for z in (3.2, 9.6):
        K.beam((-8.0, YN - 0.1, z), (-8.0, NLY + 0.5, z), 0.25)
    K.tube((-6.9, YN + 0.12, 0), (-6.9, YN + 0.12, Z - 1.2), 0.07, 8)
    K.mat("grey").pipe([(-4.4, YN + 0.55, 0.05), (-4.4, YN + 0.55, 9.3), (-4.4, YN - 0.1, 9.3)], 0.14, 10)
    K.mat("steelD")
    for z in (0.8, 3.5, 6.2, 8.6):
        K.beam((-4.4, YN - 0.1, z), (-4.4, YN + 0.5, z), 0.1)
    K.mat("grey").box((-5.9, YN + 0.05, 0.55), (-5.4, YN + 0.45, 1.35))
    K.mat("steelD").tube((-5.65, YN + 0.25, 0), (-5.65, YN + 0.25, 0.6), 0.09, 8)
    K.pipe(
        [(9.4, YN + 0.12, 0.1), (9.4, YN + 0.12, 9), (9.7, YN + 0.12, 10), (9.7, YN + 0.12, Z - 0.9)], 0.06, 6
    )


# Flame deflector: 62 water pipes a side, 48 across the middle and 7 up each bank, under a round cap
PITCH = 0.222  # between pipes: 8 inch pipe (0.219 m) side by side fills the measured width
PIPE_R = 0.103  # a little thin, so the grooves show at a distance
FLAT, SIDE = 48, 7
YC = (TS + TN) / 2
HALF = FLAT * PITCH / 2  # half width of the middle part
BANK_W = SIDE * PITCH * math.sqrt(0.5)  # width, and height, of a bank
RIDGE = (1.0, 0.4)  # foot of the ridge cap (x, z)
TURN = (5.1, -4.85)  # end of the straight slope, where the pipes turn from bare steel to brown
MOUTH = (13.3, FZ + 0.13)  # open lower ends


def run():
    """one pipe of the middle part, ridge to mouth: [(x, z, normal x, normal z)], index of TURN, index of the
    start of the level part"""
    a = math.atan2(RIDGE[1] - TURN[1], TURN[0] - RIDGE[0])
    t = (TURN[1] - MOUTH[1]) / math.sin(a)  # tangent length of the bend
    r = t / math.tan(a / 2)
    x0 = TURN[0] + t * math.cos(a) + t  # the level part starts here
    n = (math.sin(a), math.cos(a))
    out = [(*RIDGE, *n), (*TURN, *n)]
    for k in range(1, 8):
        b = a * (1 - k / 7)
        out.append((x0 - r * math.sin(b), MOUTH[1] + r * (1 - math.cos(b)), math.sin(b), math.cos(b)))
    return out + [(*MOUTH, 0, 1)], 1, 8


def deflector(K):
    """two-sided flame bucket: pipes, plate cheeks along the walls, ridge cap"""
    path, turn, level = run()

    def at(i, sx, y, h):
        """point i of the run on side sx, raised h along the normal"""
        x, z, nx, nz = path[i]
        return V(sx * (x + nx * h), y, z + nz * h)

    pipes = [(YC + (i - (FLAT - 1) / 2) * PITCH, 0, 0) for i in range(FLAT)]
    for sg in (-1, 1):
        for k in range(SIDE):
            d = (k + 0.5) * PITCH * math.sqrt(0.5)
            pipes.append((YC + sg * (HALF + d), d, -sg))
    pipes.sort()

    def shell(sx, y, h, lean, stations, r):
        """upper part of a pipe through `stations` = (point on the axis, normal), closed underneath"""
        v = []
        for p, n in stations:
            o = unit(n + V(0, lean, 0))  # away from the bed: banks lean to the middle
            side = unit(np.cross(o, V(n[2], 0, -n[0])))
            for q in range(7):
                c = math.radians(-10 + 200 * q / 6)
                v.append(p + side * r * math.cos(c) + o * r * math.sin(c))
        m = len(stations)
        K.add(
            v,
            [
                (j * 7 + i, j * 7 + (i + 1) % 7, (j + 1) * 7 + (i + 1) % 7, (j + 1) * 7 + i)
                for j in range(m - 1)
                for i in range(7)
            ]
            + [tuple(range(7)), tuple(range(7 * m - 1, 7 * m - 8, -1))],
        )

    for sx in (-1, 1):
        for i, (y, h, lean) in enumerate(pipes):

            def st(j):
                n = path[j][2:]
                return at(j, sx, y, h), V(sx * n[0], 0, n[1])

            K.mat("pipeU")
            shell(sx, y, h, lean, [st(0), st(turn)], PIPE_R)
            # couplings: two staggered rows below the ridge, one above the brown part
            a, b = st(0)[0], st(turn)[0]
            for t in (0.32 if i % 2 else 0.4, 0.9):
                n = st(0)[1]
                d = unit(b - a)
                c = a + (b - a) * t
                shell(sx, y, h, lean, [(c - d * 0.09, n), (c + d * 0.09, n)], 0.12)
            K.mat("pipeL")
            shell(sx, y, h, lean, [st(j) for j in range(turn, level + 1)], PIPE_R)
            K.mat("pipeU" if lean else "dusty")
            p, n = st(level)
            q = at(len(path) - 1, sx, y, h)
            shell(sx, y, h, lean, [(p, n), (q - V(sx * 0.3, 0, 0), n)], PIPE_R)
            # open end: a full ring with a plug set back inside
            K.lathe(
                q - V(sx * 0.3, 0, 0), q, [(0, PIPE_R), (1, PIPE_R), (1, 0.092), (0.35, 0.092)], 12, False
            )
            K.mat("black").tube(q - V(sx * 0.21, 0, 0), q - V(sx * 0.19, 0, 0), 0.093, 12)
        # bed under the pipes, so nothing shows between them
        ys = [(YC - HALF - BANK_W, BANK_W), (YC - HALF, 0), (YC + HALF, 0), (YC + HALF + BANK_W, BANK_W)]
        m = len(path)
        K.mat("dark").add(
            [
                at(j, sx, y, h - 0.04) - (V(sx * 0.35, 0, 0) if j == m - 1 else 0)
                for j in range(m)
                for y, h in ys
            ],
            [
                (j * 4 + i, j * 4 + i + 1, j * 4 + i + 5, j * 4 + i + 4)
                for j in range(m - 1)
                for i in range(3)
            ],
        )
        # cheeks between the banks and the walls, ending in hollow steel boxes
        for y0, y1 in ((TS, YC - HALF - BANK_W), (YC + HALF + BANK_W, TN)):
            h = BANK_W + 0.06
            top = [at(j, sx, 0, h) for j in range(m)]
            top[-1][0] -= sx * 0.9
            K.mat("dusty").extr(
                [(p[0], p[2]) for p in top] + [(top[-1][0], FZ), (sx * 0.5, FZ), (sx * 0.5, top[0][2])],
                y0,
                y1,
                "y",
            )
            e = top[-1]
            K.mat("grey")
            for u in (y0 + 0.04, y1 - 0.04):
                K.slab(
                    [(e[0], u, FZ), (e[0] + sx * 0.7, u, FZ), (e[0] + sx * 0.35, u, e[2]), (e[0], u, e[2])],
                    0.06,
                )
            K.box((min(e[0], e[0] + sx * 0.4), y0, e[2] - 0.08), (max(e[0], e[0] + sx * 0.4), y1, e[2]))
            K.mat("black").box(
                (min(e[0], e[0] + sx * 0.02), y0 + 0.1, FZ),
                (max(e[0], e[0] + sx * 0.02), y1 - 0.1, e[2] - 0.1),
            )
            K.mat("steelD")
            for j in (0, turn):  # plate joints across the cheek
                p = at(j, sx, 0, h)
                K.beam((p[0], y0, p[2]), (p[0], y1, p[2]), 0.05, 0.03)
    ridge(K)


def ridge(K):
    """round perforated cap along the crest; both ends open into flat facets that climb with the banks"""
    x, z = RIDGE
    an = [math.pi * i / 12 for i in range(13)]
    inn = [(x * math.cos(a), z + x * math.sin(a)) for a in an]
    lip = [(x + 0.05, z - 0.12), (x + 0.05, z)]
    prof = lip + inn + [(-p, q) for p, q in lip[::-1]]
    K.mat("pipeU").extr(prof, YC - HALF, YC + HALF, "y")
    K.mat("steelD")
    for y in (YC - HALF, YC, YC + HALF):
        for a, b in zip(inn, inn[1:]):
            K.beam((a[0], y, a[1]), (b[0], y, b[1]), 0.05, 0.03)
    # facets, east to west: on the cap and at the top of the bank
    nx, nz = run()[0][0][2:]
    h = BANK_W + 0.08
    foot = (x + nx * h, z + nz * h)
    outer = [foot, (1.45, 2.05), (0.62, 2.5)]
    outer += [(-p, q) for p, q in outer[::-1]]
    inner = [(x * math.cos(a), z + x * math.sin(a)) for a in np.linspace(0, math.pi, 6)]
    for sg, wall in ((-1, TS), (1, TN)):
        y0, y1 = YC + sg * HALF, YC + sg * (HALF + BANK_W)
        for i in range(5):
            K.mat("dusty" if i in (0, 4) else "pipeU")
            a, b, c, d = inner[i], inner[i + 1], outer[i + 1], outer[i]
            K.add([(a[0], y0, a[1]), (b[0], y0, b[1]), (c[0], y1, c[1]), (d[0], y1, d[1])], [(0, 1, 2, 3)])
            K.add(
                [(d[0], y1, d[1]), (c[0], y1, c[1]), (c[0], wall, c[1]), (d[0], wall, d[1])], [(0, 1, 2, 3)]
            )
            K.mat("steelD").beam((a[0], y0, a[1]), (d[0], y1, d[1]), 0.04, 0.03)


def floor_z(x):
    """height of the trench floor and its ramps"""
    return max(FZ, FZ * min((x - WE) / (FW - WE), (38.6 - x) / (38.6 - FE)))


JOINTS = (-21.2, -15.0, -8.6, -2.3, 4.0, 10.3, 16.6, 22.9)  # plate joints: the first three were measured
COURSES = (5.85, 3.6, 1.35, -0.95, -3.2, -5.4)  # and the level ones between the plates


def cladding(K, y, s, xw, xe):
    """steel plates on a trench wall (face y, outward s) from the floor up to the copings: one fine sheet
    whose tone carries the soot next to the deflector, with weld seams and the bolted plates at the portals"""

    def top(x):
        if x < XW:
            z = (Z - 1.2) * (x - xw) / (XW - xw)
        else:
            z = (Z - 1.2) * (xe - x) / (xe - XE)
        return min(max(z, 0.0), 9.0)

    def tone(x, z):
        """0.5 = clean plate, 0 = black. The patch is read off frames of July 2026, its softness is a guess"""
        u = math.hypot((abs(x) - 9.0) / 4.4, (z + 1.2 - 0.12 * (abs(x) - 9.0)) / 3.0)
        u += 0.07 * math.sin(1.9 * x + z) + 0.05 * math.sin(2.7 * z - 0.8 * x)
        soot = min(max((1.15 - u) / 0.5, 0), 1)
        return 0.5 - 0.47 * soot * soot * (3 - 2 * soot)

    xs, rows = np.arange(WE + 0.2, 38.5, 0.45), 24
    v = [
        (x, y - s * 0.02, floor_z(x) + (top(x) - floor_z(x)) * j / rows) for x in xs for j in range(rows + 1)
    ]
    n = rows + 1
    K.mat("trenchW").add(
        v,
        [
            (i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1)
            for i in range(len(xs) - 1)
            for j in range(rows)
        ],
        [tone(x, z) for x, _, z in v],
    )
    K.mat("pipeL")
    f = y - s * 0.03
    for x in (*JOINTS, -27.4, -33.6, 29.2, 35.4):
        K.beam((x, f, floor_z(x)), (x, f, top(x)), 0.035, 0.03)
    for z in COURSES:
        ok = [x for x in np.arange(WE + 0.3, 38.4, 0.1) if floor_z(x) < z - 0.05 and top(x) > z + 0.05]
        K.beam((ok[0], f, z), (ok[-1], f, z), 0.03, 0.035)
    # bolted plates under each lintel
    for sx, x in ((-1, XW), (1, XE)):
        for a, b, z0, z1 in (
            (-1.5, -0.1, 4.7, 6.3),
            (0, 0.9, 3.2, 6.6),
            (1.0, 1.8, 4.2, 5.8),
            (-0.6, 0.6, 2.0, 3.0),
        ):
            p, q = sorted((x - sx * a, x - sx * b))
            K.mat("pipeU").box((p, min(f, f - s * 0.05), z0), (q, max(f, f - s * 0.05), z1))
            K.mat("steelD")
            for u in np.arange(p + 0.2, q - 0.1, 0.35):
                for w in np.arange(z0 + 0.2, z1 - 0.1, 0.4):
                    K.tube((u, f - s * 0.05, w), (u, f - s * 0.11, w), 0.05, 6)
    # sloped concrete foot along floor and ramps
    K.mat("concD")
    for lo, hi in ((WE + 0.5, FW), (FW, -14.4), (14.4, FE), (FE, 38.0)):
        a, b = [(x, floor_z(x)) for x in (lo, hi)]
        K.hexa(
            [
                (a[0], y, a[1] - 0.1),
                (a[0], y - s * 0.55, a[1] - 0.1),
                (b[0], y - s * 0.55, b[1] - 0.1),
                (b[0], y, b[1] - 0.1),
                (a[0], y, a[1] + 0.5),
                (a[0], y - s * 0.5, a[1] + 0.12),
                (b[0], y - s * 0.5, b[1] + 0.12),
                (b[0], y, b[1] + 0.5),
            ]
        )


def ceiling(K):
    """steel underside of the deck round the ring, with sloped plates in the four corners"""
    z, n = 9.0, 32
    x0, x1 = XW + 0.3, XE - 0.3
    K.mat("grey")
    an = [2 * math.pi * i / n for i in range(n)]
    ou = []
    for a in an:
        c, s = math.cos(a), math.sin(a)
        k = min(
            (x1 if c > 0 else x0) / c if abs(c) > 1e-6 else 1e9,
            (TN if s > 0 else TS) / s if abs(s) > 1e-6 else 1e9,
        )
        ou.append((k * c, k * s, z))
    K.add(
        [(5.3 * math.cos(a), 5.3 * math.sin(a), z) for a in an] + ou,
        [(i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)],
    )
    # number band at the foot of the ring
    K.lathe(
        (0, 0, 8.4), (0, 0, 10.3), [(1, 4.5), (0.35, 4.6), (0, 5.15), (0.05, 5.35), (0.4, 5.35)], 64, False
    )
    for x, sx in ((x0, -1), (x1, 1)):
        for y, sy in ((TS, -1), (TN, 1)):
            a, b, c = (x, y, z), (x - sx * 2.6, y, z), (x, y - sy * 2.6, z)
            K.add([a, b, c, (x, y, ZL)], [(1, 2, 3)])


def portal(K, sx, x):
    """plain steel lintel under the deck edge, stiffened along its foot"""
    xs, xn = ex(x, TS), ex(x, TN)
    z0, z1 = ZL, Z - 0.7
    q = [(xn, TN, z0), (xs, TS, z0), (xs, TS, z1), (xn, TN, z1)]
    K.mat("grey").panels(q if sx < 0 else [q[1], q[0], q[3], q[2]], 1, 5, 0.45, 0.02, 0.0, 4)
    K.mat("steelD").beam((xs, TS, z0 - 0.02), (xn, TN, z0 - 0.02), 0.5, 0.12)
    # flat bars hanging down the walls on both sides of the opening
    K.mat("grey")
    for xi, y in ((xs, TS + 0.12), (xn, TN - 0.12)):
        for d in (0.1, 1.3):
            K.beam((xi - sx * d, y, 2.9), (xi - sx * d, y, z0 + 0.3), 0.16, 0.12)


def build():
    K = Kit("GRP_mount")
    K.frame((0, 0, 0), -7.5)
    K.mat("pad").add(
        [(CUT, -7.6, -0.02), (WE, -7.6, -0.02), (WE, 6.6, -0.02), (CUT, 6.6, -0.02)], [(0, 1, 2, 3)]
    )
    rg = np.random.default_rng(1)
    deck(K)
    ring(K)

    # south face: ribbed piers and bays
    def sface(s, yt, yf):
        def P(x, z, o=0):
            return (x, yt + (yf - yt) * (1 - z / Z) + s * o, z)

        def pan(x0, x1, z0, z1, r, c, o, seed, mat="conc"):
            q = [P(x0, z0, o), P(x1, z0, o), P(x1, z1, o), P(x0, z1, o)]
            K.mat(mat).panels(q if s < 0 else [q[1], q[0], q[3], q[2]], r, c, 0.4, 0.05, 0.09, seed)

        def back(x0, x1, z0, z1, o0, o1):
            q = [P(x0, z0, o0), P(x1, z0, o0), P(x1, z1, o0), P(x0, z1, o0)]
            K.hexa([P(x0, z0, o1), P(x1, z0, o1), P(x1, z1, o1), P(x0, z1, o1)] + q)

        # solid behind the slabs, open at the two door bays
        K.mat("concD")
        back(XW, XE, 4.2, Z - 0.3, -0.05, -1.6)
        for x0, x1 in ((XW, -6.45), (-2.25, 1.5), (5.45, XE)):
            back(x0, x1, 0, 4.2, -0.05, -3.2)
        zs = 13.2
        pan(XW, XE, zs, Z - 0.1, 1, 3, 0.15, 1)
        pan(-9.35, -6.5, 0, zs, 11, 1, 0.35, 2)
        pan(5.5, 8.4, 0, zs, 11, 1, 0.35, 3)
        pan(-2.2, 1.45, 0, zs, 11, 1, 0.35, 4)  # piers
        pan(-6.45, -2.25, 4.2, zs, 8, 1, 0, 5)
        pan(1.5, 5.45, 4.2, zs, 8, 1, 0, 6)  # recessed bays above doors
        pan(XW, -9.4, 0, zs, 6, 1, 0.5, 7, "concL")
        pan(8.45, XE, 0, zs, 6, 1, 0.5, 8, "concL")  # corner quoins
        K.mat("rust")
        for x in (-6.47, -2.22, 1.47, 5.47):
            K.beam(P(x, 0.1, 0.1), P(x, zs, 0.1), 0.09)
        return P

    P = sface(-1, YS, FS)
    # doors in deep reveals with dark cheeks, handles on the outer sides, a lamp over each
    for x0, x1, sg in ((-6.45, -2.25, -1), (1.5, 5.45, 1)):
        K.mat("dark").box((x0, -16.3, 0), (x1, -16.1, 4.3))
        K.box((x0 - 0.05, -18.6, 0), (x0 + 0.03, -16.1, 4.2))
        a, b = (x0 + 0.3, x1 - 0.7) if sg < 0 else (x0 + 0.36, x1 - 0.28)
        K.mat("grey").box((x0 + 0.22, -16.78, 0), (x1 - 0.1, -16.3, 4.15))
        K.mat("white").box((a, -16.9, 0.15), (b, -16.75, 4.05))
        K.mat("grey")
        for z in (1.35, 2.7):
            K.box((a + 0.05, -16.93, z), (b - 0.05, -16.9, z + 0.05))
        K.mat("steelD")
        xh, xg = (a + 0.1, b) if sg < 0 else (b - 0.1, a)
        K.box((xh - 0.11, -17.05, 1.78), (xh + 0.11, -16.9, 2.04))
        for z in (0.6, 2.0, 3.4):
            K.box((xg - 0.08, -16.96, z), (xg + 0.08, -16.88, z + 0.3))
        K.mat("concD").box((x0, -17.5, 4.12), (x1, -16.1, 4.3))
        K.mat("dark").cbox(((x0 + x1) / 2, -17.55, 4.22), (0.42, 0.3, 0.2))

    def hood(x0, x1, z0, z1, o, flare=0):
        a, b, c, d = P(x0 - flare, z0, o), P(x1 + flare, z0, o), P(x1, z1, 0.35), P(x0, z1, 0.35)
        e, g = P(x0 - flare, z0, 0.1), P(x1 + flare, z0, 0.1)
        K.mat("white").add([a, b, c, d, e, g], [(0, 1, 2, 3), (0, 3, 4), (1, 5, 2)])
        K.mat("black").add([a, b, g, e], [(0, 1, 2, 3)])

    hood(-9.2, -6.5, 4.4, 6.5, 1.25)
    hood(5.65, 8.35, 4.4, 6.5, 1.25)

    def beak(xc):
        """small folded hood at the top of the wall: flat front between two splayed cheeks"""
        a, b, c, d = (
            P(xc - 0.36, 14.9, 0.3),
            P(xc + 0.36, 14.9, 0.3),
            P(xc + 0.36, 12.95, 1.15),
            P(xc - 0.36, 12.95, 1.15),
        )
        e, g = P(xc - 0.97, 13.25, 0.12), P(xc + 0.97, 13.25, 0.12)
        K.mat("white").add([a, b, c, d, e, g], [(0, 3, 2, 1), (0, 4, 3), (1, 2, 5)])
        K.mat("black").add([e, d, c, g], [(0, 1, 2, 3)])

    beak(-3.5)
    beak(3.02)
    # south wings: slab layout read off the rectified April 2026 photo
    A, B, C = V(XE, YS, Z), V(XE, FS, 0), V(*TIPE, 0)
    N = wing(
        K,
        A,
        B,
        C,
        [
            (0, 2.65, 0, 11.2, 7),
            (2.65, 6.1, 0, 11.2, 7),
            (6.1, 8.0, 0, 5.2, 1),
            (8.0, 17, 0, 5.2, 4),
            (6.1, 17, 5.2, 11.2, 4),
            (0, 17, 11.2, 17, 4),
        ],
        rg,
    )
    # white hatch near the south-east deck corner
    q = []
    for x, z, o in ((10.4, 11.4, 0.45), (11.95, 11.4, 0.45), (11.5, 12.65, 0.2), (9.92, 12.7, 0.2)):
        y = A[1] - ((x - A[0]) * N[0] + (z - Z) * N[2]) / N[1]
        q.append(V(x, y, z) + N * o)
    K.mat("white").slab(q, 0.35)
    A, B, C = V(XW, YS, Z), V(XW, FS, 0), V(*TIPW, 0)
    N = wing(
        K,
        A,
        B,
        C,
        [
            (0, 3.2, 0, 11.2, 7),
            (3.2, 6.9, 0, 11.2, 7),
            (6.9, 8.4, 0, 5.0, 1),
            (8.4, 19, 0, 5.0, 3),
            (6.9, 19, 5.0, 11.2, 5),
            (0, 19, 11.2, 17, 4),
        ],
        rg,
    )
    # small white panel seen on it in f1 and f700
    q = []
    for x, z in ((-17.2, 4.5), (-16.75, 4.5), (-16.75, 5.3), (-17.2, 5.3)):
        q.append(V(x, A[1] - ((x - A[0]) * N[0] + (z - Z) * N[2]) / N[1], z) + N * 0.2)
    K.mat("white").slab(q, 0.2)
    # sloped legs beside the tunnel; the north side has no wings, only these legs and a plain wall
    leg(K, XE, TIPE[0], YS, TIPE[1], TS, SOUTH, True)
    leg(K, XW, TIPW[0], YS, TIPW[1], TS, SOUTH, True)
    K.mat("rust")
    for x, (xf, yf), sx in ((XE, TIPE, 1), (XW, TIPW, -1)):
        K.beam((x + sx * 0.1, YS, Z), (xf + sx * 0.1, yf, 0.1), 0.2)
    for x, xf in ((ex(XE, YN), NLE), (ex(XW, YN), NLW)):
        leg(K, x, xf, NLY, NLY, TN, NORTH)
        K.mat("conc").extr([(x, 0), (xf, 0), (x, Z - 0.1)], TN + 0.9, NLY - 0.02, "y")
    xw, xe = ex(XW, YN), ex(XE, YN)
    K.mat("concD").box((xw, YN - 0.9, 0), (xe, YN - 0.1, Z - 0.05))
    K.mat("conc").panels([(xe, YN, 0), (xw, YN, 0), (xw, YN, Z), (xe, YN, Z)], 6, 5, 0.3, 0.05, 0.03, 9)
    K.mat("concL").box((xw, YN, Z - 1.4), (xe, NLY, Z - 1.1))
    north_wall(K)
    # tunnel walls following the slope, header walls, trench walls with low kerbs
    for y, s in ((TS, -1), (TN, 1)):
        y0, y1 = (y - 1, y) if s < 0 else (y, y + 1)
        xw, xe = (TIPW[0], TIPE[0]) if s < 0 else (NLW, NLE)
        w = [
            (XW - 0.5, Z - 2),
            (xw, 0),
            (WE, 0),
            (WE, -0.8),
            (FW, FZ - 0.5),
            (FE, FZ - 0.5),
            (38.6, -0.8),
            (38.6, 0),
            (xe, 0),
            (XE + 0.5, Z - 2),
        ]
        K.mat("concD").extr(w, y0, y1, "y")
        yi = y1 if s < 0 else y0
        kerb(K, *WEND, xw + 0.3, yi, s, 1.1, s < 0)
        kerb(K, *EEND, xe - 0.3, yi, s, 1.0, s < 0)
        cladding(K, yi, s, xw, xe)
    # floor and slabbed ramps, kerb across each end
    y = [(WE, -0.3), (FW, FZ), (FE, FZ), (38.6, -0.3)]
    K.mat("dusty").add(
        [(x, TS, z) for x, z in y] + [(x, TN, z) for x, z in y], [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6)]
    )
    K.mat("conc")
    K.panels(
        [(WE, TN, -0.25), (WE, TS, -0.25), (FW, TS, FZ + 0.05), (FW, TN, FZ + 0.05)],
        10,
        3,
        0.1,
        0.05,
        0.02,
        5,
    )
    K.panels(
        [(38.6, TS, -0.25), (38.6, TN, -0.25), (FE, TN, FZ + 0.05), (FE, TS, FZ + 0.05)],
        10,
        3,
        0.1,
        0.05,
        0.02,
        6,
    )
    # west end kerb; the east ramp runs out level with the pad (Dec 2026 photo)
    a, b = WEND
    K.mat("conc").extr([(WE, 0), (WE, 1.1), (a, 1.1), (b, 0)], TS, TN, "y")
    K.mat("concL").box((38.6, TS, -0.3), (40.6, TN, 0.03))
    for sx, x in ((-1, XW - 0.6), (1, XE + 0.6)):
        portal(K, sx, x)
    ceiling(K)
    deflector(K)
    # hooded service housings, 72 deg apart on the ring: one over the south face, one over the east portal
    housing(
        K,
        (0.17, 0),
        -92,
        8.2,
        (12.0, 18.95),
        1.6,
        [(12.0, 18.9), (16.2, 14.9), (16.3, 8.4), (15.9, 8.4), (12.95, 14.9), (12.0, 14.9)],
        [1.62, 1.78, 1.76, 1.76, 1.7, 1.62],
        (4.95, 1.15),
    )
    housing(
        K,
        (0, -1.66),
        -19.6,
        6.7,
        (9.87, 19.05),
        1.45,
        [(9.87, 19.0), (14.45, 15.0), (10.4, 14.9), (9.87, 14.9)],
        [1.5, 1.7, 1.6, 1.5],
        (5.2, 1.15),
        [
            (14.42, 14.98, -1.68, 1.68),
            (14.55, 11.8, -2.97, 1.2),
            (10.85, 6.7, -2.3, 1.7),  # about 1 m below the lintel (docuseries, 5:58)
            (9.6, 7.2, -2.0, 1.65),
            (9.6, 14.92, -1.5, 1.5),
        ],
    )
    return K.done()
