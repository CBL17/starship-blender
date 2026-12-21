"""Pad 2 launch mount: hollow truncated pyramid over an E-W flame trench.

Local frame: ring centre, yaw -7.5.
South face, wing tips and both hooded housings are triangulated in video f1 + f700. Aerial photos (Nov 2025,
Apr 2026, Nov 2026) give the deck plan, clamp ring, slab layout, north legs and deflector pipes. The trench
plan is from the satellite.
Open issue: measured from the ring, the photos put the south deck edge at y = -11, the video at -12.9 (kept).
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
    """flat border, then four shallow facets meeting on hips that rise to the round opening"""
    x0, x1, y0, y1 = XW + 1.3, XE - 0.5, YS + 2.1, YN - 0.7
    rise = 0.15

    def out(a):
        c, s = math.cos(a), math.sin(a)
        return min(
            (x1 if c > 0 else x0) / c if abs(c) > 1e-6 else 1e9,
            (y1 if s > 0 else y0) / s if abs(s) > 1e-6 else 1e9,
        )

    hips = [math.atan2(y, x) % (2 * math.pi) for x in (x0, x1) for y in (y0, y1)]
    an = sorted({2 * math.pi * i / 48 for i in range(48)} | set(hips))
    m = len(an)
    inn = [(RH * math.cos(a), RH * math.sin(a)) for a in an]
    ou = [(out(a) * math.cos(a), out(a) * math.sin(a)) for a in an]
    v = [(*p, Z + rise) for p in inn] + [(*p, Z) for p in ou]
    K.mat("conc").add(v, [(i, i + m, (i + 1) % m + m, (i + 1) % m) for i in range(m)])
    A, B = [(XW, YS), (XE, YS), (ex(XE, YN), YN), (ex(XW, YN), YN)], [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    f = [(i, (i + 1) % 4, (i + 1) % 4 + 4, i + 4) for i in range(4)]
    K.mat("concL").add([(*p, Z) for p in A + B], f)
    K.mat("steelD").add(
        [(*p, z) for z in (Z, Z - 2.2) for p in A],
        [(i, i + 4, (i + 1) % 4 + 4, (i + 1) % 4) for i in range(4)],
    )
    # plate seams: hips, facet centre lines
    K.mat("concD")
    for a in [*hips, 0, math.pi / 2, math.pi]:
        e, r = V(math.cos(a), math.sin(a), 0), out(a)
        K.beam(e * RH + V(0, 0, Z + rise), e * r + V(0, 0, Z), 0.12, 0.05)
    # rolled lips over the two trench portals
    K.mat("concL")
    for x in (XW - 0.1, XE + 0.1):
        K.tube((ex(x, YS + 0.4), YS + 0.4, Z - 0.15), (ex(x, YN - 0.4), YN - 0.4, Z - 0.15), 0.35, 10)


def ring(K):
    """20 hold-down clamps standing inside the deck opening; the two service housings cover two of them"""
    up = V(0, 0, 1)
    K.mat("steelD")
    K.lathe((0, 0, Z - 4), (0, 0, Z + 0.16), [(0, RH), (1, RH)], 64, False)
    K.lathe((0, 0, Z - 2), (0, 0, Z - 1.99), [(0, 4.3), (0, RH), (1, RH)], 64, False)
    K.lathe((0, 0, Z - 4), (0, 0, Z - 2), [(0, 4.3), (1, 4.3)], 64, False)
    for i in range(20):
        a = math.radians(15 + 18 * i)
        e = V(math.cos(a), math.sin(a), 0)
        t = V(-e[1], e[0], 0)

        def at(r, w, z, e=e, t=t):
            return e * r + t * w + up * z

        K.mat("steelD").beam(at(5.35, 0, Z - 2), at(5.35, 0, Z - 0.2), 0.8, 0.9)
        K.mat("steel").beam(at(5.0, 0, Z - 0.25), at(4.3, 0, Z - 0.15), 0.5, 0.3)
        K.beam(at(4.85, 0, Z - 0.2), at(4.72, 0, Z + 0.75), 0.42, 0.3)
        K.mat("dark").beam(at(5.0, 0, Z + 0.3), at(4.7, 0, Z + 0.55), 0.6, 0.35)
        if i in (14, 18):
            continue  # under the south and east housings
        # hood: closed back and sides, sloped roof with clipped inner corners
        lo = [(5.87, -0.64), (5.87, 0.64), (5.0, 0.64), (4.72, 0.4), (4.72, -0.4), (5.0, -0.64)]
        hi = [Z + 0.95, Z + 0.95, Z + 1.2, Z + 1.25, Z + 1.25, Z + 1.2]
        K.mat("white" if i % 5 in (0, 2, 3) else "grey")
        K.add(
            [at(r, w, Z + 0.75) for r, w in lo] + [at(*p, z) for p, z in zip(lo, hi)],
            [(0, 1, 2, 3, 4, 5), (6, 11, 10, 9, 8, 7)]
            + [(k, k + 6, (k + 1) % 6 + 6, (k + 1) % 6) for k in range(6)],
        )
        K.beam(at(5.84, 0, Z - 0.6), at(5.84, 0, Z + 0.8), 0.06, 1.28)
        for w in (-0.61, 0.61):
            K.slab(
                [at(5.87, w, Z - 0.4), at(5.05, w, Z + 0.1), at(5.0, w, Z + 0.8), at(5.87, w, Z + 0.8)], 0.06
            )


def housing(K, o, ang, back, roof, w, hood, wh, small):
    """tan service box on the deck and its white hood over the edge, along an axis from o at angle ang.
    roof: (end of the box, height); hood: side profile (s, z) from the ridge; wh: half widths per hood point;
    small: outer end and half width of the low box that reaches the clamp ring"""
    d = V(math.cos(math.radians(ang)), math.sin(math.radians(ang)), 0)
    t = V(-d[1], d[0], 0)

    def at(s, c, z):
        return V(*o, 0) + d * s + t * c + V(0, 0, z)

    def block(s0, s1, c, z0, z1, z2=None):
        q = [(s0, -c), (s1, -c), (s1, c), (s0, c)]
        top = [z1, z2 or z1, z2 or z1, z1]
        K.hexa([at(*p, z0) for p in q] + [at(*p, z) for p, z in zip(q, top)])

    s1, zr = roof
    K.mat("concL")
    block(back, s1, w, Z - 0.1, zr - 0.18)
    K.mat("tan")
    block(back - 0.1, (back + s1) / 2 - 0.02, w + 0.08, zr - 0.18, zr)
    block((back + s1) / 2 + 0.02, s1 + 0.02, w + 0.08, zr - 0.18, zr)
    K.mat("concD")
    for c in (-w * 0.5, w * 0.5):
        K.beam(at(back + 0.5, c, zr), at(back + 0.5, c, zr + 0.22), 0.22)
    n = len(hood)
    v = [at(s, -c, z) for (s, z), c in zip(hood, wh)] + [at(s, c, z) for (s, z), c in zip(hood, wh)]
    K.mat("white").add(
        v,
        [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))]
        + [(i, i + n, i + n + 1, i + 1) for i in range(2)],
    )
    K.mat("black").add([v[i] for i in (2, 3, 3 + n, 2 + n)], [(0, 1, 2, 3)])
    K.mat("concL").beam(
        at(hood[0][0], 0, hood[0][1] + 0.02), at(hood[1][0], 0, hood[1][1] + 0.02), 0.06, 0.05
    )
    sm, ws = small
    K.mat("concD")
    block(sm, back, ws, Z + 0.1, Z + 1.9)
    K.mat("white")
    block(sm + 0.1, back, ws + 0.12, Z + 1.9, Z + 1.98, Z + 2.25)
    K.mat("dark")
    for c in (-ws * 0.6, 0, ws * 0.6):
        K.tube(at(sm - 0.25, c, Z + 1.1), at(sm + 0.1, c, Z + 1.1), 0.17, 8)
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


def leg(K, xc, xf, yo0, yo1, yi, split):
    """sloped coping from the deck corner (xc) to the ground (xf), outer edge yo0 -> yo1, inner edge yi"""
    sx = 1 if xf > xc else -1
    q = [(xc, yo0, Z - 0.1), (xf, yo1, 0), (xf + sx * 0.2, yo1, 0), (xc + sx * 0.2, yo0, Z - 0.1)]
    v = q + [(x, yi, z) for x, _, z in q]
    K.mat("conc").add(v, [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (3, 2, 6, 7), (0, 3, 7, 4), (1, 5, 6, 2)])

    def Q(t, k):
        return V(
            xc + (xf - xc) * t,
            (yo0 + (yo1 - yo0) * t) * (1 - k) + yi * k,
            (Z - 0.1) * (1 - t),
        )

    w = V(sx * 0.12, 0, 0.12)
    for i in range(9):
        t0, t1 = (i + 0.02) / 9, (i + 0.98) / 9
        for j, (k0, k1) in enumerate(((0.03, split - 0.01), (split + 0.01, 0.98))):
            K.mat("concL" if (i + j) % 2 else "conc")
            q = [Q(t0, k0), Q(t0, k1), Q(t1, k1), Q(t1, k0)]
            K.hexa([p - w for p in q] + [p + w for p in q])


def build():
    K = Kit("GRP_mount")
    K.frame((0, 0, 0), -7.5)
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

        K.mat("concD").add(
            [
                P(XW, 0, -0.6),
                P(XE, 0, -0.6),
                P(XE, Z - 0.3, -0.6),
                P(XW, Z - 0.3, -0.6),
                P(XW, 0, -1.6),
                P(XE, 0, -1.6),
                P(XE, Z - 0.3, -1.6),
                P(XW, Z - 0.3, -1.6),
            ],
            [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (3, 2, 6, 7), (0, 3, 7, 4), (1, 5, 6, 2)],
        )
        zs = 13.2
        pan(XW, XE, zs, Z - 0.1, 1, 3, 0.15, 1)
        pan(-9.35, -6.5, 0, zs, 11, 1, 0.35, 2)
        pan(5.5, 8.4, 0, zs, 11, 1, 0.35, 3)
        pan(-2.2, 1.45, 0, zs, 11, 1, 0.35, 4)  # piers
        pan(-6.45, -2.25, 4.2, zs, 8, 1, 0, 5)
        pan(1.5, 5.45, 4.2, zs, 8, 1, 0, 6)  # recessed bays above doors
        pan(XW, -9.4, 0, zs, 20, 1, 0.5, 7, "concL")
        pan(8.45, XE, 0, zs, 20, 1, 0.5, 8, "concL")  # corner quoins
        K.mat("rust")
        for x in (-6.47, -2.22, 1.47, 5.47):
            K.beam(P(x, 0.1, 0.1), P(x, zs, 0.1), 0.09)
        return P

    P = sface(-1, YS, FS)
    # doors in deep reveals with dark cheeks, hoods
    for x0, x1 in ((-6.45, -2.25), (1.5, 5.45)):
        K.mat("dark").add(
            [(x0, -15.7, 0), (x1, -15.7, 0), (x1, -15.7, 4.3), (x0, -15.7, 4.3)], [(0, 1, 2, 3)]
        )
        K.box((x0 - 0.05, -18.2, 0), (x0 + 0.03, -15.6, 4.3))
        K.mat("white").slab(
            [
                (x0 + 0.35, -17.6, 0.1),
                (x1 - 0.55, -17.6, 0.1),
                (x1 - 0.55, -16.2, 4.05),
                (x0 + 0.35, -16.2, 4.05),
            ],
            0.15,
        )
        K.mat("steelD").beam((x0 + 0.55, -17.3, 1.6), (x0 + 0.55, -17.2, 1.95), 0.22)
        K.beam((x0, -16.1, 4.2), (x1, -16.1, 4.2), 0.3)
        K.mat("conc").box((x0, -16.8, 4.15), (x1, -15.2, 4.35))

    def hood(x0, x1, z0, z1, o, flare=0):
        a, b, c, d = P(x0 - flare, z0, o), P(x1 + flare, z0, o), P(x1, z1, 0.35), P(x0, z1, 0.35)
        e, g = P(x0 - flare, z0, 0.1), P(x1 + flare, z0, 0.1)
        K.mat("white").add([a, b, c, d, e, g], [(0, 1, 2, 3), (0, 3, 4), (1, 5, 2)])
        K.mat("black").add([a, b, g, e], [(0, 1, 2, 3)])

    hood(-9.2, -6.5, 4.4, 6.5, 1.25)
    hood(5.65, 8.35, 4.4, 6.5, 1.25)
    hood(-4.0, -3.0, 12.9, 15.0, 1.1, 0.4)
    hood(2.55, 3.5, 12.9, 15.0, 1.1, 0.3)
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
    leg(K, XE, TIPE[0], YS, TIPE[1], TS, 0.4)
    leg(K, XW, TIPW[0], YS, TIPW[1], TS, 0.3)
    K.mat("rust")
    for x, (xf, yf), sx in ((XE, TIPE, 1), (XW, TIPW, -1)):
        K.beam((x + sx * 0.1, YS, Z), (xf + sx * 0.1, yf, 0.1), 0.35)
    for x, xf in ((ex(XE, YN), NLE), (ex(XW, YN), NLW)):
        leg(K, x, xf, NLY, NLY, TN, 0.3)
        K.mat("conc").extr([(x, 0), (xf, 0), (x, Z - 0.1)], TN + 0.9, NLY - 0.02, "y")
    xw, xe = ex(XW, YN), ex(XE, YN)
    K.mat("concD").box((xw, YN - 0.9, 0), (xe, YN - 0.1, Z - 0.05))
    K.mat("conc").panels([(xe, YN, 0), (xw, YN, 0), (xw, YN, Z), (xe, YN, Z)], 6, 5, 0.3, 0.05, 0.03, 9)
    K.mat("concL").box((xw, YN, Z - 1.4), (xe, NLY, Z - 1.1))
    # tunnel walls following the slope, header walls, trench walls with black parapets
    for y, s in ((TS, -1), (TN, 1)):
        y0, y1 = (y - 1, y) if s < 0 else (y, y + 1)
        xw, xe = (TIPW[0], TIPE[0]) if s < 0 else (NLW, NLE)
        w = [
            (XW - 0.5, Z - 2),
            (xw, 0),
            (-42.3, 0),
            (-42.3, -0.8),
            (FW, -9.5),
            (FE, -9.5),
            (38.6, -0.8),
            (38.6, 0),
            (xe, 0),
            (XE + 0.5, Z - 2),
        ]
        K.mat("concD").extr(w, y0, y1, "y")
        for a, b in ((-42.3, xw - 0.2), (xe + 0.2, 38.6)):
            K.mat("conc").box((a, y0 - 0.1, 0), (b, y1 + 0.1, 1.15))
            K.mat("black").box((a - 0.1, y0 - 0.25, 1.15), (b + 0.1, y1 + 0.25, 1.5))
            yo = y0 - 0.3 if s < 0 else y1 + 0.02
            K.box((a, yo, 0.25), (b, yo + 0.28, 1.15))
        K.mat("concL")
        for x in np.arange(-9, 9.5, 3):
            K.box(
                (x - 0.3, (y1 if s < 0 else y0 - 0.35), -9), (x + 0.3, (y1 + 0.35 if s < 0 else y0), Z - 2.2)
            )
    # floor and slabbed ramps, kerb across each end
    y = [(-42.3, -0.3), (FW, -9), (FE, -9), (38.6, -0.3)]
    K.mat("concD").add(
        [(x, TS, z) for x, z in y] + [(x, TN, z) for x, z in y], [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6)]
    )
    K.mat("conc")
    K.panels(
        [(-42.3, TN, -0.25), (-42.3, TS, -0.25), (FW, TS, -8.95), (FW, TN, -8.95)], 8, 5, 0.1, 0.05, 0.02, 5
    )
    K.panels(
        [(38.6, TS, -0.25), (38.6, TN, -0.25), (FE, TN, -8.95), (FE, TS, -8.95)], 7, 5, 0.1, 0.05, 0.02, 6
    )
    for x0, x1 in ((-43.4, -42.3), (38.6, 39.7)):
        K.mat("conc").box((x0, TS - 1.1, 0), (x1, TN + 1.1, 1.15))
        K.mat("black").box((x0 - 0.1, TS - 1.25, 1.15), (x1 + 0.1, TN + 1.25, 1.5))
    for sx, x in ((-1, XW - 0.6), (1, XE + 0.6)):
        xs, xn = ex(x, TS), ex(x, TN)
        K.mat("white").panels(
            [(xn, TN, 8.0), (xs, TS, 8.0), (xs, TS, Z - 1.7), (xn, TN, Z - 1.7)]
            if sx < 0
            else [(xs, TS, 8.0), (xn, TN, 8.0), (xn, TN, Z - 1.7), (xs, TS, Z - 1.7)],
            1,
            4,
            0.5,
            0.03,
            0.02,
            4,
        )
        K.beam((xs, TS, 7.87), (xn, TN, 7.87), 0.6, 0.35)
        K.mat("rust").beam((xs, TS, Z - 1.5), (xn, TN, Z - 1.5), 0.6, 0.4)
        K.mat("steelD")
        for y in np.arange(TS + 0.5, TN, 0.95):
            K.beam((ex(x, y) - sx * 0.2, y, Z - 1.6), (ex(x, y) + sx * 0.5, y, Z - 1.1), 0.25)
        for y in (TS + 0.35, TN - 0.35):
            K.mat("white").box((ex(x, y) - 0.25, y - 0.3, -6), (ex(x, y) + 0.25, y + 0.3, 8))
    # water-cooled flame deflector: two-sided ridge of close-packed pipes over a steel frame
    ap, ft, zb = 2.6, 11.6, -8.6
    K.mat("steelD").extr([(-ft, zb), (ft, zb), (0.8, ap - 0.3), (-0.8, ap - 0.3)], TS + 0.4, TN - 0.4, "y")
    K.mat("tan")
    for y in np.arange(TS + 0.5, TN - 0.4, 0.215):
        K.pipe(
            [
                (-ft - 0.8, y, zb + 0.1),
                (-ft * 0.55, y, -2.95),
                (-1.4, y, ap - 0.4),
                (0, y, ap + 0.1),
                (1.4, y, ap - 0.4),
                (ft * 0.55, y, -2.95),
                (ft + 0.8, y, zb + 0.1),
            ],
            0.1,
            5,
            4,
        )
    K.mat("rust").tube((0, TS + 0.3, ap + 0.4), (0, TN - 0.3, ap + 0.4), 0.4, 12)
    for sx in (-1, 1):
        K.tube((sx * (ft + 0.9), TS + 0.3, zb + 0.2), (sx * (ft + 0.9), TN - 0.3, zb + 0.2), 0.5, 12)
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
        [(9.87, 19.0), (14.45, 15.0), (14.1, 12.1), (10.4, 14.7), (9.87, 14.9)],
        [1.5, 1.7, 1.68, 1.55, 1.5],
        (5.2, 1.15),
    )
    return K.done()
