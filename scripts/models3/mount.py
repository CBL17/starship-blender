"""Pad 2 launch mount: hollow truncated pyramid over an E-W flame trench.

Local frame: ring axis, x along the trench (east), y north, yaw -9.25.
Plan and heights: aerial photos of 7 and 13 December 2026, solved together (focal length
known, 50 corners, median error 2 px = 4 cm) and laid flat face by face, so plate joints are read in metres.
The plan came out symmetric about the ring axis within 0.1 m. With the ring kept on the booster's axis and the
heights as solved, deck corners, hoods and foot fall within 3 px of the 960 px video frames 150 to 700.
Yaw: -8.5 against the tower, -9.24 in public aerial imagery, -10 from the video's ground line; -9.25 is used.
The beams, their ribs and pipes and the leg doors are scaled from the plan, good to about 0.2 m.
Flame deflector: SpaceX's docuseries episode of 10 July 2026, two frames solved for its section. That solve
took 14.2 m for the width between the walls; the photos give 15.3 m, so its depths are stretched to a floor at
-7.8, which is also where the ramp's slope on the north wall ends. The east half mirrors the west one.
The state is that of the static fire: doors shut, clamp hoods open, no work platform on the ring.
"""

import math

import numpy as np

from kit import COL, Kit, V, unit

# deck and west ramp: colour against the pad slab in the photos of 7 and 13 December
COL["mountDeck"] = (0.65, 0.61, 0.56)
COL["mountRoof"] = (0.70, 0.62, 0.52)  # service boxes
COL["mountStain"] = (0.46, 0.38, 0.32)  # streaks on the east ramp, by eye

YAW = -9.25
Z = 14.1  # deck edge
XD, YS, YN = 10.05, -10.66, 9.7  # deck: half width, south and north edge
FS = -19.37  # foot of the south face
TIP = (24.67, -10.97)  # ground ends of the south wings, mirrored in the west
TW = 7.65  # half width between the trench walls
KY = 9.05  # outer face of the kerbs and of the north legs
KZ = 0.9  # kerb height
NLX = 23.6  # where the sloped legs run out into the kerbs
KEND = (39.65, 40.7)  # crest and foot of the kerbs' sloped ends
RAMP = 40.6  # top of the ramps
PIT = (
    42.4,
    9.07,
)  # half length and half width of the plates round the trench; ground.py cuts the slab to this
FX, FZ = 17.85, -7.8  # end of the flat floor, floor height
ZL = 7.4  # underside of the portal beams (photo of 7 December)
RH = 5.81  # deck opening
SLOPE = math.hypot(Z, YS - FS)  # length of the south face from foot to deck edge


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


class Face:
    """A flat face in metres: u along `eu`, v along `ev`, h outwards; plates are clipped to `tri` if given"""

    def __init__(self, K, o, eu, ev, tri=None):
        self.K, self.o, self.eu, self.ev, self.tri = K, V(*o), unit(V(*eu)), unit(V(*ev)), tri
        self.n = np.cross(self.eu, self.ev)
        self.rg = np.random.default_rng(int(abs(o[0]) * 10) + 1)
        self.mats = "conc", "concL", 0.2  # plates: usual colour, second colour and its share
        self.cover = "concL"  # narrow strips over the joints

    def at(self, u, v, h=0.0):
        return self.o + self.eu * u + self.ev * v + self.n * h

    def plate(self, u0, u1, v0, v1, h, mat, t=0.3, gap=0.03):
        """one plate with its outer side at height h; returns False when nothing of it is left"""
        q = [(u0 + gap, v0 + gap), (u1 - gap, v0 + gap), (u1 - gap, v1 - gap), (u0 + gap, v1 - gap)]
        if self.tri:
            q = clip(q, self.tri)
        n = len(q)
        if n < 3:
            return False
        self.K.mat(mat).add(
            [self.at(*p, h) for p in q] + [self.at(*p, h - t) for p in q],
            [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))]
            + [(i, i + n, (i + 1) % n + n, (i + 1) % n) for i in range(n)],
        )
        return True

    def marks(self, cells, h, mat):
        """flat marks (weld lines, slots, bolt heads): cells are (u0, u1, v0, v1)"""
        v, f = [], []
        for u0, u1, v0, v1 in cells:
            q = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
            if self.tri:
                q = clip(q, self.tri)
            if len(q) < 3:
                continue
            f.append(tuple(range(len(v), len(v) + len(q))))
            v += [self.at(*p, h) for p in q]
        if v:
            self.K.mat(mat).add(v, f)

    def studs(self, u0, u1, v0, v1, h):
        """four rows of short welds on a plate"""
        n = max(3, round((u1 - u0) / 0.3))
        us = np.linspace(u0 + 0.2, u1 - 0.2, n)
        vs = np.linspace(v0 + 0.18, v1 - 0.18, 4)
        self.marks([(u - 0.04, u + 0.04, v - 0.012, v + 0.012) for u in us for v in vs], h + 0.006, "concD")

    def ribs(self, u0, u1, v0, v1, h, pitch=0.4, level=False):
        """thin weld lines up the plate, or across it"""
        if level:
            c = [(u0 + 0.15, u1 - 0.15, v - 0.015, v + 0.015) for v in np.arange(v0 + pitch, v1 - 0.1, pitch)]
        else:
            c = [(u - 0.015, u + 0.015, v0 + 0.15, v1 - 0.12) for u in np.arange(u0 + pitch, u1 - 0.1, pitch)]
        self.marks(c, h + 0.006, "concD")

    def column(self, u0, u1, joints, kind, base=0.07):
        """plates between two cover strips; kind: studs, ribs, level or plain"""
        for v0, v1 in zip(joints, joints[1:]):
            h = base + 0.05 * self.rg.random()
            if not self.plate(u0, u1, v0, v1, h, self.mats[self.rg.random() < self.mats[2]]):
                continue
            if kind == "studs":
                self.studs(u0, u1, v0, v1, h)
            elif kind != "plain":
                self.ribs(u0, u1, v0, v1, h, level=kind == "level")

    def strip(self, u0, u1, v0, v1, h=0.2):
        self.plate(u0, u1, v0, v1, h, self.cover, 0.25, 0.01)

    def flap(self, u0, u1, v0, v1, out, cut=0):
        """white cover hinged at its top edge v1 and standing `out` off the face at v0; dark underneath.
        cut = 1 or -1: the lower corner on that side is cut off"""
        K, a = self.K, 0.16
        lo = [(u0, 0.0), (u1, 0.0)]
        if cut > 0:
            lo = [(u0, 0.0), (u1 - 0.28, 0.0), (u1, 0.28)]
        elif cut < 0:
            lo = [(u0, 0.28), (u0 + 0.28, 0.0), (u1, 0.0)]
        low = [self.at(u, v0 + d, out - (out - a) * d / (v1 - v0)) for u, d in lo]
        top = [self.at(u1, v1, a), self.at(u0, v1, a)]
        up = low + top
        n = len(up)
        t = self.n * 0.05
        K.mat("white").add(
            up + [p - t for p in up],
            [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))]
            + [(i, i + n, (i + 1) % n + n, (i + 1) % n) for i in range(n)],
        )
        for e, c in ((0, u0 + 0.03), (len(low) - 1, u1 - 0.03)):  # cheeks
            p = low[e] - t
            K.add([p, self.at(c, v1, 0.1), self.at(c, v0 + 0.1, 0.1)], [(0, 1, 2)])
        K.mat("black").add(
            [
                self.at(u, v, 0.21)
                for u, v in ((u0 + 0.05, v0 + 0.15), (u1 - 0.05, v0 + 0.15), (u1 - 0.05, v1), (u0 + 0.05, v1))
            ],
            [(0, 1, 2, 3)],
        )


ROWS = [0.12 + 1.205 * i for i in range(13)]  # joints of the south face up the slope; the doors reach row 4
DOORS = ((-6.12, -2.02), (1.9, 6.08))


def south_face(K):
    """five columns of plates between narrow cover strips, corner quoins, a smooth top row, two white flaps,
    two small folded hoods. Plates half hidden by a lift on the photo (x 5.5 to 7) repeat their neighbours."""
    S = Face(K, (0, FS, 0), (1, 0, 0), (0, YS - FS, Z))
    top = ROWS[-1]
    # brown backing seen in the joints, open at the door bays
    for x0, x1, v0 in (
        (-XD, DOORS[0][0], 0),
        (DOORS[0][1], DOORS[1][0], 0),
        (DOORS[1][1], XD, 0),
        (*DOORS[0], ROWS[4]),
        (*DOORS[1], ROWS[4]),
    ):
        S.plate(x0, x1, v0, SLOPE, 0.0, "pipeL", 1.2, 0)
    for x0, x1 in ((-8.95, -6.35), (-1.8, 1.7), (6.3, 8.8)):
        S.column(x0, x1, ROWS, "studs")
    for x0, x1 in ((-6.15, -2.0), (1.9, 6.1)):
        S.column(x0, x1, ROWS[4:], "studs")
    for x0, x1, v0 in (
        (-9.1, -8.95, 0.1),
        (-6.35, -6.15, 0.1),
        (-2.0, -1.8, 0.1),
        (1.7, 1.9, 0.1),
        (6.1, 6.3, 0.1),
        (8.8, 9.0, 0.1),
    ):
        S.strip(x0, x1, v0, top)
    for x0, x1, vs in (
        (-XD, -9.1, (0.12, 2.55, 3.9, 6.35, 11.4, top, SLOPE)),
        (9.0, XD, (0.12, 2.9, 6.35, 11.3, top, SLOPE)),
    ):
        S.column(x0, x1, vs, "level", 0.15)
    xs = (-9.1, -7.95, -4.6, -0.1, 4.6, 9.0)
    for a, b in zip(xs, xs[1:]):
        S.plate(a, b, top, SLOPE, 0.17, "concL")
    # slotted plates: groups of upright slots across a joint
    for lo, hi, n, row in (
        (-5.4, -2.72, 14, 9),
        (2.65, 5.33, 14, 9),
        (-5.4, -2.72, 14, 5),
        (2.65, 5.33, 14, 5),
        (-8.15, -7.12, 6, 9),
        (7.1, 8.13, 6, 9),
    ):
        v = ROWS[row] - 0.27
        c = [(u - 0.02, u + 0.02, v, v + 0.9) for u in np.linspace(lo, hi, n)]
        S.marks(c, 0.185, "steelD")
    S.plate(-XD, DOORS[0][0], -0.02, 0.14, 0.3, "steelD", 0.4, 0)  # dark plinth
    S.plate(DOORS[0][1], DOORS[1][0], -0.02, 0.14, 0.3, "steelD", 0.4, 0)
    S.plate(DOORS[1][1], XD, -0.02, 0.14, 0.3, "steelD", 0.4, 0)
    S.flap(-9.0, -6.22, 4.36, 6.92, 0.82, 1)
    S.flap(6.18, 8.96, 4.36, 6.92, 0.82, 1)
    for x0, x1 in ((-8.95, -6.4), (6.35, 8.8)):  # ledge over each flap
        S.plate(x0, x1, 6.98, 7.26, 0.3, "white", 0.2, 0)
    for x in (-3.2, 3.05):  # small folded hoods: flat front between two splayed cheeks, open below
        a, b = S.at(x - 0.31, SLOPE, 0.2), S.at(x + 0.31, SLOPE, 0.2)
        c, d = S.at(x + 0.36, 14.5, 1.1), S.at(x - 0.36, 14.5, 1.1)
        e, g = S.at(x - 1.1, 14.15, 0.2), S.at(x + 1.1, 14.15, 0.2)
        K.mat("white").add([a, b, c, d, e, g], [(0, 3, 2, 1), (0, 4, 3), (1, 2, 5)])
        K.mat("grey").add([e, d, c, g], [(0, 1, 2, 3)])
    return S


def doors(K):
    """shut doors in deep reveals with dark cheeks, handles on the outer sides, a lamp over each"""
    dy = FS + 19.2
    for (x0, x1), sg in zip(DOORS, (-1, 1)):
        K.mat("dark").box((x0, dy - 16.3, 0), (x1, dy - 16.1, 4.3))
        K.box((x0 - 0.05, dy - 18.6, 0), (x0 + 0.03, dy - 16.1, 4.2))
        a, b = (x0 + 0.3, x1 - 0.7) if sg < 0 else (x0 + 0.36, x1 - 0.28)
        K.mat("grey").box((x0 + 0.22, dy - 16.78, 0), (x1 - 0.1, dy - 16.3, 4.15))
        K.mat("white").box((a, dy - 16.9, 0.15), (b, dy - 16.75, 4.05))
        K.mat("grey")
        for z in (1.35, 2.7):
            K.box((a + 0.05, dy - 16.93, z), (b - 0.05, dy - 16.9, z + 0.05))
        K.mat("steelD")
        xh, xg = (a + 0.1, b) if sg < 0 else (b - 0.1, a)
        K.box((xh - 0.11, dy - 17.05, 1.78), (xh + 0.11, dy - 16.9, 2.04))
        for z in (0.45, 1.25, 2.05, 2.85, 3.65):  # hinge blocks: five
            K.box((xg - 0.08, dy - 16.98, z), (xg + 0.08, dy - 16.88, z + 0.25))
            K.tube((xg, dy - 17.0, z - 0.03), (xg, dy - 17.0, z + 0.28), 0.05, 12)
        K.mat("concD").box((x0, dy - 16.72, 4.12), (x1, dy - 16.1, 4.3))
        K.mat("dark").cbox(((x0 + x1) / 2, dy - 16.95, 4.3), (0.42, 0.3, 0.2))


def wing(K, sx):
    """triangular flank between foot corner, wing tip and deck corner; plate layout read off the flattened
    photos, east and west separately. u runs from the foot corner to the tip"""
    F, T, D = V(sx * XD, FS, 0), V(sx * TIP[0], TIP[1], 0), V(sx * XD, YS, Z)
    eu = unit(T - F)
    r = D - F
    ev = unit(r - eu * (r @ eu))
    N = np.cross(eu, ev)
    if N[1] > 0:  # west: mirror u so that the face still looks outwards
        W = Face(K, F, -eu, ev)
        s = -1
    else:
        W = Face(K, F, eu, ev)
        s = 1
    L, uD, vD = np.linalg.norm(T - F), r @ eu, r @ ev
    tri = [(0, 0), (L, 0), (uD, vD)]
    # against the south face, frames 300 and 700 show the east wing much browner and the west one a bit darker
    W.mats = ("dusty", "pipeU", 0.3) if sx > 0 else ("conc", "pipeU", 0.5)
    W.cover = "pipeU" if sx > 0 else "conc"
    W.tri = [(s * u, v) for u, v in (tri if s > 0 else tri[::-1])]

    def span(a, b):
        return (a, b) if s > 0 else (-b, -a)

    K.mat("pipeL").add(
        [F, T, D, F - W.n * 0.45, T - W.n * 0.45, D - W.n * 0.45],
        [(0, 1, 2), (5, 4, 3), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)],
    )
    c = (0, 3.2, 3.35, 6.8, 7.0, 8.8, 8.82) if sx > 0 else (0, 3.4, 3.5, 6.95, 7.15, 8.9, 9.05)
    low = (0.14, 1.5, 2.95, 4.45, 6.05) if sx > 0 else (0.14, 1.45, 2.9, 4.35, 6.0)
    W.column(*span(c[0], c[1]), (*low, 6.1), "ribs")
    W.column(*span(c[0], c[1]), (6.12, 11.05), "level")
    W.column(*span(c[2], c[3]), (0.14, 1.25, 2.45, 3.68, 4.88, 6.08, 7.28, 8.52, 9.74, 11.05), "studs")
    W.column(*span(c[4], c[5]), (0.14, 6.05), "level")
    W.column(*span(c[6], 17), low, "ribs")
    W.column(*span(c[4], 17), (6.33, 7.6, 9.05, 11.05), "ribs")
    W.column(*span(0, 17), (11.3, 12.4, 14.1), "ribs")
    W.column(*span(0, 17), (14.1, 16.0), "plain")
    for a, b, v0, v1 in (
        (c[1], c[2], 0.1, 11.05),
        (c[3], c[4], 0.1, 11.05),
        (c[4], 17, 6.07, 6.31),
        (0, 17, 11.07, 11.28),
    ):
        W.strip(*span(a, b), v0, v1)
    W.plate(*span(-0.3, 17.2), -0.02, 0.14, 0.3, "steelD", 0.4, 0)
    if sx > 0:
        W.flap(4.15, 5.88, 12.15, 13.85, 0.55)
        K.mat("concL").tube(W.at(10.15, 0.25, 0.1), W.at(10.15, 0.1, 0.55), 0.13, 12)  # stub at the foot
    else:
        W.flap(-9.68, -9.3, 4.75, 5.4, 0.5)
        K.mat("concL").tube(W.at(-3.05, 0.3, 0.1), W.at(-3.05, 0.1, 0.6), 0.11, 12)


# plates on the sloped copings: distance down the slope from the deck corner, y from, y to, height, material
COPING = {
    1: [
        (a, b, -8.7, -7.62, 0.13, "concL")
        for a, b in ((0.0, 0.78), (0.8, 4.95), (5.0, 9.6), (9.6, 12.6), (12.6, 18.5))
    ]
    + [(0.0, 2.18, -10.62, -8.74, 0.13, "concL")]
    + [(a, b, -9.86, -8.74, 0.24, "concL") for a, b in ((2.2, 8.2), (8.2, 14.1), (14.1, 16.8))]
    + [
        (2.2, 20.2, -10.06, -9.88, 0.13, "conc"),
    ]
    + [(a, b, -10.8, -10.08, 0.18, "conc") for a, b in ((2.2, 6.3), (6.3, 12.3), (12.3, 16.2), (16.2, 20.2))],
    -1: [(a, b, -8.68, -7.62, 0.13, "concL") for a, b in ((0.1, 3.2), (3.2, 14.6), (14.6, 19.0))]
    + [(0.1, 2.55, -10.62, -8.7, 0.13, "concL")]
    + [(a, b, -9.86, -8.7, 0.24, "concL") for a, b in ((2.6, 8.6), (8.6, 14.5), (14.5, 17.0))]
    + [(2.6, 20.2, -10.06, -9.88, 0.13, "conc")]
    + [(a, b, -10.8, -10.08, 0.18, "conc") for a, b in ((2.6, 6.6), (6.6, 14.0), (14.0, 20.2))],
}


def coping(K, sx):
    """sloped tops of the legs beside the trench mouths. South: four strips and a low door near the foot, read
    off the flattened photo of 13 December (door shut, as in the video). North: one strip"""
    L = math.hypot(TIP[0] - XD, Z)
    F = Face(K, (sx * XD, 0, Z), (sx * (TIP[0] - XD), 0, -Z), (0, sx, 0))

    def pl(u0, u1, y0, y1, h, mat, t=0.4, gap=0.012):
        F.plate(u0, u1, *sorted((sx * y0, sx * y1)), h, mat, t, gap)

    d = 16.85 if sx > 0 else 17.05  # the doorway starts here
    xd, zd = XD + d * (TIP[0] - XD) / L, Z - d * Z / L

    def body(ya, yb, x1):
        """part of the leg between two lines (y at the deck, y at the ground), cut off upright at x1"""
        k = (x1 - XD) / (TIP[0] - XD)
        q = [(XD, 0, 0), (XD, Z, 0), (x1, Z * (1 - k), k), (x1, 0, k)]
        v = [(sx * x, y[0] + (y[1] - y[0]) * f, z) for y in (ya, yb) for x, z, f in q]
        K.mat("concD").add(
            v, [(0, 1, 2, 3), (7, 6, 5, 4)] + [(m, m + 4, (m + 1) % 4 + 4, (m + 1) % 4) for m in range(4)]
        )

    body((YS, TIP[1]), (-9.9, -9.9), TIP[0] - 0.02)
    body((-9.9, -9.9), (-8.76, -8.76), xd)
    body((-8.76, -8.76), (-TW - 0.02, -TW - 0.02), TIP[0] - 0.02)
    for u0, u1, y0, y1, h, m in COPING[sx]:
        pl(u0, u1, y0, y1, h, m)

    def bx(m, x0, x1, y0, y1, z0, z1):
        a, b = sorted((sx * (xd + x0), sx * (xd + x1)))
        K.mat(m).box((a, y0, z0), (b, y1, z1))

    # upright door at the back of a notch in the slope, shut
    bx("steelD", 0, 0.05, -9.88, -8.78, 0, zd - 0.05)
    bx("white", 0.05, 0.11, -9.76, -8.9, 0.1, zd - 0.2)
    for z in (0.35, 1.0, 1.65):
        K.mat("steelD").tube((sx * (xd + 0.13), -9.8, z), (sx * (xd + 0.13), -9.8, z + 0.2), 0.045, 12)
    bx("dark", 0.11, 0.17, -9.05, -8.98, 0.95, 1.2)
    bx("concD", 0, TIP[0] - xd - 0.1, -9.88, -8.78, -0.02, 0.03)
    if sx > 0:
        pl(0.02, 0.6, -9.72, -9.33, 0.55, "white", 0.42, 0)  # small box near the deck corner
        K.mat("concL").tube(F.at(13.7, -10.3, 0.1), F.at(13.7, -10.3, 0.4), 0.14, 14)
        K.mat("dark").tube(F.at(13.7, -10.3, 0.4), F.at(13.7, -10.3, 0.42), 0.11, 14)
    end = L * (1 - KZ / Z)
    for i in range(6):
        pl(end * i / 6, end * (i + 1) / 6, TW - 0.03, KY, 0.12, "concL")


def deck(K):
    """flat border, then four very shallow facets meeting on hips that rise to the round opening; steel plate
    with rows of water holes parallel to the edges. The solved photos show less than 0.2 m of rise"""
    x0, x1, y0, y1 = -9.3, 9.05, -8.75, 9.7
    yn, rise = 10.0, 0.17

    def out(a):
        c, s = math.cos(a), math.sin(a)
        return min(
            (x1 if c > 0 else x0) / c if abs(c) > 1e-6 else 1e9,
            (y1 if s > 0 else y0) / s if abs(s) > 1e-6 else 1e9,
        )

    def top(p):
        """point of the facets above plan point p"""
        r, o = math.hypot(*p), out(math.atan2(p[1], p[0]))
        return V(*p, Z + rise * (o - r) / (o - RH))

    hips = [math.atan2(y, x) % (2 * math.pi) for x in (x0, x1) for y in (y0, y1)]
    an = sorted({2 * math.pi * i / 64 for i in range(64)} | set(hips))
    m = len(an)
    inn = [(RH * math.cos(a), RH * math.sin(a)) for a in an]
    ou = [(out(a) * math.cos(a), out(a) * math.sin(a)) for a in an]
    v = [(*p, Z + rise) for p in inn] + [(*p, Z) for p in ou]
    K.mat("mountDeck").add(v, [(i, i + m, (i + 1) % m + m, (i + 1) % m) for i in range(m)])
    A, B = [(-XD, YS), (XD, YS), (XD, yn), (-XD, yn)], [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    K.add([(*p, Z) for p in A + B], [(i, (i + 1) % 4, (i + 1) % 4 + 4, i + 4) for i in range(4)])
    K.mat("steelD").add(
        [(*p, z) for z in (Z, Z - 1.0) for p in A],
        [(i, i + 4, (i + 1) % 4 + 4, (i + 1) % 4) for i in range(4)],
    )
    # folded corner plates between south edge and copings
    K.mat("concL")
    for sx in (-1, 1):
        q = [(9.16, -8.67, Z + 0.02), (9.86, -8.79, Z), (10.59, -7.61, Z - 0.63), (9.6, -7.55, Z + 0.01)]
        q = [(sx * x, y, z) for x, y, z in q]
        K.add(q, [(0, 1, 2, 3) if sx > 0 else (3, 2, 1, 0)])
    # weld seams: hips, facet centre lines, the square ring of joints half way, the line behind the south edge
    K.mat("conc")
    for a in [*hips, 0, math.pi / 2, math.pi]:
        e, r = V(math.cos(a), math.sin(a), 0), out(a)
        K.beam(e * RH + V(0, 0, Z + rise), e * r + V(0, 0, Z), 0.1, 0.05)
    q = [(-6.75, -6.36), (6.75, -6.36), (6.75, 7.13), (-6.75, 7.13)]
    for a, b in zip(q, q[1:] + q[:1]):
        K.beam(top(a), top(b), 0.07, 0.03)
    K.mat("steelD").beam((-XD, -9.3, Z), (XD, -9.3, Z), 0.1, 0.05)
    K.mat("concD")
    for ax, edge, lo, hi in ((0, x0, y0, y1), (0, x1, y0, y1), (1, y0, x0, x1), (1, y1, x0, x1)):
        for d in (0.75, 1.5, 2.3, 3.1):
            c = edge - math.copysign(d, edge)
            for t in np.arange(lo + d, hi - d + 0.01, 0.295):
                p = (c, t) if ax == 0 else (t, c)
                if math.hypot(*p) < RH + 0.25:
                    continue
                h = top(p)
                K.tube(h - V(0, 0, 0.02), h + V(0, 0, 0.012), 0.055, 5)
    lips(K, yn)


def lips(K, yn):
    """large pipe along the east and west deck edges with weld bands and 16 ribs under it, and one along the
    north edge that turns down to the ground at the north-west corner (sizes scaled from the plan;
    the bands of the east pipe repeat those of the west one)"""
    r = 0.44
    z = Z - 0.5
    for sx in (-1, 1):
        x = sx * 10.12
        K.mat("concL").tube((x, -7.55, z), (x, 7.55, z), r, 28)
        K.mat("conc").beam((sx * 9.72, -7.6, Z - 0.02), (sx * 9.72, 7.6, Z - 0.02), 0.22, 0.12)
        K.mat("pipeL")
        for y in (5.3, 2.85, 2.1, -0.3, -2.8, -4.0, -6.5):
            K.tube((x, y - 0.05, z), (x, y + 0.05, z), r * 1.015, 28)
        K.mat("grey")
        for y in np.linspace(-7.4, 7.4, 16):
            q = ((9.3, z), (10.2, z - 0.3), (9.72, z - 0.62), (9.42, z - 1.2), (9.3, z - 1.2))
            K.slab([(sx * a, y, b) for a, b in q], 0.05)
    y = yn + 0.17
    K.mat("concL").pipe([(9.7, y, z), (-9.3, y, z), (-9.3, y, 0)], r - 0.02, 24, 0.9)
    K.mat("pipeL")
    for x in (7.3, 4.2, 1.1, -2.0, -5.1, -8.0):
        K.tube((x - 0.05, y, z), (x + 0.05, y, z), r, 24)
    K.mat("steelD")
    for x in np.arange(-7.6, 9.6, 2.4):  # brackets of the north pipe
        K.beam((x, KY, z - 0.75), (x, y, z - 0.42), 0.12)
    for q in (0.06, 6.0, 11.6):
        K.tube((-9.3, y, q), (-9.3, y, q + 0.12), r + 0.1, 24)
        K.bolts((-9.3, y, q + 0.06), (0, 0, 1), r + 0.05, 16, 0.1)
    for q in (3.0, 8.9):
        K.beam((-9.3, KY, q), (-9.3, y, q), 0.25)
    K.mat("grey").pipe(
        [(9.0, y, z - 0.3), (9.0, y, z - 1.35), (8.35, y, z - 1.35), (8.35, y, z - 0.8), (8.35, KY, z - 0.8)],
        0.13,
        14,
        0.9,
    )


WHITE_HOODS = (2, 3, 6, 7, 8, 9)


def ring(K):
    """20 hold-down clamps inside the deck opening at multiples of 18 degrees, hoods open as for a stacked
    booster; positions, hood outline and colours from the aerial photos,
    the parts below the deck partly guessed"""
    up = V(0, 0, 1)
    K.mat("steelD")
    K.lathe((0, 0, Z - 4.8), (0, 0, Z + 0.18), [(0, RH), (1, RH)], 64, False)
    K.lathe((0, 0, Z - 3.7), (0, 0, Z - 3.69), [(0, 4.5), (0, RH), (1, RH)], 64, False)
    K.lathe((0, 0, Z - 4.8), (0, 0, Z - 3.7), [(0, 4.5), (1, 4.5)], 64, False)
    K.mat("rust")
    K.lathe((0, 0, Z + 0.12), (0, 0, Z + 0.21), [(0, RH), (0, RH + 0.09), (1, RH + 0.09), (1, RH)], 64, False)
    for i in range(20):
        a = math.radians(18 * i)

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
        # jaw: two cheeks with a lightening hole on pins, bright cylinder between them, gripping block
        K.mat("concL")
        for w in (-0.3, 0.3):
            K.slab(
                [
                    at(5.35, w, -1.3),
                    at(4.72, w, -1.05),
                    at(4.5, w, -0.35),
                    at(4.62, w, 0.18),
                    at(5.05, w, 0.22),
                ],
                0.06,
            )
        K.mat("dark")
        for w in (-0.335, 0.335):
            K.tube(at(4.85, w - 0.005, -0.75), at(4.85, w + 0.005, -0.75), 0.1, 12)
        K.mat("steel").beam(at(5.0, 0, 0.12), at(4.72, 0, -0.62), 0.4, 0.3)
        K.mat("steelD")
        for t in (0.25, 0.75):
            K.beam(
                at(5.0 - 0.28 * t, 0, 0.12 - 0.74 * t), at(4.98 - 0.28 * t, 0, 0.07 - 0.74 * t), 0.43, 0.33
            )
        K.mat("steel").beam(at(4.66, 0, 0), at(4.6, 0, 0.32), 0.46, 0.18)
        for r, z in ((5.0, -0.02), (4.66, -0.72), (5.05, -0.95)):
            K.tube(at(r, -0.38, z), at(r, 0.38, z), 0.07, 12)
        # armour between the clamps
        bt = frame(a + math.radians(9))
        K.mat("concL").beam(bt(5.76, 0, -3.5), bt(5.76, 0, -0.12), 0.5, 0.16)
        K.mat("dark")
        for z in (-1.0, -1.45):
            K.beam(bt(5.67, 0, z), bt(5.67, 0, z + 0.1), 0.24, 0.04)
        # hood swung up and out: thick cap with clipped inner corners on two arms, 0.43 m above the deck
        lo = [(5.87, -0.63), (5.87, 0.63), (5.0, 0.63), (4.7, 0.42), (4.7, -0.42), (5.0, -0.63)]
        hi = [0.27, 0.27, 0.41, 0.45, 0.45, 0.41]
        K.mat("white" if i in WHITE_HOODS else "grey").add(
            [at(r, w, z - 0.14) for (r, w), z in zip(lo, hi)] + [at(*p, z) for p, z in zip(lo, hi)],
            [(0, 1, 2, 3, 4, 5), (6, 11, 10, 9, 8, 7)]
            + [(k, k + 6, (k + 1) % 6 + 6, (k + 1) % 6) for k in range(6)],
        )
        K.mat("steelD")
        for r, w, z in ((5.72, -0.5, 0.295), (5.72, 0.5, 0.295), (4.86, 0, 0.43)):  # bolts of the cap
            K.tube(at(r, w, z - 0.01), at(r, w, z + 0.04), 0.045, 6)
        K.mat("grey")
        for w in (-0.57, 0.57):
            K.slab([at(5.82, w, -0.6), at(5.55, w, -0.6), at(5.1, w, 0.26), at(5.8, w, 0.14)], 0.06)


def belly(K, at, ends, w):
    """grey box under the east hood (shape by eye): upright front that widens to the south
    wall along a curve, then a belly sloping back to the foot of the portal beam"""
    (s0, z0), (s1, z1) = ends
    x, zm = FACE + 0.02, 11.4
    south = [at(s1, -c, z) for c, z in ((w, z1), (2.1, 13.6), (2.6, 12.8), (3.05, 12.0), (3.37, zm))]
    north = [at(s1, w, z) for z in (z1, 13.6, 12.8, 12.0, zm)]
    a, b = V(x, -TW + 0.02, ZL + 0.02), V(x, -1.8, ZL + 0.02)  # foot of the belly on the beam
    c, d = V(x, -0.89, ZL + 1.2), V(x, -0.89, Z - 0.3)
    e, f = V(x, -TW + 0.02, 13.0), at(s0, -w + 0.2, Z - 0.1)
    n = len(south)
    v = [
        *south,
        *north,
        a,
        b,
        c,
        d,
        e,
        f,
        at(s0, w - 0.19, Z - 0.1),
        at(s0, w - 0.19, z0),
        at(s0, -w + 0.19, z0),
    ]
    m = 2 * n
    K.mat("grey").add(
        v,
        [(i, i + 1, i + n + 1, i + n) for i in range(n - 1)]
        + [(n - 1, m, m + 1, m - 1)]  # belly
        + [(n, m - 1, m + 3), (m - 1, m + 1, m + 2), (m - 1, m + 2, m + 3), (n, m + 3, m + 6, m + 7)]
        + [(i + 1, i, m + 4) for i in range(n - 1)]
        + [(m, n - 1, m + 4), (0, m + 5, m + 4), (0, m + 8, m + 5)],
    )
    K.mat("steelD").beam(south[-1], north[-1], 0.05, 0.05)
    K.beam(north[-1], b, 0.04, 0.04)
    K.beam(south[-1], a, 0.04, 0.04)


# roof line of a hood from its joint with the box to the nose: distance, height; read in the photos
HOOD = (
    (0.0, 18.25),
    (0.6, 18.17),
    (1.2, 17.9),
    (1.9, 17.45),
    (2.6, 16.8),
    (3.3, 15.9),
    (4.0, 14.95),
    (4.65, 14.1),
)
BOOSTER = 15.0  # datum of the hoses that reach the booster skirt, kept where booster.py expects them


def housing(K, off, ang, s0, s1, w0, w1, w2, foot):
    """tan service box on the deck and its curved white hood over the edge, along an axis at angle ang that
    passes the ring's centre at distance off. s0, s1: ends of the box; w0, w1, w2: half widths at its inner
    end, at the joint and at the nose; foot: (s, z) of the hood's front foot, or None where a grey box with a
    sloped belly hangs below the nose (east)"""
    d = V(math.cos(math.radians(ang)), math.sin(math.radians(ang)), 0)
    t = V(-d[1], d[0], 0)
    zr = HOOD[0][1]

    def at(s, c, z):
        return t * off + d * s + t * c + V(0, 0, z)

    def hw(s):
        return float(np.interp(s, (s0, s1, s1 + HOOD[-1][0]), (w0, w1, w2)))

    def prof(q, grow=0.0):
        """side profile q (s, z) closed between the two sides"""
        n = len(q)
        K.add(
            [at(s, -hw(s) - grow, z) for s, z in q] + [at(s, hw(s) + grow, z) for s, z in q],
            [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))]
            + [(i, i + n, (i + 1) % n + n, (i + 1) % n) for i in range(n)],
        )

    # box: closed skirt round the inner end, open recess below it
    K.mat("concL")
    q = [(s0 + 0.95, Z - 0.1), (s1, Z - 0.1), (s1, zr - 0.1), (s0, zr - 0.1), (s0 + 0.55, Z + 2.2)]
    prof([*q, (s0 + 0.95, Z + 2.2)])
    K.mat("mountRoof")
    prof([(s0 - 0.03, zr - 0.1), (s1 + 0.02, zr - 0.1), (s1 + 0.02, zr), (s0 - 0.03, zr)], 0.04)
    K.mat("steelD").beam(at(s0, 0, zr), at(s1, 0, zr), 0.05, 0.03)
    for s, c in ((s0 + 1.21, -0.77), (s0 + 1.21, 0.77), (s1 - 0.1, 0), (s1 + 1.25, 0)):  # lifting eyes
        z = zr if s < s1 else 17.92
        K.slab(
            [
                at(s - 0.12, c, z - 0.05),
                at(s + 0.12, c, z - 0.05),
                at(s + 0.05, c, z + 0.2),
                at(s - 0.05, c, z + 0.2),
            ],
            0.04,
        )
    for sg in (-1, 1):
        for s in np.linspace(s0 + 0.5, s1 - 0.35, 6):  # upright seams of the sheet
            K.beam(at(s, sg * (hw(s) + 0.005), Z + 2.25), at(s, sg * (hw(s) + 0.005), zr - 0.1), 0.025, 0.02)
        K.beam(at(s0, sg * (w0 + 0.01), Z + 2.2), at(s1, sg * (w1 + 0.01), Z + 2.2), 0.05, 0.05)
        # doors near the inner end, shut
        a, b = s0 + 1.05, s0 + 2.05
        c = sg * (hw(a) + 0.03)
        K.mat("concD").beam(at((a + b) / 2, c, Z + 0.05), at((a + b) / 2, c, Z + 2.12), 0.08, 1.06, d)
        K.mat("concL").beam(
            at((a + b) / 2, c + sg * 0.05, Z + 0.12), at((a + b) / 2, c + sg * 0.05, Z + 2.05), 0.06, 0.9, d
        )
        K.mat("dark").beam(at(b - 0.15, c + sg * 0.11, Z + 1.0), at(b - 0.15, c + sg * 0.11, Z + 1.25), 0.06)
        # perforated bracket on the deck beside the inner corner
        q = [
            at(s, sg * c, Z + 0.34)
            for s, c in (
                (s0 + 0.1, w0 + 0.05),
                (s0 + 0.95, w0 + 0.1),
                (s0 + 0.8, w0 + 0.85),
                (s0 + 0.2, w0 + 0.6),
            )
        ]
        K.mat("concL").slab(q if sg > 0 else q[::-1], 0.05)
        K.beam(at(s0 + 0.5, sg * (w0 + 0.3), Z), at(s0 + 0.5, sg * (w0 + 0.3), Z + 0.33), 0.12)
        K.mat("dark")
        for s in (s0 + 0.35, s0 + 0.55, s0 + 0.75):
            K.tube(at(s, sg * (w0 + 0.45), Z + 0.36), at(s, sg * (w0 + 0.45), Z + 0.375), 0.05, 8)
        K.mat("steelD")
    # hood: curved roof with a raised centre seam, white sides down to the line from the box to the nose
    top = [(s1 + s, z) for s, z in HOOD]
    n = len(top)
    K.mat("white").add(
        [at(s, -hw(s), z) for s, z in top] + [at(s, hw(s), z) for s, z in top],
        [(i, i + 1, i + n + 1, i + n) for i in range(n - 1)],
    )
    # paint peeled to grey in flakes, thickest half way down; the pattern itself is random
    rg = np.random.default_rng(int(s1 * 100))
    K.mat("grey")
    for _ in range(150):
        u = min(max(rg.normal(0.5, 0.24), 0.03), 0.95) * HOOD[-1][0]
        c, a, b = rg.uniform(-0.88, 0.88) * hw(s1 + u), rg.uniform(0.05, 0.22), rg.uniform(0.03, 0.11)
        v = []
        for k in range(6):
            q, e = math.pi * k / 3, rg.uniform(0.6, 1.2)
            p = min(max(u + a * e * math.cos(q), 0.0), HOOD[-1][0])
            v.append(at(s1 + p, c + b * e * math.sin(q), float(np.interp(p, *zip(*HOOD))) + 0.012))
        K.add(v, [tuple(range(6))])
    K.mat("white")
    nose = top[-1]
    for a, b in zip(top, top[1:]):
        K.beam(at(a[0], 0, a[1] + 0.02), at(b[0], 0, b[1] + 0.02), 0.05, 0.05)
    for sg in (-1, 1):
        side = [at(s, sg * hw(s), z) for s, z in top] + [at(s1, sg * w1, 16.3)]
        K.add(side, [tuple(range(n + 1)) if sg < 0 else tuple(range(n, -1, -1))])
        K.mat("steelD").beam(at(s1, sg * w1, 16.3), at(nose[0], sg * w2, nose[1]), 0.03, 0.03)
        K.mat("white")
    K.beam(at(nose[0], -w2 - 0.06, nose[1]), at(nose[0], w2 + 0.06, nose[1]), 0.08, 0.1)
    ends = [(s1, 16.3), nose]
    if foot:
        q = [*ends, foot, (10.55, Z - 0.15), (s1, Z - 0.1)]
        prof(q)
        K.mat("grey").beam(at(foot[0] + 0.02, -w2, foot[1]), at(foot[0] + 0.02, w2, foot[1]), 0.06)
    else:
        belly(K, at, ends, w2)
    # quick-disconnect cover on its two posts, hoses to the booster skirt
    B, sm, ws = BOOSTER, 4.95, 1.05
    K.mat("steel").hexa(
        [
            at(s, c, z + h)
            for h in (0, 0.1)
            for s, c, z in ((sm, -ws, B + 1.9), (s0, -ws, B + 2.1), (s0, ws, B + 2.1), (sm, ws, B + 1.9))
        ]
    )
    for c in (-ws + 0.05, ws - 0.05):
        K.mat("steel").slab(
            [at(sm, c, B + 1.35), at(s0 - 0.3, c, B + 0.2), at(s0, c, B + 2.08), at(sm, c, B + 1.9)], 0.08
        )
        K.mat("steelD").beam(at(s0 - 0.2, c, Z + 0.1), at(s0 - 0.2, c, B + 1.0), 0.12)
    K.mat("dark").beam(at(s0 + 0.6, 0, Z + 0.1), at(s0 + 0.6, 0, Z + 2.2), 2 * ws, 0.2, d)
    for j, c in enumerate(np.linspace(-ws + 0.25, ws - 0.25, 5)):
        K.mat("white" if j % 2 else "steelD")
        z = B + 0.75 + 0.35 * (j % 3)
        K.pipe(
            [at(s0 + 0.5, c, z - 0.35), at(s0, c, z - 0.3), at(sm + 0.15, c, z), at(sm - 0.3, c, z)], 0.1, 12
        )
        K.mat("steel").tube(at(sm - 0.12, c, z), at(sm - 0.02, c, z), 0.17, 12)


def kerb(K, sx, s):
    """low wall along the trench from the leg to its sloped end, s = side; joints across the crest every 3 m.
    The south faces are dark up to a thin light rim (video frames 1, 300, 700)"""
    top, toe = KEND
    y0, y1 = sorted((s * TW, s * KY))
    q = [(NLX - 0.3, 0), (toe, 0), (top, KZ), (NLX - 0.3, KZ)]
    K.mat("concL").extr([(sx * x, z) for x, z in q], y0, y1, "y")
    K.mat("concD")
    for x in np.arange(NLX + 2.9, top - 0.6, 3.05):
        K.beam((sx * x, y0, KZ), (sx * x, y1, KZ), 0.04, 0.02)
        K.beam((sx * x, s * (KY + 0.005), 0), (sx * x, s * (KY + 0.005), KZ), 0.04, 0.02)
    if s < 0:
        q = [(TIP[0] + 0.1, 0.02), (toe - 0.2, 0.02), (top - 0.1, KZ - 0.13), (TIP[0] + 0.1, KZ - 0.13)]
        K.mat("black").extr([(sx * x, z) for x, z in q], -KY - 0.03, -KY, "y")


def north_wall(K, y):
    """small pipes on the shaded north wall; their sizes and the wall's depth are guesses"""
    K.mat("steelD")
    K.tube((-6.9, y + 0.12, 0), (-6.9, y + 0.12, 12.6), 0.07, 12)
    K.mat("grey").pipe([(-4.4, y + 0.55, 0.05), (-4.4, y + 0.55, 8.8), (-4.4, y - 0.1, 8.8)], 0.14, 12)
    K.mat("steelD")
    for z in (0.8, 3.3, 5.8, 8.1):
        K.beam((-4.4, y - 0.1, z), (-4.4, y + 0.5, z), 0.1)
    K.mat("grey").box((-5.9, y + 0.05, 0.55), (-5.4, y + 0.45, 1.35))
    K.mat("steelD").tube((-5.65, y + 0.25, 0), (-5.65, y + 0.25, 0.6), 0.09, 12)
    K.pipe([(9.4, y + 0.12, 0.1), (9.4, y + 0.12, 8.5), (9.7, y + 0.12, 9.4), (9.7, y + 0.12, 13)], 0.06, 12)


# Flame deflector: 68 water pipes a side, 54 across the middle and 7 up each bank, under a round cap
PITCH = 0.2194  # between pipes, counted on the aerial photos: 8 inch pipe (0.219 m) side by side
PIPE_R = 0.103  # a little thin, so the grooves show at a distance
FLAT, SIDE = 54, 7
HALF = FLAT * PITCH / 2  # half width of the middle part
BANK_W = SIDE * PITCH * math.sqrt(0.5)  # width, and height, of a bank
RIDGE = (1.08, 0.43)  # foot of the ridge cap (x, z)
TURN = (5.5, -5.2)  # end of the straight slope, where the pipes turn from bare steel to brown
MOUTH = (13.35, FZ + 0.13)  # open lower ends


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

    pipes = [((i - (FLAT - 1) / 2) * PITCH, 0, 0) for i in range(FLAT)]
    for sg in (-1, 1):
        for k in range(SIDE):
            d = (k + 0.5) * PITCH * math.sqrt(0.5)
            pipes.append((sg * (HALF + d), d, -sg))
    pipes.sort()

    def shell(sx, y, h, lean, stations, r):
        """upper part of a pipe through `stations` = (point on the axis, normal), closed underneath"""
        v = []
        for p, n in stations:
            o = unit(n + V(0, lean, 0))  # away from the bed: banks lean to the middle
            side = unit(np.cross(o, V(n[2], 0, -n[0])))
            for q in range(9):
                c = math.radians(-10 + 200 * q / 8)
                v.append(p + side * r * math.cos(c) + o * r * math.sin(c))
        m = len(stations)
        K.add(
            v,
            [
                (j * 9 + i, j * 9 + (i + 1) % 9, (j + 1) * 9 + (i + 1) % 9, (j + 1) * 9 + i)
                for j in range(m - 1)
                for i in range(9)
            ]
            + [tuple(range(9)), tuple(range(9 * m - 1, 9 * m - 10, -1))],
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
        ys = [(-HALF - BANK_W, BANK_W), (-HALF, 0), (HALF, 0), (HALF + BANK_W, BANK_W)]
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
        for y0, y1 in ((-TW, -HALF - BANK_W), (HALF + BANK_W, TW)):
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
    K.mat("pipeU").extr(prof, -HALF, HALF, "y")
    K.mat("steelD")
    for y in (-HALF, 0, HALF):
        for a, b in zip(inn, inn[1:]):
            K.beam((a[0], y, a[1]), (b[0], y, b[1]), 0.05, 0.03)
    # facets, east to west: on the cap and at the top of the bank
    nx, nz = run()[0][0][2:]
    h = BANK_W + 0.08
    foot = (x + nx * h, z + nz * h)
    outer = [foot, (1.5, 2.1), (0.64, 2.57)]
    outer += [(-p, q) for p, q in outer[::-1]]
    inner = [(x * math.cos(a), z + x * math.sin(a)) for a in np.linspace(0, math.pi, 6)]
    for sg, wall in ((-1, -TW), (1, TW)):
        y0, y1 = sg * HALF, sg * (HALF + BANK_W)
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
    return max(FZ, FZ * (RAMP - abs(x)) / (RAMP - FX))


# plate joints of the trench walls: x 15 to 37 and all levels read off the north wall (photo of 7 December);
# -15 and -21 from the docuseries; the rest repeat the 6 m step
JOINTS = (-36.9, -33.0, -27.0, -21.0, -15.0, -9.0, -3.0, 3.0, 9.0, 15.0, 20.9, 27.0, 33.0, 36.9)
COURSES = (9.9, 7.4, 5.85, 3.45, 1.1, -1.2, -3.65, -6.0)


def cladding(K, s):
    """steel plates on a trench wall (side s) from the floor up to the copings: one fine sheet whose tone
    carries the soot, with weld seams and the bolted plates at the portals"""
    y = s * TW

    def top(x):
        """under the coping, and under the deck's ceiling"""
        return min(max(Z * (TIP[0] - abs(x)) / (TIP[0] - XD) - 0.5, 0.3), CEIL if abs(x) < FACE - 0.3 else Z)

    def soft(u):
        u = min(max(u, 0), 1)
        return u * u * (3 - 2 * u)

    def tone(x, z):
        """0.5 = clean plate, 0 = black. Next to the deflector: from frames of July 2026, softness guessed.
        Below the joint at 1.1 m the east half is dark up to x 24 and fades out at 36 (photo of 7 December);
        the west half is in shade in every photo and gets half of that, a guess"""
        u = math.hypot((abs(x) - 9.0) / 4.4, (z + 1.2 - 0.12 * (abs(x) - 9.0)) / 3.0)
        u += 0.07 * math.sin(1.9 * x + z) + 0.05 * math.sin(2.7 * z - 0.8 * x)
        soot = 0.8 * soft((1.35 - u) / 1.0)
        far = soft((36 - abs(x)) / 13) * soft((1.2 - z) / 0.5) * soft((abs(x) - 6) / 3)
        far *= (0.6 if x > 0 else 0.3) * (0.85 + 0.15 * math.sin(0.9 * x + 1.3 * z))
        return 0.5 * (1 - max(soot, far))

    xs, rows = np.linspace(-RAMP + 0.3, RAMP - 0.3, 180), 26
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
    for x in JOINTS:
        K.beam((x, f, floor_z(x)), (x, f, top(x)), 0.035, 0.03)
    for z in COURSES:
        ok = [
            x for x in np.arange(-RAMP + 0.4, RAMP - 0.4, 0.1) if floor_z(x) < z - 0.05 and top(x) > z + 0.05
        ]
        K.beam((ok[0], f, z), (ok[-1], f, z), 0.03, 0.035)
    # plates with bolt groups under each portal beam (their exact number of bolts is a guess)
    for sx in (-1, 1):
        for a, b, z0, z1 in (
            (9.4, 10.8, 4.7, 6.3),
            (8.3, 9.2, 3.2, 6.6),
            (7.4, 8.2, 4.2, 5.8),
            (10.0, 11.5, 3.2, 4.45),
        ):
            p, q = sorted((sx * a, sx * b))
            K.mat("pipeU").box((p, min(f, f - s * 0.05), z0), (q, max(f, f - s * 0.05), z1))
            K.mat("steelD")
            for u in np.arange(p + 0.2, q - 0.1, 0.35):
                for w in np.arange(z0 + 0.2, z1 - 0.1, 0.4):
                    K.tube((u, f - s * 0.05, w), (u, f - s * 0.11, w), 0.05, 6)
    # sloped foot along floor and ramps, lighter than the plates
    K.mat("conc")
    for lo, hi in ((-RAMP + 0.4, -FX), (-FX, -14.4), (14.4, FX), (FX, RAMP - 0.4)):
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


CEIL = 8.1  # steel ceiling under the deck, a little above the foot of the portal beams
FACE = 9.3  # outer face of the portal beams


def ceiling(K):
    """steel underside of the deck round the ring, with sloped plates in the four corners"""
    z, n, x1 = CEIL, 32, FACE - 0.1
    K.mat("grey")
    an = [2 * math.pi * i / n for i in range(n)]
    ou = []
    for a in an:
        c, s = abs(math.cos(a)), abs(math.sin(a))
        k = min(x1 / c if c > 1e-6 else 1e9, TW / s if s > 1e-6 else 1e9)
        ou.append((k * math.cos(a), k * math.sin(a), z))
    K.add(
        [(5.3 * math.cos(a), 5.3 * math.sin(a), z) for a in an] + ou,
        [(i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)],
    )
    # number band at the foot of the ring
    K.lathe(
        (0, 0, 7.5), (0, 0, 9.4), [(1, 4.5), (0.35, 4.6), (0, 5.15), (0.05, 5.35), (0.4, 5.35)], 64, False
    )
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = sx * x1, sy * TW
            K.add([(x - sx * 2.6, y, z), (x, y - sy * 2.6, z), (x, y, ZL)], [(0, 1, 2)])


def portal(K, sx):
    """plain steel beam under the deck edge: level joint, upright seams, stiffened foot, haunch plates in both
    corners and flat bars down the walls"""
    a, b = sorted((sx * FACE, sx * (FACE - 0.45)))
    K.mat("grey")
    K.box((a, -TW, ZL), (b, TW, 9.96))
    K.box((a, -TW, 10.0), (b, TW, Z - 0.35))
    f = sx * (FACE + 0.01)
    K.mat("concD").beam((f, -TW, 9.98), (f, TW, 9.98), 0.03, 0.05)
    for y in np.linspace(-TW, TW, 7)[1:-1]:
        K.beam((f, y, ZL), (f, y, Z - 0.4), 0.025, 0.03)
    K.mat("steelD").beam((sx * (FACE - 0.2), -TW, ZL - 0.02), (sx * (FACE - 0.2), TW, ZL - 0.02), 0.5, 0.12)
    for sy in (-1, 1):
        w = sy * TW
        x0, x1 = sorted((sx * (FACE - 0.16), sx * (FACE - 0.24)))
        K.mat("grey").extr([(w, ZL), (w - sy * 0.95, ZL), (w, ZL - 1.3)], x0, x1, "x")
        for d in (0.12, 1.35):
            K.beam(
                (sx * (FACE - d), w - sy * 0.12, 3.4), (sx * (FACE - d), w - sy * 0.12, ZL + 0.05), 0.16, 0.12
            )


def stubs(K):
    """short pipes under the portal beams, a small instrument box and an elbow by the north wall; their
    distance behind the beam's face is a guess"""
    K.mat("grey")
    for x, y, d in ((8.7, 1.7, 0.19), (-8.7, -1.2, 0.13), (-7.6, 5.4, 0.12)):
        K.tube((x, y, ZL + 0.6), (x, y, ZL - 0.68), d, 16)
        K.mat("steelD").tube((x, y, ZL - 0.06), (x, y, ZL), d + 0.1, 16)
        K.mat("black").tube((x, y, ZL - 0.69), (x, y, ZL - 0.67), d - 0.03, 16)
        K.mat("grey")
    K.cbox((-8.9, -1.0, ZL - 0.78), (0.2, 0.24, 0.6))
    K.beam((-8.9, -1.0, ZL - 0.5), (-8.9, -1.0, ZL + 0.1), 0.06)
    K.mat("black")
    for z in (0.65, 0.93):
        K.cbox((-9.0, -1.0, ZL - z), (0.02, 0.16, 0.18))
    K.mat("steelD").pipe(
        [(-8.4, 6.0, ZL + 0.5), (-8.4, 6.0, ZL - 0.55), (-8.4, 7.0, ZL - 0.55)], 0.13, 14, 1.2
    )


def ramps(K):
    """steel plates 2.42 m long in three lanes with rows of holes, both running out level into flush border
    plates; the east one is browner with two dark streaks along it (photos of 7 and 13 December)"""
    L = math.hypot(RAMP - FX, FZ)
    ys = (-TW + 0.45, -2.42, 2.38, TW - 0.45)
    K.mat("dusty").add(
        [(x, y, z - 0.06) for y in (-TW, TW) for x, z in ((-RAMP, 0), (-FX, FZ), (FX, FZ), (RAMP, 0))],
        [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6)],
    )
    for sx in (-1, 1):
        F = Face(K, (sx * FX, 0, FZ), (sx * (RAMP - FX), 0, -FZ), (0, sx, 0))
        step = L / 10
        for i in range(10):
            for j in range(3):
                y0, y1 = sorted((sx * ys[j], sx * ys[j + 1]))
                m = "mountDeck" if sx < 0 else "dusty"
                h = 0.02 * F.rg.random()
                F.plate(i * step, (i + 1) * step, y0, y1, h, m, 0.08, 0.015)
                u = i * step + 0.3 + 0.605 * np.arange(4)
                w = np.arange(y0 + 0.35, y1 - 0.2, 0.605)
                F.marks(
                    [(p - 0.045, p + 0.045, q - 0.045, q + 0.045) for p in u for q in w], h + 0.006, "steelD"
                )
        # dark streaks: short strips, narrower towards both ends
        rows = ((6.35, 12.0, 24.0, 0.75), (0.45, 13.0, 24.0, 0.6)) if sx > 0 else ()
        for y, a, b, w in rows:
            us = np.linspace(a, b, 24)
            wd = [w * (0.35 + 0.65 * math.sin(math.pi * (0.08 + 0.84 * i / 23))) for i in range(24)]
            wd = [p * (0.85 + 0.15 * math.sin(2.3 * i)) for i, p in enumerate(wd)]
            v = [F.at(u, sx * y + e * p, 0.027) for u, p in zip(us, wd) for e in (-1, 1)]
            K.mat("mountStain").add(v, [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(23)])
        # flush border plates across the end and under the ends of the kerbs
        a, b = sorted((sx * RAMP, sx * PIT[0]))
        K.mat("concL")
        for y0, y1 in ((-PIT[1], -3.0), (-3.0, 3.0), (3.0, PIT[1])):
            K.box((a, y0 + 0.01, -0.35), (b, y1 - 0.01, 0.012))
        K.mat("steelD").beam((sx * RAMP, -TW, 0.0), (sx * RAMP, TW, 0.0), 0.07, 0.06)


def build():
    K = Kit("GRP_mount")
    K.frame((0, 0, 0), YAW)
    deck(K)
    ring(K)
    south_face(K)
    doors(K)
    # solid behind the south face, open at the two door bays
    K.mat("concD")
    for x0, x1, z0 in (
        (-XD, DOORS[0][0], 0),
        (DOORS[0][1], DOORS[1][0], 0),
        (DOORS[1][1], XD, 0),
        (-XD, XD, 4.35),
    ):
        y = [YS + (FS - YS) * (1 - z / Z) + 0.9 for z in (z0, Z - 1.0)]
        K.extr([(y[0], z0), (-TW, z0), (-TW, Z - 1.0), (y[1], Z - 1.0)], x0, x1, "x")
    for sx in (-1, 1):
        wing(K, sx)
        coping(K, sx)
        portal(K, sx)
        for s in (-1, 1):
            kerb(K, sx, s)
    # north side: no wings, only the two legs and a plain wall set back under the deck edge
    K.mat("concD").box((-XD, TW, 0), (XD, KY - 0.3, Z - 0.1))
    K.mat("conc").panels(
        [(x, KY + 0.1, z) for x, z in ((XD, 0), (-XD, 0), (-XD, Z - 0.5), (XD, Z - 0.5))],
        6,
        5,
        0.3,
        0.05,
        0.03,
        9,
    )
    north_wall(K, KY + 0.1)
    for s, y1 in ((-1, 8.74), (1, KY)):
        w = [(-XD, Z - 0.35), (-NLX, KZ - 0.3), (-RAMP, 0), (-RAMP, -0.8), (-FX, FZ - 0.5)]
        w += [(-x, z) for x, z in w[::-1]]
        K.mat("concD").extr(w, *sorted((s * TW, s * y1)), "y")
        cladding(K, s)
    ramps(K)
    stubs(K)
    ceiling(K)
    deflector(K)
    # hooded service housings on the ring's axis: one over the south face, one over the east portal
    housing(K, -0.12, -90, 6.15, 9.6, 1.39, 1.45, 1.82, (14.25, 8.25))
    housing(K, 0.13, -17.3, 6.56, 9.89, 1.54, 1.6, 1.79, None)
    return K.done()
