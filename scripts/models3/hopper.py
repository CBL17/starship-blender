"""Starhopper, the 2019 test vehicle, on its lot across the road behind Pad 2, as it stood in 2026.

It is bare steel now: its cladding, leg fairings, masts, cameras, radar and engine are gone.

Sources, all used for measuring only:
- drone video, frames 300 to 700: position (the west leg shows beside the tower)
- NOAA aerial, early 2026 (public domain): the three feet and the four tanks on the dome
- six ground photos, November 2024 to July 2026: cameras solved together from the 9 m body, the sheet
  joints and the legs (2 to 5 px in 2300 to 4100 px wide pictures, about 5 cm). The body was then unrolled
  into azimuth and height, and dome parts were triangulated from two to four pictures.
- aerial photo of 7 December 2026: colours, everything on the dome, the pipe down the body, and the lot
  with its paint, trailers, cable drums, gravel and scrub (about 0.1 m on the vehicle, 0.5 m on the lot)
Azimuths are in the model frame. The legs are P = 198, Q = 318 and T = 78 degrees.
Marked "guess" below = not measured. Cars, lifts and cones are left out: they change from day to day. Bay
lines hidden under cars continue the pattern beside them. The walls of the lot are in leftside.py."""

import math
import os

import numpy as np

from kit import COL, Kit, V, unit
from site_plan import LOT, LOT_GRAVEL, LOT_PONDS, meet

COL.update(
    {
        "hopSkin": (0.50, 0.495, 0.485),
        "hopDome": (0.66, 0.68, 0.70),
        "hopLeg": (0.61, 0.59, 0.55),
        "hopSeam": (0.41, 0.40, 0.385),
        "hopWeld": (0.38, 0.36, 0.34),
        "hopSlab": (0.84, 0.83, 0.80),
        "hopPaint": (0.80, 0.60, 0.20),
        "hopScrub": (0.2, 0.215, 0.13),
        "hopScrubLight": (0.31, 0.315, 0.19),
        "hopScrubDry": (0.36, 0.32, 0.21),
        "hopGravel": (0.50, 0.45, 0.39),
        "hopRoof": (0.62, 0.60, 0.56),
    }
)

C = (-19.5, 206.0)
GROUND = -0.03  # top of the lot in ground.py
R = 4.5
P, Q, T = LEGS = (198, 318, 78)
SEAMS = (4.12, 5.33, 7.70, 10.10, 12.46, 14.87)  # bottom edge, four level joints, shoulder
PLATES = 72  # degrees: five plates to a ring, and every second ring is turned by JOINT[1] - JOINT[0]
JOINT = (65.5, 42.7)
DOME = [
    (4.5, 14.87),
    (4.24, 15.57),
    (4.09, 15.75),
    (3.84, 16.01),
    (3.41, 16.45),
    (2.94, 16.81),
    (2.54, 17.11),
]
DOME += [(1.96, 17.43), (1.39, 17.62), (0.81, 17.78), (0.02, 17.85)]
LEG_FOOT, LEG_TOP, LEG_R = (9.48, 0.0), (4.23, 14.75), 0.42  # axis of a leg (distance from the axis, height)
STRUT = ((3.9, 5.62), (7.85, 1.93), (9.0, 0.18))  # axis of the thick strut: body, collar, foot
RIM = 3.87  # inner wall of the open ring under the body


def polar(r, deg, z=0.0):
    return V(r * math.cos(math.radians(deg)), r * math.sin(math.radians(deg)), z)


def dome(r):
    return float(np.interp(r, [p[0] for p in DOME[::-1]], [p[1] for p in DOME[::-1]]))


def skin(deg, z, lift=0.0, side=0.0):
    """point on the body; side = metres along the surface, counter-clockwise from above"""
    return polar(R + lift, deg + math.degrees(side / R), z)


def turn(K, deg):
    """x outwards, y counter-clockwise, z up"""
    return K.frame((*C, GROUND), deg)


def block(K, deg, z, w, h, depth):
    turn(K, deg).box((R - 0.03, -w / 2, z - h / 2), (R + depth, w / 2, z + h / 2))
    turn(K, 0)


def sheet(K, rows, tone):
    """surface through rows of points, all rows equally long"""
    n = len(rows[0])
    faces = [
        (j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i)
        for j in range(len(rows) - 1)
        for i in range(n - 1)
    ]
    K.add([p for row in rows for p in row], faces, tone)


def oval(K, deg, z, half, lift):
    """rings of an ellipse on the body: half = [(half width, half height)], lift = [height above it]"""
    n, points = 48, []
    for (a, b), up in zip(half, lift):
        points += [
            skin(deg, z + b * math.sin(k), up, a * math.cos(k)) for k in np.linspace(0, 2 * math.pi, n, False)
        ]
    faces = [
        (j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i)
        for j in range(len(half) - 1)
        for i in range(n)
    ]
    K.add(points, faces, [0.5] * len(points))


def body(K):
    rng = np.random.default_rng(3)
    K.mat("hopSkin")
    for ring, (z0, z1) in enumerate(zip(SEAMS, SEAMS[1:])):
        heights = (z0, 4.56, 5.0, z1) if ring == 0 else np.linspace(z0, z1, 5)
        for plate in range(5):
            start, shade = JOINT[ring % 2] + plate * PLATES, 0.35 + 0.4 * rng.random()
            az = np.linspace(start, start + PLATES, 19)
            wave = rng.normal(0, 0.005, (len(heights), len(az)))  # shallow dents: size and places are a guess
            wave[[0, -1]] = 0
            wave[:, [0, -1]] = 0
            near = np.array([min(abs((a - leg + 180) % 360 - 180) for leg in LEGS) for a in az])
            tone = [shade - 0.3 * (d < 10) for d in near]  # darker where the leg fairings used to be
            for j in range(len(heights) - 1):
                row = [[skin(a, heights[k], wave[k, i]) for i, a in enumerate(az)] for k in (j, j + 1)]
                if ring == 0 and j < 2:  # the ring is cut open below each thick strut
                    for i in range(len(az) - 1):
                        if near[i : i + 2].max() > 5:
                            sheet(K, [r[i : i + 2] for r in row], tone[i : i + 2] * 2)
                else:
                    sheet(K, row, tone * 2)
    K.mat("hopDome")
    for start, width, rings in ((213.5, 18, DOME[:2]), (8, 30, DOME[1:9]), (8, 360, DOME[8:])):
        for k in range(360 // width):
            az = np.linspace(start + width * k, start + width * (k + 1), width // 6 + 1)
            rows = [[polar(r, a, z) for a in az] for r, z in rings]
            sheet(K, rows, [0.55 + 0.1 * rng.random()] * len(rows) * len(az))
    # weld beads
    K.mat("hopSeam")
    for z in SEAMS[1:]:
        K.lathe((0, 0, z - 0.015), (0, 0, z + 0.015), [(0, R), (0.5, R + 0.012), (1, R)], 72, False)
    for ring, (z0, z1) in enumerate(zip(SEAMS, SEAMS[1:])):
        for plate in range(5):
            a = JOINT[ring % 2] + plate * PLATES
            K.beam(skin(a, z0), skin(a, z1), 0.025, 0.024, up=polar(1, a))
    K.lathe((0, 0, 15.6), (0, 0, 15.63), [(0, 4.235), (0.5, 4.24), (1, 4.215)], 72, False)
    K.mat("hopDome")  # hardly show in the picture from above
    for k in range(20):  # lower band of the dome
        a = 213.5 + 18 * k
        K.beam(polar(4.5, a, 14.87), polar(4.24, a, 15.58), 0.022, 0.02, up=polar(1, a))
    for k in range(12):  # plates above it; only the joint at 248 degrees was measured
        points = [polar(r, 8 + 30 * k, z + 0.002) for r, z in DOME[1:9]]
        for p, q in zip(points, points[1:]):
            K.beam(p, q, 0.022, 0.018)
    K.mat("hopSeam")
    # rows of stitch welds from the stiffeners inside
    for z in (14.52, 12.77, 10.40):
        points = []
        for a in np.arange(0, 360, 1.6):
            points += [
                skin(a, z + dz, 0.007, dy)
                for dy, dz in ((-0.02, -0.02), (0.02, -0.02), (0.02, 0.02), (-0.02, 0.02))
            ]
        K.add(points, [tuple(range(i, i + 4)) for i in range(0, len(points), 4)], [0.5] * len(points))


def slot(K, a0, a1, at):
    """dark opening with round ends between two azimuths; at(azimuth, -1..1) = point"""
    az = np.linspace(a0, a1, 9)
    half = [0.45, 0.85, 1, 1, 1, 1, 1, 0.85, 0.45]
    sheet(K, [[at(a, s * h) for a, h in zip(az, half)] for s in (-1, 1)], [0.5] * 18)


def underside(K):
    """Open ring: a flange with slots and an inner wall with four openings in each third. Empty above it."""
    bottom, top = SEAMS[0], 4.76
    K.mat("steelD")
    K.lathe((0, 0, bottom), (0, 0, bottom + 0.02), [(0, RIM), (0, R), (1, R), (1, RIM), (0, RIM)], 72, False)
    K.lathe((0, 0, bottom), (0, 0, top), [(0, RIM), (1, RIM), (1, RIM + 0.02), (0, RIM + 0.02)], 72, False)
    K.lathe((0, 0, top), (0, 0, top + 0.02), [(0, RIM - 0.06), (0, R - 0.02), (1, R - 0.02)], 72, False)
    K.mat("black")
    for leg in LEGS:
        for k in (33, 51, 69, 87):
            slot(K, leg + k - 7.6, leg + k + 7.6, lambda a, s: polar(RIM - 0.006, a, 4.44 + 0.115 * s))
            slot(K, leg + k - 8.2, leg + k + 8.2, lambda a, s: polar(4.23 + 0.14 * s, a, bottom - 0.004))
    # inside: wall, tank bottom and two pipes behind the ports. Height and shape are a guess: it is dark
    K.mat("dark").lathe((0, 0, top), (0, 0, 6.5), [(0, R - 0.03), (1, R - 0.03)], 48, False)
    K.lathe(
        (0, 0, 5.5), (0, 0, 6.5), [(0, 0.02), (0.05, 1.3), (0.3, 2.7), (0.65, 3.8), (1, R - 0.03)], 48, False
    )
    for a in (31, 36):
        K.pipe([polar(4.4, a, 5.05), polar(2.2, a, 5.05), polar(1.8, a, 6.0)], 0.11, 10)


def along(leg, r, z, side=0.0):
    return polar(r, leg, z) + polar(side, leg + 90)


def leg(K, a):
    foot, top = along(a, *LEG_FOOT), along(a, *LEG_TOP)
    d = unit(top - foot)
    out = unit(np.cross(d, polar(1, a + 90)))
    out = out if out @ polar(1, a) > 0 else -out  # square to the leg, away from the body
    K.mat("hopLeg")
    # the foot is cut level: shear the first ring of the tube onto the ground
    n, points = 28, []
    for t in (0.0, 0.07, 0.36, 0.76, 1.0):
        p = foot + (top - foot) * t
        for k in range(n):
            c, s = math.cos(2 * math.pi * k / n), math.sin(2 * math.pi * k / n)
            q = p + out * LEG_R * c + polar(1, a + 90) * LEG_R * s
            points.append(q - d * (q[2] / d[2]) if t == 0 else q)
    faces = [
        (j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i)
        for j in range(4)
        for i in range(n)
    ]
    K.add(points, faces + [tuple(range(4 * n, 5 * n))], [0.5] * len(points))
    A, B, E = (along(a, *p) for p in STRUT)
    K.tube(A, B, LEG_R, 28)
    K.tube(B - unit(B - A) * 0.1, E, LEG_R - 0.01, 28, 0.33)
    for s in (-1, 1):  # two thin struts from the lower edge of the body to the thick one
        K.tube(polar(R - 0.2, a + s * 24.5, 4.86), along(a, 7.65, 2.05, s * 0.24), 0.17, 16)
    K.mat("hopWeld")
    for t in (0.365, 0.76):  # joints of the tubes, measured on all three legs
        p = foot + (top - foot) * t
        K.lathe(p - d * 0.02, p + d * 0.02, [(0, LEG_R), (0.5, LEG_R + 0.014), (1, LEG_R)], 28, False)
    u = unit(B - A)
    for t in (0.45, 1.0):
        K.lathe(
            A + (B - A) * t - u * 0.02,
            A + (B - A) * t + u * 0.02,
            [(0, LEG_R), (0.5, LEG_R + 0.014), (1, LEG_R)],
            28,
            False,
        )
    for q0, q1, o, half in (
        (foot + d * 0.6, top - d * 0.8, out, 0.011),
        (A + u, B, unit(np.cross(u, polar(1, a - 90))), 0.009),
    ):  # seam along the leg, and one along the strut
        m = unit(o * 0.6 + polar(1, a + 90) * 0.8)
        K.beam(q0 + m * LEG_R, q1 + m * LEG_R, half * 2, 0.012, up=m)
    K.mat("hopLeg")
    collar(K, A, B, a)
    # lifting plate with a hole on the outer side of the top, and the pad it is welded to
    turn(K, a)
    plate(K, [(4.52, 14.88), (4.82, 14.9), (4.99, 13.85), (4.88, 13.8)], 0.05)
    K.mat("black").tube((4.71, -0.03, 14.76), (4.71, 0.03, 14.76), 0.05, 12)
    # triangular plate that carries the strut, with its triangular window and cross pieces on the slab
    K.mat("hopLeg")
    for shape in (
        [(7.55, 0.06), (7.93, 0.06), (7.93, 1.2), (7.55, 1.62)],
        [(7.93, 0.06), (8.82, 0.06), (8.72, 0.24), (7.93, 0.24)],
        [(7.93, 0.72), (8.36, 0.24), (8.72, 0.24), (7.93, 1.2)],
    ):
        plate(K, shape, 0.05)
    K.mat("steelD")
    for x in (7.5, 8.78):
        K.box((x - 0.06, -0.42, 0), (x + 0.06, 0.42, 0.14))
    K.box((7.5, -0.1, 0), (8.8, 0.1, 0.06))
    # shoe under the strut
    K.mat("hopLeg")
    for y in (-0.16, 0.16):
        plate(K, [(6.52, 2.62), (6.56, 1.96), (7.02, 1.92), (7.2, 2.1)], 0.02, y)
    K.box((6.52, -0.2, 1.92), (7.04, 0.2, 1.95))
    # round base plate
    K.mat("steelD").lathe((9.48, 0, 0), (9.48, 0, 0.035), [(0, 0.56), (1, 0.56)], 40)
    if a == Q:
        lugs(K)
    turn(K, 0)


def plate(K, shape, t, y=0.0):
    """flat plate in the plane of the leg, t thick; shape = [(distance, height)]"""
    n = len(shape)
    K.add(
        [(r, y + s * t / 2, z) for s in (-1, 1) for r, z in shape],
        [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))]
        + [(i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)],
        [0.5] * (2 * n),
    )


def collar(K, A, B, a):
    """curved plate full of holes across the top of the strut, where the leg meets it"""
    u, side = unit(B - A), polar(1, a + 90)
    up = unit(np.cross(u, side))
    up = up if up[2] > 0 else -up

    def at(t, k, lift):
        return B + u * t + (up * math.cos(k) + side * math.sin(k)) * (LEG_R + lift)

    ks = np.linspace(-1.75, 1.75, 21)
    sheet(K, [[at(-0.36 + 0.1 * abs(k), k, h) for k in ks] for h in (0, 0.02)], [0.7] * 42)
    sheet(K, [[at(t, k, 0.02) for k in ks] for t in (-0.2, 0.02)], [0.7] * 42)
    sheet(K, [[at(-0.36 + 0.1 * abs(k), k, 0.02) for k in ks], [at(-0.2, k, 0.02) for k in ks]], [0.7] * 42)
    K.mat("black")
    for row, t in enumerate((-0.17, -0.1, -0.03)):
        for k in np.arange(-1.6, 1.61, 0.2) + 0.1 * (row % 2):
            p = at(t, k, 0.021)
            K.tube(p, p + unit(p - (B + u * t)) * 0.003, 0.017, 8)
    K.mat("hopLeg")


def lugs(K):
    """Leg Q only: two plates with holes on its outer side and oval patches on both flanks"""
    for y in (-0.19, 0.19):
        plate(K, [(8.42, 4.1), (8.86, 4.06), (8.68, 3.62), (8.42, 3.62)], 0.02, y)
    K.mat("black")
    for y in (-0.202, 0.202):
        for r, z in ((8.76, 4.0), (8.73, 3.9), (8.70, 3.8), (8.67, 3.7), (8.52, 4.0), (8.52, 3.72)):
            K.tube((r, y - 0.001, z), (r, y + 0.001, z), 0.022, 8)
        plate(K, [(8.58, 3.96), (8.66, 3.94), (8.6, 3.74), (8.55, 3.74)], 0.003, y)
    K.mat("hopWeld")
    d = unit(V(*LEG_TOP) - V(*LEG_FOOT))
    for s in (-1, 1):
        points = []
        for lift, grow in ((-0.05, 1.0), (0.025, 1.0), (0.03, 0.8)):
            for k in np.linspace(0, 2 * math.pi, 20, False):
                r, z = (
                    V(8.3, 3.28) + d * 0.21 * grow * math.cos(k) + V(-d[1], d[0]) * 0.1 * grow * math.sin(k)
                )
                points.append((r, s * (LEG_R + lift), z))
        faces = [
            (j * 20 + i, j * 20 + (i + 1) % 20, j * 20 + 20 + (i + 1) % 20, j * 20 + 20 + i)
            for j in range(2)
            for i in range(20)
        ]
        K.add(points, faces + [tuple(range(40, 60))], [0.5] * 60)


def manhole(K, deg, z, pins):
    """oval cover with 24 bolts on a wide pad, handles, hinge blocks; pins = side of the two pins beside it"""
    K.mat("hopWeld")
    oval(K, deg, z, [(0.79, 0.61), (0.755, 0.575)], [0.0, 0.012])
    K.mat("steelD")
    oval(K, deg, z, [(0.755, 0.575), (0.755, 0.575), (0.52, 0.36), (0.52, 0.36)], [0.0, 0.045, 0.045, 0.01])
    oval(K, deg, z, [(0.5, 0.345), (0.49, 0.335), (0.25, 0.17), (0.01, 0.01)], [0.01, 0.03, 0.03, 0.03])
    K.mat("hopWeld")
    for k in np.arange(24) * math.pi / 12:
        y, up = 0.588 * math.cos(k), 0.415 * math.sin(k)
        K.tube(skin(deg, z + up, 0.04, y), skin(deg, z + up, 0.075, y), 0.032, 6)
        K.tube(skin(deg, z + up, 0.07, y), skin(deg, z + up, 0.095, y), 0.016, 6)
    for y, dz in ((0, 0.055), (0, -0.115), (0, 0.27)):
        grip(K, deg, z + dz, 0.15 if dz < 0.2 else 0.05, y)
    for y in (-0.26, 0.26):
        grip(K, deg, z, 0.13, y, True)
        turn(K, deg).box((R - 0.05, y * 1.42 - 0.05, z - 0.09), (R + 0.06, y * 1.42 + 0.05, z + 0.09))
        turn(K, 0)
    for dz in (0.085, -0.085):
        K.beam(skin(deg, z + dz, 0.03, pins * 0.8), skin(deg, z + dz, 0.05, pins * 0.96), 0.045)


def grip(K, deg, z, w, y=0.0, upright=False):
    """U-shaped handle, or a stand-off that once carried cables"""
    a, b = ((y, -w / 2), (y, w / 2)) if upright else ((y - w / 2, 0), (y + w / 2, 0))
    points = [skin(deg, z + p[1], h, p[0]) for p, h in ((a, 0), (a, 0.075), (b, 0.075), (b, 0))]
    for p, q in zip(points, points[1:]):
        K.beam(p, q, 0.03, up=polar(1, deg + 90) if upright else (0, 0, 1))


def pipe_on_body(K, route, r, lift):
    """route = [(azimuth, height)]; level runs follow the curve"""
    points = [skin(*route[0], lift)]
    for (a0, z0), (a1, z1) in zip(route, route[1:]):
        n = max(1, round(abs(a1 - a0) / 6))
        points += [skin(a0 + (a1 - a0) * i / n, z0 + (z1 - z0) * i / n, lift) for i in range(1, n + 1)]
    K.pipe(points, r, 10, 2.5)


def clamps(K, az, heights, w):
    """angle brackets of the old cable runs"""
    for z in heights:
        turn(K, az)
        K.box((R - 0.02, -w / 2, z - 0.03), (R + 0.012, w / 2, z + 0.03))
        K.box((R, -w / 2, z - 0.03), (R + 0.07, w / 2, z - 0.015))
        K.box((R + 0.055, -w / 2, z - 0.015), (R + 0.07, w / 2, z + 0.015))
    turn(K, 0)


def port(K, az, z, w, h):
    """rectangular opening with a thin frame"""
    K.mat("hopWeld")
    block(K, az, z, w + 0.03, h + 0.03, 0.006)
    K.mat("black")
    block(K, az, z, w, h, 0.01)


def nozzle(K, az, z, r):
    K.mat("steelD").lathe(
        skin(az, z, -0.05), skin(az, z, 0.07), [(0, r), (0.75, r), (0.75, r * 1.5), (1, r * 1.5)], 16
    )
    K.mat("black").tube(skin(az, z, 0.069), skin(az, z, 0.073), r * 0.7, 12)


def sensor_frame(K, az, z, housing):
    """four arms of angle iron and a plate that hold a box away from the body"""
    turn(K, az).mat("hopSkin").box((R - 0.05, -0.46, z - 0.27), (R + 0.02, 0.46, z + 0.27))
    K.mat("tan")
    for s in (-1, 1):
        for h in (-1, 1):
            K.beam((R, s * 0.45, z + h * 0.24), (R + 0.24, s * 0.17, z + h * 0.15), 0.04)
    for h in (-0.15, 0.15):
        K.beam((R + 0.24, -0.17, z + h), (R + 0.24, 0.17, z + h), 0.04)
    if housing:
        K.mat("white").lathe(
            (R + 0.33, 0, z - 0.25),
            (R + 0.33, 0, z + 0.25),
            [(0, 0.1), (0.15, 0.17), (0.75, 0.17), (1, 0.09)],
            10,
        )
        K.mat("black")
        for y in (-0.08, 0.08):
            K.tube((R + 0.47, y, z - 0.05), (R + 0.5, y, z - 0.05), 0.035, 10)
    else:
        K.box((R + 0.22, -0.13, z - 0.13), (R + 0.27, 0.13, z + 0.13))
    turn(K, 0)


def tray(K, az, half, ribs, z0=4.4, h=0.5, depth=0.42):
    """bracket at the lower edge where pipes and cables came down: a shelf between latticed side plates"""
    turn(K, az).mat("steelD")
    K.box((R - 0.12, -half, z0), (R + depth, half, z0 + 0.03))
    K.box((R + depth - 0.03, -half, z0 - 0.05), (R + depth, half, z0 + 0.03))
    for y in ribs:
        a, b, c, d = (R - 0.02, z0), (R + depth, z0), (R + depth, z0 + 0.12), (R - 0.02, z0 + h)
        for (r0, u0), (r1, u1) in ((a, d), (c, d), (b, c), (a, c), ((R - 0.02, z0 + 0.25), c)):
            K.beam((r0, y, u0), (r1, y, u1), 0.035, 0.012, up=(0, 1, 0))
    turn(K, 0)


def side_pq(K):
    """third of the body between legs P and Q, from a photo of July 2026"""
    K.mat("hopSeam")
    oval(K, 234.0, 13.64, [(0.98, 0.8), (0.79, 0.61)], [0.004, 0.004])  # dark stain around the cover
    manhole(K, 234.0, 13.67, 1)
    K.mat("steelD")
    column = np.arange(27) * 0.348
    clamps(K, 274.6, [z for z in 14.53 - column if not 8.95 < z < 9.3], 0.17)
    clamps(K, 271.4, 14.53 - column[:9], 0.2)
    clamps(K, 264.7, (10.93, 10.58, 10.23, 9.81, 9.48, 9.12, 8.77), 0.18)
    for az, z in ((269.5, 11.47), (266.1, 11.24)):  # two brackets that lead from one column to the next
        turn(K, az).beam((R + 0.05, -0.07, z + 0.07), (R + 0.05, 0.07, z - 0.07), 0.09)
    turn(K, 0)
    for z in (12.77, 11.38, 9.98, 8.60, 7.22, 5.85):  # arms that hold the pipe
        turn(K, 276.0).box((R, -0.15, z - 0.025), (R + 0.2, 0.15, z + 0.015))
    turn(K, 0)
    for az, z in (
        (214.4, 12.51),
        (214.4, 11.86),
        (214.4, 11.41),
        (215.3, 10.03),
        (215.3, 8.68),
        (215.4, 8.11),
    ):
        clamps(K, az, [z], 0.2)
    clamps(K, 227.8, [7.36], 0.2)
    clamps(K, 216.4, [5.51], 0.2)
    clamps(K, 218.4, [13.76], 0.18)
    grip(K, 225.2, 5.88, 0.16, 0, True)
    for az, z in ((267.4, 8.59), (271.6, 8.59), (271.0, 5.36)):
        grip(K, az, z, 0.15, 0, True)
    grip(K, 268.8, 5.12, 0.14)
    for az, z, w, h in ((264.7, 9.33, 0.19, 0.14), (274.4, 9.12, 0.2, 0.15), (268.0, 11.9, 0.1, 0.14)):
        port(K, az, z, w, h)
    K.mat("black").tube(skin(216.5, 5.27, -0.02), skin(216.5, 5.27, 0.008), 0.1, 20)
    K.mat("steelD")
    block(K, 242.3, 5.22, 0.27, 0.14, 0.012)
    K.mat("black")
    for s in (-1, 0, 1):
        block(K, 242.3 + s * 1.05, 5.22, 0.05, 0.08, 0.016)
    nozzle(K, 214.6, 13.78, 0.035)
    # pipe from the top of the dome to the lower edge, with its loop for movement
    K.mat("grey")
    pipe_on_body(
        K,
        [(278.6, 14.95), (278.4, 13.88), (293.5, 13.88), (293.5, 13.13), (276.4, 13.13), (276.4, 4.42)],
        0.042,
        0.17,
    )
    for az, z in ((290.5, 13.88), (281.0, 13.13), (291.0, 13.13)):
        K.tube(skin(az - 0.7, z, 0.17), skin(az + 0.7, z, 0.17), 0.055, 10)
    for z in (10.15, 6.75):
        K.tube(skin(276.4, z - 0.05, 0.17), skin(276.4, z + 0.05, 0.17), 0.053, 10)
    # two sensor frames and the thin pipe that runs past them from the tank above
    sensor_frame(K, 254.4, 14.32, False)
    sensor_frame(K, 254.4, 13.32, True)
    K.mat("steelD")
    for az, z in ((248.3, 14.8), (259.9, 14.8), (248.3, 14.18), (259.9, 14.18), (248.2, 13.28)):
        block(K, az, z, 0.2, 0.09, 0.1)
    K.mat("hopWeld")
    pipe_on_body(K, [(254.6, 13.1), (254.6, 12.93), (248.5, 12.93), (248.5, 14.9)], 0.016, 0.1)
    pipe_on_body(K, [(255.0, 14.1), (255.0, 13.9), (260, 13.9), (260, 14.9)], 0.016, 0.1)
    ends = [polar(4.33, a, 15.62) for a in (248.5, 260)]
    K.pipe(
        [
            skin(248.5, 14.9, 0.1),
            ends[0],
            polar(4.12, 249, 15.85),
            polar(4.12, 259.5, 15.85),
            ends[1],
            skin(260, 14.9, 0.1),
        ],
        0.016,
        8,
        4,
    )
    tray(K, 275.1, 0.54, (-0.5, 0.0, 0.5))
    K.mat("hopLeg").pipe([skin(273.2, 5.1, -0.1), skin(273.2, 5.1, 0.2), skin(273.2, 4.4, 0.2)], 0.1, 14, 2)
    K.mat("white")
    for y in (0.08, 0.38):
        K.lathe(
            skin(275.1, 4.42, 0.25, y), skin(275.1, 4.5, 0.25, y), [(0, 0.06), (0.5, 0.05), (1, 0.01)], 12
        )

    # patch beside the pipe, and the sheet that ripples over its stiffeners from there to leg Q
    K.mat("hopSkin")
    block(K, 280.35, 8.92, 0.32, 2.25, 0.012)
    az = np.linspace(283, 314.5, 9)
    for z in (12.49, 11.76, 11.22, 10.79, 10.06, 9.44, 8.56, 7.87, 7.09, 6.48, 5.86, 5.40):
        rows = [[skin(a, z + dz, up) for a in az] for dz, up in ((-0.05, 0), (0, 0.022), (0.03, 0))]
        sheet(K, rows, [0.62] * 27)


def side_qt(K):
    """third between legs Q and T, from a photo of March 2025"""
    manhole(K, 9.6, 11.32, -1)
    K.mat("steelD")
    clamps(K, 32.6, [z for z in 11.01 - np.arange(12) * 0.4985 if not 9.1 < z < 9.4], 0.19)
    clamps(K, 57.2, (11.2, 9.45, 7.99), 0.22)
    clamps(K, 72.5, (9.48, 8.9, 8.26), 0.14)
    for z in (9.22, 8.03, 6.78):
        turn(K, 34.8).box((R, -0.13, z - 0.04), (R + 0.2, 0.13, z + 0.04))
    turn(K, 0)
    for az, z in ((50.9, 12.2), (42.2, 7.2), (50.1, 7.2)):
        grip(K, az, z, 0.18, 0, True)
    for az, z in (
        (42.5, 14.4),
        (42.5, 12.97),
        (47.4, 14.79),
        (59.3, 14.78),
        (47.4, 14.33),
        (59.3, 14.24),
        (47.1, 13.29),
    ):
        block(K, az, z, 0.18, 0.13, 0.09)
    block(K, 29.1, 11.38, 0.17, 0.24, 0.05)
    port(K, 32.6, 9.25, 0.17, 0.16)
    for az, z, r in ((36.2, 12.0, 0.07), (24.2, 10.8, 0.06), (28.1, 10.8, 0.06), (57.1, 6.95, 0.075)):
        nozzle(K, az, z, r)
    sensor_frame(K, 53.3, 14.4, False)
    sensor_frame(K, 53.3, 13.4, True)
    K.mat("steelD").lathe(
        skin(34.7, 11.32, 0.15),
        skin(34.7, 11.62, 0.15),
        [(0, 0.045), (0.2, 0.09), (0.7, 0.09), (1, 0.05)],
        12,
    )
    K.tube(skin(34.7, 11.52, -0.02), skin(34.7, 11.52, 0.15), 0.06, 10)
    K.mat("hopWeld")
    pipe_on_body(
        K, [(34.7, 11.35), (34.7, 10.72), (52, 10.72), (52, 10.0), (35.3, 9.93), (35.3, 5.0)], 0.036, 0.15
    )
    for az, z in ((49.3, 10.72), (39.2, 9.95)):
        K.tube(skin(az - 0.8, z, 0.15), skin(az + 0.8, z, 0.15), 0.05, 10)
    for az in (30.65, 36.5):  # openings through the body: daylight shows in them from the other side
        port(K, az, 5.03, 0.34, 0.18)
    tray(K, 33.5, 0.61, (-0.6, 0.0, 0.6), 4.33, 0.55)
    K.mat("hopLeg").pipe([skin(31.8, 5.0, -0.1), skin(31.8, 5.0, 0.14), skin(31.8, 4.36, 0.14)], 0.06, 12, 2)
    K.lathe(
        skin(35.4, 4.33, 0.15),
        skin(35.4, 5.02, 0.15),
        [(0, 0.06), (0.3, 0.06), (0.32, 0.085), (0.65, 0.085), (0.7, 0.07), (1, 0.036)],
        14,
    )
    K.mat("dark")
    oval(K, 10.4, 4.42, [(0.075, 0.2), (0.01, 0.02)], [0.008, 0.01])  # dark stain or patch
    K.mat("steelD")
    for az in (355.5, 52.3):
        grip(K, az, 4.45, 0.12)


def side_tp(K):
    """third between legs T and P, nearly bare, from a photo of November 2024; and the wall beside leg Q"""
    K.mat("black")
    for k in range(11):
        az = 90.8 + 11.65 * k
        K.tube(skin(az, 9.2, -0.01), skin(az, 9.2, 0.006), 0.022, 8)
    for az in (137, 160.7, 180.7):  # short slots under the shoulder
        for z in (14.72, 14.3) if az != 160.7 else (14.72, 13.9):
            block(K, az, z, 0.02, 0.12, 0.006)
    K.mat("steelD")
    for dz in (-0.05, 0.05):
        grip(K, 163.7, 4.42 + dz, 0.12)
    clamps(K, 313, (11.2, 10.55, 7.22, 6.7, 6.1), 0.12)
    block(K, 317.4, 6.02, 0.22, 0.1, 0.07)
    port(K, 317.4, 6.22, 0.24, 0.17)
    K.mat("hopSkin")
    turn(K, 310.7).box((R - 0.02, -0.33, 5.95), (R + 0.004, 0.33, 7.3))  # patch with weld studs
    K.mat("hopWeld")
    for row, z in enumerate((6.95, 6.8, 6.65, 6.5, 6.36, 6.22)):
        for y in np.linspace(-0.24, 0.24, (3, 4, 3, 6, 3, 4)[row]):
            K.tube((R, y, z), (R + 0.03, y, z), 0.018, 6)
    turn(K, 0)


# Old cable brackets on the dome (azimuth, distance from the axis): two columns, then single ones
BRACKETS = [(271.1, 4.4), (270.9, 4.26), (270.1, 4.06), (270, 3.78), (270.1, 3.54), (269.9, 3.25), (270, 3.0)]
BRACKETS += [(266.7, 2.72), (264.7, 2.41), (262, 2.15), (257.8, 1.83), (248, 1.62), (229.4, 1.15)]
BRACKETS += [(275.7, 4.47), (274.8, 4.27), (274.9, 3.93), (274.3, 3.55), (273.8, 3.12), (273.7, 2.69)]
BRACKETS += [(272.2, 2.23), (268.1, 2.02), (258.4, 2.59), (262.3, 2.78), (259.1, 2.97), (249.2, 2.44)]
BRACKETS += [(212.3, 2.57), (220, 2.58), (211, 3.0), (189.5, 3.45), (210.3, 3.49), (205, 3.97), (187.2, 2.4)]
BRACKETS += [(196.4, 1.39), (207.2, 1.14), (170.2, 1.07), (148.8, 0.49), (85.6, 0.44), (76.2, 1.33)]
BRACKETS += [(65.4, 1.22), (27, 1.32), (25.6, 1.87), (102, 0.83), (122.4, 2.63), (244.4, 0.45), (285.5, 1.38)]
BRACKETS += [(287.2, 1.86), (308, 2.0), (287.2, 4.3), (308.6, 4.29), (339.1, 4.16), (286.7, 3.67)]
BRACKETS += [(288.9, 2.95), (233.4, 4.33)]


def dome_parts(K):
    # white tanks: centres of the two end caps, lower one first
    # and where the feet stand (azimuth, distance from the axis) at the lower and at the upper end
    tanks = [
        (
            (-1.15, -4.06, 16.05),
            (-0.94, -3.44, 16.70),
            ((247.5, 4.28), (261, 4.28)),
            ((245.6, 3.22), (263.3, 3.25)),
        ),
        (
            (2.75, -1.98, 16.83),
            (2.14, -1.59, 17.36),
            ((314.8, 3.51), (333.0, 3.51)),
            ((314, 2.26), (333, 2.26)),
        ),
        (
            (3.39, -0.42, 16.83),
            (2.77, -0.28, 17.38),
            ((346.9, 3.52), (359.6, 3.52)),
            ((344.3, 2.27), (4, 2.27)),
        ),
        ((2.53, 3.36, 16.07), (2.10, 2.79, 16.75), ((46.2, 4.28), (60, 4.28)), ((44.5, 3.22), (61.5, 3.22))),
    ]
    for low, high, *feet in tanks:
        low, high = V(*low), V(*high)
        d = unit(high - low)
        K.mat("white").tank(low - d * 0.28, high + d * 0.28, 0.29, 0.95, 22)
        K.mat("steelD")
        for end, s, pair in ((low - d * 0.28, -1, feet[0]), (high + d * 0.28, 1, feet[1])):
            K.tube(end - d * s * 0.02, end + d * s * 0.1, 0.05, 10)
            tops = []
            for a, r in pair:
                foot = polar(r, a, dome(r))
                tops.append(foot + V(0, 0, 0.12))
                K.beam(foot - V(0, 0, 0.03), tops[-1], 0.14, 0.04, up=polar(1, a + 90))
                K.beam(end + d * s * 0.07, tops[-1], 0.035)
            K.beam(*tops, 0.04)
    K.beam(polar(3.2, 254, dome(3.2) + 0.12), polar(2.67, 254, dome(2.67)), 0.035)
    # ladder of ten separate steps
    low, high = (V(-2.52, -3.28, 0), V(-2.17, -3.48, 0)), (V(-1.08, -1.19, 0), V(-0.72, -1.38, 0))
    for i in range(10):
        ends = [a + (b - a) * i / 9 for a, b in zip(low, high)]
        out = unit(ends[0] + ends[1]) * 0.12
        for p in ends:
            foot = [q + V(0, 0, dome(math.hypot(q[0], q[1])) - 0.01) for q in (p, p + out)]
            top = p + V(0, 0, dome(math.hypot(p[0], p[1])) + 0.13)
            K.beam(foot[0], top, 0.03, 0.05)
            K.beam(foot[1], top, 0.03, 0.02)
        a, b = (p + V(0, 0, dome(math.hypot(p[0], p[1])) + 0.13) for p in ends)
        K.beam(a, b, 0.04)
    for a, r in BRACKETS:
        K.beam(polar(r, a, dome(r) - 0.02), polar(r, a, dome(r) + 0.02), 0.13, 0.1, up=polar(1, a + 90))
        K.beam(polar(r, a, dome(r)), polar(r, a, dome(r) + 0.1), 0.11, 0.025, up=polar(1, a + 90))
    for a in (8.5, 29, 143, 163, 184, 286):  # pairs of studs
        for s in (-1.2, 1.2):
            K.tube(polar(4.3, a + s, 15.35), polar(4.36, a + s, 15.44), 0.03, 8, 0.012)
    dome_pipes(K)


def dome_pipes(K):
    # outlet with a reducer and a square bend; the pipe crosses the dome and ends open
    K.mat("grey")
    base = V(0.14, -0.61, 17.75)
    K.lathe(
        base,
        base + V(0, 0, 0.36),
        [(0, 0.075), (0.45, 0.075), (0.45, 0.09), (0.55, 0.09), (0.55, 0.075), (1, 0.045)],
        14,
    )
    K.pipe(
        [
            base + V(0, 0, 0.3),
            (0.16, -0.72, 18.12),
            (0.28, -2.15, 17.45),
            (1.50, -1.93, 17.29),
            (1.65, -2.78, 16.77),
            (0.44, -3.11, 16.86),
            (0.52, -4.10, 15.86),
            (0.67, -4.45, 15.2),
            skin(278.6, 14.9, 0.17),
        ],
        0.043,
        12,
        2.5,
    )
    for a, r in ((277.5, 2.0), (321, 2.4), (300, 3.15), (278, 3.6)):
        K.beam(polar(r, a, dome(r)), polar(r, a, dome(r) + 0.14), 0.12, 0.03)
    for a in (359.7, 337.8):  # oval pads
        p = polar(1.8, a, dome(1.8))
        up = unit(polar(0.3, a, 1.0))
        K.tube(p - up * 0.02, p + up * 0.03, 0.16, 20)
    # gooseneck vent on the other side of the top, held by two struts
    foot, tip = polar(0.8, 135, 17.7), polar(1.25, 135, 18.12)
    K.pipe(
        [foot, foot + V(0, 0, 0.8), (foot + tip) / 2 + V(0, 0, 0.62), tip + V(0, 0, 0.2), tip], 0.065, 14, 3
    )
    K.tube(tip - V(0, 0, 0.03), tip + V(0, 0, 0.03), 0.11, 14)
    for a in (127, 142):
        K.beam(tip, polar(1.54, a, dome(1.54)), 0.035)


# Ends of the white lines between the parking bays, from the aerial photo of 7 December 2026
BAYS = [((x - 2.6, y + 5.6), (x, y)) for x, y in ((-36.4, 231.5), (-39.2, 230.3), (-41.9, 228.9))]
BAYS += [((x - 2.6, y + 5.6), (x, y)) for x, y in ((-44.7, 227.7), (-47.4, 226.2), (-50.1, 224.6))]
BAYS += [((-36.4 + 1.42 * i, 231.5 - 1.55 * i), (-30.8 + 1.42 * i, 236.4 - 1.68 * i)) for i in range(9)]
BAYS += [((-42.2 + 1.62 * i, 221.0 - 2.7 * i), (-36.9 + 1.62 * i, 224.2 - 2.7 * i)) for i in range(7)]
BAYS += [((x - 4.7, y - 2.75), (x, y)) for x, y in ((-46.8, 199.6), (-45.2, 196.9), (-43.7, 194.2))]
BAYS += [((-29.8, 200.3), (-24.6, 203.4)), ((-17.1, 205.3), (-13.1, 207.6)), ((-15.8, 202.6), (-11.4, 205.1))]
BAYS += [((-15.8, 202.6), (-13.6, 196.5)), ((-26.6, 195.0), (-21.4, 198.1)), ((-21.4, 198.1), (-19.2, 194.6))]
BAYS += [((-19.3, 200.3), (-16.3, 195.6))]
# Area by the road that is kept clear with yellow hatching: new, lighter concrete
CLEAR = [meet((-43.9, 177.3), (-51.8, 156.4)), meet((-35.9, 182.8), (-28.2, 165.6)), (-35.9, 182.8)]
CLEAR += [(-37.6, 186.4), (-38.4, 187.5), (-40.1, 187.6), (-45.9, 185.5), (-46.4, 185.0), (-43.9, 177.3)]


# Posts along the shoulder and the flats, about 1 m high
POSTS = [
    (11.2, 202.1),
    (3.1, 200.6),
    (6.9, 189.5),
    (0.7, 188.2),
    (-62.0, 180.0),
    (-66.9, 180.6),
    (-74.0, 173.0),
    (-85.8, 168.8),
    (-93.4, 165.4),
    (-99.4, 162.6),
]


def stripe(K, p, q, w, z=0.014):
    """painted line on the slab"""
    p, q = V(*p, z), V(*q, z)
    d = unit(q - p)
    n = V(-d[1], d[0], 0) * w / 2
    K.add([p - n, q - n, q + n, p + n], [(0, 1, 2, 3)])


def crossings(poly, p, d):
    """pieces of the line p + t d inside a polygon"""
    ts = []
    for a, b in zip(poly, poly[1:] + poly[:1]):
        e = (b[0] - a[0], b[1] - a[1])
        c = d[0] * e[1] - d[1] * e[0]
        if abs(c) > 1e-9:
            w = (a[0] - p[0], a[1] - p[1])
            if 0 <= (w[0] * d[1] - w[1] * d[0]) / c < 1:
                ts.append((w[0] * e[1] - w[1] * e[0]) / c)
    ts.sort()
    return [
        ((p[0] + d[0] * s, p[1] + d[1] * s), (p[0] + d[0] * t, p[1] + d[1] * t))
        for s, t in zip(ts[::2], ts[1::2])
    ]


def lot(K):
    """Paint, trailers and small things on the lot, as on 7 December 2026 without its cars and lifts"""
    K.frame((0, 0, GROUND)).mat("white")
    for p, q in BAYS:
        stripe(K, p, q, 0.14)
    K.mat("hopSlab").add([V(*p, 0.007) for p in CLEAR], [tuple(range(len(CLEAR)))])
    K.mat("hopPaint")
    for p, q in zip(CLEAR[:7], CLEAR[1:7]):
        stripe(K, p, q, 0.14)
    d = (math.cos(math.radians(60.3)), math.sin(math.radians(60.3)))
    for i in range(-60, 60):
        for p, q in crossings(CLEAR, (-40 + 0.87 * i * d[1], 175 - 0.87 * i * d[0]), d):
            stripe(K, p, q, 0.11)
    trailer(K, (-59.65, 214.8), 30.3, 10.5, 2.65, 2.9, "white", "white")
    trailer(K, (-58.4, 220.5), 30.5, 10.6, 2.65, 2.9, "dark", "black")
    cabin(K)
    # charging posts with their cable, and two cabinets at the end of the kerb
    for x, y in ((-52.6, 191.9), (-49.4, 187.3)):
        K.mat("dark").box((x - 0.12, y - 0.1, 0), (x + 0.12, y + 0.1, 1.25))
        ring = [
            (x + 0.45 * math.cos(a), y - 0.5 + 0.4 * math.sin(a), 0.03) for a in np.linspace(1.6, 7.6, 12)
        ]
        K.mat("black").pipe([(x, y - 0.1, 0.9), (x, y - 0.25, 0.3), *ring], 0.025, 5, 2)
    K.frame((-47.35, 185.35, GROUND), 21).mat("grey")
    for x in (-0.5, 0.5):
        K.box((x - 0.44, -0.2, 0.1), (x + 0.44, 0.2, 1.45))
        K.box((x - 0.36, -0.22, 0.2), (x + 0.36, -0.2, 1.35))
    K.frame()
    gravel(K)
    cable_yard(K)
    bushes(K)


def trailer(K, at, deg, length, w, h, side, trim):
    """Box trailer on three axles, with two roof units, two doors at its east end and a step"""
    K.frame((*at, GROUND), deg)
    x0, x1, y0, y1 = -length / 2, length / 2, -w / 2, w / 2
    K.mat(side).box((x0, y0, 0.45), (x1, y1, h - 0.05))
    K.mat("hopRoof").box((x0 + 0.04, y0 + 0.04, h - 0.05), (x1 - 0.04, y1 - 0.04, h))
    K.mat(trim)
    for y in (y0, y1):
        K.beam((x0, y, h - 0.06), (x1, y, h - 0.06), 0.07, 0.12)
        K.beam((x0, y, 0.45), (x1, y, 0.45), 0.06, 0.12)
    K.mat("white")
    for x in (-1.7, 3.85):
        K.box((x - 0.45, -0.38, h), (x + 0.45, 0.38, h + 0.28))
    for x in (-1.9, -0.8, 0.3):
        K.mat("dark").box((x - 0.5, y0 - 0.02, 0.3), (x + 0.5, y0 + 0.1, 0.98))
        K.mat("black").tube((x, y0 - 0.03, 0.38), (x, y0 + 0.22, 0.38), 0.38, 18)
        K.mat("grey").tube((x, y0 - 0.05, 0.38), (x, y0 + 0.02, 0.38), 0.2, 12)
    K.mat("grey" if side == "white" else "steelD").box((2.35, y0 - 0.02, 0.6), (3.2, y0 + 0.02, 2.55))
    K.mat("black").box((3.4, y0 - 0.02, 0.6), (4.1, y0 + 0.02, 2.55))
    K.mat("yellow" if side == "white" else "rust").box((3.0, y0 - 0.85, 0.0), (4.1, y0 - 0.05, 0.28))
    K.box((3.0, y0 - 0.4, 0.28), (4.1, y0 - 0.05, 0.52))
    K.mat("steelD")  # drawbar at the west end
    for y in (-0.7, 0.7):
        K.beam((x0, y, 0.45), (x0 - 1.1, 0, 0.45), 0.1)
    K.tube((x0 - 0.9, 0, 0), (x0 - 0.9, 0, 0.8), 0.05, 8)
    K.frame()


def cabin(K):
    """Small black cargo trailer beside the parapet"""
    K.frame((-54.9, 227.4, GROUND), 25.5)
    K.mat("black").box((-1.9, -0.98, 0.35), (1.9, 0.98, 2.15))
    K.mat("hopRoof").box((-1.92, -1.0, 2.15), (1.92, 1.0, 2.2))
    K.mat("steelD")
    for x in (0.95, 1.75):
        K.beam((x, -1.0, 0.45), (x, -1.0, 2.05), 0.05)
    K.mat("dark").tube((-0.2, -1.12, 0.33), (-0.2, 1.12, 0.33), 0.33, 16)
    K.frame()


def gravel(K):
    """Overflow parking between the lot and the road; the frayed outer edge is a guess"""
    rng = np.random.default_rng(5)
    edge = [V(*p, -0.075) for p in LOT_GRAVEL]
    points = edge[:6]
    for a, b in zip(edge[5:11], edge[6:12]):
        side = V(b[1] - a[1], a[0] - b[0], 0) / np.linalg.norm(b - a)
        points += [a + (b - a) * t + side * rng.uniform(-0.7, 0.7) for t in (0.25, 0.5, 0.75)] + [b]
    points.append(edge[12])
    K.mat("hopGravel").add(points, [tuple(range(len(points)))])
    K.mat("tan")
    for x, y in POSTS:
        K.tube((x, y, -1.4), (x, y, 0.75), 0.07, 8)


def land():
    """points of the terrain that ground.py builds, in the model frame"""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data = np.load(root + "/work/sat/terrain.npz")
    points = np.cumsum(data["verts"], 0) * (0.1, 0.1, 0.01)
    points[:, :2] = points[:, :2] @ data["rotation"].T
    return points[np.hypot(points[:, 0] + 45, points[:, 1] - 205) < 90]


def cable_yard(K):
    """Cable drums and covered shafts on the bare ground between the lot and the road"""
    near = land()

    def level(x, y):
        return float(near[np.argmin(np.hypot(near[:, 0] - x, near[:, 1] - y)), 2])

    axis = V(-0.16, 0.987, 0)
    for x, y in ((-55.8, 174.7), (-52.65, 175.3), (-53.2, 177.4)):
        c = V(x, y, level(x, y) + 1.0)
        for s in (-1, 1):
            K.mat("tan").tube(c + axis * s * 0.5, c + axis * s * 0.58, 1.02, 28)
            K.mat("steelD").tube(c + axis * s * 0.57, c + axis * s * 0.61, 0.14, 12)
        K.mat("black").tube(c - axis * 0.5, c + axis * 0.5, 0.62, 24)
    for pad, cover in (
        ([(-49.3, 175.3), (-48.5, 172.7), (-46.0, 174.3), (-46.5, 176.2)], (-47.5, 174.5)),
        ([(-50.6, 171.3), (-49.5, 169.5), (-47.6, 170.8), (-48.7, 172.1)], (-48.7, 170.7)),
        ([(-47.7, 179.2), (-46.5, 176.3), (-45.4, 176.6), (-46.6, 179.4)], None),
    ):
        z = max(level(*p) for p in pad)
        K.mat("concL").prism(pad, z - 0.6, z + 0.1)
        if cover:
            K.mat("rust").tube((*cover, z + 0.1), (*cover, z + 0.17), 0.55, 20)


def distance(line, points):
    """distance of points to a closed polyline"""
    a, b = np.array(line), np.roll(np.array(line), -1, 0)
    e, w = b - a, points[:, None] - a
    t = np.clip((w * e).sum(-1) / (e * e).sum(-1), 0, 1)
    return np.linalg.norm(w - t[..., None] * e, axis=-1).min(1)


def inside(poly, points):
    a, b = np.array(poly), np.roll(np.array(poly), -1, 0)
    x, y = points[:, None, 0], points[:, None, 1]
    cut = (a[:, 1] > y) != (b[:, 1] > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        at = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
    return (cut & (x < at)).sum(1) % 2 == 1


def shrub(K, x, y, z, r, h, rng):
    """Loose coastal scrub: twigs that fan out from the ground, each with leaves along its outer half"""
    tones = {"hopScrub": [], "hopScrubLight": [], "hopScrubDry": []}
    for k in range(17):
        a = 2 * math.pi * (k + rng.random()) / 17
        lean = rng.uniform(0.25, 1.25)  # from the vertical
        d = V(math.cos(a) * math.sin(lean), math.sin(a) * math.sin(lean), math.cos(lean))
        foot = V(x, y, z) + V(d[0], d[1], 0) * r * 0.2
        tip = foot + V(d[0] * r, d[1] * r, d[2] * h) * rng.uniform(0.75, 1.15)
        side = V(-math.sin(a), math.cos(a), 0)
        tone = tones["hopScrubDry" if k % 6 == 0 else "hopScrubLight" if k % 3 == 1 else "hopScrub"]
        tone += [foot - side * 0.035, foot + side * 0.035, tip]
        for t in (0.55, 0.75, 0.95):
            c = foot + (tip - foot) * (t + rng.uniform(-0.08, 0.08))
            out = unit(d + rng.normal(size=3) * 0.7)
            across = unit(np.cross(out, rng.normal(size=3))) * rng.uniform(0.07, 0.13)
            tone += [c - across, c + across, c + out * rng.uniform(0.16, 0.3)]
    for m, verts in tones.items():
        K.mat(m).add(verts, [(i, i + 1, i + 2) for i in range(0, len(verts), 3)])


def bushes(K):
    """Scrub on the banks of the two ponds: where it grows is measured, each single bush is a guess"""
    rng = np.random.default_rng(8)
    p = rng.uniform((-98, 178), (12, 264), (7000, 2))
    pond = np.min([distance(q, p) for q in LOT_PONDS], 0)
    wet = np.any([inside(q, p) for q in LOT_PONDS], 0)
    slab, paved = distance(LOT, p), inside(LOT, p)
    keep = ~wet & ~paved & ~inside(LOT_GRAVEL, p) & (slab > 0.7) & (pond > 0.2)
    keep &= rng.random(len(p)) < np.maximum(
        np.exp(-((pond / 3.0) ** 4)), (pond < 14) * np.exp(-((slab / 5.5) ** 4))
    )
    p = p[keep]
    # none along the road
    p = p[(p[:, 1] > 184) | (p[:, 0] < -48)]
    near = land()
    for x, y in p:
        z = near[np.argmin(np.hypot(near[:, 0] - x, near[:, 1] - y)), 2]
        shrub(K, x, y, z - 0.1, 0.5 + 0.6 * rng.random(), rng.uniform(0.5, 1.3), rng)


def build():
    K = Kit("GRP_hopper")
    turn(K, 0)
    body(K)
    underside(K)
    for a in LEGS:
        leg(K, a)
    side_pq(K)
    side_qt(K)
    side_tp(K)
    dome_parts(K)
    lot(K)
    K.frame()
    return K.done()
