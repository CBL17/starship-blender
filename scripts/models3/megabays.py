"""Megabay 1 and Megabay 2: two towers of the same design whose doors face the yard between them.

Plan: OpenStreetMap. Heights, door, window band and girts: RGV Aerial Photography, 25 September and 27
October 2026. Local frame of each: x' along the door front, y' into the building, z' = 0 at the ground.
Heights came out as 95.8 and 97.7 m; both use the mean. Guesses: the far sides repeat the ones in the
pictures, and Megabay 2's door is drawn closed."""

import numpy as np

from kit import COL, Kit
from production_plan import COLOURS, GROUND, yaw

COL.update(COLOURS)
WIDTH, DEPTH, TOP = 53.6, 38.0, 96.7
DOOR = (19.5, 34.1)
DOOR_TOP = 72.0
WINDOW = (88.7, 93.4)
GIRTS = [75.2 - 9.25 * i for i in range(8)]  # heights of the outside trusses
REACH = 4.0  # how far they stand out
# seen from the yard: left and right end of the door front
BAYS = {
    "megabay1": ((-2237.6, -2308.0), (-2288.0, -2290.4)),
    "megabay2": ((-2325.4, -2272.1), (-2307.4, -2221.5)),
}
ANNEX_DEPTH, ANNEX_TOP = 15.9, 11.5  # engine shop on the south side of Megabay 1


def walls(K):
    t = 0.4
    for z0, z1 in ((0, WINDOW[0]), (WINDOW[1], TOP)):
        K.mat("bay")
        if z0 == 0:
            K.box((0, 0, 0), (DOOR[0], t, z1))
            K.box((DOOR[1], 0, 0), (WIDTH, t, z1))
            K.box((DOOR[0], 0, DOOR_TOP), (DOOR[1], t, z1))
        else:
            K.box((0, 0, z0), (WIDTH, t, z1))
        K.box((0, DEPTH - t, z0), (WIDTH, DEPTH, z1))
        K.box((0, t, z0), (t, DEPTH - t, z1))
        K.box((WIDTH - t, t, z0), (WIDTH, DEPTH - t, z1))
    z0, z1 = WINDOW
    K.mat("window").box((0.25, 0.25, z0), (WIDTH - 0.25, DEPTH - 0.25, z1))
    K.mat("steelD")
    for x in np.linspace(0.15, WIDTH - 0.15, 19):
        for y in (0.15, DEPTH - 0.15):
            K.beam((x, y, z0), (x, y, z1), 0.22)
    for y in np.linspace(0.15, DEPTH - 0.15, 14)[1:-1]:
        for x in (0.15, WIDTH - 0.15):
            K.beam((x, y, z0), (x, y, z1), 0.22)


def door(K):
    x0, x1 = DOOR
    K.mat("frame")
    K.box((x0 - 0.5, -0.5, 0), (x0, 1.8, DOOR_TOP + 0.5))
    K.box((x1, -0.5, 0), (x1 + 0.5, 1.8, DOOR_TOP + 0.5))
    K.box((x0, -0.5, DOOR_TOP), (x1, 1.8, DOOR_TOP + 0.5))
    K.mat("bayDoor").box((x0, 1.4, 0), (x1, 1.8, DOOR_TOP))
    K.mat("girt")
    for z in np.arange(3, DOOR_TOP, 3):
        K.box((x0, 1.32, z), (x1, 1.4, z + 0.16))


def girt(K, a, b, z, n):
    """Flat truss that stands out from the wall a->b (outside on the right), n triangles."""
    a, b = np.array([*a, z]), np.array([*b, z])
    d = (b - a) / np.linalg.norm(b - a)
    out = np.array([d[1], -d[0], 0]) * REACH
    K.beam(a + out, b + out, 0.42)
    for i in range(n):
        p, q = a + (b - a) * i / n, a + (b - a) * (i + 1) / n
        apex = (p + q) / 2 + out
        K.beam(p, apex, 0.32)
        K.beam(apex, q, 0.32)
    return a + out, b + out


def girts(K):
    K.mat("girt")
    corners = [(0, 0), (WIDTH, 0), (WIDTH, DEPTH), (0, DEPTH)]
    for z in GIRTS:
        ends = []
        for i, n in enumerate((8, 6, 8, 6)):
            a, b = corners[i], corners[(i + 1) % 4]
            if i == 0 and z < DOOR_TOP:  # broken by the door
                p = girt(K, a, (DOOR[0] - 0.8, 0), z, 3)
                q = girt(K, (DOOR[1] + 0.8, 0), b, z, 3)
                ends.append((p[0], q[1]))
                for e in (p[1], q[0]):
                    K.beam(e, (e[0], 0, z), 0.32)
            else:
                ends.append(girt(K, a, b, z, n))
        for (_, p), (q, _), c in zip(ends, ends[1:] + ends[:1], corners[1:] + corners[:1]):
            K.beam(p, q, 0.42)
            K.beam((*c, z), (p + q) / 2, 0.32)


def fittings(K):
    """Ribs of the cladding, vents, louvres, small doors and downpipes."""
    K.mat("steelD")
    for x in np.arange(1.1, WIDTH, 2.2):
        faces = [(DEPTH, 0.04)] if DOOR[0] - 1 < x < DOOR[1] + 1 else [(-0.04, 0.04), (DEPTH, 0.04)]
        for y, w in faces:
            K.box((x, y, 0), (x + 0.06, y + w, WINDOW[0]))
    for y in np.arange(1.1, DEPTH, 2.2):
        for x in (-0.04, WIDTH):
            K.box((x, y, 0), (x + 0.04, y + 0.06, WINDOW[0]))
    K.mat("black")
    for i in range(4):  # row of vents under the windows
        K.box((23.4 + 2.0 * i, -0.08, 84.2), (24.6 + 2.0 * i, 0, 85.4))
    for x0 in (13.0, 37.0):
        K.box((x0, -0.1, 5.2), (x0 + 2.8, 0, 6.5))
    for x0 in (6, 45):
        K.box((x0, -0.1, 0.1), (x0 + 1.1, 0, 2.3))
    for x in (0.3, WIDTH - 0.5):
        K.box((x, DEPTH, 0.3), (x + 0.2, DEPTH + 0.2, TOP))
    K.mat("steelD")
    K.box((-0.35, -0.45, TOP), (WIDTH + 0.35, -0.3, TOP + 0.4))
    K.box((-0.35, DEPTH + 0.3, TOP), (WIDTH + 0.35, DEPTH + 0.45, TOP + 0.4))


def shed(K, x0, x1, y0, y1, height):
    K.mat("clad").box((x0, y0, 0), (x1, y1, height))
    K.mat("steelD").box((x0 - 0.2, y0 - 0.2, height), (x1 + 0.2, y1 + 0.2, height + 0.25))


def roof(K):
    K.mat("bayRoof").box((-0.3, -0.3, TOP), (WIDTH + 0.3, DEPTH + 0.3, TOP + 0.35))
    K.mat("steelD")
    for y in (DEPTH / 3, 2 * DEPTH / 3):
        K.box((0, y - 0.12, TOP + 0.35), (WIDTH, y + 0.12, TOP + 0.45))
    walk = [
        (5, 4, TOP + 0.35),
        (5, 13, TOP + 0.35),
        (18, 13, TOP + 0.35),
        (18, 4, TOP + 0.35),
        (5, 4, TOP + 0.35),
    ]
    K.mat("steel").rail(walk, post=3, mid=1)
    K.box((1.5, DEPTH - 5.5, TOP + 0.35), (5.5, DEPTH - 2.5, TOP + 2.2))


def annex(K):
    y0, y1 = DEPTH, DEPTH + ANNEX_DEPTH
    K.mat("bay").box((0, y0, 0), (WIDTH, y1, ANNEX_TOP))
    K.mat("annexRoof").box((0.4, y0, ANNEX_TOP), (WIDTH - 0.4, y1 - 0.4, ANNEX_TOP + 0.3))
    K.mat("white").box((25, y1, 0), (30, y1 + 0.08, 6))


def build():
    K = Kit("GRP_megabays")
    for name, (left, right) in BAYS.items():
        K.frame((*left, GROUND), yaw(left, right))
        walls(K)
        door(K)
        girts(K)
        roof(K)
        fittings(K)
        if name == "megabay1":
            annex(K)
            shed(K, WIDTH + 4.5, WIDTH + 15, 1, 28, 5.0)
        else:
            shed(K, -6.5, 0, 15, 33, 4.0)
    return K.done()
