"""Megabay 1 and Megabay 2: two towers of the same design whose doors face the yard between them.

Plan: OpenStreetMap. Heights, door, window band and girts: RGV Aerial Photography, 25 September and 27
October 2026. Local frame of each: x' along the door front, y' into the building, z' = 0 at the ground.
Heights came out as 95.8 and 97.7 m; both use the mean. Columns, window band, braces of the girts, roof
boxes and vents: an aerial photo from the east-north-east (see gigabay.py), good to about 1 m. Guesses: the
far sides repeat the ones in the pictures, and both doors are drawn closed (Megabay 1's was partly up)."""

import numpy as np

from kit import COL, Kit
from production_plan import COLOURS, GROUND, yaw

COL.update(COLOURS)
WIDTH, DEPTH, TOP = 53.6, 38.0, 96.7
DOOR = (19.5, 34.1)
DOOR_TOP = 72.0
WINDOW = (87.8, 93.5)
GIRTS = [80.0 - 9.2 * i for i in range(9)]  # heights of the outside trusses
REACH = 4.0  # how far they stand out
BRACE = 5.7  # height of the struts that prop them from below
FRONT = (0, 9.9, DOOR[0], 26.8, DOOR[1], 43.7, WIDTH)  # column lines, x'
SIDE = tuple(DEPTH * i / 4 for i in range(5))  # y'
# seen from the yard: left and right end of the door front
BAYS = {
    "megabay1": ((-2237.6, -2308.0), (-2288.0, -2290.4)),
    "megabay2": ((-2325.4, -2272.1), (-2307.4, -2221.5)),
}
ANNEX_DEPTH, ANNEX_TOP = 15.9, 11.5  # engine shop on the south side of Megabay 1
# wall that a lower building stands against (0 = front, then counter-clockwise) and that building's height:
# the engine shop at Megabay 1, the Starfactory at Megabay 2
COVERED = {"megabay1": (2, ANNEX_TOP), "megabay2": (1, 14.7)}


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
    middle = (z0 + z1) / 2
    for lines, across in ((FRONT, False), (SIDE, True)):
        end = lines[-1]
        for other in (0.12, (WIDTH if across else DEPTH) - 0.12):

            def at(u, z):
                u = min(max(u, 0.15), end - 0.15)
                return (other, u, z) if across else (u, other, z)

            K.mat("girt")
            for u in lines:
                K.beam(at(u, z0), at(u, z1), 0.34)
            K.mat("steelD")
            K.beam(at(0, middle), at(end, middle), 0.12)
            for a, b in zip(lines, lines[1:]):
                for i in range(1, 4):
                    u = a + (b - a) * i / 4
                    K.beam(at(u, z0), at(u, z1), 0.12)


def door(K):
    x0, x1 = DOOR
    K.mat("frame")
    K.box((x0 - 0.5, -0.5, 0), (x0, 3.4, DOOR_TOP + 0.5))
    K.box((x1, -0.5, 0), (x1 + 0.5, 3.4, DOOR_TOP + 0.5))
    K.box((x0, -0.5, DOOR_TOP), (x1, 3.4, DOOR_TOP + 0.5))
    K.mat("bayDoor").box((x0, 3.0, 0), (x1, 3.4, DOOR_TOP))
    K.mat("girt")
    for z in np.arange(2.6, DOOR_TOP, 2.6):
        K.box((x0, 2.92, z), (x1, 3.0, z + 0.14))


def girt(K, a, d, stops, z):
    """Flat truss that stands out from the wall. a: where the wall begins, d: its direction, with the
    outside on the right; stops: distances of the columns from a. Props run down to the wall at each."""
    d = np.array([*d, 0.0])
    out = np.array([d[1], -d[0], 0]) * REACH
    nodes = [np.array([*a, z]) + d * s for s in stops]
    K.beam(nodes[0] + out, nodes[-1] + out, 0.42)
    for p, q in zip(nodes, nodes[1:]):
        apex = (p + q) / 2 + out
        K.beam(p, apex, 0.28)
        K.beam(apex, q, 0.28)
    for p in nodes:
        foot = p - np.array([0, 0, BRACE])
        if foot[2] > 0:
            K.beam(p + out, foot, 0.24)
    for p in (nodes[0], nodes[-1]):
        K.beam(p, p + out, 0.32)
    return nodes[0] + out, nodes[-1] + out


def girts(K, name):
    K.mat("girt")
    covered, roof_height = COVERED[name]
    walls = [
        ((0, 0), (1, 0), FRONT),
        ((WIDTH, 0), (0, 1), SIDE),
        ((WIDTH, DEPTH), (-1, 0), [WIDTH - x for x in FRONT[::-1]]),
        ((0, DEPTH), (0, -1), SIDE),
    ]
    for z in GIRTS:
        ends = []
        for i, (a, d, stops) in enumerate(walls):
            if i == covered and z < roof_height:
                ends.append(None)
            elif i == 0 and z < DOOR_TOP:  # broken by the door
                gap = 0.8
                left = girt(K, a, d, (*FRONT[:2], DOOR[0] - gap), z)
                right = girt(K, a, d, (DOOR[1] + gap, *FRONT[5:]), z)
                ends.append((left[0], right[1]))
            else:
                ends.append(girt(K, a, d, stops, z))
        for one, two in zip(ends, ends[1:] + ends[:1]):
            if one and two:
                K.beam(one[1], two[0], 0.42)


def fittings(K, name):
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
    if name == "megabay1":  # vents under the windows: two pairs in front, a scattered group on the north side
        for x in (23.3, 25.0, 27.9, 29.6):
            K.box((x - 0.6, -0.08, 84.2), (x + 0.6, 0, 85.4))
    else:
        for y, z in ((14.5, 81.6), (22.5, 81.6), (25.4, 83.3), (22.2, 84.7)):
            K.box((WIDTH, y - 0.8, z - 0.7), (WIDTH + 0.08, y + 0.8, z + 0.7))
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


def roof(K, name):
    second = name == "megabay2"  # its roof is darker and carries two plant boxes
    K.mat("bayRoofD" if second else "bayRoof")
    K.box((-0.3, -0.3, TOP), (WIDTH + 0.3, DEPTH + 0.3, TOP + 0.35))
    K.mat("steelD")
    for y in (DEPTH / 3, 2 * DEPTH / 3):
        K.box((0, y - 0.12, TOP + 0.35), (WIDTH, y + 0.12, TOP + 0.45))
    for x in (1.6, 47.4) if second else ():
        x1, y0, y1, z = x + 5.0, DEPTH - 5.4, DEPTH - 1.2, TOP + 0.35
        K.mat("grey").box((x, y0, z), (x1, y1, z + 0.5))
        K.mat("dark").box((x + 0.2, y0 + 0.2, z + 0.5), (x1 - 0.2, y1 - 0.2, z + 1.9))
        K.mat("bayRoofD").box((x, y0, z + 1.9), (x1, y1, z + 2.1))
        K.mat("grey")
        for u in np.linspace(x + 0.15, x1 - 0.15, 5):
            for y in (y0 + 0.12, y1 - 0.12):
                K.beam((u, y, z + 0.5), (u, y, z + 1.9), 0.12)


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
        girts(K, name)
        roof(K, name)
        fittings(K, name)
        if name == "megabay1":
            annex(K)
            shed(K, WIDTH + 4.5, WIDTH + 15, 1, 28, 5.0)
        else:
            shed(K, -6.5, 0, 15, 33, 4.0)
    return K.done()
