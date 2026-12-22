"""Gigabay as a finished building: clad down to the ground on all sides, both tall front doors closed.

Plan: OpenStreetMap, the length trimmed to fit RGV Aerial Photography's picture of 27 October 2026, when
the lower north side was still open steel. Local frame: x' along the door front from south to north, y'
into the building (west), z' = 0 at the ground. Height 113 m is measured; the published figure is 116 m,
which fits the pictures slightly worse. Guesses: the finished lower north side with its loading doors,
the west and south faces, and the small roof fittings. The roof openings for the construction cranes are
taken as closed; the two cooling wells are part of the design. A link to the Starfactory is not drawn."""

import math

import numpy as np

from kit import COL, Kit
from production_plan import COLOURS, GROUND, yaw

COL.update(COLOURS)
SOUTH_EAST, NORTH_EAST = (-2113.7, -2425.1), (-2075.7, -2317.1)
WIDTH, DEPTH, TOP = 114.5, 131.0, 113.0
DOORS = ((21.6, 40.0), (74.4, 92.8))
DOOR_TOP = 86.5
BASE = 5.0  # white plinth
ROOF = TOP - 1.6
LOADING = ((14, 21), (42, 49), (70, 77), (98, 105))  # closed doors in the north face, y' ranges
# cooling wells in the roof: corners in the model frame
WELLS = (
    ((-2147.6, -2375.6), (-2163.3, -2371.3), (-2146.5, -2328.1), (-2132.1, -2333.4)),
    ((-2166.9, -2370.6), (-2181.5, -2365.3), (-2165.7, -2323.0), (-2151.3, -2327.1)),
)
WELL_DEPTH = 6.0


def to_local(p):
    a = math.radians(yaw(SOUTH_EAST, NORTH_EAST))
    x, y = p[0] - SOUTH_EAST[0], p[1] - SOUTH_EAST[1]
    return x * math.cos(a) + y * math.sin(a), -x * math.sin(a) + y * math.cos(a)


def shell(K):
    t = 0.6
    K.mat("clad")
    # east front in piers and a lintel
    edges = [0, *DOORS[0], *DOORS[1], WIDTH]
    for x0, x1 in zip(edges[::2], edges[1::2]):
        K.box((x0, 0, BASE), (x1, t, DOOR_TOP))
        K.mat("white").box((x0, -0.05, 0), (x1, t, BASE))
        K.mat("clad")
    K.box((0, 0, DOOR_TOP), (WIDTH, t, TOP))
    K.box((0, t, 0), (t, DEPTH - t, TOP))
    K.box((0, DEPTH - t, 0), (WIDTH, DEPTH, TOP))
    K.box((WIDTH - t, t, 0), (WIDTH, DEPTH - t, TOP))
    K.mat("white")  # plinth round the other three sides
    K.box((-0.06, 0, 0), (0, DEPTH, BASE))
    K.box((WIDTH, 0, 0), (WIDTH + 0.06, DEPTH, BASE))
    K.box((0, DEPTH, 0), (WIDTH, DEPTH + 0.06, BASE))
    K.mat("clad")
    # panel seams, and the paler joint near the top
    K.mat("cladL")
    for z in [*np.arange(14.5, 95, 9.6), 103.0]:
        w = 0.7 if z > 90 else 0.09
        for x0, x1 in zip(edges[::2], edges[1::2]) if z < DOOR_TOP else ((0, WIDTH),):
            K.box((x0, -0.04, z), (x1, 0, z + w))
        K.box((-0.04, 0, z), (0, DEPTH, z + w))
        K.box((0, DEPTH, z), (WIDTH, DEPTH + 0.04, z + w))
        K.box((WIDTH, 0, z), (WIDTH + 0.04, DEPTH, z + w))
    fittings(K)


def fittings(K):
    """Corner trims, downpipes, small doors and lamps."""
    for x in (-0.12, WIDTH - 0.18):
        for y in (-0.12, DEPTH - 0.18):
            K.mat("cladL").box((x, y, 0), (x + 0.3, y + 0.3, TOP))
    K.mat("black")
    for y in np.arange(9, DEPTH, 28):
        for x in (-0.3, WIDTH + 0.05):
            K.box((x, y, 0.3), (x + 0.25, y + 0.25, TOP - 1))
    for x0, x1 in ((8, 9.1), (46, 47.1), (66, 67.1), (100, 101.1)):
        K.mat("dark").box((x0, -0.12, 0.1), (x1, -0.04, 2.3))
        K.mat("steel").box((x0 - 0.3, -1.2, 2.6), (x1 + 0.3, -0.04, 2.7))
    for y0, y1 in LOADING:
        K.mat("steelD").box((WIDTH, y0 - 0.3, 0), (WIDTH + 0.12, y1 + 0.3, 8.3))
        K.mat("grey").box((WIDTH, y0, 0.05), (WIDTH + 0.18, y1, 8.0))
        K.mat("steelD")
        for z in np.arange(1, 8, 1):
            K.box((WIDTH + 0.18, y0, z), (WIDTH + 0.21, y1, z + 0.05))
    K.mat("white")
    for x in (4, 17, 44, 57, 70, 97, 110):
        K.box((x, -0.55, 11.0), (x + 0.7, -0.04, 11.25))
    for y in np.arange(8, DEPTH, 19):
        K.box((WIDTH + 0.04, y, 11.0), (WIDTH + 0.55, y + 0.7, 11.25))


def doors(K):
    for x0, x1 in DOORS:
        back = 2.2
        K.mat("black")
        K.box((x0 - 0.3, 0.6, 0), (x0, back + 0.4, DOOR_TOP))
        K.box((x1, 0.6, 0), (x1 + 0.3, back + 0.4, DOOR_TOP))
        K.box((x0, 0.6, DOOR_TOP), (x1, back + 0.4, DOOR_TOP + 0.3))
        K.mat("clad").box((x0, back, 0.3), (x1, back + 0.4, DOOR_TOP))
        K.mat("cladL")
        for z in np.arange(9.6, DOOR_TOP, 9.6):
            K.box((x0, back - 0.05, z), (x1, back, z + 0.12))
        K.mat("white").box((x0, back - 0.15, 0.3), (x1, back, 1.2))
        for x in (x0 - 0.1, x1 - 0.05):  # pale edge trims of the opening
            K.box((x, -0.1, BASE), (x + 0.15, 0.02, DOOR_TOP))


def roof(K):
    wells = []
    for corners in WELLS:
        p = np.array([to_local(c) for c in corners])
        wells.append((*p.min(0), *p.max(0)))
    wells.sort(key=lambda w: w[1])
    # concrete deck in strips round the wells
    x0, x1 = min(w[0] for w in wells), max(w[2] for w in wells)
    lo, hi = 0.6, DEPTH - 0.6
    K.mat("deck")
    for a, b in ((0.6, x0), (x1, WIDTH - 0.6)):
        K.box((a, lo, ROOF - 0.5), (b, hi, ROOF))
    y = [lo, *(v for w in wells for v in (w[1], w[3])), hi]
    for a, b in zip(y[::2], y[1::2]):
        K.box((x0, a, ROOF - 0.5), (x1, b, ROOF))
    for _, y0, _, y1 in wells:
        floor = ROOF - WELL_DEPTH
        K.mat("well")
        K.box((x0, y0, floor - 0.3), (x1, y1, floor))
        for a, b in (
            ((x0 - 0.2, y0, floor), (x0, y1, ROOF)),
            ((x1, y0, floor), (x1 + 0.2, y1, ROOF)),
            ((x0, y0 - 0.2, floor), (x1, y0, ROOF)),
            ((x0, y1, floor), (x1, y1 + 0.2, ROOF)),
        ):
            K.box(a, b)
        K.mat("steel").rail(
            [(x0, y0, ROOF), (x1, y0, ROOF), (x1, y1, ROOF), (x0, y1, ROOF), (x0, y0, ROOF)], post=4, mid=1
        )
        # four banks of nine double fans
        for i in range(4):
            x = x0 + (x1 - x0) * (0.2 + 0.19 * i)
            K.mat("steelD").box((x - 1.4, y0 + 1.4, floor + 1.2), (x + 1.4, y1 - 1.4, floor + 3.0))
            for j in range(9):
                yy = y0 + 1.4 + (y1 - y0 - 2.8) * (j + 0.5) / 9
                for dx in (-0.7, 0.7):
                    K.mat("black").tube((x + dx, yy, floor + 3.0), (x + dx, yy, floor + 3.35), 0.55, 10)
    # parapet coping
    K.mat("cladL")
    for a, b in (
        ((0, 0), (WIDTH, 0.7)),
        ((0, DEPTH - 0.7), (WIDTH, DEPTH)),
        ((0, 0.7), (0.7, DEPTH - 0.7)),
        ((WIDTH - 0.7, 0.7), (WIDTH, DEPTH - 0.7)),
    ):
        K.box((*a, TOP), (*b, TOP + 0.12))


def roof_fittings(K):
    """Stair houses, air handlers, vents, hatches and the walkway round the wells."""
    for x, y, a, b, h in ((4, 5, 7, 5, 3.2), (WIDTH - 12, DEPTH - 11, 7, 5, 3.2)):
        K.mat("clad").box((x, y, ROOF), (x + a, y + b, ROOF + h))
        K.mat("grey").box((x - 0.2, y - 0.2, ROOF + h), (x + a + 0.2, y + b + 0.2, ROOF + h + 0.2))
        K.mat("steelD").box((x + 2, y + b, ROOF), (x + 3, y + b + 0.06, ROOF + 2.2))
    for y in (22, 46, 85, 109):
        for x in (14, 96):
            K.mat("unit").box((x, y, ROOF + 0.4), (x + 7, y + 2.6, ROOF + 2.8))
            K.mat("steelD").box((x, y + 0.2, ROOF), (x + 7, y + 2.4, ROOF + 0.4))
            for i in range(3):
                p = (x + 1.2 + 2.2 * i, y + 1.3)
                K.mat("black").tube((*p, ROOF + 2.8), (*p, ROOF + 2.95), 0.8, 12)
    for y in np.arange(12, DEPTH - 6, 12):
        for x in (30, 88):
            K.mat("steel").tube((x, y, ROOF), (x, y, ROOF + 0.9), 0.3, 8)
            K.tube((x, y, ROOF + 0.9), (x, y, ROOF + 1.15), 0.55, 8)
    K.mat("steel")
    for x, y in ((0.9, 0.9), (WIDTH - 0.9, 0.9), (0.9, DEPTH - 0.9), (WIDTH - 0.9, DEPTH - 0.9)):
        K.tube((x, y, ROOF), (x, y, TOP + 3.5), 0.05, 6)


def build():
    K = Kit("GRP_gigabay")
    K.frame((*SOUTH_EAST, GROUND), yaw(SOUTH_EAST, NORTH_EAST))
    shell(K)
    doors(K)
    roof_fittings(K)
    roof(K)
    return K.done()
