"""Gigabay as a finished building: clad down to the ground on all sides, both tall front doors closed.

Plan: OpenStreetMap, the length trimmed to fit RGV Aerial Photography's picture of 27 October 2026, when
the lower north side was still open steel. Local frame: x' along the door front from south to north, y'
into the building (west), z' = 0 at the ground. Height 113 m is measured; the published figure is 116 m,
which fits that set of pictures slightly worse. The glass, the panel seams, the roof and its fittings were
measured in an aerial photo of the site from the east-north-east (camera solved from the corners of the three
bays, about 4 px off at 2000 px wide; positions good to about 1 m). It shows the building under
construction: the crane, its roof opening, stored material, the open south door and the open steel in the
north side are left out. The two roof tones are drawn as photographed; one may still be covered later.
Guesses: the finished lower north side with its loading doors, the west and south faces, the roof units
hidden by the crane. A link to the Starfactory is not drawn."""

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
ROOF = TOP - 2.1
SEAMS = (10.4, 19.3, 27.5, 36.5, 45.1, 54.4, 63.8, 72.8, 83.4)  # joints between rows of panels
STRIP = (94.2, 95.7)  # narrow band of glass round the building
# tall glazing round the north-east corner; its ends are cut at a slant
CORNER_GLASS = (103.0, 108.4)
CORNER_EAST = (94.9, 104.8)  # x' where it begins on the east front, at its lower and upper edge
CORNER_NORTH = (101.1, 91.4)  # y' where it ends on the north face, at its lower and upper edge
LOADING = ((14, 21), (42, 49), (70, 77), (98, 105))  # closed doors in the north face, y' ranges
# cooling wells in the roof: corners in the model frame
WELLS = (
    ((-2147.6, -2375.6), (-2163.3, -2371.3), (-2146.5, -2328.1), (-2132.1, -2333.4)),
    ((-2166.9, -2370.6), (-2181.5, -2365.3), (-2165.7, -2323.0), (-2151.3, -2327.1)),
)
WELL_DEPTH = 6.0
DARK_FROM = (24.5, 44.0, 108.0)  # dark part of the roof: x' and y' of its steps
HATCHES = (6.5, 48.0, 61.0, 103.0)  # x' of the low roof houses along the east and west parapets
# white roof units: x', y' of the south-east corner. "guess" = hidden by the crane or its opening
UNITS = [(88.0, y) for y in (2.3, 7.8, 36.5, 47.6, 66.8, 86.4, 115.0, 120.8)]
UNITS += [(31.0, y) for y in (2.3, 7.8, 36.5, 86.4, 115.0, 120.8)]  # 86.4: guess
UNITS += [(28.0, 48.5), (28.0, 67.5)]  # south of the wells
SMALL_UNITS = ((23.5, 123.0), (76.0, 1.4), (77.0, 123.2), (94.0, 1.4), (95.5, 123.2), (88.3, 78.1))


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
        K.mat("unit").box((x0, -0.05, 0), (x1, t, BASE))
        K.mat("clad")
    K.box((0, 0, DOOR_TOP), (WIDTH, t, TOP))
    K.box((0, t, 0), (t, DEPTH - t, TOP))
    K.box((0, DEPTH - t, 0), (WIDTH, DEPTH, TOP))
    K.box((WIDTH - t, t, 0), (WIDTH, DEPTH - t, TOP))
    K.mat("unit")  # plinth round the other three sides
    K.box((-0.06, 0, 0), (0, DEPTH, BASE))
    K.box((WIDTH, 0, 0), (WIDTH + 0.06, DEPTH, BASE))
    K.box((0, DEPTH, 0), (WIDTH, DEPTH + 0.06, BASE))
    K.mat("clad")
    K.mat("cladL")
    for z in SEAMS:
        w = 0.09
        for x0, x1 in zip(edges[::2], edges[1::2]):
            K.box((x0, -0.04, z), (x1, 0, z + w))
        K.box((-0.04, 0, z), (0, DEPTH, z + w))
        K.box((0, DEPTH, z), (WIDTH, DEPTH + 0.04, z + w))
        K.box((WIDTH, 0, z), (WIDTH + 0.04, DEPTH, z + w))
    glass(K)
    fittings(K)


def glass(K):
    """Flush glazing: the narrow strip on all sides and the tall band round the north-east corner."""
    out = 0.05
    z0, z1 = STRIP
    K.mat("gigaStrip")
    K.box((-out, -out, z0), (WIDTH + out, 0, z1))
    K.box((-out, DEPTH, z0), (WIDTH + out, DEPTH + out, z1))
    K.box((-out, 0, z0), (0, DEPTH, z1))
    K.box((WIDTH, 0, z0), (WIDTH + out, DEPTH, z1))
    z0, z1 = CORNER_GLASS
    K.mat("gigaGlass")
    low, high = CORNER_EAST
    K.extr([(low, z0), (WIDTH, z0), (WIDTH, z1), (high, z1)], -out, 0, axis="y")
    low, high = CORNER_NORTH
    K.extr([(-out, z0), (low, z0), (high, z1), (-out, z1)], WIDTH, WIDTH + out)


def fittings(K):
    """Corner trims, small doors in the plinth and the loading doors."""
    for x in (-0.12, WIDTH - 0.18):
        for y in (-0.12, DEPTH - 0.18):
            K.mat("cladL").box((x, y, 0), (x + 0.3, y + 0.3, TOP))
    for x in (14.8, 44.9, 68.4, 94.0):
        K.mat("dark").box((x, -0.12, 0.1), (x + 1.1, -0.04, 2.3))
    for y0, y1 in LOADING:
        K.mat("steelD").box((WIDTH, y0 - 0.3, 0), (WIDTH + 0.12, y1 + 0.3, 8.3))
        K.mat("grey").box((WIDTH, y0, 0.05), (WIDTH + 0.18, y1, 8.0))
        K.mat("steelD")
        for z in np.arange(1, 8, 1):
            K.box((WIDTH + 0.18, y0, z), (WIDTH + 0.21, y1, z + 0.05))


def doors(K):
    for x0, x1 in DOORS:
        back = 3.2
        K.mat("black")
        K.box((x0 - 0.3, 0.6, 0), (x0, back + 0.4, DOOR_TOP))
        K.box((x1, 0.6, 0), (x1 + 0.3, back + 0.4, DOOR_TOP))
        K.box((x0, 0.6, DOOR_TOP), (x1, back + 0.4, DOOR_TOP + 0.3))
        K.mat("gigaDoor").box((x0, back, 0.3), (x1, back + 0.4, DOOR_TOP))
        K.mat("clad")
        for z in np.arange(BASE + 1.2, DOOR_TOP, 1.2):  # slats
            K.box((x0, back - 0.07, z), (x1, back, z + 0.18))
        K.mat("unit").box((x0, back - 0.15, 0.3), (x1, back, BASE))
        K.mat("cladL")
        for x in (x0 - 0.1, x1 - 0.05):  # pale edge trims of the opening
            K.box((x, -0.1, BASE), (x + 0.15, 0.02, DOOR_TOP))


def cooler(K, x, y0, y1, floor):
    """Bank of nine double fans on a tall frame with open sides."""
    z0, z1, half = floor + 0.8, floor + 4.4, 1.4
    K.mat("dark").box((x - half + 0.15, y0 + 0.2, z0), (x + half - 0.15, y1 - 0.2, z1))
    K.mat("grey")
    for y in (y0, y1 - 0.2):  # end panels
        K.box((x - half, y, z0), (x + half, y + 0.2, z1))
    for side in (x - half, x + half - 0.15):
        K.box((side, y0 + 0.2, z1 - 0.35), (side + 0.15, y1 - 0.2, z1))
        K.box((side, y0 + 0.2, z0), (side + 0.15, y1 - 0.2, z0 + 0.25))
        for y in np.linspace(y0, y1, 10)[1:-1]:
            K.box((side, y - 0.12, z0 + 0.25), (side + 0.15, y + 0.12, z1 - 0.35))
        for y in np.linspace(y0 + 0.4, y1 - 0.6, 5):
            K.box((side, y, floor), (side + 0.15, y + 0.2, z0))
    K.mat("black")
    for j in range(9):
        y = y0 + (y1 - y0) * (j + 0.5) / 9
        for dx in (-0.7, 0.7):
            K.tube((x + dx, y, z1), (x + dx, y, z1 + 0.45), 0.6, 10)


def roof(K):
    wells = []
    for corners in WELLS:
        p = np.array([to_local(c) for c in corners])
        wells.append((*p.min(0), *p.max(0)))
    wells.sort(key=lambda w: w[1])
    # deck round the wells: white in the south and east, dark in the north-west
    x0, x1 = min(w[0] for w in wells), max(w[2] for w in wells)
    lo, hi, end = 0.6, DEPTH - 0.6, WIDTH - 0.6
    step_x, step_y, step_y2 = DARK_FROM
    y00, y01, y10, y11 = (v for w in wells for v in (w[1], w[3]))
    white = ((lo, lo, x0, step_y2), (lo, step_y2, step_x, hi), (x0, lo, x1, y00), (x0, y01, x1, y10))
    dark = ((step_x, step_y2, x0, hi), (x0, y11, x1, hi), (x1, step_y, end, hi))
    for name, areas in (("deck", (*white, (x1, lo, end, step_y))), ("deckD", dark)):
        K.mat(name)
        for a0, b0, a1, b1 in areas:
            K.box((a0, b0, ROOF - 0.5), (a1, b1, ROOF))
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
        K.mat("steelD").box((x1 - 5.2, y0 + 1.4, floor), (x1 - 3.4, y1 - 1.4, floor + 2.2))  # duct
        for i in range(4):
            cooler(K, x0 + (x1 - x0) * (0.2 + 0.19 * i), y0 + 1.4, y1 - 1.4, floor)
    # parapet coping
    K.mat("cladL")
    for a, b in (
        ((0, 0), (WIDTH, 0.7)),
        ((0, DEPTH - 0.7), (WIDTH, DEPTH)),
        ((0, 0.7), (0.7, DEPTH - 0.7)),
        ((WIDTH - 0.7, 0.7), (WIDTH, DEPTH - 0.7)),
    ):
        K.box((*a, TOP), (*b, TOP + 0.12))


def roof_unit(K, x, y, a, b, h):
    K.mat("steelD").box((x + 0.15, y + 0.15, ROOF), (x + a - 0.15, y + b - 0.15, ROOF + 0.35))
    K.mat("unit").box((x, y, ROOF + 0.35), (x + a, y + b, ROOF + h))
    K.box((x - 0.08, y - 0.08, ROOF + h), (x + a + 0.08, y + b + 0.08, ROOF + h + 0.08))


def roof_fittings(K):
    """Low roof houses, white units, condensers, screens and the posts behind the south parapet."""
    for x in HATCHES:
        for y in (1.6, DEPTH - 7.2):
            K.mat("clad").box((x, y, ROOF), (x + 8.0, y + 5.6, ROOF + 1.8))
            K.mat("deckD").box((x - 0.15, y - 0.15, ROOF + 1.8), (x + 8.15, y + 5.75, ROOF + 1.95))
            for i in range(2):
                roof_unit(K, x - 1.8, y + 1.0 + 1.7 * i, 1.0, 1.2, 1.4)
    for x, y in UNITS:
        roof_unit(K, x, y, 2.9, 2.6, 2.2)
    for x, y in SMALL_UNITS:
        roof_unit(K, x, y, 1.9, 1.7, 1.6)
    for y0 in (7.4, 110.4):  # rows of condensers on a frame
        K.mat("steel")
        for x in (76.6, 78.2):
            K.beam((x, y0, ROOF + 0.5), (x, y0 + 9.6, ROOF + 0.5), 0.15)
            for y in np.linspace(y0 + 0.1, y0 + 9.5, 4):
                K.beam((x, y, ROOF), (x, y, ROOF + 0.5), 0.15)
        for i in range(6):
            y = y0 + 0.3 + 1.55 * i
            K.mat("grey").box((76.7, y, ROOF + 0.55), (78.1, y + 1.0, ROOF + 2.3))
            K.mat("black").tube((77.4, y + 0.5, ROOF + 2.3), (77.4, y + 0.5, ROOF + 2.4), 0.42, 10)
            K.box((76.67, y + 0.12, ROOF + 0.75), (78.13, y + 0.88, ROOF + 2.1))
    K.mat("steel")
    for y0, y1 in ((11.5, 45.5), (80.5, 108.0)):
        K.rail([(104, y0, ROOF), (104, y1, ROOF)], h=1.6, post=4, mid=2)
    for y in np.arange(6, DEPTH - 3, 6.6):
        K.tube((1.8, y, ROOF), (1.8, y, ROOF + 1.4), 0.09, 6)
        K.tube((1.8, y, ROOF + 1.4), (1.8, y, ROOF + 1.6), 0.2, 6)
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
