"""Ground of Pad 1: the raised yard, its lots and roads, the visitor building, the walls, and the flame trench
that is being built beside the tower.

State of 7 December 2026, four days before the static fire. Measured from aerial photos of 7 and 13 December
2026 whose cameras were solved together: places are good to about 1 m, heights near the trench to about 0.5 m.
Cranes, pipes and stored parts are in works1.py. Cars, people and small tools are left out.
Marked "guess" below = not measured. Build this after ground.py: it opens the terrain for the trench."""

import math

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

from kit import COL, Kit, V, unit
from rackfield import SOUTH
from rackfield import YAW as FARM_YAW

COL.update(
    {  # taken from the photos, relative to the slab of Pad 2 in the same picture
        "yardS": (0.63, 0.565, 0.48),  # graded sand
        "track": (0.695, 0.635, 0.55),  # sand packed by lorries
        "rut": (0.65, 0.59, 0.505),  # wheel tracks on it
        "clay": (0.70, 0.61, 0.51),  # freshly graded, warmer
        "caliche": (0.74, 0.70, 0.63),  # pale rolled fill
        "gravelB": (0.62, 0.60, 0.58),  # blue-grey gravel
        "castG": (0.70, 0.69, 0.665),  # fresh grey concrete of the trench
        "rubble": (0.60, 0.59, 0.575),
        "roofP": (0.80, 0.70, 0.60),
        "damp": (0.52, 0.455, 0.39),  # dark moist earth
    }
)

YARD = 0.3  # ground level round the tower; public lidar puts it about 1.7 m above the tidal flat
FLAT = -1.7  # just below the terrain sheet
YAW = -12.0  # the trench and the tower are parallel

# top edge of the yard: x, y, width of the slope outside it
EDGE = [
    (175, -127.5, 4),
    (200.6, -117.3, 4),
    (250.5, -95.3, 4),
    (311, -71, 4),
    (321.8, -71.5, 4),
    (343, -155.5, 4),
    (359, -154, 6),
    (399, -137, 6),
    (432, -120.4, 6),
    (389.4, -67.9, 6),
    (371.3, -45.5, 5),
    (392.6, -37.6, 5),
    (417.2, -24.7, 5),
    (446.3, -11.6, 5),
    (477.5, 5.9, 5),
    (497.6, 13, 5),
    (517.5, 21.3, 5),
    (534.5, 29.5, 4),
    (518, 60, 4),
    (504, 85, 4),
    (484, 121, 4),
    (471.5, 160, 4),
    (465.5, 225, 4),
    (456, 260.3, 2),  # along the road, see site_plan.py
    (420, 252.7, 2),
    (260, 219, 2),
    (239, 214.6, 2),
    (239, 111, 2),  # joins the Pad 2 slab
    (182, 99.5, 2),
    (172, 86, 20),
    (168, 0, 20),
]
FENCED = 17  # this many edges, from the first, have a silt fence at the toe

SOUTH_ROAD = [
    (240, -89),
    (250.5, -93),
    (311, -69),
    (333, -65),
    (349, -63),
    (365, -60),
    (370, -45.5),
    (392, -36.5),
    (417, -23.5),
    (446, -10.5),
    (459, -3),
    (462, 12),
    (456, 16),
    (446, 8),
    (436, 0),
    (420, -8),
    (400, -17),
    (384, -25),
    (366, -33),
    (350, -39.5),
    (338, -38),
    (326, -50),
    (300, -62),
    (262, -78),
]
WEST_ROAD = [(323, 16), (332, 12), (336, -4), (347.5, -38), (338, -38), (331, -18), (322, 0)]
EAST_ROAD = [
    (446, 8),
    (448, 60),
    (450, 100),
    (451, 128),
    (446, 140),
    (432, 146),
    (398, 146),
    (398, 153.5),
    (430, 154),
    (443, 158),
    (448.5, 170),
    (449, 232),
    (459, 236),
    (459.5, 170),
    (463, 140),
    (472, 112),
    (484, 90),
    (478, 70),
    (470, 50),
    (462, 30),
    (461, 12),
]
CLAY = [  # east of the trench
    (384, 50),
    (383, 72),
    (391, 72),
    (391, 98),
    (396, 143),
    (432, 143),
    (444, 138),
    (450, 126),
    (448, 60),
    (446, 52),
    (420, 52),
    (405, 38),
    (392, 44),
]
TOWER_YARD = [  # packed ground round the tower and the trench
    (294, 60),
    (303, 45),
    (306, 34),
    (324, 33),
    (326, 16),
    (336, 14),
    (352, 14),
    (366, 6),
    (376, 14),
    (377, 26),
    (405, 38),
    (392, 44),
    (384, 50),
    (383, 98),
    (396, 143),
    (396, 154),
    (300, 138),
    (292, 122),
    (293, 100),
]
NORTH_STRIP = [  # moist earth along the wall of the tank farm
    (173, 84),
    (186, 70.5),
    (194, 77),
    (205, 83),
    (222, 91),
    (237, 94),
    (250, 97),
    (262, 103),
    (293, 100),
    (292, 122),
    (262, 118.5),
    (239, 110.5),
    (182, 99),
]
DITCH = [
    (184, 18),
    (187, 18),
    (185, -2),
    (190, -20),
    (196, -35),
    (205, -75),
    (214.5, -100),
    (212, -103),
    (202, -75),
    (192.5, -35),
    (187, -20),
    (182, -2),
]
PALE_FILL = [  # between the visitor building and the tower
    (211.5, 65.5),
    (218, 70.5),
    (231, 76.5),
    (232, 88),
    (248, 90),
    (262, 91),
    (288, 88.5),
    (300, 91),
    (309, 83),
    (314, 76),
    (313, 62),
    (296, 60),
    (303, 45),
    (305, 35),
    (290, 34),
    (262, 34),
    (254, 37.5),
    (244, 41.5),
    (228, 50),
]
PAVING = [  # round the visitor building
    (178, 49),
    (183, 54),
    (208, 50),
    (211.5, 65.5),
    (228, 58),
    (246.5, 63),
    (247.3, 57.5),
    (244, 41.5),
    (245, 31.5),
    (233, 26.5),
    (223, 21.5),
    (209, 26.5),
    (204, 23.5),
    (194, 26),
    (196, 40),
    (181, 37.5),
]
GRAVEL_ROAD = [
    (169, 37),
    (186, 28),
    (194, 24.5),
    (204, 22.5),
    (209, 25.5),
    (223, 20.5),
    (230, 16),
    (225, 8.5),
    (250, -1),
    (252, -8),
    (238, -6),
    (212, 8),
    (190, 17.5),
    (169, 25),
]
CAR_PARK = [
    (261, 23.5),
    (284, 24.5),
    (295, 24),
    (301, 15),
    (311, 14),
    (313, 33),
    (324, 33),
    (325, 13),
    (327, 4),
    (312, -1),
    (290, -4),
    (262, 0),
    (258, 10),
]
PIPE_STORE = [
    (377, 23),
    (411, 24),
    (437, 20),
    (441, 11),
    (436, 2),
    (430, -5),
    (403, -15),
    (392, -20),
    (387, -19.5),
    (382, -12),
    (381, -8),
    (376, 0),
]
NORTH_LOT = [  # pale fill round the loading yard, whose slab is in farm1.py
    (398, 157),
    (419, 161),
    (426, 158),
    (436, 158),
    (446, 170),
    (448, 190),
    (447, 238),
    (396, 232),
]
# outline of the loading yard's slab in the frame of rackfield.py. Taken from farm1.py: keep the two the same
LOADING_YARD = [
    (284.2, -18.6),
    (302.3, -18.4),
    (311.4, -18.4),
    (323.5, -16),
    (330.9, -11.7),
    (334.7, -3.9),
    (339.6, 15.4),
    (341.2, 32.8),
    (340.5, 46),
    (330, 54.5),
    (314, 57.5),
    (284.2, 58.5),
]
EAST_LOT = [
    (461, -1.5),
    (477, 7),
    (497, 14.5),
    (520, 23),
    (531, 29),
    (517, 58),
    (492, 48),
    (477, 41),
    (471, 27),
    (470, 13),
]
SOUTH_LOT = [
    (324, -72),
    (341, -67),
    (349.5, -64.5),
    (357.5, -83),
    (381, -72.5),
    (385.5, -71),
    (400, -91),
    (428, -121),
    (398, -133),
    (356.5, -150.5),
    (344.5, -154.5),
]
# surfaces other than graded sand; a later one lies over an earlier one
LOTS = [
    ("track", SOUTH_ROAD),
    ("track", WEST_ROAD),
    ("track", EAST_ROAD),
    ("track", TOWER_YARD),
    ("clay", CLAY),
    ("damp", NORTH_STRIP),
    ("damp", [(228, -38), (246, -36), (251, -85), (236, -72)]),
    ("damp", DITCH),
    ("damp", [(337, 12), (352, 13), (360, 4), (356, -3), (342, -2), (336, 3)]),
    ("damp", [(334, 88), (340.5, 121), (350, 118), (352, 100), (342, 84)]),
    ("caliche", PALE_FILL),
    ("pad", PAVING),
    ("damp", [(247.3, 57.5), (271.3, 53.5), (267.5, 36.5), (244, 41.5)]),
    ("gravelB", [(185, 55), (208, 50), (210.5, 64)]),
    ("gravelB", GRAVEL_ROAD),
    ("clay", [(262, 33), (288, 33), (293, 27), (283, 24.5), (262, 24)]),
    ("gravelB", CAR_PARK),
    ("gravelB", [(383.2, 98), (390.5, 92), (390.5, 72), (385.5, 71.5), (384, 82)]),
    ("pad", PIPE_STORE),
    ("pad", NORTH_LOT),
    ("pad", EAST_LOT),
    ("pad", SOUTH_LOT),
]
# where the lorries drive: middle lines of the wheel tracks
RUTS = [
    [(244, -86), (311, -66), (352, -52), (376, -37), (418, -17), (446, -2), (455, 14), (453, 60), (455, 100)],
    [(455, 100), (456, 128), (447, 143), (430, 149.5), (398, 150)],
    [
        (262, -80),
        (312, -62),
        (350, -46),
        (384, -30),
        (420, -13),
        (440, 1),
        (450, 16),
        (450.5, 70),
        (453, 110),
    ],
    [(457, 228), (454, 170), (460, 140), (467, 112), (478, 88), (472, 62), (463, 40), (456, 18)],
    [(341, -40), (334, -14), (327, 8), (318, 24), (330, 36), (350, 33), (372, 28), (385, 42), (383, 60)],
    [(398, 150), (360, 143), (330, 136), (304, 122), (299, 98), (303, 74), (298, 60)],
    [(388, 44), (397, 58), (412, 78), (413, 104), (399, 120), (394, 140)],
    [(170, 30), (190, 22), (214, 14), (238, -2), (254, -12), (300, -18), (330, -28), (344, -44)],
]
# spoil and gravel heaps: x, y, radius, height, material. The heights are guesses from the shadows
HEAPS = [
    (283, 93.5, 5.5, 2.6, "gravelB"),
    (273.5, 92.5, 5.0, 1.2, "gravelB"),
    (280, 117, 6.0, 2.0, "damp"),
    (287.5, 111, 5.0, 1.6, "damp"),
    (274, 106, 6.0, 1.2, "damp"),
    (406.8, 123.5, 3.8, 1.0, "rubble"),
    (391, 121.5, 2.6, 0.6, "rubble"),
    (412.3, 48.5, 2.4, 1.1, "clay"),
    (345, 6, 6.0, 1.3, "damp"),
    (353, 3, 5.0, 0.9, "damp"),
]

# Trench frame: origin = south-west corner of its slab, x' across it to the east, y' along it to the north
TRENCH = (338.6, 42.7)
LENGTH, WIDTH = 87.5, 22.6
DEPTH = -9.2  # floor of the deep middle part; +-1 m
FLOOR = [(0, 0.2), (28.5, -7.3), (28.8, DEPTH), (56.1, DEPTH), (56.4, -8.6), (LENGTH, 0.2)]  # y', z
# floor of the open channels between the side walls and the sheet piles, west and east: (y', z). Guess
CHANNELS = (
    [
        (0, -0.6),
        (3.5, -1.0),
        (5.5, -5.5),
        (28, -6.5),
        (31, DEPTH),
        (53, DEPTH),
        (56, -6.0),
        (66, -0.8),
        (87.5, -0.6),
    ],
    [
        (0, -0.6),
        (3.5, -1.0),
        (5.5, -5.5),
        (28, -6.5),
        (31, DEPTH),
        (55, DEPTH),
        (60, -6.0),
        (84, -2.0),
        (87.5, -0.6),
    ],
)
WALLS = ((3.7, 5.3), (19.0, 20.6))  # the two side walls
RAISED = (35.7, 54.3)  # between these y' the walls stand 4.6 m above the yard
TOPS = [(3, -0.55), (RAISED[0], 0.3), (RAISED[0], 4.9), (RAISED[1], 4.9), (RAISED[1], 0.3), (83, -1.0)]
CAST = 23  # south of this y' the walls are filled with concrete, further north they are open steel cages
# steel frame east of the trench: columns, two decks and six slanting braces on a slab
MIDDLE = 44.8  # y' of its axis of symmetry
SLAB = -1.1  # top of the slab under the frame
DECKS = [
    (SLAB, 31.5, 23.2, 10.3),
    (3.3, 27.9, 19.5, 10.8),
    (7.5, 25.3, 16.1, 10.2),
]  # z, outer x', half lengths
HEAD = 9.8  # top of the frame
BRACES = (36.0, 38.8, 42.8, 46.4, 50.8, 53.3)  # y' of the slanting braces and their columns
RECESS = [(WIDTH + 0.3, 19.5), (33.0, 33.5), (33.0, 56.5), (WIDTH + 0.3, 70)]  # dug 1.5 m deep round it
# timber mats, by corners
MATS = [
    [(336.0, 98.5), (337.6, 111), (341.6, 111), (340, 98.5)],
    [(344, 105), (346.5, 110.5), (349.5, 109.5), (347, 104)],
    [(379.5, 101), (384, 104.5), (387.7, 98.7), (383, 95.3)],
    [(384.6, 102), (387.6, 104.7), (391.2, 100.6), (387.8, 98.6)],
    [(372, 57), (372.6, 60.5), (380.6, 59), (380, 55.5)],
]

# concrete road barriers, 6 m each: the ends of each one
BARRIERS = [
    ((240.1, 42.8), (245.6, 40.5)),
    ((247.6, 39.4), (253.4, 36.9)),
    ((254.7, 37.2), (260, 33.9)),
    ((263, 33.7), (268.6, 34.5)),
    ((268.8, 34.6), (274.5, 36)),
    ((275, 36), (281, 35.6)),
    ((281.3, 35.5), (287.7, 34.6)),
    ((288.7, 35), (293.7, 39.2)),
    ((288.8, 34), (292, 29.6)),
    ((292, 29), (295.2, 24.4)),
    ((295, 25.3), (298.2, 20.9)),
    ((297.8, 20.5), (300.9, 16)),
    ((300.9, 15), (300.9, 9.6)),
    ((260.4, 4.6), (266.3, 4.9)),
    ((268.3, 5.4), (274, 5.7)),
    ((275.5, 6.4), (281.4, 6.7)),
    ((283.5, 7), (289.5, 7.3)),
    ((291.4, 7.7), (297, 8.1)),
    ((241.5, -1.2), (247.5, -3.8)),
    ((240.3, -7.3), (246.3, -8.8)),
    ((292.3, 114.2), (289.4, 109.4)),
    ((288.4, 107.2), (286.2, 102.2)),
    ((286, 100.2), (285.2, 95.2)),
    ((285.6, 89), (288, 83.2)),
    ((288.4, 82), (289, 76.6)),
    ((289.7, 73), (291.5, 67)),
    ((291.8, 65.4), (293.5, 59.8)),
    ((185.6, 69.6), (184.9, 63.8)),
    ((184, 61.8), (182.5, 57)),
]
# free-standing walls of precast panels that lean together like an A, 3.4 m high: the ends of each wall
PANEL_WALLS = [
    ((323.9, -73.2), (344.6, -154)),
    ((329, -72.8), (341.3, -67.8)),
    ((357.5, -83.8), (381, -73.2)),
    ((359.5, -87.5), (370.3, -109.5)),
    ((337.5, -7), (348.6, -37.8)),
    ((471.5, 27), (477.5, 41)),
    ((477.5, 41), (491, 47.5)),
    ((492.5, 47.5), (495, 38.5)),
    ((493.5, 49.5), (516, 58.3)),
]
WINDSCREEN = [(472, 143), (487.5, 112), (512.5, 70)]  # dark fabric fence on the east side; height is a guess
# visitor building: corners of its triangular roof, and of the walls under it (set back, most in the west)
ROOF = [(195.4, 39.9), (228.2, 24.4), (223.9, 45.9)]
ROOF_Z = 4.7
ROOM = [(207.9, 35.6), (226.5, 26.9), (222.9, 44.4), (206.6, 41.2)]
PORCH = [((206.6, 41.2), (199.0, 39.7)), ((199.0, 39.7), (199.9, 38.6))]  # its back wall and its end
PLANTERS = [((198.8, 37.4), (207.3, 33.2)), ((211.6, 31.4), (223.6, 25.6))]
TABLES = [(196.7, 33.3), (200.6, 31.4), (197.3, 29.8), (201, 28.1), (201.3, 38.6), (204.4, 37.2)]
# striped areas: first corner, along a stripe, from stripe to stripe, number
HATCHED = [((183.6, 38.8), (5.4, 7.4), (0.98, 0.16), 11), ((222.0, 47.4), (1.9, 4.2), (0.98, 0.24), 5)]
TANK_YARD = [(227, 46.3), (228.5, 37.9), (236, 38.3), (235.4, 47.8)]  # 3 m walls round three tanks
MAST = (183.5, 51.5, 29.5)  # x, y, height


def loading_yard():
    """LOADING_YARD in scene metres, so that the ground follows when rackfield.py is moved."""
    c, s = math.cos(math.radians(FARM_YAW)), math.sin(math.radians(FARM_YAW))
    return [(SOUTH[0] + x * c - y * s, SOUTH[1] + x * s + y * c) for x, y in LOADING_YARD]


SLAB_EDGE = loading_yard()


def distance(p, poly):
    """From a point to the outline of a polygon; negative inside."""
    d = min(math.dist(p, closest(p, a, b)) for a, b in zip(poly, poly[1:] + poly[:1]))
    return -d if inside(p, poly) else d


def closest(p, a, b):
    p, a, b = V(*p), V(*a), V(*b)
    return a + (b - a) * min(max((p - a) @ (b - a) / ((b - a) @ (b - a)), 0), 1)


def smooth(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def height(x, y):
    """Yard surface: highest round the tower, level with the Pad 2 slab and the road at their edges."""
    west = smooth((x - 242) / 50)
    road = smooth((214.6 + (x - 239) * 0.2107 - y) / 30)
    south = 0.35 + 0.65 * smooth((y + 60) / 70)  # guess: the filled south half drains to the flat
    z = -0.12 + (YARD + 0.12) * west * road * south
    if x > 360 and y > 130:  # level with the slab of the loading yard at its edge, and well below it inside
        d = distance((x, y), SLAB_EDGE)
        z = YARD - 0.5 if d < -0.5 else z + (YARD - z) * smooth(1 - d / 7)
    return z


def to_world(points):
    c, s = math.cos(math.radians(YAW)), math.sin(math.radians(YAW))
    return [(TRENCH[0] + c * u - s * v, TRENCH[1] + s * u + c * v) for u, v in points]


def inside(p, poly):
    hit = False
    for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1]):
        if (y0 > p[1]) != (y1 > p[1]) and p[0] < x0 + (p[1] - y0) * (x1 - x0) / (y1 - y0):
            hit = not hit
    return hit


def pit():
    """Outline of the hole in the yard: the trench and the recess round the steel frame."""
    e, w = WIDTH + 0.3, -0.3
    return to_world([(w, -0.9), (e, -0.9), *RECESS, (e, LENGTH + 0.9), (w, LENGTH + 0.9)])


def worn(poly, seed, step=5.0, off=0.8):
    """The same outline with an uneven edge, for ground that has no kerb."""
    rng, out = np.random.default_rng(seed), []
    for a, b in zip(poly, poly[1:] + poly[:1]):
        n = max(1, round(math.dist(a, b) / step))
        for t in np.arange(n) / n:
            out.append(tuple(V(*a) + (V(*b) - V(*a)) * t + rng.uniform(-off, off, 2)))
    return out


def rut(line, offset, seed, wide=0.55):
    """Outline of one wheel track beside a middle line, which is rounded with a spline."""
    rng, p = np.random.default_rng(seed), [V(*q) for q in line]
    p = [2 * p[0] - p[1], *p, 2 * p[-1] - p[-2]]
    mid = []
    for a, b, c, d in zip(p, p[1:], p[2:], p[3:]):
        n = max(2, round(math.dist(b, c) / 6))
        for t in np.arange(n) / n:
            bend = (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3
            mid.append(0.5 * (2 * b + (c - a) * t + bend))
    way = np.gradient(np.array(mid), axis=0)
    side = np.c_[-way[:, 1], way[:, 0]] / np.linalg.norm(way, axis=1)[:, None]
    mid = np.array(mid) + side * (offset + np.cumsum(rng.normal(0, 0.12, len(mid)))[:, None])
    left, right = mid + side * wide / 2, mid - side * wide / 2
    return [tuple(q) for q in left] + [tuple(q) for q in right[::-1]]


def surfaces():
    """LOTS with worn edges where there is no paving; the wheel tracks lie under the paved lots."""
    lots = [(m, p if m == "pad" else worn(p, k)) for k, (m, p) in enumerate(LOTS)]
    first = next(k for k, (m, _) in enumerate(lots) if m == "pad")
    ruts = [("rut", rut(r, o, k)) for k, r in enumerate(RUTS) for o in (-1.05, 1.05)]
    return lots[:first] + ruts + lots[first:]


def yard(K):
    """One sheet for the whole yard, so that no surface lies on top of another; then the slope round it."""
    outline = [(x, y) for x, y, _ in EDGE]
    hole = pit()
    lots = surfaces()
    slab = SLAB_EDGE
    points, edges = [], []
    for poly in [outline, hole, slab] + [p for _, p in lots]:
        n = len(points)
        edges += [(n + i, n + (i + 1) % len(poly)) for i in range(len(poly))]
        points += poly
    points += [
        (x, y)
        for x in np.arange(175, 540, 12.0).tolist()
        for y in np.arange(-160, 250, 12.0).tolist()
        if inside((x, y), outline)
    ]
    for x in np.arange(370, 458, 4.0).tolist():  # closer together where the ground rises to the loading yard
        for y in np.arange(150, 262, 4.0).tolist():
            if inside((x, y), outline) and 0.5 < distance((x, y), slab) < 10:
                points.append((x, y))
    out, _, tris, *_rest = delaunay_2d_cdt([Vector(p) for p in points], edges, [], 0, 1e-3)
    verts = [(p.x, p.y, height(p.x, p.y)) for p in out]
    faces = {}
    for t in tris:
        middle = sum((out[i] for i in t), Vector((0, 0))) / len(t)
        if not inside(middle, outline) or inside(middle, hole):
            continue
        name = next((m for m, p in reversed(lots) if inside(middle, p)), "yardS")
        faces.setdefault(name, []).append(tuple(t))
    for name, tri in faces.items():
        used = sorted({i for t in tri for i in t})
        new = {i: k for k, i in enumerate(used)}
        K.mat(name).add([verts[i] for i in used], [tuple(new[i] for i in t) for t in tri])

    n = len(EDGE)
    toe = []
    for i, (x, y, width) in enumerate(EDGE):
        before, after = V(*outline[i - 1]), V(*outline[(i + 1) % n])
        a, b = unit(V(x, y) - before), unit(after - V(x, y))
        na, nb = V(a[1], -a[0]), V(b[1], -b[0])
        out_ = unit(na + nb)
        toe.append(V(x, y) + out_ * width / max(out_ @ na, 0.4))
    # the slope uses every point of the sheet on its edge, so that no gap is left between them
    K.mat("yardS")
    for i, (a, b) in enumerate(zip(outline, outline[1:] + outline[:1])):
        way = V(*b) - V(*a)
        t = [(V(p.x, p.y) - V(*a)) @ way / (way @ way) for p in out]
        on = sorted(
            {round(k, 6) for k, p in zip(t, out) if math.dist(V(*a) + way * k, p) < 2e-3 and 0 <= k <= 1}
            | {0, 1}
        )
        top = [V(*a) + way * k for k in on]
        low = [toe[i] + (toe[(i + 1) % n] - toe[i]) * k for k in on]
        m = len(on)
        K.add(
            [(*q, height(*q)) for q in top] + [(*q, FLAT) for q in low],
            [(k, k + m, k + m + 1, k + 1) for k in range(m - 1)],
        )
    K.mat("black")
    for a, b in zip(toe[:FENCED], toe[1:]):
        K.beam((*a, FLAT + 0.6), (*b, FLAT + 0.6), 0.05, 0.9)

    # the recess round the steel frame: its floor and its three outer sides
    r = to_world(RECESS)
    K.mat("damp").prism(r, SLAB - 0.4, SLAB - 0.15)
    for (x0, y0), (x1, y1) in zip(r, r[1:]):
        K.add(
            [(x0, y0, SLAB - 0.4), (x1, y1, SLAB - 0.4), (x1, y1, height(x1, y1)), (x0, y0, height(x0, y0))],
            [(3, 2, 1, 0)],
        )


def heaps(K):
    for k, (x, y, r, h, name) in enumerate(HEAPS):
        rng = np.random.default_rng(k)
        z, n = height(x, y) - 0.1, 11
        rings = [(1.0, 0.0), (0.72, 0.4), (0.36, 0.82)]
        v = []
        for f, t in rings:
            for a in np.arange(n) * math.tau / n:
                g = r * f * rng.uniform(0.85, 1.12)
                v.append((x + g * math.cos(a), y + g * math.sin(a), z + h * t * rng.uniform(0.85, 1.1)))
        f = [
            (j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i)
            for j in range(len(rings) - 1)
            for i in range(n)
        ]
        top = len(v)
        v.append((x, y, z + h))
        f += [(top - n + i, top - n + (i + 1) % n, top) for i in range(n)]
        K.mat(name).add(v, f)


def sheet_piles(K, u, v0, v1, top, bottom):
    """Corrugated steel wall on the line x' = u."""
    pitch, deep = 1.2, 0.42  # pitch of one pair of piles
    line = []
    for k in range(math.ceil((v1 - v0) / pitch)):
        start = v0 + k * pitch
        for t, d in ((0, 0), (0.34, 0), (0.5, 1), (0.84, 1)):
            if start + t * pitch < v1:
                line.append((u + (d - 0.5) * deep, start + t * pitch))
    line.append((line[-1][0], v1))
    K.mat("rust")
    for (x0, y0), (x1, y1) in zip(line, line[1:]):
        K.beam((x0, y0, (top + bottom) / 2), (x1, y1, (top + bottom) / 2), 0.05, top - bottom)


def along(line, v):
    """Height at y' = v on a list of (y', z) points."""
    return float(np.interp(v, [p[0] for p in line], [p[1] for p in line]))


def wall_top(v):
    z = along(TOPS, v)
    return z if RAISED[0] <= v <= RAISED[1] else min(z, YARD)


def side_wall(K, u0, u1):
    """One side wall: a steel cage between two plates. The south end and the raised blocks are concrete."""
    v = [3, CAST - 0.01, CAST, 28.5, 28.8, RAISED[0] - 0.01, *RAISED, RAISED[1] + 0.01, 56.1, 56.4, 83]
    top = [wall_top(t) for t in v]
    low = [along(FLOOR, t) for t in v]
    body = [max(z - (0 if t < CAST else 0.9), f - 0.02) for t, z, f in zip(v, top, low)]
    under = [(t, z - 0.1) for t, z in zip(v, low)]
    K.mat("castG").extr([*zip(v, body)] + under[::-1], u0 + 0.05, u1 - 0.05, "x")
    K.mat("steelD")
    lower = [(t, max(z - 1, f - 0.05)) for t, z, f in zip(v[2:], top[2:], low[2:])]
    for a, b in ((u0, u0 + 0.1), (u1 - 0.1, u1)):
        K.extr([*zip(v[2:], top[2:])] + lower[::-1], a, b, "x")
    K.mat("black").extr(
        [(t, z + 0.02) for t, z in zip(v[2:], body[2:])] + lower[::-1], u0 + 0.1, u1 - 0.1, "x"
    )
    K.mat("rust")
    for t in np.arange(CAST + 0.5, 82, 1.0):
        if not RAISED[0] - 0.2 < t < RAISED[1] + 0.2:
            z = wall_top(t)
            K.box((u0 + 0.1, t - 0.08, z - 0.3), (u1 - 0.1, t + 0.08, z - 0.05))
    K.mat("castG").box((u0 - 0.03, RAISED[0] - 0.03, 0.1), (u1 + 0.03, RAISED[1] + 0.03, TOPS[2][1] + 0.02))
    K.mat("dark")
    c = (u0 + u1) / 2
    for t in np.arange(4.5, CAST, 2.4):  # bolt holes in the cast part
        K.box((c - 0.1, t - 0.1, wall_top(t)), (c + 0.1, t + 0.1, wall_top(t) + 0.02))


def trench(K):
    K.frame((*TRENCH, 0), YAW)
    outer = WALLS[0][0], WALLS[1][1]
    K.mat("castG").extr(FLOOR + [(v, DEPTH - 0.8) for v in (LENGTH, 0)], *outer, "x")
    for line, u0, u1 in zip(CHANNELS, (0, outer[1]), (outer[0], WIDTH)):
        K.mat("concD").extr(line + [(v, DEPTH - 0.8) for v in (LENGTH, 0)], u0, u1, "x")
    west, east = WALLS[0][1], WALLS[1][0]
    K.mat("damp").box((west, 28.9, DEPTH), (east, 56, DEPTH + 0.05))
    for u0, u1 in WALLS:
        side_wall(K, u0, u1)

    # reinforcement on both ramps, and the row of starter bars up the middle of the south one
    K.mat("grey")
    for v0, v1 in ((0.6, 28), (64, LENGTH - 0.6)):
        for v in np.arange(v0, v1, 0.9):
            z = along(FLOOR, v) + 0.1
            K.beam((west, v, z), (east, v, z), 0.05)
        for u in np.arange(west + 0.8, east, 1.7):
            K.beam((u, v0, along(FLOOR, v0) + 0.16), (u, v1, along(FLOOR, v1) + 0.16), 0.04)
    K.mat("rust")
    for v in np.arange(1, 27.5, 0.55):
        z = along(FLOOR, v)
        K.beam((10.5, v, z), (10.5, v - 0.25, z + 1.1), 0.05)
    for v, d in ((0, -1), (LENGTH, 1)):
        for u in np.arange(0.3, WIDTH, 0.45):
            K.beam((u, v, YARD - 0.25), (u, v + d * 1.3, YARD - 0.2), 0.045)
    for v0, v1 in ((-0.9, 0), (LENGTH, LENGTH + 0.9)):
        K.mat("concD").box((-0.3, v0, YARD - 1.8), (WIDTH + 0.3, v1, YARD - 0.5))
    # orange sheet over the foot of the north ramp
    sheet = [(v, along(FLOOR, v) + 0.2) for v in (56.4, 63.4)]
    K.mat("orange").extr(sheet + [(v, z - 0.05) for v, z in sheet[::-1]], west, east, "x")
    sheet = [(v, along(CHANNELS[0], v) + 0.1) for v in (53.5, 56, 66, 67)]
    K.extr(sheet + [(v, z - 0.05) for v, z in sheet[::-1]], 0.6, WALLS[0][0] - 0.05, "x")

    # sheet piles; the rusty waler on the west side
    sheet_piles(K, 0.1, -0.6, LENGTH + 0.6, YARD + 0.35, DEPTH - 1)
    for v0, v1, top in ((-0.6, 20.8, YARD + 0.35), (20.8, 68.6, SLAB), (68.6, LENGTH + 0.6, YARD + 0.35)):
        sheet_piles(K, WIDTH - 0.1, v0, v1, top, DEPTH - 1)
    K.mat("rust").ibeam((0.55, 1.5, YARD - 0.1), (0.55, 34, YARD - 0.1), 0.4, 0.5)

    # the raised middle of the walls carries four strut heads and two struts
    for v in (36.8, 52.8):
        for u0, u1 in WALLS:
            K.mat("steelD").box((u0 - 0.15, v - 0.95, 4.4), (u1 + 0.15, v + 0.95, 5.1))
            K.mat("dark")
            for a in (-0.5, 0, 0.5):
                for b in (-0.5, 0, 0.5):
                    c = (u0 + u1) / 2
                    K.box((c + a - 0.08, v + b - 0.08, 5.1), (c + a + 0.08, v + b + 0.08, 5.115))
        K.mat("rust").ibeam((west, v, 4.75), (east, v, 4.75), 0.5, 0.55)

    # flame splitter across the deep part: a ridge of two girders with slanting ribs on both sides
    ridge = -2.0
    ribs = np.arange(west + 1.4, east, 2.7)
    K.mat("dark")
    for v in (MIDDLE - 1, MIDDLE + 1):
        K.ibeam((west, v, ridge - 0.4), (east, v, ridge - 0.4), 0.45, 0.8)
        for u in ribs:
            K.beam((u, v, DEPTH), (u, v, ridge - 0.8), 0.4)
    for u in np.arange(west + 0.6, east, 0.75):
        K.beam((u, MIDDLE - 1, ridge - 0.25), (u, MIDDLE + 1, ridge - 0.25), 0.2)
    rib = [(1.2, ridge - 0.5), (7.4, DEPTH), (4.6, DEPTH), (1.2, ridge - 3.2)]
    for u in ribs:
        for side in (-1, 1):
            K.extr([(MIDDLE + side * v, z) for v, z in rib], u - 0.18, u + 0.18, "x")

    # handrails along the inner faces
    K.mat("steel")
    for u in (west + 0.05, east - 0.05):
        for v0, v1 in ((3, RAISED[0] - 0.05), RAISED, (RAISED[1] + 0.05, 83)):
            K.rail([(u, v0, wall_top(v0)), (u, v1, wall_top(v1))], h=1.1, r=0.03, post=2.4, mid=2)
    K.frame()


def deck(outer, half, short, u0=21.6):
    """Corners of a deck: x' of its outer edge, half its length at the trench and at the outer edge."""
    return [(u0, MIDDLE - half), (outer, MIDDLE - short), (outer, MIDDLE + short), (u0, MIDDLE + half)]


def frame(K):
    """Steel frame east of the trench that braces its raised wall."""
    K.frame((*TRENCH, 0), YAW)
    foot, *decks = DECKS
    K.mat("castG").prism(deck(*foot[1:], u0=WIDTH + 0.2), SLAB - 0.5, SLAB)
    for z, outer, half, short in decks:
        plate = deck(outer, half, short)
        K.mat("steelD")
        for a, b in zip(plate, plate[1:] + plate[:1]):
            K.ibeam((*a, z - 0.65), (*b, z - 0.65), 0.35, 0.7)
        K.mat("castG").prism(plate, z - 0.3, z - 0.07)
        q = [(21.8, -short), (outer - 0.1, -short), (outer - 0.1, short), (21.8, short)]
        K.panels([(u, MIDDLE + v, z) for u, v in q], 7, 2, t=0.07, gap=0.05, jit=0, seed=int(z))
        K.mat("steel").rail([(*p, z) for p in plate[:2]], r=0.03, post=2.4)
        K.rail([(*p, z) for p in plate[2:]], r=0.03, post=2.4)
    first, last = BRACES[0] - 0.6, BRACES[-1] + 0.6
    K.mat("grey")
    for u in (21.4, 23.2):
        K.ibeam((u, first, HEAD - 0.4), (u, last, HEAD - 0.4), 0.4, 0.75)
    for v in BRACES:
        K.ibeam((20.6, v, HEAD - 0.1), (23.8, v, HEAD - 0.1), 0.45, 0.6)
        K.ibeam((23.5, v, HEAD - 0.45), (31, v, SLAB), 0.42, 1.0)
        K.box((30.5, v - 0.5, SLAB), (31.4, v + 0.5, SLAB + 0.12))
        for u, top in ((21.6, HEAD - 0.7), (24.8, 7.2)):
            K.ibeam((u, v, SLAB), (u, v, top), 0.42, 0.6)
    for end, foot_v in ((first, MIDDLE - 23), (last, MIDDLE + 22.4)):  # sloping member at each end
        K.ibeam((21.4, end, HEAD - 0.4), (21.9, foot_v, SLAB), 0.45, 1.0)
    # stair tower and gangway at the south end
    u0, u1, v0, v1, top = 30.4, 35.6, 32.6, 37.2, 7.5
    levels = np.linspace(SLAB, top, 5)
    K.mat("steel")
    for u in np.linspace(u0, u1, 4):
        for v in np.linspace(v0, v1, 3):
            K.beam((u, v, SLAB), (u, v, top + 1.1), 0.06)
    for a, b in zip(levels, levels[1:]):
        for v in np.linspace(v0, v1, 3):
            K.beam((u0, v, b), (u1, v, b), 0.06)
        for u in np.linspace(u0, u1, 4):
            K.beam((u, v0, b), (u, v1, b), 0.06)
        K.beam((u0, v1, a), (u1, v1, b), 0.06)
    for k, (a, b) in enumerate(zip(levels, levels[1:])):
        ends = (u0 + 0.6, u1 - 0.6) if k % 2 else (u1 - 0.6, u0 + 0.6)
        K.stair((ends[0], v0 + 1.1, a), (ends[1], v0 + 1.1, b), 1.0)
    K.mat("steelD").box((24.5, 33.8, top - 0.1), (u1, 36.0, top))
    K.mat("steel").rail([(24.5, 33.8, top), (u0, 33.8, top)], r=0.03)
    K.rail([(24.5, 36.0, top), (u0, 36.0, top)], r=0.03)
    K.frame()


def mats(K):
    K.mat("pipeB")
    for a, b, c, d in MATS:
        a, b, c, d = V(*a), V(*b), V(*c), V(*d)
        z = height(*a) + 0.07
        rows = max(1, round(np.linalg.norm(d - a) / 1.2))
        for i in range(rows):
            p, q = a + (d - a) * (i + 0.5) / rows, b + (c - b) * (i + 0.5) / rows
            K.beam((*p, z), (*q, z), 1.12, 0.2)
    # second row of sheet piles, north of the tower
    K.mat("rust")
    a, b, n = V(333.2, 89), V(339.4, 121), 54
    d = unit(b - a)
    side = V(d[1], -d[0]) * 0.21
    line = [a + (b - a) * k / n + side * (1 if k % 4 < 2 else -1) for k in range(n + 1)]
    for p, q in zip(line, line[1:]):
        K.beam((*p, YARD), (*q, YARD), 0.05, 1.4)


def panel_wall(K, a, b, high=3.4, base=1.3):
    """Precast panels in two rows that lean on each other."""
    a, b = V(*a), V(*b)
    length = math.dist(a, b)
    d = unit(b - a)
    side = V(-d[1], d[0])
    n = round(length / 2.4)
    for k in range(n):
        p, q = a + d * (k * length / n + 0.02), a + d * ((k + 1) * length / n - 0.02)
        z = height(*p) - 0.05
        for s in (-1, 1):
            foot, head = side * s * base / 2, side * s * 0.14
            low = [p + foot, q + foot, q + foot * 0.7, p + foot * 0.7]
            top = [p + head, q + head, q + head * 0.1, p + head * 0.1]
            order = (0, 1, 2, 3) if s < 0 else (1, 0, 3, 2)
            K.hexa([(*low[i], z) for i in order] + [(*top[i], z + high) for i in order])


def walls(K):
    K.mat("concL")
    for a, b in PANEL_WALLS:
        panel_wall(K, a, b)
    for a, b in BARRIERS:
        a, b, z = V(*a), V(*b), height(*a) - 0.02
        d = unit(b - a)
        side = V(-d[1], d[0])
        rim = ((a, -1), (b, -1), (b, 1), (a, 1))
        K.hexa([(*(p + side * s * w), z + h) for w, h in ((0.3, 0), (0.13, 0.85)) for p, s in rim])
    K.mat("black")
    for a, b in zip(WINDSCREEN, WINDSCREEN[1:]):
        K.beam((*a, 1.7), (*b, 1.7), 0.08, 3.2)


def visitor_building(K):
    """Triangular roof over a room and, in the west, an open porch; behind it the yard with two dark tanks.

    Plan, roof, porch, planters and door are measured; the wall joints and the strip window are a guess."""
    z, under = height(210, 40), ROOF_Z - 0.5
    K.mat("roofP").prism(ROOF, ROOF_Z - 0.4, ROOF_Z)
    K.mat("concD").prism(ROOF, under, ROOF_Z - 0.4)
    K.mat("castG").prism(ROOM, z, under)
    for a, b in PORCH:
        K.beam((*a, (z + under) / 2), (*b, (z + under) / 2), 0.35, under - z)
    K.mat("concD")
    for a, b in zip(ROOM, ROOM[1:] + ROOM[:1]):  # joints between the wall panels
        a, b = V(*a), V(*b)
        n = round(math.dist(a, b) / 3)
        for k in range(1, n):
            p = a + (b - a) * k / n
            d = unit(b - a) * 0.02
            K.beam((*(p - d), (z + under) / 2), (*(p + d), (z + under) / 2), 0.03, under - z)
    a, b = V(*ROOM[0]), V(*ROOM[1])
    d = unit(b - a)
    K.mat("steelD").beam((*(a + d * 4.1), z + 1.05), (*(a + d * 5.1), z + 1.05), 0.12, 2.1)
    a, b = V(*PORCH[0][0]), V(*PORCH[0][1])
    K.mat("glass").beam((*(a + (b - a) * 0.15), under - 0.7), (*(a + (b - a) * 0.6), under - 0.7), 0.4, 0.5)
    # conduit, two small cameras and an aerial on the roof
    line = [(210.1, 34.9), (212.1, 38.0), (215.8, 38.4), (222.3, 39.8), (222.1, 45.2)]
    K.mat("grey").pipe([(*p, ROOF_Z + 0.08) for p in line], 0.05, 6)
    for x, y in ((210.1, 34.8), (219.1, 42.4)):
        K.tube((x, y, ROOF_Z), (x, y, ROOF_Z + 0.9), 0.05, 6)
        K.mat("white").box((x - 0.25, y - 0.18, ROOF_Z + 0.7), (x + 0.35, y + 0.18, ROOF_Z + 1.05))
        K.mat("grey")
    K.tube((216.1, 38.8, ROOF_Z), (216.1, 38.8, ROOF_Z + 2.4), 0.04, 6)
    for h in (1.6, 2.2):
        K.beam((215.4, 38.8, ROOF_Z + h), (216.8, 38.8, ROOF_Z + h), 0.04)

    for a, b in PLANTERS:
        a, b = V(*a), V(*b)
        d = unit(b - a)
        side = V(-d[1], d[0]) * 0.6
        K.mat("castG")
        for s in (-1, 1):
            K.beam((*(a + side * s), z + 0.38), (*(b + side * s), z + 0.38), 0.15, 0.76)
        for p in (a, b):
            K.beam((*(p - side), z + 0.38), (*(p + side), z + 0.38), 0.15, 0.76)
        K.mat("mud").beam((*a, z + 0.3), (*b, z + 0.3), 1.1, 0.6)
        rng = np.random.default_rng(3)
        K.mat("grass")
        for t in np.arange(0.5, math.dist(a, b) - 0.3, 0.55):  # shrubs
            p = a + d * t + side * rng.uniform(-0.4, 0.4)
            r = rng.uniform(0.22, 0.36)
            shrub = [(0, r * 0.6), (0.4, r), (0.8, r * 0.7), (1, 0.02)]
            K.lathe((*p, z + 0.55), (*p, z + 0.6 + 2.2 * r), shrub, 7)
    K.mat("grey")
    for x, y in TABLES:
        K.frame((x, y, z), -26)
        K.box((-0.9, -0.38, 0.7), (0.9, 0.38, 0.77))
        for s in (-1, 1):
            K.box((-0.9, s * 0.7 - 0.14, 0.42), (0.9, s * 0.7 + 0.14, 0.47))
            K.box((s * 0.6 - 0.05, -0.7, 0), (s * 0.6 + 0.05, 0.7, 0.42))
        K.frame()
    # painted areas without parking, and the low wall from the roof's tip to the mast
    K.mat("white")
    for corner, along_, across, n in HATCHED:
        for k in range(n):
            a = V(*corner) + V(*across) * k
            b = a + V(*along_) * min(1.0, 0.25 + 0.75 * (n - k) / n)
            K.beam((*a, height(*a) + 0.004), (*b, height(*b) + 0.004), 0.12, 0.01)
    K.mat("concL").beam((197.4, 42.1, z + 0.45), (184.4, 51.9, z + 0.45), 0.3, 0.9)

    # yard with two tanks, open towards the building
    K.mat("castG")
    for a, b in zip(TANK_YARD[1:], TANK_YARD[2:] + TANK_YARD[:1]):
        K.beam((*a, z + 1.5), (*b, z + 1.5), 0.3, 3.0)
    K.mat("steelD")
    for x, y in ((232.2, 44.6), (232.9, 40.8)):
        K.lathe((x, y, z), (x, y, z + 3.3), [(0, 1.45), (0.78, 1.45), (0.93, 1.0), (1, 0.05)], 20)
    K.mat("blue")
    for y in (39.4, 40.3):
        K.lathe((229.6, y, z), (229.6, y, z + 1.6), [(0, 0.34), (0.8, 0.34), (0.95, 0.2), (1, 0.05)], 12)
    # generator behind a leaning concrete panel
    K.frame((234.4, 35.2, z), 12)
    K.mat("dark").box((-2.0, -0.7, 0.1), (2.0, 0.7, 0.4))
    K.mat("concL").box((-1.95, -0.68, 0.4), (1.95, 0.68, 2.1))
    K.mat("steelD")
    for h in np.arange(0.7, 1.8, 0.16):
        for s in (-1, 1):
            K.box((0.7, s * 0.69 - 0.01, h), (1.8, s * 0.69 + 0.01, h + 0.08))
    K.tube((-1.2, 0, 2.1), (-1.2, 0, 2.6), 0.08, 8)
    K.mat("castG").beam((-0.2, -1.9, 1.35), (3.4, -1.9, 1.35), 0.2, 2.9, V(0, 0.42, 0.9))
    K.frame()
    # drain across the paving
    K.mat("dark")
    for a, b in (((231, 50), (246.5, 63)), ((246.5, 63), (291.5, 61.4))):
        n = round(math.dist(a, b) / 5)
        p = [V(*a) + (V(*b) - V(*a)) * k / n for k in range(n + 1)]
        for q, r in zip(p, p[1:]):
            K.beam((*q, height(*q)), (*r, height(*r)), 0.3, 0.05)
    x, y, h = MAST
    K.mat("concL").tube((x, y, z), (x, y, h), 0.42, 12, 0.2)
    K.mat("grey").beam((x - 0.9, y, h), (x + 0.9, y, h), 0.15)


def open_terrain():
    """Remove the terrain sheet where the trench is dug, if ground.py has been built."""
    hole = pit()
    sides = [(V(*a), V(*b)) for a, b in zip(hole, hole[1:] + hole[:1])]
    low, high = np.min(hole, 0), np.max(hole, 0)
    for o in list(bpy.data.objects):
        if o.type != "MESH" or not o.parent or o.parent.name != "GRP_site":
            continue
        bm = bmesh.new()
        bm.from_mesh(o.data)

        def near(f):
            x, y = [v.co.x for v in f.verts], [v.co.y for v in f.verts]
            return max(x) > low[0] and min(x) < high[0] and max(y) > low[1] and min(y) < high[1]

        if any(near(f) for f in bm.faces):
            for a, b in sides:
                d = unit(b - a)
                faces = [f for f in bm.faces if near(f)]
                parts = {e for f in faces for e in f.edges} | {v for f in faces for v in f.verts}
                bmesh.ops.bisect_plane(
                    bm, geom=faces + list(parts), plane_co=(*a, 0), plane_no=(d[1], -d[0], 0)
                )
            gone = [f for f in bm.faces if near(f) and inside(f.calc_center_median(), hole)]
            bmesh.ops.delete(bm, geom=gone, context="FACES")
            bm.to_mesh(o.data)
        bm.free()


def build():
    K = Kit("GRP_pad1")
    yard(K)
    heaps(K)
    trench(K)
    frame(K)
    mats(K)
    walls(K)
    visitor_building(K)
    open_terrain()
    return K.done()
