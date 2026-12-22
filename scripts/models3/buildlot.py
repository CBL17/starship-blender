"""The build lot south of the Megabays: streets, fenced plots, paint, parked vehicles and stored material.

Plan: RGV Aerial Photography's pictures of 12 June and 27 October 2026, laid onto the ground plane of the
site's plan. June is good to about 2 m, October to about 5 m. What stands on the plots is the state of October
where that picture shows it, else of June. Street names: the map of StarbaseTracking, 21 June 2026.
Placed one by one: stands, cranes, trailers, offices, racks. Random fill: pallets, pipes and which bay has a
car. Guesses: everything south of n = -160, which both pictures cut off. Left out: rockets and the
fabrication hall at the south end.

Coordinates are the lot's own (e, n), see site() in production_plan.py."""

import math

import numpy as np

import props
from frontage import tiles, tuft
from kit import COL, Kit, V
from production_plan import COLOURS, GROUND, LOT_YAW, site

COL.update(COLOURS)
YARD, PAINT = 0.06, 0.03  # plots above the streets, paint above what it lies on


def rect(e0, e1, n0, n1):
    return [(e0, n0), (e1, n0), (e1, n1), (e0, n1)]


# material, outline
PLOTS = {
    "ships": ("yard", [(-203, -40), (-186, -100), (-166, -118), (-166, 11), (-206, 11)]),
    "rings": ("yard", rect(-153, -114, -128, 12)),
    "tanks": ("yard", rect(-113, -72, -38, 5)),
    "farm": ("yard", rect(-70, -35, -38, 7)),
    "cranes": ("yard", rect(-113, -36, -121, -53)),
    "tent": ("yard", rect(-20, -1, -121, 1)),
    "racks": ("yard", rect(33, 96, -121, -49)),
    "south": ("yard", rect(-19, 64, -205, -140)),
    "round": ("yardSoil", rect(76, 96, -205, -140)),
    "west": ("yard", [(-150, -140), (-150, -166), (-114, -204), (-66, -256), (-36, -256), (-36, -140)]),
    "front": ("yard", [(103, 27), (119, 27), (123.5, 45), (123.5, 98), (108, 98)]),
    "north": ("yard", [(-125, 543), (-15, 543), (-47, 589), (-64, 589)]),
}
GREEN = [rect(-137, -114, 7, 10.5), rect(-68, -37, 8, 10.5)]  # strips between the fences and Remedios Ave
EMPTY = rect(41, 103, -46, 1)  # private plot
FENCES = [  # dark screens, open at the gates
    [(-166, -60), (-166, 11), (-206, 11)],
    [(-153, -20), (-153, 12), (-114, 12), (-114, -50)],
    [(-113, 5), (-72, 5), (-72, -38), (-113, -38), (-113, 5)],
    [(-55, 7), (-35, 7), (-35, -38), (-70, -38), (-70, 7), (-64, 7)],
    [(-36, -62), (-36, -121), (-113, -121), (-113, -60)],
    [(-20, -10), (-20, -121), (-6, -121)],
    [(33, 1), (33, -49)],
    [EMPTY[0], EMPTY[1], EMPTY[2], EMPTY[3], EMPTY[0]],
    [(97, -49), (97, -121)],
    [(97, -140), (97, -205)],
    [(-19, -150), (-19, -140), (50, -140)],
    [(76, -205), (76, -140), (92, -140)],
    [(-150, -166), (-150, -140), (-60, -140)],
    [(103, 27), (119, 27), (123.5, 45), (123.5, 98)],
]
LINES = [  # white edge lines of the streets
    [(-150, 14.5), (-36, 14.5)],
    [(-148, 24), (-32, 24)],
    [(-19, 6.0), (103, 6.0)],
    [(-17, 17), (108, 17)],
    [(-34, 13), (-34, -205)],
    [(-22, 5), (-22, -121)],
    [(-22, -140), (-22, -205)],
    [(-20, -123.5), (95, -123.5)],
    [(-19, -137.5), (95, -137.5)],
    [(66, -141), (66, -205)],
    [(74, -141), (74, -205)],
    [(-155, 10), (-155, -132)],
    [(-164, 10), (-164, -116)],
    [(-208, 28), (-208, 330)],
    [(-199, 34), (-199, 150)],
    [(-199, 34), (-196, 26), (-189, 21), (-168, 21), (-164, 26), (-164, 100)],
    [(-199, 102), (-164, 102)],
    [(111, -48), (111, -205)],
]
HATCHED = [  # box and distance between the lines
    (rect(-70, -37, -52, -40), 2.4),
    (rect(53, 88, -120, -105), 2.6),
    (rect(-154, -142, 27, 40), 1.6),
    (rect(23, 32, 3, 12), 1.4),
    (rect(107, 113, 4, 17), 1.6),
    (rect(-19.5, -11, -120, -108), 2.0),
]
CROSSINGS = [  # centre, length across the street, width, direction people walk in degrees
    ((-203.5, 88), 9, 3, 0),
    ((-203.5, 143), 9, 3, 0),
    ((-203.5, 205), 9, 3, 0),
    ((-28, 9), 11, 3, 0),
    ((-28, -124), 11, 3, 0),
    ((-24, -130), 12, 3, 90),
    ((-38, 19), 9, 3, 90),
]
# parking: first bay, step per bay, bays, direction of the cars, length of the lines, share taken
PARKING = [
    ((107.2, -50), (0, -2.75), 56, 0, 5.4, 0.66),
    ((-146, 77), (2.9, 0), 19, 65, 5.6, 0.75),
    ((-146, 66), (2.9, 0), 19, 65, 5.6, 0.75),
    ((-29, -58), (0, -3.0), 1, 90, 0, 1.0),
    ((-162, 6), (0, -3.0), 20, 0, 5.0, 0.10),
    ((119, -16), (0, -31), 6, 0, 0, 0.6),
    ((-201, 160), (0, 3.0), 48, 0, 5.4, 0.22),
]

# (part, e, n, direction, arguments): placed after the October picture unless marked J
THINGS = [
    # ships' plot: thrust ring stand, trailers, tanks
    ("ring_stand", -187, -9, 0, {"m": "black", "r": 6.4, "height": 4.5, "width": 1.6}),
    ("van_trailer", -172, -8, 90, {}),
    ("van_trailer", -188, -22, 0, {"length": 15}),
    ("van_trailer", -172, -45, 90, {}),
    ("tanker", -184, -52, 66, {"cab": False}),
    ("tanker", -180, -55, 66, {"cab": False}),
    ("container", -201, -5, 90, {}),
    ("container", -197, 6, 0, {"m": "steelD"}),
    # ring yard
    ("ring_stand", -141, -10, 0, {"m": "white", "r": 6.2, "height": 2.2, "width": 1.5, "gap": True}),
    ("dish", -141, -26, 0, {}),
    ("ring_stand", -141, -43, 0, {"m": "white", "r": 6.2, "height": 2.2, "width": 1.4, "gap": True}),
    ("ring_stand", -141, -58, 0, {"m": "white", "r": 6.2, "height": 2.2, "width": 1.4, "gap": True}),
    ("gantry", -141, -48, 0, {"span": 16}),
    ("gantry", -141, -61, 0, {"span": 16}),
    ("crate_row", -139, -70, 0, {"count": 6}),
    ("crate_row", -139, -76, 0, {"count": 6}),
    ("crate_row", -122, -78, 0, {"count": 4}),
    ("crate_row", -122, -66, 12, {"count": 4}),
    ("crate_row", -122, -86, 5, {"count": 4}),
    ("telehandler", -146, -88, 90, {"m": "orange"}),
    ("ring_stand", -134, -98, 0, {"m": "steelD", "r": 5.5, "height": 1.4}),  # J
    ("spider", -134, -115, 0, {}),  # J
    # tank plot
    ("container", -104, -5, 90, {"m": "tan"}),
    ("telehandler", -109, -8, 60, {"m": "orange", "reach": 8}),
    ("container", -109, -45, 0, {"m": "tan", "length": 8}),
    ("office", -110, -49, 0, {"length": 6, "width": 5}),
    # crane yard
    ("office", -101, -76, 90, {"length": 6, "width": 6}),
    ("office", -93, -76, 90, {"length": 6, "width": 6}),
    ("ring_stand", -104, -87, 0, {"m": "white", "r": 5.0, "height": 3.4, "width": 1.4}),
    ("ring_stand", -106, -99, 0, {"m": "white", "r": 6.0, "height": 3.0, "width": 1.4}),
    ("container", -96, -92, 90, {"length": 20, "height": 3.8}),
    ("office", -84, -58, 0, {"length": 9, "width": 6}),
    ("office", -73, -58, 0, {"length": 7, "width": 6}),
    ("container", -62, -60, 90, {"length": 7}),
    ("container", -59, -60, 90, {"length": 7}),
    ("container", -44, -60, 90, {"length": 7, "m": "grey"}),
    ("tanker", -46, -56, 0, {}),
    ("flatbed", -75, -78, 0, {"load": None, "cab": True}),
    ("flatbed", -74, -85, 0, {"load": None, "cab": True}),
    ("flatbed", -58, -82, 180, {"load": None, "cab": True}),
    ("crane", -53, -106, 262, {"raised": 0.10}),
    ("crane", -45, -106, 262, {"raised": 0.10}),
    ("crane", -78, -110, 200, {"raised": 0.12}),
    ("flatbed", -78, -101, 0, {"load": "grey"}),
    ("van_trailer", -52, -117, 0, {"length": 26}),
    ("telehandler", -40, -90, 95, {"m": "yellow", "reach": 9}),
    ("telehandler", -61, -103, 80, {"m": "orange"}),
    ("flatbed", -39.5, -78, 90, {"load": "red"}),
    # tent strips
    ("office", -11, -69, 0, {"length": 11, "width": 7}),
    ("container", 36, -98, 90, {"length": 6}),
    ("van_trailer", 38, -109, 0, {}),  # J
    ("flatbed", 42, -117, 0, {"load": "black", "cab": True}),  # J
    ("container", 73, -107, 0, {}),  # J
    # south plots, J
    ("flatbed", 53, -148, 80, {"load": "white", "cab": True}),
    ("ring_stand", 84, -158, 0, {"m": "black", "r": 3.2, "height": 1.6}),
    ("container", 93, -173, 0, {"length": 5}),
    ("container", 85, -173, 0, {"length": 5, "m": "orange"}),
    ("ring_stand", 32, -168, 0, {"m": "white", "r": 8.5, "height": 0.7, "width": 0.5}),
    ("container", 14, -146, 0, {"length": 12}),
    ("container", 29, -146, 0, {"length": 12, "m": "steelD"}),
    ("flatbed", 5, -196, 0, {"load": "rust"}),
    ("container", -70, -160, 0, {"length": 12}),
    ("container", -100, -190, 45, {"length": 12, "m": "blue"}),
    ("office", -62, -178, 0, {"length": 12, "width": 6}),
    ("flatbed", -60, -240, 0, {"load": "steel"}),
    # stands between the garden and the Megabays, J
    ("ring_stand", -190, 64, 0, {"m": "white", "r": 4.7, "height": 0.9, "width": 0.45}),
    ("ring_stand", -174, 63, 0, {"m": "black", "r": 4.8, "height": 0.9, "width": 0.45}),
    ("ring_stand", -185, 48, 0, {"m": "white", "r": 4.6, "height": 0.7, "width": 0.4}),
    ("ring_stand", -174, 52, 0, {"m": "black", "r": 4.6, "height": 1.6, "width": 0.6}),
    ("ring_stand", -178, 37, 0, {"m": "black", "r": 6.2, "height": 3.0, "width": 1.7}),
    ("ring_stand", -178, 78, 0, {"m": "white", "r": 4.8, "height": 0.7, "width": 0.4}),
    ("ring_stand", -180, 116, 0, {"m": "black", "r": 7.0, "height": 6.5, "width": 2.6}),
    ("crane", -174, 100, 75, {"m": "white", "boom": 26, "raised": 0.35}),
    ("spider", -134, 120, 0, {}),
    ("spider", -124, 110, 20, {}),
    ("spider", -132, 103, 0, {}),
    ("ring_stand", -133, 132, 0, {"m": "black", "r": 4.5, "height": 1.4, "width": 0.5, "legs": 3}),
    # beside the Starfactory, J
    ("van_trailer", -193, 455, 90, {}),
    ("container", -210, 344, 90, {"length": 12}),
    ("office", -189, 350, 90, {"length": 16, "width": 8}),
    ("ring_stand", -72, 572, 0, {"m": "white", "r": 5.0, "height": 0.8, "width": 0.45}),
    ("ring_stand", -46, 570, 0, {"m": "white", "r": 5.0, "height": 0.8, "width": 0.45}),
    ("van_trailer", -62, 583, 35, {}),
]

# loose material: outline, pieces per 100 m2, size, height, loads
MIXED = (*props.LOADS, "steel", "red")
PALE = ("white", "white", "white", "steel", "grey")
FILL = [
    (rect(-19, -2, -120, -2), 13, 1.5, 1.9, MIXED),
    (rect(34, 39.5, -100, -4), 9, 1.3, 1.6, MIXED),
    (rect(77, 91, -101, -68), 26, 1.5, 1.5, PALE),
    (rect(79, 91, -64, -52), 24, 1.5, 1.5, PALE),
    (rect(93, 96, -120, -52), 16, 1.3, 1.6, MIXED),
    (rect(57, 82, -118, -102), 7, 1.4, 1.5, MIXED),
    (rect(-126, -115, -118, -6), 9, 1.7, 1.5, PALE),
    (rect(-205, -192, -30, 9), 8, 1.5, 1.6, ("black", "black", "steelD", "white")),
    (rect(-186, -168, 0, 9), 7, 1.8, 1.8, ("black", "black", "steelD", "grey")),
    (rect(-111, -88, -52, -40), 7, 1.6, 1.6, MIXED),
    (rect(-85, -40, -68, -63), 9, 1.4, 1.5, MIXED),
    (rect(-60, -38, -114, -98), 3, 1.4, 1.4, MIXED),
    (rect(-18, 62, -156, -142), 9, 1.7, 1.7, MIXED),
    (rect(-18, 30, -204, -176), 6, 1.8, 1.7, MIXED),
    (rect(77, 96, -152, -141), 9, 1.4, 1.6, MIXED),
    (rect(-148, -38, -165, -142), 5, 1.7, 1.8, MIXED),
    (rect(-90, -38, -254, -205), 4, 1.8, 1.8, MIXED),
    (
        rect(109, 122, 32, 97),
        13,
        1.7,
        1.8,
        ("white", "white", "tan", "tan", "grey", "grey", "white", "steelD", "steelD", "black", "orange"),
    ),
    (rect(-122, -34, 546, 572), 11, 1.9, 1.4, PALE),
    (rect(-206, -180, 332, 372), 8, 1.6, 1.7, MIXED),
    (rect(-118, -96, 66, 82), 7, 1.6, 1.9, ("steelD", "white", "black", "grey", "red")),
]
# bundles of pipes: e, n, direction, length, count, radius, colour
BUNDLES = [
    (-128, -10, 90, 12, 5, 0.3, "white"),
    (-126, -24, 90, 12, 6, 0.3, "white"),
    (-128, -44, 90, 14, 5, 0.3, "white"),
    (-126, -56, 90, 10, 5, 0.3, "steel"),
    (-104, -47, 0, 12, 6, 0.16, "rust"),
    (-88, -48, 0, 9, 5, 0.16, "rust"),
    (-15, -40, 0, 9, 7, 0.14, "steelD"),
    (-10, -45, 0, 9, 7, 0.14, "red"),
    (-8, -100, 90, 10, 6, 0.15, "rust"),
    (45, -118.5, 0, 14, 6, 0.15, "steelD"),
    (22, -150, 0, 12, 8, 0.18, "orange"),
    (36, -152, 90, 12, 6, 0.2, "rust"),
    (45, -165, 90, 14, 7, 0.2, "steelD"),
    (0, -164, 0, 12, 8, 0.18, "steelD"),
    (-120, -152, 0, 14, 8, 0.2, "rust"),
    (-90, -178, 0, 14, 8, 0.2, "steel"),
    (116, 50, 88, 12, 6, 0.16, "steelD"),
    (113, 86, 88, 12, 6, 0.16, "rust"),
]
RACKS = [43.5, 50, 56.5, 63, 69.5]  # double rows beside the tent


class Lot:
    def __init__(s):
        s.ground, s.kit = Kit("ground"), Kit("rest")
        s.g = np.random.default_rng(53)
        s.taken = []  # e, n, radius of what already stands there

    def at(s, e, n, turn=0.0, z=YARD, kit=None):
        kit = kit or s.kit
        return kit.frame((*site(e, n), GROUND + z), LOT_YAW + turn)

    def flat(s, kit=None):
        """Lot coordinates, z = 0 on the street."""
        return s.at(0, 0, 0, 0, kit)

    def free(s, e, n, r):
        return all(math.hypot(e - a, n - b) > r + c for a, b, c in s.taken)


def within(p, ring):
    odd = False
    for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1]):
        if (y0 > p[1]) != (y1 > p[1]) and p[0] < x0 + (x1 - x0) * (p[1] - y0) / (y1 - y0):
            odd = not odd
    return odd


def floor(p):
    """Height of the ground above the street."""
    return YARD if any(within(p, ring) for _, ring in PLOTS.values()) else 0.0


def plots(L):
    K = L.flat(L.ground)
    for m, ring in PLOTS.values():
        K.mat(m).prism(ring, -0.2, YARD)
    K.mat("scrubLot").prism(EMPTY, -0.2, 0.18)
    K.mat("dry")
    for ring in GREEN:
        K.prism(ring, -0.2, 0.15)
    K = L.flat()
    g = L.g
    for _ in range(150):
        e, n = g.uniform(43, 101), g.uniform(-44, -1)
        tuft(K.mat("frGrassy" if g.random() < 0.7 else "frShrub"), e, n, 0.15, 0.6, g.uniform(0.3, 0.8), g)


def fences(L, height=2.4):
    K = L.flat()
    for line in FENCES:
        for a, b in zip(line, line[1:]):
            a, b = V(*a, 0), V(*b, 0)
            up = V(0, 0, 1)
            K.mat("black").beam(a + up * (height / 2 + 0.1), b + up * (height / 2 + 0.1), 0.06, height)
            K.mat("steelD")
            for t in np.linspace(0, 1, max(2, round(np.linalg.norm(b - a) / 3) + 1)):
                K.beam(a + (b - a) * t, a + (b - a) * t + up * (height + 0.25), 0.1)


def stroke(K, a, b, width=0.14):
    """Painted line; it follows the ground under its middle."""
    a, b = np.array(a, float), np.array(b, float)
    z = floor((a + b) / 2) + PAINT
    K.beam((*a, z - 0.03), (*b, z - 0.03), width, 0.06)


def paint(L):
    K = L.flat().mat("white")
    for line in LINES:
        for a, b in zip(line, line[1:]):
            stroke(K, a, b)
    for ring, pitch in HATCHED:
        (e0, n0), _, (e1, n1), _ = ring
        for a, b in zip(ring, ring[1:] + ring[:1]):
            stroke(K, a, b)
        for c in np.arange(e0 - (n1 - n0) + pitch, e1, pitch):  # 45 degrees, cut to the box
            t0, t1 = max(0, e0 - c), min(n1 - n0, e1 - c)
            if t1 - t0 > 0.5:
                stroke(K, (c + t0, n0 + t0), (c + t1, n0 + t1))
    for (e, n), length, width, turn in CROSSINGS:
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        for t in np.arange(-length / 2 + 0.4, length / 2, 1.1):
            p, q = np.array([e + c * t, n + s * t]), np.array([-s, c]) * width / 2
            stroke(K, p - q, p + q, 0.5)
    for (e, n), (de, dn), count, turn, length, _ in PARKING:
        c, s = math.cos(math.radians(turn)) * length / 2, math.sin(math.radians(turn)) * length / 2
        for i in range(count + 1 if length else 0):
            p = np.array([e + de * (i - 0.5), n + dn * (i - 0.5)])
            stroke(K, p - (c, s), p + (c, s), 0.12)


def things(L):
    for name, e, n, turn, options in THINGS:
        options = dict(options)
        if name in ("flatbed", "crate_row"):
            options["g"] = L.g
        K = L.at(e, n, turn, floor((e, n)))
        getattr(props, name)(K, **options)
        reach = {"ring_stand": options.get("r", 5) + 0.6, "crane": 7.5, "dish": 5.6, "spider": 5.2}
        reach = reach.get(name, max(3.2, options.get("length", 9) / 2))
        # long things are kept free with a row of circles
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        round_one = name in ("ring_stand", "dish", "spider")
        for t in (0,) if round_one else np.arange(-reach + 1.5, reach, 2):
            L.taken.append((e + c * t, n + s * t, reach if round_one else 2.0))
    for e, n, turn, length, count, r, m in BUNDLES:
        props.pipes(L.at(e, n, turn, floor((e, n))), m, length, count, r, L.g)
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        L.taken += [(e + c * t, n + s * t, 1.8) for t in np.arange(-length / 2, length / 2 + 1, 2)]


def quonset(L):
    """White arched tent in the south-east plot, J."""
    K = L.at(87, -185, 0)
    n = 12
    arch = [(5.0 * math.cos(math.pi * i / n), 5.2 * math.sin(math.pi * i / n)) for i in range(n + 1)]
    K.mat("skin").extr(arch, -7, 7, "x")
    L.taken += [(e, -185, 5.5) for e in (82, 87, 92)]


def west_side(L):
    """Low white buildings and rows of plant between the Starfactory and the wall, J."""
    K = L.flat()
    K.mat("panelW").box((-215, 405, 0), (-206, 438, 5.0))
    K.mat("roofW").box((-215.2, 404.8, 5.0), (-205.8, 438.2, 5.25))
    K.mat("panelW").box((-234, 503, 0), (-214, 521, 6.0))
    K.mat("roofW").box((-234.2, 502.8, 6.0), (-213.8, 521.2, 6.3))
    for i in range(12):
        n = 352 + 4.1 * i
        K.mat("unit").box((-214.5, n, 0.3), (-206.5, n + 1.9, 2.4))
        K.mat("steelD").box((-214.3, n + 0.1, 0), (-206.7, n + 1.8, 0.3))


def stored(L, huts):
    L.taken += huts
    for e in RACKS:
        props.pallet_rack(L.at(e, -75, 90), 49, L.g)
    for ring, density, size, top, loads in FILL:
        (e0, n0), _, (e1, n1), _ = ring
        for _ in range(int((e1 - e0) * (n1 - n0) * density / 100)):
            e, n = L.g.uniform(e0, e1), L.g.uniform(n0, n1)
            if L.free(e, n, size * 0.6) and (n < 500 or within((e, n + 2), PLOTS["north"][1])):
                turn = 90 * L.g.integers(2) + L.g.normal(0, 4)
                props.stack(L.at(e, n, turn, floor((e, n))), L.g, size, top, loads)
                L.taken.append((e, n, size * 0.42))


def cars(L):
    for (e, n), (de, dn), count, turn, _, share in PARKING:
        for i in range(count):
            p = (e + de * i, n + dn * i)
            if L.g.random() < share and L.free(*p, 0.8):
                props.car(L.at(*p, turn + 180 * (L.g.random() < 0.35), floor(p)), L.g)


def huts():
    """What buildyard.py puts on the lot, as circles to keep free."""
    from buildyard import boxes

    a = math.radians(LOT_YAW)
    out = []
    for x, y, length, width, angle, _ in boxes():
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        for t in np.arange(-length / 2, length / 2 + 0.1, 2):
            dx, dy = x + c * t - site(0, 0)[0], y + s * t - site(0, 0)[1]
            place = dx * math.cos(a) + dy * math.sin(a), -dx * math.sin(a) + dy * math.cos(a)
            out.append((*place, width / 2 + 0.4))
    return out


def build():
    L = Lot()
    plots(L)
    fences(L)
    paint(L)
    things(L)
    quonset(L)
    west_side(L)
    stored(L, huts())
    cars(L)
    objects = tiles("GRP_buildlot_ground", L.ground) + tiles("GRP_buildlot", L.kit)
    root = Kit("GRP_buildlot").done()
    for o in objects:
        o.parent = root
    return root
