"""Ground of the production site and the simple buildings next to the Gigabay: garage and inventory tent.

Plan: OpenStreetMap and the satellite images named in production_plan.py. Heights of the garage: RGV's
picture of 12 June 2026; the tent's ridge is OpenStreetMap's 14 m. Left out: the build yard south of the
Megabays with its tanks, parts and vehicles, the restaurant, the offices and the houses to the north."""

import numpy as np

from kit import COL, Kit
from production_plan import COLOURS, GROUND, apron, terrain_z, yaw

COL.update(COLOURS)
OFFICE = [(-2108.2, -1762.0), (-2263.6, -1813.6), (-2241.6, -1880.9), (-2123.7, -1842.6)]
OFFICE_TOP = 19.0
GARAGE = [(-2133.7, -2473.1), (-2120.6, -2436.3), (-2225.3, -2399.6), (-2238.5, -2436.4)]
GARAGE_TOP = 14.0
MURAL = [  # colour, thickness, outline as fractions of the wall's length and height; traced roughly by eye
    ("teal", 0.16, [(0, 0), (0.33, 0), (0.29, 0.35), (0.22, 0.62), (0.12, 0.75), (0.06, 1), (0, 1)]),
    (
        "maroon",
        0.20,
        [(0.24, 0), (0.62, 0), (0.80, 0.42), (0.93, 0.80), (0.74, 0.55), (0.52, 0.30), (0.33, 0.62)],
    ),
    (
        "navy",
        0.24,
        [(0.36, 0.30), (0.45, 0.24), (0.58, 0.40), (0.64, 0.66), (0.58, 0.84), (0.46, 0.80), (0.37, 0.55)],
    ),
]
TENT = ((-2235.2, -2467.6), (-2276.2, -2581.1))  # west side, north end to south end
TENT_WIDTH, TENT_EAVE, TENT_RIDGE = 36.0, 5.0, 14.0
VERGE = [  # lawn between the Starfactory and the highway
    (-2050, -2290),
    (-2029, -2283),
    (-1975, -2125),
    (-1958, -2067),
    (-1944, -2003),
    (-1922, -1874),
    (-1920, -1832),
    (-1950, -1845),
    (-1962, -1990),
    (-1978, -2062),
    (-1992, -2110),
]
LOT = [(-2190, -2472), (-2210, -2520), (-2152, -2542), (-2130, -2495)]
STREET = [(-1905, -1801), (-2255, -1912)]


def paving(K):
    # layers differ by 0.2 m or more: thinner ones flicker when seen from a kilometre away
    outline = apron()
    n = len(outline)
    K.mat("paving").prism(outline, GROUND - 0.5, GROUND)
    centre = np.mean(outline, 0)
    toe = []
    for p in outline:
        out = np.array(p) - centre
        x, y = np.array(p) + out / np.linalg.norm(out) * 6
        toe.append((x, y, terrain_z(x, y) - 0.2))
    K.mat("soil").add(
        [(*p, GROUND - 0.02) for p in outline] + toe,
        [(i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)],
    )
    K.mat("dry")
    for area in (VERGE, LOT):
        K.prism(area, GROUND, GROUND + 0.25)
    a, b = (np.array([*p, GROUND + 0.1]) for p in STREET)
    side = np.array([a[1] - b[1], b[0] - a[0], 0]) / np.linalg.norm(b - a)
    K.mat("road")
    for o in (-7, 7):
        K.beam(a + side * o, b + side * o, 9, 0.2)


def garage(K):
    K.frame((*GARAGE[3], GROUND), yaw(GARAGE[3], GARAGE[0]))
    w, d = np.hypot(*np.subtract(GARAGE[0], GARAGE[3])), np.hypot(*np.subtract(GARAGE[1], GARAGE[0]))
    K.mat("frame").box((0, 0, 0), (w, d, GARAGE_TOP - 0.5))
    K.mat("garageRoof").box((0, 0, GARAGE_TOP - 0.5), (w, d, GARAGE_TOP))
    K.mat("louvre")
    for a, b in (
        ((0, 0), (w, 0.3)),
        ((0, d - 0.3), (w, d)),
        ((0, 0.3), (0.3, d - 0.3)),
        ((w - 0.3, 0.3), (w, d - 0.3)),
    ):
        K.box((*a, GARAGE_TOP), (*b, GARAGE_TOP + 1.1))
    # east end and north side: open decks behind groups of upright louvres
    K.mat("garageRoof")
    for z in (3.6, 7.0, 10.4):
        K.box((w, 0, z), (w + 0.1, d - 9, z + 0.9))
        K.box((8, d, z), (w - 8, d + 0.1, z + 0.9))
    K.mat("louvre")
    for y in np.arange(0.2, d - 9.5, 0.45):
        if y % 9 > 3.4:
            K.box((w + 0.1, y, 0.6), (w + 0.4, y + 0.25, GARAGE_TOP + 1.1))
    for x in np.arange(8, w - 8, 0.45):
        if x % 9 > 3.4:
            K.box((x, d + 0.1, 0.6), (x + 0.25, d + 0.4, GARAGE_TOP + 1.1))
    K.mat("navy")
    K.box((w - 8, d, 0.5), (w, d + 0.3, GARAGE_TOP + 1.1))
    K.box((0, d, 0.5), (8, d + 0.3, GARAGE_TOP + 1.1))
    K.mat("white").prism([(w, d - 9), (w + 5, d - 9), (w + 5, d), (w, d)], 0, [17, 12, 12, 17])  # stair tower
    # the mural, reduced to its colour fields: south side, running round the west end
    K.mat("sandstone").box((0, -0.12, 0.8), (w, 0, GARAGE_TOP + 1.1))
    K.mat("teal").box((-0.12, 0, 0.8), (0, d, GARAGE_TOP + 1.1))
    for m, depth, shape in MURAL:
        K.mat(m).extr([(x * w, 0.8 + z * (GARAGE_TOP + 0.3)) for x, z in shape], -depth, -0.1, "y")


def office(K):
    """Office and parking block north of the street: glass west end, warm slatted south side."""
    K.frame((0, 0, GROUND))
    top = OFFICE_TOP - 1.2
    K.mat("panelW").prism(OFFICE, top, OFFICE_TOP - 0.3)
    K.mat("garageRoof").prism(OFFICE, OFFICE_TOP - 0.3, OFFICE_TOP)  # the roof is a parking deck
    K.mat("white").prism(OFFICE, 0, 0.6)
    for i, (a, b) in enumerate(zip(OFFICE, OFFICE[1:] + OFFICE[:1])):
        a, b = np.array([*a, 0.0]), np.array([*b, 0.0])
        d = (b - a) / np.linalg.norm(b - a)
        inward = np.array([-d[1], d[0], 0])
        length = np.linalg.norm(b - a)

        def band(name, z0, z1, depth, thick=0.4):
            middle = inward * (depth + thick / 2) + np.array([0, 0, (z0 + z1) / 2])
            K.mat(name).beam(a + middle, b + middle, thick, z1 - z0)

        K.mat("white")
        K.beam(a + [0, 0, OFFICE_TOP + 0.4], b + [0, 0, OFFICE_TOP + 0.4], 0.5, 0.9)
        if i == 1:  # west end: one sheet of blue glass over a brick base with white columns
            band("officeGlass", 4.0, top, 0.0)
            band("white", 3.6, 4.0, -0.3, 1.2)
            band("brick", 0.6, 3.6, 2.2)
            K.mat("white")
            for t in np.linspace(0.6, length - 0.6, 9):
                p = a + d * t + inward * 0.6
                K.beam(p + [0, 0, 0.6], p + [0, 0, 3.6], 0.9, 0.9)
            continue
        band("officeGlass", 0.6, 4.0, 1.0)
        for k in range(1, 5):  # brick bands with a set-back window strip under each
            z = 0.6 + 3.45 * k
            band("officeGlass", z - 0.1, z + 1.5, 0.9)
            band("brick", z + 1.5, min(z + 3.4, top), 0.2)
        if i == 2:  # white fins at both ends of the street side
            K.mat("white")
            for t in (0.8, length - 0.8):
                K.beam(
                    a + d * t + [0, 0, 0.6], a + d * t + [0, 0, OFFICE_TOP + 0.8], 1.6, 1.0, up=tuple(inward)
                )
    # plant on the roof next to the glass end
    K.frame((*OFFICE[2], GROUND + OFFICE_TOP), yaw(OFFICE[2], OFFICE[1]))
    K.mat("unit")
    for x, y, a, b, h in (
        (12, -9, 9, 5, 2.6),
        (26, -10, 7, 6, 3.2),
        (40, -9, 5, 4, 2.2),
        (54, -10, 6, 5, 2.8),
    ):
        K.box((x, y, 0), (x + a, y + b, h))
    K.frame()


def palms(K):
    a, b = (np.array(p, float) for p in STREET)
    d = (b - a) / np.linalg.norm(b - a)
    side = np.array([-d[1], d[0]])
    rng = np.random.default_rng(4)
    for t in np.arange(30, np.linalg.norm(b - a) - 25, 13):
        for o in (0, 14, -14):
            x, y = a + d * (t + rng.uniform(-1.5, 1.5)) + side * o
            z, h = GROUND, rng.uniform(6, 8)
            K.mat("pipeB").tube((x, y, z), (x, y, z + h), 0.22, 6, 0.16)
            K.mat("palm")
            for k in range(9):
                w = k * 0.698 + rng.uniform(-0.2, 0.2)
                c, s = np.cos(w), np.sin(w)
                p = [
                    (x, y, z + h),
                    (x + 1.4 * c, y + 1.4 * s, z + h + 0.5),
                    (x + 2.6 * c, y + 2.6 * s, z + h - 0.6),
                ]
                K.beam(p[0], p[1], 0.45, 0.06)
                K.beam(p[1], p[2], 0.4, 0.06)


def tent(K):
    K.frame((*TENT[0], GROUND), yaw(*TENT))
    length, half = np.hypot(*np.subtract(TENT[1], TENT[0])), TENT_WIDTH / 2
    line = [(0, 0), (0, TENT_EAVE), (6, 9.4), (12, 12.3), (half, TENT_RIDGE)]
    profile = line + [(TENT_WIDTH - y, z) for y, z in line[-2::-1]]
    K.mat("skin").extr(profile, 0, length, "x")
    K.mat("steelD")
    for x in np.linspace(0, length, 21):  # frames that show through the skin
        for (y0, z0), (y1, z1) in zip(profile, profile[1:]):
            K.beam((x, y0, z0 + 0.02), (x, y1, z1 + 0.02), 0.18, 0.1)
    K.mat("cream")
    drop = (TENT_RIDGE - 12.3) / (half - 12)  # slope of the top roof panels
    for s in (-1, 1):
        y, z = half + s * 2.0, TENT_RIDGE - 2.0 * drop + 0.16
        K.beam((0, y, z), (length, y, z), 4.1, 0.16, up=(0, s * drop, 1))


def build():
    K = Kit("GRP_production")
    paving(K)
    garage(K)
    tent(K)
    office(K)
    palms(K)
    return K.done()
