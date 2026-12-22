"""Ground of the production site and the simple buildings next to the Gigabay: garage and inventory tent.

Plan: OpenStreetMap and the satellite images named in production_plan.py. Heights of the garage: RGV's
picture of 12 June 2026; the tent's ridge is OpenStreetMap's 14 m. The streets and lawns in front are in
frontage.py, the lot south of the Megabays in buildyard.py and buildlot.py. Roofs of the garage and the
office: RGV's pictures of 29 March and 12 June 2026; the depth of the garage's ramp is a guess."""

import numpy as np

from kit import COL, Kit, V
from production_plan import COLOURS, FRONTAGE_CUT, GROUND, apron, terrain_z, yaw
from props import car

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


def paving(K):
    outline = apron()
    n = len(outline)
    K.mat("paving").prism(outline, GROUND - 0.5, GROUND)
    centre = np.mean(outline, 0)
    outer = n - len(FRONTAGE_CUT)  # the rest borders on frontage.py
    toe = []
    for p in outline[:outer]:
        out = np.array(p) - centre
        x, y = np.array(p) + out / np.linalg.norm(out) * 6
        toe.append((x, y, terrain_z(x, y) - 0.2))
    K.mat("soil").add(
        [(*p, GROUND - 0.02) for p in outline[:outer]] + toe,
        [(i, i + 1, i + 1 + outer, i + outer) for i in range(outer - 1)],
    )


def garage_roof(K, w, d):
    """Top deck: level on the south half and at the west end, a ramp down to a wall on the north half."""
    x0, y0, deep = 0.36 * w, d / 2, 3.0
    top = GARAGE_TOP
    K.mat("frame").box((0, 0, 0), (w, d, top - deep - 0.5))
    K.box((0, 0, top - deep - 0.5), (w, y0, top - 0.5))
    K.box((0, y0, top - deep - 0.5), (x0, d, top - 0.5))
    K.mat("garageRoof")
    K.box((0, 0, top - 0.5), (w, y0, top))
    K.box((0, y0, top - 0.5), (x0, d, top))
    K.extr([(x0, top - deep - 0.5), (w, top - 0.5), (w, top), (x0, top - deep)], y0, d, "y")
    K.box((x0 - 0.25, y0, top - deep), (x0, d, top + 1.0))  # wall at the foot of the ramp
    K.mat("concL")
    for x in np.arange(0.13 * w, 0.88 * w, 5.4):  # low wall between the halves, in pieces
        K.box((x, y0 - 0.15, top), (x + 3.9, y0 + 0.15, top + 1.0))
    K.mat("white")
    for x in np.arange(3, w - 10, 2.75):
        K.box((x, 0.6, top), (x + 0.12, 5.6, top + 0.02))
        K.box((x, y0 - 5.6, top), (x + 0.12, y0 - 0.5, top + 0.02))
        drop = 0 if x < x0 else deep * (w - x) / (w - x0)
        if x < x0 - 1 or x > x0 + 1:
            for y in (y0 + 0.5, d - 5.6):
                K.box((x, y, top - drop - 0.05), (x + 0.12, y + 5.0, top - drop + 0.06))
    for x, y in ((0, d - 6.5), (w - 7.5, d - 7.0)):  # stair heads
        K.mat("panelW").box((x, y, top - 0.2), (x + 7, y + 6.2, top + 3.2))
        K.mat("roofW").box((x - 0.2, y - 0.2, top + 3.2), (x + 7.2, y + 6.4, top + 3.5))
    for x in np.linspace(0.12 * w, 0.9 * w, 6):
        K.mat("steelD").tube((x, y0, top), (x, y0, top + 6.5), 0.09, 6)
        K.beam((x, y0 - 1.3, top + 6.5), (x, y0 + 1.3, top + 6.5), 0.3, 0.1)
    g = np.random.default_rng(29)
    for x, y in ((12, 3), (24, 16.5), (43, 3), (91, 3), (99, 3), (100, 16), (33, 23)):
        o = V(*GARAGE[3], GROUND) + turned(V(x, y, top), yaw(GARAGE[3], GARAGE[0]))
        K.frame(o, yaw(GARAGE[3], GARAGE[0]) + 90)
        car(K, g)
    K.frame((*GARAGE[3], GROUND), yaw(GARAGE[3], GARAGE[0]))


def turned(p, angle):
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    return V(p[0] * c - p[1] * s, p[0] * s + p[1] * c, p[2])


def garage(K):
    K.frame((*GARAGE[3], GROUND), yaw(GARAGE[3], GARAGE[0]))
    w, d = np.hypot(*np.subtract(GARAGE[0], GARAGE[3])), np.hypot(*np.subtract(GARAGE[1], GARAGE[0]))
    garage_roof(K, w, d)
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
    office_roof(K)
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


def office_roof(K):
    """White membrane round a parking deck with three rows of lamps and low walls."""
    ne, nw, sw, se = (V(*p, OFFICE_TOP) for p in OFFICE)

    def at(u, v, z=0.0):
        """u: 0 at the west end to 1 at the east end; v: 0 at the street to 1 at the north side"""
        return (sw + (se - sw) * u) * (1 - v) + (nw + (ne - nw) * u) * v + V(0, 0, z)

    K.mat("roofW").prism(
        [at(*p)[:2] for p in ((0, 0), (1, 0), (1, 1), (0, 1))], OFFICE_TOP - 0.1, OFFICE_TOP + 0.06
    )
    corners = ((0.19, 0.03), (0.80, 0.03), (0.80, 0.72), (0.19, 0.72))
    K.mat("garageRoof").prism([at(*p)[:2] for p in corners], OFFICE_TOP - 0.1, OFFICE_TOP + 0.12)
    K.mat("concL")
    for a, b in zip(corners, corners[1:] + corners[:1]):
        K.beam(at(*a, 0.6), at(*b, 0.6), 0.25, 1.1)
    K.mat("white")
    for v0, v1 in ((0.05, 0.13), (0.24, 0.32), (0.34, 0.42), (0.53, 0.61), (0.63, 0.71)):
        for u in np.arange(0.21, 0.79, 0.0215):
            K.beam(at(u, v0, 0.13), at(u, v1, 0.13), 0.12, 0.03)
    for v in (0.18, 0.33, 0.62):
        for u in np.linspace(0.23, 0.77, 5):
            K.mat("steelD").tube(at(u, v), at(u, v, 5.5), 0.08, 6)
            K.beam(at(u, v - 0.02, 5.5), at(u, v + 0.02, 5.5), 0.3, 0.1)
    K.mat("panelW")
    for u, v in ((0.17, 0.80), (0.72, 0.80)):  # stair heads
        p = at(u, v)
        K.cbox(p + V(0, 0, 1.6), (7, 6, 3.2))
    g = np.random.default_rng(37)
    direction = yaw(OFFICE[2], OFFICE[3])
    for u, v in ((0.25, 0.09), (0.43, 0.38), (0.62, 0.57), (0.66, 0.57), (0.72, 0.09), (0.36, 0.66)):
        K.frame(at(u, v, 0.13) + V(0, 0, GROUND), direction + 90)
        car(K, g)
    K.frame((0, 0, GROUND))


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
    return K.done()
