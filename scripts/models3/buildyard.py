"""Fixed parts of the build lot south of the Megabays: water tank, nitrogen tank farm, small buildings,
carport and the restaurant's garden. Streets, plots, fences and equipment are in buildlot.py.

Plan: OpenStreetMap (small buildings from work/sat/build_yard.json) and the satellite image of November
2025; shapes from RGV Aerial Photography's picture of 12 June 2026. Heights are estimates by eye, except
the tents and sheds that OpenStreetMap gives. Garden and patio: RGV's picture of 29 March 2026, straight down.
Its picture of 27 October 2026 shows only the eastern of the two water tanks that were there in June."""

import json
import math

import numpy as np

from frontage import leaves, palm
from kit import COL, Kit, V, unit
from production_plan import APRON_WEST, COLOURS, GROUND, LOT_YAW, ROOT, highway, offset, site
from village import tree

COL.update(COLOURS)
WATER_TANKS = [(-2321.2, -2467.5)]
FUEL_TANKS = [(-2328.4, -2602.5, 4.6, 4.0), (-2339.9, -2598.5, 4.6, 4.0)]  # OpenStreetMap height
FUEL_TANKS += [(-2317.6, -2588.6, 2.4, 6.0), (-2319.9, -2594.9, 2.4, 6.0)]
CRYO_TANK = ((-2307.9, -2476.4), (-2299.1, -2452.3))  # long horizontal tank
CRYO_ORIGIN, CRYO_YAW = (-2291.0, -2477.1), 70.0
CARPORT = ((-2152.6, -2542.0), (-2205.5, -2691.0))
GARDEN = [(-2350, -2378), (-2296, -2394), (-2304, -2415), (-2356, -2399)]
RESTAURANT_LAWN = [(-2292, -2380), (-2258, -2376), (-2247, -2400), (-2262, -2430), (-2300, -2420)]
RESTAURANT = [  # centre, length, width, direction, eaves, ridge
    ((-2283.2, -2404.0), 19.0, 8.0, 107, 3.2, 4.2, "darkRoof"),
    ((-2266.4, -2406.0), 15.5, 8.0, 21, 3.4, 6.4, "tile"),
    ((-2278.2, -2416.6), 16.5, 7.0, 164, 3.2, 5.8, "tile"),
]
PALMS = [(e, 47.5) for e in range(-134, -82, 6)] + [(e, 25.0) for e in range(-134, -82, 6)]
PALMS += [(-80, 28), (-79, 34), (-79, 40)]
SHADE_TREES = [(-46, 29, 5.0), (-37, 34, 4.6), (-49, 71, 4.2), (-40, 50, 3.4)]  # e, n, radius; March 2026
PATIO = [(-80, 29), (-68, 29), (-68, 58), (-80, 58)]


def gable(K, centre, length, width, angle, eaves, ridge, m, wall="white"):
    K.frame((*centre, GROUND), angle)
    a, b = length / 2, width / 2
    K.mat(wall).extr([(-b, 0), (b, 0), (b, eaves), (0, ridge), (-b, eaves)], -a, a, "x")
    for s in (-1, 1):
        lo, hi = V(0, s * (b + 0.5), eaves - 0.05), V(0, 0, ridge + 0.2)
        along = V(a + 0.5, 0, 0)
        q = [lo - along, lo + along, hi + along, hi - along]
        K.mat(m).slab(q if s < 0 else q[::-1], 0.2)
    K.frame()


def boxes():
    with open(ROOT + "/work/sat/build_yard.json") as f:
        return json.load(f)["boxes"]


def small_buildings(K):
    with open(ROOT + "/work/sat/build_yard.json") as f:
        data = json.load(f)
    COL.update({f"hut{i}": c for i, c in enumerate(data["colours"])})
    for i, (x, y, length, width, angle, colour) in enumerate(data["boxes"]):
        K.frame((x, y, GROUND), angle)
        height = 2.9 if width < 4 else min(3.4 + 0.12 * width, 5.0)
        a, b = length / 2, width / 2
        K.mat(("white", "grey", "tan")[i % 3]).box((-a, -b, 0.3), (a, b, height))
        K.mat("steelD").box((-a, -b, 0), (a, b, 0.3))
        K.mat(f"hut{colour}").box((-a - 0.15, -b - 0.15, height), (a + 0.15, b + 0.15, height + 0.2))
        K.mat("dark")
        K.box((-a * 0.6, -b - 0.06, 0.3), (-a * 0.6 + 0.95, -b, 2.4))
        for x0 in np.arange(-a * 0.6 + 2.2, a - 1.6, 3.2):
            K.box((x0, -b - 0.05, 1.3), (x0 + 1.2, -b, 2.2))
    K.frame()


def round_tank(K, x, y, r, height):
    K.mat("concL").tube((x, y, GROUND), (x, y, GROUND + 0.3), r + 0.5, 40)
    K.mat("tankW").lathe((x, y, GROUND + 0.3), (x, y, GROUND + height), [(0, r), (0.94, r), (1, 0.4)], 40)
    K.mat("grey")
    for z in np.arange(2.4, height * 0.93, 2.4):
        K.tube((x, y, GROUND + z), (x, y, GROUND + z + 0.08), r + 0.05, 40)
    K.mat("steelD").ladder((x + r + 0.3, y, GROUND), height * 0.95, d=(0, 1))


def tanks(K):
    for x, y in WATER_TANKS:
        round_tank(K, x, y, 6.8, 13.0)
        a = np.linspace(0, 2 * math.pi, 25)
        z = GROUND + 12.4
        K.mat("steel").rail([(x + 6.7 * math.cos(t), y + 6.7 * math.sin(t), z) for t in a], post=3, mid=1)
    for x, y, r, height in FUEL_TANKS:
        round_tank(K, x, y, r, height)
    a, b = CRYO_TANK
    K.mat("tankW").tank((*a, GROUND + 2.6), (*b, GROUND + 2.6), 1.6)
    K.mat("concD")
    for t in (0.2, 0.8):
        x, y = np.array(a) + (np.array(b) - a) * t
        K.cbox((x, y, GROUND + 0.7), (2.4, 2.4, 1.4))
    # upright tanks and finned vaporisers next to them
    K.frame((*CRYO_ORIGIN, GROUND), CRYO_YAW)
    K.mat("concL").box((-3, -8, 0), (30, 7, 0.25))
    for i in range(4):
        x = 15 + 3.9 * i
        K.mat("tankW").tank((x, 3.4, 1.0), (x, 3.4, 10.5), 1.35)
        K.mat("steelD")
        for t in (0.5, 2.6, 4.7):
            p = (x + math.cos(t) * 1.1, 3.4 + math.sin(t) * 1.1)
            K.beam((*p, 0.2), (*p, 2.0), 0.18)
    K.mat("steel")
    for i in range(6):
        for j in range(2):
            x, y = 1 + 3.2 * i, -2.0 - 3.4 * j
            for k in range(6):
                K.box((x, y + 0.42 * k, 0.8), (x + 2.2, y + 0.42 * k + 0.12, 6.2))
            K.box((x, y, 0.3), (x + 2.2, y + 2.3, 0.8))
    K.mat("white")
    for y in (0.6, 1.0):
        K.pipe([(0, y, 0.7), (28, y, 0.7)], 0.13)
    K.frame()


def carport(K):
    a, b = (V(*p, GROUND) for p in CARPORT)
    d = unit(b - a)
    side = V(-d[1], d[0], 0)
    n = 30
    K.mat("steelD")
    for i in range(n + 1):
        p = a + (b - a) * i / n
        K.beam(p - side * 2.6, p - side * 2.6 + V(0, 0, 3.4), 0.25)
        K.beam(p - side * 3.2 + V(0, 0, 3.4), p + side * 3.2 + V(0, 0, 3.0), 0.2, 0.3)
    K.mat("carport").beam(a + V(0, 0, 3.5), b + V(0, 0, 3.5), 6.8, 0.2)


def garden(K):
    K.mat("lawn")
    for area in (GARDEN, RESTAURANT_LAWN):
        K.prism(area, GROUND, GROUND + 0.25)
    for r in RESTAURANT:
        gable(K, *r)
    K.mat("patio").prism([site(*p) for p in PATIO], GROUND, GROUND + 0.33)
    g = np.random.default_rng(17)
    for i in range(12):  # tables with benches
        x, y = site(-77.5 + 3.8 * (i % 3), 32 + 6.5 * (i // 3))
        K.frame((x, y, GROUND + 0.33), LOT_YAW)
        K.mat("tan").box((-0.9, -0.4, 0.7), (0.9, 0.4, 0.78))
        K.box((-0.9, -0.95, 0.4), (0.9, -0.65, 0.46))
        K.box((-0.9, 0.65, 0.4), (0.9, 0.95, 0.46))
        K.mat("steelD").box((-0.1, -0.8, 0), (0.1, 0.8, 0.7))
    K.frame()
    for e, n in PALMS:
        palm(K, *site(e + g.uniform(-0.6, 0.6), n), GROUND + 0.2, g)
    for e, n, r in SHADE_TREES:
        x, y = site(e, n)
        tree(K, x, y, GROUND, r * 0.62, r * 1.35, g)
        for _ in range(9):  # clumps of foliage round the crown
            d = V(*g.normal(size=2), 0)
            c = V(x, y, GROUND + r * g.uniform(0.7, 1.1)) + unit(d) * r * g.uniform(0.2, 0.62)
            leaves(K, c, V(r * 0.45, r * 0.45, r * 0.33), 150, g, 0.5)


def fence(K, line, height=2.4, post=3.0):
    for a, b in zip(line, line[1:]):
        a, b = V(*a, GROUND), V(*b, GROUND)
        K.mat("black").beam(a + V(0, 0, height / 2 + 0.1), b + V(0, 0, height / 2 + 0.1), 0.06, height)
        K.mat("steelD")
        for t in np.linspace(0, 1, max(2, round(np.linalg.norm(b - a) / post) + 1)):
            K.beam(a + (b - a) * t, a + (b - a) * t + V(0, 0, height + 0.25), 0.1)


def build():
    K = Kit("GRP_buildyard")
    small_buildings(K)
    tanks(K)
    carport(K)
    garden(K)
    west = offset(APRON_WEST[2:], [3.0] * (len(APRON_WEST) - 2))
    fence(K, west, 2.0, 4.0)
    # in front of the Gigabay, open at the driveways
    edge = offset(highway(), [-11.5] * len(highway()))
    for y0, y1 in ((-2345, -2285),):
        fence(K, [p for p in edge if y0 < p[1] < y1 and p[0] < -1950])
    return K.done()
