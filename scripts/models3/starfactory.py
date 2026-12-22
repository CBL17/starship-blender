"""Starfactory: the low production hall, the taller strip along the highway and the office wing.

Plan: OpenStreetMap. Roof steps: RGV Aerial Photography, 12 June and 27 October 2026. Rooftop units:
found in a satellite image of November 2025, with the lean of the picture taken off (about 2 m). Guesses:
the glazing height on the highway side, and the plain interior-less shell."""

import math

import numpy as np

from kit import COL, Kit, V, unit
from production_plan import COLOURS, GROUND, site

COL.update(COLOURS)
LOW, STRIP, HIGH, ANNEX = 14.7, 22.5, 26.3, 14.3  # roof heights above the ground
APEX, STEP, VALLEY = (-2017.1, -1858.5), (-2045.9, -2021.9), (-2026.1, -2030.7)
SOUTH_STEP, SOUTH_VALLEY, SOUTH_EAST = (-2137.0, -2281.4), (-2115.7, -2288.7), (-2071.3, -2304.1)
SCREEN = (-2100.8, -2177.4)  # from here south a parapet screen stands on the step
# all outlines run counter-clockwise
HALL = [
    (-2019.2, -1866.0),
    (-2087.3, -1891.2),
    (-2069.7, -1942.0),
    (-2079.3, -1968.9),
    (-2219.3, -1919.8),
    (-2309.7, -2173.1),
    (-2317.7, -2195.5),
    (-2329.1, -2191.5),
    (-2336.2, -2211.4),
    (-2307.4, -2221.5),
    SOUTH_STEP,
    STEP,
]
MIDDLE = [STEP, SOUTH_STEP, SOUTH_VALLEY, VALLEY]
EAST_SIDE = [
    SOUTH_EAST,
    (-2064.2, -2283.3),
    (-2002.6, -2102.4),
    (-1996.0, -2082.1),
    (-1990.0, -2061.8),
    (-1984.5, -2040.6),
    (-1979.0, -2014.9),
    (-1974.2, -1990.6),
    (-1958.7, -1906.2),
    APEX,
]
TALL = [STEP, VALLEY, SOUTH_VALLEY, *EAST_SIDE]
SIDE_HALL = [
    (-2248.3, -2001.0),
    (-2274.1, -1991.9),
    (-2289.0, -2033.9),
    (-2282.7, -2036.1),
    (-2288.6, -2052.8),
    (-2269.1, -2059.3),
]
GREY_ROOF = [
    (-2219.3, -1919.8),
    (-2311.0, -2173.0),
    (-2236.0, -2199.0),
    (-2150.0, -1944.0),
]  # bare metal part
WORN = [(-82, 408), (-7, 408), (-7, 532), (-82, 532)]  # weathered field of the hall roof, June; lot's grid
# rooftop units: x, y, 1 = large
# fmt: off
CREASES = [  # drainage folds of the hall roof, from the October picture
    [(-2253.2, -2240.1), (-2237.6, -2200.4), (-2197.0, -2196.8), (-2163.0, -2208.4), (-2122.3, -2218.3)],
    [(-2180.9, -2258.2), (-2163.0, -2208.4), (-2150.0, -2170.0)],
]
POOL = [(-2024.4, -1872.2), (-2025.9, -1883.2), (-2032.2, -1882.3), (-2037.1, -1875.5)]  # blue roof terrace
COURT = [(-2048.2, -1878.7), (-2062.6, -1882.8), (-2057.5, -1894.3), (-2042.9, -1888.1)]
PIPES = ((-2211.0, -2217.0), (-2223.5, -2212.8))
UNITS = [
    (-2063, -1907, 0), (-2057, -1906, 0), (-2068, -1909, 0), (-2051, -1932, 0), (-2209, -1939, 0),
    (-2022, -1942, 0), (-2186, -1947, 0), (-2163, -1956, 0), (-1984, -1955, 0), (-2063, -1960, 1),
    (-1978, -1956, 0), (-2140, -1964, 0), (-2034, -1969, 0), (-2117, -1973, 0), (-2016, -1976, 1),
    (-2094, -1981, 0), (-2230, -1996, 1), (-2000, -1995, 0), (-2207, -2004, 1), (-2184, -2012, 1),
    (-2082, -2018, 0), (-2161, -2021, 1), (-2059, -2026, 0), (-2138, -2030, 1), (-2012, -2028, 0),
    (-2027, -2032, 0), (-2034, -2033, 0), (-2115, -2039, 1), (-2018, -2039, 0), (-2092, -2046, 1),
    (-2170, -2050, 0), (-2250, -2054, 0), (-2069, -2054, 1), (-2147, -2059, 0), (-2264, -2062, 0),
    (-2227, -2062, 0), (-2044, -2061, 1), (-2125, -2067, 0), (-2266, -2068, 0), (-2088, -2069, 0),
    (-2029, -2068, 1), (-2204, -2070, 0), (-2102, -2075, 0), (-2270, -2080, 0), (-2079, -2084, 0),
    (-2275, -2091, 0), (-2054, -2090, 0), (-2038, -2097, 0), (-2279, -2103, 0), (-2192, -2108, 1),
    (-2283, -2114, 0), (-2169, -2116, 1), (-2039, -2115, 0), (-2147, -2125, 1), (-2287, -2126, 0),
    (-2123, -2133, 1), (-2043, -2129, 0), (-2291, -2137, 0), (-2101, -2142, 1), (-2047, -2140, 0),
    (-2295, -2149, 0), (-2075, -2148, 1), (-2054, -2157, 1), (-2299, -2160, 0), (-2211, -2165, 0),
    (-2058, -2169, 1), (-2189, -2173, 0), (-2166, -2181, 0), (-2080, -2183, 0), (-2143, -2190, 0),
    (-2064, -2186, 0), (-2309, -2194, 0), (-2222, -2195, 1), (-2301, -2198, 0), (-2200, -2202, 1),
    (-2067, -2197, 0), (-2278, -2206, 0), (-2094, -2205, 0), (-2177, -2210, 1), (-2255, -2214, 0),
    (-2154, -2220, 1), (-2074, -2215, 0), (-2245, -2220, 0), (-2231, -2223, 0), (-2209, -2231, 0),
    (-2080, -2232, 1), (-2105, -2234, 1), (-2186, -2239, 0), (-2084, -2243, 1), (-2163, -2248, 0),
    (-2088, -2255, 0), (-2115, -2262, 0), (-2091, -2264, 0), (-2094, -2274, 0), (-2111, -2280, 0),
]
# fmt: on


def edge_strip(K, a, b, z0, z1, out=0.0, thick=0.4):
    """Upright panel on the wall line a->b of an outline (counter-clockwise), its face `out` proud."""
    a, b = V(*a, 0), V(*b, 0)
    d = unit(b - a)
    n = V(d[1], -d[0], 0)
    middle = n * (out - thick / 2) + V(0, 0, (z0 + z1) / 2)
    K.beam(a + middle, b + middle, thick, z1 - z0)


def parapet(K, line, z, h=0.9):
    for a, b in zip(line, line[1:]):
        edge_strip(K, a, b, z, z + h)


def roof(K, outline, z, m):
    K.mat(m).prism(outline, z - 0.4, z)


def hall(K):
    K.mat("panelW").prism(HALL, 0, LOW - 0.4)
    roof(K, HALL, LOW, "roofW")
    roof(K, GREY_ROOF, LOW + 0.25, "roofG")
    K.mat("roofWorn").prism([site(*p) for p in WORN], LOW - 0.1, LOW + 0.06)
    K.mat("panelW")
    parapet(K, HALL[:8], LOW)
    parapet(K, HALL[7:11], LOW, 1.4)
    K.prism(SIDE_HALL, 0, ANNEX - 0.4)
    roof(K, SIDE_HALL, ANNEX, "roofW")
    # seams of the metal roof
    a, b, c, d = (V(*p, LOW + 0.3) for p in GREY_ROOF)
    K.mat("roofG")
    for t in np.linspace(0, 1, 6)[1:-1]:
        K.beam(a + (d - a) * t, b + (c - b) * t, 0.3, 0.25)
    # raised, braced parapet between the Gigabay and the yard
    w = unit(V(-2307.4, -2221.5, 0) - V(*SOUTH_STEP, 0))
    p, q = V(*SOUTH_STEP, 0), V(*SOUTH_STEP, 0) + w * 46
    K.mat("white")
    for z in (LOW + 1.4, LOW + 4.2):
        K.beam(p + V(0, 0, z), q + V(0, 0, z), 0.45)
    for i in range(12):
        s, t = p + (q - p) * i / 12, p + (q - p) * (i + 1) / 12
        lo, hi = V(0, 0, LOW + 1.4), V(0, 0, LOW + 4.2)
        K.beam(s + lo, s + hi, 0.3)
        K.beam(s + (lo if i % 2 else hi), t + (hi if i % 2 else lo), 0.3)
    K.beam(q + V(0, 0, LOW), q + V(0, 0, LOW + 4.2), 0.45)


def highway_side(K):
    K.mat("panelW").prism(MIDDLE, 0, STRIP - 0.4)
    roof(K, MIDDLE, STRIP, "roofW")
    K.mat("clad").prism(TALL, 0, HIGH - 0.4)
    roof(K, TALL, HIGH, "roofW")
    K.mat("clad")
    parapet(K, [*EAST_SIDE, STEP], HIGH, 0.6)
    line = [SOUTH_VALLEY, *EAST_SIDE]
    for a, b in zip(line, line[1:]):
        K.mat("white")
        edge_strip(K, a, b, 0, 3.0, 0.1)
        if a != SOUTH_VALLEY:
            K.mat("bandGlass")  # flush panes: their joints are in the texture
            edge_strip(K, a, b, 3.0, 7.5, 0.05)
    # dark trim on the edges of the roof steps, as in the pictures
    K.mat("steelD")
    for a, b, z in ((STEP, VALLEY, HIGH), (VALLEY, SOUTH_VALLEY, HIGH), (STEP, SCREEN, STRIP)):
        K.beam((*a, z + 0.1), (*b, z + 0.1), 0.35, 0.3)
    # screen on the step, braced from the highway side
    a, b = V(*SCREEN, 0), V(*SOUTH_STEP, 0)
    d = unit(b - a)
    side = V(-d[1], d[0], 0)  # towards the highway
    K.mat("panelW")
    edge_strip(K, SCREEN, SOUTH_STEP, STRIP, HIGH + 1.4)
    K.mat("steel")
    for t in np.arange(3, math.dist(SCREEN, SOUTH_STEP), 6):
        p = a + d * t
        K.beam(p + side * 4 + V(0, 0, STRIP), p + V(0, 0, HIGH + 0.6), 0.16)


def roof_height(p):
    return next(
        (h for poly, h in ((TALL, HIGH), (MIDDLE, STRIP), (SIDE_HALL, ANNEX)) if within(p, poly)), LOW
    )


def off_the_steps(p, wide, length):
    """The nearest place across the building where a whole unit (and 0.4 m) fits on the roof under p."""
    side = V(-wide[1], wide[0], 0)
    for shift in sorted(np.arange(-6, 6.1, 0.25), key=abs):
        q = p + wide * shift
        corners = [q + wide * i * (length / 2 + 0.4) + side * j * 1.65 for i in (-1, 1) for j in (-1, 1)]
        if all(roof_height(c[:2]) == roof_height(p[:2]) for c in corners):
            return q
    raise ValueError(f"no room for the rooftop unit at {p}")


def units(K):
    wide = unit(V(91.3, -31.7, 0))  # they stand along the building's short axis
    for x, y, large in UNITS:
        length, height = (7.0, 2.5) if large else (3.8, 1.7)
        z = roof_height((x, y))
        x, y, _ = off_the_steps(V(x, y, 0), wide, length)
        a = V(x, y, z) - wide * length / 2
        b = V(x, y, z) + wide * length / 2
        up = V(0, 0, 0.4 + height / 2)
        K.mat("unit").beam(a + up, b + up, 2.5, height)
        K.mat("steelD")
        for t in (0.15, 0.85):
            p = a + (b - a) * t
            K.beam(p + V(0, 0, 0.2), p + wide * 0.3 + V(0, 0, 0.2), 2.3, 0.4)
        top = V(0, 0, 0.4 + height)
        for i in range(3):
            p = a + wide * (0.8 + 1.1 * i) + top
            K.mat("black").tube(p, p + V(0, 0, 0.15), 0.42, 10)


def fittings(K):
    """Wall ribs, gutters, dock doors, roof folds, vents and the roof terrace."""
    K.mat("steelD")
    for line in CREASES:
        for a, b in zip(line, line[1:]):
            K.beam((*a, LOW + 0.1), (*b, LOW + 0.1), 0.35, 0.3)
    walls = [(HALL[i], HALL[i + 1], LOW) for i in (0, 1, 2, 3, 4, 7, 9)]
    walls += [(SIDE_HALL[i], SIDE_HALL[i + 1], ANNEX) for i in range(5)]
    for a, b, top in walls:
        a, b = V(*a, 0), V(*b, 0)
        d = unit(b - a)
        out = V(d[1], -d[0], 0)
        length = np.linalg.norm(b - a)
        K.mat("roofG")
        for t in np.arange(1.5, length, 3.0):
            p = a + d * t + out * 0.04
            K.beam(p, p + V(0, 0, top - 0.3), 0.12)
        K.beam(a + out * 0.2 + V(0, 0, top - 0.1), b + out * 0.2 + V(0, 0, top - 0.1), 0.3, 0.3)
        if length > 60:  # dock doors, spacing is a guess
            for t in np.arange(16, length - 8, 24):
                p = a + d * t + out * 0.06
                K.mat("steelD").beam(p + V(0, 0, 2.7), p + d * 5.4 + V(0, 0, 2.7), 0.2, 5.4)
                q = p + d * 0.3 + out * 0.08
                K.mat("panelW").beam(q + V(0, 0, 2.5), q + d * 4.8 + V(0, 0, 2.5), 0.12, 5.0)
    d = unit(V(*PIPES[1], 0) - V(*PIPES[0], 0))
    for i in range(4):
        o = V(-d[1], d[0], 0) * (i * 1.1 - 1.6) + V(0, 0, LOW + 0.5)
        K.mat("steelD").beam(V(*PIPES[0], 0) + o, V(*PIPES[1], 0) + o, 0.3)
    K.mat("water").prism(POOL, LOW, LOW + 0.25)
    K.mat("dark").prism(COURT, LOW, LOW + 0.2)
    K.mat("panelW")
    for area in (POOL, COURT):
        for a, b in zip(area, area[1:] + area[:1]):
            K.beam((*a, LOW + 0.6), (*b, LOW + 0.6), 0.25, 1.2)
    K.mat("steel")
    across, along = unit(V(91.3, -31.7, 0)), unit(V(-29, -81.2, 0))
    for i in range(6):
        for j in range(9):
            p = V(-2205, -1945, 0) + across * (4 + 21 * i) + along * (8 + 28 * j)
            if within(p[:2], HALL):
                K.tube(p + V(0, 0, LOW), p + V(0, 0, LOW + 1.0), 0.22, 7)


def within(p, poly):
    odd = False
    for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1]):
        if (y0 > p[1]) != (y1 > p[1]) and p[0] < x0 + (x1 - x0) * (p[1] - y0) / (y1 - y0):
            odd = not odd
    return odd


def build():
    K = Kit("GRP_starfactory")
    K.frame((0, 0, GROUND))
    hall(K)
    highway_side(K)
    units(K)
    fittings(K)
    return K.done()
