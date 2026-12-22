"""Plan of the Starbase production site and Highway 4 (model frame, metres). Pure data and small helpers.

The site is about 3 km south-west of the pad. Outlines are OpenStreetMap's ((c) OpenStreetMap
contributors, ODbL), moved into this frame through UTM 14N with the origin and angle found from public
lidar and imagery, and checked against satellite images of November 2025 (0.34 m) and 21 December 2026
(10 m). Heights were solved from three RGV Aerial Photography pictures (June to October 2026), good to
about 3 m."""

import json
import math
import os

GROUND = 0.35  # level of the paved site, from public lidar, with the Earth's curvature taken off
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Colours of sunlit surfaces, sampled from RGV Aerial Photography's pictures of 25 September and 27
# October 2026, and of 12 June 2026 (marked J: hazy, so contrast was raised by eye). They were set
# before the pad's ground colours were tuned to the video, so the two sites may differ a little in
# brightness. "guess" = not measured.
COLOURS = {
    # clad to bayRoofD (except bayRoof, girt and frame), window, deck, deckD, well: set from an aerial photo
    # with the sun in the south-east, so that a render under the same sun comes close. The photo has a high
    # contrast, so the dark ones stop short of it
    "clad": (0.215, 0.215, 0.245),  # Gigabay and highway side of the Starfactory
    "cladL": (0.36, 0.355, 0.375),
    "gigaDoor": (0.115, 0.13, 0.17),
    "gigaGlass": (0.07, 0.115, 0.15),
    "gigaStrip": (0.07, 0.10, 0.12),
    "bay": (0.395, 0.39, 0.40),  # Megabay walls
    "bayDoor": (0.45, 0.45, 0.435),
    "bayRoof": (0.68, 0.68, 0.67),
    "bayRoofD": (0.53, 0.54, 0.56),  # Megabay 2
    "girt": (0.62, 0.62, 0.62),
    "frame": (0.21, 0.22, 0.25),  # door frames
    "window": (0.09, 0.165, 0.205),
    "bandGlass": (0.13, 0.17, 0.19),  # Starfactory, highway side
    "annexRoof": (0.55, 0.50, 0.42),  # J
    "deck": (0.86, 0.85, 0.83),  # roof of the Gigabay, white part
    "deckD": (0.40, 0.385, 0.38),  # its dark part
    "well": (0.78, 0.79, 0.80),
    "roofW": (0.92, 0.91, 0.89),
    "roofG": (0.70, 0.71, 0.70),
    "panelW": (0.86, 0.87, 0.88),
    "unit": (0.94, 0.94, 0.92),  # rooftop units
    "paving": (0.59, 0.555, 0.53),
    "road": (0.60, 0.57, 0.55),
    "gravel": (0.64, 0.61, 0.57),
    "layby": (0.69, 0.68, 0.655),
    "verge": (0.33, 0.36, 0.22),  # satellite
    "dry": (0.40, 0.395, 0.26),  # September and October
    "lawn": (0.27, 0.34, 0.19),  # between March and the darker June picture
    "palm": (0.20, 0.29, 0.13),  # guess
    "skin": (0.80, 0.81, 0.82),  # tent
    "cream": (0.95, 0.90, 0.83),  # its ridge
    "tankW": (0.93, 0.94, 0.95),
    "garageRoof": (0.87, 0.85, 0.81),
    "louvre": (0.41, 0.40, 0.41),
    "navy": (0.09, 0.18, 0.28),
    "teal": (0.12, 0.29, 0.34),  # J, mural
    "maroon": (0.42, 0.17, 0.17),  # J, mural
    "sandstone": (0.70, 0.66, 0.59),  # J, mural
    "brick": (0.50, 0.32, 0.26),  # J
    "officeGlass": (0.14, 0.21, 0.32),  # J
    "tile": (0.57, 0.31, 0.24),  # J
    "darkRoof": (0.30, 0.25, 0.27),  # J
    "carport": (0.37, 0.38, 0.43),  # J
    "yard": (0.50, 0.47, 0.46),  # stained concrete of the plots, October
    "yardSoil": (0.56, 0.48, 0.40),  # unpaved corner of the lot, J
    "patio": (0.66, 0.58, 0.52),  # March
    "roofWorn": (0.80, 0.79, 0.77),  # weathered part of the hall roof, J
    "scrubLot": (0.36, 0.35, 0.22),  # empty plot: between brown in March and green in June and October
    "shoreGrass": (0.30, 0.35, 0.18),  # J
    "shoreSand": (0.58, 0.49, 0.42),  # J
    "lagoon": (0.40, 0.39, 0.33),  # shallow water, J without the glare
    "flat": (0.43, 0.36, 0.28),  # dry mudflat, October
    "flatWet": (0.375, 0.315, 0.25),  # J
}

# Paved area, west side from the street in the north to the south end of the inventory yard
APRON_WEST = [
    (-2085, -1836),
    (-2093, -1745),
    (-2278, -1804),
    (-2262, -1896),
    (-2288, -1930),
    (-2315, -2010),
    (-2340, -2110),
    (-2367, -2205),
    (-2397, -2290),
    (-2425, -2367),
    (-2441, -2405),
    (-2446, -2440),
    (-2449, -2500),
    (-2445, -2560),
    (-2415, -2625),
    (-2385, -2700),
]


def highway():
    """Centre line of Highway 4 from the pad westwards: (x, y, z), z = the pavement in public lidar."""
    with open(ROOT + "/work/sat/highway4.json") as f:
        return json.load(f)["centre"]


def terrain_z(x, y):
    """Level safely below the flat land that ground.py puts around the production site."""
    return -1.4 - (x * x + y * y) / (2 * 6.371e6)


LOT_ORIGIN = (-2235.2, -2467.6)  # north-west corner of the inventory tent
LOT_YAW = -19.4  # the lot's grid: e runs to the highway, n to the Starfactory


def site(e, n):
    """Point of the lot's grid in the model frame."""
    a = math.radians(LOT_YAW)
    c, s = math.cos(a), math.sin(a)
    return LOT_ORIGIN[0] + e * c - n * s, LOT_ORIGIN[1] + e * s + n * c


def yaw(a, b):
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))


def offset(line, distance):
    """Points moved sideways (left of the direction of travel) by a distance or by one distance per point."""
    result = []
    for i, p in enumerate(line):
        a, b = line[max(i - 1, 0)], line[min(i + 1, len(line) - 1)]
        length = math.dist(a[:2], b[:2])
        d = distance[i] if hasattr(distance, "__len__") else distance
        result.append((p[0] - (b[1] - a[1]) / length * d, p[1] + (b[0] - a[0]) / length * d))
    return result


FRONTAGE = (-1774.9, -2292.2)  # y where the streets and lawns of frontage.py begin and end at the highway
# Rest of the seam between frontage.py and the paving: through the inside of the Starfactory, then west
# along the south side of the boulevard
FRONTAGE_CUT = [
    (-2065.0, -2281.0),
    (-2078.0, -2281.0),
    (-2012.0, -2090.0),
    (-1995.0, -2020.0),
    (-1985.0, -1925.0),
    (-2060.0, -1905.0),
    (-2090.1, -1892.2),
    (-2097.0, -1870.3),
    (-2288.0, -1930.0),
]


def frontage_edge():
    """Edge of the highway's pavement along the frontage, north to south."""
    line = highway()
    edge = offset(line, [-7.5] * len(line))
    ends = []
    for y in FRONTAGE:
        i = next(i for i, p in enumerate(edge) if p[0] < -1880 and p[1] < y)
        (x0, y0), (x1, y1) = edge[i - 1], edge[i]
        ends.append((x0 + (x1 - x0) * (y - y0) / (y1 - y0), y))
    inner = [p for p in edge if p[0] < -1880 and FRONTAGE[1] + 1 < p[1] < FRONTAGE[0] - 1]
    return [ends[0], *inner, ends[1]]


def apron():
    """Outline of the paved area; its east side runs under the highway's shoulder."""
    line = highway()
    edge = offset(line, [-8.0] * len(line))  # the road runs south here, so the site is on its right
    east = [p for p in edge if -2701 < p[1] < FRONTAGE[1] - 1 and p[0] < -1880]
    return APRON_WEST[5:] + east[::-1] + [frontage_edge()[-1]] + FRONTAGE_CUT
