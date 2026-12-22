"""Public maps, lidar and imagery -> work/sat/village.json, the compact plan that models3/village.py builds.

uv run --no-project --python 3.11 --with numpy --with opencv-python-headless --with shapely \\
    python scripts/make_village.py DATA_DIR

You only need this to change the plan. DATA_DIR holds (do not commit them):
- osm.json      OpenStreetMap, (c) OpenStreetMap contributors, ODbL: Overpass `out meta geom` of buildings,
                highway, leisure, amenity, landuse in 25.980,-97.200,26.002,-97.170 (21 December 2026)
- esri.jpg, ext.json   Esri World Imagery export, EPSG:32614, 0.5 m pixels, and its extent; 10 November 2025
- dem.npy       USGS 3DEP 1 m ground heights, 2022, metres NAVD88
- chm.npy       USGS lidar TX_South_B8_2018, highest return above that ground, 1 m cells

What comes from where
- Outlines of buildings, streets, paths, car parks: OpenStreetMap.
- Heights: OpenStreetMap where given, the lidar for houses that stood in 2018, otherwise a guess (see LOW).
- Roof colour class, driveways: the image. Trees: lidar crowns that are still green in the image.
- Fences between the new houses: midway between neighbours. Palms: at the spacing measured in the image.
- Zones marked PIXELS were traced by hand on the image."""

import json
import math
import os
import sys

import cv2
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# UTM 14N <-> model frame: the same numbers as GEO in make_terrain.py
E0, N0, ANGLE = 684356.2032704613, 2876636.104804744, math.radians(23.753412240780268)
RASTER = 681316.33, 2876456.92  # west and north edge of dem.npy and chm.npy, 1 m cells
SOUTH = 25.9885  # latitude below which everything belongs to the production site
EAVE, SLOPE = 2.9, 0.45  # new houses: guess, checked against RGV Aerial Photography's picture of 12 June 2026
PALM_PITCH = 9.5
# half widths of the streets, metres, read off the image
STREETS = {
    "Memes Street": 3.0,
    "East John's Drive": 5.0,
    "Saint Jude Street": 5.0,
    "Esperson Street": 6.0,
    "LBJ Boulevard": 6.0,
    "Ohio Avenue": 4.5,
}
CONCRETE = ("Esperson Street", "LBJ Boulevard")  # the others are asphalt
PLEATED = {
    1343347732: 7,
    1387372823: 7,
}  # the two long buildings with folded roofs, folds counted in the image
WIDE_GABLE = (300, 460, -1990, -1955)  # the row of large plain roofs: area range, x range
# PIXELS
LIMIT = [(0, 1200), (0, 0), (1320, 60), (1460, 185), (1440, 290), (1700, 468), (1796, 354), (1844, 386)]
LIMIT += [(1690, 650), (1850, 785), (1990, 770), (1990, 1200), (1150, 1780), (300, 1220)]
PAVED = [
    [(1440, 590), (1856, 780), (1856, 830), (1600, 960), (1300, 1110), (1180, 1015), (1355, 820)],
    [(1415, 295), (1560, 385), (1705, 478), (1830, 372), (1846, 388), (1650, 690), (1500, 600), (1322, 452)],
    [(1345, 555), (1425, 592), (1372, 655), (1325, 625)],
    [(1140, 385), (1190, 290), (1250, 250), (1270, 285), (1180, 370)],
    [(1366, 188), (1420, 215), (1385, 272), (1340, 242)],
]
OLD_LOTS = [
    (1110, 440),
    (1330, 620),
    (1230, 830),
    (1010, 1160),
    (900, 1140),
    (800, 1080),
    (830, 960),
    (1040, 640),
]
LAWN = [[(1395, 702), (1443, 737), (1402, 798), (1350, 764)]]
DRY = [
    [(760, 765), (822, 797), (803, 828), (745, 795)],
    [(690, 868), (750, 900), (720, 967), (650, 935)],
    [(735, 697), (790, 722), (765, 752), (712, 728)],
    [(905, 757), (952, 780), (932, 815), (885, 795)],
    [(830, 862), (883, 887), (865, 922), (815, 895)],
    [(800, 1020), (885, 1058), (850, 1108), (765, 1095)],
    [(985, 445), (1035, 470), (1015, 515), (965, 490)],
    [(1215, 455), (1258, 478), (1235, 515), (1190, 495)],
]
# the paved area of the production site, production_plan.py
# (its corner at -2085,-1836 is left out: that is the garden of the caravan park)
APRON = [(-2104, -1836), (-2097, -1746), (-2278, -1804), (-2262, -1896), (-2288, -1930), (-2300, -2100)]
APRON += [(-1880, -2100), (-1880, -1775)]


def utm(lat, lon):
    a, f, k0 = 6378137.0, 1 / 298.257223563, 0.9996
    e2 = f * (2 - f)
    ep = e2 / (1 - e2)
    p, d = math.radians(lat), math.radians(lon + 99)
    n = a / math.sqrt(1 - e2 * math.sin(p) ** 2)
    t, c, b = math.tan(p) ** 2, ep * math.cos(p) ** 2, math.cos(p) * d
    m = (1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256) * p
    m -= (3 * e2 / 8 + 3 * e2**2 / 32 + 45 * e2**3 / 1024) * math.sin(2 * p)
    m += (15 * e2**2 / 256 + 45 * e2**3 / 1024) * math.sin(4 * p) - 35 * e2**3 / 3072 * math.sin(6 * p)
    east = b + (1 - t + c) * b**3 / 6 + (5 - 18 * t + t * t + 72 * c - 58 * ep) * b**5 / 120
    north = a * m + n * math.tan(p) * (b * b / 2 + (5 - t + 9 * c + 4 * c * c) * b**4 / 24)
    return 500000 + k0 * n * east, k0 * north


def to_model(e, n):
    e, n = e - E0, n - N0
    return e * math.cos(ANGLE) - n * math.sin(ANGLE), e * math.sin(ANGLE) + n * math.cos(ANGLE)


def to_utm(x, y):
    c, s = math.cos(ANGLE), math.sin(ANGLE)
    return x * c + y * s + E0, -x * s + y * c + N0


class Data:
    def __init__(d, folder):
        d.image = cv2.imread(folder + "/esri.jpg")
        d.dem, d.chm = np.load(folder + "/dem.npy"), np.load(folder + "/chm.npy")
        with open(folder + "/ext.json") as f:
            d.ext = json.load(f)["extent"]
        with open(folder + "/osm.json") as f:
            elements = json.load(f)["elements"]
        d.ways = []
        for e in elements:
            rings = [e["geometry"]] if "geometry" in e else []
            rings += [m["geometry"] for m in e.get("members", []) if m.get("role") == "outer"]
            if rings and np.mean([p["lat"] for p in rings[0]]) > SOUTH:
                line = np.array([to_model(*utm(p["lat"], p["lon"])) for p in rings[0]])
                d.ways.append((e["id"], e["tags"], line))

    def from_pixels(d, points):
        h, w = d.image.shape[:2]
        x = d.ext
        return [
            to_model(x["xmin"] + u / w * (x["xmax"] - x["xmin"]), x["ymax"] - v / h * (x["ymax"] - x["ymin"]))
            for u, v in points
        ]

    def colour(d, x, y):
        """Red, green, blue of the image at model points."""
        h, w = d.image.shape[:2]
        e, n = to_utm(np.asarray(x, float), np.asarray(y, float))
        u = (e - d.ext["xmin"]) / (d.ext["xmax"] - d.ext["xmin"]) * w
        v = (d.ext["ymax"] - n) / (d.ext["ymax"] - d.ext["ymin"]) * h
        return cv2.remap(d.image, np.float32(u)[None], np.float32(v)[None], cv2.INTER_LINEAR)[0][:, ::-1]

    def raster(d, a, x, y):
        e, n = to_utm(np.asarray(x, float), np.asarray(y, float))
        u, v = np.float32(e - RASTER[0] - 0.5), np.float32(RASTER[1] - n - 0.5)
        return cv2.remap(np.float32(a), u[None], v[None], cv2.INTER_LINEAR)[0]


def inner(poly, step=0.5):
    """Grid points well inside a polygon."""
    x0, y0, x1, y1 = poly.bounds
    g = np.stack(np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step)), -1).reshape(-1, 2)
    core = poly.buffer(-0.6)
    keep = [core.contains(Point(p)) for p in g]
    return g[keep] if any(keep) else np.array([poly.centroid.coords[0]])


def direction(line):
    """Main direction of an outline, degrees, by edge length modulo 90."""
    d = np.diff(line, axis=0)
    length = np.hypot(*d.T)
    a = np.arctan2(d[:, 1], d[:, 0]) * 4
    return math.degrees(math.atan2((length * np.sin(a)).sum(), (length * np.cos(a)).sum()) / 4)


def levels(values, tolerance=0.45):
    out = []
    for v in sorted(values):
        if out and v - out[-1][-1] < tolerance:
            out[-1].append(v)
        else:
            out.append([v])
    return [float(np.mean(g)) for g in out]


def rectangles(poly, angle):
    """Largest rectangles that cover a right-angled outline, in the frame turned by `angle` about 0,0.
    The hipped roof of the whole is the highest of the hipped roofs of these rectangles."""
    turned = affinity.rotate(poly, -angle, origin=(0, 0))
    p = np.array(turned.exterior.coords)
    xs, ys = levels(p[:, 0]), levels(p[:, 1])
    filled = {
        (i, j)
        for i in range(len(xs) - 1)
        for j in range(len(ys) - 1)
        if turned.intersection(box(xs[i], ys[j], xs[i + 1], ys[j + 1])).area
        > 0.6 * (xs[i + 1] - xs[i]) * (ys[j + 1] - ys[j])
    }
    found = []
    for i0 in range(len(xs) - 1):
        for i1 in range(i0 + 1, len(xs)):
            for j0 in range(len(ys) - 1):
                for j1 in range(j0 + 1, len(ys)):
                    if all((i, j) in filled for i in range(i0, i1) for j in range(j0, j1)):
                        found.append((i0, j0, i1, j1))
    best = [
        r
        for r in found
        if not any(q != r and q[0] <= r[0] and q[1] <= r[1] and q[2] >= r[2] and q[3] >= r[3] for q in found)
    ]
    out = [(xs[a], ys[b], xs[c], ys[d]) for a, b, c, d in best]
    return [[round(v, 2) for v in r] for r in out if min(r[2] - r[0], r[3] - r[1]) > 1.2]


def oriented(poly):
    """Centre, length, width and direction of the smallest rectangle round a polygon."""
    p = np.array(poly.minimum_rotated_rectangle.exterior.coords)[:3]
    a, b = p[1] - p[0], p[2] - p[1]
    if np.hypot(*a) < np.hypot(*b):
        a, b = b, a
    c = poly.centroid
    size = np.hypot(*a), np.hypot(*b), math.degrees(math.atan2(a[1], a[0]))
    return [round(float(v), 2) for v in (c.x, c.y, *size)]


def roof_class(rgb):
    r, g, b = (int(v) for v in rgb)
    if g > 150 and g > r + 25:
        return "green"
    if r > b + 28 and 75 < r < 170:
        return "brown"
    return "pale" if r + g + b > 420 else "metal" if r + g + b > 285 else "dark"


def buildings(d, parks, land):
    out = []
    for ident, tags, line in d.ways:
        if "building" not in tags or len(line) < 4 or ident in (1498624693, 1498624694, 1265948697):
            continue  # the last three belong to the production site
        poly = Polygon(line).buffer(0)
        if poly.is_empty or not land.contains(poly.centroid):
            continue
        area, c = poly.area, poly.centroid
        inside = inner(poly)
        roof = roof_class(np.median(d.colour(*inside.T), 0))
        lidar = float(np.percentile(d.raster(d.chm, *inside.T), 60))
        item = {"kind": "", "roof": roof, "at": oriented(poly)}
        park = any(p.contains(c) for p in parks)
        if tags.get("man_made") in ("storage_tank", "observatory"):
            item["kind"] = "dome" if tags["man_made"] == "observatory" else "tank"
            item["height"] = 3.5 if area > 50 else 3.0
            item["roof"] = "dark" if tags.get("building:facade:colour") == "black" else roof
        elif ident in PLEATED:
            item.update(kind="pleated", folds=PLEATED[ident])
        elif "shelter_type" in tags or tags["building"] == "carport":
            item["kind"] = "shelter"
        elif area < 26 and c.y < -1735:
            item["kind"] = "airstream"
        elif area < 75 and park:
            item["kind"] = "cabin"  # guess: the porch faces the middle of the park
            middle = next(p for p in parks if p.contains(c)).centroid
            turn = math.radians(item["at"][4])
            if (middle.x - c.x) * math.cos(turn) + (middle.y - c.y) * math.sin(turn) < 0:
                item["at"][4] = round(item["at"][4] + 180, 2)
        elif tags["building"] == "warehouse":
            height = float(tags.get("height", 5.0))
            item.update(kind="hall", height=height, rise=max(0.6, float(tags.get("roof:height", 0.6))))
        elif WIDE_GABLE[0] < area < WIDE_GABLE[1] and WIDE_GABLE[2] < c.x < WIDE_GABLE[3] and c.y < -1450:
            item["kind"] = "gable"
        elif area < 60:
            item["kind"] = "shed"
        elif ident == 561982689 or tags.get("name") in ("Starship MK1 Fin Patio", "Hikaru"):
            item.update(kind="flat", height=float(tags.get("height", 4.5)))
            item["outline"] = [[round(float(v), 2) for v in p] for p in line[:-1]]
        elif tags.get("amenity") == "clinic":
            item.update(kind="hall", height=4.5, rise=0.6)
        else:
            angle = direction(line)
            rects = rectangles(poly, angle)
            if not rects:
                continue
            old = lidar > 2.3
            half = max(min(r[2] - r[0], r[3] - r[1]) for r in rects) / 2
            slope = 0.27 if old else SLOPE
            eave = min(max(lidar - 0.5 * half * slope, 2.3), 3.2) if old else EAVE
            item.update(kind="house", rects=rects, angle=round(angle, 2), eave=round(eave, 2), slope=slope)
            item["old"] = old
        item["id"] = ident
        out.append(item)
    return out


def named(d, name):
    return [LineString(p) for _, t, p in d.ways if t.get("name") == name and "highway" in t]


def lots(d, houses):
    """Driveways and property fences of the houses along the two new streets."""
    drives, fences = [], []
    streets = {
        n: max(named(d, n), key=lambda q: q.length) for n in ("East John's Drive", "Saint Jude Street")
    }
    rows = {}
    for h in houses:
        if h["kind"] != "house" or h["old"] or h["at"][0] > -2080:
            continue
        centre = Point(h["at"][:2])
        name = min(streets, key=lambda n: streets[n].distance(centre))
        s = streets[name]
        t = s.project(centre)
        a, b = np.array(s.interpolate(t).coords[0]), np.array(s.interpolate(t + 1).coords[0])
        along = b - a if np.hypot(*(b - a)) > 0.1 else a - np.array(s.interpolate(t - 1).coords[0])
        along = along / np.hypot(*along)
        off = np.array(centre.coords[0]) - a
        side = 1 if along[0] * off[1] - along[1] * off[0] > 0 else -1
        out = np.array([-along[1], along[0]]) * side
        turn = math.radians(h["angle"])
        turn = np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]])
        corners = np.array(
            [q for r in h["rects"] for q in ((r[0], r[1]), (r[2], r[1]), (r[2], r[3]), (r[0], r[3]))]
        )
        rel = corners @ turn.T - a
        u, v = rel @ along, rel @ out
        rows.setdefault((name, side), []).append(
            (t + u.min(), t + u.max(), v.min(), v.max(), t, a, along, out)
        )
        if v.min() > 20:
            continue
        # the driveway is the brightest 5.5 m between the street and the front
        best = None
        for p in np.arange(u.min() + 2.8, u.max() - 2.7, 0.7):
            g = np.meshgrid(np.arange(-2.2, 2.3, 0.5), np.arange(8.5, max(v.min() + 1, 10), 0.5))
            g = np.stack(g, -1)
            q = a + (g[..., :1] + p) * along + g[..., 1:] * out
            light = d.colour(*q.reshape(-1, 2).T).mean()
            if best is None or light > best[0]:
                best = light, p
        if best:
            p = best[1]
            quad = [(p - 2.7, 3), (p + 2.7, 3), (p + 2.7, v.min() + 6), (p - 2.7, v.min() + 6)]
            drives.append(Polygon([a + i * along + j * out for i, j in quad]))
            # the garage door stands where the driveway meets the wall
            c, s_ = turn.T @ along, turn.T @ out
            start = turn.T @ (a + p * along)
            wall = min(
                (
                    k
                    for q in h["rects"]
                    for k in np.arange(4, 30, 0.1)
                    if q[0] <= start[0] + k * s_[0] <= q[2] and q[1] <= start[1] + k * s_[1] <= q[3]
                ),
                default=None,
            )
            if wall:
                x, y = a + p * along + wall * out
                yaw = h["angle"] + 90 * round(math.degrees(math.atan2(c[1], c[0])) / 90)
                h["garage"] = [round(float(x), 2), round(float(y), 2), round(yaw, 2)]
    for row in rows.values():
        row.sort(key=lambda r: r[4])
        for i, r in enumerate(row):
            a, along, out, t = r[5], r[6], r[7], r[4]
            back = r[3] + 5.5
            other = [q for q in streets.values() if q.distance(Point(a)) > 20][0]
            reach = other.distance(Point(a + 5 * out))
            if reach < other.distance(Point(a)) and reach < 110:  # one shared fence between the two streets
                back = (reach + 5) / 2
            left = (row[i - 1][1] + r[0]) / 2 if i and r[0] - row[i - 1][1] < 9 else r[0] - 2.2
            after = row[i + 1][0] if i + 1 < len(row) else math.inf
            right = (r[1] + after) / 2 if after - r[1] < 9 else r[1] + 2.2
            front = r[2] + 5
            path = [(left, front), (left, back), (right, back), (right, front)]
            fences.append([[round(float(k), 1) for k in a + (u - t) * along + v * out] for u, v in path])
    return drives, fences


def palms(d):
    out = []
    for name in ("East John's Drive", "Saint Jude Street"):
        s = max(named(d, name), key=lambda q: q.length)
        for side in (6.3, -6.3):
            line = s.parallel_offset(abs(side), "left" if side > 0 else "right")
            for t in np.arange(4, line.length, PALM_PITCH):
                out.append(line.interpolate(t))
    return out


def trees(d, blocked, land):
    """Crowns: peaks of the 2018 lidar outside buildings and streets that are still dark green in 2025."""
    h = cv2.GaussianBlur(np.clip(d.chm, 0, 16), (0, 0), 1.0)
    peak = (h == cv2.dilate(h, np.ones((5, 5)))) & (h > 2.2)
    v, u = np.nonzero(peak)
    x, y = to_model(RASTER[0] + u + 0.5, RASTER[1] - v - 0.5)
    rgb = d.colour(x, y).astype(int)
    green = (rgb[:, 1] > rgb[:, 0] + 6) & (rgb[:, 1] > rgb[:, 2] + 6) & (rgb.sum(1) < 330)
    out = []

    def add(px, py, r, height):
        if all(math.hypot(px - a, py - b) > 0.62 * (r + c) for a, b, c, _ in out):
            out.append((float(px), float(py), r, float(height)))

    for i in np.argsort(-h[v, u]):
        p = Point(x[i], y[i])
        r = min(1.1 + 0.33 * h[v[i], u[i]], 4.2)
        if not green[i] or not land.contains(p) or blocked.contains(p):
            continue
        add(x[i], y[i], r, h[v[i], u[i]])
    # grown since: patches among the old houses that are dark green over 3 m. Height 4 m: guess
    zone = Polygon(d.from_pixels(OLD_LOTS))
    x0, y0, x1, y1 = zone.bounds
    ring = np.array([(i, j) for i in (-1.2, 0, 1.2) for j in (-1.2, 0, 1.2)])
    for px in np.arange(x0, x1, 1.5):
        for py in np.arange(y0, y1, 1.5):
            p = Point(px, py)
            if zone.contains(p) and not blocked.contains(p.buffer(1.0)) and not blocked.intersects(p):
                c = d.colour(*(ring + (px, py)).T).astype(int)
                if (c[:, 1] > c[:, 0] + 8).all() and (c[:, 1] > c[:, 2] + 8).all() and c.sum(1).max() < 170:
                    add(px, py, 2.6, 4.0)
    return [[round(k, 1) for k in t] for t in out]


def land_outline(d):
    """Ground above 0.35 m NAVD88 in one piece, without the production site, the highway and the scrub."""
    high = cv2.morphologyEx(np.uint8(d.dem > 0.35), cv2.MORPH_CLOSE, np.ones((9, 9)))
    high = cv2.morphologyEx(high, cv2.MORPH_OPEN, np.ones((9, 9)))
    outlines, _ = cv2.findContours(high, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    big = max(outlines, key=cv2.contourArea)[:, 0].astype(float)
    x, y = to_model(RASTER[0] + big[:, 0] + 0.5, RASTER[1] - big[:, 1] - 0.5)
    land = Polygon(np.c_[x, y]).buffer(0)
    road = [LineString(p) for _, t, p in d.ways if t.get("name") == "Boca Chica Boulevard"]
    land = land.intersection(Polygon(d.from_pixels(LIMIT)).buffer(0))
    land = land.difference(Polygon(APRON)).difference(unary_union(road).buffer(8.5))
    parts = land.geoms if isinstance(land, MultiPolygon) else [land]
    return max(parts, key=lambda p: p.area).buffer(-1.5).buffer(1.5).simplify(0.8)


def cover(d, land, drives):
    """What the ground is made of: polygons per surface that do not overlap."""

    def areas(test):
        return [Polygon(p).buffer(0) for _, t, p in d.ways if len(p) > 3 and test(t)]

    def lines(test, half):
        return [
            LineString(p).buffer(half, cap_style=2, quad_segs=3)
            for _, t, p in d.ways
            if "highway" in t and test(t) and len(p) > 1
        ]

    zones = {"p": PAVED, "d": DRY, "l": LAWN}
    traced = {k: [Polygon(d.from_pixels(p)).buffer(0) for p in v] for k, v in zones.items()}
    streets, concrete = [], []
    for n, half in STREETS.items():
        group = concrete if n in CONCRETE else streets
        group += lines(lambda t, n=n: t.get("name") == n, half)
    layers = [
        ("vWater", areas(lambda t: t.get("leisure") == "swimming_pool")),
        ("vCourt", areas(lambda t: t.get("sport") == "beachvolleyball")),
        ("vTurf", areas(lambda t: t.get("sport") == "soccer")),
        ("vStreet", [unary_union(streets).buffer(1.2).buffer(-1.2)]),
        ("vConcrete", [unary_union(concrete).buffer(1.2).buffer(-1.2)]),
        ("vPath", lines(lambda t: t["highway"] in ("footway", "pedestrian"), 0.9) + drives),
        ("vTurf", traced["l"]),
        ("vPaved", areas(lambda t: t.get("amenity") == "parking" and "building" not in t)),
        ("vGravel", lines(lambda t: t["highway"] in ("service", "track"), 1.9)),
        ("vEarth", areas(lambda t: t.get("landuse") == "construction" or t.get("leisure") == "slipway")),
        ("vTurf", areas(lambda t: t.get("residential") == "trailer_park")),
        ("vLawn", areas(lambda t: t.get("landuse") == "grass")),
        ("vEarth", areas(lambda t: t.get("leisure") == "playground")),
        ("vPaved", traced["p"]),
        ("vDry", traced["d"]),
    ]
    out, used = [], Polygon()
    for name, shapes in layers:
        g = unary_union(shapes).intersection(land).difference(used).buffer(-0.12).buffer(0.12).simplify(0.12)
        used = used.union(g)
        for p in g.geoms if hasattr(g, "geoms") else [g]:
            if p.geom_type == "Polygon" and p.area > 2:
                rings = [p.exterior, *(r for r in p.interiors if Polygon(r).area > 2)]
                out.append([name, [[[round(k, 1) for k in q] for q in r.coords[:-1]] for r in rings]])
    return out, unary_union(streets + concrete)


def main(folder, target):
    d = Data(folder)
    parks = [Polygon(p).buffer(1.5) for _, t, p in d.ways if t.get("residential") == "trailer_park"]
    land = land_outline(d)
    houses = buildings(d, parks, land)
    drives, fences = lots(d, houses)
    ground, streets = cover(d, land, drives)
    roofs = unary_union([Polygon(p).buffer(0.8) for _, t, p in d.ways if "building" in t and len(p) > 3])
    keep = land.buffer(-1)
    park_fences = [
        [[round(float(k), 1) for k in p] for p in Polygon(line).buffer(1.0, join_style=2).exterior.coords]
        for _, t, line in d.ways
        if t.get("residential") == "trailer_park" and land.contains(Polygon(line).centroid)
    ]
    plan = {
        "source": "(c) OpenStreetMap contributors (ODbL), USGS 3DEP; made by scripts/make_village.py",
        "land": [[round(k, 1) for k in p] for p in land.exterior.coords[:-1]],
        "cover": ground,
        "buildings": houses,
        "fences": fences,
        "screens": park_fences,
        "palms": [
            [round(p.x, 1), round(p.y, 1)]
            for p in palms(d)
            if keep.contains(p) and not streets.contains(p) and p.y > -1800
        ],
        "trees": trees(d, unary_union([roofs, streets.buffer(0.5)]), keep),
    }
    with open(target, "w") as f:
        json.dump(plan, f, separators=(",", ":"))
    kinds = {}
    for h in houses:
        kinds[h["kind"]] = kinds.get(h["kind"], 0) + 1
    print(kinds, {k: len(v) for k, v in plan.items()}, os.path.getsize(target) // 1000, "kB")


if __name__ == "__main__":
    main(sys.argv[1], ROOT + "/work/sat/village.json")
