"""Land and shallow water next to the production site: the grass verge, sand and lagoon beyond Highway 4, and
the mudflats behind the lot.

Widths were read off RGV Aerial Photography's picture of 12 June 2026, laid onto the site's plan (good to
about 3 m along the site). Colours: that picture and the one of 27 October 2026. The video never shows this
side. Guesses: everything more than 300 m from the site, all heights, the wet patches and the shrubs."""

import math

import numpy as np

import highway as road
from frontage import bush, tiles
from kit import COL, Kit
from production_plan import APRON_WEST, COLOURS, GROUND, highway, offset, site

COL.update(COLOURS)
WATER, MUD = -1.25, -1.25  # clear of the plain terrain sheet, which lies at -1.6 to -2.7 here
# along the lot's n: distance from the highway's centre line to the edge of the grass and to the water
SHORE = [
    (-200, 61, 99),
    (0, 66, 111),
    (100, 71, 118),
    (200, 73, 119),
    (300, 65, 113),
    (400, 59, 106),
    (500, 52, 91),
    (600, 49, 77),
    (750, 52, 80),
]
REACH = 1000  # how far the lagoon is drawn
FLAT_REACH = 620
HEDGE_PITCH = 2.6
STEPS = 6  # shades from the mud to the plain terrain round it
for _i in range(1, STEPS):
    COL[f"flat{_i}"] = tuple(a + (b - a) * _i / STEPS for a, b in zip(COL["flat"], COL["soil"]))


def wave(s, seed, size):
    """Smooth wiggle along a line, about -1..1."""
    p = np.random.default_rng(seed).uniform(0, 2 * math.pi, 4)
    return sum(np.sin(s * 2 * math.pi / (size * k) + q) for k, q in zip((1, 0.71, 0.53, 0.41), p)) / 2.5


def resample(line, step):
    p = np.array(line, float)[:, :2]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    t = np.arange(0, s[-1], step)
    return np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], t


def sheet(K, m, rows):
    """Surface through rows of points (all the same length)."""
    rows = np.array(rows)
    a, b = rows.shape[:2]
    faces = [
        (i * b + j, i * b + j + 1, (i + 1) * b + j + 1, (i + 1) * b + j)
        for i in range(a - 1)
        for j in range(b - 1)
    ]
    K.mat(m).add(rows.reshape(-1, 3), faces)


def fade(K, rows, land, place):
    """Mud that takes on the colour of the plain terrain towards its rim; not where the terrain is higher.
    place(row, column): metres past the start of the fade, and from both ends"""
    rows = np.array(rows)
    last = rows.shape[1] - 1
    for i in range(1, len(rows)):  # the rim dips gently into the terrain
        for j in range(last + 1):
            w = 1 if i == len(rows) - 1 else max(0, 1 - min(j, last - j) / 10)
            if w:
                x, y, z = rows[i, j]
                rows[i, j, 2] = min(z, z + (land(x, y) - 0.1 - z) * w)
    for i in range(len(rows) - 1):
        for j in range(last):
            q = [rows[i, j], rows[i, j + 1], rows[i + 1, j + 1], rows[i + 1, j]]
            if i and max(land(x, y) for x, y, _ in q) > max(p[2] for p in q) - 0.03:
                continue
            past, a, b = place(i, j)
            k = max(past / 420, 1 - a / 160, 1 - b / 160)
            k = int(np.clip(k, 0, 0.999) * STEPS)
            K.mat(f"flat{k}" if k else "flat").add(q, [(0, 1, 2, 3)], [0.5] * 4)


def lagoon_side(K, K2, land, g):
    line = [p for p in highway() if p[0] < -1500 and p[1] > -3350]
    line, s = resample(line, 9)
    a = np.array(site(0, 0))
    north = np.array(site(0, 1)) - a
    n = (line - a) @ north
    table = np.array(SHORE)
    grass, water = (np.interp(n, table[:, 0], table[:, k]) for k in (1, 2))
    # past the measured stretch the bands narrow towards the ends of the drawn part
    ends = np.clip(np.minimum(s, s[-1] - s) / 250, 0, 1)
    grass = 17 + (grass - 17) * ends + 2.5 * wave(s, 3, 60) * ends
    water = 21 + (water - 21) * ends + 3.0 * wave(s, 5, 110) * ends
    pave = np.array([road.half_width(*p) for p in line])

    def row(d, z):
        """Points d metres left of the road, never under the plain terrain."""
        q = np.array(offset([tuple(p) for p in line], list(d)))
        return [(x, y, max(z, land(x, y) + 0.12)) for x, y in q]

    start = pave + road.SHOULDER + 0.4
    K.mat("shoreGrass")
    sheet(
        K,
        "shoreGrass",
        [
            row(start, 0.12),
            row(start + 4, -0.05),
            row((start + grass) / 2, -0.25),
            row(grass, -0.5),
        ],
    )
    dune = grass + 0.45 * (water - grass)
    sheet(K, "shoreSand", [row(grass, -0.5), row(dune, -0.8), row(water + 6, WATER - 0.12)])
    far = [water + (REACH - water) * t for t in np.linspace(0, 1, 9)]
    sheet(K, "lagoon", [row(d, WATER) for d in far])
    sheet(K, "flatWet", [row(water - 3.5 + 1.5 * wave(s, 9, 40), WATER + 0.12), row(water + 5, WATER + 0.02)])
    # shrubs: a dark line at the edge of the sand and loose groups in the grass
    K2.mat("frShrub")
    for i in np.nonzero(ends > 0.5)[0]:
        for _ in range(4):
            if g.random() < 0.55:
                d = grass[i] - abs(g.normal(0, 3.0))
            else:
                d = start[i] + (grass[i] - start[i]) * g.uniform(0.35, 0.95)
            x, y = offset([tuple(p) for p in line], d)[i]
            r = g.uniform(0.9, 2.3)
            bush(K2, x, y, -0.45, r, r * 0.7, g)


def flats(K, K2, land, g):
    """Mud west and south of the lot, with the hedge and stones at the foot of its wall."""
    wall, s = resample(APRON_WEST[5:], 12)
    keep = np.array(
        [(p - np.array(site(0, 0))) @ (np.array(site(0, 1)) - np.array(site(0, 0))) for p in wall]
    )
    wall, s = wall[keep < 440], s[keep < 440]
    out = np.gradient(wall, axis=0)
    out = np.c_[out[:, 1], -out[:, 0]]  # west is on the right of a line that runs south
    out /= np.hypot(*out.T)[:, None]
    out = np.array([np.convolve(np.pad(c, 4, "edge"), np.ones(9) / 9, "valid") for c in out.T]).T
    out /= np.hypot(*out.T)[:, None]

    def row(d, z):
        return [(*p, z) for p in wall + out * np.reshape(d, (-1, 1))]

    bank = 13 + 4 * wave(s, 11, 70)
    sheet(K, "shoreGrass", [row(np.full(len(s), 0.2), GROUND - 0.08), row(bank, MUD + 0.12)])
    steps = [bank - 2, bank + 25] + [np.full(len(s), d) for d in np.linspace(70, FLAT_REACH, 14)]
    fade(K, [row(d, MUD) for d in steps], land, lambda i, j: (steps[i][j] - 200, s[j], s[-1] - s[j]))
    # south of the lot, between the highway and the mud
    track = [p for p in highway() if p[0] < -1900 and -3500 < p[1] < -2690]
    track, t = resample(track, 12)
    rows = [
        [(*p, z) for p in offset([tuple(q) for q in track], [-d] * len(track))]
        for d, z in ((14, -0.6), (24, MUD - 0.05), *((d, MUD - 0.05) for d in range(60, 421, 40)))
    ]
    fade(K, rows, land, lambda i, j: (40 * i - 60, 1e3, t[-1] - t[j]))
    for _ in range(16):  # wet hollows
        i = g.integers(len(wall))
        c = wall[i] + out[i] * g.uniform(45, 420)
        r = g.uniform(8, 38)
        if land(*c) > MUD - 0.03:
            continue
        t = np.linspace(0, 2 * math.pi, 40, endpoint=False)
        q = r * (1 + 0.45 * wave(t * 20, g.integers(1000), 126))
        turn = g.uniform(0, math.pi)
        x, y = q * np.cos(t) * 1.8, q * np.sin(t) * 0.7
        p = [
            (c[0] + a * math.cos(turn) - b * math.sin(turn), c[1] + a * math.sin(turn) + b * math.cos(turn))
            for a, b in zip(x, y)
        ]
        if max(land(*v) for v in p) < MUD - 0.03:
            K.mat("flatWet").prism(p, MUD - 0.1, MUD + 0.05)
    fine, s2 = resample(wall, HEDGE_PITCH)
    side = np.c_[np.interp(s2, s - s[0], out[:, 0]), np.interp(s2, s - s[0], out[:, 1])]
    K2.mat("frShrub")
    for p, o in zip(fine, side):
        x, y = p + o * g.uniform(2.0, 4.5)
        r = g.uniform(1.1, 2.0)
        bush(K2, x, y, GROUND - 0.6, r, r * 0.95, g)
        x, y = p + o * g.uniform(6, 11)
        if g.random() < 0.5:
            bush(K2, x, y, GROUND - 1.3, r * 0.8, r * 0.6, g)
    K2.mat("concD")
    for p, o in zip(fine, side):  # rubble at the foot of the bank
        for _ in range(2):
            x, y = p + o * g.uniform(8, 13) + g.uniform(-1, 1, 2)
            r = g.uniform(0.3, 0.7)
            K2.cbox((x, y, MUD + 0.3), (r * 1.6, r, r))


def build():
    g = np.random.default_rng(41)
    land = road.land()
    ground, plants = Kit("ground"), Kit("rest")
    lagoon_side(ground, plants, land, g)
    flats(ground, plants, land, g)
    objects = tiles("GRP_shore_ground", ground, True) + tiles("GRP_shore", plants)
    root = Kit("GRP_shore").done()
    for o in objects:
        o.parent = root
    return root
