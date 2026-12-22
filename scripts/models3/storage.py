"""Eastern half of the storage tanks: two at the end of the pump farm's row, ten more, two wide ones and a
small one, with the coolers, the upright tank and the pipe racks between them.

Same frame as rackfield.py: x east along the row, y north, origin on the south pump row's west-most motor.
Sources, used for measuring only:
- NASASpaceflight aerial published on 31 July 2026: the whole row from the south; positions along the row
- two aerials without a date. Pad 1's crane, tower and trench are at the stage of late October 2026
- NOAA aerial, early 2026 (public domain): coolers, upright tank and the end of the highway wall, which ties
  the far end to the plan. The tanks it shows east of the coolers were replaced before July 2026
The twelve tanks of rackfield.py fit all three pictures to about 0.2 m; the far tanks agree to about 2 m
between the pictures. Guesses: axis heights, saddles, pipe sizes and routes, everything under the tanks."""

import math

import numpy as np

from kit import Kit
from rackfield import SOUTH, YAW, flange, hand_valve, pipe_rack, tall_tank

R, LONG = 3.05, 48.9  # the usual tank, as in rackfield.py
FLOOR = 0.36  # top of the concrete, just above the Pad 1 yard
RACK_Y = 42.0
# x, north tip, paint
TANKS = [
    (152.8, 30.5, "white"),
    (159.1, 30.6, "white"),
    (190.5, 36.6, "white"),
    (196.8, 36.6, "white"),
    (203.1, 36.6, "white"),
    (209.3, 36.6, "white"),
    (215.8, 35.2, "tankTan"),
    (222.1, 35.2, "tankTan"),
    (228.4, 36.6, "white"),
    (234.6, 36.6, "white"),
    (241.2, 36.6, "white"),
    (247.4, 36.6, "white"),
]
HATCHES = (7.2, 12.9, 18.1, 24.5, 32.2, 37.2, 43.2)  # metres south of the north tip
WIDE = [(268.2, -1), (277.3, 1)]  # x, side on which the pipe comes down
WIDE_R, WIDE_N, WIDE_S, WIDE_Z = 4.1, 38.7, 6.9, 5.4
COOLERS = [(x, 38.0, 2.5, 11.6) for x in (153.0, 156.9, 160.8, 164.8, 168.7, 172.7)]
COOLERS += [(x, 31.5, 2.4, 8.4) for x in (163.6, 167.5, 176.7)]


def long_tank(K, x, n, paint):
    z = 3.9
    s = n - LONG
    K.mat(paint).tank((x, n, z), (x, s, z), R, 0.5, 36)
    if paint == "tankTan":  # stiffening rings and hatches on the crown
        for y in np.arange(n - 2.2, s + 1.6, -2.62):
            K.lathe((x, y - 0.07, z), (x, y + 0.07, z), [(0, R + 0.07), (1, R + 0.07)], 36)
        for d in HATCHES:
            K.mat("steelD").tube((x, n - d, z + R - 0.05), (x, n - d, z + R + 0.3), 0.3, 12)
            K.cbox((x, n - d, z + R + 0.34), (0.75, 0.75, 0.08))
    else:
        for y in (n - 10.95, n - 36.95):  # weld seams, each with a pair of lugs
            K.lathe((x, y - 0.04, z), (x, y + 0.04, z), [(0, R + 0.012), (1, R + 0.012)], 36, False)
            for e in (-1, 1):
                K.cbox((x + e * 1.9, y, z + 2.42), (0.3, 0.3, 0.2))
        for a in (-50, -30, -10, 10, 30, 50):  # lifting lugs over both heads
            u, v = 2.5 * math.sin(math.radians(a)), 2.5 * math.cos(math.radians(a))
            for y in (n - 0.62, s + 0.62):
                K.cbox((x + u, y, z + v), (0.12, 0.3, 0.26))
    for y in (n - 10.95, n - 36.95):  # only two supports show under the free side of the third tank
        K.mat("concD").box((x - 2.3, y - 0.4, 0), (x + 2.3, y + 0.4, 1.95))


def head_pipe(K, x, n, y, z):
    """Line from a rack or header at (y, z) over to the north head and down to a drain header."""
    K.mat("steel").pipe([(x, y, z), (x, n + 2.0, z), (x, n + 1.2, z), (x, n + 1.2, 0.95)], 0.22, 12)
    flange(K, (x, n + 1.2, 2.4), (x, n + 1.2, 2.18), 0.22, 12)
    K.pipe([(x - 1.9, n + 0.8, 0.8), (x + 1.9, n + 0.8, 0.8)], 0.16, 10)
    K.pipe([(x, n + 1.2, 1.0), (x, n + 1.2, 0.8), (x, n + 0.8, 0.8)], 0.2, 10)
    for u in (-0.8, 0.8):
        K.pipe([(x + u, n - 0.6, 2.0), (x + u, n + 0.8, 2.0), (x + u, n + 0.8, 0.8)], 0.07, 6)
    hand_valve(K, (x + 1.25, n + 0.8, 0.8), (1, 0, 0), 0.14)


def wide_tank(K, x, side):
    z, top = WIDE_Z, WIDE_Z + WIDE_R
    K.mat("tankCream").tank((x, WIDE_N, z), (x, WIDE_S, z), WIDE_R, 0.5, 44)
    K.mat("steelD")
    for y in (WIDE_N - 2.2, 23.0, WIDE_S + 2.2):
        K.lathe((x, y - 0.03, z), (x, y + 0.03, z), [(0, WIDE_R + 0.012), (1, WIDE_R + 0.012)], 44, False)
    K.tube((x, WIDE_S + 0.2, z + 1.2), (x, WIDE_S - 0.02, z + 1.2), 0.22, 12)
    for y in (31.0, 14.5):
        K.mat("concD").box((x - 3.0, y - 0.6, 0), (x + 3.0, y + 0.6, 2.6))
    # dome on the crown with the relief pipe over the side and down
    y = 25.2
    K.mat("steel").tube((x, y, top - 0.15), (x, y, top + 0.9), 0.75, 20)
    K.tube((x, y, top + 0.9), (x, y, top + 1.0), 0.88, 20)
    out = x + side * (WIDE_R + 0.55)
    K.mat("steelD").pipe(
        [(x, y, top + 0.9), (x, y, top + 1.7), (x + side * 1.6, y + 0.4, top + 1.7)]
        + [(out, y + 0.4, top - 0.6), (out, y + 0.4, 1.0)],
        0.2,
        10,
    )


def small_tank(K):
    x, r, z = 287.2, 1.7, 2.6
    K.mat("tankCream").tank((x, 23.8, z), (x, 12.4, z), r, 0.5, 30)
    K.mat("steelD").tube((x, 22.4, z + r - 0.05), (x, 22.4, z + r + 0.25), 0.2, 10)
    for y in (21.0, 15.2):
        K.mat("concD").box((x - 1.3, y - 0.25, 0), (x + 1.3, y + 0.25, 1.4))


def cooler(K, x, y, w, h):
    """Ambient vaporizer: a block of finned tubes in a braced frame on short legs."""
    foot, e = 1.2, w / 2
    K.mat("dark")
    n = 7
    for i in range(n):  # fins, seen as thin upright sheets both ways
        t = -e + 0.2 + (w - 0.4) * i / (n - 1)
        K.box((x + t - 0.03, y - e + 0.12, foot), (x + t + 0.03, y + e - 0.12, h))
        K.box((x - e + 0.12, y + t - 0.03, foot), (x + e - 0.12, y + t + 0.03, h))
    corners = [(x - e, y - e), (x + e, y - e), (x + e, y + e), (x - e, y + e)]
    K.mat("grey")
    for a in corners:
        K.beam((*a, FLOOR), (*a, h), 0.14)
    bays = max(2, round((h - foot) / 3.5))
    levels = np.linspace(foot, h, bays + 1)
    for a, b in zip(corners, corners[1:] + corners[:1]):
        for z in levels:
            K.beam((*a, z), (*b, z), 0.1)
        for z0, z1 in zip(levels, levels[1:]):
            K.beam((*a, z0), (*b, z1), 0.07)
            K.beam((*b, z0), (*a, z1), 0.07)


def racks(K):
    lv = (4.4, 6.65)
    main = [
        (2.0, 7.25, 0.42, "cold", 0, 141),
        (0.8, 7.25, 0.42, "cold", 0, 141),
        (-0.4, 7.05, 0.2, "bare", 0, 141),
        (-1.4, 7.0, 0.27, "cold", 0, 141),
        (1.6, 4.75, 0.27, "cold", 0, 141),
        (0.6, 4.7, 0.2, "bare", 0, 141),
        (-0.4, 4.65, 0.15, "white", 0, 141),
        (-1.6, 4.65, 0.35, "tray", 0, 141),
    ]
    # pairs of posts every 12.6 m, measured in the July picture from x = 214 on, continued to the west
    pairs = [214.5 + 12.65 * i for i in range(-5, 7)]
    posts = [0.3] + [x + e - 150.0 for x in pairs for e in (-1.0, 1.0)]
    pipe_rack(K, (150, RACK_Y), (291, RACK_Y), 5.0, posts, lv, main, FLOOR)
    # round the west end of the coolers from the rack of the first tanks (which ends at x = 151.2, y = 35.2)
    for x, y0, y1, z, r in ((148.6, 36.15, 44.0, 7.2, 0.42), (149.8, 35.05, 42.8, 7.2, 0.42)):
        K.mat("black").pipe([(x, y0, z), (x, y1, z + 0.05), (151.2, y1, z + 0.05)], r, 14)
    side = [
        (1.0, 7.1, 0.3, "cold", 0, 27),
        (0.1, 7.1, 0.27, "bare", 0, 27),
        (-0.9, 7.0, 0.2, "bare", 0, 27),
        (0.6, 4.75, 0.27, "cold", 0, 27),
        (-0.6, 4.7, 0.2, "bare", 0, 27),
    ]
    pipe_rack(K, (259.9, 39.5), (259.9, 12.5), 3.4, [0.2, 5.6, 8.8, 14.2, 17.4, 22.8, 26.8], lv, side, FLOOR)
    east = [(off, z, r, kind, 0, 12.5) for off, z, r, kind, _, _ in side[1:3] + side[4:]]
    pipe_rack(K, (284.2, 39.5), (284.2, 27.0), 2.6, [0.2, 5.8, 9.0, 12.3], lv, east, FLOOR)


def cooler_lines(K):
    """Headers along the feet of the coolers; the first two tanks and the upright tank hang on them."""
    for y, z, r, x0, x1 in ((35.6, 3.2, 0.24, 150.6, 182), (34.7, 2.4, 0.2, 150.6, 182)):
        K.mat("steel").tube((x0, y, z), (x1, y, z), r, 12)
        for x in np.arange(x0 + 2.5, x1, 6.3):
            flange(K, (x - 0.1, y, z), (x + 0.1, y, z), r, 12)
    K.mat("black")
    for x in np.arange(151.5, 182, 6.0):
        for y in (34.2, 36.1):
            K.beam((x, y, FLOOR), (x, y, 3.6), 0.14)
        K.beam((x, 34.2, 2.1), (x, 36.1, 2.1), 0.14)
        K.beam((x, 34.2, 2.88), (x, 36.1, 2.88), 0.12)
    K.mat("steel")
    for x, y, w, _ in COOLERS:
        near = y - w / 2 if y > 35 else y + w / 2
        K.pipe([(x, near, 1.7), (x, 35.6, 1.7), (x, 35.6, 3.2)], 0.12, 8)


def paving(K):
    """Concrete between the two groups, under the rack and round the wide tanks, clear of the yard's sand."""
    K.mat("pad")
    for a, b in (
        ((151.5, -17.0), (187.0, 30.0)),
        ((147.5, 30.0), (187.0, 46.0)),
        ((187.0, 37.6), (292.0, 46.0)),
        ((254.5, 5.0), (292.0, 37.6)),
    ):
        K.box((*a, -1.0), (*b, FLOOR))
    K.mat("concL")  # low kerb round the wide tanks
    for a, b in (((254.5, 5.0), (282.8, 5.0)), ((254.5, 5.0), (254.5, 37.6)), ((282.8, 5.0), (282.8, 26.0))):
        K.beam((*a, FLOOR + 0.25), (*b, FLOOR + 0.25), 0.3, 0.5)


def build():
    K = Kit("GRP_storage")
    K.frame((*SOUTH, 0), YAW)
    paving(K)
    for x, n, paint in TANKS:
        long_tank(K, x, n, paint)
        if x < 170:
            head_pipe(K, x, n, 34.7, 2.4)
        else:
            head_pipe(K, x, n, RACK_Y - 1.4, 7.0)
    for x, side in WIDE:
        wide_tank(K, x, side)
    small_tank(K)
    for c in COOLERS:
        cooler(K, *c)
    cooler_lines(K)
    tall_tank(K, 183.5, 35.4, 2.1, 1.0, 17.6, False, "tankCream")
    K.mat("steel").pipe([(180.4, 35.6, 3.2), (181.2, 35.6, 3.2), (181.2, 35.6, 1.4)], 0.2, 10)
    racks(K)
    K.frame()
    return K.done()
