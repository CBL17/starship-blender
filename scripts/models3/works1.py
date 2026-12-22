"""Building works round Pad 1: the cranes on their mats, the store of green pipes, steel frames and forms,
precast panels, containers and skips. The ground they stand on, and the trench itself, are in pad1.py.

State of 7 December 2026, measured from aerial photos of 7 and 13 December 2026. Within Pad 1 places agree to
about 1 m; as a whole it is placed by the storage tanks beside it, see pad1.py, good to 2 to 3 m.
The southern pipe store and the southern lot are only in the photos of the 13th. Heights of stacks and the
machinery behind the crane booms are guesses from shadows. No lettering is shown.
Cars, people, small machines and loose material are left out."""

import math

import numpy as np

from kit import COL, Kit, V, unit
from pad1 import height

COL.update(
    {
        "pipeG": (0.27, 0.52, 0.43),  # epoxy-coated pipe: three batches with different greens
        "pipeM": (0.47, 0.67, 0.58),
        "pipeT": (0.07, 0.40, 0.45),
        "craneY": (0.86, 0.60, 0.16),
        "craneB": (0.23, 0.28, 0.34),
        "craneR": (0.70, 0.13, 0.12),
        "boxed": (0.42, 0.16, 0.15),  # faded red container
        "timberW": (0.56, 0.52, 0.47),  # weathered wood
        "deckY": (0.62, 0.42, 0.13),  # worn plates on the yellow boom
        "mats": (0.41, 0.36, 0.33),  # oiled timber and plates under the cranes
        "shoes": (0.33, 0.25, 0.20),  # worn track shoes
    }
)

# pipe stacks: first pipe from end to end, number of pipes, distance between them (to the right of the
# pipe's direction), radius, colour
PIPES = [
    # east store, north of the lot
    ((413.1, 52.3), (436.7, 44.6), 9, 0.86, 0.40, "pipeG"),
    ((420.7, 129.8), (419.1, 124.2), 9, -0.45, 0.20, "pipeG"),
    # main store, west half, from north to south; its north end as on 7 December
    ((372.3, 32.2), (395.7, 26.4), 1, 1.0, 0.60, "pipeM"),
    ((377.3, 23.6), (401.5, 18), 4, 1.75, 0.65, "pipeG"),
    ((376.1, 15.9), (395, 11.4), 1, 1.0, 0.60, "pipeG"),
    ((374.5, 12), (394.3, 7.2), 1, 1.0, 0.60, "pipeG"),
    ((373.5, 8.2), (393.3, 3.4), 2, 0.9, 0.45, "pipeG"),
    ((370.1, 4.4), (392.3, -1.2), 1, 1.0, 0.65, "pipeG"),
    ((374.9, -0.4), (389.7, -3.6), 4, 1.7, 0.17, "pipeG"),
    ((369.3, 22), (367.1, 8), 6, -0.62, 0.28, "pipeM"),
    ((366.7, 20.6), (365.5, 13.8), 1, 1.0, 0.70, "pipeM"),
    # main store, east half
    ((405.7, 17.8), (426.3, 12.6), 1, 1.0, 0.85, "pipeT"),
    ((404.5, 14.6), (428.9, 8.6), 1, 1.0, 0.65, "pipeG"),
    ((405.1, 10.8), (417.5, 7.6), 3, 1.3, 0.45, "pipeG"),
    ((398.3, 6.2), (422.1, 0.8), 3, 1.7, 0.16, "pipeG"),
    # by the panel wall
    ((342.3, -21.6), (353.7, -17.2), 7, 1.42, 0.60, "pipeM"),
    ((344.3, -31.8), (358.1, -26.8), 2, 1.9, 0.90, "pipeT"),
    ((355.5, -2.2), (363.1, -24.2), 1, 1.0, 0.75, "pipeG"),
    ((353.1, -2.6), (360.9, -25.6), 1, 1.0, 0.85, "pipeM"),
    ((350.7, -4.2), (359.1, -26.4), 1, 1.0, 0.70, "pipeG"),
    ((357.5, 1.6), (364.9, -21.4), 1, 1.0, 0.60, "pipeM"),
    ((359.5, 1), (363.7, -10.8), 1, 1.0, 0.95, "pipeT"),
    ((364.1, -16.4), (377.1, -10.8), 1, 1.0, 0.55, "pipeM"),
    ((365.3, -17.6), (378.5, -12.2), 9, 0.80, 0.24, "pipeG"),
    ((381.5, -10), (388.9, -9.2), 10, 0.66, 0.24, "pipeG"),
    # southern lot
    ((339.9, -143.6), (346.5, -141.8), 13, 0.55, 0.22, "pipeG"),
    ((335.7, -123.4), (339, -134.6), 2, -2.05, 1.0, "pipeT"),
    # beside the wall of the tank farm
    ((240.7, 108.2), (263.8, 115.3), 1, 1.0, 1.15, "pipeG"),
    ((241.5, 105.2), (264.6, 112.3), 1, 1.0, 1.30, "pipeM"),
]
# lying steel frames: corner, corner along the long side, width to the right, bays, layers of beams
FRAMES = [
    ((366.5, 54), (362.5, 36.8), -7.0, 4, 2),
    ((414.1, 45.2), (434.3, 39.4), 6.2, 4, 1),
    ((457.1, 85.4), (454.5, 67.4), 6.6, 4, 1),
    ((373.1, 34.2), (393.1, 30.4), 6.2, 9, 1),
    ((414.1, 24.2), (432.7, 18.8), 5.6, 4, 1),
]
# stacks of flat precast panels: x, y, width, length, turn in degrees, height
PANELS = [
    (421.1, 95.4, 2.7, 5.0, -4, 1.0),
    (424.8, 94.6, 2.4, 5.0, -4, 0.8),
    (428.6, 94.2, 2.7, 4.8, -8, 0.8),
    (432.1, 93.8, 2.4, 4.9, -8, 1.1),
    (435.5, 93.4, 2.6, 4.8, -8, 0.6),
    (416.5, 91.8, 2.5, 4.8, -10, 0.8),
    (420.5, 91.7, 4.4, 2.6, 8, 0.8),
    (426.1, 89.2, 4.2, 2.4, -6, 0.8),
    (417.9, 87.6, 1.9, 4.6, -14, 1.2),
    (420.1, 86.8, 1.9, 5.8, -10, 1.2),
    (422.5, 85.9, 2.3, 3.8, -36, 0.8),
    (426.1, 85.3, 4.6, 2.0, 28, 0.8),
    (424.7, 80.2, 1.9, 6.0, -12, 1.2),
    (418.9, 76.4, 2.0, 5.8, -10, 1.2),
    (421.3, 76, 1.8, 5.0, -8, 1.2),
    (422.7, 73.2, 1.9, 6.2, -14, 1.2),
    (419, 71.4, 2.6, 3.0, -30, 0.8),
    (419.5, 67.6, 1.9, 6.0, -8, 1.2),
    (421.9, 65.4, 1.8, 10.4, -12, 1.2),
    (416.1, 78.2, 2.9, 5.0, -8, 0.6),
    (435.9, 78.4, 2.0, 5.0, -6, 0.6),
    (430.9, 73.8, 2.7, 5.0, -6, 0.8),
    (434.2, 73.4, 2.7, 4.8, -4, 0.8),
    (425.2, 68.9, 3.0, 5.4, -8, 1.0),
    (428.1, 68.2, 2.9, 5.0, -6, 1.0),
    (431.5, 68, 2.9, 5.0, -8, 1.0),
    (434.5, 67.4, 2.7, 5.0, 6, 0.6),
    (423.7, 63.4, 2.2, 4.6, -8, 0.6),
    (427.3, 63.8, 2.4, 2.2, -10, 0.6),
    (414.9, 57.6, 2.3, 5.2, 33, 0.4),
    (446.1, 65, 2.6, 4.8, 18, 0.4),
    (448.5, 47, 1.5, 5.9, -10, 0.9),
    (450.9, 47.3, 1.5, 5.7, -15, 0.9),
    (452.7, 46.9, 1.5, 5.7, -17, 0.9),
    (455.1, 44.4, 2.0, 6.0, -27, 1.0),
]
# shipping containers: x, y, length, turn in degrees (0 = along x), colour
CONTAINERS = [
    (341.1, -9.9, 12.19, 109, "boxed"),
    (330.2, -116, 12.19, 107, "dark"),
    (368.9, -115.6, 12.19, 110, "dark"),
    (364.4, -104.6, 9.12, 117, "dark"),
    (475.5, 40.6, 12.19, 20, "tan"),
    (478.9, 37.8, 12.19, 20, "boxed"),
    (510.1, 37.8, 9.12, 26, "steelD"),
    (459.1, 202.6, 12.19, 90, "grey"),
    (302.2, 76.8, 6.06, 4, "tan"),
]
# concrete vaults with one cut corner in the southern lot: x, y, length, width, turn, where the hatches are
VAULTS = [
    (324.9, -71.7, 6.8, 2.7, 17, (1.6,)),
    (330.7, -69.6, 3.6, 2.9, 17, ()),
    (328.1, -75.3, 10.0, 2.9, 17, (-2.9, 2.0)),
]
SKIPS = [  # open skips, 2.5 m wide
    ((325.4, 131.7), (332.5, 124.9), "red"),
    ((228.9, 82.4), (239, 87.7), "red"),
    ((446.1, 38.6), (452.9, 36.8), "craneB"),
]
# long precast beams beside the barriers: first beam from end to end, number, distance
BEAMS = [
    ((286.7, 58.2), (290, 51.8), 3, -1.1),
    ((291.4, 49.5), (294.9, 42.5), 3, -1.2),
    ((295.3, 42.1), (298.7, 35.7), 5, -1.0),
    ((384.1, 72), (382.9, 65.4), 1, 1),
    ((387.9, 71), (387.5, 65), 1, 1),
    ((390.3, 71.2), (389.5, 64.4), 1, 1),
    ((395.9, 72.2), (391.3, 66.6), 1, 1),
]


def pipes(K):
    for a, b, n, step, r, name in PIPES:
        a, b = V(*a), V(*b)
        d = unit(b - a)
        side = V(d[1], -d[0]) * step
        sides = 12 if r > 0.4 else 7
        for i in range(n):
            wob = 0.35 * math.sin(i * 2.4)  # the ends are never quite in line
            p, q = a + side * i + d * wob, b + side * i + d * wob
            z = height(*p) + r + 0.15
            K.mat(name).tube((*p, z), (*q, z), r, sides)
            if r > 0.4:
                K.mat("dark")
                for e, o in ((p, -d), (q, d)):
                    K.tube((*e, z), (*(e + o * 0.02), z), r * 0.93, sides)
        K.mat("pipeB")
        for t in (0.15, 0.85):  # timbers under the row
            p = a + (b - a) * t
            z = height(*p) + 0.07
            K.beam((*(p - side * 0.6), z), (*(p + side * (n - 0.4)), z), 0.22, 0.16)


def frames(K):
    K.mat("rust")
    for a, b, width, bays, layers in FRAMES:
        a, b = V(*a), V(*b)
        d = unit(b - a)
        side = V(d[1], -d[0]) * width
        for k in range(layers):
            z = height(*a) + 0.35 + 0.62 * k
            K.ibeam((*a, z), (*b, z), 0.35, 0.6)
            if not width:
                continue
            K.ibeam((*(a + side), z), (*(b + side), z), 0.35, 0.6)
            for i in range(bays + 1):
                p = a + (b - a) * i / bays
                for o in (-0.45, 0, 0.45) if 0 < i < bays else (0,):
                    K.ibeam((*(p + d * o), z), (*(p + d * o + side), z), 0.3, 0.45)
    for k in range(4):  # long girders west of the first frame
        K.ibeam((365.1 - 1.3 * k, 53 - k, 0.65), (361.1 - 1.3 * k, 36 + 0.8 * k, 0.65), 0.35, 0.6)


def forms(K):
    """Two rows of ribbed steel wall boxes with raked ends, and the group of upright forms south of them."""
    for a, b in (((416.1, 104.9), (440.5, 100.9)), ((415.7, 101.2), (440.3, 96.9))):
        a, b = V(*a), V(*b)
        length = math.dist(a, b)
        d = unit(b - a)
        K.frame((*a, height(*a)), math.degrees(math.atan2(d[1], d[0])))
        for x0, x1, rake in ((0, length / 2 - 0.3, (3.6, 0)), (length / 2 + 0.3, length, (0, 5.2))):
            side = [(x0, 0.1), (x1, 0.1), (x1 - rake[1], 3.4), (x0 + rake[0], 3.4)]
            K.mat("steelD").extr(side, 0, 0.12, "y")
            K.extr(side, 1.6, 1.72, "y")
            K.mat("rust")
            for x in np.arange(x0 + rake[0] + 0.5, x1 - rake[1], 1.0):
                K.box((x - 0.1, 0.12, 0.2), (x + 0.1, 1.6, 3.35))
        K.frame()
    K.frame((429.5, 53.3, height(429.5, 53)), -8)
    K.mat("steelD")
    for x in (-5.6, -2.2, 1.6, 5.2):
        K.box((x - 0.1, -3.6, 0.1), (x + 0.1, 3.6, 4.2))
        for y in np.arange(-3.3, 3.5, 1.1):
            K.box((x + 0.1, y - 0.08, 0.1), (x + 0.75, y + 0.08, 4.1))
    K.mat("steel")
    for x in (-3.4, 0.6):  # access scaffolds between them
        for y in np.linspace(-4.4, 4.0, 5):
            for o in (0, 1.1):
                K.beam((x + o, y, 0), (x + o, y, 5.6), 0.07)
        for z in (1.8, 3.6, 5.0, 5.6):
            for o in (0, 1.1):
                K.beam((x + o, -4.4, z), (x + o, 4.0, z), 0.07)
    K.frame()


def container(K, x, y, length, turn, name, h=2.6, w=2.44):
    """Steel container with folded side sheets, corner posts, rails, and doors at one end."""
    K.frame((x, y, height(x, y) + 0.12), turn)
    a, b = length / 2 - 0.12, w / 2 - 0.02
    n = round(2 * a / 0.28)
    side = []
    for k in range(n):
        x0, step = -a + 2 * a * k / n, 2 * a / n
        side += [
            (x0, -b),
            (x0 + 0.36 * step, -b),
            (x0 + 0.5 * step, -b + 0.05),
            (x0 + 0.86 * step, -b + 0.05),
        ]
    side.append((a, -b))
    K.mat(name).prism(side + [(-p, -q) for p, q in side], 0.12, h - 0.06)
    a, b = length / 2, w / 2
    for sx in (-1, 1):
        for sy in (-1, 1):
            K.cbox((sx * (a - 0.08), sy * (b - 0.08), h / 2), (0.16, 0.16, h))
        for z in (0.08, h - 0.08):
            K.cbox((sx * (a - 0.06), 0, z), (0.12, w - 0.3, 0.16))
    for sy in (-1, 1):
        for z in (0.08, h - 0.05):
            K.cbox((0, sy * (b - 0.05), z), (length - 0.3, 0.1, 0.12))
    K.mat("steel")
    for y0 in (-0.85, -0.35, 0.35, 0.85):  # locking rods
        K.beam((a + 0.02, y0, 0.15), (a + 0.02, y0, h - 0.15), 0.04)
    K.frame()


def stores(K):
    for x, y, w, length, turn, h in PANELS:
        K.frame((x, y, height(x, y)), turn)
        n = max(1, round(h / 0.3))
        for k in range(n):
            o = 0.06 * math.sin(k * 2.1 + x)
            K.mat("grey").box(
                (o - w / 2, -length / 2, k * h / n + 0.08), (o + w / 2, length / 2, (k + 1) * h / n)
            )
    K.frame()
    for x, y, length, turn, name in CONTAINERS:
        container(K, x, y, length, turn, name)
    for x, y, length, w, turn, hatches in VAULTS:
        K.frame((x, y, height(x, y)), turn)
        a, b = length / 2, w / 2
        K.mat("grey").prism([(-a, -b), (a, -b), (a, b - 0.9), (a - 0.9, b), (-a, b)], 0.1, 2.6)
        K.mat("concD").box(
            (-a - 0.05, -b - 0.05, 1.3), (a + 0.05, b - 0.95, 1.36)
        )  # joint between two halves
        for h in hatches:
            K.mat("dark").tube((h, 0, 2.6), (h, 0, 2.62), 0.45, 14)
    # flat-roofed cabin on the east side: the roof is measured, its height and walls are a guess
    K.frame((489.1, 88.6, height(488.5, 88)), -59)
    K.mat("concL").box((-6.2, -3.7, 2.7), (6.2, 3.7, 3.0))
    K.mat("concD").box((-6.0, -3.5, 0), (6.0, 3.5, 2.7))
    K.mat("concL").box((-0.8, -0.8, 3.0), (0.8, 0.8, 3.9))
    K.frame()
    for a, b, name in SKIPS:
        a, b = V(*a), V(*b)
        d = unit(b - a)
        length, z = math.dist(a, b), height(*a)
        K.frame((*a, z), math.degrees(math.atan2(d[1], d[0])))
        K.mat(name)
        for y in (-1.25, 1.15):
            K.box((0, y, 0.2), (length, y + 0.1, 2.1))
        for x in np.linspace(0, length - 0.1, 4):
            K.box((x, -1.25, 0.2), (x + 0.1, 1.25, 2.0))
        K.mat("mud").box((0.1, -1.15, 0.2), (length - 0.1, 1.15, 1.3))
    K.frame()
    for a, b, n, step in BEAMS:
        K.mat("concL" if a[0] < 360 else "timberW")
        a, b = V(*a), V(*b)
        d = unit(b - a)
        for i in range(n):
            o = V(d[1], -d[0]) * step * i
            z = height(*a) + 0.42
            K.beam((*(a + o), z), (*(b + o), z), 0.7, 0.75)
    for i in range(2):  # blocks at the north end of the panel wall
        for k in range(5):
            K.cbox((331.7 + 1.25 * i + 0.24 * k, 1.8 - 1.2 * k, 0.75), (1.1, 1.1, 1.1))
    for x, y, length, turn in ((425.1, 76.6, 4.6, 80), (426.3, 80.4, 3.6, 78), (427.8, 81.6, 3.0, 76)):
        K.frame((x, y, height(x, y)), turn)  # short steel troughs
        K.mat("rust").box((-length / 2, -0.75, 0.1), (length / 2, 0.75, 0.16))
        for q in (-0.75, 0.69):
            K.box((-length / 2, q, 0.16), (length / 2, q + 0.06, 0.8))
    K.frame()
    K.mat("pipeM")
    for x, y in ((344.9, -0.6), (347.1, -2.2), (344.7, -4.4), (346.9, -5.4), (346.3, -7.8), (354.7, 1.4)):
        K.lathe(
            (x, y, 0.2),
            (x, y, 1.9),
            [(0, 1.15), (0.08, 1.15), (0.1, 0.85), (0.9, 0.85), (0.92, 1.15), (1, 1.15)],
            14,
        )
    # bent silver pipe north of the tower, two cream tanks in the southern lot
    K.mat("alu").pipe(
        [(336.2, 132, 0.8), (336.9, 120.4, 0.8), (341.1, 119.6, 0.8), (341.6, 116.6, 0.8)], 0.42, 12
    )
    K.mat("tan").tank((351.7, -80.6, 1.7), (358.3, -78.4, 1.7), 1.25, n=16)
    K.tank((354.5, -83, 1.5), (359.5, -81.4, 1.5), 1.0, n=16)


def lattice(K, p, q, w, bays, colours, foot=0.06, head=0.05, deep=None, plates=0.0, end=1.0):
    """Crane boom of round tubes: four chords with zigzag bracing, flat at both ends.

    colours: up to a fraction of the length, name. plates: fraction of the length with a walkway on
    top. end: width at the far end as a part of w."""
    p, q = V(*p), V(*q)
    d = unit(q - p)
    side = unit(np.cross(d, V(0, 0, 1)))
    up = np.cross(side, d)
    deep = deep or w
    stations = [0, foot, *np.linspace(foot, 1 - head, bays + 1)[1:-1], 1 - head, 1]

    def ring(t):
        b = deep / 2 * min(1, 0.15 + 0.85 * t / foot, 0.5 + 0.5 * (1 - t) / head)
        a = w / 2 * min(1, 0.8 + 0.2 * (1 - t) / head) * (1 + (end - 1) * t)
        return [p + (q - p) * t + side * a * i + up * b * j for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]

    for k, (s, t) in enumerate(zip(stations, stations[1:])):
        K.mat(next(name for limit, name in colours if (s + t) / 2 <= limit))
        a, b = ring(s), ring(t)
        joint = k % 5 == 0  # the sections are pinned together here
        for i in range(4):
            j = (i + 1) % 4
            K.tube(a[i], b[i], 0.11, 6)
            K.beam(*((a[i], b[j]) if k % 2 else (a[j], b[i])), 0.08)
            K.beam(b[i], b[j], 0.16 if joint else 0.08)
        if t < plates:
            K.mat("deckY" if colours[0][1] == "craneY" else "steelD")
            m = [(x[3] + x[2]) / 2 + up * 0.08 for x in (a, b)]
            K.beam(m[0] + d * 0.15, m[1] - d * 0.15, 1.0, 0.05, up)


def crawler(K, centre, turn, gauge, length, wide, high, name="shoes"):
    """The two tracks: chain of flat shoes round a frame with rollers, and the beams between them."""
    K.frame((*centre, height(*centre) + 0.34), turn)
    r = high / 2
    straight = length - high
    round_ = math.pi * r
    count = round((2 * straight + 2 * round_) / 0.62)

    def at(s):  # point and direction on the loop at the distance s
        if s < straight:
            return -straight / 2 + s, 0.0, 0.0
        if s < straight + round_:
            a = (s - straight) / r
            return straight / 2 + r * math.sin(a), r - r * math.cos(a), a
        if s < 2 * straight + round_:
            return straight / 2 - (s - straight - round_), high, math.pi
        a = (s - 2 * straight - round_) / r
        return -straight / 2 - r * math.sin(a), r + r * math.cos(a), math.pi + a

    for y in (-gauge / 2, gauge / 2):
        K.mat(name)
        for k in range(count):
            x, z, a = at(k * (2 * straight + 2 * round_) / count)
            d = V(math.cos(a), 0, math.sin(a))
            n = V(-math.sin(a), 0, math.cos(a))
            c = V(x, y, z) + n * 0.07
            K.beam(c - d * 0.27, c + d * 0.27, wide, 0.12, n)
        K.mat("dark").box((-straight / 2, y - wide * 0.3, 0.35), (straight / 2, y + wide * 0.3, high - 0.35))
        for x in np.linspace(-straight / 2, straight / 2, 9):
            big = abs(x) > straight / 2 - 0.1
            K.tube(
                (x, y - wide * 0.36, r if big else 0.45),
                (x, y + wide * 0.36, r if big else 0.45),
                0.7 if big else 0.32,
                12,
            )
    K.mat("steelD")
    for x in (-1.7, 1.7):
        K.box((x - 0.6, -gauge / 2 + wide * 0.3, 0.7), (x + 0.6, gauge / 2 - wide * 0.3, 1.7))
    K.box((-2.2, -2.2, 0.8), (2.2, 2.2, 1.7))
    K.lathe((0, 0, 1.7), (0, 0, 2.2), [(0, 1.8), (1, 1.8)], 24)
    K.frame()


def mats(K, centre, turn, size, name):
    """Floor of mats under a crane, laid across its tracks."""
    x, y = size
    K.frame((*centre, height(*centre)), turn)
    K.mat(name)
    for a in np.arange(-x / 2 + 0.6, x / 2, 1.22):
        for lo, hi in ((-y / 2, -0.02), (0.02, y / 2)):
            K.box((a - 0.58, lo, 0.02), (a + 0.58, hi, 0.32))
    K.frame()


def weights(K, x, y, size, z0, z1, name):
    """Stack of counterweight slabs with rounded ends."""
    a, b = size[0] / 2, size[1] / 2
    turns = np.linspace(-0.5, 0.5, 7) * math.pi
    oval = [(x + a - b * 0.6 + b * 0.6 * math.cos(t), y + b * math.sin(t)) for t in turns]
    oval += [(x - a, y + b), (x - a, y - b)]
    n = round((z1 - z0) / 0.62)
    for k in range(n):
        lo = z0 + (z1 - z0) * k / n
        K.mat(name if k < n - 1 else "steelD").prism(oval, lo + 0.04, lo + (z1 - z0) / n)
    K.mat("steel").tube((x, y, z1), (x, y, z1 + 0.35), 0.12, 8)


def upper(K, centre, heading, paint, beams, drums):
    """Turning part of a big crawler crane: two side beams, winches between them, walkways with rails."""
    K.frame((*centre, height(*centre) + 2.5), heading)
    x0, x1, half = beams
    K.mat(paint)
    for y in (-half, half):
        K.box((x0, y - 0.22, 0.2), (x1, y + 0.22, 1.7))
    for x in np.linspace(x0 + 0.4, x1 - 0.8, 5):
        K.box((x - 0.2, -half, 0.3), (x + 0.2, half, 0.8))
    K.box((-2.4, -half, 0), (2.4, half, 0.3))
    for x, r in drums:
        K.mat("black").tube((x, -half + 0.4, 1.7), (x, half - 0.4, 1.7), r * 0.8, 16)
        K.mat("steel")
        for y in (-half + 0.3, half - 0.42):
            K.tube((x, y, 1.7), (x, y + 0.12, 1.7), r, 18)
    for s in (-1, 1):
        K.mat("steelD").box(
            (x0 + 4.2, s * (half + 0.75) - 0.5, 0.75), (x1 - 0.6, s * (half + 0.75) + 0.5, 0.82)
        )
        y = s * (half + 1.22)
        K.mat("steel").rail([(x0 + 4.2, y, 0.82), (x1 - 0.6, y, 0.82)], h=1.1, r=0.025, post=1.6)


def cab(K, x, y, name):
    """Driver's cab: windows on the front, the sides and in the roof."""
    K.mat(name).box((x - 1.1, y - 0.8, 0.5), (x + 1.1, y + 0.8, 1.2))
    K.box((x - 1.1, y - 0.8, 2.75), (x + 1.0, y + 0.8, 2.9))
    K.box((x - 1.1, y - 0.8, 1.2), (x - 0.5, y + 0.8, 2.75))
    for q in (-0.77, 0.69):
        K.beam((x + 1.05, y + q + 0.04, 1.2), (x + 0.95, y + q + 0.04, 2.75), 0.09)
    K.mat("glass").box((x - 0.5, y - 0.76, 1.2), (x + 1.02, y + 0.76, 2.75))


def cranes(K):
    """Two big crawler cranes. Tracks, boom, mast and counterweights are measured in two photos (yellow) or
    in one photo each of 7 and 13 December (blue); the parts of the machinery are simplified."""
    # yellow, east of the trench, its boom over the store
    c, foot, tip = (391.1, 80.7), (391.7, 84, 4.0), (398.4, 130, 56.9)
    mats(K, c, 83, (13.2, 16.0), "mats")
    crawler(K, c, 83, 8.9, 12.0, 2.5, 1.9)
    upper(K, c, 82, "craneY", (-9.4, 3.8, 1.35), ((-5.6, 0.75), (-3.4, 0.75), (-0.8, 0.8)))
    cab(K, 3.3, 3.1, "craneY")
    for y in (-2.65, 2.65):
        weights(K, -6.7, y, (3.6, 2.0), -1.0, 3.6, "craneY")
    K.frame()
    neck = tuple(V(*foot) + (V(*tip) - V(*foot)) * 0.962)
    paint = ((0.74, "craneY"), (0.895, "craneR"), (1, "craneY"))
    lattice(K, foot, neck, 2.9, 32, paint, head=0.01, plates=0.62)
    lattice(K, neck, tip, 0.75, 5, ((1, "craneR"),), 0.02, 0.02)
    head = (390.1, 71.3, 36.3)
    lattice(K, (391.9, 82, 4.2), head, 3.0, 22, ((1, "craneY"),), 0.05, 0.03, 1.7, end=0.6)
    ropes(K, head, (390.1, 71.8, 4.4), foot, tip, 0.97)

    # dark blue, west of the tower. On 7 December its boom was let down over the yard to the north-east
    c, foot, tip = (255.9, 77.9), (258.8, 80, 3.9), (338.9, 138.6, 11.8)
    mats(K, c, -63, (15.0, 16.6), "timberW")
    crawler(K, c, -65, 9.6, 12.6, 2.1, 1.9, "mats")
    upper(K, c, 36.2, "white", (-9.8, 3.2, 1.75), ((-3.2, 0.7), (-0.1, 0.85), (1.95, 0.85)))
    cab(K, 5.0, 2.9, "blue")
    K.mat("dark").box((-3.0, -5.6, -0.2), (1.0, -3.2, 1.9))  # engine house with louvres
    K.mat("steelD").box((-3.15, -5.75, 1.9), (1.15, -3.05, 2.0))
    for x in np.arange(-2.7, 0.8, 0.4):
        K.box((x, -5.66, 0.2), (x + 0.24, -5.6, 1.6))
    for y in (-2.7, 2.7):
        weights(K, -10.2, y, (4.2, 2.3), -1.0, 3.6, "craneB")
    # back mast: two box legs with cross members
    K.mat("steelD")
    top = V(5.2, 0, 17.2)
    leg = [V(2.4, s * 1.4, 1.4) for s in (-1, 1)]
    head = [top + V(0, s * 0.85, 0) for s in (-1, 1)]
    K.mat("craneB")
    for a, b in zip(leg, head):
        K.beam(a, b, 0.42, 0.55)
    for t in (0.12, 0.42, 0.72, 1.0):
        K.beam(*(a + (b - a) * t for a, b in zip(leg, head)), 0.3)
    K.frame()
    lattice(K, foot, tip, 2.7, 40, ((1, "craneB"),), plates=0.5)
    ropes(K, (260.1, 80.9, 20.1), (248.2, 72.2, 4.4), foot, tip, 0.98)


def ropes(K, head, back, foot, tip, end):
    """Luffing ropes from the mast's head to the back of the crane, and the pendants to the boom."""
    head, back, foot, tip = V(*head), V(*back), V(*foot), V(*tip)
    side = unit(np.cross(tip - foot, V(0, 0, 1)))
    K.mat("black")
    for s in np.linspace(-0.7, 0.7, 6):
        K.beam(head + side * s, back + side * s * 1.2, 0.04)
    for s in np.linspace(-0.5, 0.5, 8):
        K.beam(head + side * s, foot + (tip - foot) * end + side * s, 0.05)


def small_cranes(K):
    """Telescopic cranes: a blue one on tracks, its boom down, and a white one on wheels in the pipe store."""
    crawler(K, (425.1, 118.6), -10, 5.2, 8.4, 0.9, 1.1)
    K.frame((425.1, 118.6, height(424.5, 118) + 2.2), -10)
    K.mat("blue").box((-3.6, -1.3, 0), (2.0, 1.3, 0.9))
    weights(K, -3.6, 0, (1.6, 3.2), 0.0, 1.9, "blue")
    cab(K, 1.0, 1.9, "blue")
    K.mat("steelD").box((-2.4, -1.7, 0.1), (0.8, -1.3, 1.3))
    for x0, x1, w, z0, z1 in (
        (-2.8, 5.2, 0.95, 1.5, 1.6),
        (5.2, 7.0, 0.8, 1.6, 1.62),
        (7.0, 8.6, 0.66, 1.62, 1.64),
    ):
        K.mat("white").beam((x0, 0, z0), (x1, 0, z1), w, w * 1.15)
    K.mat("blue").beam((8.6, 0, 1.7), (10.4, 0, 1.0), 0.6, 0.7)
    K.frame()
    # on 7 December the white crane stood with a steep boom
    K.frame((399.7, 26, height(399.5, 26)), 100)
    K.mat("dark").box((-4.2, -1.25, 0.8), (4.2, 1.25, 1.5))
    K.mat("black")
    for x in (-2.2, 2.2):
        for s in (-1, 1):
            K.lathe(
                (x, s * 0.85, 0.85), (x, s * 1.5, 0.85), [(0, 0.7), (0.1, 0.85), (0.9, 0.85), (1, 0.7)], 18
            )
    K.mat("steelD")
    for x in (-4.0, 4.0):
        K.box((x - 0.15, -3.3, 0.55), (x + 0.15, 3.3, 0.85))
        for s in (-1, 1):
            K.tube((x, s * 3.2, 0.05), (x, s * 3.2, 0.6), 0.1, 8)
            K.tube((x, s * 3.2, 0.02), (x, s * 3.2, 0.1), 0.35, 12)
    K.mat("white").box((-3.0, -1.2, 1.7), (-1.4, 1.2, 2.9))
    K.box((-1.4, -0.75, 1.7), (1.8, 0.75, 2.3))
    K.frame()
    a, b = V(399.9, 25, 2.8), V(403.9, 20.2, 22.1)  # tip from its height over the shadow, +-2 m
    for t0, t1, w in ((0, 0.45, 0.85), (0.45, 0.72, 0.7), (0.72, 1, 0.56)):
        K.mat("white").beam(a + (b - a) * t0, a + (b - a) * t1, w, w * 1.15)
    K.mat("steelD").beam(b, b + V(0.7, -0.7, -0.2), 0.35, 0.5)


def spares(K):
    """Along the east road: spare lattice sections, bundles of steel beams; and steel in the east store."""
    for a, b in (((458.5, 144.6), (459.1, 165)), ((461.1, 145), (461.7, 165))):
        lattice(K, (*a, 1.2), (*b, 1.2), 2.2, 12, ((1, "white"),), 0.02, 0.02, 1.8)
    K.mat("steelD")
    for i in range(4):
        K.ibeam((463.9 + 0.55 * i, 148.6, 0.6), (462.9 + 0.55 * i, 160.2, 0.6), 0.45, 0.6)
    for i in range(6):
        K.ibeam((466.1 + 0.5 * i, 150.6, 0.6), (465.3 + 0.5 * i, 159.4, 0.6), 0.4, 0.5)
    K.mat("grey").box((442.5, 117.6, 0.3), (443.7, 126.2, 0.55))
    K.mat("steelD").ibeam((406.1, 112.8, 0.8), (408.5, 130.6, 0.8), 0.45, 0.6)
    for a, b in (((403.9, 119.6), (411.7, 118.8)), ((404.5, 130.2), (411.9, 129.4))):
        K.beam((*a, 0.4), (*b, 0.4), 0.5, 0.35)
    K.mat("mats")
    for x, y, turn in ((408.7, 110.8, 3), (411.9, 111.4, 5)):  # steel plates on the ground
        K.frame((x, y, height(x, y)), turn)
        K.box((-1.4, -3.0, 0.01), (1.4, 3.0, 0.06))
    K.frame()
    K.mat("mats")
    for k in range(4):  # plates in front of the tower
        K.frame((294.6 + 3.4 * k, 62.4 + 0.1 * k, height(294 + 3 * k, 62)), 2)
        K.box((-1.65, -1.5, 0.01), (1.65, 1.5, 0.06))
    K.frame()


def build():
    K = Kit("GRP_works1")
    pipes(K)
    frames(K)
    forms(K)
    stores(K)
    cranes(K)
    small_cranes(K)
    spares(K)
    return K.done()
