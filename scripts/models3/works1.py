"""Building works round Pad 1: the cranes on their mats, the store of green pipes, steel frames and forms,
precast panels, containers and skips. The ground they stand on, and the trench itself, are in pad1.py.

State of 7 December 2026, measured from aerial photos of 7 and 13 December 2026; places are good to about 1 m.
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
    ((419.6, 49.3), (443.2, 41.6), 9, 0.86, 0.40, "pipeG"),
    ((427.2, 126.8), (425.6, 121.2), 9, -0.45, 0.20, "pipeG"),
    # main store, west half, from north to south; its north end as on 7 December
    ((378.8, 29.2), (402.2, 23.4), 1, 1.0, 0.60, "pipeM"),
    ((383.8, 20.6), (408.0, 15.0), 4, 1.75, 0.65, "pipeG"),
    ((382.6, 12.9), (401.5, 8.4), 1, 1.0, 0.60, "pipeG"),
    ((381.0, 9.0), (400.8, 4.2), 1, 1.0, 0.60, "pipeG"),
    ((380.0, 5.2), (399.8, 0.4), 2, 0.9, 0.45, "pipeG"),
    ((376.6, 1.4), (398.8, -4.2), 1, 1.0, 0.65, "pipeG"),
    ((381.4, -3.4), (396.2, -6.6), 4, 1.7, 0.17, "pipeG"),
    ((375.8, 19.0), (373.6, 5.0), 6, -0.62, 0.28, "pipeM"),
    ((373.2, 17.6), (372.0, 10.8), 1, 1.0, 0.70, "pipeM"),
    # main store, east half
    ((412.2, 14.8), (432.8, 9.6), 1, 1.0, 0.85, "pipeT"),
    ((411.0, 11.6), (435.4, 5.6), 1, 1.0, 0.65, "pipeG"),
    ((411.6, 7.8), (424.0, 4.6), 3, 1.3, 0.45, "pipeG"),
    ((404.8, 3.2), (428.6, -2.2), 3, 1.7, 0.16, "pipeG"),
    # by the panel wall
    ((348.8, -24.6), (360.2, -20.2), 7, 1.42, 0.60, "pipeM"),
    ((350.8, -34.8), (364.6, -29.8), 2, 1.9, 0.90, "pipeT"),
    ((362.0, -5.2), (369.6, -27.2), 1, 1.0, 0.75, "pipeG"),
    ((359.6, -5.6), (367.4, -28.6), 1, 1.0, 0.85, "pipeM"),
    ((357.2, -7.2), (365.6, -29.4), 1, 1.0, 0.70, "pipeG"),
    ((364.0, -1.4), (371.4, -24.4), 1, 1.0, 0.60, "pipeM"),
    ((366.0, -2.0), (370.2, -13.8), 1, 1.0, 0.95, "pipeT"),
    ((370.6, -19.4), (383.6, -13.8), 1, 1.0, 0.55, "pipeM"),
    ((371.8, -20.6), (385.0, -15.2), 9, 0.80, 0.24, "pipeG"),
    ((388.0, -13.0), (395.4, -12.2), 10, 0.66, 0.24, "pipeG"),
    # southern lot
    ((346.4, -146.6), (353.0, -144.8), 13, 0.55, 0.22, "pipeG"),
    ((342.2, -126.4), (345.5, -137.6), 2, -2.05, 1.0, "pipeT"),
    # beside the wall of the tank farm
    ((246.0, 110.6), (269.4, 116.2), 1, 1.0, 1.15, "pipeG"),
    ((246.8, 107.6), (270.2, 113.2), 1, 1.0, 1.30, "pipeM"),
]
# lying steel frames: corner, corner along the long side, width to the right, bays, layers of beams
FRAMES = [
    ((373.0, 51.0), (369.0, 33.8), -7.0, 4, 2),
    ((420.6, 42.2), (440.8, 36.4), 6.2, 4, 1),
    ((463.6, 82.4), (461.0, 64.4), 6.6, 4, 1),
    ((379.6, 31.2), (399.6, 27.4), 6.2, 9, 1),
    ((420.6, 21.2), (439.2, 15.8), 5.6, 4, 1),
]
# stacks of flat precast panels: x, y, width, length, turn in degrees, height
PANELS = [
    (427.6, 92.4, 2.7, 5.0, -4, 1.0),
    (431.3, 91.6, 2.4, 5.0, -4, 0.8),
    (435.1, 91.2, 2.7, 4.8, -8, 0.8),
    (438.6, 90.8, 2.4, 4.9, -8, 1.1),
    (442.0, 90.4, 2.6, 4.8, -8, 0.6),
    (423.0, 88.8, 2.5, 4.8, -10, 0.8),
    (427.0, 88.7, 4.4, 2.6, 8, 0.8),
    (432.6, 86.2, 4.2, 2.4, -6, 0.8),
    (424.4, 84.6, 1.9, 4.6, -14, 1.2),
    (426.6, 83.8, 1.9, 5.8, -10, 1.2),
    (429.0, 82.9, 2.3, 3.8, -36, 0.8),
    (432.6, 82.3, 4.6, 2.0, 28, 0.8),
    (431.2, 77.2, 1.9, 6.0, -12, 1.2),
    (425.4, 73.4, 2.0, 5.8, -10, 1.2),
    (427.8, 73.0, 1.8, 5.0, -8, 1.2),
    (429.2, 70.2, 1.9, 6.2, -14, 1.2),
    (425.5, 68.4, 2.6, 3.0, -30, 0.8),
    (426.0, 64.6, 1.9, 6.0, -8, 1.2),
    (428.4, 62.4, 1.8, 10.4, -12, 1.2),
    (422.6, 75.2, 2.9, 5.0, -8, 0.6),
    (442.4, 75.4, 2.0, 5.0, -6, 0.6),
    (437.4, 70.8, 2.7, 5.0, -6, 0.8),
    (440.7, 70.4, 2.7, 4.8, -4, 0.8),
    (431.7, 65.9, 3.0, 5.4, -8, 1.0),
    (434.6, 65.2, 2.9, 5.0, -6, 1.0),
    (438.0, 65.0, 2.9, 5.0, -8, 1.0),
    (441.0, 64.4, 2.7, 5.0, 6, 0.6),
    (430.2, 60.4, 2.2, 4.6, -8, 0.6),
    (433.8, 60.8, 2.4, 2.2, -10, 0.6),
    (421.4, 54.6, 2.3, 5.2, 33, 0.4),
    (452.6, 62.0, 2.6, 4.8, 18, 0.4),
    (455.0, 44.0, 1.5, 5.9, -10, 0.9),
    (457.4, 44.3, 1.5, 5.7, -15, 0.9),
    (459.2, 43.9, 1.5, 5.7, -17, 0.9),
    (461.6, 41.4, 2.0, 6.0, -27, 1.0),
]
# shipping containers: x, y, length, turn in degrees (0 = along x), colour
CONTAINERS = [
    (347.6, -12.9, 12.19, 109, "boxed"),
    (336.7, -119.0, 12.19, 107, "dark"),
    (375.4, -118.6, 12.19, 110, "dark"),
    (370.9, -107.6, 9.12, 117, "dark"),
    (482.0, 37.6, 12.19, 20, "tan"),
    (485.4, 34.8, 12.19, 20, "boxed"),
    (516.6, 34.8, 9.12, 26, "steelD"),
    (465.6, 199.6, 12.19, 90, "grey"),
    (308.4, 75.2, 6.06, 0, "tan"),
]
# concrete vaults with one cut corner in the southern lot: x, y, length, width, turn, where the hatches are
VAULTS = [
    (331.4, -74.7, 6.8, 2.7, 17, (1.6,)),
    (337.2, -72.6, 3.6, 2.9, 17, ()),
    (334.6, -78.3, 10.0, 2.9, 17, (-2.9, 2.0)),
]
SKIPS = [  # open skips, 2.5 m wide
    ((331.9, 128.7), (339.0, 121.9), "red"),
    ((234.0, 85.6), (244.2, 90.2), "red"),
    ((452.6, 35.6), (459.4, 33.8), "craneB"),
]
# long precast beams beside the barriers: first beam from end to end, number, distance
BEAMS = [
    ((292.6, 57.6), (296.0, 51.0), 3, -1.1),
    ((297.4, 48.6), (301.0, 41.4), 3, -1.2),
    ((301.4, 41.0), (304.8, 34.4), 5, -1.0),
    ((390.6, 69.0), (389.4, 62.4), 1, 1),
    ((394.4, 68.0), (394.0, 62.0), 1, 1),
    ((396.8, 68.2), (396.0, 61.4), 1, 1),
    ((402.4, 69.2), (397.8, 63.6), 1, 1),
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
        K.ibeam((371.6 - 1.3 * k, 50 - k, 0.65), (367.6 - 1.3 * k, 33 + 0.8 * k, 0.65), 0.35, 0.6)


def forms(K):
    """Two rows of ribbed steel wall boxes with raked ends, and the group of upright forms south of them."""
    for a, b in (((422.6, 101.9), (447.0, 97.9)), ((422.2, 98.2), (446.8, 93.9))):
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
    K.frame((436, 50.3, height(436, 50)), -8)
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
    K.frame((495.6, 85.6, height(495, 85)), -59)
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
            K.cbox((338.2 + 1.25 * i + 0.24 * k, -1.2 - 1.2 * k, 0.75), (1.1, 1.1, 1.1))
    for x, y, length, turn in ((431.6, 73.6, 4.6, 80), (432.8, 77.4, 3.6, 78), (434.3, 78.6, 3.0, 76)):
        K.frame((x, y, height(x, y)), turn)  # short steel troughs
        K.mat("rust").box((-length / 2, -0.75, 0.1), (length / 2, 0.75, 0.16))
        for q in (-0.75, 0.69):
            K.box((-length / 2, q, 0.16), (length / 2, q + 0.06, 0.8))
    K.frame()
    K.mat("pipeM")
    for x, y in ((351.4, -3.6), (353.6, -5.2), (351.2, -7.4), (353.4, -8.4), (352.8, -10.8), (361.2, -1.6)):
        K.lathe(
            (x, y, 0.2),
            (x, y, 1.9),
            [(0, 1.15), (0.08, 1.15), (0.1, 0.85), (0.9, 0.85), (0.92, 1.15), (1, 1.15)],
            14,
        )
    # bent silver pipe north of the tower, two cream tanks in the southern lot
    K.mat("alu").pipe(
        [(342.7, 129, 0.8), (343.4, 117.4, 0.8), (347.6, 116.6, 0.8), (348.1, 113.6, 0.8)], 0.42, 12
    )
    K.mat("tan").tank((358.2, -83.6, 1.7), (364.8, -81.4, 1.7), 1.25, n=16)
    K.tank((361.0, -86.0, 1.5), (366.0, -84.4, 1.5), 1.0, n=16)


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
    c, foot, tip = (397.6, 77.7), (398.2, 81.0, 4.0), (404.9, 127.0, 56.9)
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
    head = (396.6, 68.3, 36.3)
    lattice(K, (398.4, 79.0, 4.2), head, 3.0, 22, ((1, "craneY"),), 0.05, 0.03, 1.7, end=0.6)
    ropes(K, head, (396.6, 68.8, 4.4), foot, tip, 0.97)

    # dark blue, west of the tower. On 7 December its boom was let down over the yard to the north-east
    c, foot, tip = (261.4, 79.3), (264.4, 81.3, 3.9), (345.4, 135.6, 11.8)
    mats(K, c, -63, (15.0, 16.6), "timberW")
    crawler(K, c, -65, 9.6, 12.6, 2.1, 1.9, "mats")
    upper(K, c, 33.5, "white", (-9.8, 3.2, 1.75), ((-3.2, 0.7), (-0.1, 0.85), (1.95, 0.85)))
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
    ropes(K, (265.7, 82.2, 20.1), (253.4, 74.0, 4.4), foot, tip, 0.98)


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
    crawler(K, (431.6, 115.6), -10, 5.2, 8.4, 0.9, 1.1)
    K.frame((431.6, 115.6, height(431, 115) + 2.2), -10)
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
    K.frame((406.2, 23.0, height(406, 23)), 100)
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
    a, b = V(406.4, 22.0, 2.8), V(410.4, 17.2, 22.1)  # tip from its height over the shadow, +-2 m
    for t0, t1, w in ((0, 0.45, 0.85), (0.45, 0.72, 0.7), (0.72, 1, 0.56)):
        K.mat("white").beam(a + (b - a) * t0, a + (b - a) * t1, w, w * 1.15)
    K.mat("steelD").beam(b, b + V(0.7, -0.7, -0.2), 0.35, 0.5)


def spares(K):
    """Along the east road: spare lattice sections, bundles of steel beams; and steel in the east store."""
    for a, b in (((465.0, 141.6), (465.6, 162.0)), ((467.6, 142.0), (468.2, 162.0))):
        lattice(K, (*a, 1.2), (*b, 1.2), 2.2, 12, ((1, "white"),), 0.02, 0.02, 1.8)
    K.mat("steelD")
    for i in range(4):
        K.ibeam((470.4 + 0.55 * i, 145.6, 0.6), (469.4 + 0.55 * i, 157.2, 0.6), 0.45, 0.6)
    for i in range(6):
        K.ibeam((472.6 + 0.5 * i, 147.6, 0.6), (471.8 + 0.5 * i, 156.4, 0.6), 0.4, 0.5)
    K.mat("grey").box((449.0, 114.6, 0.3), (450.2, 123.2, 0.55))
    K.mat("steelD").ibeam((412.6, 109.8, 0.8), (415.0, 127.6, 0.8), 0.45, 0.6)
    for a, b in (((410.4, 116.6), (418.2, 115.8)), ((411.0, 127.2), (418.4, 126.4))):
        K.beam((*a, 0.4), (*b, 0.4), 0.5, 0.35)
    K.mat("mats")
    for x, y, turn in ((415.2, 107.8, 3), (418.4, 108.4, 5)):  # steel plates on the ground
        K.frame((x, y, height(x, y)), turn)
        K.box((-1.4, -3.0, 0.01), (1.4, 3.0, 0.06))
    K.frame()
    K.mat("mats")
    for k in range(4):  # plates in front of the tower
        K.frame((300.6 + 3.4 * k, 61.3 - 0.12 * k, height(300 + 3 * k, 61)), -2)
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
