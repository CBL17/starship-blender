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
        "craneB": (0.20, 0.24, 0.33),
        "craneR": (0.70, 0.13, 0.12),
        "boxed": (0.42, 0.16, 0.15),  # faded red container
    }
)

# pipe stacks: first pipe from end to end, number of pipes, distance between them (to the right of the
# pipe's direction), radius, colour
PIPES = [
    # east store, north of the lot
    ((419.6, 49.3), (443.2, 41.6), 9, 0.86, 0.40, "pipeG"),
    ((427.2, 126.8), (425.6, 121.2), 9, -0.45, 0.20, "pipeG"),
    # main store, west half, from north to south
    ((381.5, 37.0), (406.5, 31.2), 6, 0.62, 0.22, "pipeG"),
    ((381.0, 32.6), (406.5, 26.8), 1, 1.0, 0.50, "pipeT"),
    ((380.5, 30.6), (406.0, 24.8), 6, 0.62, 0.22, "pipeG"),
    ((379.8, 25.4), (405.5, 19.4), 2, 1.5, 0.55, "pipeG"),
    ((383.8, 20.6), (408.0, 15.0), 4, 1.75, 0.65, "pipeG"),
    ((382.6, 12.9), (401.5, 8.4), 1, 1.0, 0.60, "pipeG"),
    ((381.0, 9.0), (400.8, 4.2), 1, 1.0, 0.60, "pipeG"),
    ((380.0, 5.2), (399.8, 0.4), 2, 0.9, 0.45, "pipeG"),
    ((376.6, 1.4), (398.8, -4.2), 1, 1.0, 0.65, "pipeG"),
    ((381.4, -3.4), (396.2, -6.6), 4, 1.7, 0.17, "pipeG"),
    ((375.8, 19.0), (373.6, 5.0), 6, -0.62, 0.28, "pipeM"),
    ((373.2, 17.6), (372.0, 10.8), 1, 1.0, 0.70, "pipeM"),
    # main store, east half
    ((416.4, 26.2), (428.4, 23.6), 3, 1.5, 0.72, "pipeT"),
    ((414.2, 21.6), (438.6, 15.4), 7, 0.75, 0.24, "pipeG"),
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
    ((341.4, -127.6), (345.0, -138.4), 2, -1.4, 0.70, "pipeT"),
    # beside the wall of the tank farm
    ((246.0, 110.6), (269.4, 116.2), 1, 1.0, 1.15, "pipeG"),
    ((246.8, 107.6), (270.2, 113.2), 1, 1.0, 1.30, "pipeM"),
]
# lying steel frames: corner, corner along the long side, width to the right, bays, layers of beams
FRAMES = [
    ((373.0, 51.0), (369.0, 33.8), -7.0, 4, 2),
    ((420.6, 42.2), (440.8, 36.4), 6.2, 4, 1),
    ((463.6, 82.4), (461.0, 64.4), 6.6, 4, 1),
    ((381.0, 36.5), (404.0, 31.4), 0.0, 1, 1),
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
]
# containers, trailers and cabins: x, y, width, length, turn, height, colour
BOXES = [
    (347.6, -12.9, 2.44, 12.2, 19, 2.6, "boxed"),
    (336.7, -119.0, 2.44, 12.2, 17, 2.6, "dark"),
    (370.9, -107.6, 2.44, 9.2, 27, 2.6, "dark"),
    (375.4, -118.6, 2.44, 12.2, 20, 2.6, "dark"),
    (332.0, -74.6, 9.0, 2.5, 18, 2.6, "grey"),
    (332.0, -78.2, 10.0, 2.5, 17, 2.6, "grey"),
    (357.6, -79.4, 4.4, 3.0, 18, 2.6, "white"),
    (482.0, 37.6, 12.2, 2.44, 20, 2.6, "tan"),
    (485.4, 34.8, 12.2, 2.44, 20, 2.6, "boxed"),
    (516.6, 34.8, 9.5, 2.44, 26, 2.6, "steelD"),
    (453.4, 41.6, 2.4, 6.1, -10, 2.6, "white"),
    (455.7, 41.0, 2.2, 6.1, -10, 2.6, "white"),
    (458.0, 39.4, 2.44, 7.4, -18, 2.6, "white"),
    (464.4, 41.4, 2.44, 6.1, -10, 2.6, "white"),
    (453.0, 123.0, 2.5, 12.2, -8, 2.8, "white"),
    (465.6, 199.6, 2.44, 12.2, 0, 2.6, "grey"),
    (463.0, 124.0, 2.44, 6.1, 22, 2.6, "dark"),
    (476.0, 124.0, 2.44, 9.0, 27, 2.6, "dark"),
    (496.8, 87.0, 7.4, 12.0, 28, 3.0, "concL"),
    (487.0, 103.8, 6.0, 2.6, 28, 2.4, "steelD"),
    (313.6, 57.4, 5.0, 2.6, -12, 2.6, "tan"),
]
SKIPS = [((331.9, 128.7), (339.0, 121.9)), ((234.0, 85.6), (244.2, 90.2))]  # open red skips, 2.5 m wide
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
    for x, y, w, length, turn, h, name in BOXES:
        K.frame((x, y, height(x, y)), turn)
        K.mat(name).box((-w / 2, -length / 2, 0.12), (w / 2, length / 2, h))
        if w > 2.3 and max(w, length) > 9:  # corrugated sides: ribs
            long_x = w > length
            half, across = max(w, length) / 2, min(w, length) / 2
            for t in np.arange(-half + 0.4, half - 0.2, 0.55):
                for s in (-1, 1):
                    c = (t, s * across) if long_x else (s * across, t)
                    d = (0.22, 0.06) if long_x else (0.06, 0.22)
                    K.cbox((*c, h / 2 + 0.05), (*d, h - 0.35))
    K.frame()
    for a, b in SKIPS:
        a, b = V(*a), V(*b)
        d = unit(b - a)
        length, z = math.dist(a, b), height(*a)
        K.frame((*a, z), math.degrees(math.atan2(d[1], d[0])))
        K.mat("red")
        for y in (-1.25, 1.15):
            K.box((0, y, 0.2), (length, y + 0.1, 2.1))
        for x in np.linspace(0, length - 0.1, 4):
            K.box((x, -1.25, 0.2), (x + 0.1, 1.25, 2.0))
        K.mat("mud").box((0.1, -1.15, 0.2), (length - 0.1, 1.15, 1.3))
    K.frame()
    K.mat("concL")
    for a, b, n, step in BEAMS:
        a, b = V(*a), V(*b)
        d = unit(b - a)
        for i in range(n):
            o = V(d[1], -d[0]) * step * i
            z = height(*a) + 0.42
            K.beam((*(a + o), z), (*(b + o), z), 0.7, 0.75)
    for i in range(2):  # blocks at the north end of the panel wall
        for k in range(5):
            K.cbox((338.2 + 1.25 * i + 0.24 * k, -1.2 - 1.2 * k, 0.75), (1.1, 1.1, 1.1))
    K.mat("rust")
    rng = np.random.default_rng(4)
    for x, y in [(434.6, y) for y in (73, 75, 77.4, 80)] + [(437.2, y) for y in (77, 79.4, 81.8, 84)]:
        K.cbox((x, y, height(x, y) + 0.45), (1.6 * rng.uniform(0.7, 1), 1.9, 0.8))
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


def lattice(K, p, q, w, bays, colours, foot=0.06, head=0.05):
    """Crane boom: four chords and zigzag bracing, pointed at both ends. colours: up to a fraction, name."""
    p, q = V(*p), V(*q)
    d = unit(q - p)
    side = unit(np.cross(d, V(0, 0, 1)))
    up = np.cross(side, d)
    stations = [0, foot, *np.linspace(foot, 1 - head, bays + 1)[1:-1], 1 - head, 1]

    def ring(t):
        s = w / 2 * min(1, 0.25 + 0.75 * t / foot, 0.35 + 0.65 * (1 - t) / head)
        return [p + (q - p) * t + side * s * a + up * s * b for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]

    for k, (s, t) in enumerate(zip(stations, stations[1:])):
        K.mat(next(name for limit, name in colours if (s + t) / 2 <= limit))
        a, b = ring(s), ring(t)
        for i in range(4):
            j = (i + 1) % 4
            K.beam(a[i], b[i], 0.17)
            K.beam(*((a[i], b[j]) if k % 2 else (a[j], b[i])), 0.09)
            K.beam(b[i], b[j], 0.09)


def crawler(K, centre, turn, gauge, length, wide, high):
    """The two tracks, as rounded bodies with shoes, and the beams between them."""
    K.frame((*centre, height(*centre) + 0.35), turn)
    for s in (-1, 1):
        r = high / 2
        oval = [
            (-length / 2 + r + r * math.cos(a), r + r * math.sin(a))
            for a in np.linspace(1.5, 0.5, 7) * math.pi
        ]
        oval = oval[::-1] + [(-x, z) for x, z in oval]
        K.mat("dark").extr(oval[::-1], s * gauge / 2 - wide / 2, s * gauge / 2 + wide / 2, "y")
        K.mat("steelD")
        for x in np.arange(-length / 2 + r, length / 2 - r + 0.01, 0.5):
            K.cbox((x, s * gauge / 2, high + 0.03), (0.32, wide + 0.1, 0.1))
    K.mat("steelD")
    for x in (-1.6, 1.6):
        K.box((x - 0.6, -gauge / 2, 0.6), (x + 0.6, gauge / 2, 1.5))
    K.lathe((0, 0, 1.4), (0, 0, high + 0.35), [(0, 1.7), (1, 1.7)], 20)
    K.frame()


def timber(K, centre, turn, size, gap=0.0):
    """Mats under a crane: beams across the tracks; `gap` leaves the middle open."""
    x, y = size
    K.frame((*centre, height(*centre)), turn)
    K.mat("pipeB")
    for a in np.arange(-x / 2 + 0.6, x / 2, 1.22):
        for lo, hi in ((-y / 2, -gap / 2), (gap / 2, y / 2)) if gap else ((-y / 2, y / 2),):
            K.box((a - 0.58, lo, 0.02), (a + 0.58, hi, 0.34))
    K.frame()


def house(K, centre, turn, base, paint, weights, length=9.0, wide=3.4):
    """Upper works of a crawler crane: machinery house, cab, winches and counterweight (guess: from above)."""
    K.frame((*centre, base), turn)
    K.mat(paint).box((-length * 0.62, -wide / 2, 0), (length * 0.3, wide / 2, 0.6))
    K.box((-length * 0.6, -wide / 2, 0.6), (-length * 0.12, wide / 2, 2.7))
    K.mat("dark").box((-length * 0.55, -wide / 2 - 0.02, 1.0), (-length * 0.2, wide / 2 + 0.02, 2.2))
    K.mat(paint).box((length * 0.12, wide / 2, 0.2), (length * 0.34, wide / 2 + 1.6, 2.5))
    K.mat("glass").box((length * 0.2, wide / 2 + 0.05, 1.2), (length * 0.34 + 0.02, wide / 2 + 1.62, 2.3))
    K.mat("steelD")
    for x in (-0.6, 1.2):
        K.tube((x, -1.1, 1.2), (x, 1.1, 1.2), 0.6, 14)
    K.mat(weights)
    for s in (-1, 1):
        for k in range(5):
            K.box(
                (-length * 0.86, s * wide * 0.52 - 1.1, 0.1 + 0.55 * k),
                (-length * 0.6, s * wide * 0.52 + 1.1, 0.6 + 0.55 * k),
            )
    K.frame()


def cranes(K):
    # yellow crane east of the trench, its boom over the store: foot and tip measured in two photos
    c, foot, tip = (398.0, 77.0), (398.3, 80.2, 3.6), (404.9, 127.0, 56.9)
    timber(K, c, 85, (14.0, 14.6), gap=5.6)
    crawler(K, c, 85, 9.4, 11.4, 1.5, 1.7)
    house(K, c, 82, 2.7, "craneY", "craneY", 10.5)
    lattice(K, foot, tip, 2.9, 30, ((0.66, "craneY"), (0.82, "craneR"), (0.94, "craneY"), (1, "craneR")))
    mast = (393.6, 68.0, 19.0)
    ropes(K, foot, tip, mast, (396.6, 69.6, 5.0), "craneY", 0.9)
    K.mat("black").beam(tip, (*tip[:2], 42), 0.07)
    K.mat("craneY").box((tip[0] - 0.5, tip[1] - 0.35, 40), (tip[0] + 0.5, tip[1] + 0.35, 42))

    # dark blue crane west of the tower. On 7 December its boom was let down over the yard to the north-east
    c, foot, tip = (261.6, 78.0), (263.8, 79.6, 3.4), (345.4, 135.6, 11.5)
    timber(K, c, -56, (17.0, 17.0))
    crawler(K, c, -56, 8.6, 11.8, 1.5, 1.8)
    house(K, c, 34, 2.8, "white", "craneB", 10.5)
    lattice(K, foot, tip, 2.7, 38, ((1, "craneB"),))
    ropes(K, foot, tip, (261.0, 86.0, 15.5), (256.4, 74.4, 5.0), "craneB", 0.97)


def ropes(K, foot, tip, mast, back, paint, end):
    """Back mast with its stays, and the pendants to the head of the boom (guess: the mast's lean)."""
    foot, tip, mast, back = V(*foot), V(*tip), V(*mast), V(*back)
    side = unit(np.cross(tip - foot, V(0, 0, 1)))
    K.mat(paint)
    for s in (-1, 1):
        K.beam(foot + side * s * 1.3, mast + side * s * 0.7, 0.35)
    K.beam(mast - side * 0.9, mast + side * 0.9, 0.4)
    K.mat("black")
    for s in (-0.7, 0.7):
        K.beam(mast + side * s, back + side * s, 0.06)
        K.beam(mast + side * s, foot + (tip - foot) * end + side * s, 0.06)


def small_cranes(K):
    """Telescopic cranes: a blue one on tracks, its boom down, and a white one on wheels in the pipe store."""
    crawler(K, (431.6, 115.6), -10, 5.2, 8.4, 0.9, 1.1)
    K.frame((431.6, 115.6, height(431, 115) + 1.6), -10)
    K.mat("blue").box((-4.0, -1.5, 0), (2.2, 1.5, 1.4))
    K.box((-4.4, -1.6, 0), (-3.0, 1.6, 2.0))
    K.box((0.2, 1.5, 0), (2.2, 2.6, 1.9))
    K.mat("white").beam((-3.0, 0, 1.9), (11.0, 0, 2.3), 0.95, 1.1)
    K.mat("blue").beam((11.0, 0, 2.3), (13.6, 0, 1.8), 0.7, 0.8)
    K.frame()
    K.frame((409.6, 22.4, height(409, 22)), 64)
    K.mat("white").box((-4.4, -1.4, 0.9), (4.4, 1.4, 1.7))
    K.box((-3.6, -1.3, 1.7), (-0.6, 1.3, 2.9))
    K.mat("dark")
    for x in (-3.2, -1.2, 1.4, 3.4):
        for s in (-1, 1):
            K.tube((x, s * 1.0, 0.6), (x, s * 1.45, 0.6), 0.6, 12)
    K.mat("steelD")
    for x in (-4.0, 4.0):
        K.beam((x, -3.2, 0.6), (x, 3.2, 0.6), 0.3)
    K.mat("white").beam((-2.4, 0, 2.9), (7.0, 0, 16.0), 0.8, 0.95)
    K.beam((7.0, 0, 16.0), (9.8, 0, 19.9), 0.55, 0.65)
    K.frame()


def lying_booms(K):
    """Spare lattice boom sections along the east road."""
    for a, b, w in (((464.8, 141.6), (465.6, 158.0), 2.4), ((468.0, 142.0), (468.4, 160.0), 2.4)):
        lattice(K, (*a, 1.5), (*b, 1.5), w, 9, ((1, "grey"),), 0.02, 0.02)
    K.mat("orange").box((461.6, 136.8, 0.1), (467.8, 139.6, 1.6))
    K.mat("craneB")
    for k in range(7):  # A-shaped racks
        y = 170.4 + 1.5 * k
        K.beam((461.4, y, 0.1), (463.4, y, 2.6), 0.18)
        K.beam((465.4, y, 0.1), (463.4, y, 2.6), 0.18)
        K.beam((465.4, y, 0.2), (469.0, y, 0.2), 0.18)


def build():
    K = Kit("GRP_works1")
    pipes(K)
    frames(K)
    forms(K)
    stores(K)
    cranes(K)
    small_cranes(K)
    lying_booms(K)
    return K.done()
