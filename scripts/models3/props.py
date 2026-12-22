"""Yard equipment for buildlot.py: vehicles, trailers, cranes, stands, racks and stacked material.

Sizes are the usual ones of such vehicles, checked by eye against RGV Aerial Photography's pictures of June
and October 2026. Each function draws round the origin of the kit's frame, long side along x, foot at z 0."""

import math

import numpy as np

# mostly white wrap, dark parts and cardboard; bright colours are rare in the pictures
LOADS = ("white",) * 7 + ("grey",) * 4 + ("black",) * 4 + ("steelD",) * 4 + ("tan",) * 3 + ("rust", "blue")
PAINTS = ("white", "white", "white", "black", "steelD", "grey", "grey", "red", "blue")


def wheels(K, xs, half, r=0.42, width=0.3):
    K.mat("black")
    for x in xs:
        for s in (-1, 1):
            K.tube((x, s * half, r), (x, s * (half - width), r), r, 8)


def car(K, g):
    """Pickup, two in three, or a closed car."""
    paint = PAINTS[g.integers(len(PAINTS))]
    pickup = g.random() < 0.66
    length = 5.7 if pickup else 4.7
    a = length / 2
    K.mat(paint).box((-a, -0.97, 0.45), (a, 0.97, 1.12))
    x0, x1 = (-0.7, 1.25) if pickup else (-1.9, 1.0)
    roof = [(x0, 1.12), (x1 + 0.5, 1.12), (x1 - 0.15, 1.82), (x0 + 0.2, 1.82)]
    K.mat("glass").extr(roof, -0.88, 0.88, "y")
    K.mat(paint).box((x0 + 0.15, -0.8, 1.8), (x1 - 0.15, 0.8, 1.88))
    if pickup:
        K.mat("dark").box((-a + 0.15, -0.8, 1.1), (x0 - 0.1, 0.8, 1.14))
    wheels(K, (-a + 1.0, a - 1.0), 1.0, 0.38, 0.25)


def tractor(K, x, paint="white"):
    """Cab of a road train; x: its rear axle."""
    K.mat("steelD").box((x - 1.0, -0.5, 0.7), (x + 5.2, 0.5, 1.0))
    K.mat(paint)
    K.box((x + 1.6, -1.2, 0.9), (x + 3.9, 1.2, 3.3))
    K.box((x + 3.9, -1.0, 0.8), (x + 5.6, 1.0, 2.0))
    K.mat("glass").box((x + 3.88, -1.05, 2.1), (x + 3.96, 1.05, 3.0))
    wheels(K, (x - 0.5, x + 0.8, x + 4.6), 1.2, 0.5)


def tanker(K, cab=True):
    """Trailer with a round tank, 13 m."""
    K.mat("tankW").tank((-7.0, 0, 2.2), (5.6, 0, 2.2), 1.15, 0.4, 16)
    K.mat("steelD").box((-6.4, -0.5, 0.8), (5.0, 0.5, 1.1))
    wheels(K, (-5.6, -4.3), 1.2, 0.5)
    if cab:
        tractor(K, 5.2)


def flatbed(K, load, g, cab=False):
    K.mat("steelD").box((-6.8, -1.25, 1.1), (6.6, 1.25, 1.4))
    wheels(K, (-5.6, -4.3), 1.2, 0.5)
    K.mat("steelD").box((4.4, -0.8, 0), (4.6, 0.8, 1.1))
    if load:
        K.mat(load)
        for y in (-0.75, 0, 0.75):
            K.tube((-6.2, y, 1.75), (6.0 - g.random(), y, 1.75), 0.34, 8)
    if cab:
        tractor(K, 6.0)


def van_trailer(K, length=16.0):
    K.mat("white").box((-length / 2, -1.28, 1.15), (length / 2, 1.28, 4.0))
    wheels(K, (-length / 2 + 1.4, -length / 2 + 2.7), 1.2, 0.5)
    K.mat("steelD").box((length / 2 - 3.2, -0.8, 0), (length / 2 - 3.0, 0.8, 1.15))


def container(K, m="white", length=6.1, height=2.6):
    a = length / 2
    K.mat(m).box((-a, -1.22, 0.15), (a, 1.22, height))
    K.mat("steelD")
    for x in np.arange(-a + 0.6, a, 1.2):  # ribs
        K.box((x, -1.26, 0.2), (x + 0.12, 1.26, height - 0.1))


def office(K, length=9.0, width=6.0):
    """Site office made of two units under one roof."""
    a, b = length / 2, width / 2
    K.mat("grey").box((-a, -b, 0.4), (a, b, 3.1))
    K.mat("white").box((-a - 0.15, -b - 0.15, 3.1), (a + 0.15, b + 0.15, 3.3))
    K.mat("glass")
    for x in np.arange(-a + 1.0, a - 1.5, 2.6):
        K.box((x, -b - 0.04, 1.5), (x + 1.2, b + 0.04, 2.5))
    K.mat("steelD").box((-a, -b, 0), (a, b, 0.4))


def crane(K, m="blue", boom=24.0, raised=0.08):
    """Mobile crane with its boom laid forward."""
    K.mat(m).box((-6.0, -1.35, 0.9), (6.0, 1.35, 1.9))
    K.box((-5.6, -1.3, 1.9), (-2.2, 1.3, 3.3))
    K.box((4.2, -1.3, 1.9), (6.4, 1.3, 3.1))
    K.mat("glass").box((6.2, -1.1, 2.2), (6.45, 1.1, 3.0))
    foot = np.array([-3.4, 0, 3.2])
    way = np.array([math.cos(raised), 0, math.sin(raised)])
    K.mat("white")
    for t0, t1, w in ((0, 0.45, 1.1), (0.4, 0.75, 0.9), (0.7, 1.0, 0.7)):
        K.beam(foot + way * boom * t0, foot + way * boom * t1, w)
    K.mat("steelD").box((-0.6, -3.2, 0.5), (0.0, 3.2, 0.8))
    K.box((3.4, -3.2, 0.5), (4.0, 3.2, 0.8))
    wheels(K, (-5, -3.5, -2.0, 1.6, 3.0, 4.9), 1.35, 0.62)


def telehandler(K, m="yellow", reach=7.0):
    K.mat(m).box((-2.4, -0.9, 0.7), (2.0, 0.9, 1.5))
    K.beam((-2.2, 0.35, 2.0), (reach - 2.0, 0.35, 2.6), 0.42)
    K.mat("glass").box((-0.8, -0.95, 1.5), (0.7, -0.05, 2.5))
    wheels(K, (-1.6, 1.5), 1.15, 0.6)


def ring_stand(K, m, r=5.0, height=1.6, legs=8, width=0.8, gap=False):
    """Round stand for a barrel section; gap: the segments of the lifting rings do not touch."""
    n = 32
    K.mat(m)
    for i in range(n):
        if gap and i % 8 == 7:
            continue
        a, b = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
        p = [(q * math.cos(t), q * math.sin(t)) for q, t in ((r, a), (r, b), (r - width, b), (r - width, a))]
        K.prism(p, height - 0.7, height)
    for i in range(legs):
        t = 2 * math.pi * (i + 0.5) / legs
        c, s = math.cos(t), math.sin(t)
        K.beam(
            ((r - width / 2) * c, (r - width / 2) * s, 0), ((r - 0.4) * c, (r - 0.4) * s, height - 0.6), 0.4
        )
        K.beam(((r - 0.4) * c, (r - 0.4) * s, 0.12), ((r + 0.5) * c, (r + 0.5) * s, 0.12), 0.5, 0.24)


def spider(K, m="white", r=5.0):
    """Flat star-shaped frame."""
    K.mat(m)
    for i in range(6):
        t = math.pi * i / 3
        K.beam((0, 0, 0.5), (r * math.cos(t), r * math.sin(t), 0.5), 0.35)
        u = t + math.pi / 3
        K.beam(
            (0.7 * r * math.cos(t), 0.7 * r * math.sin(t), 0.5),
            (0.7 * r * math.cos(u), 0.7 * r * math.sin(u), 0.5),
            0.25,
        )
    K.tube((0, 0, 0), (0, 0, 0.8), 0.6, 12)


def dish(K, r=5.2):
    """Shallow steel dome lying on the ground, with ribs."""
    K.mat("steel").lathe((0, 0, 0), (0, 0, 1.0), [(0, r), (0.5, r * 0.8), (0.85, r * 0.45), (1, 0.4)], 28)
    K.mat("white")
    for i in range(12):
        t = math.pi * i / 6
        c, s = math.cos(t), math.sin(t)
        K.beam((0.5 * c, 0.5 * s, 1.05), (r * 0.8 * c, r * 0.8 * s, 0.6), 0.18)


def gantry(K, span=12.0, height=6.5):
    """White portal frame on two feet."""
    K.mat("white")
    for s in (-1, 1):
        K.beam((s * span / 2, 0, 0), (s * span / 2, 0, height), 0.45)
        K.beam((s * span / 2, -2.4, 0.25), (s * span / 2, 2.4, 0.25), 0.5)
    K.beam((-span / 2 - 1, 0, height), (span / 2 + 1, 0, height), 0.55, 0.9)


def pipes(K, m, length, count, r, g):
    """Bundle of pipes or bars on sleepers."""
    K.mat("tan")
    for x in (-length * 0.35, length * 0.35):
        K.box((x - 0.1, -count * r, 0), (x + 0.1, count * r, 0.2))
    K.mat(m)
    for i in range(count):
        y = (2 * i + 1 - count) * r
        K.tube((-length / 2 + g.random() * 0.5, y, 0.2 + r), (length / 2, y, 0.2 + r), r, 6)


def stack(K, g, size=1.2, top=1.8, loads=LOADS):
    """Pallet with a load."""
    a, b, h = size * g.uniform(0.35, 0.6), size * g.uniform(0.35, 0.6), g.uniform(0.35, 1) * top
    K.mat("tan").box((-a - 0.05, -b - 0.05, 0), (a + 0.05, b + 0.05, 0.14))
    K.mat(loads[g.integers(len(loads))]).box((-a, -b, 0.14), (a, b, h))


def crate_row(K, g, count, pitch=2.3, width=3.4):
    """White lattice frames that stand side by side."""
    K.mat("white")
    for i in range(count):
        x = (i - (count - 1) / 2) * pitch
        w = pitch * 0.42
        z = 0.5 + 0.9 * g.random()
        for y in (-width / 2, 0, width / 2):
            K.beam((x - w, y, z), (x + w, y, z), 0.14)
        for u in (-w, 0, w):
            K.beam((x + u, -width / 2, z), (x + u, width / 2, z), 0.14)
        K.box((x - w, -width / 2, 0), (x - w + 0.12, -width / 2 + 0.12, z))
        K.box((x + w - 0.12, width / 2 - 0.12, 0), (x + w, width / 2, z))


def pallet_rack(K, length, g, levels=3, height=1.6, depth=2.4, bay=2.8):
    """Outdoor storage rack along x, loaded on every level."""
    n = max(1, round(length / bay))
    K.mat("black")
    for i in range(n + 1):
        x = -length / 2 + length * i / n
        for y in (-depth / 2, depth / 2):
            K.beam((x, y, 0), (x, y, levels * height), 0.12)
    for z in range(1, levels + 1):
        for y in (-depth / 2, depth / 2):
            K.beam((-length / 2, y, z * height - 0.15), (length / 2, y, z * height - 0.15), 0.1, 0.14)
    for level in range(levels + 1):
        for i in range(n):
            if g.random() < (0.85 if level < levels else 0.7):
                x = -length / 2 + length * (i + 0.5) / n
                a, b, h = bay * g.uniform(0.25, 0.43), depth * g.uniform(0.3, 0.46), g.uniform(0.5, 1.25)
                y, z = g.uniform(-0.15, 0.15), level * height
                K.mat(LOADS[g.integers(len(LOADS))]).box((x - a, y - b, z), (x + a, y + b, z + h))
