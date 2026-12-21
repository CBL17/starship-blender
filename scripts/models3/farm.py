"""Tank farm + horizontal-tank pit + buildings between the pad and the road.

Positions come from one least-squares fit of the video (frames 300, 500, 700), the public-domain NOAA aerial
of early 2026 and three 4K aerials of November and December 2026. That fit puts the ground here about 1.4 m
above the launch pad (GRADE). The state shown is 12 December 2026."""

import math

import numpy as np

from kit import Kit, V, unit


def vtank(K, x, y, top, r, z0=0.9, legs=True, gn=False, m="white"):
    K.mat(m).tank((x, y, z0), (x, y, top), r, 0.45, 32)
    K.mat("steelD")
    for z in np.arange(z0 + 3, top - 2, 3.05):
        K.lathe((x, y, z - 0.03), (x, y, z + 0.03), [(0, r + 0.015), (1, r + 0.015)], 32, False)
    if legs:
        for i in range(4):
            a = math.pi / 4 + i * math.pi / 2
            K.mat("concD").beam(
                (x + r * 0.8 * math.cos(a), y + r * 0.8 * math.sin(a), 0),
                (x + r * 0.8 * math.cos(a), y + r * 0.8 * math.sin(a), z0 + 1.2),
                0.3,
            )
    K.mat("concL").box((x - r - 0.5, y - r - 0.5, 0), (x + r + 0.5, y + r + 0.5, 0.35))
    K.mat("steel").tube((x, y, top - 0.1), (x, y, top + 0.35), 0.22, 8)
    K.pipe([(x + r + 0.18, y, 0.8), (x + r + 0.18, y, top - 1.2), (x + 0.3, y, top + 0.25)], 0.09, 6)


def crate(K, c, d, z=0, m="white", yaw=0, ribs=True):
    T = K.T.copy()
    K.frame((c[0], c[1], z), yaw)
    K.mat(m).box((-d[0] / 2, -d[1] / 2, 0.12), (d[0] / 2, d[1] / 2, d[2]))
    K.mat("steelD")
    for x in (-d[0] / 2, d[0] / 2):
        for y in (-d[1] / 2, d[1] / 2):
            K.box((x - 0.08, y - 0.08, 0), (x + 0.08, y + 0.08, d[2] + 0.05))
    if ribs:
        K.mat(m)
        n = int(d[0] / 0.32)
        for i in range(n):
            x = -d[0] / 2 + 0.16 + (d[0] - 0.32) * i / max(1, n - 1)
            K.box((x - 0.07, -d[1] / 2 - 0.05, 0.25), (x + 0.07, d[1] / 2 + 0.05, d[2] - 0.15))
    K.T = T


def car(K, x, y, yaw, m="dark", truck=False):
    T = K.T.copy()
    K.frame((x, y, 0), yaw)
    L = 5.6 if truck else 4.6
    prof = [
        (-L / 2, 0.45),
        (L / 2, 0.45),
        (L / 2, 1.0),
        (L / 2 - 1.2, 1.12),
        (L / 2 - 1.9, 1.75),
        (L / 2 - 3.2, 1.8),
    ] + ([(L / 2 - 3.5, 1.1), (-L / 2, 1.1)] if truck else [(-L / 2 + 0.4, 1.6), (-L / 2, 1.0)])
    K.mat(m).extr(prof, -0.92, 0.92, "y")
    K.mat("glass").extr(
        [(L / 2 - 1.25, 1.16), (L / 2 - 1.88, 1.7), (L / 2 - 3.1, 1.74), (L / 2 - 3.1, 1.16)],
        -0.94,
        0.94,
        "y",
    )
    K.mat("black")
    for a in (-L / 2 + 1, L / 2 - 1):
        for s in (-0.8, 0.8):
            K.tube((a, s - 0.12, 0.36), (a, s + 0.12, 0.36), 0.36, 12)
    K.T = T


GRADE = 1.4  # ground level of the farm above the launch pad (z = 0)
WALL_FOOT = 1.7  # ground level along the south face of the blast wall
TANK_R, TANK_Z = 1.65, 5.55  # horizontal tanks: radius, axis height
HEADER_Z = 9.05  # brown header pipes, straight above the tank crowns
RUN_Z = 2.4  # axis of the big pipes that run just above the ground
UP = V(0, 0, 1)


def flange(K, c, d, r, bolts=0, m="steel"):
    """Bolted flange pair on a pipe of radius r. c = centre, d = pipe direction."""
    c, d = V(*c), unit(V(*d))
    K.mat(m)
    n = 16 if r > 0.15 else 8
    for s in (-1, 1):
        K.tube(c + d * s * 0.02, c + d * s * (0.05 + 0.2 * r), r * 1.38, n)
    if bolts:
        _, a, b = K._fr(c, c + d)
        w = 0.1 + 0.25 * r
        for i in range(bolts):
            t = 2 * math.pi * i / bolts
            p = c + (a * math.cos(t) + b * math.sin(t)) * r * 1.27
            K.beam(p - d * w, p + d * w, 0.05)


def blind(K, c, d, r, bolts=8):
    """Closed pipe end: flange pair and a thick cover plate. d points out of the pipe."""
    c, d = V(*c), unit(V(*d))
    flange(K, c, d, r, bolts)
    K.mat("steelD").tube(c + d * 0.1, c + d * 0.2, r * 1.3, 16)


def hand_valve(K, c, d, r, m="red"):
    """Small gate valve: body, bonnet and handwheel; flanges on the larger sizes."""
    c, d = V(*c), unit(V(*d))
    n = 6 if r < 0.1 else 10
    K.mat("steel").lathe(
        c - d * 2.4 * r, c + d * 2.4 * r, [(0, r), (0.3, 1.6 * r), (0.7, 1.6 * r), (1, r)], n
    )
    if r >= 0.1:
        for s in (-2.4, 2.4):
            K.tube(c + d * (s * r - 0.02), c + d * (s * r + 0.02), 1.9 * r, n)
    K.beam(c, c + UP * 4.5 * r, 0.8 * r)
    K.mat(m).tube(c + UP * 4.4 * r, c + UP * 4.7 * r, 1.9 * r, n)


def actuated_valve(K, x, y, z, m, small=False):
    """Quarter-turn valve with its spring-return actuator lying along the pipe (local +x)."""
    K.mat("steel").lathe(
        (x - 0.3, y, z), (x + 0.3, y, z), [(0, 0.24), (0.3, 0.33), (0.7, 0.33), (1, 0.24)], 12
    )
    for s in (-0.34, 0.34):
        flange(K, (x + s, y, z), (1, 0, 0), 0.22)
    K.mat("steelD").tube((x, y, z + 0.25), (x, y, z + 0.5), 0.09, 8)
    top = z + 0.74
    if small:
        K.mat(m).tube((x - 0.5, y, top), (x + 0.45, y, top), 0.24, 12)
        K.mat("steelD").tube((x - 0.06, y, top), (x + 0.02, y, top), 0.26, 12)
        return
    K.mat(m).tube((x - 1.15, y, top), (x - 0.12, y, top), 0.2, 12)  # spring can
    K.cbox((x + 0.22, y, top), (0.5, 0.5, 0.44))  # yoke housing
    K.tube((x + 0.47, y, top), (x + 0.92, y, top), 0.25, 12)  # air cylinder
    K.mat("steelD").tube((x - 0.12, y, top), (x - 0.02, y, top), 0.24, 12)
    K.tube((x + 0.68, y, top), (x + 0.72, y, top), 0.27, 12)
    K.mat("steel").pipe(
        [
            (x - 0.9, y + 0.2, top),
            (x - 0.9, y + 0.3, top + 0.2),
            (x + 0.6, y + 0.3, top + 0.2),
            (x + 0.6, y + 0.22, top),
        ],
        0.02,
        4,
    )


def valve_skid(K, start, yaw, branches, pitch, end, stack=2.45, first=1.6, valve=1.0):
    """Row of vent branches on a big pipe: valve with actuator, then an open upright stack.

    The pipe starts at `start` and runs along local -y for `end` metres; branches point to local +x."""
    K.frame((*start, 0), yaw)
    z = RUN_Z
    K.mat("pipeB").tube((0, 0, z), (0, -end, z), 0.36, 16)
    flange(K, (0, -0.35, z), (0, 1, 0), 0.36, 8)
    ys = [-first - pitch * i for i in range(len(branches))]
    for y, m in zip(ys, branches):
        K.mat("pipeB").tube((0.2, y, z), (stack, y, z), 0.19, 10)
        K.tube((stack, y, GRADE), (stack, y, z + 0.55), 0.19, 12)
        K.mat("black").tube((stack, y, z + 0.55), (stack, y, z + 0.56), 0.15, 10)
        flange(K, (stack - 0.45, y, z), (1, 0, 0), 0.19)
        actuated_valve(K, valve, y, z, m, m == "steel")
        K.mat("steelD").beam((valve + 0.7, y, GRADE), (valve + 0.7, y, z - 0.18), 0.12)
    K.mat("steelD")
    x0, x1, y0, y1 = -0.55, stack + 0.35, ys[-1] - 0.5, ys[0] + 0.5
    for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        K.beam((*a, GRADE + 0.05), (*b, GRADE + 0.05), 0.1)
    for y in (ys[0] + 0.55, -end + 0.45):
        K.beam((0, y, GRADE), (0, y, z - 0.3), 0.3, 0.5)
    K.frame()


def bottle(K, x, y, h, r=0.38):
    """Grey upright gas bottle on a skirt, with its small valve and tubing."""
    K.mat("grey").tank((x, y, GRADE + 0.25), (x, y, GRADE + h), r, 0.7, 16)
    K.mat("steelD").tube((x, y, GRADE), (x, y, GRADE + 0.45), r * 0.8, 12)
    K.mat("steel").tube((x, y, GRADE + h - 0.05), (x, y, GRADE + h + 0.2), 0.05, 6)
    K.pipe([(x, y, GRADE + h + 0.15), (x + 0.55, y, GRADE + h + 0.15), (x + 0.55, y, GRADE + 0.4)], 0.025, 5)


def cabinet(K, x, y, yaw, d, m="black"):
    """Control cabinet with a light cap and a door line."""
    K.frame((x, y, GRADE), yaw)
    K.mat(m).box((-d[0] / 2, -d[1] / 2, 0.1), (d[0] / 2, d[1] / 2, d[2]))
    K.mat("grey").box(
        (-d[0] / 2 - 0.04, -d[1] / 2 - 0.04, d[2]), (d[0] / 2 + 0.04, d[1] / 2 + 0.04, d[2] + 0.04)
    )
    K.mat("steelD").box((-0.02, -d[1] / 2 - 0.02, 0.15), (0.02, -d[1] / 2, d[2] - 0.05))
    K.frame()


def horizontal_tank(K, cap, tee, south, north, stubs, saddles, clamps):
    """One tank and its header pipe. cap/tee = south/north end of the header.

    south/north = how far the tank runs past those ends; stubs and clamps = distances of the risers
    and of the bolted joints from the tee."""
    d = unit(tee - cap)
    a = V(-d[1], d[0], 0)
    p, q = cap - d * south + UP * TANK_Z, tee + d * north + UP * TANK_Z
    K.mat("white").tank(p, q, TANK_R, 0.55, 32)
    # white steel saddles on dark plinths
    plinth, low = GRADE + 1.2, TANK_Z - TANK_R
    for t in np.linspace(3.2, np.linalg.norm(q - p) - 3.2, saddles):
        c = p + d * t
        c[2] = 0
        K.mat("concD").hexa(
            [
                c + a * i - d * j + UP * z
                for z in (0, plinth)
                for i, j in ((1.5, 0.35), (-1.5, 0.35), (-1.5, -0.35), (1.5, -0.35))
            ]
        )
        K.mat("white").hexa(
            [
                c + a * i * w - d * j * 0.12 + UP * z
                for z, w in ((plinth, 1.2), (low + 0.7, 1.28))
                for i, j in ((1, 1), (-1, 1), (-1, -1), (1, -1))
            ]
        )
        for w in (-0.9, 0, 0.9):
            K.beam(c + a * w + UP * plinth, c + a * w + UP * (low + 0.3), 0.06, 0.5)
    top = UP * HEADER_Z
    r = 0.34
    K.mat("pipeB").tube(cap + top, tee + top, r, 16)
    blind(K, cap + top, -d, r)
    for t in clamps:
        flange(K, tee + top - d * t, d, r, 8)
    crown = TANK_Z + TANK_R
    for t in stubs:
        c = tee - d * t
        K.mat("pipeB")
        K.lathe(c + top - d * 0.45, c + top + d * 0.45, [(0, r + 0.03), (1, r + 0.03)], 14)  # reinforced tee
        K.lathe(  # the branch narrows from the header to the tank nozzle
            c + UP * (crown + 0.05),
            c + top,
            [(0, 0.17), (0.42, 0.17), (0.62, 0.27), (1, 0.27)],
            12,
            False,
        )
        flange(K, c + UP * (crown + 0.16), UP, 0.19)
        K.mat("white").tube(c + UP * (crown - 0.06), c + UP * (crown + 0.08), 0.3, 12)
    # lifting lugs beside the header, and a capped nozzle on the north head
    for t in (5.9, np.linalg.norm(tee - cap) - 0.5):
        c = tee - d * t + a * 0.5 + UP * (crown - 0.12)
        K.mat("white").beam(c, c + UP * 0.36, 0.3, 0.06, up=a)
    c = q - d * 1.35 - a * 0.1 + UP * (TANK_R - 0.12)
    K.mat("white").tube(c, c + UP * 0.3, 0.14, 8)
    K.mat("steel").tube(c + UP * 0.3, c + UP * 0.37, 0.24, 10)


def head_vent(K, stub, drop, z, foot):
    """Thin vent line: up from a tank head, across, and down to `foot`."""
    K.mat("pipeB").pipe([(*stub, TANK_Z + TANK_R - 0.1), (*stub, z), (*drop, z), (*drop, foot)], 0.07, 6)
    K.mat("steel").tube((*stub, TANK_Z + TANK_R), (*stub, TANK_Z + TANK_R + 0.12), 0.15, 8)


def pit(K):
    """5 + 6 horizontal tanks with their header pipes, manifolds, white return pipes and vent-valve skids."""
    caps = [V(17.50 + 3.757 * k, 67.95 + 0.843 * k, 0) for k in range(5)]
    tees = [V(12.76 + 3.805 * k, 94.97 + 0.80 * k, 0) for k in range(5)]
    for c, t in zip(caps, tees):
        horizontal_tank(K, c, t, 5.3, 5.95, (1.0, 7.0, 13.3, 19.6, 25.9), 6, (0.42, 8.3, 16.2))
    west = tees
    caps = [V(43.48 + 3.766 * k, 80.87 + 0.816 * k, 0) for k in range(6)]
    tees = [V(40.47 + 3.772 * k, 97.05 + 0.802 * k, 0) for k in range(6)]
    for k, (c, t) in enumerate(zip(caps, tees)):
        stubs = (1.0, 5.0, 10.4, 15.6) if k < 4 else (2.6, 5.2, 10.5, 15.7)
        horizontal_tank(K, c, t, 7.2, 2.85, stubs, 4, (0.6 if k < 5 else 1.8,))
    # north manifolds: bank A drops to the skid between the banks, B1-B3 to a low pipe beside it,
    # B4-B6 to the east skid. clamps = bolted joints, as distances from the closed end
    h = HEADER_Z
    for end, drop, foot, tap, clamps in (
        ((12.17, 94.85), (30.92, 99.0), RUN_Z, west, (17.85,)),
        ((48.6, 98.8), (37.05, 96.35), RUN_Z, tees[:3], (3.85, 8.9)),
        ((51.24, 99.34), (62.55, 101.74), RUN_Z, tees[3:], (9.75,)),
    ):
        e, g = V(*end, h), V(*drop, h)
        d = unit(g - e)
        K.mat("pipeB").pipe([e, g, V(*drop, foot - 0.36)], 0.36, 16, 3)
        blind(K, e, -d, 0.36)
        for t in clamps:
            flange(K, e + d * t, d, 0.36, 8)
        flange(K, V(*drop, foot + 0.75), UP, 0.36, 8)
        K.mat("steelD").beam(V(*drop, GRADE), V(*drop, foot - 0.3), 0.4)
        for t in tap:
            K.mat("pipeB").tube(t + UP * h - d * 0.5, t + UP * h + d * 0.5, 0.39, 14)
    # thin vapour lines across the crowns, and the vent lines on the tank heads
    for a, b in (((43.0, 78.1), (63.6, 82.6)), ((11.3, 98.5), (28.0, 101.9))):
        a, b = V(*a, 8.0), V(*b, 8.0)
        K.mat("pipeB").tube(a, b, 0.07, 8)
        for i in range(6):
            c = a + (b - a) * (i + 0.24) / 5.45
            K.beam(c - UP * 0.9, c, 0.1)
    for k in (0, 1, 3, 4):
        q = tees[k] + V(-0.29, 1.55, 0)
        head_vent(K, q[:2], (q[0] - 1.7, q[1] - 0.33), 8.95, 7.7)
    head_vent(K, (26.87, 102.1), (29.0, 102.5), 9.3, GRADE)
    white_returns(K)
    # vent skids: actuated valves in front of open stacks, on the ends of the three down pipes
    colours = ("red", "steel", "yellow", "yellow")
    valve_skid(K, (30.99, 99.0), 9.6, colours, 0.82, 4.95, first=1.75)
    blind(K, (31.82, 94.1, RUN_Z), (0.166, -0.986, 0), 0.36)
    valve_skid(K, (62.55, 101.74), 11.9, ("red", "steel", "red", "yellow"), 0.88, 4.3, first=1.05)
    # third skid lies east-west: two valves on its west end, three beyond the flange
    K.frame((38.1, 91.25, 0), 12.2)
    K.mat("pipeB").pipe([(-0.0, 4.9, RUN_Z), (0, 0, RUN_Z), (-6.7, 0, RUN_Z)], 0.36, 16)
    flange(K, (-3.5, 0, RUN_Z), (1, 0, 0), 0.36, 8)
    flange(K, (0, 2.0, RUN_Z), (0, 1, 0), 0.36, 8)
    blind(K, (-6.7, 0, RUN_Z), (-1, 0, 0), 0.36)
    K.mat("steelD")
    for x in (-6.2, -3.9, -0.6):
        K.beam((x, 0, GRADE), (x, 0, RUN_Z - 0.3), 0.5, 0.3)
    T = K.T.copy()
    for x, m, valve, stack in (
        (-5.75, "red", 0.75, 2.1),
        (-4.5, "red", 0.75, 2.1),
        (-3.0, "steel", 1.35, 2.75),
        (-2.25, "yellow", 1.35, 2.75),
        (-1.5, "red", 1.35, 2.75),
    ):
        K.T = T @ np.array([[0, -1, 0, x], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
        K.mat("pipeB").tube((0.2, 0, RUN_Z), (stack, 0, RUN_Z), 0.19, 10)
        K.tube((stack, 0, GRADE), (stack, 0, RUN_Z + 0.55), 0.19, 12)
        K.mat("black").tube((stack, 0, RUN_Z + 0.55), (stack, 0, RUN_Z + 0.56), 0.15, 10)
        actuated_valve(K, valve, 0, RUN_Z, m, m == "steel")
    K.frame()
    # low feeds from the skids up into the belly of the nearest tank
    for path in (
        [(37.8, 94.2), (41.15, 94.95)],
        [(63.44, 97.5), (63.65, 96.3), (60.3, 95.55)],
    ):
        path = [(*p, RUN_Z) for p in path]
        K.mat("pipeB").pipe([*path, (*path[-1][:2], TANK_Z - TANK_R + 0.15)], 0.34, 14)
        flange(K, (*path[-1][:2], TANK_Z - TANK_R - 0.25), UP, 0.34, 8)
    bottle(K, 31.7, 100.15, 2.7)
    bottle(K, 33.75, 91.85, 2.55)
    bottle(K, 63.2, 102.75, 2.3)
    bottle(K, 38.85, 108.8, 2.2)
    cabinet(K, 30.0, 97.7, 11, (0.8, 0.7, 1.45))
    cabinet(K, 62.0, 100.1, 11, (0.8, 0.7, 1.45))
    # small lines on posts along the last tank of bank A, and a lamp post
    feet = [V(31.6, 83.0, 0), V(30.84, 89.82, 0), V(30.27, 92.95, 0), V(29.78, 95.47, 0)]
    for p in feet:
        K.mat("black").beam(p + UP * GRADE, p + UP * 3.9, 0.12)
        K.beam(p + V(-0.4, -0.08, 3.85), p + V(0.4, 0.08, 3.85), 0.1)
    for s, r in ((-0.3, 0.05), (-0.1, 0.035), (0.1, 0.05), (0.3, 0.03)):
        K.mat("pipeB").pipe([p + V(s, s * 0.2, 3.93) for p in feet], r, 6)
    K.mat("black").beam((36.28, 96.01, GRADE), (36.28, 96.01, 4.6), 0.16)
    K.cbox((36.15, 96.0, 4.7), (0.6, 0.35, 0.25))


def white_returns(K):
    """White return pipes. Two twins run low from the wall, arch over at about 8.7 m, then dive to a low run
    under the nearest tank of each bank. Shape from two aerials, arch height and place from the video."""
    belly = TANK_Z - TANK_R + 0.45  # the risers end inside the tank shells
    K.mat("white")
    for east, north, dive, tank in (
        (0, 0, (34.75, 83.4, 1.8), (31.9, 82.6)),
        (1.8, 1.3, (36.9, 84.5, 2.7), (43.5, 86.2)),
    ):
        arch = [(39.7, 64.6, 2.3), (37.5, 72.2, 2.3), (36.7, 77.3, 8.7), (36.5, 77.9, 8.7)]
        arch = [(x + east, y + north, z) for x, y, z in arch]
        K.mat("white").pipe([*arch, dive, (*tank, dive[2]), (*tank, belly)], 0.7, 20, 2.6)
        d = unit(V(*arch[1]) - V(*arch[0]))
        for t in (1.2, 5.4):  # bolted joints and pipe stands on the low run from the wall
            c = V(*arch[0]) + d * t
            flange(K, c, d, 0.7, 16, "white")
            K.mat("concD").beam((c[0], c[1] + 0.6, 0), (c[0], c[1] + 0.6, 1.65), 1.3, 0.5)
        flange(K, (*tank, 3.45), UP, 0.7, 16, "white")
        # vent valve on the crest
        x, y, z = arch[2]
        K.mat("steel").tube((x, y + 0.2, z + 0.65), (x, y + 0.2, z + 1.0), 0.09, 8)
        K.mat("blue").tube((x, y + 0.2, z + 1.0), (x, y + 0.2, z + 1.35), 0.14, 10)
    # third, thinner pipe: stays low beside the first tank of bank B and turns under it
    K.mat("white").pipe(
        [(44.8, 65.8, 2.25), (40.65, 82.6, 2.25), (43.6, 84.6, 2.25), (43.6, 84.6, belly)], 0.55, 16, 3
    )
    flange(K, (43.6, 84.6, 3.45), UP, 0.55, 16, "white")


def control_skid(K, x, stripped=False):
    """Valve rack that feeds one gas generator: frame, tubing with small valves, cabinet (canopy frame)."""
    g = GRADE
    x0, x1, y0, y1 = x - 0.85, x + 0.85, -2.6, -0.5
    K.mat("steelD")
    for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        K.beam((*a, g + 0.08), (*b, g + 0.08), 0.14)
    K.mat("black")
    for y in (y0, y1):
        for u in (x0, x1):
            K.beam((u, y, g), (u, y, g + 2.1), 0.09)
        for z in (1.0, 2.1):
            K.beam((x0, y, g + z), (x1, y, g + z), 0.08)
    K.mat("tan").box((x0 + 0.05, y0 - 0.2, g + 0.5), (x0 + 0.4, y0, g + 2.0))
    if stripped:
        return
    for i, (r, m) in enumerate(((0.07, "red"), (0.05, "steelD"), (0.07, "red"), (0.05, "blue"))):
        u, z = x0 + 0.32 + 0.36 * i, g + 1.15 + 0.28 * (i % 2)
        K.mat("steel").pipe(
            [(u, y1 + 0.35, g + 2.3), (u, y1, z), (u, y0 - 0.1, z), (u, y0 - 0.5, z + 0.5)], r, 6
        )
        hand_valve(K, (u, y1 - 0.55, z), (0, 1, 0), r, m)
        hand_valve(K, (u, y0 + 0.55, z), (0, 1, 0), r, "steelD")
        K.mat("steel").tube((u, -1.55, z), (u, -1.55, z + 0.45), r * 1.6, 8)
    K.mat("steel").tube((x0 + 0.1, -1.2, g + 0.6), (x1 - 0.1, -1.2, g + 0.6), 0.1, 8)


def burner(K, x, y):
    """Methalox gas generator standing on the manifold, held by a two-legged stand (canopy frame)."""
    g, z = GRADE, 2.15
    K.mat("pipeB").lathe((x, y, z), (x, y, z + 0.75), [(0, 0.34), (0.55, 0.34), (1, 0.24)], 14)
    flange(K, (x, y, z + 0.8), UP, 0.24, 8)
    K.mat("steel").lathe(
        (x, y, z + 0.85),
        (x, y, z + 1.6),
        [(0, 0.2), (0.6, 0.2), (0.62, 0.3), (0.72, 0.3), (0.74, 0.19), (1, 0.12)],
        14,
    )
    K.mat("black")
    for s in (-0.36, 0.36):
        K.beam((x + s, y + 0.45, g + 0.08), (x + s, y - 1.05, g + 0.08), 0.13, 0.16)
        for v in (-0.42, 0.42):
            K.beam((x + s, y + v, g + 0.1), (x + s, y + v, z + 0.85), 0.1)
        K.beam((x + s, y - 0.42, z + 0.85), (x + s, y + 0.42, z + 0.85), 0.1)
        K.beam((x + s, y - 1.0, g + 0.1), (x + s, y - 0.3, z + 0.95), 0.14)
    K.box((x - 0.42, y - 0.8, z + 0.05), (x + 0.02, y - 0.5, z + 0.5))  # igniter and valve boxes
    K.mat("steel").box((x + 0.1, y - 0.72, z + 0.45), (x + 0.42, y - 0.42, z + 0.75))
    for i, m in enumerate(("red", "white", "steel", "red", "steel", "white")):  # wiring and small feed lines
        t = 2 * math.pi * (i + 0.5) / 6
        c, s = math.cos(t), math.sin(t)
        K.mat(m).pipe(
            [
                (x + 0.16 * c, y + 0.16 * s, z + 1.5),
                (x + 0.5 * c, y + 0.45 * s, z + 1.45 + 0.1 * (i % 3)),
                (x + 0.52 * c, y + 0.45 * s, z + 0.6 - 0.12 * (i % 2)),
                (x + 0.3 * c, y + 0.35 + 0.3 * s, z + 0.3),
            ],
            0.028 if m != "white" else 0.04,
            5,
        )
    for s in (-0.2, 0.05, 0.25):  # propellant lines from the control skid
        K.mat("steel").pipe(
            [(x + s, y + 1.35, z + 0.95), (x + s, y + 0.75, z + 1.2), (x + s * 0.5, y + 0.12, z + 1.25)],
            0.05,
            6,
        )


def canopy(K, a, b, roof, bays, first, manifold):
    """Open canopy over a row of gas generators. a, b = north corners of its roof; first = first generator.

    The solid roof is 2.77 m deep; louvre beams carry on to 4.3 m. The generators stand in the open
    south of it on a common gas manifold (manifold = its west and east end)."""
    a, b = V(*a), V(*b)
    L = np.linalg.norm(b - a)
    K.frame((*a, 0), math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])))
    solid, deep, g, bay = 2.77, 4.3, GRADE, L / bays
    K.mat("grey").box((0, -solid, roof - 0.09), (L, 0, roof))
    for i in range(int(L / 0.3)):  # ribs of the roof panels
        K.box((0.12 + 0.3 * i, -solid, roof), (0.18 + 0.3 * i, 0, roof + 0.025))
    K.mat("concL").beam((0, -2.05, roof + 0.05), (L, -2.05, roof + 0.05), 0.1, 0.05)
    for i in range(1, bays):
        w = 0.07 if bays == 4 and i == 2 else 0.14
        K.beam((bay * i, 0, roof + 0.06), (bay * i, -deep, roof + 0.06), w, 0.07)
    K.mat("black")
    for v in (0, -solid, -deep):
        K.beam((0, v, roof - 0.19), (L, v, roof - 0.19), 0.14, 0.2)
    for i in range(bays + 1):
        x = min(max(bay * i, 0.1), L - 0.1)
        for v, w in ((-0.1, 0.22), (-solid, 0.22), (-deep, 0.13)):
            K.beam((x, v, g), (x, v, roof - 0.1), w)
        K.beam((x, 0, roof - 0.2), (x, -deep, roof - 0.2), 0.12, 0.18)
        K.mat("steelD")
        for v in (-0.1, -solid):
            K.box((x - 0.2, v - 0.2, g), (x + 0.2, v + 0.2, g + 0.04))
        K.mat("black")
    for i in range(4):
        K.beam(
            (0, -solid - 0.32 - 0.31 * i, roof - 0.1), (L, -solid - 0.32 - 0.31 * i, roof - 0.1), 0.13, 0.06
        )
    for x in (0.1, L - 0.1):
        for z in (1.1, 2.1):
            K.beam((x, -0.1, g + z), (x, -solid, g + z), 0.07)
    y, z = -4.25, 2.15
    w, e = manifold
    K.mat("pipeB").tube((w, y, z), (e, y, z), 0.37, 16)
    blind(K, (w, y, z), (-1, 0, 0), 0.37)
    blind(K, (e, y, z), (1, 0, 0), 0.37)
    pitch = (L - 0.05) / bays
    for i in range(bays):
        x = first + pitch * i
        control_skid(K, bay * (i + 0.5))
        burner(K, x, y)
        K.mat("concD").box((x - 0.3, y - 0.3, g), (x + 0.3, y + 0.3, z - 0.34))
        if i:
            flange(K, (x - pitch / 2, y, z), (1, 0, 0), 0.37, 8)
        # small-bore supply lines dropping from the pipe rack behind
        for j in range(5):
            u = bay * (i + 0.5) + 0.22 * (j - 2)
            K.mat("steel").pipe(
                [(u, 1.05, 4.85), (u, 0.75, 4.5), (u, 0.7, g + 2.4), (u, 0.0, g + 2.2)],
                0.022 + 0.012 * (j % 2),
                5,
            )
    K.frame()


def canopies(K):
    """Gas generators that push the water out.

    The middle set (two generators, about (42.7, 109.5) to (47.4, 110.4)) failed in a test on 5 December
    2026: by 7 December its generators and manifold were gone and its canopy was being taken away, so only
    the two control skids are left here."""
    canopy(K, (28.9, 106.45), (38.19, 108.28), 4.9, 4, 1.5, (0.75, 9.3))
    canopy(K, (56.83, 112.38), (63.73, 113.77), 4.75, 3, 0.98, (-0.8, 6.4))
    K.mat("pipeB").pipe(  # gas pipe from the west manifold to the vent skid
        [(32.5, 102.85, 2.15), (32.3, 101.7, 2.15), (31.05, 100.6, 2.3), (30.99, 98.9, RUN_Z)], 0.36, 16
    )
    flange(K, (32.42, 102.4, 2.15), (0.17, 1, 0), 0.36, 8)
    K.frame((42.66, 109.45, 0), 11)
    control_skid(K, 1.2)
    control_skid(K, 3.6, stripped=True)
    K.frame()


def tube_rack(K, a, b, top, across, layers):
    """High-pressure gas tubes stacked on a frame. a, b = north corners, top = height of the highest tube."""
    a, b = V(*a, 0), V(*b, 0)
    d = unit(b - a)
    south = V(d[1], -d[0], 0)
    r = 0.29
    pitch = 2 * r + 0.05
    w = across * pitch
    low = top - layers * pitch
    for i in range(across):
        for j in range(layers):
            c = south * (i + 0.5) * pitch + UP * (top - r - j * pitch)
            K.mat("white").tank(a + c + d * 0.3, b + c - d * 0.3, r, 0.8, 10)
    L = np.linalg.norm(b - a)
    K.mat("concL")
    for t in np.linspace(0.8, L - 0.8, 4):
        for v in (0, w):
            K.beam(a + d * t + south * v, a + d * t + south * v + UP * top, 0.16)
        for z in (low, top + 0.05):
            K.beam(a + d * t + UP * z, a + d * t + south * w + UP * z, 0.16)
    for v in (0, w):
        K.beam(a + south * v + UP * low, b + south * v + UP * low, 0.18, 0.25)


def blast_wall(K):
    """Concrete wall south of the pit; its west end is chamfered."""
    top = 9.95
    W = [(-9.5, 59.0), (-5.8, 55.3), (67.8, 70.0)]
    for a, b in zip(W, W[1:]):
        a, b = V(*a, 0), V(*b, 0)
        d = unit(b - a)
        o = V(d[1], -d[0], 0)
        L = np.linalg.norm(b - a)
        K.mat("conc").beam(a + UP * (top - 0.1) / 2, b + UP * (top - 0.1) / 2, 0.7, top - 0.1)
        n = max(1, round(L / 3))
        K.mat("concL").panels(
            [
                a + o * 0.36 + UP * WALL_FOOT,
                b + o * 0.36 + UP * WALL_FOOT,
                b + o * 0.36 + UP * top,
                a + o * 0.36 + UP * top,
            ],
            2,
            n,
            0.1,
            0.035,
            0.02,
            2,
        )
        K.mat("conc")
        for i in range(n + 1):
            c = a + (b - a) * i / n - o * 0.7
            K.beam(c, c + UP * (top - 1.2), 0.35, 0.9)


def grade(K):
    """The farm's raised ground, sloping down to the pad on every side."""
    top = [
        (-6, 53.5, WALL_FOOT),
        (69, 68.5, WALL_FOOT),
        (74, 80, GRADE),
        (74, 127, GRADE),
        (4, 116, GRADE),
        (-2, 80, GRADE),
    ]
    foot = [(-9, 41), (74, 56), (86, 78), (86, 138), (0, 127), (-14, 80)]
    n = len(top)
    skirt = [(i, i + n, (i + 1) % n + n, (i + 1) % n) for i in range(n)]
    K.mat("pad").add(top + [(*p, -0.03) for p in foot], [(0, 1, 2, 5), (5, 2, 3, 4)] + skirt)


def main_rack(K):
    """Two-level east-west pipe rack behind the canopies.

    A black box truss with lagged pipes on top and a tier of small pipes in front."""
    a, b = V(28.34, 108.0, 0), V(62.94, 115.25, 0)
    d = unit(b - a)
    north = V(-d[1], d[0], 0)
    L = np.linalg.norm(b - a)
    low, high, w = 4.15, 6.03, 2.6

    def at(u, v, z):
        return a + d * u + north * v + UP * z

    K.mat("black").truss(
        (at(0, 0, high), at(L, 0, high)),
        (at(0, w, high), at(L, w, high)),
        (at(0, 0, low), at(L, 0, low)),
        (at(0, w, low), at(L, w, low)),
        15,
        0.24,
        0.14,
    )
    for u in (0.4, 5.6, 11.9, 19.0, 23.8, 26.2, L - 0.4):
        for v in (-0.1, w):
            K.mat("black").ibeam(at(u, v, GRADE), at(u, v, low), 0.3, 0.3)
            K.mat("concL").beam(at(u, v, GRADE - 0.1), at(u, v, GRADE + 0.12), 0.7)
    # pipes: (distance from the front chord, radius, colour)
    for z, pipes in (
        (
            high,
            (
                (0.2, 0.25, "black"),
                (0.77, 0.05, "tan"),
                (1.0, 0.05, "tan"),
                (1.33, 0.11, "tan"),
                (1.82, 0.11, "pipeB"),
                (2.28, 0.23, "black"),
            ),
        ),
        (low, ((1.2, 0.16, "pipeB"), (1.8, 0.24, "black"))),
    ):
        for v, r, m in pipes:
            z0 = z + 0.12 + r
            K.mat(m).tube(at(-0.6, v, z0), at(L + 0.4, v, z0), r, 12 if r > 0.1 else 6)
            if m == "black" and v > 0.2:
                for u in np.arange(2.0 + v, L - 1, 5.3):  # bare joints between the lagged lengths
                    K.mat("pipeB").tube(at(u, v, z0), at(u + 0.9, v, z0), r + 0.03, 12)
    # bare metal joints of the big front pipe (start, end), read along it in the near-vertical aerial;
    # video frame 700 shows the same pattern 0.5 m further east
    z0 = high + 0.37
    for u0, u1 in (
        (0.1, 1.8),
        (2.4, 2.6),
        (3.2, 3.8),
        (5.4, 6.8),
        (7.2, 8.6),
        (11.5, 11.9),
        (12.5, 13.3),
        (15.2, 16.1),
        (17.5, 18.1),
        (19.7, 20.6),
        (22.2, 25.3),
        (26.0, 27.6),
        (29.5, 30.3),
        (31.7, 32.6),
        (34.0, 34.8),
    ):
        K.mat("tan").tube(at(u0, 0.2, z0), at(u1, 0.2, z0), 0.28, 14)
        flange(K, at((u0 + u1) / 2, 0.2, z0), d, 0.25)
    # cable tray on the lower level
    K.mat("steel")
    for v in (0.25, 0.8):
        K.beam(at(0, v, low + 0.2), at(L, v, low + 0.2), 0.04, 0.12)
    for i in range(int(L / 0.6)):
        K.beam(at(0.3 + 0.6 * i, 0.25, low + 0.18), at(0.3 + 0.6 * i, 0.8, low + 0.18), 0.05, 0.03)
    # front tier: one pipe with expansion loops and two thin lines on brackets
    tier = 5.0
    for v, r in ((-0.75, 0.11), (-0.5, 0.045), (-1.0, 0.035)):
        K.mat("pipeB").tube(at(-0.6, v, tier), at(L + 0.9, v, tier), r, 8)
    for i in range(16):
        u = 0.1 + (L - 0.2) * i / 15
        K.mat("steelD").beam(at(u, 0, tier - 0.16), at(u, -1.1, tier - 0.16), 0.09)
        K.beam(at(u, 0, low + 0.1), at(u, -1.0, tier - 0.2), 0.06)
    for x in (29.34, 36.35, 43.36, 50.35, 57.34):  # expansion loops, 7 m apart
        u = (x - a[0]) / d[0]
        K.mat("tan").pipe(
            [
                at(u + s, -0.75, tier + z)
                for s, z in ((-0.6, 0), (-0.28, 0), (-0.28, 0.68), (0.28, 0.68), (0.28, 0), (0.6, 0))
            ],
            0.12,
            8,
            1.4,
        )
    # feeds from the vertical tanks, pump skids and a finned panel north of the rack
    for x, y, u in ((34.5, 113.1, 6.95), (53.65, 117.2, 26.3)):
        p, j = V(x, y, 0), at(u, 0.2, 0)
        K.mat("black").pipe([p + UP * 3.0, p + UP * 7.4, j + UP * 7.4, j + UP * 6.5], 0.24, 12)
        K.mat("pipeB").pipe([p + UP * 6.6, p + UP * 7.4, p + (j - p) * 0.25 + UP * 7.4], 0.26, 12)
        K.pipe([p + (j - p) * 0.75 + UP * 7.4, j + UP * 7.4, j + UP * 6.6], 0.26, 12)
        flange(K, j + UP * 6.8, UP, 0.24, 8)
    for x, y in ((41.6, 117.4), (46.7, 118.2)):
        pump_skid(K, x, y)
    for p, q in (((59.4, 118.0), (58.4, 122.6)), ((29.1, 110.6), (27.9, 117.4))):
        p, q = V(*p, GRADE + 0.3), V(*q, GRADE + 0.3)
        K.mat("steelD")
        n = int(np.linalg.norm(q - p) / 0.3)
        for k in range(n + 1):  # upright finned tubes
            c = p + (q - p) * k / n
            K.beam(c, c + UP * 2.5, 0.2, 0.05, up=q - p)
        K.mat("steel")
        for z in (0.1, 1.25, 2.4):
            K.tube(p + UP * z, q + UP * z, 0.06, 6)


def pump_skid(K, x, y):
    """Skid between the vertical tanks: black frame, two pumps, two blue-topped valves, a big gate valve."""
    K.frame((x, y, GRADE), 11)
    K.mat("black")
    for s in (-1.5, 1.5):
        for t in (-1.7, 1.7):
            K.beam((s, t, 0), (s, t, 2.6), 0.14)
        K.beam((s, -1.7, 2.6), (s, 1.7, 2.6), 0.14)
        K.beam((s, -1.7, 0.2), (s, 1.7, 2.5), 0.1)
        K.beam((-1.5, s * 1.13, 2.6), (1.5, s * 1.13, 2.6), 0.14)
        K.beam((-1.5, s * 1.13, 0.1), (1.5, s * 1.13, 0.1), 0.16)
    for t in (-0.45, 0.35):
        K.mat("steel").tube((t, 0.9, 0.7), (t, -0.5, 0.7), 0.26, 12)
        flange(K, (t, 0.2, 0.7), (0, 1, 0), 0.24)
        K.mat("pipeB").pipe([(t, 1.5, 0.7), (t, 1.5, 2.0), (t, -1.2, 2.0), (t, -1.2, 0.7)], 0.12, 8)
        flange(K, (t, -0.4, 2.0), (0, 1, 0), 0.12)
        hand_valve(K, (t, 0.7, 2.0), (0, 1, 0), 0.12, "blue")
    K.mat("pipeB").pipe([(-1.9, -1.9, 1.0), (1.2, -1.9, 1.0), (1.2, -1.0, 1.0)], 0.2, 10)
    hand_valve(K, (0.4, -1.9, 1.0), (1, 0, 0), 0.2, "tan")
    for s in (1.15, 1.45):
        K.mat("pipeB").pipe([(s, -1.4, 1.0), (s, -1.4, 2.9), (s, -0.7, 2.9)], 0.13, 8)
        flange(K, (s, -1.4, 2.1), UP, 0.13)
    K.frame()


def build():
    K = Kit("GRP_farm")
    up = UP
    grade(K)
    for x, y, t, r in (
        (31.68, 115.6, 22.6, 1.73),
        (36.96, 116.8, 22.6, 1.73),
        (51.1, 119.92, 17.0, 1.4),
        (55.72, 121.22, 17.0, 1.4),
    ):
        vtank(K, x, y, t, r, 2.95)
        K.mat("concL").box((x - r - 0.5, y - r - 0.5, 0), (x + r + 0.5, y + r + 0.5, GRADE + 0.15))
        # drain with a red handwheel on the south side
        K.mat("pipeB").pipe([(x, y, 3.1), (x, y, 2.4), (x + 0.2, y - 2.6, 2.4)], 0.14, 10)
        hand_valve(K, (x + 0.15, y - 1.9, 2.4), (0.08, -1, 0), 0.14)
    pit(K)
    blast_wall(K)
    main_rack(K)
    canopies(K)
    tube_rack(K, (13.8, 114.0), (24.9, 116.1), 6.7, 5, 3)
    tube_rack(K, (14.7, 109.9), (25.8, 112.0), 5.6, 5, 3)
    tube_rack(K, (61.0, 121.3), (72.2, 123.4), 5.4, 5, 3)
    # rack west of the pit
    K.mat("black").rack((-6.3, 75, 0), (-8.6, 113, 0), 6.4, [3.2, 5.9, 8.4], 5.4, 0.36, 7, 0.42, 3)
    # white-panel building with the recessed, chamfered window bay, fitted to frames 300, 500, 700
    K.T = np.array([[0.98, 0, 0, 1.9], [0, 1, 0, -4.0], [0, 0, 1, 0.7], [0, 0, 0, 1.0]])
    lo = [(42.3, 151.7), (56.6, 153.8), (86.4, 158.1), (94.3, 159.3), (90.6, 179.4), (42.3, 169.4)]
    hi = [
        (42.3, 151.7),
        (56.2, 153.25),
        (60.3, 157.9),
        (79.6, 160.9),
        (85.8, 158.05),
        (94.3, 159.3),
        (90.6, 179.4),
        (42.3, 169.4),
    ]
    K.mat("concL").prism(lo, -0.7, 5.4)
    K.prism(hi, 5.4, 8.15)
    K.prism(lo, 8.15, 10.1)
    K.mat("white").prism(
        [(x + (0.15 if x < 60 else -0.15), y + (0.15 if y < 165 else -0.15)) for x, y in lo], 10.1, 10.25
    )
    for a, b in zip(lo, lo[1:] + lo[:1]):
        K.mat("white").beam((*a, 10.3), (*b, 10.3), 0.35, 0.45)
    K.mat("glass")
    G = [(56.5, 153.6), (60.4, 157.75), (79.6, 160.75), (85.7, 157.95)]
    for a, b in zip(G, G[1:]):
        K.slab([(*a, 5.5), (*b, 5.5), (*b, 8.1), (*a, 8.1)], 0.15)
    a, b = V(*G[2], 0), V(*G[3], 0)
    o = V(-0.1, -0.25, 0)
    K.mat("concL").add(
        [a + o + up * 5.4, b + o + up * 5.4, b + o + up * 8.15, a + up * 5.4, b + up * 5.4, b + up * 8.15],
        [(0, 1, 2), (5, 4, 3), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)],
    )
    K.mat("black")
    for i in range(18):
        t = i / 17
        p = V(60.4, 157.7, 0) * (1 - t) + V(80, 160.7, 0) * t
        K.beam(p + up * 5.4, p + up * 8.15, 0.32, 0.2)
    K.mat("white").rail([(57, 153.95, 5.4), (82, 157.55, 5.4)], 1.1, 0.05, 1.6, 3)
    K.mat("dark").slab([(58, 153.3, -0.7), (66, 154.55, -0.7), (66, 154.55, 3.5), (58, 153.3, 3.5)], 0.3)
    K.beam((57.5, 152.9, 3.7), (66.5, 154.3, 3.7), 1.2, 0.35)
    K.box((73.5, 155.6, 0.6), (75, 156.1, 2.0))
    K.mat("grey").box((86.4, 157.7, 0.8), (87.6, 158.3, 2.0))
    K.box((59, 153, -0.7), (62, 153.7, 3.2))

    def P(a, b, n):
        return [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(n + 1)]

    for p in P((44, 151.9), (55, 153.1), 6) + P((82, 157.2), (94, 159.2), 6):
        K.mat("conc").beam((p[0], p[1] - 0.02, -0.7), (p[0], p[1] - 0.02, 10), 0.05)
    # dark gabled shed with AC units along both sides
    K.frame((16.5, 155.4, 0), 11.2)
    L, w = 17.2, 5.3
    K.mat("dark").extr([(-w, 0), (w, 0), (w, 5.6), (0, 7.9), (-w, 5.6)], -L, L)
    K.mat("roof")
    for s in (-1, 1):
        for i in range(34):
            x = -L + 0.5 + i * (2 * L - 1) / 33
            K.beam((x, 0, 8.0), (x, s * (w + 0.35), 5.52), 0.12, 0.1)
        K.slab(
            [
                (-L - 0.3, s * (w + 0.4), 5.5),
                (L + 0.3, s * (w + 0.4), 5.5),
                (L + 0.3, 0, 7.98),
                (-L - 0.3, 0, 7.98),
            ]
            if s < 0
            else [(L + 0.3, w + 0.4, 5.5), (-L - 0.3, w + 0.4, 5.5), (-L - 0.3, 0, 7.98), (L + 0.3, 0, 7.98)],
            0.08,
        )
        for i in range(7):
            x = -L + 2.2 + i * (2 * L - 4.4) / 6
            K.mat("steelD").cbox((x, s * (w + 0.8), 2.6), (2.7, 1.5, 2.6))
            K.mat("black").cbox((x, s * (w + 1.58), 2.8), (1.9, 0.06, 1.6))
            K.tube((x, s * (w + 0.8), 3.9), (x, s * (w + 0.8), 4.0), 0.6, 14)
            K.mat("roof")
    # low grey-roofed control building with parapet rail, black transformer cubes
    K.frame((26.2, 131.9, 0), 6)
    K.mat("steelD").box((-18.3, -4.9, 0), (18.3, 4.9, 4.2))
    K.mat("roof").box((-18.6, -5.2, 4.2), (18.6, 5.2, 4.45))
    K.mat("white").rail(
        [(-18.4, -5, 4.45), (18.4, -5, 4.45), (18.4, 5, 4.45), (-18.4, 5, 4.45), (-18.4, -5, 4.45)],
        1.1,
        0.04,
        1.8,
    )
    for x in (-6, 2, 9, 14):
        K.mat("steel").cbox((x, 1.5, 5.1), (2.2, 1.8, 1.3))
        K.mat("dark").tube((x, 1.5, 5.75), (x, 1.5, 5.85), 0.7, 14)
    for x in (-14, -9, -3, 11, 16):
        K.mat("dark").box((x - 0.6, -5.0, 0), (x + 0.6, -4.85, 2.3))
    for x in (0.5, 6.7):
        K.mat("black").box((x - 2.3, -7.6, 0), (x + 2.3, -5.4, 3.4))
        K.mat("steelD").box((x - 2.1, -7.7, 0.4), (x + 2.1, -7.55, 3))
    K.frame()
    for c, d in (
        ((1, 136.6), (6, 3.4, 3.6)),
        ((1.2, 132.2), (3.5, 3, 3.2)),
        ((-7, 137), (8, 6, 4.6)),
        ((-6, 127.8), (8.5, 6.2, 4.6)),
        ((-7.5, 150.5), (4.5, 9, 4.2)),
    ):
        crate(K, c, d, 0, "black" if d[2] < 4.3 else "roof", 8, False)
        K.mat("steelD").cbox((c[0], c[1], d[2] + 0.35), (2, 1.6, 0.6))
    # dark paving patches east of the pit, on the slope down from the farm
    for q in (
        ((74.7, 97.7), (84.9, 102.1), (84.0, 109.3), (74.1, 105.4)),
        ((84.6, 100.1), (97.3, 101.5), (97.6, 105.4), (84.4, 104.0)),
    ):
        K.mat("concD").slab(
            [(x, y, max(0.0, GRADE - (x - 74) / 12 * (GRADE + 0.03)) + 0.03) for x, y in q], 0.05
        )
    for x, y, a, m, t in (
        (46.4, 139, 85, "white", 1),
        (49.6, 138.6, 85, "white", 1),
        (38.4, 156.4, 95, "dark", 0),
    ):
        car(K, x, y, a, m, t)
    for i in range(5):  # bollards by the building's east corner
        x, y = 91.1 + 0.7 * i, 156.3 - 2.4 * i
        K.mat("dark").tube((x, y, 0), (x, y, 1.3), 0.16, 8)
    for x, y in ((96.6, 150.4), (97.6, 151.0), (98.5, 150.9)):
        K.mat("white").tube((x, y, 0), (x, y, 1.4), 0.18, 8)
    return K.done()
