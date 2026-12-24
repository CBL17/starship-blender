"""North side of the launch mount: water header under the lip, standpipe, branch with valves, wall equipment.

Seen in ground-level photos of 5 November 2026 and aerial photos of 7 and 13 December 2026: the header that
goes round the corners in mitred pieces, the standpipe under its north-west corner with a collar, two thinner
pipes with brackets beside it, the hook drain, the row of fins under the lip, the ribbed plates of the wall.
Guessed: everything that hangs on the wall under the lip, where no photo looks: the branch with its valves and
risers, the hydraulic unit of the clamps, cabinet, cable tray, lamps, ladder and hatch. It keeps within the
lip's overhang, so the view from above stays that of the photos.
Frame of mount.py: x east, y north, origin on the ring's axis, z = 0 at the pad.
"""

import math

import numpy as np

import parts
import qdparts as qd
import steelwork
from kit import V, unit
from parts import X, Y, Z, bent, fitting, nut, rbox, torus, turn

WALL = 9.15  # face of the north wall
LIP_Y, LIP_Z, LIP_R = 9.87, 13.6, 0.42  # header under the north lip
SIDE_X = 10.12  # headers under the east and west edges
STAND = (-9.28, 9.86, 0.44)  # standpipe: x, y, radius
LOW_Y, LOW_Z = 9.80, 3.1  # branch along the foot of the wall, radius 0.25
VALVE = -7.6  # x of the branch's valve
RISERS = (-5.0, -1.65, 1.65)
CABINET = 5.48
UNIT = 6.35  # west end of the hydraulic unit
LADDER, LANDING = 9.1, 10.0


def seams(K, q, r, gap=0.045):
    """Two weld beads at every mitre of a pipe along the points q"""
    K.mat("pipeL")
    for a, b, c in zip(q, q[1:], q[2:]):
        for d, s in ((unit(b - a), -1), (unit(c - b), 1)):
            qd.weld(K, b + d * s * gap, d, r, 0.018)


def lip_header(K):
    """header under the north lip; mitred corners lead into the legs, where the side headers go on"""
    size = (SIDE_X - 9.30) / math.cos(math.radians(11.25))
    corner = [(SIDE_X, 8.9)]
    for w in (11.25, 33.75, 56.25, 78.75):
        w = math.radians(w)
        corner.append((9.30 + size * math.cos(w), 9.05 + size * math.sin(w)))
    q = [V(-x, y, LIP_Z) for x, y in corner] + [V(x, y, LIP_Z) for x, y in corner[::-1]]
    K.mat("concL")
    qd.sweep(K, np.array(q), LIP_R, 28)
    seams(K, q[1:5], LIP_R)
    seams(K, q[-5:-1], LIP_R)
    for x in (7.3, 4.2, 1.1, -2.0, -5.1, -8.0):
        K.mat("mountTint").tube((x - 0.09, LIP_Y, LIP_Z), (x + 0.09, LIP_Y, LIP_Z), LIP_R * 1.003, 28)
        K.mat("pipeL")
        qd.weld(K, (x, LIP_Y, LIP_Z), X, LIP_R, 0.026)
    # hook drain and sump
    hook, sump = -7.2, -7.75
    K.mat("grey")
    way = [(hook, LIP_Y, 13.3), (hook, LIP_Y, 12.35), (hook + 0.6, LIP_Y, 12.35), (hook + 0.6, LIP_Y, 12.8)]
    K.pipe([*way, (hook + 0.6, WALL, 12.8)], 0.11, 14, 1.6)
    turn(K, [(0.02, 0.2), (0.05, 0.2), (0.06, 0.125), (0.10, 0.115)], (hook + 0.6, WALL, 12.8), Y, 18)
    K.mat("concL")
    shape = [(0, 0.19), (1.45, 0.19), (1.53, 0.165), (1.58, 0.11), (1.60, 0.045), (1.68, 0.045)]
    turn(K, shape, (sump, LIP_Y, 13.3), -Z, 22)
    qd.weld(K, (sump, LIP_Y, 12.45), Z, 0.19, 0.014)
    K.mat("steelD")
    turn(K, [(-0.04, 0.197), (0.04, 0.197)], (sump, LIP_Y, 12.0), Z, 22)
    K.beam((sump, WALL, 12.0), (sump, LIP_Y - 0.19, 12.0), 0.07)
    parts.lever_valve(K, (sump, LIP_Y, 11.55), (0, 0, 1), (0, 1, 0), k=1.6)
    K.mat("tubing")
    turn(K, [(-0.10, 0.034), (0.02, 0.034), (0.03, 0.028)], (sump, LIP_Y, 11.44), -Z, 12)
    # fins from the wall to the header
    K.mat("grey")
    for x in np.arange(-8.6, 9.3, 0.3):
        if min(abs(x - sump) - 0.08, abs(x - hook), abs(x - hook - 0.6)) > 0.14:
            q = [(WALL, 13.12), (LIP_Y, 13.19), (LIP_Y, 13.08), (WALL, 12.05)]
            K.extr(q, x - 0.012, x + 0.012, "x")


def drive(K, at, axis, along, k):
    """Stand and spring drive on a butterfly valve's top flange; returns the map from the drive's own frame"""
    at, z, x = V(*at), V(*axis), V(*along)
    y = np.cross(z, x)
    height = 0.45 * k[0]
    parts.stand(K, at, along, axis, k=k[0])
    o = at + z * (height + 0.2 * k[1])
    parts.spring_drive(K, o, along, axis, k=k[1])
    return lambda a, b, c: o + (x * a + y * b + z * c) * k[1]


def standpipe(K):
    """riser from the ground to the header's north-west corner; its valve at the foot is a guess"""
    x, y, r = STAND
    k = r / 0.25
    K.mat("conc")
    rbox(K, (x, 9.83, 0.12), (1.5, 1.32, 0.36), 0.03)
    K.mat("steelD")
    turn(K, [(0, 0.66), (0.055, 0.66), (0.06, 0.655), (0.06, 0.52), (0.16, r + 0.01)], (x, y, 0.3), Z, 32)
    K.mat("zinc")
    for i in range(16):
        w = 2 * math.pi * (i + 0.5) / 16
        nut(K, (x + 0.59 * math.cos(w), y + 0.59 * math.sin(w), 0.36), Z, 0.05, 0.6)
    K.mat("conc").tube((x, y, 0.36), (x, y, 1.03), r, 28)
    K.tube((x, y, 1.87), (x, y, 13.5), r, 28)
    parts.butterfly(K, (x, y, 1.45), (0, 0, 1), (1, 0, 0), k=k)
    low = drive(K, (x + 0.56 * k, y, 1.45), (1, 0, 0), (0, 0, -1), (1.3, 0.95))
    for z in (3.9, 6.2, 8.5, 10.8):
        K.mat("mountTint").tube((x, y, z - 0.10), (x, y, z + 0.10), r * 1.003, 28)
        K.mat("pipeL")
        qd.weld(K, (x, y, z), Z, r, 0.026)
    K.mat("conc")
    for w in (20, 160):  # long seams, ground to a flat bar
        d = V(math.cos(math.radians(w)), math.sin(math.radians(w)), 0)
        K.beam(V(x, y, 3.95) + d * r, V(x, y, 12.7) + d * r, 0.05, 0.03, up=d)
    # collar and gussets under the corner, two guides on the wall, support under the drive
    K.mat("concL")
    turn(K, [(0, r), (0.0, r + 0.04), (0.30, 0.57), (0.36, 0.57), (0.36, r)], (x, y, 12.72), Z, 8)
    K.mat("grey")
    for e in (-0.24, 0.24):
        K.extr(
            [(WALL, 13.15), (y - 0.3, 13.15), (y - 0.36, 12.4), (WALL, 11.7)],
            x + e - 0.015,
            x + e + 0.015,
            "x",
        )
    K.mat("steelD")
    for z in (5.0, 9.6):
        turn(K, [(-0.07, r), (-0.07, r + 0.02), (0.07, r + 0.02), (0.07, r)], (x, y, z), Z, 28)
        for e in (-0.3, 0.3):
            K.beam((x + e, WALL, z), (x + e, y - 0.33, z), 0.10, 0.10)
    K.beam((-7.98, WALL, 1.27), (-7.98, y + 0.14, 1.27), 0.10, 0.10)
    K.beam((-7.98, WALL, 0.75), (-7.98, y - 0.1, 1.22), 0.07, 0.07)
    return low


def leg_pipes(K):
    """two thinner pipes from the ground up the end of the north-west leg, each with an elbow into it"""
    for x, r, top in ((-10.38, 0.17, 10.9), (-10.86, 0.13, 5.3)):
        y = 9.42
        K.mat("concL").pipe([(x, y, 0), (x, y, top), (x, 9.0, top)], r, 18, 1.6)
        K.mat("steelD")
        turn(K, [(0, r + 0.13), (0.03, r + 0.13), (0.04, r + 0.02), (0.12, r + 0.01)], (x, y, 0), Z, 20)
        turn(K, [(0, r + 0.08), (0.03, r + 0.08), (0.04, r + 0.02)], (x, 9.05, top), Y, 20)
        for z in np.arange(1.2, top - 0.5, 0.95):
            K.beam((x - r - 0.03, 9.05, z), (x - r - 0.03, y + 0.02, z), 0.045, 0.045)
            K.beam((x + r + 0.03, 9.05, z), (x + r + 0.03, y + 0.02, z), 0.045, 0.045)
            turn(K, [(-0.025, r + 0.012), (0.025, r + 0.012)], (x, y, z), Z, 18)
        K.mat("pipeL")
        for z in np.arange(2.9, top - 0.6, 2.9):
            qd.weld(K, (x, y, z), Z, r, 0.014)


def branch(K):
    """header along the foot of the wall: valve with its drive, four posts with shoes, three risers with gate
    valves into the wall below the deck, gauges, drain and a bolted end"""
    y, z, r = LOW_Y, LOW_Z, 0.25
    K.mat("concL").tube((STAND[0] + 0.3, y, z), (VALVE - 0.24, y, z), r, 24)
    K.tube((VALVE + 0.24, y, z), (4.26, y, z), r, 24)
    K.mat("conc")
    turn(K, [(0, 0.40), (0.05, 0.40), (0.07, 0.27), (0.10, 0.255)], (STAND[0] + 0.40, y, z), X, 24)
    parts.butterfly(K, (VALVE, y, z), (1, 0, 0), (0, 0, 1))
    top = drive(K, (VALVE, y, z + 0.56), (0, 0, 1), (1, 0, 0), (1.0, 1.0))
    for x in (-3.9, 0.6):
        parts.flange(K, (x, y, z), (1, 0, 0), m="qdAlu")
    parts.blind(K, (4.4, y, z), (1, 0, 0))
    for x in (-5.75, -2.7, -0.4, 3.2):
        parts.shoe(K, (x, y, z), (1, 0, 0))
        K.mat("steelD").beam((x, y, 0.03), (x, y, 2.67), 0.16, 0.16)
        rbox(K, (x, y, 2.675), (0.36, 0.32, 0.025), 0.003)
        rbox(K, (x, y, 0.02), (0.38, 0.38, 0.03), 0.003)
        K.beam((x, WALL, 1.9), (x, y - 0.08, 1.9), 0.09, 0.09)
        rbox(K, (x, WALL + 0.035, 1.9), (0.2, 0.03, 0.2), 0.003)
        K.mat("zinc")
        for a in (-0.14, 0.14):
            for b in (-0.14, 0.14):
                nut(K, (x + a, y + b, 0.035), Z, 0.03, 0.5)
    for x in RISERS:
        K.mat("concL").tube((x, y, z + 0.2), (x, y, 3.93), 0.1, 16)
        turn(K, [(0.22, 0.19), (0.262, 0.17), (0.275, 0.112), (0.29, 0.105)], (x, y, z), Z, 20)
        parts.gate_valve(K, (x, y, 4.2), (0, 0, 1), (1, 0, 0))
        K.mat("concL").pipe([(x, y, 4.47), (x, y, 10.9), (x, WALL, 10.9)], 0.1, 16, 1.8)
        turn(K, [(0.02, 0.2), (0.05, 0.2), (0.06, 0.125), (0.10, 0.105)], (x, WALL, 10.9), Y, 20)
        parts.flange(K, (x, y, 7.1), (0, 0, 1), k=0.4, m="qdAlu")
        for h in (5.6, 8.3, 10.1):
            parts.u_bolt(K, (x, y, h), (0, 0, 1), (0, 1, 0))
            K.mat("steelD").beam((x - 0.26, y - 0.155, h), (x + 0.26, y - 0.155, h), 0.07, 0.07)
            for e in (-0.2, 0.2):
                K.beam((x + e, WALL, h), (x + e, y - 0.19, h), 0.06, 0.06)
                rbox(K, (x + e, WALL + 0.04, h), (0.13, 0.03, 0.16), 0.003)
    for x in (-3.2, 2.5):
        K.mat("tubing").tube((x, y, z + 0.24), (x, y, z + 0.27), 0.03, 10)
        parts.gauge(K, (x, y, z + 0.265), (0, 1, 0))
    K.mat("tubing").tube((3.85, y, z - 0.24), (3.85, y, 0), 0.032, 10)
    parts.lever_valve(K, (3.85, y, 1.2), (0, 0, 1), (0, 1, 0), k=1.7)
    K.mat("steelD")
    turn(K, [(0, 0.12), (0.02, 0.12), (0.03, 0.04), (0.06, 0.036)], (3.85, y, 0), Z, 16)
    return top


def clip(K, p, along, tubes=1, span=0.05):
    """Clip on the wall across tubes that run along x (along = 0) or z (along = 1); p = middle, 0.07 out"""
    a = Z if along == 0 else X
    half = 0.035 + (tubes - 1) * span / 2
    K.mat("castG").beam(V(*p) - a * half + Y * 0.018, V(*p) + a * half + Y * 0.018, 0.03, 0.012, up=Y)
    for s in (-1, 1):
        q = V(*p) + a * s * (half - 0.01)
        K.beam(V(q[0], WALL, q[2]), q + Y * 0.016, 0.02, 0.02)


def drive_lines(K, low, top):
    """air tube and cable conduit from the foot of the wall to both valve drives"""
    y, h = WALL + 0.08, 2.35
    # air: filter panel on the wall, main tube, one branch to each drive
    K.mat("steel")
    rbox(K, (4.6, WALL + 0.06, 1.6), (0.32, 0.10, 0.42), 0.006)
    K.mat("dial")
    turn(K, [(0, 0.04), (0.10, 0.04), (0.12, 0.025)], (4.53, WALL + 0.15, 1.66), -Z, 14)
    K.mat("tubing")
    turn(K, [(-0.05, 0.045), (0.0, 0.045)], (4.53, WALL + 0.15, 1.66), -Z, 14)
    rbox(K, (4.53, WALL + 0.12, 1.69), (0.05, 0.06, 0.04), 0.004)
    parts.small_gauge(K, (4.68, WALL + 0.11, 1.66), Y, Y, 0.04)
    K.mat("tubing")
    K.tube((4.68, y, 0), (4.68, y, 1.40), 0.012, 8)
    fitting(K, (4.60, y, 1.81), Z, 0.010)
    bent(K, [(4.60, y, 1.82), (4.60, y, h), (-7.7, y, h), (-7.7, y, 0.95), (-8.1, y, 0.95)], 0.010, 0.05, 8)
    a = low(0.06, 0.235, -0.36)
    bent(K, [(-8.1, y, 0.95), (-8.1, a[1], 0.95), (-8.1, a[1], a[2]), a], 0.0085, 0.03, 8)
    a = top(0.06, 0.235, -0.36)
    way = [a, (a[0], a[1], 3.60), (-7.25, a[1], 3.60), (-7.25, y, 3.60), (-7.25, y, h + 0.02)]
    bent(K, way, 0.0085, 0.04, 8)
    turn(K, [(-0.03, 0.017), (0.03, 0.017)], (-7.25, y, h), X, 8)
    # cables: conduit from the cabinet, one branch to each position switch
    y, h = WALL + 0.15, 2.47
    K.mat("castG")
    a, b = low(0.02, -0.195, 0.09), top(0.02, -0.165, 0.025)
    bent(
        K,
        [(5.0, y, 1.35), (4.86, y, 1.35), (4.86, y, h), (-7.0, y, h), (-7.0, y, 3.88), (b[0], y, 3.88)],
        0.018,
        0.08,
        8,
    )
    bent(K, [(b[0], y, 3.88), (b[0], b[1], 3.88), b], 0.012, 0.05, 8)
    bent(K, [(-7.0, y, h), (-7.0, y, a[2]), (a[0], y, a[2]), a], 0.012, 0.05, 8)
    for p, d in (((-7.0, y, h), X), ((b[0], y, 3.88), X)):
        turn(K, [(-0.05, 0.028), (0.05, 0.028)], p, d, 10)
    for x in np.arange(-6.5, 4.4, 1.55):
        clip(K, (x, WALL + 0.08, 2.35), 0)
        K.mat("castG").beam((x, WALL, 2.52), (x, y + 0.02, 2.52), 0.03, 0.05)
        K.beam((x, y, 2.445), (x, y, 2.52), 0.03, 0.05)


def cable_way(K):
    """cabinet at the foot of the wall, ladder tray with its cables to a gland box, conduit to three lamps"""
    x = CABINET
    parts.junction_box(K, (x, WALL, 1.0), (0, 1, 0), k=2.4)
    K.mat("steelD")
    for e in (-0.42, 0.42):
        K.beam((x + e, WALL + 0.24, 0), (x + e, WALL + 0.24, 0.42), 0.05, 0.05)
    for i in range(3):
        steelwork.cable_tray(K, (x, WALL + 0.13, 1.66 + 3 * i), (0, 0, 1), (0, 1, 0))
        for z in (2.4, 3.9):
            K.mat("steelD").beam(
                (x - 0.27, WALL + 0.09, z + 3 * i), (x + 0.27, WALL + 0.09, z + 3 * i), 0.05, 0.06
            )
            for e in (-0.18, 0.18):
                K.beam((x + e, WALL, z + 3 * i), (x + e, WALL + 0.09, z + 3 * i), 0.05, 0.05)
    parts.junction_box(K, (x, WALL + 0.02, 11.1), (0, 1, 0), k=1.6)
    y, z = WALL + 0.10, 11.45
    K.mat("castG").tube((x - 0.32, y, z), (-6.2, y, z), 0.018, 8)
    for a in np.arange(-5.6, 4.9, 1.75):
        clip(K, (a, y - 0.03, z), 0)
    for a in (-6.2, -0.1, 3.6):
        K.mat("steelD")
        K.beam((a, WALL, 11.33), (a, WALL + 0.68, 11.33), 0.05, 0.05)
        K.beam((a, WALL, 11.0), (a, WALL + 0.42, 11.31), 0.035, 0.035)
        d = unit(V(0, 0.5, -1.0))
        p = V(a, WALL + 0.62, 11.105) + d * 0.05
        qd.flood(K, p, d)
        K.mat("castG")
        rbox(K, (a, y, z), (0.12, 0.08, 0.09), 0.008)
        K.mat("rubber")
        back = p - d * 0.13
        bent(
            K,
            [
                (a + 0.03, y + 0.04, z),
                (a + 0.03, y + 0.18, z),
                (a + 0.03, back[1] - 0.12, back[2] + 0.02),
                back,
            ],
            0.009,
            0.06,
            6,
        )


def hydraulic_unit(K):
    """power unit of the clamps: tank, two motors with pumps, valve block, two accumulators; three tubes climb
    the wall and go through it to the ring lines (all guessed)"""

    def at(x, y, z):
        return V(UNIT + x, WALL + y, z)

    K.mat("steelD")
    for y in (0.17, 0.80):
        K.beam(at(-0.05, y, 0.10), at(1.55, y, 0.10), 0.09, 0.12)
    for x in (0.0, 0.75, 1.5):
        K.beam(at(x, 0.17, 0.08), at(x, 0.80, 0.08), 0.07, 0.08)
        for y in (0.17, 0.80):
            rbox(K, at(x, y, 0.02), (0.16, 0.15, 0.03), 0.003)
    K.mat("grey")
    rbox(K, at(0.62, 0.48, 0.49), (1.10, 0.60, 0.64), 0.02)
    K.mat("steelD")
    rbox(K, at(0.62, 0.48, 0.82), (1.15, 0.65, 0.025), 0.004)
    spots = [at(x, y, 0.832) for x in np.linspace(0.08, 1.16, 7) for y in (0.18, 0.78)]
    K.mat("zinc")
    qd.heads(K, spots, Z, 0.014)
    # level glass, drain, filler
    K.mat("castG")
    rbox(K, at(0.24, 0.79, 0.50), (0.06, 0.025, 0.40), 0.006)
    K.mat("dial")
    rbox(K, at(0.24, 0.804, 0.50), (0.024, 0.008, 0.30), 0.002)
    K.mat("tubing").tube(at(0.62, 0.77, 0.26), at(0.62, 0.86, 0.26), 0.02, 10)
    parts.lever_valve(K, at(0.62, 0.91, 0.26), (0, 1, 0), (0, 0, 1))
    K.mat("steelD")
    turn(K, [(0.05, 0.028), (0.075, 0.028)], at(0.62, 0.91, 0.26), Y, 10)
    K.mat("black")
    turn(K, [(0, 0.03), (0.05, 0.03), (0.05, 0.05), (0.10, 0.05), (0.11, 0.04)], at(1.08, 0.30, 0.83), Z, 16)
    # motors
    for x in (0.34, 0.86):
        o = at(x, 0.47, 0.83)
        K.mat("steelD")
        turn(K, [(0, 0.14), (0.02, 0.14), (0.02, 0.10), (0.13, 0.10), (0.13, 0.13), (0.15, 0.13)], o, Z, 20)
        K.mat("blue")
        turn(K, [(0.15, 0.112), (0.45, 0.112), (0.45, 0.127), (0.54, 0.127), (0.555, 0.10)], o, Z, 20)
        for i in range(12):
            w = 2 * math.pi * i / 12
            d = V(math.cos(w), math.sin(w), 0)
            K.beam(o + d * 0.118 + Z * 0.16, o + d * 0.118 + Z * 0.44, 0.008, 0.022, up=d)
        rbox(K, o + V(0, -0.145, 0.30), (0.11, 0.07, 0.11), 0.008)
        torus(K, o + Z * 0.585, X, 0.026, 0.007, 12, 5)
    # valve block with four valves, gauge, tubes from the pumps
    K.mat("qdAlu")
    rbox(K, at(0.60, 0.70, 0.98), (0.34, 0.13, 0.16), 0.006)
    K.mat("steelD")
    for e in (-0.13, 0.13):
        K.beam(at(0.60 + e, 0.70, 0.83), at(0.60 + e, 0.70, 0.90), 0.05, 0.08)
    for i, e in enumerate((-0.12, -0.04, 0.04, 0.12)):
        K.mat("steelD")
        rbox(K, at(0.60 + e, 0.70, 1.09), (0.055, 0.09, 0.06), 0.004)
        K.mat("rubber" if i % 2 else "blue")
        rbox(K, at(0.60 + e, 0.70, 1.16), (0.045, 0.05, 0.08), 0.005)
    parts.small_gauge(K, at(0.60, 0.765, 0.98), Y, Y, 0.045)
    K.mat("tubing")
    for x, e in ((0.34, 0.43), (0.86, 0.77)):
        bent(K, [at(x, 0.56, 0.90), at(x, 0.70, 0.90), at(x, 0.70, 0.98), at(e, 0.70, 0.98)], 0.012, 0.03, 8)
        fitting(K, at(e, 0.70, 0.98), (-1 if e < 0.6 else 1, 0, 0), 0.013)
    # accumulators
    for y in (0.27, 0.63):
        shape = [
            (0, 0.035),
            (0.05, 0.095),
            (0.12, 0.11),
            (1.05, 0.11),
            (1.14, 0.08),
            (1.19, 0.03),
            (1.26, 0.03),
        ]
        K.mat("black")
        turn(K, shape, at(1.34, y, 0.26), Z, 20)
        K.mat("zinc")
        for z in (0.52, 1.16):
            turn(K, [(-0.02, 0.116), (0.02, 0.116)], at(1.34, y, z), Z, 20)
            rbox(K, at(1.465, y, z), (0.03, 0.06, 0.05), 0.003)
    K.mat("tubing")
    bent(
        K,
        [at(1.34, 0.27, 0.27), at(1.34, 0.27, 0.19), at(1.34, 0.63, 0.19), at(1.34, 0.63, 0.27)],
        0.012,
        0.04,
        8,
    )
    way = [at(1.34, 0.45, 0.19), at(1.34, 0.45, 0.93), at(1.20, 0.45, 0.93), at(1.20, 0.72, 0.93)]
    bent(K, [*way, at(0.77, 0.72, 0.93)], 0.012, 0.03, 8)
    # frame at the back with the ports
    K.mat("steelD")
    for x in (0.02, 1.50):
        K.beam(at(x, 0.09, 0.02), at(x, 0.09, 2.08), 0.05, 0.05)
    for z in (0.52, 1.16):
        K.beam(at(1.50, 0.09, z), at(1.50, 0.75, z), 0.04, 0.04)
    for z in (1.40, 2.05):
        K.beam(at(0.0, 0.07, z), at(1.52, 0.07, z), 0.05, 0.05)
    K.beam(at(1.50, 0.75, 0.16), at(1.50, 0.75, 1.18), 0.04, 0.04)
    K.mat("tubing")
    ends = []
    for i, r in enumerate((0.013, 0.016, 0.010)):
        x, u, h = 0.53 + 0.07 * i, 0.15 + 0.07 * i, 1.62 + 0.07 * i
        y, z = WALL + 0.135, 11.72 + 0.07 * i
        fitting(K, at(x, 0.635, 1.0), -Y, r)
        way = [at(x, 0.62, 1.0), at(x, 0.135, 1.0), at(x, 0.135, h), at(u, 0.135, h)]
        way += [(UNIT + u, y, z), (0.95, y, z), (0.95, WALL, z)]
        bent(K, way, r, 0.05, 8)
        ends.append((UNIT + u, z))
    for z in np.arange(3.2, 11.5, 1.6):
        clip(K, (UNIT + 0.22, WALL + 0.135, z), 1, 3, 0.07)
    for x in np.arange(1.6, 6.3, 1.5):
        clip(K, (x, WALL + 0.135, 11.79), 0, 3, 0.07)
    K.mat("steelD")
    rbox(K, (0.95, WALL + 0.04, 11.79), (0.16, 0.03, 0.30), 0.004)
    # motor cables from the cabinet
    K.mat("castG")
    for x, z in ((0.34, 1.10), (0.86, 1.17)):
        bent(K, [(CABINET + 0.47, WALL + 0.21, z), at(x, 0.21, z), at(x, 0.30, z)], 0.012, 0.05, 8)


def climb(K):
    """ladder with safety cage to a small landing in front of a hatch in the wall (guessed)"""
    x, y, z1 = LADDER, WALL + 0.2, LANDING + 1.1
    K.mat("steel")
    for e in (-0.225, 0.225):
        K.beam((x + e, y, 0), (x + e, y, z1), 0.012, 0.065, up=Y)
        for z in (0.6, 2.9, 5.2, 7.5, 9.8):
            K.beam((x + e, WALL, z), (x + e, y, z), 0.05, 0.012, up=Z)
    for z in np.arange(0.3, LANDING + 0.1, 0.3):
        K.tube((x - 0.225, y, z), (x + 0.225, y, z), 0.011, 6)
    ring = [V(x + 0.36 * math.cos(w), y + 0.72 * math.sin(w), 0) for w in np.linspace(0, math.pi, 9)]
    ring = [V(x + 0.225, y, 0), *ring[1:-1], V(x - 0.225, y, 0)]
    for z in np.linspace(2.4, 9.3, 8):
        for a, b in zip(ring, ring[1:]):
            K.beam(a + Z * z, b + Z * z, 0.007, 0.05)
    for a in ring[1:-1]:
        K.beam(a + Z * 2.38, a + Z * 9.32, 0.035, 0.007, up=a - V(x, y, 0))
    # landing: grating on two brackets, rail that closes the ladder's side as well
    x0, x1, front = 7.9, 8.8, WALL + 0.80
    steelwork.grating(K, (x0, WALL + 0.05, LANDING), a=x1 - x0, b=0.75)
    K.mat("steelD")
    for a in (x0 + 0.05, x1 - 0.05):
        K.beam((a, WALL, LANDING - 0.08), (a, front, LANDING - 0.08), 0.07, 0.09)
        K.beam((a, WALL, LANDING - 0.75), (a, front - 0.12, LANDING - 0.12), 0.05, 0.05)
    K.beam((x0, front, LANDING - 0.05), (x1, front, LANDING - 0.05), 0.012, 0.15)
    K.mat("steel")
    q = [
        V(x0, WALL, LANDING),
        V(x0, front, LANDING),
        V(x1, front, LANDING),
        *(p + Z * LANDING for p in ring[4:0:-1]),
    ]
    q.append(V(x + 0.225, y, LANDING))
    for h in (0.55, 1.08):
        for a, b in zip(q, q[1:]):
            K.beam(a + Z * h, b + Z * h, 0.035, 0.035)
    for p in (q[1], q[2]):
        K.beam(p - Z * 0.1, p + Z * 1.1, 0.045, 0.045)
    # hatch: frame, door, hinges, dogs, grab rail
    c = V(8.32, WALL, LANDING + 1.0)
    K.mat("steelD")
    rbox(K, c + Y * 0.03, (0.96, 0.06, 1.52), 0.01)
    K.mat("grey")
    rbox(K, c + Y * 0.085, (0.78, 0.05, 1.34), 0.012)
    K.mat("castG")
    for z in (-0.45, 0.45):
        K.tube(c + V(-0.41, 0.11, z - 0.09), c + V(-0.41, 0.11, z + 0.09), 0.024, 10)
        rbox(K, c + V(-0.32, 0.12, z), (0.20, 0.02, 0.09), 0.004)
    for e, z in ((0.36, -0.5), (0.36, 0.0), (0.36, 0.5), (0.0, -0.62), (0.0, 0.62)):
        rbox(K, c + V(e, 0.125, z), (0.05 if e == 0 else 0.13, 0.03, 0.13 if e == 0 else 0.05), 0.006)
        turn(K, [(0, 0.03), (0.03, 0.03), (0.04, 0.02)], c + V(e, 0.135, z), Y, 10)
    K.mat("steel")
    bent(
        K,
        [c + V(0.2, 0.11, -0.12), c + V(0.2, 0.19, -0.12), c + V(0.2, 0.19, 0.12), c + V(0.2, 0.11, 0.12)],
        0.011,
        0.03,
        8,
    )


def ribs(K):
    """upright ribs on the wall's plates between the risers"""
    K.mat("conc")
    for x0, x1 in ((-8.5, -7.9), (-6.9, -5.5), (-4.5, -2.15), (-1.15, 0.55), (2.15, 4.85)):
        n = round((x1 - x0) / 0.235)
        for i in range(n + 1):
            x = x0 + (x1 - x0) * i / n
            K.beam((x, WALL + 0.02, 6.95), (x, WALL + 0.02, 11.05), 0.05, 0.08, up=Y)


def camera(K, p, d):
    """Camera in a weatherproof housing with a sun shield on a wall arm; p = middle, d = where it looks"""
    p, d = V(*p), unit(V(*d))
    side = unit(np.cross(d, Z))
    up = np.cross(side, d)
    K.mat("white").beam(p - d * 0.17, p + d * 0.15, 0.12, 0.12, up=up)
    K.beam(p - d * 0.15 + up * 0.075, p + d * 0.24 + up * 0.075, 0.15, 0.008, up=up)
    K.mat("black").beam(p + d * 0.15, p + d * 0.156, 0.10, 0.10, up=up)
    K.mat("castG")
    turn(K, [(-0.05, 0.03), (0.03, 0.03), (0.05, 0.05)], p - up * 0.115, up, 12)


def leg_cameras(K):
    """a camera high on the end of each north leg, its conduit down to a box and into the ground"""
    for s in (-1, 1):
        x, z = s * 13.4, 9.2
        K.mat("steelD").beam((x, 9.05, z - 0.18), (x, 9.62, z - 0.18), 0.05, 0.05)
        K.beam((x, 9.05, z - 0.55), (x, 9.4, z - 0.2), 0.035, 0.035)
        rbox(K, (x, 9.065, z - 0.35), (0.16, 0.03, 0.55), 0.004)
        camera(K, (x, 9.58, z), (-s, 0.35, -0.22))
        parts.junction_box(K, (x, 9.05, 1.5), (0, 1, 0))
        K.mat("castG")
        bent(
            K,
            [
                (x + 0.12, 9.12, 1.77),
                (x + 0.12, 9.12, z - 0.10),
                (x + 0.12, 9.50, z - 0.10),
                (x + 0.02, 9.56, z - 0.06),
            ],
            0.014,
            0.05,
            8,
        )
        for i in (-1, 0, 1):
            K.tube((x + 0.107 * i, 9.14, 0), (x + 0.107 * i, 9.14, 1.2), 0.016, 8)
        for h in np.arange(2.6, z - 0.6, 1.6):
            K.beam((x + 0.05, 9.06, h), (x + 0.19, 9.06, h), 0.03, 0.03)
            K.beam((x + 0.12, 9.05, h), (x + 0.12, 9.14, h), 0.045, 0.02)


def north_side(K):
    lip_header(K)
    low = standpipe(K)
    leg_pipes(K)
    top = branch(K)
    drive_lines(K, low, top)
    cable_way(K)
    hydraulic_unit(K)
    climb(K)
    ribs(K)
    leg_cameras(K)
