"""Tank farm + horizontal-tank pit between the pad and the road. The buildings beside it are in buildings.py.

Positions come from one least-squares fit of the video (frames 300, 500, 700), the public-domain NOAA aerial
of early 2026 and three 4K aerials of November and December 2026. That fit puts the ground here about 1.4 m
above the launch pad (GRADE). The state shown is 12 December 2026."""

import math

import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

import farmparts
import parts
import steelwork
import tankparts
from farmparts import FarmKit, blind, flange, hand_valve, ring, small_valve, weld
from kit import COL, V, unit
from parts import X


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


def car(K, x, y, yaw, m="dark", truck=False, z=0.0):
    T = K.T.copy()
    K.frame((x, y, z), yaw)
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
WALL_FOOT = 2.15, 1.87  # ground level along the south face of the blast wall, at its bend and its east end
TANK_R, TANK_Z = 1.65, 5.55  # horizontal tanks: radius, axis height
COL["ribF1"], COL["ribF2"] = (0.56, 0.54, 0.51), (0.63, 0.61, 0.57)  # strips of the ribbed slab
COL["wallC"], COL["wallJoint"] = (
    (0.785, 0.765, 0.745),
    (0.40, 0.37, 0.34),
)  # blast wall: concrete, plate joints
COL["wallPlate"], COL["wallBand"] = (
    (0.655, 0.66, 0.665),
    (0.64, 0.625, 0.61),
)  # its cladding, the stained foot
HEADER_Z = 9.05  # weathered header pipes, straight above the tank crowns
HEADER_A = 8.5  # the same pipes over bank A, lower: about 1.1 m from the riser flange to the axis
RUN_Z = 2.4  # axis of the big pipes that run just above the ground
UP = V(0, 0, 1)


def drop_elbow(K, c, d, r=0.36):
    """Bend from an upright pipe into a level one, on a leg; c = corner of the axes, d = level direction. Both
    pipes go on 1.15 m from the corner."""
    c, d = V(*c), unit(V(*d))
    K.pipe([c + UP * 1.15, c, c + d * 1.15], r, 24, 1.5)
    farmparts.elbow_leg(K, (c[0], c[1], GRADE), d, h=round(c[2] - GRADE - 0.12, 2))


def drop_tee(K, c, d, r=0.36, m="taupe"):
    """Tee where an upright pipe comes down on a level one of the same size, on a leg."""
    c, d = V(*c), unit(V(*d))
    K.mat(m).lathe(
        c - d * (r + 0.1),
        c + d * (r + 0.1),
        [(0, r), (0.04, r + 0.014), (0.96, r + 0.014), (1, r)],
        28,
        False,
    )
    K.lathe(c, c + UP * (r + 0.13), [(0, r + 0.014), (0.85, r + 0.014), (1, r)], 28, False)
    for p, e in ((c - d * (r + 0.11), d), (c + d * (r + 0.11), d), (c + UP * (r + 0.14), UP)):
        weld(K, p, e, r)
    farmparts.elbow_leg(K, (c[0], c[1], GRADE), d, h=round(c[2] - GRADE - r + 0.05, 2))


def feed_valve(K, c, d, r):
    """Hand-worked shut-off valve in a level pipe: butterfly valve with a worm gear and wheel."""
    c, d = V(*c), unit(V(*d))
    k = r / 0.25
    parts.butterfly(K, c, d, k=k, bolts=20)
    farmparts.gear_drive(K, c + UP * (0.56 * k + 0.15 * 1.2), d, k=1.2)


def valve_skid(K, start, yaw, branches, pitch, end, stack=2.45, first=1.6, valve=1.0, supply=(), bend=False):
    """Row of vents on a big pipe: valve with its drive, then an open upright stack.

    The pipe starts at `start` and runs along local -y for `end` metres; branches point to local +x. bend =
    its start is the bend below an upright pipe."""
    K.frame((*start, 0), yaw)
    z = RUN_Z
    K.mat("pipeB").tube((0, -1.15 if bend else 0, z), (0, -end, z), 0.36, 32)
    if bend:
        drop_elbow(K, (0, 0, z), (0, -1, 0))
    else:
        flange(K, (0, -0.35, z), (0, 1, 0), 0.36, 20)
    ys = [-first - pitch * i for i in range(len(branches))]
    for y, m in zip(ys, branches):
        farmparts.vent_line(K, (0, y, z), valve=valve, stack=stack)
        farmparts.drive(K, valve, y, z, m)
    for a, b in zip(ys, ys[1:]):
        K.mat("pipeB")
        weld(K, (0, (a + b) / 2, z), (0, 1, 0), 0.36)
    x0, x1, y0, y1 = -0.55, stack + 0.35, ys[-1] - 0.5, ys[0] + 0.5
    farmparts.edge(K, x0, x1, y0, y1, GRADE)
    for y in (*(() if bend else (ys[0] + 0.62,)), -end + 0.45):
        farmparts.prop(K, (0, y, z), (0, 1, 0), 0.36, GRADE, "steelD")
    farmparts.air_line(K, stack + 0.47, y1 + 0.1, y0 - 0.1, [y - 0.3 for y in ys], GRADE, supply)
    K.frame()


def cabinet(K, x, y, yaw, d, fittings=False):
    """Control cabinet; fittings = tubing panel on its east side."""
    K.frame((x, y, GRADE), yaw)
    farmparts.cabinet_body(K, (0, 0, 0), w=d[0], d=d[1], h=d[2])
    if fittings:
        farmparts.tube_panel(K, (d[0] / 2, 0, 0), h=d[2])
    K.frame()


def horizontal_tank(
    K,
    cap,
    tee,
    south,
    north,
    stubs,
    saddles,
    clamps,
    wraps=(),
    side=False,
    h=HEADER_Z,
    lugs=(5.65,),
    shades=(),
    last=False,
    ends=False,
):
    """One tank and its header pipe. cap/tee = south/north end of the header, h = height of its axis.

    From aerials of 17 and 25 November and 5, 7 and 13 December.
    south/north = how far the tank runs past those ends; stubs and clamps = distances of the risers
    and of the bolted joints from the tee; saddles = south and north saddle, from the ends;
    wraps = the risers whose tee is wrapped in weathered tape; side = capped nozzle beside the south end;
    lugs = the pairs of lifting lugs, from the tee; shades = colours of the header between its joints;
    ends = with a cabinet and its pipes under the south end."""
    d = unit(tee - cap)
    a = V(-d[1], d[0], 0)
    p, q = cap - d * south + UP * TANK_Z, tee + d * north + UP * TANK_Z
    long, run = np.linalg.norm(q - p), np.linalg.norm(tee - cap)
    bank = "b" if side else "a"
    spare = (long - tankparts.PIT[bank]) / 2  # the tanks of a bank share one shell; they differ by 0.1 m
    tankparts.pit_tank(
        K,
        p + d * spare,
        d,
        TANK_Z - GRADE,
        bank,
        [(t if i else long - t) - spare for i, t in enumerate(saddles)],
        [north + t - spare for t in stubs],
        [north + t - spare for t in lugs],
        last,
        side,
        ends,
    )

    top = UP * h
    r = 0.34
    ends = (0, *clamps, run) if shades else (0, run)
    names = ("taupe", *shades) if shades else ("taupe",)
    for s, t, m in zip(ends, ends[1:], names):
        K.mat(m).tube(tee + top - d * t, tee + top - d * s, r, 20)
    blind(K, cap + top, -d, r, m="alu" if shades else "taupe")

    for t in clamps:
        flange(K, tee + top - d * t, d, r, 20)
    crown = TANK_Z + TANK_R
    for t in stubs:
        c = tee - d * t
        m = names[sum(t > s for s in clamps)] if shades else "taupe"
        K.mat(m)
        K.lathe(c + top - d * 0.45, c + top + d * 0.45, [(0, r + 0.02), (1, r + 0.02)], 20)  # welded tee
        for s in (-0.46, 0.46):
            weld(K, c + top + d * s, d, r + 0.014)
        if t in wraps:
            K.mat("asphalt").tube(c + top - d * 0.4, c + top + d * 0.42, r + 0.035, 20)
            K.mat("steelD")
            for s, w in ((-0.41, 0.03), (-0.16, 0.012), (0.1, 0.012), (0.4, 0.03)):  # tape edges
                K.tube(c + top + d * s, c + top + d * (s + w), r + 0.042, 20)
            K.mat(m)
        K.lathe(  # the branch narrows from the header to the tank nozzle
            c + UP * (crown + 0.05),
            c + top,
            [(0, 0.17), (0.3, 0.17), (0.5, 0.26), (1, 0.26)]
            if shades
            else [(0, 0.17), (0.42, 0.17), (0.62, 0.27), (1, 0.27)],
            16,
            False,
        )
        flange(K, c + UP * (crown + 0.2), UP, 0.19, m=m)
    if side:
        c = cap + top + d * 0.3
        K.mat("taupe").tube(c, c + a * 0.52, 0.2, 14)
        K.lathe(c + a * 0.5, c + a * 0.62, [(0, 0.225), (0.5, 0.215), (1, 0.1)], 14)


def crown_line(K):
    """Thin gas line over the north crowns of bank A, from aerials of 7 and 13 December.

    It starts at the closed west end of the manifold, runs north along the first tank and then east over a
    flanged nozzle on every tank; from the last nozzle a loop leads up, across and down to the ground. The
    valves beside the first nozzle are only seen small; their arrangement is a guess."""
    z, crown = 7.75, TANK_Z + TANK_R
    first, step = V(12.34, 99.97, 0), V(3.685, 0.703, 0)
    e = unit(step)
    s = V(e[1], -e[0], 0)  # to the south
    last = first + step * 4
    west, corner = V(11.21, 99.75, z), V(11.86, 96.02, z)
    up = V(11.86, 96.02, 8.32)
    K.mat("taupeG").pipe(
        [up + e * 0.2, up, corner, west, first + UP * z, last + e * 0.12 + UP * z], 0.05, 14, 2
    )
    flange(K, up + e * 0.16, e, 0.05, 4)
    flange(K, corner * 0.35 + west * 0.65, west - corner, 0.05, 4)
    for k in range(5):
        c = first + step * k
        K.mat("white").tube(c + UP * (crown - 0.06), c + UP * (crown + 0.1), 0.13, 18)
        flange(K, c + UP * (crown + 0.19), UP, 0.09, 6)
        K.mat("steel").tube(c + UP * (crown + 0.3), c + UP * z, 0.05, 12)
        for t in (-0.16, 0.16):
            ring(K, c + e * t + UP * z, e, 0.055, 4, t=0.02, rim=1.7)
        if k in (1, 2, 3):  # low blind cover south of the nozzle
            c = c + s * 0.58
            K.mat("steelD").lathe(
                c + UP * (crown - 0.05),
                c + UP * (crown + 0.1),
                [(0, 0.11), (0.5, 0.11), (0.5, 0.16), (1, 0.16)],
                20,
            )
    c = first + s * 0.42 + e * 0.05  # relief valve on its own nozzle beside the first one
    K.mat("white").tube(c + UP * (crown - 0.06), c + UP * (crown + 0.08), 0.13, 18)
    flange(K, c + UP * (crown + 0.17), UP, 0.09, 6)
    K.mat("steelD").lathe(
        c + UP * (crown + 0.25),
        c + UP * (crown + 0.75),
        [(0, 0.06), (0.2, 0.1), (0.45, 0.1), (0.55, 0.05), (1, 0.05)],
        16,
    )
    K.mat("steel").pipe([c + UP * (crown + 0.42), c - e * 0.5 + UP * (crown + 0.42)], 0.045, 12)
    hand_valve(K, c - e * 0.34 + UP * (crown + 0.42), e, 0.045, "steelD")
    parts.lifting_lug(K, first + s * 0.95 + UP * (crown - 0.015), e, UP, 1.25, m="tkWhite")
    a = last + e * 0.12 + UP * z
    b = V(29.3, 103.25, 0)
    K.mat("taupeG").pipe([a, a + UP * 1.6, b + UP * (z + 1.6), b + UP * GRADE], 0.06, 14, 2)
    q = b + V(0.19, 0.05, 0)
    K.mat("black").beam(q + UP * GRADE, q + UP * 5.2, 0.16)  # post beside its long drop
    for h in (2.6, 3.8, 5.0):
        K.mat("black").beam(b + (q - b) * 0.42 + UP * h, q + UP * h, 0.1, 0.05)
        farmparts.pipe_clamp(K, b + UP * h, UP, q - b, k=0.6)


def head_lines(K, caps, tees):
    """Thin lines on the south crowns of bank B, from the aerial of 5 December (about 0.2 m).

    Two separate vapour lines, each over three tanks; the drains from the end covers of the second and fifth
    header, each over a black drip tray; a hose on the third tank; a blanked nozzle on the fifth head."""
    d = unit(tees[0] - caps[0])
    crown = TANK_Z + TANK_R

    def nozzle(p, top=8.0):
        K.mat("white").tube(p + UP * (crown - 0.08), p + UP * (crown + 0.04), 0.2, 16)
        ring(K, p + UP * (crown + 0.12), UP, 0.09, 8, "steel", 0.03, 1.7)
        ring(K, p + UP * (crown + 0.2), UP, 0.09, 0, "steel", 0.03, 1.7)
        K.mat("pipeB").tube(p + UP * crown, p + UP * top, 0.075, 14)

    def cap_end(q, n):
        ring(K, q, n, 0.09, 0, "steel", 0.03, 1.6)
        ring(K, q + n * 0.07, n, 0.09, 6, "steel", 0.03, 1.6)

    a, b, c = V(43.95, 78.45, 0), V(47.55, 79.2, 0), V(51.45, 80.02, 0)  # first line and its nozzles
    e = unit(c - a)
    K.mat("pipeB").tube(a - e * 0.3 + UP * 8, c + e * 0.3 + UP * 8, 0.085, 14)
    for p in (a, b, c):
        nozzle(p)
    cap_end(a - e * 0.3 + UP * 8, -e)
    cap_end(c + e * 0.3 + UP * 8, e)
    flange(K, b + e * 0.5 + UP * 8, e, 0.085, 8)
    flange(K, b - e * 0.35 + UP * 8, e, 0.085, 8)
    # second line: its ends turn north to the nozzles of the fourth and sixth tank
    a, b, c = V(55.23, 79.55, 0), V(59.23, 80.42, 0), V(63.1, 81.3, 0)
    e = unit(c - a)
    for p, q in ((a, V(55.23, 80.88, 0)), (c - e * 0.15, V(62.86, 81.98, 0))):
        nozzle(q, 7.5)
        K.mat("pipeB").pipe([p + UP * 8, q + UP * 8, q + UP * 7.5], 0.075, 14, 2)
    nozzle(b)
    K.mat("pipeB").tube(a - e * 0.12 + UP * 8, c + UP * 8, 0.085, 14)
    cap_end(a - e * 0.12 + UP * 8, -e)
    cap_end(c + UP * 8, e)
    flange(K, b + e * 0.45 + UP * 8, e, 0.085, 8)
    flange(K, b - e * 0.35 + UP * 8, e, 0.085, 8)
    for k, end in ((1, V(47.6, 79.21, 8.0)), (4, V(59.25, 80.42, 8.0))):
        c = caps[k]
        path = [c - d * t + UP * z for t, z in ((0.15, HEADER_Z), (0.72, HEADER_Z), (0.85, 8.1), (1.1, 8.02))]
        K.mat("pipeB").pipe([*path, end], 0.085, 14, 1.8)
        flange(K, c - d * 0.3 + UP * HEADER_Z, d, 0.085, 8)
        flange(K, c - d * 1.35 + UP * 8.0, d, 0.085, 8)
        a = V(-d[1], d[0], 0)  # tray on the crown under the end cover
        p, q = c + d * 0.7 + UP * (crown + 0.08), c - d * 0.95 + UP * (crown + 0.08)
        K.mat("dark").beam(p, q, 0.46, 0.03)
        for w in (-0.23, 0.23):
            K.beam(p + a * w + UP * 0.05, q + a * w + UP * 0.05, 0.03, 0.12)
        for t in (p, q):
            K.beam(t - a * 0.23 + UP * 0.05, t + a * 0.23 + UP * 0.05, 0.03, 0.12)
    K.mat("black").pipe(  # hose from a riser down the west flank of the third tank
        [
            (49.95, 88.2, 7.4),
            (49.75, 88.05, 7.27),
            (49.2, 87.75, 7.05),
            (48.65, 87.4, 6.55),
            (48.38, 87.25, 5.5),
        ],
        0.035,
        10,
        6,
    )
    c = caps[4] - d * 7.05 + V(0.53, 0.1, TANK_Z - 0.55)
    K.mat("white").tube(c, c - d * 0.32, 0.2, 18)
    blind(K, c - d * 0.36, -d, 0.2, 12)


def pit(K):
    """5 + 6 horizontal tanks with their header pipes, manifolds, white return pipes and vent-valve skids."""
    caps = [V(17.80 + 3.70 * k, 69.0 + 0.72 * k, 0) for k in range(5)]
    tees = [V(12.95 + 3.74 * k, 96.3 + 0.69 * k, 0) for k in range(5)]
    for k, (c, t) in enumerate(zip(caps, tees)):
        mid = 14.3 if k == 0 else 14.1
        horizontal_tank(
            K,
            c,
            t,
            6.3,
            5.9,
            (1.02, mid, 26.97),
            (7.9, 6.3),
            (0.42, 8.28, 19.85),
            h=HEADER_A,
            lugs=(9.55, 18.85),
            shades=("taupeB" if k % 2 else "taupeG", "taupeG", "taupeG"),
            last=k == 4,
            ends=k in (0, 2, 4),
        )
    west = tees
    # wide bottom outlet of the first tank with a bolted cover to the west (17, 25 November and 13 December)
    side = unit(V(-0.985, -0.173, 0))
    c = V(13.95, 79.62, 3.5)
    K.mat("white").pipe([c - side * 1.75 + UP * 0.75, c - side * 1.75, c], 0.66, 32, 1.0)
    blind(K, c, side, 0.66, 36, "white")
    caps = [V(43.48 + 3.766 * k, 80.87 + 0.816 * k, 0) for k in range(6)]
    tees = [V(40.47 + 3.772 * k, 97.05 + 0.802 * k, 0) for k in range(6)]
    for k, (c, t) in enumerate(zip(caps, tees)):
        stubs = (1.0, 5.0, 10.4, 15.6) if k < 4 else (2.6, 5.2, 10.5, 15.7)
        wraps = stubs[2:] if k < 2 else ()
        horizontal_tank(
            K,
            c,
            t,
            7.2,
            2.85,
            stubs,
            (5.1, 3.2),
            (0.6 if k < 5 else 1.8,),
            wraps,
            True,
            last=k == 5,
            ends=k in (0, 3),
        )
    head_lines(K, caps, tees)
    # north manifolds: bank A drops to the skid between the banks, B1-B3 to a low pipe beside it,
    # B4-B6 to the east skid. clamps = bolted joints, as distances from the closed end
    for end, drop, foot, tap, clamps, h in (
        ((12.2, 96.16), (30.99, 99.63), RUN_Z, west, (3.87, 18.2), HEADER_A),
        ((48.6, 98.8), (37.0, 96.33), RUN_Z, tees[:3], (3.85, 8.9), HEADER_Z),
        ((51.24, 99.34), (62.55, 101.74), RUN_Z, tees[3:], (9.75,), HEADER_Z),
    ):
        e, g = V(*end, h), V(*drop, h)
        d = unit(g - e)
        K.mat("taupe").pipe([e, g, V(*drop, foot + (0.0 if tap is west else 1.15))], 0.36, 24, 3)
        if tap is west:  # tee on the pipe of the skid, which the gas pipe joins from the north
            drop_tee(K, V(*drop, foot), (0, 1, 0))
        for c, n in ((g - d * 1.1, d), (g - d * 2.9, d), (g - UP * 1.1, UP), (g - UP * 3.1, UP)):
            weld(K, c, n, 0.36)
        blind(K, e, -d, 0.36)
        for t in clamps:
            flange(K, e + d * t, d, 0.36, 20)
        flange(K, V(*drop, foot + 0.75), UP, 0.36, 20)
        for t in tap:
            K.mat("taupe").tube(t + UP * h - d * 0.5, t + UP * h + d * 0.5, 0.39, 14)
    crown_line(K)
    white_returns(K)
    return_valves(K)
    sumps(K)
    # vent skids: actuated valves in front of open stacks, on the ends of the three down pipes
    colours = ("red", "steel", "orange", "orange")
    valve_skid(K, (30.99, 99.0), 9.6, colours, 0.82, 4.95, first=1.75, supply=((1.2, 1.1), (1.5, 0.6)))
    blind(K, (31.82, 94.1, RUN_Z), (0.166, -0.986, 0), 0.36)
    valve_skid(K, (62.55, 101.74), 11.9, ("red", "steel", "red", "orange"), 0.88, 4.3, first=1.05, bend=True)
    # third skid lies east-west: two valves on its west end, three beyond the flange
    K.frame((38.1, 91.25, 0), 12.2)
    K.mat("pipeB").pipe([(0, 4.05, RUN_Z), (0, 0, RUN_Z), (-3.6, 0, RUN_Z)], 0.36, 24)
    drop_elbow(K, (0, 5.2, RUN_Z), (0, -1, 0))
    K.lathe((-3.6, 0, RUN_Z), (-4.05, 0, RUN_Z), [(0, 0.36), (0.2, 0.36), (0.9, 0.21), (1, 0.21)], 16)
    K.tube((-4.0, 0, RUN_Z), (-7.0, 0, RUN_Z), 0.21, 14)
    flange(K, (-4.15, 0, RUN_Z), (1, 0, 0), 0.21, 12)
    flange(K, (-3.5, 0, RUN_Z), (1, 0, 0), 0.36, 20)
    flange(K, (0, 2.0, RUN_Z), (0, 1, 0), 0.36, 20)
    blind(K, (-7.0, 0, RUN_Z), (-1, 0, 0), 0.21, 12)
    for x, r in ((-6.75, 0.21), (-5.55, 0.21), (-3.15, 0.36), (-0.6, 0.36)):
        farmparts.prop(K, (x, 0, RUN_Z), (1, 0, 0), r, GRADE, "steelD")
    T = K.T.copy()
    vents = (
        (-6.2, "red", 0.4, 1.75, 0.21),
        (-4.95, "red", 0.4, 1.75, 0.21),
        (-3.0, "steel", 1.35, 2.75, 0.36),
        (-2.25, "orange", 1.35, 2.75, 0.36),
        (-1.5, "red", 1.35, 2.75, 0.36),
    )
    for x, m, valve, stack, header in vents:
        K.T = T @ np.array([[0, -1, 0, x], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
        farmparts.vent_line(K, (0, 0, RUN_Z), valve=valve, stack=stack, header=header)
        farmparts.drive(K, valve, 0, RUN_Z, m)
    # instrument air behind the two groups of stacks (this frame's y = the skid's -x)
    K.T = T @ np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    farmparts.air_line(K, 2.22, 4.35, 6.75, [4.65, 5.9], GRADE)
    farmparts.air_line(K, 3.22, 0.9, 3.5, [1.2, 1.95, 2.7], GRADE)
    farmparts.edge(K, 0.8, 2.1, 4.35, 6.8, GRADE)
    farmparts.edge(K, 0.8, 3.1, 0.9, 3.55, GRADE)
    K.frame()
    # low feeds from the skids up into the belly of the nearest tank, each with a shut-off valve, a pressure
    # transmitter and a drain; these three are a guess, the tanks hide the place on every picture
    for path, side in (
        ([(37.8, 94.2), (41.15, 94.95)], 1),
        ([(63.44, 97.5), (63.65, 96.3), (60.3, 95.55)], -1),
    ):
        path = [V(*p, RUN_Z) for p in path]
        K.mat("pipeB").pipe([*path, (*path[-1][:2], TANK_Z - TANK_R + 0.15)], 0.34, 24)
        flange(K, (*path[-1][:2], TANK_Z - TANK_R - 0.25), UP, 0.34, 20)
        a, d = path[-2], unit(path[-1] - path[-2])
        o = 0.92 if side > 0 else 1.12
        if side > 0:  # branch of the skid's pipe
            K.mat("pipeB").lathe(a, a + d * 0.47, [(0, 0.354), (0.88, 0.354), (1, 0.34)], 24, False)
            weld(K, a + d * 0.48, d, 0.34)
        feed_valve(K, a + d * o, d * side, 0.34)
        farmparts.prop(K, a + d * (o + 0.6), d, 0.34, GRADE)
        farmparts.sense_post(K, a + d * (o + 0.95), d * side)
        farmparts.low_drain(K, a + d * (o + 1.18), d * side)
    for x, y, h in ((31.85, 100.15, 2.7), (33.75, 91.85, 2.55), (63.2, 102.75, 2.3), (38.85, 108.8, 2.2)):
        tankparts.tk_receiver(K, (x, y, GRADE), k=h / 2.5)
    cabinet(K, 30.0, 97.7, 11, (0.8, 0.7, 1.45))
    cabinet(
        K, 61.98, 100.05, 191, (0.8, 0.7, 1.45), fittings=True
    )  # its panel faces west, away from the pipe
    # small lines on posts along the last tank of bank A, and a lamp post
    feet = [V(31.6, 83.0, 0), V(30.84, 89.82, 0), V(30.27, 92.95, 0), V(29.78, 95.47, 0)]
    lines = ((-0.38, 0.085), (-0.14, 0.03), (0.08, 0.045), (0.3, 0.03))
    for k, p in enumerate(feet):
        farmparts.line_post(K, p + UP * GRADE, (1, 0.2, 0), box=k in (1, 2))
    for s, r in lines:
        way = [p + unit(V(1, 0.2, 0)) * s + UP * (3.9 + r) for p in feet]
        K.mat("bareF").pipe(way, r, 14)
        blind(K, way[0], way[0] - way[1], r)
        blind(K, way[-1], way[-1] - way[-2], r)
        for a, b in zip(way, way[1:]):
            flange(K, a * 0.45 + b * 0.55, b - a, r)
    for i in range(4):  # tubes that drop from these lines and run along the ground to the control cabinet
        x, y = 29.72 + 0.09 * i, 95.75 + 0.11 * i
        path = [(x, y - 0.25, 3.93), (x, y, 3.8), (x, y, GRADE + 0.25), (x + 0.03, 97.3, GRADE + 0.25)]
        K.mat("tubing").pipe(path, 0.02, 10, 4)
    farmparts.lamp_post(K, (36.28, 96.01, GRADE), (1, 0.2, 0))


def sumps(K):
    """Row of narrow concrete covers between the banks, the sump west of the east vent skid, and the small
    lines on the ground between them.

    The covers are pale with dark joints about every half metre on aerials of 7 and 13 December, where most
    of them lie in shade; how many there are is a guess. The other points on the ground come from the 25
    November oblique; the parts hidden by the tanks and white pipes are extrapolated."""
    g = GRADE
    K.mat("pad").prism([(30.0, 89.0), (30.9, 84.2), (39.3, 86.2), (38.6, 90.95)], g - 0.05, g + 0.03)
    n0, n1, s0, s1 = V(30.0, 89.0, 0), V(38.6, 90.95, 0), V(30.9, 84.2, 0), V(39.3, 86.2, 0)
    for i in range(16):  # narrow concrete covers side by side, each a little different in colour
        p, q, r, t = (
            a + (b - a) * w for w in ((i + 0.03) / 16, (i + 0.97) / 16) for a, b in ((s0, s1), (n0, n1))
        )
        shade = 0.62 + 0.13 * math.sin(2.4 * i + 0.6) + 0.08 * math.sin(5.1 * i)
        v, tone = [], []
        for j in range(13):
            w = j / 12
            for k, c in enumerate((p + (q - p) * w, r + (t - r) * w)):
                v.append(c + UP * (g + 0.045))
                stain = 0.05 * math.sin(3.1 * w * (1 + i % 3) + 1.7 * i + 0.8 * k)
                tone.append(float(np.clip(shade + stain - (0.12 if j in (0, 12) else 0), 0, 1)))
        faces = [(2 * j, 2 * j + 1, 2 * j + 3, 2 * j + 2) for j in range(12)]
        K.mat("slabT").add(v, faces, tone)
        for c, d in ((p, q), (r, t)):  # sides in the joints
            rim = [c + UP * (g - 0.02), d + UP * (g - 0.02), d + UP * (g + 0.045), c + UP * (g + 0.045)]
            K.add(rim, [(0, 1, 2, 3) if c is p else (3, 2, 1, 0)], [0.1] * 4)
    K.mat("asphalt").slab([v + UP * (g + 0.036) for v in (s0, s1, n1, n0)], 0.02)  # dark joints
    for a, b in (((29.95, 89.04), (38.6, 91.0)), ((30.9, 84.1), (39.3, 86.1))):  # steel edge channels
        a, b = V(*a, g + 0.05), V(*b, g + 0.05)
        n = V(0.22, -0.975, 0)
        for o, m, w in ((-0.1, "steelD", 0.05), (0, "concD", 0.14), (0.1, "steelD", 0.05)):
            K.mat(m).beam(a + n * o, b + n * o, w, 0.06 if m == "concD" else 0.09)
    K.mat("concL").beam((29.95, 89.04, g + 0.05), (30.9, 84.1, g + 0.05), 0.1, 0.1)
    # wet sump: dark floor in a low kerb, two dividing pipes and a yellow hose
    rim = [(57.2, 96.15), (62.47, 97.4), (62.15, 99.3), (61.35, 99.15), (60.95, 100.95), (56.4, 99.95)]
    K.mat("asphalt").prism(rim, g - 0.05, g + 0.03)
    K.mat("concL")
    for a, b in zip(rim, rim[1:] + rim[:1]):
        K.beam((*a, g + 0.06), (*b, g + 0.06), 0.12, 0.14)
    path = [(59.62, 98.86, g + 0.1), (60.75, 99.15, g + 0.1), (60.45, 100.7, g + 0.1)]
    K.mat("white").pipe(path, 0.04, 10)
    for p, q in ((path[0], path[1]), (path[2], path[1])):
        blind(K, p, V(*p) - V(*q), 0.04)
    path = [(61.2, 97.72, g + 0.19), (61.6, 97.8, g + 0.19), (60.95, 100.4, g + 0.19)]
    K.mat("white").pipe(path, 0.05, 12)
    blind(K, path[2], V(*path[2]) - V(*path[1]), 0.05)
    # the yellow hose sucks from the sump through a strainer and ends on the second pipe
    K.mat("tubing").lathe(
        (59.93, 100.47, g + 0.06),
        (60.02, 100.3, g + 0.06),
        [(0, 0.03), (0, 0.055), (1, 0.055), (1, 0.03)],
        14,
    )
    way = [(60.01, 100.32, 0.055), (60.33, 99.7, 0.055), (60.43, 99.4, 0.18), (60.57, 98.85, 0.18)]
    way += [(60.7, 98.4, 0.055), (60.85, 97.8, 0.12), (61.2, 97.72, 0.19)]
    farmparts.hose(K, [(x, y, g + h) for x, y, h in way], 0.026, 0.2, "yellow")
    # four lines along the ground: two turn north and rise in a hairpin to a nozzle on the flank of the white
    # pipe, two turn south onto low stands beside the third white pipe
    z, low = g + 0.16, g + 0.4
    for k, x in enumerate((38.06, 38.22, 38.17, 37.92)):
        y = 82.55 - 0.27 * k
        path = [(31.2, y - 1.6, g - 0.03), (31.2, y - 1.6, z), (35.1, y - 0.72, z), (x, y - 0.03, z)]
        floor_ring(K, (31.2, y - 1.6, g), 0.055)
        if k < 2:
            north, top = 84.09 + 0.5 * k, 4.15 + 0.05 * k
            path += [(x, north, z), (x, north, top), (37.78, 84.12, top + 0.12)]
        else:
            path += [(x, 81.35, low), (x + 0.49, 78.4, low), (x + 0.98, 75.5, low), (x + 1.0, 75.4, g)]
        K.mat("bareF").pipe(path, 0.055, 12)
    K.mat("steel").tube((37.82, 84.14, 4.3), (37.55, 84.05, 4.3), 0.13, 10)
    farmparts.strut(K, (37.935, 84.0, 2.15), (38.135, 84.68, 2.15), (-1, 0, 0))
    blind(K, (37.55, 84.05, 4.3), (-1, -0.3, 0), 0.1)
    for y in (80.26, 78.0, 76.1):  # stands of the two lines that turn south
        for o in (0.0, -0.25):
            farmparts.prop(K, (38.17 + (81.35 - y) * 0.166 + o, y, low), (-0.166, 1, 0), 0.055, g)
    hand_valve(K, (38.24, 80.92, low), (-0.16, 1, 0), 0.075)
    for x, y in ((38.24, 80.92), (37.99, 80.92)):
        for s in (-0.3, 0.3):
            flange(K, (x - 0.16 * s, y + s, low), (-0.16, 1, 0), 0.055)
    # two lines on posts that cross under the arches, from below bank B to below bank A (5 December; their
    # height is an estimate)
    for a, b in ((V(43.6, 77.65, 0), V(32.8, 76.0, 0)), (V(38.4, 75.55, 0), V(32.9, 74.65, 0))):
        K.mat("bareF").tube(a + UP * (g + 1.6), b + UP * (g + 1.6), 0.06, 14)
        blind(K, a + UP * (g + 1.6), a - b, 0.06)
        blind(K, b + UP * (g + 1.6), b - a, 0.06)
        for t in (0.06, 0.36, 0.7) if a[0] > 40 else (0.05, 0.6):
            farmparts.prop(K, a + (b - a) * t + UP * (g + 1.6), b - a, 0.06, g)
            flange(K, a + (b - a) * (t + 0.08) + UP * (g + 1.6), b - a, 0.06)
    # end of the small lines at the corner of the slab: post with a cross-arm, two drops into the ground
    farmparts.post(K, (31.1, 84.95, 0), g, g + 1.2, 0.14)
    K.mat("black").beam((30.85, 84.88, g + 1.05), (31.6, 85.08, g + 1.05), 0.1)
    parts.junction_box(K, (31.47, 85.1, g + 1.2), (-0.26, 0.97, 0), k=0.7, m="grey", glands=3)
    for x, y in ((31.07, 85.12), (31.33, 85.2)):
        K.mat("bareF").tube((x, y, g - 0.02), (x, y, g + 1.05), 0.05, 16)
        blind(K, (x, y, g + 1.05), UP, 0.05)
        flange(K, (x, y, g + 0.35), UP, 0.05)
    # two hoses from the drops at the slab's corner under a ribbed ramp to the risers of the ground lines;
    # both connections are guesses
    for (x, y), way, (u, v), h in (
        (
            (31.33, 85.2),
            ((31.9, 85.2), (32.5, 84.9), (34.6, 84.6), (35.2, 84.52), (36.2, 84.52)),
            (38.06, 84.09),
            0.55,
        ),
        (
            (31.07, 85.12),
            ((31.07, 85.62), (32.4, 85.25), (34.6, 84.78), (35.2, 84.72), (36.2, 84.72)),
            (38.22, 84.59),
            0.75,
        ),
    ):
        e, w = unit(V(way[0][0] - x, way[0][1] - y, 0)), V(-1, 0, 0)
        p, q = V(x, y, g + 0.8), V(u, v, g + h)
        K.mat("bareF").tube(p, p + e * 0.17, 0.035, 14)
        K.tube(q, q + w * 0.17, 0.035, 14)
        farmparts.joint(K, p + e * 0.17, e, k=0.72)
        farmparts.joint(K, q + w * 0.17, w, k=0.72)
        low = [V(*c, g + (0.035 if c[0] > 35 else 0.14)) for c in way]
        drop = V(*(V(*way[0], 0) * 0.45 + V(x, y, 0) * 0.55)[:2], g + 0.72)
        rise = [V(u - 1.0, v + 0.05, g + 0.035), V(u - 0.45, v, g + h - 0.12)]
        farmparts.hose(K, [p + e * 0.2, drop, *low, *rise, q + w * 0.2], 0.03, 0.3, "rubber")
    a, b, c, d = (V(*p, g + 0.09) for p in ((35.33, 85.0), (35.95, 85.0), (35.95, 84.22), (35.33, 84.22)))
    K.mat("steel").slab([a, d, c, b], 0.03)
    for i in range(7):
        f = (i + 0.5) / 7
        K.beam(a + (d - a) * f + UP * 0.02, b + (c - b) * f + UP * 0.02, 0.03, 0.02)
    for x, s in ((35.33, -1), (35.95, 1)):  # its sloping ends stand on the ground
        K.slab(
            [
                (x, 84.22, g + 0.1),
                (x, 85.0, g + 0.1),
                (x + 0.3 * s, 85.0, g + 0.01),
                (x + 0.3 * s, 84.22, g + 0.01),
            ][::s],
            0.02,
        )


def pipe_ladder(K, a, b):
    """Cable tray strapped along the top of a white pipe of radius 0.7 that dives from a to b."""
    d = unit(b - a)
    s = unit(np.cross(d, UP))
    n = np.cross(s, d)
    a, b = a + d * 0.5, b - d * 0.3
    half = 1.5
    for t in (-half - 0.01, half + 0.01):
        steelwork.cable_tray(K, (a + b) / 2 + d * t + n * 0.76 - s * 0.27, d, n, length=3.0, w=0.3)
    for t in (-2.5, -0.5, 0.5, 2.5):  # steel band round the pipe, bracket and clamps for the tray
        c = (a + b) / 2 + d * t
        parts.clamp_band(K, c, d, n, k=2.8)
        K.mat("zinc").beam(c + n * 0.735 - s * 0.55, c + n * 0.735 + s * 0.02, 0.041, 0.041)
        for o in (-0.52, 0.0):
            K.beam(c + n * 0.72 + s * o, c + n * (0.70 - 1.2 * o * o) + s * (o * 1.02), 0.05, 0.02)


def strapped(low, mid, high, out, o):
    """Line strapped to the upper side of a white pipe that bends at mid, `out` from its axis and o to the
    side: its corner over the bend and its lower end."""
    e, d = unit(mid - low), unit(high - mid)
    side = unit(np.cross(d, UP))
    m, n = np.cross(unit(np.cross(e, UP)), e), np.cross(side, d)
    return mid + (m + n) * out / (1 + m @ n) + side * o, low + (mid - low) * 0.25 + m * out + side * o


EAST_TWIN = V(39.65, 72.3, 2.2), V(39.0, 75.1, 4.4), V(38.4, 77.35, 7.6)  # rise of the east white pipe


def white_returns(K):
    """White return pipes. Two twins rise from sleeves in the ground north of the wall, arch over at about
    8.9 m, then dive to a low run under the nearest tank of each bank; a third stays low.

    Arches: 25 November aerial and the video together. Rise, sleeves, tee, ports, strapped line and the third
    pipe: aerial of 5 December (about 0.3 m). The elbow of the west twin is on the aerial of 13 December; on
    the 5th its branch was still blanked off, and in the video the wall hides it. The twins are taken to be
    equal."""
    belly = TANK_Z - TANK_R + 0.45  # the risers end inside the tank shells
    twins = (
        ((38.05, 70.1), (37.35, 73.1), (36.7, 75.6), (36.2, 77.0), (34.75, 83.4, 1.8), (31.9, 82.6)),
        ((39.65, 72.3), (39.0, 75.1), (38.4, 77.35), (38.1, 78.9), (36.9, 85.3, 3.0), (43.35, 87.0)),
    )
    axes = []
    for k, (elbow, mid, high, crest, dive, tank) in enumerate(twins):
        foot = V(elbow[0] + 0.1, elbow[1] - 0.35, 0)
        rise = [V(*elbow, 2.2), V(*mid, 4.4), V(*high, 7.6), V(*crest, 8.9)]
        axes.append(rise)
        over = V(crest[0] - 0.2, crest[1] + 0.6, 8.9)
        K.mat("white").pipe(
            [foot + UP * 0.9, foot + UP * 1.7, *rise, over, dive, (*tank, dive[2]), (*tank, belly)],
            0.7,
            28,
            2.6,
        )
        sleeve(K, foot, 0.7)
        flange(K, (*tank, 3.45), UP, 0.7, 16, "white")
        d = unit(rise[2] - rise[1])
        side = unit(np.cross(d, UP))
        n = np.cross(side, d)
        K.mat("concL")
        for t in (0.02, 0.5, 0.98):
            weld(K, rise[1] + (rise[2] - rise[1]) * t, d, 0.7, 28)
        # small ports: two on the upper side of the west twin, white-capped ones on the flanks of both
        for t in (0.1, 0.75) if k == 0 else ():
            c = rise[1] + (rise[2] - rise[1]) * t + n * 0.68
            farmparts.cap_joint(K, c, n, bolts=6)
        for t, s in ((-0.45, -1), (0.35, -1), (0.6, 1), (-0.3, 1)):
            c = rise[1] + (rise[2] - rise[1]) * t if t > 0 else rise[1] + (rise[0] - rise[1]) * -t
            K.mat("white").tube(c + side * s * 0.66, c + side * s * 0.82, 0.05, 14)
            farmparts.cap_joint(K, c + side * s * 0.82, side * s, m="white", bolts=6)
        farmparts.crest_vent(K, V(*crest, 8.9) + V(0.05, 0.25, 0.65))
        pipe_ladder(K, over, V(*dive))
    # two thin lines strapped along the top of the east twin, with a valve at the upper end
    low, mid, high = axes[1][0], axes[1][1], axes[1][2]
    d = unit(high - mid)
    side = unit(np.cross(d, UP))
    n = np.cross(side, d)
    out = 0.79
    for o in (0.0, 0.2):
        top = mid + (high - mid) * 0.86 + n * out + side * o
        K.mat("bareF")
        parts.bent(K, [top, *strapped(low, mid, high, out, o)], 0.035, 1.82 - out, 12, 6)
    for t in (-0.55, 0.0, 0.4, 0.8):  # steel bands round the pipe, each with a strut and clamps for the pair
        c = mid + (high - mid) * t if t >= 0 else mid + (low - mid) * -t
        e = d if t >= 0 else unit(mid - low)
        up = np.cross(unit(np.cross(e, UP)), e)
        parts.clamp_band(K, c, e, up, k=2.8)
        farmparts.strut(K, c + up * 0.725 - side * 0.16, c + up * 0.725 + side * 0.36, up)
        for o in (0.0, 0.2):
            farmparts.pipe_clamp(K, c + up * out + side * o, e, up, k=0.35)
    for o in (0.0, 0.2):  # valve and blind end of both lines
        c = mid + (high - mid) * 0.86 + n * out + side * o
        if o:
            farmparts.cap_joint(K, c, d, k=0.7)
        else:
            K.mat("bareF").tube(c, c + d * 0.4, 0.035, 14)
            farmparts.air_valve(K, c + d * 0.16, d, n, k=1.2, m="blue")
            farmparts.cap_joint(K, c + d * 0.4, d, k=0.7)
    # cross pipe between the twins
    a, b = axes[0][0] + (axes[0][1] - axes[0][0]) * 0.55, axes[1][0] + (axes[1][1] - axes[1][0]) * 0.2
    K.mat("white").tube(a, b, 0.52, 24)
    K.mat("concL")
    for t in (0.42, 0.62):
        weld(K, a + (b - a) * t, b - a, 0.52, 24)
    # branch of the west twin: a sleeve joint, then an elbow round to the south and into the ground
    a, b = V(37.95, 70.75, 2.3), V(36.75, 70.7, 2.55)
    drop = V(35.55, 68.15, 0)
    K.mat("white").pipe(
        [a, b, (35.5, 70.35, 2.65), (35.35, 69.3, 2.65), drop + UP * 2.35, drop + UP * 0.9], 0.5, 28, 0.95
    )
    e = unit(b - a)
    K.lathe(b - e * 0.12, b + e * 0.12, [(0, 0.505), (0, 0.56), (1, 0.56), (1, 0.505)], 28, False)
    K.mat("concL")
    for t in (-0.13, 0.13):
        weld(K, b + e * t, e, 0.5, 28)
    K.mat("dark").tube((35.38, 69.75, 3.1), (35.38, 69.75, 3.17), 0.06, 14)
    sleeve(K, drop, 0.5)
    # third, thinner pipe: out of the ground, low beside the first tank of bank B, then under it
    a, b = V(41.78, 71.75, 2.25), V(40.6, 83.75, 2.25)
    d = unit(b - a)
    foot = V(41.85, 71.2, 0)
    K.mat("white").pipe(
        [foot + UP * 0.9, foot + UP * 2.25, b, (42.6, 84.4, 2.25), (42.6, 84.4, belly)], 0.55, 24, 1.7
    )
    sleeve(K, foot, 0.55)
    flange(K, (42.6, 84.4, 3.45), UP, 0.55, 16, "white")
    # large valve between two bolted joints, worked by a gear box
    parts.butterfly(K, a + d * 1.825, d, k=2.2, bolts=20)
    farmparts.gear_drive(K, a + d * 1.825 + UP * (0.56 * 2.2 + 0.15 * 1.4), d, k=1.4)
    for t in (4.5, 8.0, 11.2):
        farmparts.low_saddle(K, a + d * t, d)


def yard(x, y):
    """Height of the modelled ground between the wall and the tank heads, which rises a little to the wall."""
    return 1.62 - 0.0133 * (0.981 * (y - 53.5) - 0.196 * (x + 6))


def sleeve(K, p, r):
    """Collar where a pipe of radius r goes into the ground: narrow dark gap in a patch of newer concrete."""
    p = p + UP * yard(p[0], p[1])
    K.mat("black").tube(p, p + UP * 0.012, r + 0.075, 28)
    K.mat("concL").lathe(
        p - UP * 0.05,
        p + UP * 0.03,
        [(0, r + 0.27), (1, r + 0.25), (1, r + 0.075), (0.55, r + 0.075)],
        28,
        False,
    )


def return_valves(K):
    """Valve group east of the third return pipe and the one between the heads of the third and fourth tank of
    bank B. Aerial of 5 December, about 0.2 m on the ground; the cables that lay along the wall then are gone
    on 13 December and left out.

    Frames, headers, the two orange valves, the three blue ones, the hairpins and the black post are read
    from it; heights are estimates, and the small tubes only fill the dense part as the picture shows it."""
    g = yard(43.5, 74)
    farmparts.return_station(K, (43.45, 74.88, g), (1.05, 0.2, 0))
    # a tall hairpin at each end, and the three blue valves
    farmparts.hairpin(K, (42.27, 75.93, g), (0.59, -0.13, 0))
    farmparts.hairpin(K, (43.12, 72.1, g), (-0.38, 0.26, 0), span=0.46)
    for x, y in ((42.20, 75.45), (42.71, 73.05), (42.95, 72.45)):
        farmparts.bridge_valve(K, (x, y, g), (0.212, -0.977, 0))
    # line from the strapped pair on the east twin across the third pipe to the frame, and on to the tank
    pair = []
    for o, x, y in ((0.2, 42.957, 73.7), (0.0, 43.0, 73.5)):
        bend, foot = strapped(*EAST_TWIN, 0.79, o)
        q = foot + unit(foot - bend) * (0.16 if o else 0.36)  # down the slope, then clear of the white pipe
        out = V(39.65 + 0.86 - 0.12 * bool(o), q[1], q[2])
        K.mat("bareF").pipe([foot, q, out, (x, y, q[2]), (x, y, 2.25)], 0.035, 14, 2)
        flange(K, foot, foot - bend, 0.035)
        pair.append((out, V(x, y, q[2])))
        if not o:
            hand_valve(K, out + (pair[-1][1] - out) * 0.22, pair[-1][1] - out, 0.035)
    K.mat("steelD")
    for t in (0.4, 0.68, 0.94):  # cross clips that hold the pair together
        (a, b), (c, e) = pair
        p, q = a + (b - a) * t - UP * 0.045, c + (e - c) * t - UP * 0.045
        K.beam(p + (p - q) * 0.3, q + (q - p) * 0.3, 0.04, 0.02)
    K.mat("zinc")  # conduit from the station to a box on a post
    parts.bent(
        K,
        [(44.4, 74.0, g - 0.02), (45.6, 74.9, g + 0.03), (45.6, 75.0, g + 0.03), (45.6, 75.0, g - 0.04)],
        0.02,
        0.05,
        10,
    )
    # pipes on the ground between the heads of the third and fourth tank, round a black valve body
    z = 2.2
    K.mat("bareF").pipe(
        [(54.1, 80.2, z), (54.6, 76.8, z), (54.45, 76.42, z), (53.9, 76.28, z)], 0.12, 18, 1.6
    )
    K.pipe([(53.35, 76.17, z), (52.78, 76.08, z), (52.9, 77.6, z), (52.9, 77.6, 4.2)], 0.085, 16, 1.8)
    e = unit(V(0.98, 0.2, 0))
    c = V(53.66, 76.23, z)
    K.mat("bareF").tube(c + e * 0.26, c + e * 0.42, 0.12, 18)
    K.tube(c - e * 0.42, c - e * 0.26, 0.1, 18)
    parts.control_valve(K, c, e, k=1.12, m="castG", top="dark")
    farmparts.post(K, (53.7, 75.85, 0), g, 3.1, 0.12)  # post with an arm to the north
    farmparts.post(K, (53.55, 77.3, 0), g, 3.1, 0.1)
    a, b = V(53.7, 75.85, 3.05), V(53.55, 77.3, 3.05)
    n = unit(b - a)
    K.mat("black").beam(a + n * 0.06, b - n * 0.05, 0.1)
    steelwork.end_plate(K, a + n * 0.06, n, k=0.55, w=0.16, h=0.2, rows=2)
    steelwork.end_plate(K, b - n * 0.05, -n, k=0.55, w=0.16, h=0.2, rows=2)
    parts.junction_box(K, a - n * 0.062 - UP * 1.2, -n, k=0.6, m="grey", glands=2)
    q = farmparts.gutter(K, a - n * 0.062 - UP * 1.2, -n, 0.6, 2)
    farmparts.lead(K, [q, V(*q[:2], g - 0.02)], 0.012)
    for p, q, r in (  # supports of both pipes
        (V(54.2, 79.5, z), V(0.5, -3.4, 0), 0.12),
        (V(54.5, 77.3, z), V(0.5, -3.4, 0), 0.12),
        (V(52.84, 76.8, z), V(0.12, 1.52, 0), 0.085),
    ):
        farmparts.prop(K, p + V(0.012, 0, 0), q, r, g)
        flange(K, p + unit(q) * 0.3, q, r)
    for t in (0.6, 0.78):  # taps on top of the longer pipe
        p = V(54.1, 80.2, z) + V(0.5, -3.4, 0) * t
        K.mat("bareF").tube(p, p + UP * 0.38, 0.03, 14)
        small_valve(K, p + UP * 0.24, UP, 0.03, "steelD")
        blind(K, p + UP * 0.38, UP, 0.03)


def control_skid(K, x, burner_x, head=None):
    """Valve skid that feeds one gas generator (canopy frame, x = centre of its bay).

    Base, frame, panel and tube bundle: 25 November oblique and the damaged skid standing in the yard on
    7 December; the pipework from an undated aerial close-up taken without the canopy. Places across the skid
    are good to about 0.1 m, heights and what each line carries are guesses. head = centre of the generator's
    head; None leaves out everything that runs to a generator."""
    # the nitrogen line of the generator passes beside the black frame or through it
    farmparts.control_skid(K, (x, 0, GRADE), beside=burner_x - x > 0.2)
    if head is None:
        return
    farmparts.feed_lines(K, (x, 0, GRADE))
    head = V(*head)
    for i in range(5):  # from each cross line a tube rises and bends over to the generator
        v, z = -2.75 - 0.09 * i, GRADE + 0.42 + 0.15 * i
        u, a = x - 0.79 + 0.1025 * i, math.radians(205 - 32 * i)
        end = head + V(0.15 * math.cos(a), 0.15 * math.sin(a), 0.22 - 0.05 * i)
        path = [(u, v, z), (u, v, end[2]), end]
        K.mat("bareF" if i % 2 else "tubing")
        parts.line(K, path, 0.019, 0.12, 10)


def harness(K, x, y, z):
    """Cables from a generator to the tray under its control boxes, side by side (canopy frame; x, y, z =
    manifold axis): one from the igniter, two from the sensor ports on the ring manifold. That there are
    three is a guess."""
    k = y - 0.625
    ports = [(farmparts.unit(V(-1, 0.55, 0.06)), 0.385, farmparts.HEAD + 0.15, 1.57, "sleeveF")]
    ports += [(farmparts.ray(a), 0.34, 1.155, h, "rubber") for a, h in ((2.3, 1.25), (3.9, 1.08))]
    for i, (out, reach, base, h, m) in enumerate(ports):
        q = V(x, y, z + base) + out * reach
        e, u = q + out * 0.06, x - 0.92 + 0.1 * i  # the highest one goes furthest, so that none cross
        w = x - 0.385
        path = [q, e, V(w, e[1], z + h), V(w, k, z + h), V(u, k, z + h), V(u, k, GRADE + 0.12)]
        farmparts.lead(K, path, 0.012, m=m, bend=0.06)
    for h in (0.5, 0.95, 1.4):
        K.mat("zinc").beam((x - 0.98, k - 0.016, GRADE + h), (x - 0.66, k - 0.016, GRADE + h), 0.03, 0.006)


def canopy(K, a, b, roof, bays, first, manifold):
    """Open canopy over a row of gas generators. a, b = north corners of its roof; first = first generator.

    The grating roof is 2.77 m deep; louvre beams carry on to 4.3 m. The generators stand in the open
    south of it on a common gas manifold (manifold = its west and east end)."""
    a, b = V(*a), V(*b)
    L = np.linalg.norm(b - a)
    K.frame((*a, 0), math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])))
    solid, deep, g, bay = 2.77, 4.3, GRADE, L / bays
    # deep-bar grating: solid grey from any side, even 48 degrees down (13 December), but the skids show
    # through from straight above (7 December)
    for i in range(2 * bays):
        farmparts.roof_panel(K, (bay * i / 2 + (bay / 2 - 1.165) / 2, 0, roof))
    K.mat("concL" if bays == 4 else "black")  # joint covers: only the west canopy has pale ones
    K.beam((0, -2.05, roof + 0.05), (L, -2.05, roof + 0.05), 0.1, 0.05)
    for i in range(1, bays):
        w = 0.07 if bays == 4 and i == 2 else 0.14
        K.beam((bay * i, 0, roof + 0.06), (bay * i, -deep, roof + 0.06), w, 0.07)
    K.mat("black")
    for v in (-0.04, -solid, -deep):
        K.beam((0, v, roof - 0.19), (L, v, roof - 0.19), 0.14, 0.2)
    for i in range(4):  # louvre blades
        v = -solid - 0.32 - 0.31 * i
        K.beam((0, v, roof - 0.1), (L, v, roof - 0.1), 0.13, 0.06)
    for i in range(bays + 1):
        farmparts.canopy_bent(K, (min(max(bay * i, 0.12), L - 0.12), 0, g), h=roof - g)
    for x in (0.12, L - 0.12):  # rails at both ends
        for z in (1.1, 2.1):
            K.mat("black").beam((x, -0.21, g + z), (x, -solid + 0.11, g + z), 0.07)
            for v, s in ((-0.21, -1), (-solid + 0.11, 1)):
                steelwork.end_plate(K, (x, v, g + z), (0, s, 0), k=0.5, w=0.16, h=0.2, rows=2)
    steelwork.cable_tray(K, (L / 2, 0.16, roof - 0.42), length=round(L - 0.4, 1), w=0.25)
    for i in range(bays + 1):
        x = min(max(bay * i, 0.3), L - 0.3)
        K.mat("zinc").beam((x, 0.0, roof - 0.44), (x, 0.3, roof - 0.44), 0.041, 0.041)
    y, z = -3.85, 2.15  # the manifold: 25 November oblique and 7 December from above
    w, e = manifold
    K.mat("pipeB").tube((w, y, z), (e, y, z), 0.37, 16)
    blind(K, (w, y, z), (-1, 0, 0), 0.37)
    blind(K, (e, y, z), (1, 0, 0), 0.37)
    pitch = L / bays
    for i in range(bays):
        x = first + pitch * i
        control_skid(K, bay * (i + 0.5), x, (x, y, z + farmparts.HEAD))
        farmparts.generator(K, (x, y, z))
        harness(K, x, y, z)
        farmparts.low_saddle(K, (x, y, z), R=0.37, h=z - g)
        K.mat("pipeB")
        for s in (-0.42, 0.42):
            weld(K, (x + s, y, z), (1, 0, 0), 0.37)
        if i:
            farmparts.pipe_label(K, (x - pitch * 0.77, y, z), (1, 0, 0), (0, -1, 0.4), k=3.7, w=0.15)
            c = V(x - pitch * 0.3, y, z)  # tap with a valve and a gauge
            K.mat("castG").tube(c + UP * 0.36, c + UP * 0.42, 0.03, 12)
            K.mat("tubing").tube(c + UP * 0.42, c + UP * 0.56, 0.014, 10)
            farmparts.needle_valve(K, c + UP * 0.48, UP, (0, -1, 0), k=0.8)
            parts.small_gauge(K, c + UP * 0.55, UP, (0.2, -1, 0.2), 0.06)
            flange(K, (x - pitch * 0.59, y, z), (1, 0, 0), 0.37, 20)
    K.frame()


def canopies(K):
    """Gas generators that push the water out.

    The middle set (two generators, about (42.7, 109.5) to (47.4, 110.4)) failed in a test on 5 December
    2026: by 7 December its generators and manifold were gone and its canopy was being taken away, so only
    the two control skids are left here."""
    canopy(K, (28.9, 106.45), (38.19, 108.28), 4.9, 4, 1.5, (0.6, 9.1))
    canopy(K, (56.83, 112.38), (63.73, 113.77), 4.75, 3, 0.98, (-0.8, 6.4))
    # gas pipe from the west manifold to the vent skid: it leaves between the first generator and the boxes of
    # the second, passes the receiver and widens before the skid
    a, b = V(28.9, 106.45, 0), V(38.19, 108.28, 0)
    e = unit(b - a)
    n = V(-e[1], e[0], 0)

    def P(x, y, z):
        return a + e * x + n * y + UP * z

    r = 0.24
    K.mat("pipeB").lathe(
        P(2.37, -4.18, 2.15), P(2.37, -4.32, 2.15), [(0, 0.33), (0.5, 0.27), (1, r)], 28, False
    )
    way = [P(2.37, -4.2, 2.15), P(2.37, -5.7, 2.15), V(30.97, 101.05, 2.33), V(30.985, 100.27, RUN_Z)]
    K.pipe(way, r, 24)
    # shut-off valve with an air drive; its air tube and cable come out of the ground on a post beside it
    c, k = P(2.37, -4.72, 2.15), r / 0.25
    parts.butterfly(K, c, n, k=k, bolts=12)
    top = c + UP * (0.56 * k + 0.27 * 1.1)
    farmparts.cap_drive(K, top, n, k=1.1, m="red")
    o = -e  # side of the drive's air port
    q = c + o * 0.72
    farmparts.post(K, (q[0], q[1], 0), GRADE, 3.1, 0.07)
    port = top + o * 0.165 * 1.1 - UP * 0.011
    K.mat("tubing")
    line = [
        port,
        port + o * 0.08,
        V(q[0], q[1], port[2]) + e * 0.052,
        V(q[0], q[1], GRADE - 0.02) + e * 0.052,
    ]
    parts.bent(K, line, 0.008, 0.05, 6, 3)
    for z in (1.75, 2.35, 2.9):
        farmparts.clip(K, V(q[0], q[1], z) + e * 0.052, UP, 0.008, V(q[0], q[1], z) + e * 0.034)
    box = V(q[0], q[1], 2.72) + n * 0.036
    parts.junction_box(K, box, n, k=0.5, m="grey", glands=2)
    port = top - o * 0.085 * 1.1 + UP * 0.165 * 1.1
    loop = [port, port + UP * 0.16, V(*(port + o * 0.5)[:2], port[2] + 0.18), box + n * 0.05 + UP * 0.3]
    farmparts.lead(K, [*loop, box + n * 0.05 + UP * 0.12], 0.009, bend=0.08)
    port = farmparts.gutter(K, box, n, 0.5, 2)
    farmparts.lead(K, [port, V(*port[:2], GRADE - 0.02)], 0.009)
    d = unit(way[2] - way[1])
    farmparts.prop(K, way[1] + d * 0.98, d, r, GRADE)
    farmparts.gauge_tap(K, way[1] + d * 0.8 + V(-d[1], d[0], 0) * -r, V(-d[1], d[0], 0) * -1)
    p, q = V(30.985, 100.29, RUN_Z), V(30.99, 100.0, RUN_Z)
    K.mat("pipeB").lathe(
        p, q, [(0, r), (0.1, r + 0.002), (0.4, 0.27), (0.65, 0.325), (0.9, 0.358), (1, 0.36)], 28
    )
    K.tube(q - (q - p) * 0.05, (30.99, 98.9, RUN_Z), 0.36, 28)
    K.frame((42.66, 109.45, 0), 11)
    control_skid(K, 1.2, 1.2)
    control_skid(K, 3.6, 3.6)
    K.frame()


def gas_feed(K):
    """Between the main rack and the gas container: valve stand with a cabinet, the upright line at the rack's
    corner, the line on the ground and the one along the container.

    Feet, posts, rails, cabinet and pipe ends are triangulated from 30 November and 7 December (about 0.15 m).
    How the lines join each other and the headers at the far end is a guess."""
    at, d = on_rack, RACK_D
    v = 4.4
    for u in (35.59, 37.3):
        farmparts.post(K, at(u, v, 0), GRADE, 3.92, 0.13)
        for s in (-0.42 if u < 36 else -0.62, 0.42):  # the longer one lets the line on the ground pass
            farmparts.foot(K, at(u, v + s, GRADE), k=0.6, m="black")
            K.mat("black").beam(at(u, v + s, GRADE + 0.05), at(u, v + 0.1 * s, 2.3), 0.07)
    for z in (3.82, 3.38, 2.93, 2.38):
        K.mat("black").beam(at(35.65, v, z), at(37.24, v, z), 0.09)
        for u, s in ((35.655, 1), (37.235, -1)):
            steelwork.end_plate(K, at(u, v, z), d * s, k=0.55, w=0.16, h=0.2, rows=2)
    lines = ((0.24, 3.5, 3.425, "red"), (-0.13, 3.62, 3.425, "steelD"), (0.24, 3.05, 2.975, "blue"))
    for i, (dv, z, low, m) in enumerate(lines):  # lines on the stand, with valves
        K.mat("bareF").tube(at(35.4, v + dv, z), at(37.6, v + dv, z), 0.035, 14)
        blind(K, at(37.6, v + dv, z), d, 0.035)
        blind(K, at(35.4, v + dv, z), -d, 0.035)
        for u in (36.1, 36.95):
            small_valve(K, at(u + 0.12 * i, v + dv, z), d, 0.045, m)
        for u in (35.75, 36.5, 37.15):  # clamp on a short arm
            K.mat("black").beam(at(u, v - 0.18, low + 0.015), at(u, v + 0.32, low + 0.015), 0.05, 0.03)
            K.cbox(at(u, v + dv, (low + z - 0.043) / 2), (0.05, 0.05, z - 0.04 - low))
            farmparts.pipe_clamp(K, at(u, v + dv, z), d, k=0.35)
    look = {"w": 0.62, "d": 0.3, "h": 0.9, "up": 0.85, "m": "tan"}
    farmparts.post_cabinet(K, at(36.05, v - 0.55, GRADE), d, **look)
    # upright line at the corner of the rack; its foot joins the line on the ground
    K.mat("bareF").pipe(
        [at(35.7, 4.3, 4.3), at(35.1, 3.9, 4.3), at(35.1, 3.9, 1.75), at(35.95, 4.11, 1.75)], 0.055, 14, 2.5
    )
    flange(K, at(35.1, 3.9, 2.2), UP, 0.055, 8)
    blind(K, at(35.7, 4.3, 4.3), d, 0.055)
    farmparts.prop(K, at(35.6, 4.02, 1.75), d, 0.055, GRADE)
    flange(K, at(35.95, 4.11, 1.75), d, 0.055, 8)
    # line at half height along the container, from the drop of the thin rack line to its east end
    K.mat("bareF").pipe(
        [at(35.34, 4.15, 4.5), at(35.34, 4.15, 4.35), at(35.58, 4.67, 4.35), at(46.6, 4.8, 4.35)],
        0.045,
        14,
        2,
    )
    blind(K, at(46.6, 4.8, 4.35), d, 0.045)
    for u in (37.6, 40.3, 43.1, 45.9):
        q = 4.67 + 0.0118 * (u - 35.58)
        farmparts.strut(K, at(u, q - 0.12, 4.275), at(u, 5.4, 4.275), UP)
        farmparts.pipe_clamp(K, at(u, q, 4.35), d, k=0.45)
        o = 0.9 if u < 45 else -0.9  # the last one lies before the line's end
        flange(K, at(u + o, q + 0.0118 * o, 4.35), d, 0.045)
    # three pale hoses from the corner of the container to the stand
    for u, m in ((35.16, "jacketF"), (35.3, "braidF"), (35.45, "jacketF")):
        path = [at(u, 5.35, 4.05), at(u, 5.0, 4.15), at(u, 4.75, 4.1), at(u + 0.04, 4.5, 3.7)]
        path += [at(u - 0.03, 4.62, 2.6), at(u + 0.03, 4.62, 1.9), at(u + 0.03, 4.62, GRADE)]
        farmparts.hose(K, path, 0.026, 0.4, m)


def gas_container(K):
    """Stack of three tube frames, four gas tubes each, on two concrete piers east of the main rack.

    Seen from above in the flyover of 7 December (place, four tubes across, cross frames) and from the
    north-east in a ground photo (piers, layers, headers on the east end, empty west bay, cabinet). The south
    manifold and the pipe along the ground are from the flyover; how they join the headers is a guess."""
    a, L, B = 0.2, 11.8, 2.44  # west end, east end, width
    base, step = 0.98, 0.79  # underside above the ground, height of a layer
    K.frame((61.05, 120.32, GRADE), 12)
    # piers, with anchor plates and the braces beside the west one
    for x0, x1 in ((a + 0.1, a + 1.1), (L - 0.6, L - 0.08)):
        K.mat("concL")
        parts.rbox(K, ((x0 + x1) / 2, B / 2, base / 2 - 0.08), (x1 - x0, B + 0.22, base + 0.08), 0.03)
        for y in (0.35, 0.95, 1.55, 2.15):
            s, x = (1, x1) if x0 > 6 else (-1, x0)
            K.mat("steelD")
            parts.rbox(K, (x + s * 0.012, y, 0.5), (0.024, 0.16, 0.5), 0.003)
            for z in (0.32, 0.68):
                parts.nut(K, (x + s * 0.024, y, z), (s, 0, 0), 0.036, 0.8)
    for y in (0.2, B - 0.2):
        for d in (0.0, 0.35):
            K.mat("white").beam((a + 1.95 + d, y, 0), (a + 1.2 + d, y, base), 0.07)
            farmparts.foot(K, (a + 1.95 + d, y, 0), k=0.55, m="white")
    for k in range(3):
        farmparts.tube_module(K, (a, 0, base + step * k), bay=False)
    c = V(6.95, B - 0.02, base + 1.5 * step)
    K.mat("zinc").beam(c - V(0, 0.3, 0), c + V(0, 0.004, 0), 0.05)  # arm that carries the sign
    for m, dx, dz in (("blue", 1, 0), ("red", 0, 1), ("white", -1, 0), ("yellow", 0, -1)):
        q = c + V(dx * 0.085, 0, dz * 0.085)
        K.mat(m).beam(q - V(0.06, 0, 0.06), q + V(0.06, 0, 0.06), 0.012, 0.12, up=(1, 0, -1))
    # riser at the south-east corner, down to a loop on the ground around the pier
    x, top = L + 0.2, base + 2 * step + 0.39
    K.mat("bareF").pipe([(x, -0.5, top + 0.12), (x, -0.5, 0.2), (x + 0.1, B + 0.2, 0.2)], 0.055, 16, 2)
    blind(K, (x, -0.5, top + 0.12), UP, 0.055, 8)
    K.mat("bareF").pipe(
        [(x, -0.5, 0.76), (x + 0.75, -0.5, 0.76), (x + 0.75, B + 0.2, 0.2), (x + 0.1, B + 0.2, 0.2)],
        0.055,
        16,
        2,
    )
    blind(K, (x + 0.1, B + 0.3, 0.2), (0, 1, 0), 0.055, 8)
    for z in (0.52, base + 0.75, base + 1.55):
        flange(K, (x, -0.5, z), UP, 0.055)
    for y in (0.3, 2.1):
        farmparts.prop(K, (x + 0.03 + 0.027 * (y + 0.5), y, 0.2), (0.1, 2.8, 0), 0.055, 0)
    # upright post at the north-east corner
    K.mat("steelD").tube((L, B + 0.66, 0), (L, B + 0.66, 3.35), 0.13, 20)
    K.tube((L, B + 0.66, 0), (L, B + 0.66, 0.04), 0.24, 20)
    K.tube((L, B + 0.66, 3.34), (L, B + 0.66, 3.37), 0.15, 20)
    # black cabinet on the north side
    x0, x1, y = 8.1, 9.95, B + 0.28
    look = {"w": 1.85, "d": 0.28, "h": 1.25, "up": 0.55, "m": "black", "posts": 3}
    farmparts.post_cabinet(K, ((x0 + x1) / 2, y + 0.14, 0), (-1, 0, 0), **look)
    # valve panel in front of the east end, 3.4 m long: two boards after a ground photo, on a bench of posts
    a, b, y0, y1, h = 8.75, 12.1, -0.95, -0.25, 2.0
    for x in (a, (a + b) / 2, b):
        for y in (y0, y1):
            farmparts.post(K, (x, y, 0), 0, h if y == y1 else 1.15, 0.08)
        for z in (1.12, 0.4):
            K.mat("black").beam((x, y0, z), (x, y1, z), 0.07)
    for y, z in ((y0, 1.12), (y1, h - 0.04), (y0, 0.4)):
        K.mat("black").beam((a, y, z), (b, y, z), 0.07)
        for x in ((a + b) / 2 - 0.04, (a + b) / 2 + 0.04):
            s = 1 if x > 10.42 else -1
            steelwork.end_plate(K, (x, y, z), (s, 0, 0), k=0.45, w=0.16, h=0.2, rows=2)
    for x in (a + 0.84, b - 0.9):
        farmparts.gas_panel(K, (x, y1 - 0.09, 0.76), leg=0.76)
        K.mat("tubing")
        parts.line(
            K, [(x - 0.5, y1 - 0.145, 0.54), (x - 0.5, -0.6, 0.54), (x - 0.5, -0.6, 0.95)], 0.012, 0.05
        )
    # supply pipe along the ground, from the upright line at the main rack to the panel
    z = 0.35
    K.mat("bareF").pipe(
        [(1.35, -1.25, z), (12.7, -1.25, z), (12.7, -0.75, z), (12.7, -0.6, 0.95), (12.05, -0.4, 0.95)],
        0.057,
        12,
        1.6,
    )
    blind(K, (1.35, -1.25, z), (-1, 0, 0), 0.057, 8)
    flange(K, (12.2, -0.45, 0.95), (1, 0.25, 0), 0.057)
    for x in (4.2, 7.0, 9.8, 12.2):
        farmparts.prop(K, (x, -1.25, z), (1, 0, 0), 0.057, 0)
    for x in (2.6, 5.6, 8.4, 11.2):
        flange(K, (x, -1.25, z), (1, 0, 0), 0.057)
    K.frame()


GAS_YAW = 10.3  # both stacks of the west gas store
GAS_FRONT = (15.0, 108.89, 0), 10.0  # start and yaw of the pipe rack along their south side
GAS_BASE, GAS_STEP, GAS_L, GAS_B = 3.45, 0.79, 11.47, 2.44  # underside, layer height, length, width


def stack_riser(x, y, layers, v):
    """x, y and top of the riser of a tube stack that stands v north of its south-east corner."""
    a, b = math.radians(GAS_YAW), GAS_L / 2 + 0.09
    c = v - GAS_B / 2
    top = GAS_BASE + GAS_STEP * layers - 0.23
    return x + b * math.cos(a) - c * math.sin(a), y + b * math.sin(a) + c * math.cos(a), top


def tube_stack(K, x, y, layers, open_top=False):
    """Stack of tube frames, four gas tubes each, on two concrete piers; x, y = its middle.

    Corners, layers and cross frames measured in the aerials of 7 and 13 December 2026, the recessed end
    plates and the brown strips from one of 25 November. The fittings in the open east bay are simplified."""
    K.frame((x, y, GAS_BASE), GAS_YAW)
    T = np.eye(4)
    T[:3, 3] = -GAS_L / 2, -GAS_B / 2, 0
    K.T = K.T @ T
    length, B = GAS_L, GAS_B
    for x0 in (0.15, length - 0.75):
        K.mat("concL")
        parts.rbox(K, (x0 + 0.3, B / 2, -1.12), (0.6, B + 0.1, 2.2), 0.03)
        for v in (0.15, B - 0.15):
            K.mat("steelD")
            parts.rbox(K, (x0 + 0.3, v, -0.016), (0.52, 0.22, 0.03), 0.004)
            for i in (-0.2, 0.2):
                parts.nut(K, (x0 + 0.3 + i, v + (0.075 if v > 1 else -0.075), -0.001), UP, 0.034, 1.2)
    for k in range(layers):
        farmparts.tube_module(K, (0, 0, GAS_STEP * k))
    top, x, low = GAS_STEP * layers - 0.03, length + 0.09, -GAS_BASE + 1.5
    for v, r in ((0.0, 0.05), (0.42, 0.05)):  # risers, clamped to the frames
        K.mat("bareF").tube((x, v, low), (x, v, top - 0.2), r, 16)
        if not open_top:  # else the hoops from the main rack end on them
            blind(K, (x, v, top - 0.2), UP, r)
        for k in range(layers):
            z = GAS_STEP * k
            K.mat("castG").tube(
                (x, v - (0.09 if v == 0 else 0), z + 0.39 - (0.42 if v == 0 else 0)),
                (x, v, z + 0.39 - (0.42 if v == 0 else 0)),
                0.042,
                14,
            )
            flange(K, (x, v, z + 0.62), UP, r)
            farmparts.pipe_clamp(K, (x, v, z + 0.07), UP, (1, 0, 0), k=r / 0.1)
        for z in (low + 0.5, -0.5):
            flange(K, (x, v, z), UP, r)
        K.mat("concL").tube((x, v, low - 0.06), (x, v, low + 0.03), 0.13, 20)
    K.mat("white").beam((length - 1.0, B / 2, top - 0.04), (length - 0.1, B / 2, top - 0.04), 0.09, 0.08)
    K.frame()


def tubing_panel(K, a, b, z0, z1, reds=()):
    """Upright black frame with gas panels; a, b = its ends seen from the west, reds = places of the red
    actuators, as fractions of its length. Frame measured, the panels follow a ground photo of another one."""
    a, b = V(*a, 0), V(*b, 0)
    d, length = unit(b - a), np.linalg.norm(b - a)
    out = V(d[1], -d[0], 0)

    def P(s, z, o=0.0):
        return a + d * s + out * o + UP * z

    for s in (0, length):
        farmparts.post(K, P(s, 0), ground(*P(s, 0)[:2]), z1, 0.09)
    for z in (z0, z1):
        K.mat("black").beam(P(0, z), P(length, z), 0.09)
        for s, e in ((0.045, d), (length - 0.045, -d)):
            steelwork.end_plate(K, P(s, z), e, k=0.55, w=0.16, h=0.2, rows=2)
    n = max(1, round(length / 1.4))  # boards after a ground photo, side by side
    k = 1.15 if n == 1 else 0.93
    for i in range(n):
        s = length * (i + 0.5) / n
        leg = z0 + 0.3 - ground(*P(s, 0)[:2])
        farmparts.gas_panel(K, P(s, z0 + 0.3, 0.08), d, k=k, leg=leg / k)
    if reds:  # line along the foot of the boards with two red valves
        K.mat("bareF").tube(P(-0.12, z0 - 0.2, 0.2), P(length + 0.12, z0 - 0.2, 0.2), 0.035, 14)
        blind(K, P(-0.12, z0 - 0.2, 0.2), -d, 0.035)
        blind(K, P(length + 0.12, z0 - 0.2, 0.2), d, 0.035)
        for s in (0, length):
            K.mat("black").beam(P(s, z0 - 0.265, 0), P(s, z0 - 0.265, 0.28), 0.06, 0.05)
            farmparts.pipe_clamp(K, P(s, z0 - 0.2, 0.2), d, k=0.35)
    for f in reds:
        parts.control_valve(K, P(length * min(f, 0.84), z0 - 0.2, 0.2), d, k=0.35, top="red")


def west_manifold(K):
    """West side of the gas store: two tubing panels, the low valve line in front of them, and the dark drum
    with its pale pipe. Places from four aerials; the drum fits all four, the valves are laid out freely."""
    tubing_panel(K, (12.89, 115.23), (13.32, 113.3), 2.45, 3.85)
    tubing_panel(K, (13.44, 110.98), (13.80, 108.32), 2.75, 4.15, (0.42, 0.93))
    a, b = V(12.6, 115.6, 0), V(13.33, 107.95, 0)
    d, length = unit(b - a), np.linalg.norm(b - a)
    out = V(d[1], -d[0], 0)
    z = 1.95

    def P(s, h, o=0.0):
        return a + d * s + out * o + UP * h

    for s in np.linspace(0.1, length - 0.1, 7):
        g = ground(*P(s, 0)[:2])
        for o in (-0.2, 0.2):
            farmparts.post(K, P(s, 0, o), g, z - 0.12, 0.07)
        K.mat("black").beam(P(s, z - 0.12, -0.26), P(s, z - 0.12, 0.26), 0.07)
        K.beam(P(s, g + 0.08, -0.2), P(s, g + 0.08, 0.2), 0.05)
        for o, h, r in ((-0.165, z, 0.045), (0.1, z - 0.02, 0.055)):
            farmparts.pipe_clamp(K, P(s, h, o), d, k=r / 0.1)
            K.mat("black").cbox(P(s, (z - 0.085 + h - 1.2 * r) / 2, o), (0.06, 0.06, h - 1.2 * r - z + 0.09))
    for o in (-0.2, 0.2):
        K.mat("black").beam(P(0, z - 0.2, o), P(length, z - 0.2, o), 0.05, 0.08)
    for o, h, r in ((-0.165, z, 0.045), (0.1, z - 0.02, 0.055)):
        K.mat("bareF").tube(P(0, h, o), P(length, h, o), r, 18)
        blind(K, P(length, h, o), d, r, 6)
        blind(K, P(0, h, o), -d, r, 6)
    for i in range(14):
        s = 0.45 + i * (length - 0.9) / 13
        small_valve(K, P(s, z, -0.165), d, 0.045, ("steelD", "black", "steelD", "blue")[i % 4])
        if i % 2:
            hand_valve(K, P(s, z - 0.02, 0.1), d, 0.055, "steelD")
        else:
            flange(K, P(s, z - 0.02, 0.1), d, 0.055, 6)
    for s in (1.6, 4.2, 6.4):  # bright filter bodies on the west rail
        farmparts.filter_pot(K, P(s, z + 0.2, 0.1), d)
    c = V(11.78, 112.28, 0)
    g = ground(*c[:2])
    farmparts.vent_drum(K, c + UP * g, h=round(2.66 - 0.02 - g, 2))
    K.mat("bareF").pipe(
        [
            (14.3, 112.95, GRADE - 0.02),
            (14.3, 112.95, 2.98),
            (13.15, 112.5, 2.96),
            (11.95, 112.16, 2.86),
            (11.86, 112.14, 2.6),
        ],
        0.065,
        16,
        2,
    )
    flange(K, (11.86, 112.14, 2.7), UP, 0.065, 6)
    farmparts.ground_collar(K, (14.3, 112.95, GRADE), k=0.65)
    parts.gate_valve(K, (14.3, 112.95, 2.2), UP, (0, -1, 0), k=0.65, wheel="red")


def gas_link(K):
    """Pipes between the west end of the main rack and the corner of the gas store. The two upper pipes and
    the hoops they end in are from the aerials of 7 and 13 December 2026; how the lower lines join is
    a guess."""
    at, d = on_rack, RACK_D
    end = -2.72
    lagged_pipe(K, 2.3, 6.42, end, -0.5, ((-1.15, -0.5),), (-1.9,), 0.18, 0.13)
    K.mat("bareF").tube(at(end, 1.87, 6.4), at(-0.6, 1.87, 6.4), 0.084, 14)
    # hoops from the two pipes over to the risers of the southern stack
    for v, r, q, z in ((2.3, 0.075, 0.42, 7.72), (1.87, 0.06, 0.0, 7.55)):
        blind(K, at(end, v, 6.41), -d, 0.13 if q else 0.084, 8)
        foot = at(end + 0.3, v, 6.4)
        x, y, top = stack_riser(19.95, 111.31, 5, q)
        K.mat("bareF").pipe([foot, (foot[0], foot[1], z), (x, y, z), (x, y, top + 0.08)], r, 14, 4)
        flange(K, foot + UP * 0.34, UP, r, 6)
        K.mat("bareF").lathe((x, y, top), (x, y, top + 0.09), [(0, 0.05), (0.2, 0.05), (0.9, r), (1, r)], 16)
        flange(K, (x, y, top - 0.06), UP, 0.05)
    for v in (1.87, 2.3):
        flange(K, at(-0.75, v, 6.41), d, 0.13 if v == 2.3 else 0.084, 8)
    # lines of the lower level, straight on and round a black post to the riser at the front rack's end; each
    # one drops to its own height before it turns north
    m = GAS_RISER
    u, v = float((m - RACK_W) @ d), float((m - RACK_W) @ RACK_N)
    w = u + 0.4
    K.mat("bareF").pipe(
        [
            at(-0.6, 1.04, 6.4),
            at(-0.85, 1.04, 6.4),
            at(-0.85, 1.04, 5.15),
            at(w, 1.04, 5.15),
            at(w, v, 5.15),
            at(u, v, 5.15),
        ],
        0.084,
        14,
        2.2,
    )
    flange(K, at(-0.85, 1.04, 5.75), UP, 0.084, 8)
    flange(K, at(-1.25, 1.04, 5.15), d, 0.084, 8)
    for y, r, h in ((2.15, 0.04, 4.81), (1.66, 0.04, 4.28), (1.4, 0.018, 3.86)):
        z = 4.81
        way = [at(-0.68, y, z), at(w, y, z), *([at(w, y, h)] if h < z else []), at(w, v, h), at(u, v, h)]
        K.mat("bareF").pipe(way, r, 12, 3)
        if r > 0.03:
            flange(K, at(w - 0.21, v, h), d, r)
    for z in (4.5, 3.05):
        flange(K, m + UP * z, UP, 0.075, 6)
    # the three thin lines of the front rack go on under the main rack and up to its lower level
    o, yaw = V(*GAS_FRONT[0]), math.radians(GAS_FRONT[1])
    p, n = V(math.cos(yaw), math.sin(yaw), 0), V(-math.sin(yaw), math.cos(yaw), 0)
    for i, (y0, y1, r) in enumerate(((0.02, 1.66, 0.022), (0.14, 2.15, 0.03), (0.225, 1.4, 0.022))):
        a, b = o + p * 11.8 + n * y0 + UP * 4.1, o + p * (14.5 + 0.14 * i) + n * y0 + UP * 4.1
        w = float((b - RACK_W) @ d)
        K.mat("bareF").pipe([a, b, b + UP * 0.9, at(w, y1, 5.0), at(w, y1, 4.83)], r, 12, 3)


def gas_front(K):
    """Pipe rack along the south side of the west gas store, with its white boxes, and the valve stand and
    grey bottle at its west end. From the aerials of 7 December 2026: posts, pipes and boxes to about 0.2 m,
    the tubing of the stand is laid out freely. An unclear brown object near the east end is left out."""
    K.frame(*GAS_FRONT)
    low, main = (1.22, 2.34), (4.37, 6.3, 8.02, 9.85, 10.5)
    for u in (*low, *main):
        farmparts.post(K, (u, 0, 0), GRADE, 2.75 if u in low else 4.05, 0.14)
    for u in main:
        for z in (4.02, 3.53, 3.2):
            K.mat("black").beam((u, 0.07, z), (u, 0.42, z), 0.08, 0.07)
            steelwork.end_plate(K, (u, 0.07, z), (0, 1, 0), k=0.5, w=0.16, h=0.2, rows=2)
        K.mat("black").beam((u, 0.4, 3.16), (u, 0.4, 4.05), 0.08)
        K.beam((u, 0.05, GRADE + 0.5), (u, 0.55, GRADE + 0.03), 0.07)
        farmparts.foot(K, (u, 0.55, GRADE), k=0.55, m="black")
    # the two larger pipes: bare lengths between black lagging
    for z, bare in (
        (3.7, ((4.66, 5.88), (6.42, 6.95), (8.2, 9.55))),
        (3.37, ((4.6, 5.8), (6.42, 7.6), (8.15, 10.2))),
    ):
        K.mat("bareF").tube((3.3, 0.18, z), (10.8, 0.18, z), 0.1, 20)
        # west end: narrower, down beside the valve bench and into the ground, with a hand valve
        u = 2.62 if z > 3.5 else 2.95
        K.lathe((3.31, 0.18, z), (3.17, 0.18, z), [(0, 0.1), (0.2, 0.1), (0.8, 0.052), (1, 0.05)], 20)
        K.pipe([(3.18, 0.18, z), (u, 0.18, z), (u, 0.18, GRADE - 0.03)], 0.05, 16)
        farmparts.hub_joint(K, (u, 0.18, 2.9), UP)
        farmparts.hub_valve(K, (u, 0.18, 2.2), UP, (0, 1, 0), m="red" if z > 3.5 else "yellow")
        farmparts.ground_collar(K, (u, 0.18, GRADE), k=0.5)
        K.mat("black").beam((u, 0, 2.6), (u, 0.125, 2.6), 0.05)
        farmparts.pipe_clamp(K, (u, 0.18, 2.6), UP, (0, 1, 0), k=0.5)
        # shut-off valve in a bare length, a gauge and a drain
        v = 8.72 if z > 3.5 else 9.42
        parts.gate_valve(K, (v, 0.18, z), (1, 0, 0), (0, -1, 0), k=0.95, wheel="red")
        farmparts.gauge_tap(K, (5.2 if z > 3.5 else 5.55, 0.08, z), (0, -1, 0))
        farmparts.tap(K, (7.3 if z < 3.5 else 9.35, 0.18, z - 0.1), (0, 0, -1), (0, -1, 0))
        edges = [3.45, *(e for p in bare for e in p), 10.6]
        for a, b in zip(edges[::2], edges[1::2]):
            farmparts.lagging(K, (a, 0.18, z), (b, 0.18, z), 0.1, 0.128, 0.4)
        for a, b in bare:
            K.mat("bareF")
            for t in (0.3, 0.7):
                weld(K, (a + (b - a) * t, 0.18, z), (1, 0, 0), 0.1)
        for u in main:
            farmparts.pipe_clamp(K, (u, 0.18, z), (1, 0, 0), k=1.28)
    # the lower one joins a riser at its east end, which starts as a pale pipe near the ground and takes the
    # lines of the main rack higher up
    way = [(9.3, -0.14, GRADE - 0.03), (9.3, -0.14, 2.2), (10.72, -0.14, 2.2), (10.72, -0.14, 5.3)]
    K.mat("bareF").pipe(way, 0.075, 16, 1.8)
    farmparts.ground_collar(K, (9.3, -0.14, GRADE), k=0.75)
    flange(K, (9.62, -0.14, 2.2), (1, 0, 0), 0.075, 6)
    blind(K, (10.72, -0.14, 5.3), UP, 0.075, 6)
    K.mat("bareF").tube((10.72, -0.14, 3.37), (10.72, 0.12, 3.37), 0.06, 16)
    blind(K, (10.8, 0.18, 3.37), (1, 0, 0), 0.1, 8)
    K.mat("bareF").tube((10.72, -0.14, 3.7), (10.72, 0.12, 3.7), 0.06, 16)
    blind(K, (10.82, 0.18, 3.7), (1, 0, 0), 0.1, 8)
    flange(K, (10.72, -0.14, 2.75), UP, 0.075, 6)
    for u in main[3:]:
        K.mat("black").beam((u, -0.12, 2.09), (u, 0, 2.09), 0.08, 0.06)
    # three thin lines on top, with small valves; at the west end they turn down
    for i, (v, r) in enumerate(((0.02, 0.022), (0.14, 0.03), (0.225, 0.022))):
        w = 1.0 + 0.25 * i
        o = 0.66 + 0.17 * i
        K.mat("bareF").pipe([(o, 0.12, GRADE - 0.02), (o, 0.12, 3.55), (w, v, 4.1), (11.9, v, 4.1)], r, 12, 3)
        small_valve(K, (o, 0.12, 2.25), UP, r + 0.01, "steelD")
        farmparts.ground_collar(K, (o, 0.12, GRADE), k=r / 0.1)
        for z in (1.9, 2.55):
            farmparts.pipe_clamp(K, (o, 0.12, z), UP, (0, 1, 0), k=r / 0.1)
        for u in ((4.0, 6.75), (3.3, 5.1, 7.05), (5.9, 8.6))[i]:
            small_valve(K, (u, v, 4.1), (1, 0, 0), r + 0.01, "steelD")
        for u in main:
            farmparts.pipe_clamp(K, (u, v, 4.1), (1, 0, 0), k=r / 0.1)
    for z in (1.9, 2.55):  # rails behind the feet of the three thin lines, on the first low post
        farmparts.strut(K, (0.56, 0.085, z), (1.28, 0.085, z), (0, 1, 0))
    # boxes on single posts in front of the rack
    for u in (6.9, 7.8, 8.85):
        farmparts.post_cabinet(K, (u, -0.35, GRADE), up=0.96)
    farmparts.post_cabinet(K, (5.75, -0.29, GRADE), w=0.6, d=0.26, h=0.75, up=0.9, m="grey", posts=2)
    farmparts.valve_bench(K, (0, -0.15, GRADE))
    K.mat("black").beam((1.22, 0, 2.6), (3.06, 0, 2.6), 0.08)  # rail on the low posts
    for u, v in ((2.75, -0.82), (2.98, -0.8)):  # two thin uprights with a hooked end
        hook = [(u, v, GRADE - 0.02), (u, v, 4.45), (u + 0.2, v, 4.45), (u + 0.2, v, 4.35)]
        K.mat("bareF").pipe(hook, 0.02, 12, 3)
        K.mat("zinc").tube((u + 0.2, v, 4.3), (u + 0.2, v, 4.36), 0.032, 12)
        farmparts.ground_collar(K, (u, v, GRADE), k=0.22)
        small_valve(K, (u, v, 3.2), UP, 0.026, "steelD")
        K.mat("black").beam((u, v + 0.024, 2.6), (u, -0.04, 2.6), 0.04)
        farmparts.pipe_clamp(K, (u, v, 2.6), UP, (0, 1, 0), k=0.22)
    K.frame()
    tankparts.tk_receiver(K, (14.7, 108.62, GRADE), k=1.0)
    for k in range(10):  # bollards along the north side
        x, y = 24.25 - 1.1444 * k, 117.87 - 0.2 * k
        g = ground(x, y)
        K.mat("white").tube((x, y, g), (x, y, g + 1.05), 0.08, 14)
    for k in range(5):  # and from the south-west corner along the south end, with dark caps
        x, y = 9.7 + 1.17 * k, 106.15 + 0.17 * k
        g = ground(x, y)
        K.mat("white").tube((x, y, g), (x, y, g + 1.02), 0.08, 14)
        K.mat("dark").lathe((x, y, g + 1.02), (x, y, g + 1.09), [(0, 0.085), (0.6, 0.085), (1, 0.05)], 14)


GAS_RISER = V(25.581, 110.613, 0)  # upright pipe at the east end of the gas front


RACK_W, RACK_E = V(28.34, 108.0, 0), V(62.94, 115.25, 0)  # front chord of the pipe rack behind the canopies
RACK_L = np.linalg.norm(RACK_E - RACK_W)
RACK_D = unit(RACK_E - RACK_W)
RACK_N = V(-RACK_D[1], RACK_D[0], 0)


def on_rack(u, v, z):
    """Point on the main rack: u along its front chord from the west end, v north of it, z height."""
    return RACK_W + RACK_D * u + RACK_N * v + UP * z


TRUSSES = 0.41, 7.5, 14.6, 21.69, 28.87  # west ends of the main rack's five trusses, each 6.6 m long


def rack_frame(K):
    """Steel of the main rack: five box trusses of 6.6 m, end to end on I-section columns.

    Members triangulated from 25 November, 30 November and 7 December (within 0.1 m). The top is open: cross
    beams at the thirds, no diagonals. The rear face is only clear for the east truss (ground photo from the
    north-east); the other four are taken to be the same. Joints follow ground photos of racks of this
    make."""
    at, low, w = on_rack, 4.62, 2.62
    for a in TRUSSES:
        farmparts.rack_truss(K, at(a, 0, low), RACK_D)
    for u in (0.4, 5.6, 11.85, 18.85, 23.83, 26.2, RACK_L - 0.4):
        for v, side in ((0, 1), (w, -1)):
            farmparts.rack_post(K, at(u, v, GRADE), RACK_D * side)


def lagged_pipe(K, v, z, a, b, bare, clamps, r, core):
    """Insulated pipe along the rack from a to b: black jacket of radius r cut square at the bare lengths of
    the steel pipe (radius core) with their welds and taps, bands with a toggle round the jacket, markers."""
    at, d = on_rack, RACK_D
    K.mat("bareF").tube(at(a, v, z), at(b, v, z), core, 26)
    ends = [a, *(u for pair in bare for u in pair), b]
    for i, (u0, u1) in enumerate(zip(ends[::2], ends[1::2])):
        if u1 - u0 > 0.05:
            farmparts.lagging(K, at(u0, v, z), at(u1, v, z), core, r, 0.42)
        if u1 - u0 > 1.5 and i % 3 == 1:
            farmparts.pipe_label(K, at((u0 + u1) / 2 + 0.4, v, z), d, -RACK_N + UP * 0.5, k=r / 0.1, w=0.25)
    for i, (u0, u1) in enumerate(bare):
        n = max(1, round((u1 - u0) / 0.75))
        K.mat("bareF")
        for k in range(1, n + 1):
            weld(K, at(u0 + (u1 - u0) * k / (n + 1), v, z), d, core)
        if i % 2:  # tap with its isolating valve
            c = at(u0 + 0.22, v, z)
            K.mat("tubing").tube(c + UP * (core - 0.01), c + UP * (core + 0.16), 0.016, 10)
            farmparts.needle_valve(K, c + UP * (core + 0.10), UP, -RACK_N, k=0.75)
            parts.small_gauge(K, c + UP * (core + 0.15), UP, -RACK_N + UP * 0.2, 0.05)
    for u in clamps:
        parts.clamp_band(K, at(u, v, z), d, k=r / 0.25)


def rack_pipes(K):
    """Pipes on the top of the main rack. Lengths, joints, clamps, ends and the two loops to the north are
    read from 7 December and triangulated with 25 and 30 November; sizes from their width in the pictures."""
    at, d, n = on_rack, RACK_D, RACK_N
    # front header, with a flanged valve near its middle and a valved stub under each bare length
    bare = (
        (0.14, 1.79),
        (3.08, 3.89),
        (5.48, 8.71),
        (10.53, 11.87),
        (12.48, 13.48),
        (15.0, 15.96),
        (17.34, 18.13),
        (19.59, 20.57),
        (22.14, 25.39),
        (25.97, 27.71),
        (29.31, 30.32),
        (31.59, 32.62),
        (33.89, 34.95),
    )
    v, z = 0.18, 6.46
    lagged_pipe(K, v, z, 0.14, 34.95, bare, (2.5, 9.65, 14.06, 31.06, 33.29), 0.225, 0.178)
    blind(K, at(0.1, v, z), -d, 0.178, 12)
    blind(K, at(35.0, v, z), d, 0.178, 12)
    flange(K, at(23.53, v, z), d, 0.178, 12)
    k = 0.178 / 0.25  # valve with a grey drive
    parts.butterfly(K, at(11.2, v, z), d, k=k, bolts=12)
    farmparts.cap_drive(K, at(11.2, v, z + 0.56 * k + 0.27), d, m="driveF")
    # thin line, medium line and the shorter one behind it
    K.mat("bareF").pipe(  # turns north at the east end and crosses to the gas container
        [
            at(-0.55, 0.6, 6.42),
            at(35.2, 0.6, 6.42),
            at(35.28, 0.6, 6.82),
            at(35.34, 4.15, 6.82),
            at(35.34, 4.15, 4.35),
        ],
        0.04,
        12,
        3,
    )
    blind(K, at(-0.55, 0.6, 6.42), -d, 0.04)
    K.mat("bareF").tube(at(-0.6, 1.04, 6.4), at(36.75, 1.04, 6.4), 0.084, 14)
    blind(K, at(36.75, 1.04, 6.4), d, 0.084, 8)
    for u in (0.03, 12.18):
        flange(K, at(u, 1.04, 6.4), d, 0.084, 8)
    K.mat("bareF").pipe(
        [
            at(-0.6, 1.87, 6.4),
            at(17.95, 1.87, 6.4),
            at(17.9, 1.95, 7.0),  # over to the grey line that runs north, which it joins from above
            at(17.9, 4.9, 7.0),
            at(18.05, 5.6, 7.0),
            at(18.05, 5.6, 5.12),
        ],
        0.084,
        14,
        2.6,
    )
    flange(K, at(17.5, 1.87, 6.4), d, 0.084, 8)
    flange(K, at(18.05, 5.6, 5.75), UP, 0.084, 8)
    K.mat("castG").lathe(
        at(18.05, 5.6, 5.12), at(18.05, 5.6, 5.32), [(0, 0.14), (0.45, 0.125), (0.75, 0.1), (1, 0.09)], 20
    )
    K.mat("black").beam(at(17.93, 5.25, 6.0), at(17.93, 5.25, 6.87), 0.08)  # on the goal post of skid_pipes
    farmparts.pipe_clamp(K, at(17.975, 5.25, 7.0), n, k=0.84)
    K.mat("pipeB")
    for u in np.arange(3.1, 35, 3.3):
        weld(K, at(u, 1.04, 6.4), d, 0.084, 14)
        if u < 17:
            weld(K, at(u + 0.4, 1.87, 6.4), d, 0.084, 14)
    # rear header in two lengths; the second starts under the other loop
    lagged_pipe(K, 2.3, 6.42, -0.5, 17.55, ((-0.5, 0.7), (6.2, 6.45), (11.7, 12.35)), (9.0,), 0.18, 0.13)
    lagged_pipe(K, 2.3, 6.42, 18.2, 23.75, ((18.2, 18.6), (23.4, 23.75)), (21.14,), 0.18, 0.13)
    for u in (0.3, 11.95):
        flange(K, at(u, 2.3, 6.42), d, 0.13, 8)
    blind(K, at(23.78, 2.3, 6.42), d, 0.13, 8)
    blind(K, at(17.58, 2.3, 6.42), d, 0.13, 8)
    K.mat("bareF").pipe([at(18.3, 2.3, 6.45), at(18.3, 2.35, 7.0), at(18.29, 3.6, 7.0)], 0.09, 14, 2.4)
    flange(K, at(18.3, 2.3, 6.68), UP, 0.09, 8)
    # thin vent line behind the rear chord, fed from the top of the two tank feeds
    for u0, u1, f0, f1 in ((9.4, 17.6, 7.2, 9.35), (28.15, 21.3, 26.7, 28.15)):
        s = np.sign(u1 - u0) * 0.05
        K.mat("bareF").pipe(
            [at(f0, 2.8, 7.2), at(f1, 2.93, 7.2), at(f1 + s, 2.93, 6.3), at(u1, 2.9, 6.3)], 0.028, 12, 3
        )
        farmparts.cap_joint(K, at(u1, 2.9, 6.3), d * np.sign(u1 - u0), k=0.56)
    for u in (10.2, 12.6, 15.1, 17.2, 22.3, 24.6, 27.3):
        K.mat("black").beam(at(u, 2.72, 6.225), at(u, 2.97, 6.225), 0.06, 0.02)
        K.beam(at(u, 2.735, 6.05), at(u, 2.735, 6.235), 0.06, 0.012, up=RACK_N)
        v = 2.9 + 0.03 * ((14.6 - u) / 5.2 if u < 18 else (u - 21.3) / 6.85) if u != 17.2 else 2.885
        farmparts.pipe_clamp(K, at(u, v, 6.3 - 0.028), d, k=0.28)
    # branch of the medium line that crosses to the north beside the finned panel, west end (7 December)
    K.mat("bareF").pipe(
        [
            at(0.67, 1.04, 6.45),
            at(0.67, 1.04, 6.78),
            at(0.77, 4.27, 6.78),
            at(0.87, 9.1, 6.78),
            at(0.87, 9.1, GRADE - 0.02),
        ],
        0.084,
        14,
        2.2,
    )
    flange(K, at(0.68, 1.42, 6.78), n, 0.084, 8)
    farmparts.ground_collar(K, at(0.87, 9.1, GRADE), k=0.84)  # that it goes into the ground is a guess
    flange(K, at(0.87, 9.1, 4.4), UP, 0.084, 8)
    parts.gate_valve(K, at(0.87, 9.1, 2.65), UP, n, k=0.84, wheel="red")
    for u, v in ((0.87, 8.85), (0.83, 6.9)):  # its posts; the foot of the second one is hidden
        K.mat("black").beam(at(u, v, GRADE), at(u, v, 6.62), 0.2)
        K.beam(at(u - 0.2, v, 6.65), at(u + 0.2, v, 6.65), 0.12, 0.08)
        K.beam(at(u, v, GRADE), at(u, v, GRADE + 0.04), 0.45)
        K.mat("steelD").tube(at(u, v - 0.03, 6.78), at(u, v + 0.03, 6.78), 0.095, 14)

    K.mat("pipeB")
    for v in (2.5, 5.6):
        weld(K, at(0.7 + 0.03 * v, v, 6.78), n, 0.084, 14)
    # supports of the pipes on the cross beams
    for a in TRUSSES:
        for i in range(4):
            u = a + 6.58 * i / 3
            farmparts.cradle(K, at(u, 0.18, 6.46), d, k=0.9, h=0.36)
            farmparts.stool(K, at(u, 0.6, 6.42), d, k=0.4, h=0.7)
            farmparts.stool(K, at(u, 1.04, 6.4), d, k=0.84, h=0.31)
            if u < 17:
                farmparts.stool(K, at(u, 1.87, 6.4), d, k=0.84, h=0.31)
            if u < 17.5 or 18.4 < u < 23.7:
                farmparts.cradle(K, at(u, 2.3, 6.42), d, k=0.72, h=0.39)


def rack_lower(K):
    """Lower level of the main rack: four long lines, drops from the front header with their valves, and
    bundles of five thin tubes crossing the rack beside its columns.

    The four lines, their sleeves and small capped valves (one of each per generator) are read from an
    undated aerial close-up of the rack's west end, 7 mm per pixel, which has the same joints as December.
    That they run the whole length is a guess, and so are the valves on the drops. Bundles: striped patches
    in the pictures of 25 and 30 November and 7 December."""
    at, d, n, z = on_rack, RACK_D, RACK_N, 4.76
    bays = (*(1.41 + 2.37 * i for i in range(4)), *(29.95 + 2.35 * i for i in range(3)))
    for v, r in ((1.18, 0.018), (1.4, 0.018), (1.66, 0.04), (2.15, 0.04)):
        K.mat("bareF").tube(at(-0.7, v, z + 0.05), at(34.9, v, z + 0.05), r, 12)
        farmparts.cap_joint(K, at(34.92, v, z + 0.05), d, k=r / 0.05)
        if r > 0.03:
            ring(K, at(-0.72, v, z + 0.05), d, r, 6)
        elif v < 1.2:  # the other three go on to the gas store
            farmparts.cap_joint(K, at(-0.72, v, z + 0.05), -d, k=r / 0.05)
    for u in bays:
        for v, o in ((1.66, -0.18), (2.15, -0.7)):  # sleeves
            K.mat("pipeB").lathe(
                at(u + o - 0.22, v, z + 0.05),
                at(u + o + 0.22, v, z + 0.05),
                [(0, 0.04), (0.08, 0.064), (0.92, 0.064), (1, 0.04)],
                14,
            )
        for v, o in ((1.18, 0.0), (1.4, -0.33)):  # small upright valves with a round cap
            farmparts.air_valve(K, at(u + o, v, z + 0.05), d, k=0.8, m="driveF" if o else "blue")
        for v, r in ((1.18, 0.02), (1.4, 0.02), (1.66, 0.04), (2.15, 0.04)):  # clamps on a cross bar
            K.mat("black").cbox(at(u - 0.9, v, z - 0.005 - 0.6 * r), (0.06, 0.06, 0.11 - 1.2 * r))
            farmparts.pipe_clamp(K, at(u - 0.9, v, z + 0.05), d, k=r / 0.1)
        K.mat("black").beam(at(u - 0.9, 0.09, z - 0.08), at(u - 0.9, 2.53, z - 0.08), 0.06, 0.05)
    for i, u in enumerate((1.1, 3.43, 8.25, 13.7, 15.5, 17.72, 20.1, 24.9, 26.9, 30.25, 32.55, 34.0)):
        m = ("steelD", "steel", "steelD")[i % 3]
        K.mat("bareF").pipe(
            [at(u, 0.18, 6.3), at(u, 0.18, 5.05), at(u, 0.95, 5.05), at(u, 0.95, 4.85)], 0.05, 12, 1.8
        )
        flange(K, at(u, 0.18, 6.05), UP, 0.05, 6)
        small_valve(K, at(u, 0.18, 5.62), UP, 0.055, m)
        flange(K, at(u, 0.62, 5.05), n, 0.05, 6)
        K.mat("tubing")  # tap from above the valve to the thinnest line
        way = [
            at(u + 0.045, 0.18, 5.8),
            at(u + 0.3, 0.18, 5.8),
            at(u + 0.3, 1.18, 5.8),
            at(u + 0.3, 1.18, 4.82),
        ]
        parts.line(K, way, 0.012)
    # bundles: from the four lines over the front chord into a small valve box below it
    for u in (2.95, 4.45, 10.05, 12.15, 13.1, 17.0, 19.25, 22.6, 24.2, 26.0, 30.85, 33.1):
        for k, v in enumerate((2.15, 2.15, 1.66, 1.66, 1.4)):
            s, r = 0.1 * (k - 2), 0.02 if v == 1.4 else 0.04
            way = [
                at(u + s, v, z + 0.05 + r),
                at(u + s, v, 4.95),
                at(u + s, -0.22, 4.95),
                at(u + s, -0.22, 4.40),
            ]
            farmparts.lead(K, way, 0.014, m="bareF" if k % 4 else "steel", bend=0.05)
        farmparts.valve_box(K, at(u, -0.22, 4.38), d)
        K.mat("steelD")
        for v in (0.32, 1.7):
            K.beam(at(u - 0.27, v, 4.91), at(u + 0.27, v, 4.91), 0.04, 0.04)


def main_rack(K):
    """Two-level east-west pipe rack behind the canopies."""
    d, L, at = RACK_D, RACK_L, on_rack
    rack_frame(K)
    rack_pipes(K)
    rack_lower(K)
    # front tier: one pipe with expansion loops and two thin lines on brackets
    tier = 5.1
    loops = (0.92, 7.99, 15.13, 22.32, 29.47)
    ends = [-0.05, *(u + s for u in loops for s in (-0.6, 0.6)), L + 0.75]
    for a, b in zip(ends[::2], ends[1::2]):
        K.mat("bareF").tube(at(a, -0.66, tier), at(b, -0.66, tier), 0.11, 18)
    blind(K, at(L + 0.75, -0.66, tier), d, 0.11, 8)
    blind(K, at(-0.05, -0.66, tier), -d, 0.11, 8)
    for v in (-0.85, -1.07):
        K.mat("bareF").tube(at(0.1, v, tier - 0.03), at(L + 0.45, v, tier - 0.03), 0.03, 12)
        farmparts.cap_joint(K, at(0.08, v, tier - 0.03), -d, k=0.6)
        farmparts.cap_joint(K, at(L + 0.47, v, tier - 0.03), d, k=0.6)
    for u in (
        0.28,
        2.5,
        4.9,
        7.3,
        9.65,
        11.8,
        13.97,
        14.45,
        16.6,
        18.9,
        21.1,
        21.6,
        23.8,
        25.56,
        28.3,
        28.9,
        31.2,
        33.5,
        35.01,
    ):
        farmparts.tier_bracket(K, at(u, 0, tier), d)
    for u in loops:  # expansion loops
        way = ((-0.6, 0), (-0.24, 0), (-0.24, 0.86), (0.24, 0.86), (0.24, 0), (0.6, 0))
        K.mat("bareF").pipe([at(u + s, -0.66, tier + z) for s, z in way], 0.11, 18, 1.9)
        for s in (-0.86, 0.56):
            flange(K, at(u + s, -0.66, tier), d, 0.11, 8)
    # thin tubes and cables from the front tier down behind each canopy bay to the control skids, side by side
    # and held by two channels; how many there are is read from the photos, where each one goes is a guess
    for c in (*(1.4 + 2.37 * i for i in range(4)), *(29.95 + 2.35 * i for i in range(3))):
        farmparts.tube_bulkhead(K, at(c, -1.6, 2.6), d)
        back = -1.103 if c < 15 else -1.055  # north of the generators' nitrogen lines
        for i in range(len(farmparts.THIN_TUBES)):  # each starts on one of the two thin lines
            cable, (o, z) = i > 11, farmparts.tube_place(i)
            r = 0.011 if cable else (0.01, 0.013, 0.016)[i % 3]
            colour = "rubber" if cable else ("bareF", "tubing", "steelD", "bareF", "braidF")[i % 5]
            v, u, f = back - 0.017 - 0.022 * (i % 3), c + o, -1.07 if i % 2 else -0.85
            h = tier - 0.3 - 0.06 * (i % 3)
            way = [at(u, f, tier - 0.055), at(u, f, h), at(u, v, h), at(u, v, 2.6 + z), at(u, -1.57, 2.6 + z)]
            farmparts.lead(
                K, way if abs(f - v) > 0.06 else [at(u, v, tier - 0.05), *way[3:]], r, colour, 0.05
            )
        for z in (3.56, 4.22):  # channels that hold them, on two uprights
            farmparts.strut(K, at(c - 1.06, back, z), at(c + 1.06, back, z), -RACK_N)
        for u in (c - 1.04, c + 1.04):
            farmparts.strut(K, at(u, back + 0.041, GRADE), at(u, back + 0.041, 4.26), -RACK_N)
    # nitrogen of the generators: from the joint of each one's lagged line up to the medium line of the rack
    for (x, y), w in (((28.9, 106.45), 1.5), ((56.83, 112.38), 0.98)):
        b = V(38.19, 108.28, 0) if x < 40 else V(63.73, 113.77, 0)
        o = V(x, y, 0)
        e, bays = unit(b - o), 4 if x < 40 else 3
        n = V(-e[1], e[0], 0)
        for i in range(bays):
            p = o + e * (w + np.linalg.norm(b - o) / bays * i) + n * (6.2 - 3.85) - RACK_W
            u, v, z = float(p @ RACK_D), float(p @ RACK_N), 2.15 + 2.28
            K.mat("bareF").pipe([at(u, v + 0.02, z), at(u, 1.04, z), at(u, 1.04, 6.33)], 0.07, 16, 2)
            flange(K, at(u, 1.04, 5.35), UP, 0.07, 8)
            farmparts.air_valve(K, at(u, 1.04, 5.75), UP, -d, k=1.9, m="driveF", along=True)
            K.mat("castG").lathe(
                at(u, 1.04, 6.27), at(u, 1.04, 6.36), [(0, 0.07), (0.4, 0.078), (1, 0.1)], 18
            )
    # feeds from the vertical tanks, stack skids and a finned panel north of the rack
    for x, y, u, tank in ((34.52, 112.65, 6.95, (31.68, 115.6)), (53.72, 116.7, 26.38, (55.2, 120.95))):
        p, j = V(x, y, 0), at(u, 0.18, 0)
        K.mat("bareF").pipe([p + UP * 2.4, p + UP * 7.15, j + UP * 7.15, j + UP * 6.5], 0.17, 18, 2.2)
        farmparts.lagging(K, p + UP * 2.6, p + UP * 6.45, 0.17, 0.225, 0.4)
        a, b = p + (j - p) * 0.2 + UP * 7.15, p + (j - p) * 0.74 + UP * 7.15
        farmparts.lagging(K, a, b, 0.17, 0.225, 0.4)
        flange(K, j + UP * 6.74, UP, 0.17, 12)
        # to the drain valve under the tank: along the rack, then into the drain's end; this route is a guess
        q, w = V(tank[0] + 0.2, tank[1] - 2.6, 2.1), unit(V(0.2, -2.6, 0))
        c = q + w * (((p - q) @ RACK_N) / (w @ RACK_N))
        K.mat("black").pipe([p + UP * 2.6, p + UP * 2.1, c, q + w * 0.12], 0.15, 14)
        flange(K, q, w, 0.14, 8)
        farmparts.prop(K, (p + UP * 2.1 + c) / 2, RACK_D, 0.15, GRADE)
    stack_skid(K, 41.68, 117.1, 1.55)
    stack_skid(K, 46.7, 118.2, -2.5)
    skid_pipes(K)
    for p, q in (((59.4, 118.0), (58.4, 122.6)), ((29.1, 110.6), (27.9, 117.4))):
        p, q = V(*p, GRADE + 0.3), V(*q, GRADE + 0.3)
        d, n = unit(q - p), int(np.linalg.norm(q - p) / 0.255)
        farmparts.ambient_panel(K, p, d, n=n)
        e = p + d * (0.255 * n + 0.1)
        K.mat("bareF").pipe(
            [e + UP * 2.74, e + d * 0.5 + UP * 2.74, e + d * 0.5 + UP * 0.1, e + UP * 0.1], 0.05
        )
        flange(K, e + d * 0.5 + UP * 1.5, UP, 0.05)
        for c in (p + d * 0.5, p + d * 2.6):  # low guard rails on the yard side
            o = V(d[1], -d[0], 0) * (0.5 if p[0] > 45 else -0.5)
            K.mat("steel").pipe(
                [
                    c + o - UP * 0.3,
                    c + o + UP * 0.75,
                    c + o + d * 1.7 + UP * 0.75,
                    c + o + d * 1.7 - UP * 0.3,
                ],
                0.03,
                8,
                2,
            )


def skid_pipes(K):
    """Pipes round the two stack skids, north of the rack.

    From 7 December, triangulated with 25 and 30 November where the same point shows (valve on the lagged
    line, south end of the grey line, line east of the skids: about 0.2 m). Elsewhere the height is assumed,
    and so are the places where the lines go down to the ground."""
    at, n, d = on_rack, RACK_N, RACK_D
    # grey line and lagged line running north between the skids
    K.mat("bareF").pipe(
        [
            at(17.25, 2.36, 4.86),
            at(17.25, 3.1, 4.86),
            at(18.05, 3.8, 5.1),
            at(18.05, 8.65, 5.1),
            at(18.05, 8.65, GRADE - 0.02),
        ],
        0.085,
        14,
        2,
    )
    flange(K, at(18.03, 6.6, 5.1), n, 0.085, 8)
    K.mat("bareF").pipe([at(18.29, 3.5, 7.0), at(18.28, 3.75, 6.4), at(18.27, 4.6, 6.4)], 0.09, 20)
    blind(K, at(18.29, 3.5, 7.0), at(18.29, 3.5, 7.0) - at(18.28, 3.75, 6.4), 0.09)
    hand_valve(K, at(18.27, 4.25, 6.4), n, 0.09, "steelD")
    K.mat("bareF").lathe(  # branch off the last of the four lines below the rack, widened to the grey line
        at(17.25, 2.17, 4.81),
        at(17.25, 2.4, 4.86),
        [(0, 0.05), (0.25, 0.041), (0.45, 0.045), (0.9, 0.084), (1, 0.085)],
        18,
    )
    flange(K, at(17.25, 2.92, 4.86), n, 0.085, 8)
    K.mat("black").pipe(
        [at(18.27, 4.55, 6.4), at(18.3, 5.1, 6.2), at(18.42, 8.7, 6.2), at(18.42, 8.7, GRADE - 0.02)],
        0.15,
        16,
        2,
    )
    farmparts.ground_collar(K, at(18.05, 8.65, GRADE), k=0.85)
    farmparts.ground_collar(K, at(18.42, 8.7, GRADE), k=1.5)
    flange(K, at(18.33, 5.9, 6.2), n, 0.15, 10)
    for v in (5.25, 8.2):  # goal-post support of the two lines
        for u in (17.75, 18.75):
            farmparts.post(K, at(u, v, 0), GRADE, 6.05, 0.1)
        for z in (4.96, 6.0):
            K.mat("black").beam(at(17.8, v, z), at(18.7, v, z), 0.1)
            for u, s in ((17.805, 1), (18.695, -1)):
                steelwork.end_plate(K, at(u, v, z), d * s, k=0.55, w=0.16, h=0.2, rows=2)
        farmparts.pipe_clamp(K, at(18.05, v, 5.1), n, k=0.85)
        farmparts.pipe_clamp(K, at(18.3 + (v - 5.1) * 0.033, v, 6.2), n, k=1.5)
    # large bare line east of the skids: north along the second one, then east behind the tanks
    a, b, c = V(48.22, 118.08, 3.0), V(47.72, 120.45, 3.0), V(47.73, 121.6, 3.0)
    e = V(51.6, 122.15, 3.0)
    turn, tank = c + (e - c) * 0.845, V(50.5, 119.95, 3.0)
    into = tank + unit(turn - tank) * 1.35  # both end in nozzles on the third tank's flank: a guess
    K.mat("bareF").pipe([V(a[0], a[1], GRADE - 0.02), a, b, c, turn, into], 0.135, 18, 1.6)
    farmparts.ground_collar(K, V(a[0], a[1], GRADE), k=1.35)
    second = b + V(0.45, 0.75, 0), V(49.95, 121.0, 3.0)
    K.mat("bareF").pipe([b + V(-0.03, 0.2, 0), *second], 0.1, 16, 2.4)
    for p, w, r in (
        (tank + unit(turn - tank) * 1.62, turn - tank, 0.135),
        (second[0], second[1] - second[0], 0.1),
    ):
        flange(K, p if r > 0.1 else p + unit(w) * 0.75, w, r, 10)
    flange(K, V(48.25, 121.67, 3.0), e - c, 0.135, 10)
    flange(K, (a + b) / 2, b - a, 0.135, 10)
    for p, w in ((a + (b - a) * 0.25, b - a), (a + (b - a) * 0.56, b - a), (c + (e - c) * 0.6, e - c)):
        farmparts.prop(K, p, w, 0.135, GRADE)
    for t in (0.42, 0.7):  # small valved branches on its yard side
        p = a + (b - a) * t
        K.mat("bareF").tube(p, p + V(0.45, 0.09, 0), 0.03, 14)
        small_valve(K, p + V(0.3, 0.06, 0), (1, 0.2, 0), 0.032, "steelD")
        blind(K, p + V(0.45, 0.09, 0), (1, 0.2, 0), 0.03)
    # two lines from the west tank into the first skid
    z = 2.2
    K.mat("bareF").pipe(
        [(37.95, 117.75, 3.0), (37.95, 117.75, z), (39.25, 117.6, z), (39.34, 116.83, z), (40.5, 117.05, z)],
        0.1,
        14,
        1.8,
    )
    K.pipe([(38.05, 117.1, 2.9), (38.05, 117.1, z), (38.9, 116.15, z), (40.5, 116.47, z)], 0.085, 14, 1.8)
    flange(K, (37.95, 117.75, 2.6), UP, 0.1, 8)
    flange(K, (38.05, 117.1, 2.5), UP, 0.085, 8)
    for p in ((39.9, 116.94), (39.8, 116.33)):
        flange(K, (*p, z), d, 0.09, 8)
        farmparts.prop(K, V(*p, z) + d * 0.25, d, 0.09, GRADE)
    # grey cabinet on a post between the skids, with its conduits
    p = V(44.33, 119.52, 0)
    farmparts.post_cabinet(K, p + UP * GRADE, w=0.4, d=0.2, h=0.6, up=0.7, m="grey")


def stack_skid(K, x, y, riser):
    """Skid between the vertical tanks: two control valves, a cross header and a tall open stack.

    Triangulated from the views of 25 November and 7 December (within about 0.1 m). riser = local x of the
    header's bolted end pipe. What stands under the header is too dark to read and is left out."""
    K.frame((x, y, GRADE), 11)
    w, e, s, n, top = -1.35, 1.02, -2.3, 1.77, 3.04
    for u in (w, e):
        for v in (s, n):
            farmparts.post(K, (u, v, 0), 0, top + 0.06, 0.14)
        K.mat("black").beam((u, s + 0.07, 0.12), (u, n - 0.07, 0.12), 0.16)
        K.beam((u, s + 0.1, 0.2), (u, s + 1.6, top - 0.1), 0.08)
        K.beam((u, n - 0.1, 0.2), (u, n - 1.6, top - 0.1), 0.08)
        for v, m in ((s + 0.07, 1), (n - 0.07, -1)):
            steelwork.end_plate(K, (u, v, top), (0, m, 0), k=0.6, w=0.16, h=0.22, rows=2)
            farmparts.rib(K.mat("black"), (u, v, top - 0.06), V(0, m, 0), -UP, 0.18, 0.18, 0.012)
    K.mat("black")
    for u in (w, -0.2, e):
        K.beam((u, s + 0.07, top), (u, n - 0.07, top), 0.12)
    for v in (s, n):
        K.mat("black").beam((w + 0.07, v, top), (e - 0.07, v, top), 0.12)
        K.beam((w + 0.07, v, 0.12), (e - 0.07, v, 0.12), 0.16)
        for u, m in ((w + 0.07, 1), (e - 0.07, -1)):
            steelwork.end_plate(K, (u, v, top), (m, 0, 0), k=0.6, w=0.16, h=0.22, rows=2)
            farmparts.rib(K.mat("black"), (u, v, top - 0.06), V(m, 0, 0), -UP, 0.18, 0.18, 0.012)
    # two control valves with upright drives and a blue band, on short lines running south
    for u in (-0.55, 0.08):
        parts.control_valve(K, (u, 1.62, 0.5), (0, 1, 0), k=1.05, top="blue")
        blind(K, (u, 1.88, 0.5), (0, 1, 0), 0.1)
        K.mat("bareF").pipe([(u, 1.38, 0.5), (u, 0.98, 0.5), (u, 0.98, -0.02)], 0.09, 20)
        flange(K, (u, 1.3, 0.5), (0, 1, 0), 0.09)
        parts.junction_box(K, (u + 0.24, 1.72, 1.2), (0, 1, 0), k=0.5, m="grey", glands=2)
        farmparts.strut(K, (u + 0.24, 1.698, 0.0), (u + 0.24, 1.698, 1.4), (0, 1, 0))
        a, b = farmparts.glands((u + 0.24, 1.72, 1.2), (0, 1, 0), 0.5, 2)  # supply; to the valve's drive
        farmparts.lead(K, [a, a - UP * 0.2, V(a[0], 1.735, 0.7), V(a[0], 1.735, -0.02)], 0.01)
        farmparts.lead(K, [b, b - UP * 0.08, (u + 0.2, 1.62, 0.88), (u + 0.08, 1.52, 0.95)], 0.01, bend=0.05)
    # instrument tube across the skid, with small valves on its drops
    K.mat("tubing").tube((w + 0.07, 1.45, 1.0), (1.3, 1.45, 1.0), 0.03, 14)
    blind(K, (1.3, 1.45, 1.0), (1, 0, 0), 0.03)
    farmparts.strut(K, (w + 0.02, 1.45, 0.944), (e, 1.45, 0.944), (0, 0, 1))
    for u in (-1.09, -0.21, 0.67):
        farmparts.pipe_clamp(K, (u, 1.45, 1.0), (1, 0, 0), k=0.3)
    for i in range(10):
        u = -1.2 + 0.22 * i + {0: 0.05, 3: 0.13, 6: 0.11}.get(i, 0.0)  # past the lines of the control valves
        path = [
            (u, 1.45, 1.0),
            (u, 1.1, 1.0),
            (u, 1.08 - 0.05 * (i % 3), 0.9),
            (u, 1.08 - 0.05 * (i % 3), -0.02),
        ]
        K.mat("tubing").pipe(path, 0.014, 10, 2)
        small_valve(K, (u, 1.28, 1.0), (0, 1, 0), 0.02, ("steelD", "steel", "red")[i % 3])
    # manifold with handwheels in the middle: a dense dark tangle in the pictures, so only its character is
    # meant (black pipes, red wheels, pale valve bodies: ground photo from the north)
    for i, v in enumerate((0.75, 0.3, -0.35, -0.9)):
        z = 0.55 + 0.22 * (i % 2)
        K.mat("black").tube((w + 0.1, v, z), (e - 0.1, v, z), 0.055, 16)
        for u, m in ((w + 0.1, -1), (e - 0.1, 1)):
            blind(K, (u, v, z), (m, 0, 0), 0.055)
        for u in (w + 0.22, e - 0.22):
            farmparts.prop(K, (u, v, z), (1, 0, 0), 0.055, 0.0)
        for u in (-0.85 + 0.2 * (i % 2), 0.45 - 0.12 * i):
            hand_valve(K, (u, v, z), (1, 0, 0), 0.055, "red")
        q = 0.12 - 0.12 * i
        path = [(q, v, z), (q, v, z + 0.75), (q, v - 0.3, z + 0.75), (q, v - 0.3, -0.02)]
        K.mat("bareF").pipe(path, 0.03, 14, 2)
        flange(K, (q, v, z + 0.35), UP, 0.03)
    # cross header with its bolted end pipe
    h = 3.3
    far = e - 0.12 if riser < 0 else w + 0.1
    K.mat("bareF").pipe([(far, -1.52, h), (riser, -1.52, h), (riser, -0.75, h)], 0.12, 24, 2.5)
    blind(K, (far, -1.52, h), (far - riser, 0, 0), 0.12, 8)
    flange(K, (0.45, -1.52, h), (1, 0, 0), 0.12, 8)
    parts.butterfly(K, (riser, -0.52, h), (0, 1, 0), k=0.6)
    K.mat("bareF").tube((riser, -0.8, h), (riser, -0.25, h), 0.12, 24)
    for v in (-0.74, -0.32):
        flange(K, (riser, v, h), (0, 1, 0), 0.12, 10)
    blind(K, (riser, -0.25, h), (0, 1, 0), 0.12, 10)
    farmparts.post(K, (riser, -0.95, 0), 0, h - 0.17, 0.1)
    farmparts.pipe_clamp(K, (riser, -0.95, h), (0, 1, 0), k=1.2)
    K.mat("steelD").cbox((riser, -0.95, h - 0.145), (0.3, 0.1, 0.05))
    # open stack with a cross-braced mouth, a clamp and black legs
    u, v, mouth, r = -0.38, -1.45, 6.13, 0.27
    K.mat("bareF").lathe((u, v, 2.9), (u, v, mouth), [(0, 0.16), (0.08, r), (1, r)], 32)
    K.tube((u, v, mouth - 0.05), (u, v, mouth + 0.03), 0.31, 32)
    for z in (3.75, 5.4):
        weld(K, (u, v, z), UP, r)
    blind(K, (u, v, 2.9), -UP, 0.16)
    K.mat("black").tube((u, v, mouth + 0.03), (u, v, mouth + 0.04), 0.27, 20)
    K.mat("pipeB")
    for a in (0, math.pi / 2):
        c, q = 0.29 * math.cos(a), 0.29 * math.sin(a)
        K.beam((u - c, v - q, mouth + 0.05), (u + c, v + q, mouth + 0.05), 0.05)
    for a in range(8):
        a0, a1 = a * math.pi / 4, (a + 1) * math.pi / 4
        p, q = V(u, v, mouth + 0.05), 0.15
        K.beam(
            p + V(q * math.cos(a0), q * math.sin(a0), 0), p + V(q * math.cos(a1), q * math.sin(a1), 0), 0.035
        )
    K.mat("steelD").tube((u, v, 4.75), (u, v, 4.87), r + 0.03, 20)
    K.mat("black")
    K.beam((u - 0.45, v - 0.3, 4.81), (u + 0.45, v - 0.3, 4.81), 0.07)
    for a, b in ((-0.4, -0.3), (0.4, -0.3), (-0.4, 0.35), (0.4, 0.35)):
        farmparts.post(K, (u + a, v + b, 0), 0, 4.85 if b < 0 else 2.9, 0.09)
        K.mat("black").beam((u + a, v + b, 2.8), (u + a * 0.35, v + b * 0.35, 3.0), 0.06)
    K.frame()


def front_row(K):
    """Pipe row on low stands along the north side of the upright tanks.

        A lagged pipe in six lengths with bare joints and valve groups between them, thin lines on both sides.
    The lengths and gaps are measured on an aerial of 13 December. The row lies in shade there, so what each
    valve group is made of (gate valve, control valve, relief line, drain, gauge) is a guess."""
    K.frame((33.6, 119.0, GRADE), 12.01)  # x along the row to the east, y to the north
    e, n = V(1, 0, 0), V(0, 1, 0)
    west, east, z, r = -4.6, 23.3, 0.6, 0.12
    groups = (0.3, 5.05, 14.2, 19.2)
    lags = ((-4.1, -0.75), (1.35, 4.05), (6.1, 10.5), (11.15, 13.1), (15.3, 18.2), (20.2, 22.85))
    stops = [west, *(c + o for c in groups for o in (-0.9, 0.92)), east]
    for a, b in zip(stops[::2], stops[1::2]):
        K.mat("bareF").tube((a, 0, z), (b, 0, z), r, 24)
    blind(K, (west, 0, z), -e, r, 8)
    blind(K, (east, 0, z), e, r, 8)
    for a, b in lags:
        farmparts.lagging(K, (a, 0, z), (b, 0, z), r, 0.2, 0.42)
        farmparts.pipe_label(K, ((a + b) / 2, 0, z), e, n + UP * 0.6, k=2.0, w=0.25)
    for a, b in ((-4.6, -4.1), (10.5, 11.15), (22.85, 23.3)):
        K.mat("bareF")
        weld(K, ((a + b) / 2, 0, z), e, r)
    for x in np.arange(west + 0.75, east, 2.62):
        farmparts.row_stand(K, (x, 0, 0), lagged=any(a - 0.05 < x < b + 0.05 for a, b in lags))
    K.mat("bareF").pipe(
        [(west + 0.2, -0.3, -0.02), (west + 0.2, -0.3, 0.91), (east - 0.3, -0.3, 0.91)], 0.055, 16
    )
    blind(K, (east - 0.3, -0.3, 0.91), e, 0.055)
    thin = ((-0.405, 0.88, 0.03, 0.4, 0.2), (0.34, 0.46, 0.08, 0.3, 0.0), (0.5, 0.42, 0.025, 0.6, 0.5))
    for y, h, q, a, b in thin:
        K.mat("bareF").tube((west + a, y, h), (east - b, y, h), q, farmparts.sides(q))
        blind(K, (west + a, y, h), -e, q)
        blind(K, (east - b, y, h), e, q)
        for x in np.arange(west + 2.6, east - 1, 5.24):
            flange(K, (x, y, h), e, q)
    for c in groups:
        farmparts.row_group(K, (c, 0, 0))
    # thin drops from the pale line to the north side, between the light frames
    for x in (2.1, 3.4, 6.4, 7.6, 8.5, 9.7, 11.9, 13.4, 16.4, 21.2):
        K.mat("castG").tube((x, -0.405, 0.9), (x, -0.405, 0.94), 0.024, 12)
        K.mat("bareF").pipe([(x, -0.405, 0.9), (x, -0.405, 1.1), (x, 0.66, 1.1), (x, 0.66, -0.02)], 0.016, 12)
        hand_valve(K, (x, 0.66, 0.62), UP, 0.016, "steelD")
    K.frame()


def north_front(K):
    """Bollards, pipes and light pipe frames along the north side, from the ground photo."""
    a, d = V(73.09, 128.58, GRADE), V(-1.136, -0.187, 0)
    K.mat("white")
    for i in (*range(28), *range(32, 38)):  # four are missing opposite the second skid
        p, h = a + d * i, 1.47 if i < 4 else 0.99
        K.lathe(p - UP * 0.1, p + UP * h, [(0, 0.085), (0.97, 0.085), (1, 0.05)], 14)
    t = unit(V(23.5, 5.0, 0))
    n = V(-t[1], t[0], 0)
    o = V(33.6, 119.0, GRADE)  # west end of the front row
    front_row(K)
    # two light frames of double pipe, open to the north
    for s0, s1, z in ((9.3, 13.8, 2.2), (4.2, 8.85, 2.12)):
        for s in (s0, s1):
            q = o + t * s - n * 0.5
            farmparts.post(K, q, GRADE, GRADE + z - 0.05, 0.09)
            K.mat("black").beam(q + UP * (z - 0.095), q + UP * (z - 0.095) - n * 1.3, 0.08)
            K.beam(q + UP * (z - 0.6) - n * 0.03, q + UP * (z - 0.12) - n * 0.5, 0.05)
            for w in (-0.115, -0.28):
                farmparts.pipe_clamp(K, q + n * w + UP * z, t, k=0.45)
        for w in (-0.115, -0.28):
            a, b = (o + t * s + n * (w - 0.5) + UP * z for s in (s0 - 0.15, s1 + 0.15))
            K.mat("bareF").tube(a, b, 0.045, 14)
            blind(K, a, -t, 0.045)
            blind(K, b, t, 0.045)
            flange(K, a * 0.6 + b * 0.4, t, 0.045)
    # line from the rack over the skids, dropping through a wider lagged leg
    # it leaves the large bare line east of the skids (skid_pipes) upwards
    j = V(47.73, 121.6, 3.0) + (V(51.6, 122.15, 3.0) - V(47.73, 121.6, 3.0)) * 0.28
    p, m, q = (
        V(j[0], j[1], GRADE + 3.1),
        o + t * 8.42 - n * 0.5 + UP * 2.98,
        o + t * 8.42 - n * 1.15 + UP * 2.95,
    )
    K.mat("castG").lathe(j + UP * 0.1, j + UP * 0.24, [(0, 0.15), (0.4, 0.125), (1, 0.11)], 20)
    K.mat("bareF").tube(j + UP * 0.2, j + UP * 0.62, 0.11, 20)
    flange(K, j + UP * 0.45, UP, 0.11, 8)
    K.mat("black").pipe([j + UP * 0.6, p, m, q, q - UP * 2.97], 0.11, 14, 3)
    K.tube(q - UP * 0.55, q - UP * 2.7, 0.19, 18)
    for w in (0.6, 2.55):
        K.mat("steelD").tube(q - UP * w, q - UP * (w + 0.05), 0.205, 18)
    farmparts.ground_collar(K, q - UP * 2.95, k=1.1)
    for s in (9.3, 13.8):  # carried on two posts of the light frame
        c = p + (m - p) * (((o + t * s - p) @ t) / ((m - p) @ t))
        farmparts.prop(K, c, t, 0.11, GRADE + 2.15)
    # quarter-turn valves with blue drives between the front row and the skids
    for s in (7.3, 12.5):
        c = o + t * s - n * 1.4 + UP * 0.42
        w, e, low = c - t * 0.9, c + t * 0.8, UP * 0.44
        K.mat("bareF").pipe([w - low, w, e, e + n * 0.8, e + n * 0.8 - low], 0.08, 18)
        farmparts.prop(K, c - t * 0.45, t, 0.08, GRADE)
        parts.ball_body(K, c, t, k=0.8)
        farmparts.cap_drive(K, c + UP * (0.16 + 0.27), n, m="blue")
        parts.junction_box(K, c - t * 0.45 + n * 0.10 + UP * 0.55, -n, k=0.6, m="white", glands=2)
        a, b = sorted(
            farmparts.glands(c - t * 0.45 + n * 0.10 + UP * 0.55, -n, 0.6, 2), key=lambda q: -float(q @ t)
        )
        q = c + UP * 0.43 + n * 0.10 - t * 0.15  # one cable to the drive, one down beside the rail
        farmparts.lead(K, [a, a - UP * 0.1, q - t * 0.06 - UP * 0.12, q], 0.01, bend=0.05)
        q = c - t * 0.51 + n * 0.15
        farmparts.lead(K, [b, b - UP * 0.08, q + UP * 0.2, V(*q[:2], GRADE - 0.02)], 0.01, bend=0.05)
        a = c - t * 0.45 + n * 0.002
        farmparts.strut(K, a + n * 0.12 - UP * 0.42, a + n * 0.12 + UP * 0.8, -n)
        for q in (-0.72, 0.5):
            flange(K, c + t * q, t, 0.08)
    for s in (-1.2, 3.8, 18.0, 22.6):  # drain manifolds under the four tanks; pipe routes are guesses
        farmparts.drain_group(K, o + t * s - n * 0.75, t)


def stair_tower(K):
    """Outside stair on the east end of the low control building, from the same photo. Its lower end is
    outside the picture, so the foot is extended at the same slope."""
    K.frame((44.65, 132.0, GRADE), 6)
    w, y0, y1, h = 1.9, -0.75, 0.42, 3.2
    y2 = y1 + h * 1.22  # foot of the flight
    K.mat("steelD").box((0, y0, h - 0.08), (w, y1, h))
    K.mat("white")
    for x in (0.04, w - 0.04):
        K.beam((x, y0, h - 0.14), (x, y1, h - 0.14), 0.08, 0.26)
        K.beam((x, y1 - 0.05, h - 0.16), (x, y2, 0.0), 0.08, 0.3)
    K.beam((0, y0, h - 0.14), (w, y0, h - 0.14), 0.08, 0.26)
    K.mat("steelD")
    for i in range(1, 16):
        z = h * (1 - i / 16)
        y = y1 + (h - z) * 1.22
        K.box((0.08, y - 0.14, z - 0.03), (w - 0.08, y + 0.14, z))
    slope = V(0, 1.22, -1)
    for x in (0.04, w - 0.04):
        K.mat("white")
        for y in (y0 + 0.08, y1 - 0.02):
            K.beam((x, y, h - 0.25), (x, y, h + 1.12), 0.13)
        for k in (0.42, 0.88):
            K.beam(
                (x, y1 + 1.22 * h * k, h * (1 - k) - 0.1), (x, y1 + 1.22 * h * k, h * (1 - k) + 1.15), 0.13
            )
        for g in (0.35, 0.72, 1.08):
            K.beam((x, y0 + 0.08, h + g), (x, y1, h + g), 0.05)
            K.beam(V(x, y1, h + g), V(x, y1, h + g) + slope * h * 0.9, 0.05)
    for g in (0.35, 0.72, 1.08):
        K.beam((0.04, y0 + 0.08, h + g), (w - 0.04, y0 + 0.08, h + g), 0.05)
    # closed side under the flight, and the cabinet in front of it
    K.mat("steelD").add(
        [
            (w - 0.1, y0 + 0.55, 0),
            (w - 0.1, y2 - 0.3, 0),
            (w - 0.1, y1, h - 0.3),
            (w - 0.1, y0 + 0.55, h - 0.3),
        ],
        [(0, 1, 2, 3), (3, 2, 1, 0)],
    )
    K.mat("grey").box((w + 0.02, 0.95, 0.05), (w + 0.75, 2.05, 1.7))
    K.box((w - 0.02, 0.91, 1.7), (w + 0.8, 2.09, 1.76))
    K.mat("black").box((w + 0.05, 1.0, 0), (w + 0.7, 2.0, 0.06))
    K.beam((w + 0.76, 1.5, 0.15), (w + 0.76, 1.5, 1.62), 0.015, 0.012)
    K.frame()


HALL_O, HALL_YAW = (
    V(-20.57, 62.8, 0),
    12.75,
)  # west post of the steel wall; u along the wall, v along the racks
YARD = 2.1  # ground round the pipe hall, higher than at the tanks
HALL_PIT = (6.9, 6.3, 15.6, 15.6)  # u, v, u, v of the open pit in the hall frame


def in_hall(u, v):
    """World x, y of a point of the hall frame."""
    a = math.radians(HALL_YAW)
    return HALL_O[0] + u * math.cos(a) - v * math.sin(a), HALL_O[1] + u * math.sin(a) + v * math.cos(a)


def ground(x, y):
    """Height of the farm's ground: level round the pipe hall and buildings, lower from the first tank on."""
    t = min(1.0, max(0.0, (x - 8.0) / 6.0))
    return YARD * (1 - t) + max(GRADE, yard(x, y)) * t


def grade(K):
    """The farm's raised ground with the open pit of the pipe hall in it, sloping down on every side.
    Heights west of the first tank from manholes, slab corners and column feet in the aerial photos; how the
    ground falls away further out is a guess."""
    edge = (  # corners of the level part and the foot of the slope below each of them
        ((-2.5, 53.0), (-6.0, 42.0)),
        ((69.0, 68.0), (74.0, 56.0)),
        ((74.0, 80.0), (86.0, 78.0)),
        ((77.0, 143.0), (88.0, 153.0)),
        ((46.0, 141.5), (46.0, 147.5)),
        ((42.6, 146.0), (43.2, 147.6)),
        ((42.6, 163.0), (43.0, 167.0)),
        ((31.0, 163.5), (30.0, 168.0)),
        ((-3.5, 155.0), (-5.0, 159.5)),
        ((-20.0, 146.5), (-22.0, 150.0)),
        ((-24.0, 132.0), (-29.5, 132.0)),
        ((-26.0, 116.0), (-30.0, 116.0)),
        ((-32.0, 108.0), (-34.0, 113.5)),
        ((-44.0, 102.0), (-60.0, 110.0)),
        ((-46.0, 68.0), (-64.0, 68.0)),
        ((-45.5, 60.5), (-62.0, 50.0)),
        ((-32.5, 55.5), (-42.0, 36.0)),
        ((-12.0, 52.0), (-16.0, 38.5)),
    )
    n = len(edge)
    u0, v0, u1, v1 = HALL_PIT
    hole = [in_hall(u, v) for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]
    pts = [Vector(p) for p, _ in edge] + [Vector(p) for p in hole]
    along = unit(WALL_E - WALL_BEND)
    away = V(along[1], -along[0], 0)

    def height(p):
        """The ground, but a little higher in front of the wall; the step is inside the wall."""
        q = V(p[0], p[1], 0) - WALL_BEND
        s = min(1.0, max(0.0, float(q @ along) / 72.5))
        return (
            WALL_FOOT[0] + (WALL_FOOT[1] - WALL_FOOT[0]) * s if q @ away > 0.1 and p[0] > -10 else ground(*p)
        )

    for s in np.linspace(0, 1, 13):
        for o in (0.3, -0.3):
            p = WALL_BEND + (WALL_E - WALL_BEND) * s + away * o
            pts.append(Vector(p[:2]))
    pts += [Vector((x, y)) for x in np.arange(-44, 76, 6.0) for y in np.arange(54, 162, 9.0)]
    lines = [(i, (i + 1) % n) for i in range(n)] + [(n + i, n + (i + 1) % 4) for i in range(4)]
    # closer points where the ground starts and stops falling, so that slabs and feet meet it
    pts += [Vector((x, y)) for x in (8.0, 11.0, 14.0) for y in np.arange(57.5, 120, 3.0)]
    P, _, F, *_ = delaunay_2d_cdt(pts, lines, [list(range(n))], 1, 1e-4)
    a = math.radians(HALL_YAW)

    def open_pit(f):
        c = sum((P[i] for i in f), Vector((0, 0))) / len(f) - Vector(HALL_O[:2])
        u, v = c[0] * math.cos(a) + c[1] * math.sin(a), c[1] * math.cos(a) - c[0] * math.sin(a)
        return u0 < u < u1 and v0 < v < v1

    K.mat("pad").add([(p[0], p[1], height(p)) for p in P], [tuple(f) for f in F if not open_pit(f)])
    rings = []
    for t in (0, 0.2, 0.4, 0.6, 0.8, 1):  # rounded at the top and at the foot
        h = (1 + math.cos(math.pi * t)) / 2
        for p, q in edge:
            x, y = p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t
            rings.append((x, y, height(p) * h - 0.03 * t))
    K.add(
        rings,
        [
            (j * n + i, j * n + n + i, j * n + n + (i + 1) % n, j * n + (i + 1) % n)
            for j in range(5)
            for i in range(n)
        ],
    )


HALL_LEVELS = (8.65, 7.35, 6.05)  # beam axes of the west rack


def hall_post(K, u, v, top, foot, levels):
    """Column of the pipe hall: I section with a cap plate, a splice with long studs below every beam level
    and, if it stands on the ground, an anchored foot on a low plinth. The splices are from ground photos."""
    low = YARD + 0.34 if foot else levels[-1] - 0.42
    K.mat("black").ibeam((u, v, low), (u, v, top), 0.28, 0.3)
    farmparts.cap_plate(K, (u, v, top))
    for z in levels:
        farmparts.splice_plate(K, (u, v, z - 0.31), w=0.42, long=True)
    if foot:
        K.mat("conc")
        parts.rbox(K, (u, v, YARD + 0.1), (0.72, 0.72, 0.42), 0.03)
        steelwork.column_foot(K, (u, v, YARD + 0.31))
    else:
        farmparts.cap_plate(K, (u, v, low), (1, 0, 0), (0, 0, -1), w=0.34)


def hall_beam(K, a, b, w, h):
    """Beam of the hall between two columns, with a bolted end plate at both ends."""
    a, b = V(*a), V(*b)
    K.mat("black").ibeam(a, b, w, h)
    for p, d in ((a, b - a), (b, a - b)):
        steelwork.end_plate(K, p, d, k=h / 0.34, w=0.2, h=0.34, rows=3)


def hall_frame(K, west, width, modules, top, levels):
    """Rack made of modules: each is a list of (v, stands on the ground). west(v) = u of the west columns."""
    for m in modules:
        for v, foot in m:
            for u in (west(v), west(v) + width):
                hall_post(K, u, v, top, foot, levels)
            for z in levels:
                hall_beam(K, (west(v) + 0.15, v, z), (west(v) + width - 0.15, v, z), 0.2, 0.34)
        for (a, _), (b, _) in zip(m, m[1:]):
            for u in (0, width):
                for z in levels:
                    hall_beam(K, (west(a) + u, a + 0.15, z), (west(b) + u, b - 0.15, z), 0.2, 0.34)


def hall_joint(K, c, d, r):
    """Joint in a line of the hall: square hubs on the thin high-pressure lines, round flanges on others."""
    if r < 0.075:
        farmparts.hub_joint(K, c, d, k=r / 0.05)
    else:
        flange(K, c, d, r)


def hall_lane(K, line, o, z, r, v0, v1, rows, beam, n=0, gaps=(), down=None, ends=(True, True)):
    """One pipe along a rack, o across it from line(v), from v0 to v1 at height z. It lies on or hangs below
    the cross beams (axis height `beam`) that stand at the places `rows`. gaps = where the racks' modules
    meet, each with a joint; down = height of the ground where the north end goes down, else both ends are
    closed unless `ends` says that something else joins there. n only staggers the joints."""
    p, q = V(line(v0) + o, v0, z), V(line(v1) + o, v1, z)
    d = unit(q - p)
    K.mat("bareF")
    if down is None:
        K.tube(p, q, r, farmparts.sides(r))
    else:
        K.pipe([p, q, V(q[0], q[1], down - 0.02)], r)
        farmparts.ground_collar(K, (q[0], q[1], down), k=r / 0.1)
    if ends[0]:
        blind(K, p, -d, r)
    if ends[1] and down is None:
        blind(K, q, d, r)
    up = 1 if z > beam else -1
    gap = abs(z - beam) - 0.17 - r
    for v in rows:  # clamps on the cross beams, on blocks where the pipe does not touch them
        if not v0 + 0.1 < v < v1 - 0.1:
            continue
        c = V(line(v) + o, v, z)
        if r > 0.09 and up > 0:
            farmparts.stool(K, c, d, k=r / 0.1, h=max(0.135, round((r + gap) / r / 0.05) * 0.005))
            continue
        farmparts.pipe_clamp(K, c, d, (0, 0, up), k=r / 0.1)
        if gap > 0.21 * r:
            low, high = 1.2 * r, r + gap
            K.mat("black").cbox(c - UP * up * (low + high) / 2, (0.09, 0.09, high - low + 0.004))
    for v in gaps:
        w = v + 0.16 * (n % 3 - 1)
        if v0 + 0.3 < w < v1 - 0.3:
            hall_joint(K, (line(w) + o, w, z), d, r)
    K.mat("bareF")
    for v in np.arange(v0 + 1.7 + 0.61 * (n % 4), v1 - 1, 6.1):
        if min((abs(v - g) for g in (*gaps, *rows)), default=1) > 0.35:
            weld(K, (line(v) + o, v, z), d, r)


def hall_comb(K, feet, bars, posts):
    """Holds a row of upright pipes: a rail between two posts at each height of `bars`, with a clamp round
    every pipe. feet = (u, v, r) of the pipes, which stand in one row; posts = places of the two posts."""
    a, b = V(*posts[0], 0), V(*posts[1], 0)
    d = unit(b - a)
    side = V(-d[1], d[0], 0)
    if (V(*feet[0][:2], 0) - a) @ side < 0:
        side = -side
    for p in (a, b):
        farmparts.post(K, p, YARD, YARD + max(bars) + 0.12, 0.08)
    for h in bars:
        K.mat("black").beam(a + UP * (YARD + h), b + UP * (YARD + h), 0.05, 0.06)
        for u, v, r in feet:
            c = V(u, v, YARD + h)
            gap = (c - a) @ side - r
            low = 1.2 * r
            farmparts.pipe_clamp(K, c, UP, side, k=r / 0.1)
            if gap - 0.025 > 0.2 * r:
                K.mat("black").cbox(c - side * (low + gap + r) / 2, (0.06, 0.06, 0.05))


def hall_header(K, line, end, z, r, o0, o1, foot, taps, v0):
    """Collecting pipe across a rack in front of the ends of its lines: closed at o0, at o1 it turns down
    into the ground at `foot`. taps = (offset, radius) of the lines that end on it; each has a valve at v0
    or a little behind it."""
    a, b = V(line(end) + o0, end, z), V(*foot, z)
    K.mat("bareF").pipe([a, b, V(*foot, YARD - 0.02)], r)
    blind(K, a, a - b, r)
    farmparts.ground_collar(K, (*foot, YARD), k=r / 0.1)
    flange(K, (*foot, YARD + 0.75), UP, r)
    flange(K, (*foot, z - 1.3), UP, r)
    for i, (o, q) in enumerate(taps):
        c = V(line(end) + o, end, z)
        K.mat("castG").lathe(c + V(0, r * 0.8, 0), c + V(0, r + 0.06, 0), [(0, q * 1.7), (1, q)], 14)
        v = v0 + 0.36 * (i % 2)
        kind = i % 4
        p, d = (line(v) + o, v, z), unit(V(line(v + 1) - line(v), 1, 0))
        if kind == 1:
            farmparts.air_valve(K, p, d, k=q / 0.03 * 0.8, m="blue" if i % 3 else "orange", along=True)
        else:
            farmparts.hub_valve(K, p, d, k=q / 0.05, m=("yellow", "", "driveF", "red")[kind])


def west_line(v):
    """u of the west columns of the west rack."""
    return 2.12 + 0.028 * (v - 14.2)


def east_line(v):
    """u of the west columns of the east rack."""
    return 17.2 + 0.0434 * (v - 2.83)


def hall_wall(K):
    """Galvanised steel wall south of the pipe hall: plates on the south face, close ribs on the north face,
    six posts, each with a strut down to the ground on the pit side. Posts, caps and struts are measured."""
    posts, top = (0.0, 5.45, 7.23, 12.68, 17.15, 21.5), 8.5
    K.mat("grey")
    for a, b in zip((-0.3, *posts[1:]), (*posts[1:-1], 21.8)):
        for z0, z1 in ((YARD, 4.2), (4.2, 6.3), (6.3, 8.4)):
            K.box((a + 0.012, -0.36, z0 + 0.012), (b - 0.012, -0.28, z1 - 0.012))
    K.mat("steelD").box((-0.3, -0.28, YARD), (21.8, -0.24, 8.38))
    K.mat("grey")
    for a, b in zip(posts, posts[1:]):
        for z in np.arange(YARD + 0.25, 8.4, 0.27):
            K.beam((a, -0.16, z), (b, -0.16, z), 0.16, 0.11)
    for u in posts:
        K.ibeam((u, 0.0, YARD), (u, 0.0, top), 0.36, 0.42)
        K.cbox((u, 0.0, top + 0.02), (0.56, 0.56, 0.05))
        end = {5.45: 4.3, 17.15: 3.7}.get(u, 5.5)  # two are steeper: columns stand behind them
        K.ibeam((u, 0.2, 6.55), (u, end, YARD + 0.12), 0.3, 0.3)
        K.cbox((u, end + 0.05, YARD + 0.03), (0.6, 0.7, 0.06))
        for i in (-0.22, 0.22):
            for j in (-0.27, 0.27):
                K.tube((u + i, end + 0.05 + j, YARD), (u + i, end + 0.05 + j, YARD + 0.13), 0.03, 6)
        for z in np.arange(YARD + 0.6, 8.3, 0.54):  # bolts through the flange next to the ribs
            for s in (-0.13, 0.13):
                K.tube((u + s, 0.2, z), (u + s, 0.245, z), 0.022, 6)


WEST_GAPS = (13.0, 24.55, 32.88)  # between the modules of the west rack
EAST_GAPS = (11.55, 21.25, 33.15)
CROSS_THICK = (20.9, 21.76, 22.62, 23.38, 24.3, 25.75, 26.35, 26.92)  # v of the lines between the racks
CROSS_THIN = (28.3, 29.35, 30.3, 31.25, 32.5, 33.15, 34.1, 34.95, 35.55, 36.6, 37.8)
BRIDGE_V = (16.66, 17.26, 17.71, 18.16, 18.61, 19.06)  # clear of the columns at both ends


def west_rack(K):
    """Western rack of the pipe hall. Columns, levels and the long line on its top are measured. The lines on
    and under the beams follow ground photos of its west side: how many there are and how they lie. Which of
    them joins which, and that they end in the ground north and south of the rack, is a guess."""
    main = [
        [(14.2, False), (17.0, True), (20.25, False), (23.7, True)],
        [(25.4, True), (28.85, False), (32.05, True)],
        [(33.7, True), (36.95, False), (40.3, True)],
    ]
    hall_frame(K, west_line, 3.32, main, 9.68, HALL_LEVELS)
    hall_frame(K, lambda v: 0.55, 4.85, [[(5.3, True), (8.6, False), (11.8, True)]], 9.68, HALL_LEVELS)
    a, b, c = HALL_LEVELS
    rows = (5.3, 8.6, 11.8, *(v for m in main for v, _ in m))
    line = west_line
    # thin lines under the three levels: from a collecting pipe in the south to a row of drops in the north
    under = (
        (a - 0.26, a, [(0.85 + 0.19 * i, (0.05, 0.04, 0.045)[i % 3]) for i in range(12)], 41.5, 3.55),
        (
            b - 0.26,
            b,
            [(o, 0.05 - 0.01 * (i % 2)) for i, o in enumerate((0.5, 0.8, 1.1, 1.4, 1.7, 2.3, 2.9))],
            41.15,
            3.25,
        ),
        (c - 0.26, c, [(0.6 + 0.42 * i, (0.06, 0.05)[i % 2]) for i in range(6)], 40.85, 2.95),
    )
    for k, (z, beam, lanes, north, south) in enumerate(under):
        feet = []
        for i, (o, r) in enumerate(lanes):
            hall_lane(K, line, o, z, r, south, north, rows, beam, i, WEST_GAPS, YARD, (False, False))
            u = line(north) + o
            feet.append((u, north, r))
            h = 1.0 + 0.42 * (i % 2)
            m = ("yellow", "driveF", "red")[(i // 2 + k) % 3]
            farmparts.hub_valve(K, (u, north, YARD + h), UP, (0, 1, 0), k=r / 0.05, m=m)
        w = north - (0.175 if k else 0.17)
        ends = (line(w) + 0.15, w), (line(w) + 3.2, w)
        hall_comb(K, feet, (2.2 + 0.12 * k,), ends)
        foot = (line(3.4) - 0.16 + 0.26 * (2 - k), south)
        hall_header(K, line, south, z, 0.09, lanes[-1][0] + 0.28, 0, foot, lanes, 4.3)
    # large lines on the two lower levels, closed at both ends and tapped on the way
    for z, beam, lanes in (
        (b + 0.31, b, ((0.95, 0.12, 4.75), (1.5, 0.12, 4.95), (2.6, 0.13, 16.32))),
        (c + 0.35, c, ((0.5, 0.12, 4.7), (1.15, 0.12, 4.9), (2.0, 0.15, 4.7), (2.6, 0.16, 4.9))),
    ):
        for i, (o, r, south) in enumerate(lanes):
            hall_lane(K, line, o, z, r, south, 40.62, rows, beam, i, WEST_GAPS, None, (False, False))
            for v, s in ((south, -1), (40.62, 1)):
                farmparts.header_end(K, (line(v) + o, v, z), (0.028 * s, s, 0), k=r / 0.1)
            for v in (10.2 + 0.5 * i, 30.6 + 0.4 * i, 38.7 - 0.3 * i):  # stencilled marks, gauges and vents
                farmparts.pipe_label(K, (line(v) + o, v, z), (0.028, 1, 0), (-1, 0, 0.6), k=r / 0.1, w=0.2)
            v = 35.2 + 0.5 * i
            parts.gauge(K, (line(v) + o, v, z + r - 0.01), (-1, 0, 0), k=0.85)
            v = 22.0 + 0.55 * i
            farmparts.tap(K, (line(v) + o, v, z + r), UP, (0, 1, 0), k=0.9)
            v = 26.3 + 0.4 * i
            farmparts.tap(K, (line(v) + o, v, z - r), -UP, (0, 1, 0), k=0.9)
    # long line on the top: from the ground at the west face over to the bridge; a branch runs south
    top, r = a + 0.35, 0.11
    K.mat("bareF").pipe(
        [(2.42, 35.7, YARD - 0.02), (2.42, 35.7, top), (5.3, 35.6, top), (5.2035, 18.52, top)], r
    )
    farmparts.ground_collar(K, (2.42, 35.7, YARD), k=1.1)
    for p, d in (((4.6, 35.62, top), X), ((5.275, 32.9, top), V(0, 1, 0)), ((5.235, 24.5, top), V(0, 1, 0))):
        flange(K, p, d, r)
    flange(K, (2.42, 35.7, YARD + 0.8), UP, r)
    parts.gate_valve(K, (2.42, 35.7, YARD + 1.5), UP, (-1, 0, 0), k=1.1, wheel="red")
    for v in rows:
        if v < 17.5:
            continue
        if v < 35:
            farmparts.stool(K, (5.2 + 0.1 * (v - 17.9) / 17.7, v, top), (0.005, 1, 0), k=1.1, h=0.165)
    q = V(line(35.6) + 0.5, 35.69, top)
    K.mat("castG").lathe(q - V(0, 0.08, 0), q - V(0, 0.24, 0), [(0, 0.12), (0.5, 0.105), (1, 0.09)], 18)
    far = V(1.5, 4.45, 0)
    K.mat("bareF").pipe(
        [q - V(0, 0.2, 0), (line(4.45) + 0.5, 4.45, top), far + UP * top, far + UP * (YARD - 0.02)], 0.09
    )
    farmparts.ground_collar(K, far + UP * YARD, k=0.9)
    flange(K, far + UP * (YARD + 0.8), UP, 0.09)
    hand_valve(K, q - V(0.02, 0.75, 0), (0.028, 1, 0), 0.09, "red")
    for v in rows:
        if v < 35:
            farmparts.stool(K, (line(v) + 0.5, v, top), (0.028, 1, 0), k=0.9, h=0.195)
    for v in WEST_GAPS:
        flange(K, (line(v) + 0.5, v, top), (0.028, 1, 0), 0.09)
    # hairpins: from the large lines of the lowest level up over the second one and down to the ground
    for v, o, out, jog in (
        (5.75, 2.6, 5.95, 0.0),
        (6.2, 2.0, 5.95, 0.0),
        (9.0, 2.6, 6.35, 0.9),
        (11.3, 2.6, 5.95, 0.9),
        (13.2, 2.6, 6.35, 0.9),
        (14.7, 2.6, 5.95, 0.85),
        (19.85, 2.0, 5.95, 0.65),
        (27.9, 2.0, 6.2, -0.75),
    ):
        w, z = line(v) + o, c + 0.35
        r = 0.1
        way = [(w, v, z), (w, v, 8.0), (out, v, 8.0)]
        way += [(out, v, 4.6), (out, v + jog, 4.6)] if jog else []
        way.append((out, v + jog, YARD - 0.02))
        K.mat("bareF").pipe(way, r)
        K.mat("castG").lathe((w, v, z + 0.11), (w, v, z + 0.26), [(0, 0.16), (0.4, 0.125), (1, 0.1)], 18)
        flange(K, (w, v, z + 0.37), UP, r)
        flange(K, (out, v, 6.3), UP, r)
        farmparts.tap(K, (w + 0.5, v, 8.0 + r), UP, (0, 1, 0), k=0.8, valve=False)
        farmparts.ground_collar(K, (out, v + jog, YARD))
        parts.gate_valve(K, (out, v + jog, YARD + 1.25), UP, X, k=0.9, wheel="red")
        farmparts.tap(K, (out + r, v + jog, YARD + 0.72), X, UP, k=0.9)
    # thin drops on the east side: four from the second level, four from the large line above them
    b0, b1 = b - 0.26, b + 0.31
    for v, o, z, out in (
        *((v, 2.9, b0, 6.15) for v in (6.75, 7.2, 7.7, 8.15)),
        *((v, 1.5, b1, 5.95) for v in (9.62, 9.97, 10.32, 10.67)),
    ):
        w, r = line(v) + o, 0.045
        K.mat("bareF").pipe([(w, v, z), (out, v, z), (out, v, YARD - 0.02)], r)
        if o > 2:
            farmparts.hub_tee(K, (w, v, z), (0, 1, 0), X, k=1.0)
        else:
            K.mat("castG").lathe((w + 0.11, v, z), (w + 0.2, v, z), [(0, 0.075), (1, 0.046)], 14)
            farmparts.hub_joint(K, (w + 0.3, v, z), X, k=0.9)
        farmparts.hub_valve(K, (out, v, YARD + 1.0), UP, X, k=0.9, m="driveF" if o > 2 else "yellow")
        farmparts.ground_collar(K, (out, v, YARD), k=0.45)
    for vs, u in (((6.75, 7.2, 7.7, 8.15), 6.15), ((9.62, 9.97, 10.32, 10.67), 5.95)):
        ends = (u + 0.13, vs[0] - 0.2), (u + 0.13, vs[-1] + 0.2)
        hall_comb(K, [(u, v, 0.045) for v in vs], (1.7,), ends)


def hall_crossing(K):
    """Line of posts between the two racks and the parallel pipes that cross over it from the west rack to the
    valves in front of the east rack. Post feet and the number of pipes are measured. The valves follow
    ground photos of the same make; what lies below them is a guess."""
    for u, vs in ((10.0, (24.9, 30.0, 30.9, 36.0, 36.9, 41.5)), (14.35, (30.9, 36.2, 41.4))):
        for v in vs:
            hall_post(K, u, v, 7.05, True, (6.55, 5.3))
        for a, b in zip(vs, vs[1:]):
            for z in (6.55, 5.3):
                hall_beam(K, (u, a + 0.15, z), (u, b - 0.15, z), 0.18, 0.3)
    hall_beam(
        K, (10.0, 19.56, 6.55), (10.0, 24.75, 6.55), 0.18, 0.3
    )  # carries the first lines, from the bridge
    a, b, _ = HALL_LEVELS
    # thick lines: from the large line on the second level over the edge beam, then down to their valves
    r, z, u = 0.11, 6.7 + 0.13, 11.75
    for i, v in enumerate(CROSS_THICK):
        w, y = west_line(v) + 2.6, b + 0.31
        x = w + 1.35
        K.mat("bareF").pipe([(w, v, y), (x, v, y), (x, v, z), (u, v, z), (u, v, 5.0)], r)
        K.mat("castG").lathe((w + 0.12, v, y), (w + 0.24, v, y), [(0, 0.17), (0.4, 0.135), (1, r)], 18)
        flange(K, (w + 0.95, v, y), X, r)
        flange(K, (x + 0.75, v, z), X, r)
        farmparts.pipe_clamp(K, (10.0, v, z), X, k=1.1)
        farmparts.pipe_label(K, (8.3 + 0.2 * (i % 3), v, z), X, (0, -0.5, 1), k=1.1, w=0.18)
        farmparts.tap(K, (x + 1.5, v, z - r), -UP, X, k=0.8, valve=False)
        weld(K, (u, v, 5.3), UP, r)
        farmparts.cross_foot(K, (u, v, YARD), thick=True)
        farmparts.hall_station(K, (u, v, YARD + 1.55), (0, 1, 0))
        flange(K, (u, v, YARD + 2.45), UP, r)
    # thin lines: from the lines under the top level, through a valve, over the second level and down
    r, z, u = 0.05, 6.7 + 0.07, 15.05
    for i, v in enumerate(CROSS_THIN):
        w, y = west_line(v) + 0.85 + 0.19 * 11, a - 0.26
        x = west_line(v) + 3.66
        K.mat("bareF").pipe([(w, v, y), (w, v, 7.87), (x, v, 7.87), (x, v, z), (u, v, z), (u, v, 5.0)], r)
        farmparts.hub_tee(K, (w, v, y), (0.028, 1, 0), -UP, k=0.9)
        farmparts.hub_valve(K, (w, v, y - 0.29), UP, X, k=0.8, m=("yellow", "driveF", "red")[i % 3])
        farmparts.hub_joint(K, (x + 0.55, v, z), X)
        rows = (10.0, 14.35) if v > 30.8 else (10.0,)
        for q in rows:
            farmparts.pipe_clamp(K, (q, v, z), X, k=0.5)
        farmparts.hub_joint(K, (12.2, v, z), X)
        farmparts.cross_foot(K, (u, v, YARD), thick=False)
        farmparts.hall_station(K, (u, v, YARD + 1.55), (0, -1, 0), k=0.5, m="driveF", size=1.3)
        farmparts.hub_joint(K, (u, v, YARD + 2.45), UP)
    # low black skids that carry the valves: rails on posts, cross bars, headers, drain, air line, cable tray
    for u0, u1, v0, v1, main, drain, air, tray, size, taps in (
        (13.6, 15.9, 28.0, 39.4, 13.98, 15.62, 15.325, 15.9, 0.09, CROSS_THIN),
        (10.7, 13.2, 20.3, 27.5, 12.85, 10.98, 11.29, 10.7, 0.12, CROSS_THICK),
    ):
        for q, m in ((u0, 1), (u1, -1)):
            K.mat("black").beam((q, v0, YARD + 0.15), (q, v1, YARD + 0.15), 0.16, 0.24)
            K.beam((q, v0, YARD + 1.0), (q, v1, YARD + 1.0), 0.08)
            for v in np.linspace(v0, v1, 6):
                farmparts.post(K, (q, v, 0), YARD, YARD + 1.04, 0.09)
                farmparts.rib(K.mat("black"), (q + 0.045 * m, v, YARD + 0.27), V(m, 0, 0), UP, 0.14, 0.2)
        K.mat("black")
        bars = np.arange(v0, v1 + 0.1, 0.8)
        for v in bars:
            K.beam((u0, v, YARD + 0.2), (u1, v, YARD + 0.2), 0.08, 0.1)
        for q, r, h, end in ((main, size, 0.45, 0.75), (drain, 0.028, 0.32, 0.45)):
            p = [(q, v0 - 0.35, YARD + h), (q, v1 + end, YARD + h), (q, v1 + end, YARD - 0.02)]
            K.mat("bareF").pipe(p, r, 14)
            blind(K, p[0], (0, -1, 0), r)
            farmparts.ground_collar(K, (q, v1 + end, YARD), k=r / 0.1)
            for v in bars[1:-1:2]:
                K.mat("steelD").cbox((q, v, YARD + (0.25 + h - 1.2 * r) / 2), (0.1, 0.08, h - 1.2 * r - 0.25))
                farmparts.pipe_clamp(K, (q, v, YARD + h), (0, 1, 0), k=r / 0.1)
        for v in (v0 + 0.1, v1 - 0.1):
            flange(K, (main, v, YARD + 0.45), (0, 1, 0), size)
        parts.gauge(K, (main, v0 - 0.12, YARD + 0.45 + size - 0.01), (0, -1, 0))
        farmparts.air_line(K, air, v0 - 0.1, v1 + 0.2, taps, YARD)
        length = v1 - v0 + 0.3
        steelwork.cable_tray(K, (tray, v0 - 0.2, YARD + 1.05), (0, 1, 0), length=round(length, 1), w=0.2)
        q = V(tray, v0 - 0.35, 0)  # the tray's cables go into a box and from there underground
        farmparts.post(K, q + V(0, -0.14, 0), YARD, YARD + 1.5, 0.07)
        box = q + V(0, -0.105, 0) + UP * (YARD + 0.72)
        parts.junction_box(K, box, (0, 1, 0), k=0.6, m="grey", glands=3)
        box = farmparts.gutter(K, box, (0, 1, 0), 0.6, 3)
        K.tube(box, (box[0], box[1], YARD - 0.02), 0.02, 12)
        farmparts.ground_collar(K, (box[0], box[1], YARD), k=0.2)
        K.mat("zinc")
        parts.bent(
            K,
            [(tray, v0 - 0.12, YARD + 1.1), (tray, v0 - 0.29, YARD + 1.1), (tray, v0 - 0.29, YARD + 0.95)],
            0.02,
            0.07,
            8,
        )


def east_rack(K):
    """Eastern rack of the pipe hall, lower than the western one, with its valve stands and vents. Columns and
    beam levels are measured; which pipe joins which is a guess."""
    lv = (7.72, 6.5)
    modules = [
        [(4.6, True), (7.3, False), (10.0, True)],
        [(13.1, False), (16.4, True), (19.6, False)],
        [(22.9, False), (24.6, True), (28.0, False), (31.4, True)],
        [(34.9, False), (38.6, True)],
    ]
    hall_frame(K, east_line, 3.45, modules, 8.4, lv)
    rows = [v for m in modules for v, _ in m]
    line = east_line
    for k, (z, beam, lanes, north, south, first, foot) in enumerate(
        (
            (
                lv[0] - 0.25,
                lv[0],
                [(0.95 + 0.24 * i, (0.05, 0.04, 0.06)[i % 3]) for i in range(10)],
                40.1,
                3.5,
                0.65,
                (20.85, 3.5),
            ),
            (
                lv[1] - 0.25,
                lv[1],
                [(0.6 + 0.42 * i, (0.06, 0.05)[i % 2]) for i in range(7)],
                39.75,
                3.2,
                3.4,
                (17.56, 3.2),
            ),
        )
    ):
        feet = []
        for i, (o, r) in enumerate(lanes):
            hall_lane(K, line, o, z, r, south, north, rows, beam, i, EAST_GAPS, YARD, (False, False))
            u = line(north) + o
            feet.append((u, north, r))
            m = ("driveF", "yellow", "red")[(i // 2 + k) % 3]
            farmparts.hub_valve(K, (u, north, YARD + 1.0 + 0.42 * (i % 2)), UP, (0, 1, 0), k=r / 0.05, m=m)
        w = north - 0.175
        hall_comb(K, feet, (2.2 + 0.12 * k,), ((line(w) + 0.35, w), (line(w) + 3.35, w)))
        hall_header(K, line, south, z, 0.09, first, 0, foot, lanes, 3.95 if k else 3.92)
    # large lines on the lower level
    z = lv[1] + 0.33
    for i, (o, r) in enumerate(((0.55, 0.15), (1.3, 0.12), (2.4, 0.15))):
        north, south = 39.0, 4.05
        vents = (i == 2, i == 0)  # north and south end that go over into a vent
        hall_lane(K, line, o, z, r, south, north, rows, lv[1], i, EAST_GAPS, None, (False, False))
        for v, s, vent in ((north, 1, vents[0]), (south, -1, vents[1])):
            if not vent:
                farmparts.header_end(K, (line(v) + o, v, z), (0.0434 * s, s, 0), k=r / 0.1)
                continue
            p, d = V(line(v) + o, v, z), unit(V(0.0434 * s, s, 0))
            K.mat("castG").lathe(
                p, p + d * 0.24, [(0, r), (0.15, r), (0.45, 0.115), (0.8, 0.074), (1, 0.07)], 20
            )
            if s > 0:
                way = [
                    (22.45, v + 0.62, z),
                    (22.45, v + 0.62, 9.1),
                    (22.95, v + 0.72, 9.1),
                    (23.07, v + 0.75, 8.8),
                ]
                way = [p + d * 0.2, (p[0] + 0.03, v + 0.62, z), *way]
            else:
                way = [
                    p + d * 0.2,
                    (17.75, 2.75, z),
                    (17.75, 2.75, 9.0),
                    (18.25, 2.85, 9.0),
                    (18.37, 2.87, 8.7),
                ]
            K.mat("bareF").pipe(way, 0.07)
            q = V(*way[-3])
            flange(K, (q[0], q[1], 7.6), UP, 0.07)
            K.mat("bareF").lathe(
                way[-1],
                V(*way[-1]) + unit(V(*way[-1]) - V(*way[-2])) * 0.09,
                [(0, 0.07), (0.4, 0.09), (1, 0.095)],
                18,
                False,
            )
        for v in (12.4 + 0.4 * i, 29.4 + 0.5 * i):
            farmparts.pipe_label(K, (line(v) + o, v, z), (0.0434, 1, 0), (-1, 0, 0.6), k=r / 0.1, w=0.2)
        v = 26.6 + 0.4 * i
        parts.gauge(K, (line(v) + o, v, z + r - 0.01), (1, 0, 0), k=0.85)
        v = 30.2 + 0.4 * i
        farmparts.tap(K, (line(v) + o, v, z - r), -UP, (0, 1, 0), k=0.9)
    K.mat("black").beam((22.05, 38.75, 6.52), (22.6, 39.62, 6.52), 0.08)  # bracket of the northern vent
    K.beam((21.95, 38.75, 6.52), (22.12, 38.75, 6.52), 0.08)
    # two lines that come up at the south-east corner and run north on the top; the first one drops onto the
    # line below it, the second runs to the north end
    top = lv[0] + 0.17
    for v, o, r, end in ((3.75, 0.55, 0.17, 22.0), (4.2, 1.3, 0.13, 38.9)):
        z = top + r + 0.03
        way = [(22.3, v, YARD - 0.02), (22.3, v, z), (line(v) + o, v, z), (line(end) + o, end, z)]
        if end < 30:
            way.append((line(end) + o, end, lv[1] + 0.33))
            K.mat("castG").lathe((*way[-1][:2], 7.0), (*way[-1][:2], 7.14), [(0, 0.22), (1, r)], 20)
            flange(K, (*way[-1][:2], 7.32), UP, r)
        K.mat("bareF").pipe(way, r)
        farmparts.ground_collar(K, (22.3, v, YARD), k=r / 0.1)
        flange(K, (22.3, v, YARD + 0.9), UP, r)
        flange(K, (22.3, v, 6.4), UP, r)
        if end > 30:
            farmparts.header_end(K, way[-1], (0.0434, 1, 0), k=r / 0.1)
        for q in rows:
            if q < end - 0.4:
                farmparts.stool(K, (line(q) + o, q, z), (0.0434, 1, 0), k=r / 0.1, h=0.135)
        for q in EAST_GAPS:
            if q < end - 0.9:
                flange(K, (line(q) + o, q, z), (0.0434, 1, 0), r)
    # third line on the top: pipes leave it as an inverted U and come down on the west side
    r, o = 0.13, 2.6
    z = top + r + 0.03
    hall_lane(K, line, o, z, r, 5.2, 38.9, rows, lv[0], 1, EAST_GAPS, None, (False, False))
    for v, s in ((5.2, -1), (38.9, 1)):
        farmparts.header_end(K, (line(v) + o, v, z), (0.0434 * s, s, 0), k=r / 0.1)
    for v, r in ((7.75, 0.09), (15.2, 0.11), (20.6, 0.11), (24.05, 0.11), (26.0, 0.11), (33.0, 0.09)):
        a, b = line(v) + o, line(v) - 0.45
        K.mat("bareF").pipe([(a, v, z), (a, v, 9.0), (b, v, 9.0), (b, v, YARD - 0.02)], r)
        K.mat("castG").lathe((a, v, z + 0.1), (a, v, z + 0.22), [(0, r * 1.5), (0.4, r * 1.2), (1, r)], 18)
        flange(K, (a, v, z + 0.4), UP, r)
        flange(K, (b, v, 5.2), UP, r)
        farmparts.tap(K, (a - 0.7, v, 9.0 + r), UP, X, k=0.9)
        parts.gate_valve(K, (b, v, YARD + 1.35), UP, (-1, 0, 0), k=r / 0.1, wheel="red")
        farmparts.tap(K, (b - r, v, YARD + 0.8), -X, UP, k=0.9)
        farmparts.ground_collar(K, (b, v, YARD), k=r / 0.1)
    # two goalpost stands east of the rack: hoses hang from the outer line of the lower level over them, each
    # goes on as a pipe with a valve into the ground; a grey box and a white four-part cabinet
    x = line(24) + 0.6 + 0.42 * 6
    for a, b in (((21.95, 23.05), (21.85, 24.75)), ((22.0, 25.9), (22.15, 27.2))):
        a, b = V(*a, 0), V(*b, 0)
        for p in (a, b):
            farmparts.post(K, p, YARD, YARD + 2.55, 0.14)
        K.mat("black")
        for z in (4.6, 3.5):
            K.beam(a + UP * z, b + UP * z, 0.12)
        for t in (0.22, 0.76):
            p = a + (b - a) * t
            x, y, z = line(p[1]) + 0.6 + 0.42 * 6, p[1], lv[1] - 0.25
            K.mat("bareF").tube((x, y, z), (21.76, y, z), 0.035, 12)
            farmparts.hub_joint(K, (x + 0.2, y, z), X, k=0.7)
            q = p + V(0.12, 0, 0)
            farmparts.hose(
                K, [(21.75, y, z), (21.93, y, z), q + UP * 5.5, q + UP * 4.15], 0.035, 0.18, "pipeB"
            )
            K.mat("bareF").tube(q + UP * 4.17, q + UP * (YARD - 0.02), 0.035, 12)
            farmparts.hub_joint(K, q + UP * 4.0, UP, k=0.7)
            farmparts.hub_valve(K, q + UP * 3.1, UP, X, k=0.8, m="red" if t < 0.5 else "yellow")
            farmparts.pipe_clamp(K, q + UP * 3.5, UP, X, k=0.35)
            K.mat("black").cbox(q + V(-0.058, 0, 3.5), (0.035, 0.08, 0.06))
            farmparts.ground_collar(K, q + UP * YARD, k=0.35)
    farmparts.post_cabinet(K, (22.45, 23.35, YARD), X, w=0.4, d=0.2, h=0.6, up=0.7, m="grey")
    for v in (26.2, 26.84):
        farmparts.post_cabinet(K, (22.75, v, YARD), X, w=0.6, d=0.26, h=0.75, up=0.9, m="grey", posts=2)
    K.mat("white")
    for v in (23.5, 24.8, 26.25, 27.8):  # bollards
        K.lathe((23.85, v, YARD), (23.85, v, YARD + 1.05), [(0, 0.075), (0.97, 0.075), (1, 0.045)], 14)


def hall_bridge(K):
    """Two-level cross bridge over the pit's north end, between the racks. Its four column pairs are measured
    on the north side, the south side is set by the pit; what its lines join is a guess."""
    us, lv = (7.55, 10.84, 14.06, 17.0), (7.9, 6.6)
    for v in (16.1, 19.45):
        for u in us:
            hall_post(K, u, v, 9.05, True, lv)
        for a, b in zip(us, us[1:]):
            for z in lv:
                hall_beam(K, (a + 0.15, v, z), (b - 0.15, v, z), 0.2, 0.34)
    for u in us:
        for z in (8.72, *lv):
            hall_beam(K, (u, 16.25, z), (u, 19.3, z), 0.2, 0.34)
    # the long line of the west rack goes over to the first line on the east rack
    top, v, r = HALL_LEVELS[0] + 0.35, 17.9, 0.11
    e = east_line(v) + 0.55
    K.mat("bareF").pipe([(5.2035, 18.52, top), (5.2, v, top), (e, v, top), (e, v, 8.12)], r)
    K.mat("castG").lathe((e, v, 8.25), (e, v, 8.4), [(0, 0.17), (0.5, 0.13), (1, r)], 18)
    flange(K, (e, v, 8.56), UP, r)
    for u in us:
        farmparts.stool(K, (u, v, top), X, k=1.1, h=0.165)
    for u in (9.1, 15.5):
        flange(K, (u, v, top), X, r)
    flange(K, (5.2035, 18.52, top), (0, 1, 0), r)
    hand_valve(K, (12.4, v, top), X, 0.11, "red")
    b, c = HALL_LEVELS[1] + 0.31, HALL_LEVELS[2] + 0.35
    # upper six: from the large line of the second level to the outer line of the east rack
    for k, v in enumerate(BRIDGE_V):
        r = (0.05, 0.065, 0.055)[k % 3]
        w, x = west_line(v) + 2.6, east_line(v) + 2.4
        z = lv[0] - 0.17 - r - 0.02
        way = [(w, v, z), (17.35, v, z), (17.35, v, 7.2), (x, v, 7.2), (x, v, 6.86)]
        K.mat("bareF").pipe(way, r)
        K.mat("castG").lathe((w + 0.12, v, z), (w + 0.2, v, z), [(0, r * 1.6), (1, r)], 14)
        K.lathe((x, v, 6.96), (x, v, 7.04), [(0, r * 1.7), (1, r)], 14)
        hall_joint(K, (6.35, v, z), X, r)
        for u in us:
            farmparts.pipe_clamp(K, (u, v, z), X, -UP, k=r / 0.1)
        for u in (9.2 + 0.28 * (k % 2), 15.55 - 0.28 * (k % 2)):
            hall_joint(K, (u, v, z), X, r)
        u = 12.0 + 0.42 * (k % 3)
        m = ("orange", "blue", "driveF")[k % 3]
        farmparts.air_valve(K, (u, v, z), X, -UP, k=r / 0.03 * 0.75, m=m, along=True)
    # three large ones between the two levels
    for v in (17.44, 18.12, 18.8):
        w, x, r, z = west_line(v) + 2.6, east_line(v) + 0.55, 0.12, lv[1] + 0.17 + 0.12
        K.mat("bareF").pipe([(w, v, c), (w, v, z), (x, v, z)], r, 18)
        flange(K, (6.3, v, z), X, r)
        for u in us:
            farmparts.pipe_clamp(K, (u, v, z), X, k=1.2)
        flange(K, (12.45, v, z), X, r)
        farmparts.pipe_label(K, (9.6, v, z), X, (0, -0.6, 1), k=1.2, w=0.2)
    # lower six: down to the ground between the bridge and the east rack, every other one with a drive
    for k, v in enumerate(BRIDGE_V):
        r = (0.065, 0.055)[k % 2]
        w, z, u = west_line(v) + 2.6, lv[1] - 0.17 - r - 0.02, 17.36
        K.mat("bareF").pipe([(w, v, z), (u, v, z), (u, v, YARD - 0.02)], r)
        K.mat("castG").lathe((w + 0.15, v, z), (w + 0.24, v, z), [(0, r * 1.6), (1, r)], 14)
        hall_joint(K, (6.4, v, z), X, r)
        for q in us:
            farmparts.pipe_clamp(K, (q, v, z), X, -UP, k=r / 0.1)
        for q in (9.2 + 0.28 * (k % 2), 15.55 - 0.28 * (k % 2)):
            hall_joint(K, (q, v, z), X, r)
        if k % 2:
            farmparts.hall_station(K, (u, v, YARD + 1.75), (0, 1, 0), k=r / 0.1)
        else:
            farmparts.hub_valve(K, (u, v, YARD + 1.45), UP, (-1, 0, 0), k=r / 0.05, m="red")
        farmparts.ground_collar(K, (u, v, YARD), k=r / 0.1)
    # upright lines at the pit's north rim, from the southernmost of the lower six, with a valve in each
    v0, r = BRIDGE_V[0], 0.065
    for k in range(7):
        u = 8.3 + 1.2 * k
        if min(abs(u - w) for w in us) < 0.32:
            u += 0.42
        z = lv[1] - 0.17 - r - 0.02
        K.mat("bareF").pipe([(u, v0, z), (u, v0, 5.95), (u, 16.02, 5.95), (u, 16.02, YARD - 0.02)], 0.05)
        farmparts.hub_tee(K, (u, v0, z), X, -UP, k=r / 0.05)
        farmparts.hall_station(K, (u, 16.02, YARD + 1.55), X, k=0.5, m="driveF", size=1.3)
        farmparts.hub_joint(K, (u, 16.02, 4.9), UP)
        farmparts.ground_collar(K, (u, 16.02, YARD), k=0.5)


def floor_ring(K, p, r):
    """Ring of grout where a pipe of radius r goes into a concrete floor at p."""
    p = V(*p)
    K.mat("concL").lathe(
        p - UP * 0.02, p + UP * 0.03, [(0, r * 1.15 + 0.07), (0.7, r * 1.15 + 0.06), (1, r)], 20, False
    )


def hall_pit(K):
    """Open concrete pit inside the hall with big silver bends, a rail and a caged ladder. Outline and bends
    are measured; it is deeper in reality, here the floor is the level of the launch pad."""
    u0, v0, u1, v1 = HALL_PIT
    rim, t = YARD + 0.4, 0.3
    K.mat("asphalt")
    K.box((u0 - t, v0 - t, 0.0), (u1 + t, v0, rim))
    K.box((u0 - t, v1, 0.0), (u1 + t, v1 + t, rim))
    K.box((u0 - t, v0, 0.0), (u0, v1, rim))
    K.box((u1, v0, 0.0), (u1 + t, v1, rim))
    K.mat("dark").box((u0, v0, 0.0), (u1, v1, 0.04))
    for u in (10.55, 11.75):  # the two bends that come out of the south side
        w = u - 0.95
        path = [(u, v0, 1.1), (u, 8.1, 1.1), (w, 9.6, 1.1), (w, 9.6, 2.75), (w - 0.5, 11.5, 2.75)]
        K.mat("steel").pipe([*path, (w - 0.5, 11.5, 0.04)], 0.27, 20, 1.6)
        flange(K, (u, v0 + 0.5, 1.1), (0, 1, 0), 0.27)
        flange(K, (w - 0.5, 11.5, 1.6), UP, 0.27)
        floor_ring(K, (w - 0.5, 11.5, 0.04), 0.27)
        farmparts.low_saddle(K, (u, 7.35, 1.1), (0, 1, 0), R=0.27, h=1.06)
        farmparts.gauge_tap(K, (w + 0.27, 9.6, 1.9), (1, 0, 0))
    K.mat("steel").pipe([(7.9, v1, 1.55), (8.6, 12.6, 1.55), (11.0, 13.0, 1.55), (u1, 13.2, 1.55)], 0.34, 20)
    flange(K, (13.2, 13.1, 1.55), (1, 0.04, 0), 0.34)
    for u, v, d in ((8.35, 13.67, (0.23, -1, 0)), (10.4, 12.9, (6, 1, 0)), (14.6, 13.165, (23, 1, 0))):
        farmparts.low_saddle(K, (u, v, 1.55), d, R=0.34, h=1.51)
    for k in range(5):  # small lines on the pit's north side with bends down to the floor
        u, v = 11.6 + 0.42 * k, 12.25 - 0.25 * k
        K.mat("bareF").pipe([(u, v1 + 0.02, 2.14), (u, v, 2.14), (u, v, 0.03)], 0.09, 14)
        flange(K, (u, v, 0.8), UP, 0.09)
        floor_ring(K, (u, v, 0.04), 0.09)
        flange(K, (u, 14.9 - 0.1 * (k % 2), 2.14), (0, 1, 0), 0.09)
        farmparts.pipe_clamp(K, (u, 14.4, 2.14), (0, 1, 0), k=0.9)
    K.mat("black").beam((11.3, 14.4, 1.985), (13.6, 14.4, 1.985), 0.1)
    for u in (11.3, 13.6):
        farmparts.post(K, (u, 14.4, 0), 0.04, 2.03, 0.1)
    # two black lagged lines in front of the wall, out of the ground; one goes on over the rim into the pit
    K.mat("black").pipe([(8.95, 3.5, 3.1), (11.05, 2.9, 3.1), (11.05, 2.9, YARD - 0.02)], 0.2, 20)
    K.pipe([(8.2, 1.85, 3.1), (9.9, 1.15, 3.1), (9.9, 1.15, YARD - 0.02)], 0.2, 20)
    for u, v in ((11.05, 2.9), (9.9, 1.15)):
        farmparts.ground_collar(K, (u, v, YARD), k=1.95)
    K.mat("white").tank((7.95, 1.95, 3.1), (8.35, 1.79, 3.1), 0.21, 0.9, 16)
    K.mat("steelD")
    for u, v, w in (
        (9.3, 3.4, (2.1, -0.6, 0)),
        (10.2, 3.143, (2.1, -0.6, 0)),
        (8.75, 1.624, (1.7, -0.7, 0)),
    ):
        farmparts.prop(K, (u, v, 3.1), w, 0.2, YARD)
    K.mat("steel").pipe([(8.95, 3.5, 3.1), (8.6, 3.6, 3.1), (8.85, 7.5, 3.1), (8.85, 7.5, 0.04)], 0.13, 16)
    flange(K, (8.67, 4.7, 3.1), (0.06, 1, 0), 0.13)
    floor_ring(K, (8.85, 7.5, 0.04), 0.13)
    for k in range(5):  # small manifold at the south-east corner, its lines go over the rim
        u = 13.0 + 0.48 * k
        K.mat("bareF").pipe([(u, 4.3, YARD), (u, 4.3, 2.95), (u, 7.0, 2.95), (u, 7.0, 0.04)], 0.055, 12)
        hand_valve(K, (u, 5.1, 2.95), (0, 1, 0), 0.055, "red")
        flange(K, (u, 4.75, 2.95), (0, 1, 0), 0.055)
        farmparts.ground_collar(K, (u, 4.3, YARD), k=0.55)
        floor_ring(K, (u, 7.0, 0.04), 0.055)
        flange(K, (u, 7.0, 1.6), UP, 0.055)
        farmparts.pipe_clamp(K, (u, 5.62, 2.95), (0, 1, 0), k=0.55)
    K.mat("black").beam((12.8, 5.62, 2.845), (15.12, 5.62, 2.845), 0.08)  # beam under them on two posts
    for u in (12.8, 15.12):
        farmparts.post(K, (u, 5.62, 0), YARD, 2.885, 0.08)
    # pump that keeps the pit dry, its delivery pipe over the west rim into the ground, its cable up to a box
    # on the rail: a guess
    q = V(u0 + 0.32, 10.6, 0.04)
    farmparts.sump_pump(K, q, h=2.55)
    u, v = q[0] - 0.2, q[1] + 0.42
    K.mat("bareF").pipe([(u, v, 2.55), (u, v, 2.75), (6.2, v, 2.75), (6.2, v, YARD - 0.03)], 0.045, 14)
    farmparts.hub_joint(K, (u, v, 2.5), UP, k=0.9)
    farmparts.ground_collar(K, (6.2, v, YARD), k=0.45)
    box = V(6.785, 9.9, rim + 0.62)
    parts.junction_box(K, box, (1, 0, 0), k=0.6, m="grey", glands=2)
    low = farmparts.gutter(K, box, (1, 0, 0), 0.6, 2)
    way = [q + V(0.24, 0, 0.62), q + V(0.36, 0, 0.62), q + V(0.36, -0.4, 0.9), V(7.02, 9.9, 1.5)]
    farmparts.lead(K, [*way, V(7.02, 9.9, rim + 0.12), V(box[0] + 0.054, 9.9, rim + 0.2), low], 0.011)
    K.mat("steel").rail([(6.75, 15.5, rim), (6.75, 6.15, rim), (7.6, 6.15, rim)], 1.05, 0.024, 1.5)
    K.rail([(9.0, 6.15, rim), (15.75, 6.15, rim), (15.75, 15.5, rim)], 1.05, 0.024, 1.5)
    K.ladder((8.05, 6.42, 0.05), rim + 1.05, 0.5, (1, 0))
    turn = [math.pi * k / 8 for k in range(9)]
    for z in (rim + 0.1, rim + 0.6, rim + 1.05):  # safety cage
        K.pipe([(8.05 + 0.42 * math.cos(w), 6.45 + 0.72 * math.sin(w), z) for w in turn], 0.02, 6)
    for z in (rim + 0.1, rim + 0.6, rim + 1.05):  # its ends are bolted to the ladder
        for i in (-1, 1):
            K.beam((8.05 + 0.43 * i, 6.45, z), (8.05 + 0.24 * i, 6.42, z), 0.04, 0.012)
    for w in turn[2:7:2]:
        p = V(8.05 + 0.42 * math.cos(w), 6.45 + 0.72 * math.sin(w), 0)
        K.beam(p + UP * (rim + 0.1), p + UP * (rim + 1.05), 0.03)


def pipe_hall(K):
    """Pipe hall west of the tanks: steel wall, two pipe racks, bridge, crossing pipes and the open pit.
    Measured in the aerial photos of 7 and 13 December 2026."""
    K.frame(HALL_O, HALL_YAW)
    hall_wall(K)
    west_rack(K)
    hall_crossing(K)
    east_rack(K)
    hall_bridge(K)
    hall_pit(K)
    K.frame()


WALL_W, WALL_BEND, WALL_E = (
    V(-9.8, 56.4, 0),
    V(-2.53, 54.73, 0),
    V(68.43, 69.64, 0),
)  # centre line of the wall


WALL_FORM, WALL_POUR, WALL_LIFT = (
    1.343,
    7.9,
    2.44,
)  # pitch of the form joints, of the pour joints, form height


def wall_forms(K, a, b, tops, foot, start=0.0):
    """Cast face from a to b with the marks of its forms: fine joints, wider ones between two pours. Pitches
    and places on the long south face from an aerial of 17 November 2026, on the other faces a guess."""
    d, length = unit(b - a), np.linalg.norm(b - a)
    pours = [s for s in 35.56 + WALL_POUR * np.arange(-5, 6) if start + 0.3 < s < length - 0.3]
    forms = [s for s in 31.18 + WALL_FORM * np.arange(-24, 31) if start + 0.3 < s < length - 0.3]
    forms = [s for s in forms if min((abs(s - q) for q in pours), default=1) > 0.25]
    edges = sorted([start, *pours, *forms, length])
    for s in pours:  # shadow in the wide joints
        top = tops[0] + (tops[1] - tops[0]) * s / length - 0.02
        p, q = a + d * (s - 0.02) + UP * foot, a + d * (s + 0.02) + UP * foot
        K.mat("wallJoint").slab([p, q, q + UP * (top - foot), p + UP * (top - foot)], 0.017)
    K.mat("wallC")
    for s0, s1 in zip(edges, edges[1:]):
        g0, g1 = (0.012 if s in pours else 0.007 for s in (s0, s1))
        p, q = a + d * (s0 + g0), a + d * (s1 - g1)
        t0, t1 = (tops[0] + (tops[1] - tops[0]) * s / length - 0.01 for s in (s0, s1))
        for j in range(4):
            z0, z1 = (max(foot, t - WALL_LIFT * (j + 1) + 0.008) for t in (t0, t1))
            u0, u1 = t0 - WALL_LIFT * j, t1 - WALL_LIFT * j
            if min(u0 - z0, u1 - z1) > 0.05:
                K.slab([p + UP * z0, q + UP * z1, q + UP * u1, p + UP * u0], 0.02)


def wall_plates(K, a, b, tops, foot, rake):
    """Steel cladding from a to b: two rows of lying plates with studs, one of upright plates, below them a
    stained band. rake: the two distances from a where it ends at the top and at the foot."""
    d = unit(b - a)
    out = V(d[1], -d[0], 0)
    slope = (tops[1] - tops[0]) / np.linalg.norm(b - a)
    rows = [tops[0] - h for h in (0.02, 1.22, 2.44, 4.88)]  # heights at a; the rows follow the wall's top

    def end(z):
        return rake[0] + (rake[1] - rake[0]) * (rows[0] - z) / (rows[0] - foot)

    def P(s, z, o):
        return a + d * s + out * o + UP * (z + slope * s)

    # Dark strips in the joints only. A dark sheet behind all of it shows through the plates from far away,
    # where the depth buffer cannot tell a few centimetres apart.
    K.mat("wallJoint")
    for z in rows:
        e = end(z)
        K.slab(
            [P(0, z - 0.03, 0.022), P(e, z - 0.03, 0.022), P(e, z + 0.02, 0.022), P(0, z + 0.02, 0.022)], 0.02
        )
    for i, (first, pitch) in enumerate(((0.43, 2.4), (0.43, 2.4), (0.76, 1.19))):
        z1, z0 = rows[i] - 0.012, rows[i + 1] + 0.012
        edges = [0.0, *(s for s in first + pitch * np.arange(30) if 0.2 < s < end(z1) - 0.1)]
        for s, e in zip(edges, [*edges[1:], 1e3]):
            q0, q1 = min(e - 0.018, end(z0)), min(e - 0.018, end(z1))
            if s:
                K.mat("wallJoint").slab(
                    [P(s + o, z, 0.022) for o, z in ((-0.03, z0), (0.03, z0), (0.03, z1), (-0.03, z1))], 0.02
                )
            K.mat("wallPlate").slab(
                [P(s + 0.018, z0, 0.07), P(q0, z0, 0.07), P(q1, z1, 0.07), P(s + 0.018, z1, 0.07)], 0.05
            )
            K.mat("steelD")
            for k in range(5 if i < 2 else 0):
                for z in ((z1 - 0.09, (z0 + z1) / 2, z0 + 0.07), ((z0 + z1) / 2, z0 + 0.07))[i]:
                    x = e - pitch + 0.12 + 0.54 * k if e < 1e3 else s + 0.12 + 0.54 * k
                    if s + 0.05 < x < end(z) - 0.05:
                        K.tube(P(x, z, 0.068), P(x, z, 0.103), 0.03, 6)
    # the band: smooth noise on a grid, lighter towards the west
    rng = np.random.default_rng(5)
    n, m = max(4, int(rake[1] / 0.42)), 8
    noise = (
        0.5 * rng.random((m + 1, n + 1)) + 0.5 * np.repeat(rng.random((m + 1, n // 3 + 1)), 3, 1)[:, : n + 1]
    )
    v, tone = [], []
    for j in range(m + 1):
        z = foot + (rows[3] - 0.01 - foot) * j / m
        for i in range(n + 1):
            v.append(P(end(z) * i / n, z, 0.055))
            pale = max(0.0, 1 - v[-1][0] / 15) * (1 if 0 < j < m else 0.4)
            tone.append(min(1.0, 0.05 + 0.6 * noise[j, i] * (1 if 0 < j < m else 0.4) + 0.42 * pale))
    w = n + 1
    faces = [(j * w + i, j * w + i + 1, j * w + w + i + 1, j * w + w + i) for j in range(m) for i in range(n)]
    K.mat("wallBand").add(v, faces, tone)


def blast_wall(K):
    """Concrete wall south of the tanks, 0.9 m thick, with a short western leg that turns away from the pad.
    Ends, bend and top from the aerials of 7 and 13 December 2026; form joints, steel cladding with its raked
    end and the stained band below it from one of 17 November. How the cladding goes on over the short leg,
    which the tower's arm hides there, is a guess."""
    d0, d1 = unit(WALL_BEND - WALL_W), unit(WALL_E - WALL_BEND)
    n0, n1 = V(d0[1], -d0[0], 0), V(d1[1], -d1[0], 0)  # to the south
    m = unit(n0 + n1)
    m = m / float(m @ n1)
    south = [WALL_W + n0 * 0.43, WALL_BEND + m * 0.43, WALL_E + n1 * 0.43]
    north = [WALL_W - n0 * 0.43, WALL_BEND - m * 0.43, WALL_E - n1 * 0.43]
    tops = (9.83, 9.8, 9.64)
    v = [(p[0], p[1], z) for q in (south, north) for p, z in zip(q, tops)]  # 0-2 south, 3-5 north top edge
    v += [(p[0], p[1], 0.0) for p in (*south, *north)]  # 6-8 and 9-11: the same points on the ground
    faces = [(0, 1, 4, 3), (1, 2, 5, 4), (6, 7, 1, 0), (7, 8, 2, 1), (10, 9, 3, 4), (11, 10, 4, 5)]
    K.mat("wallC").add(v, [*faces, (9, 6, 0, 3), (8, 11, 5, 2)])
    s0, s1, s2 = (p + n * 0.02 for p, n in zip(south, (n0, m, n1)))
    t0, t1, t2 = (p - n * 0.02 for p, n in zip(north, (n0, m, n1)))
    wall_forms(K, s1, s2, tops[1:], WALL_FOOT[1] - 0.05, 27.5)
    wall_forms(K, t1, t0, (tops[1], tops[0]), YARD)
    wall_forms(K, t2, t1, (tops[2], tops[1]), GRADE)
    leg = float(np.linalg.norm(s1 - s0))
    wall_plates(K, s1, s2, tops[1:], WALL_FOOT[0] - 0.05, (28.63, 31.8))
    wall_plates(K, s0, s1, tops[:2], WALL_FOOT[0] - 0.4, (leg, leg))


def wall_tanks(K):
    """The two white upright tanks inside the wall's west end: platforms, the vent pipe that joins their tops
    and comes down beside the wall, and the line along their feet. Measured in the aerials of November and
    December 2026; platform details, manway and lifting lugs from a ground photo of 5 November."""
    top, base = 13.6, YARD + 0.12
    tanks = V(3.06, 60.48, 0), V(7.72, 61.4, 0)
    d = unit(tanks[1] - tanks[0])
    n = V(-d[1], d[0], 0)  # to the north
    K.mat("ribF1").prism(
        [
            tuple((tanks[i] + d * s + n * o)[:2])
            for i, s, o in ((0, -2.3, -2.4), (1, 2.6, -2.4), (1, 2.6, 2.3), (0, -2.3, 2.3))
        ],
        GRADE,
        base,
    )
    for i, c in enumerate(tanks):
        tankparts.wall_tank(K, c + UP * base, d, unit(-d - n * 0.35) if i == 0 else unit(d - n * 0.6))
        q = c - d * 0.75 - n * 0.6
        tankparts.tk_collar(K, q + UP * (top - 0.18), R=0.09)
        K.mat("white").tube(q + UP * (top - 0.4), q + UP * (top + 0.1), 0.09, 14)
        flange(K, q + UP * (top + 0.12), UP, 0.09)
        # vent nozzle up to the header
        K.mat("taupe").tube(c + UP * (top - 0.1), c + UP * 15.3, 0.16, 18)
        for h in (0.55, 0.95):
            flange(K, c + UP * (top + h), UP, 0.16, m="taupe")
    # header over both tanks and the riser between them and the wall
    a, b = tanks[1] + d * 0.45 + UP * 15.3, tanks[0] - d * 0.55 + UP * 15.3
    foot = V(3.35, 57.95, 0)
    K.mat("taupe").tube(a, b, 0.17, 18)
    blind(K, a, d, 0.17, 12, "taupe")
    flange(K, b + d * 0.12, d, 0.17, m="taupe")
    q = b - d * 0.25
    K.mat("taupe").pipe([b, q, V(foot[0], foot[1], 15.3), foot + UP * 2.5, foot + V(0, 0.9, 2.5)], 0.16, 18)
    for z in (12.6, 6.0):
        flange(K, foot + UP * z, UP, 0.16, m="taupe")
    c = tanks[0] - d * 0.75 - n * 0.6
    K.mat("taupe").pipe([c + UP * (top + 0.2), c + UP * 14.5, V(foot[0], foot[1] + 0.05, 14.5)], 0.05, 12)
    # bottom line that runs round the east tank to the wall
    z = base + 0.45
    path = [(4.2, 62.2), (9.4, 63.05), (11.4, 63.35), (12.0, 60.6), (12.2, 58.2)]
    K.mat("bareF").pipe(
        [(*tanks[0][:2], 3.0), (*tanks[0][:2], z), (3.4, 62.05, z), *((*p, z) for p in path)], 0.14, 16
    )
    K.mat("bareF").pipe([(*tanks[1][:2], 3.0), (*tanks[1][:2], z), (7.45, 62.75, z)], 0.14, 16)
    path = [V(*p, z) for p in path]
    for i, t, ground_z in ((0, 0.06, base), (0, 0.86, base), (2, 0.86, 1.755), (3, 0.35, 1.87)):
        p, e = path[i] + (path[i + 1] - path[i]) * t, unit(path[i + 1] - path[i])
        farmparts.prop(K, p, e, 0.14, ground_z)
        flange(K, p + e * 0.22, e, 0.14)
    e, q = unit(path[4] - path[3]), V(12.193, 58.283, z)  # plate where it goes through the wall
    K.mat("steelD").lathe(q - e * 0.03, q + e * 0.03, [(0, 0.15), (0, 0.24), (1, 0.24)], 24, False)
    K.mat("rubber").lathe(q - e * 0.05, q + e * 0.03, [(0, 0.141), (0, 0.17), (1, 0.17)], 24, False)
    # a hand valve below each tank and one behind the branch of the second, a drain and a gauge: a guess
    e, q = unit(path[1] - path[0]), V(*tanks[1][:2], z)
    o = unit(V(7.45, 62.75, z) - q)
    s = unit(path[3] - path[2])
    for c, along in ((path[0] + e * 1.3, e), (q + o * 0.86, o), (path[2] + s * 1.35, s)):
        parts.gate_valve(K, c, along, k=1.4, wheel="red")
    farmparts.gauge_tap(K, path[2] + s * 0.75 + V(-s[1], s[0], 0) * 0.14, V(-s[1], s[0], 0))
    farmparts.tap(K, path[2] + s * 1.95 - UP * 0.14, -UP, s)


def pipe_stands(K):
    """Row of 13 filling connections along the west side of the first tank: a pipe out of the ground, an elbow
    and a ribbed coupling that points west, with a black support and a white bollard in front. A cabinet on a
    post stands at the north end; what is in it is not known.

    Row and pitch from an aerial of 13 December 2026, heights and shapes from 17 and 25 November. The
    joints low on the east side, into a header pipe, are only seen as bright spots; their form is a guess."""
    d = unit(V(-0.2077, 1.0, 0))
    w = V(-d[1], d[0], 0)  # to the west
    first, pitch = V(12.25, 76.5, 0), 1.461
    for k in range(15):
        end = first + d * pitch * k
        if k not in (4, 5, 6):
            q = end + V(-0.33, -0.98, 0)
            g = ground(*q[:2])
            K.mat("white").tube(q + UP * g, q + UP * (g + 1.05), 0.08, 14)
            K.lathe(q + UP * (g + 1.05), q + UP * (g + 1.1), [(0, 0.08), (0.6, 0.06), (1, 0.01)], 14)
        if k > 12:
            continue
        p = end - w * 0.66
        g = ground(*p[:2])
        farmparts.fill_stand(K, p + UP * g, w)
    # the northernmost stand carries a cabinet with a small light on top instead of a connection
    q = first + d * pitch * 13 - w * 0.45
    g = ground(*q[:2])
    K.mat("steelD").beam(q + UP * g, q + UP * (g + 2.2), 0.09)
    K.cbox(q + UP * (g + 0.015), (0.28, 0.28, 0.03))
    c = q + w * 0.17 + UP * (g + 1.4)
    K.mat("alu").beam(c - UP * 0.42, c + UP * 0.42, 0.42, 0.22, d)
    K.beam(c + w * 0.115 - UP * 0.36, c + w * 0.115 + UP * 0.36, 0.36, 0.012, d)
    for s in (-0.3, 0.3):  # brackets to the post
        K.mat("steelD").beam(c + UP * s - d * 0.18 - w * 0.12, c + UP * s + d * 0.18 - w * 0.12, 0.04, 0.03)
    K.tube(c - UP * 0.42, c - UP * 1.36, 0.02, 10)  # conduit down to the ground
    K.mat("alu").lathe(
        q + UP * (g + 2.2), q + UP * (g + 2.36), [(0, 0.05), (0.2, 0.09), (0.8, 0.09), (1, 0.03)], 16
    )
    axis = [first - w * 1.08 + d * s for s in (-0.45, *np.arange(1, 14, 3) * pitch, 13 * pitch + 3.4)]
    line = [p + UP * (ground(*p[:2]) + 0.3) for p in axis]
    turn = line[-1] - w * 2.4  # the header turns east under the first tank; where it ends is not seen
    K.mat("bareF").pipe([*line, turn, turn - UP * 0.5], 0.13, 18, 1.6)
    blind(K, line[0], -d, 0.13, 8, "bareF")
    for p, q in zip(line, line[1:]):
        weld(K, p + (q - p) * 0.5, d, 0.13, 18)
        K.mat("black").beam(p + (q - p) * 0.4 - UP * 0.32, p + (q - p) * 0.4 - UP * 0.12, 0.14, 0.4)
        K.mat("bareF")


def lid(K, x, y, r, m="column"):
    """Round cast cover in a low concrete collar."""
    g = ground(x, y)
    K.mat("concL").tube((x, y, g - 0.05), (x, y, g + 0.012), r + 0.12, 28)
    K.mat(m).tube((x, y, g), (x, y, g + 0.025), r, 28)
    K.mat("steelD")
    for i in (-1, 1):  # lifting pockets
        K.cbox((x + 0.6 * r * i, y, g + 0.026), (0.12, 0.05, 0.006))


COL["slabT"], COL["slabRust"] = (0.605, 0.59, 0.565), (0.565, 0.505, 0.45)  # cast slab, its stained edge


def cast_slab(K):
    """Two lanes of cast concrete west of the first tank: joints, tyre marks and stained edges.

    Corners, joints and dark bands from aerials of 17 November and 13 December. The marks are drawn as soft
    bands, not one by one; the west end of both lanes is a guess."""

    def quad(q, z, m, cells=(1, 1), shade=None):
        """Patch between four corners (SW, SE, NE, NW) laid on the ground; shade(x, y) = 0 dark .. 1 light."""
        n, k = cells
        q = [V(*p, 0) for p in q]
        v = []
        for j in range(k + 1):
            a, b = q[0] + (q[3] - q[0]) * j / k, q[1] + (q[2] - q[1]) * j / k
            v += [a + (b - a) * i / n for i in range(n + 1)]
        tone = [float(np.clip(shade(*p[:2]), 0, 1)) for p in v] if shade else [0.5] * len(v)
        faces = [
            (i + j * (n + 1), i + 1 + j * (n + 1), i + 1 + (j + 1) * (n + 1), i + (j + 1) * (n + 1))
            for j in range(k)
            for i in range(n)
        ]
        K.mat(m).add([(p[0], p[1], ground(*p[:2]) + z) for p in v], faces, tone)

    def strip(a, b, w, z, m):
        """Line of width w along the ground, cut where the ground bends."""
        a, b = V(*a, 0), V(*b, 0)
        n = unit(b - a) @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]) * w / 2
        k = max(1, round(2 * np.linalg.norm(b - a)))
        for i in range(k):
            p, q = a + (b - a) * i / k, a + (b - a) * (i + 1) / k
            quad([(p + n)[:2], (q + n)[:2], (q - n)[:2], (p - n)[:2]], z, m)

    def bands(s, rows):
        return sum(d * math.exp(-(((s - c) / w) ** 6)) for c, w, d in rows)

    def patchy(x, y, k):  # uneven wear, the same every time
        a, b = math.sin(1.7 * x + 2.3 * y + k), math.sin(4.1 * y - 2.9 * x + 2 * k)
        return a * b + 0.6 * math.sin(7.3 * x + k)

    def south(x, y):  # tyre marks run north-south, so they depend on the distance along the lane
        s = x + 0.2 * (y - 82) + 0.06 * math.sin(1.3 * y)
        rows = ((2.6, 0.4, 0.13), (3.9, 0.2, 0.16), (5.2, 0.15, 0.12), (7.3, 0.55, 0.15), (0.2, 0.9, 0.1))
        return 0.66 - bands(s, rows) + 0.035 * patchy(x, y, 1)

    def north(x, y):
        s = x + 0.2 * (y - 82) + 0.05 * math.sin(1.7 * y)
        v = y - 0.19 * x  # across the lane, from joint to joint
        far = min(1.0, max(0.05, (v - 85.2) / 2.8))
        rows = ((1.1, 0.75, 0.62), (2.6, 0.24, 0.55), (3.55, 0.3, 0.62), (4.75, 0.36, 0.66), (6.6, 0.6, 0.45))
        light = bands(v, ((88.75, 0.3, 0.4), (90.0, 0.14, 0.25)))
        broken = 0.75 + 0.25 * math.sin(5.2 * v) * math.sin(2.1 * v + 1)
        tone = 0.74 - far * broken * (0.14 + bands(s, rows))
        return tone + light * far * (0.7 - tone) / 0.4 + 0.045 * patchy(x, y, 4)

    def stain(x, y):
        return 0.5 + 0.35 * patchy(0.6 * x, 0.6 * y, 2)

    m = "slabT"
    quad([(-2.5, 78.3), (20.0, 82.9), (20.0, 87.45), (-2.5, 83.4)], 0.014, m, (134, 20), south)
    quad([(0.1, 83.9), (9.5, 85.6), (8.1, 92.5), (-1.1, 91.05)], 0.018, m, (110, 70), north)
    strip((0.1, 83.92), (14.3, 86.43), 0.045, 0.021, "asphalt")
    joints = ((84.0, 86.22), (85.18, 87.05), (85.8, 87.72), (87.38, 89.1), (87.6, 89.7), (90.2, 91.3))
    for y0, y1 in joints:  # sealed joints across the north lane, from edge to edge
        a, b = V(-1.75, y0, 0), V(8.75, y1, 0)
        t = [(b - a) * k / 100 for k in range(-5, 106)]
        t = [a + q for q in t]
        t = [q for q in t if 0.1 - 0.168 * (q[1] - 83.9) < q[0] < 9.4 - 0.203 * (q[1] - 85.6)]
        strip(t[0][:2], t[-1][:2], 0.035, 0.027, "conc")
    for x0, x1, m in (
        (9.34, 9.95, "asphalt"),
        (7.72, 8.42, "conc"),
        (5.17, 6.0, "conc"),
        (2.6, 3.4, "conc"),
    ):
        strip((x1, 80.02 + 0.2068 * (x1 - 6)), (x0, 84.96 + 0.1726 * (x0 - 6)), 0.035, 0.022, m)
    for a, b, t in (  # brown strips along the edges, each with a pale curb line outside
        ((9.66, 85.5), (8.26, 92.45), 0.3),
        ((9.5, 85.72), (14.3, 86.6), 0.24),
        ((-2.5, 78.12), (14.3, 81.56), 0.26),
        ((-0.05, 83.85), (-1.25, 91.0), 0.26),
        ((-1.25, 91.2), (8.2, 92.68), 0.26),
        ((-2.5, 83.52), (-0.05, 83.96), 0.26),
    ):
        a, b = V(*a, 0), V(*b, 0)
        n = V(b[1] - a[1], a[0] - b[0], 0) / np.linalg.norm(b - a) * t / 2
        quad([(a - n)[:2], (b - n)[:2], (b + n)[:2], (a + n)[:2]], 0.016, "slabRust", (24, 2), stain)
    strip((-2.5, 77.92), (14.3, 81.36), 0.09, 0.02, "concL")
    strip((9.88, 85.55), (8.48, 92.5), 0.09, 0.02, "concL")


def farm_ground(K):
    """Ground details round the pipe hall: cast slab, covers, bollards, and the line that leaves the west rack
    for a red valve group. All places from the aerial of 13 December."""
    cast_slab(K)
    for x, y in ((4.72, 99.8), (-2.03, 98.3), (7.2, 113.25)):
        lid(K, x, y, 0.5)
    lid(K, 1.31, 99.0, 0.5, "conc")
    for x, y in ((-16.9, 107.49), (-19.78, 106.84), (-23.47, 106.4), (-27.75, 105.82), (-3.87, 65.56)):
        lid(K, x, y, 0.52, "steelD")
    for x, y in ((-4.82, 60.52), (-4.39, 62.96)):
        lid(K, x, y, 0.75, "concD")
    K.mat("white")
    for x, y in (
        (-13.33, 109.08),
        (-14.49, 108.9),
        (-15.67, 108.62),
        (-15.39, 107.37),
        (-8.48, 109.7),
        (-9.81, 109.58),
        (-11.0, 109.55),
        (-10.43, 108.45),
        (4.76, 115.86),
        (5.28, 114.51),
        (5.59, 112.82),
        (5.98, 111.32),
        (6.32, 109.67),
        (6.76, 108.12),
        (7.03, 106.75),
        (7.43, 105.17),
        (7.2, 116.21),
        (8.95, 116.34),
        (10.6, 116.16),
        (12.14, 116.24),
    ):
        g = ground(x, y)
        K.tube((x, y, g), (x, y, g + 1.05), 0.075, 12)
        K.lathe((x, y, g + 1.05), (x, y, g + 1.1), [(0, 0.075), (0.6, 0.055), (1, 0.01)], 12)
    # line along the ground from the foot of the west rack, under a steel ramp, to two red valves
    x, y = in_hall(2.42, 35.7)
    z = YARD + 0.14
    K.mat("bareF").pipe(
        [(x, y, z + 0.4), (x, y, z), (-28.7, 97.4, z), (-29.7, 100.4, z), (-29.75, 102.0, z)], 0.11, 14
    )
    a, b = V(-26.3, 98.05, 0), V(-28.35, 97.45, 0)
    d = unit(b - a)
    n = V(-d[1], d[0], 0)
    for s in (-1, 1):
        q = [a + n * 0.62 * s, b + n * 0.62 * s, b + n * 0.16 * s, a + n * 0.16 * s]
        q = [p + UP * (YARD + (0.02 if i < 2 else 0.31)) for i, p in enumerate(q)]
        K.mat("steel").slab(q if s < 0 else q[::-1], 0.02)
    K.slab([p + UP * (YARD + 0.31) for p in (a - n * 0.16, b - n * 0.16, b + n * 0.16, a + n * 0.16)], 0.02)
    for y in (100.7, 101.6):
        hand_valve(K, (-29.72, y, z), (0, 1, 0), 0.11)
        K.mat("red").pipe(
            [(-29.72, y + 0.35, z), (-29.3, y + 0.35, z), (-29.3, y + 0.35, z + 0.75)], 0.07, 12
        )
        flange(K, (-29.3, y + 0.35, z + 0.5), UP, 0.07, m="red")
    blind(K, (-29.75, 102.0, z), (0, 1, 0), 0.11, 8)


def build():
    K = FarmKit("GRP_farm")
    grade(K)
    for x, y, r, tall in (
        (31.68, 115.6, 1.8, 1),
        (36.96, 116.8, 1.8, 1),
        (50.5, 119.95, 1.5, 0),
        (55.2, 120.95, 1.5, 0),
    ):
        tankparts.cryo_tank(K, x, y, GRADE + 0.15, tall)
        K.mat("concL").box((x - r - 0.5, y - r - 0.5, 0), (x + r + 0.5, y + r + 0.5, GRADE + 0.15))
        # drain with a handwheel on the south side
        w = unit(V(0.2, -2.6, 0))
        K.mat("bareF").pipe([(x, y, 2.8), (x, y, 2.1), (x + 0.2, y - 2.6, 2.1)], 0.14, 24)
        hand_valve(K, V(x, y, 2.1) + w * 1.9, w, 0.14, "steelD")
        if x not in (31.68, 55.2):  # the other two feed the rack
            blind(K, (x + 0.2, y - 2.6, 2.1), w, 0.14, 8)
        farmparts.prop(K, V(x, y, 2.1) + w * 1.3, w, 0.14, GRADE + 0.15)
    north_front(K)
    stair_tower(K)
    pit(K)
    blast_wall(K)
    main_rack(K)
    canopies(K)
    tube_stack(K, 19.95, 111.31, 5, open_top=True)
    tube_stack(K, 19.35, 114.7, 3)
    gas_front(K)
    gas_link(K)
    west_manifold(K)
    # black frame east of it; what it carries is outside the 25 November photo
    for x, y in ((26.24, 107.29), (25.75, 110.01)):
        farmparts.post(K, (x, y, 0), GRADE, 5.6, 0.2)
    a, b = V(26.24, 107.29, 5.5), V(25.75, 110.01, 5.5)
    n = unit(b - a)
    for p, q in ((a + n * 0.1, b - n * 0.1), (a - n * 0.1, a - n * 0.4), (b + n * 0.1, b + n * 0.4)):
        K.mat("black").beam(p, q, 0.18)
        steelwork.end_plate(K, p, q - p, k=0.8, w=0.2, h=0.3, rows=2)
    steelwork.end_plate(K, b - n * 0.1, -n, k=0.8, w=0.2, h=0.3, rows=2)
    for p, m in ((a, 1), (b, -1)):
        farmparts.rib(K.mat("black"), p + n * 0.1 * m - UP * 0.09, n * m, -UP, 0.3, 0.3)
    gas_container(K)
    gas_feed(K)
    pipe_hall(K)
    wall_tanks(K)
    pipe_stands(K)
    farm_ground(K)
    # dark paving patches east of the pit, on the slope down from the farm
    for q in (
        ((74.7, 97.7), (84.9, 102.1), (84.0, 109.3), (74.1, 105.4)),
        ((84.6, 100.1), (97.3, 101.5), (97.6, 105.4), (84.4, 104.0)),
    ):
        K.mat("concD").slab(
            [(x, y, max(0.0, GRADE - (x - 74) / 12 * (GRADE + 0.03)) + 0.03) for x, y in q], 0.05
        )
    return K.done()
