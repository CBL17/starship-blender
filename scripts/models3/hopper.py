"""Starhopper, the 2019 test vehicle, on its lot across the road behind Pad 2.

Sources:
- drone video, frames 300 to 700: position (the west leg shows beside the tower) and outline of the lot
- NOAA aerial, early 2026 (public domain): the three feet, the dome and the tanks on it, east side of the lot
- Wikimedia Commons photos of 2019 and 2021, used for measuring only: height, body and leg shape, sensors
The lot is empty in the video, so the trailers and vehicles of the aerial are left out. Its walls are in
leftside.py.
Marked "guess" below = not measured."""

import math

import numpy as np

from kit import Kit, V

C = (-19.5, 206.0)
GROUND = -0.03  # top of the lot in ground.py
R = 4.5
BOTTOM, SHOULDER, TOP = 4.2, 15.0, 17.6
FEET = 9.5  # distance of the feet from the axis
LEGS = (78, 198, 318)
# east edge of the lot, the same corners as in ground.py
EAST_KERB = [(-31.0, 236.3), (-21.4, 225.7), (-13.6, 213.2), (-8.5, 198.6)]


def polar(r, deg, z=0.0):
    return V(r * math.cos(math.radians(deg)), r * math.sin(math.radians(deg)), z)


def dome(r):
    return SHOULDER + (TOP - SHOULDER) * math.sqrt(max(0.0, 1 - (r / R) ** 2))


def body(K):
    K.mat("steel").lathe((0, 0, BOTTOM), (0, 0, SHOULDER), [(0, R), (1, R)], 60, False)
    prof = [((dome(r) - SHOULDER) / (TOP - SHOULDER), r) for r in R * np.cos(np.linspace(0, math.pi / 2, 13))]
    K.lathe((0, 0, SHOULDER), (0, 0, TOP), prof, 60, False)
    K.mat("steelD")
    for z in (BOTTOM + 0.08, 6.6, 9.0, 11.4, 13.3, SHOULDER):  # sheet joints
        K.lathe((0, 0, z - 0.03), (0, 0, z + 0.03), [(0, R + 0.012), (1, R + 0.012)], 60, False)
    for a in range(0, 360, 20):
        K.beam(polar(R, a, BOTTOM), polar(R, a, SHOULDER), 0.04, 0.03)
    for a in range(0, 360, 30):  # joints between the dome plates
        pts = [polar(r, a, dome(r) + 0.02) for r in (4.48, 4.4, 4.2, 3.9, 3.5, 3.0, 2.4, 1.7, 0.95)]
        for p, q in zip(pts, pts[1:]):
            K.beam(p, q, 0.05, 0.03)
    K.lathe((0, 0, TOP - 0.1), (0, 0, TOP + 0.06), [(0, 0.95), (1, 0.95)], 24)
    K.tube((0.3, 0.1, TOP), (0.3, 0.1, TOP + 0.55), 0.13, 10)
    K.tube((-0.35, -0.1, TOP), (-0.35, -0.1, TOP + 0.4), 0.1, 10)
    # underside: bulkhead and empty thrust structure, a guess
    K.mat("dark").lathe((0, 0, 2.6), (0, 0, BOTTOM + 0.05), [(0, 0.9), (0.35, 1.2), (1, R - 0.05)], 36)
    K.mat("steelD")
    for a in range(18, 378, 60):
        K.beam(polar(1.0, a, 2.7), polar(3.9, a, BOTTOM), 0.22)


def legs(K):
    for a in LEGS:
        foot, top = polar(FEET, a, 0.3), polar(R + 0.3, a, 13.9)
        K.mat("steel").tube(foot, top, 0.48, 20)
        K.lathe(top, top + (top - foot) * 0.035, [(0, 0.48), (1, 0.2)], 20)
        K.mat("steelD").lathe(
            (foot[0], foot[1], 0), (foot[0], foot[1], 0.35), [(0, 0.85), (0.4, 0.85), (1, 0.5)], 20
        )
        joint = foot + (top - foot) * 0.1
        K.mat("steel")
        for s in (-1, 1):  # two struts from the lower edge of the body to each leg
            K.tube(polar(R - 0.15, a + s * 34, BOTTOM + 0.2), joint, 0.23, 14)
        for t in (0.3, 0.62):  # weld seams
            p = foot + (top - foot) * t
            K.mat("steelD").tube(p, p + (top - foot) * 0.004, 0.49, 20)
        K.beam(polar(R, a, 11.2), polar(R, a, 14.2), 0.9, 0.12, up=polar(1, a))


def equipment(K):
    # white pressure tanks on the dome, placed from the aerial
    for x, y in ((1.4, 3.35), (1.6, 0.2), (-2.1, -3.5)):
        r, a = math.hypot(x, y), math.degrees(math.atan2(y, x))
        lo, hi = min(r + 0.75, 4.35), max(r - 0.75, 0.3)
        p, q = polar(lo, a, dome(lo) + 0.4), polar(hi, a, dome(hi) + 0.4)
        K.mat("white").tank(p, q, 0.3, 0.8, 18)
        K.mat("steelD")
        for t in (0.25, 0.75):
            m = p + (q - p) * t
            K.beam(m, (m[0], m[1], m[2] - 0.55), 0.12)
    # cable tray up the side and over the dome; side and route are a guess
    K.mat("steelD")
    for i, a in enumerate((261, 263, 265, 267)):
        pts = [polar(R + 0.09, a, BOTTOM), polar(R + 0.09, a, SHOULDER)]
        pts += [polar(r, a, dome(r) + 0.09) for r in (4.3, 3.6, 2.6, 1.2)]
        K.pipe(pts, 0.05 if i % 2 else 0.035, 8, 1.5)
    for z in np.arange(5, SHOULDER, 1.25):
        K.cbox(polar(R + 0.08, 264, z), (0.75, 0.12, 0.08))
    # camera brackets and masts at the shoulder: seen in 2021, their side is a guess
    for a, mast in ((174, 3.4), (342, 2.8)):
        K.frame((*C, GROUND), a)
        K.mat("steelD").box((R, -0.8, 13.9), (R + 1.1, 0.8, 14.0))
        K.beam((R, 0, 13.0), (R + 1.0, 0, 13.9), 0.1)
        K.tube((R + 0.9, 0.6, 14), (R + 0.9, 0.6, 14 + mast), 0.05, 8)
        K.mat("grey").box((R + 0.15, -0.7, 14), (R + 0.6, -0.1, 15.1))
        K.mat("white")
        for i, z in enumerate((14.25, 14.75, 15.25)):
            K.cbox((R + 0.95, -0.35 + 0.1 * i, z), (0.55, 0.28, 0.28))
        if a == 342:
            K.lathe((R + 1.0, 0.6, 16.3), (R + 1.25, 0.6, 16.4), [(0, 0.1), (1, 0.45)], 18)
    K.frame((*C, GROUND))
    K.mat("rust").tube(polar(R - 0.05, 236, 13.0), polar(R + 0.1, 236, 13.0), 0.5, 20)  # hatch


def kerb(K):
    """Kerb on the east side of the lot. Its line comes from the aerial, its height is a guess."""
    K.frame((0, 0, GROUND))
    K.mat("concL")
    for p, q in zip(EAST_KERB, EAST_KERB[1:]):
        K.beam((*p, 0.15), (*q, 0.15), 0.3)


def build():
    K = Kit("GRP_hopper")
    K.frame((*C, GROUND))
    body(K)
    legs(K)
    equipment(K)
    kerb(K)
    K.frame()
    return K.done()
