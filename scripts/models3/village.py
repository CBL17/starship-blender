"""Starbase village (Boca Chica Village): houses, small homes, caravans, streets, trees and shared buildings.

It lies 2.6 km south-west of the pad and north of the production site. State of late 2026.
Plan: work/sat/village.json, made by scripts/make_village.py from OpenStreetMap ((c) OpenStreetMap
contributors, ODbL), public lidar and a satellite image of November 2025. Roof shapes, trim, fences and
colours: RGV Aerial Photography's picture of 12 June 2026, which shows the south-west corner; the small homes
also from a press photo of May 2025.
Measured: outlines, most hall heights, heights of the houses that stood in 2018, tree crowns of 2018.
Guesses: all wall colours, windows and doors, heights of the newer houses, the insides of the car parks, and
everything marked "guess" below. Left out: vehicles, power lines, and what is being built on the bare plot
by the highway (Starship Park)."""

import json
import math
import os

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import delaunay_2d_cdt

import ground
from kit import COL, Kit, V, unit

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COL.update(
    {
        "vStreet": (0.47, 0.46, 0.47),
        "vConcrete": (0.70, 0.67, 0.62),
        "vPath": (0.74, 0.72, 0.68),
        "vPaved": (0.62, 0.59, 0.55),
        "vGravel": (0.60, 0.54, 0.46),
        "vEarth": (0.58, 0.48, 0.38),
        "vDry": (0.46, 0.41, 0.30),
        "vLawn": (0.35, 0.36, 0.22),
        "vTurf": (0.20, 0.32, 0.15),
        "vCourt": (0.82, 0.77, 0.66),
        "vWater": (0.12, 0.42, 0.50),
        "vRoof": (0.22, 0.235, 0.29),
        "vRoofBrown": (0.42, 0.34, 0.28),
        "vRoofPale": (0.72, 0.68, 0.60),
        "vRoofGreen": (0.45, 0.68, 0.60),
        "vMetal": (0.62, 0.64, 0.65),
        "vAlu": (0.86, 0.87, 0.89),
        "vSeam": (0.50, 0.51, 0.53),
        "vTrim": (0.87, 0.87, 0.85),
        "vWallDark": (0.17, 0.175, 0.19),
        "vWallGrey": (0.45, 0.46, 0.47),
        "vWallWhite": (0.80, 0.80, 0.78),
        "vBrick": (0.55, 0.36, 0.27),
        "vFence": (0.23, 0.18, 0.155),
        "vLeaf": (0.17, 0.25, 0.11),
        "vPalm": (0.25, 0.32, 0.16),
        "vBark": (0.36, 0.30, 0.24),
    }
)
ROOFS = {"dark": "vRoof", "brown": "vRoofBrown", "pale": "vRoofPale", "green": "vRoofGreen", "metal": "vRoof"}
BASE = 0.2  # level of the village: middle of its streets in the lidar, raised to meet the highway
STEP = 10.0  # grid of the ground heights
CLEAR = 0.1  # the village ground lies at least this far above the terrain of ground.py
TILE = 200.0  # metres
TOE, TOE_Z = 5.0, -1.9  # the edge slopes down this far, into the flats


class Land:
    """Height of the village ground: level, but lifted where the terrain sheet of ground.py is higher."""

    def __init__(s, outline):
        sheet = Kit("land")
        ground.terrain(sheet, [(0, 0), (1, 0), (1, 1), (0, 1)])
        low, high = np.min(outline, 0) - 60, np.max(outline, 0) + 60
        verts, faces = [], []
        for v, f, _ in sheet.d.values():
            v = np.array(v)
            f = np.array(f)
            if len(f):
                f = f[(v[f, :2].max(1) > low).all(1) & (v[f, :2].min(1) < high).all(1)]
                faces += (f + len(verts)).tolist()
                verts += v.tolist()
        tree = BVHTree.FromPolygons(verts, faces)
        s.low = low
        nx, ny = (int(n) + 2 for n in (high - low) / STEP)
        z = np.full((nx, ny), -9.0)
        for i in range(nx):
            for j in range(ny):
                hit = tree.ray_cast((*(low + (i * STEP, j * STEP)), 500), (0, 0, -1))[0]
                if hit:
                    z[i, j] = hit.z + CLEAR
        z = np.maximum(z, BASE)
        s.z = s.near(s.near(s.near(z, np.max), np.max), np.mean)

    @staticmethod
    def near(z, how):
        p = np.pad(z, 1, mode="edge")
        n, m = z.shape
        return how([p[i : i + n, j : j + m] for i in range(3) for j in range(3)], axis=0)

    def __call__(s, x, y):
        u, v = (x - s.low[0]) / STEP, (y - s.low[1]) / STEP
        i, j = int(u), int(v)
        u, v = u - i, v - j
        a, b, c, d = s.z[i, j], s.z[i + 1, j], s.z[i, j + 1], s.z[i + 1, j + 1]
        return float((a * (1 - u) + b * u) * (1 - v) + (c * (1 - u) + d * u) * v)


def within(points, rings):
    """Which points lie inside a polygon with holes."""
    hit = np.zeros(len(points), bool)
    x, y = points.T
    for ring in rings:
        for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1]):
            if y0 != y1:
                hit ^= ((y0 > y) != (y1 > y)) & (x < x0 + (y - y0) * (x1 - x0) / (y1 - y0))
    return hit


def surface(K, plan, land):
    """One sheet of ground cut into its surfaces, so no layer lies on another; then the slope round it."""
    outline = plan["land"]
    points, edges = [], []
    for ring in [outline] + [r for _, rings in plan["cover"] for r in rings]:
        n = len(points)
        edges += [(n + i, n + (i + 1) % len(ring)) for i in range(len(ring))]
        points += ring
    low, high = np.min(outline, 0), np.max(outline, 0)
    g = np.stack(np.meshgrid(np.arange(low[0], high[0], 20), np.arange(low[1], high[1], 20)), -1)
    g = g.reshape(-1, 2)
    points = points + g[within(g, [outline])].tolist()
    out, _, tris, *_rest = delaunay_2d_cdt([Vector(p) for p in points], edges, [], 0, 1e-3)
    xy = np.array([p[:] for p in out])
    tris = np.array(tris)
    middle = xy[tris].mean(1)
    name = np.where(within(middle, [outline]), "vLawn", "").astype(object)
    for m, rings in plan["cover"]:
        name[within(middle, rings) & (name == "vLawn")] = m
    verts = np.c_[xy, [land(*p) for p in xy]]
    for m in sorted(set(name) - {""}):
        used, index = np.unique(tris[name == m], return_inverse=True)
        K.mat(m).add(verts[used], index.reshape(-1, 3).tolist())

    n = len(outline)
    area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(outline, outline[1:] + outline[:1]))
    toe = []
    for i, p in enumerate(outline):
        a, b = unit(V(*p) - V(*outline[i - 1])), unit(V(*outline[(i + 1) % n]) - V(*p))
        d = unit(a + b) * (1 if area > 0 else -1)
        toe.append(V(*p) + V(d[1], -d[0]) * TOE)
    K.mat("vLawn").add(
        [(*p, land(*p)) for p in outline] + [(*p, TOE_Z) for p in toe],
        [(i, i + n, (i + 1) % n + n, (i + 1) % n) for i in range(n)],
    )


def hipped(rect, eave, slope, over):
    """Vertices and faces of a hipped roof over a rectangle."""
    x0, y0, x1, y1 = rect[0] - over, rect[1] - over, rect[2] + over, rect[3] + over
    half = min(x1 - x0, y1 - y0) / 2
    base = eave - over * slope
    top = base + half * slope
    corners = [(x0, y0, base), (x1, y0, base), (x1, y1, base), (x0, y1, base)]
    if x1 - x0 >= y1 - y0:
        ridge = [(x0 + half, (y0 + y1) / 2, top), (x1 - half, (y0 + y1) / 2, top)]
        faces = [(0, 1, 5, 4), (1, 2, 5), (2, 3, 4, 5), (3, 0, 4)]
    else:
        ridge = [((x0 + x1) / 2, y0 + half, top), ((x0 + x1) / 2, y1 - half, top)]
        faces = [(0, 1, 4), (1, 2, 5, 4), (2, 3, 5), (3, 0, 4, 5)]
    return corners + ridge, faces + [(3, 2, 1, 0)]


def window(K, p, d, width, z0, z1):
    """Glass in a pale frame on a wall: p = middle, d = direction along the wall, outside right."""
    out = V(d[1], -d[0])
    for m, grow, depth in (("vTrim", 0.12, 0.05), ("glass", 0, 0.09)):
        c = p + out * (depth / 2 - 0.02)
        a, b = c - d * (width / 2 + grow), c + d * (width / 2 + grow)
        K.mat(m).beam((*a, (z0 + z1) / 2), (*b, (z0 + z1) / 2), depth + 0.04, z1 - z0 + 2 * grow)


def house(K, b, z, g):
    """Single-storey house with hipped roofs, eaves trim, windows and a garage door."""
    K.frame((0, 0, z), b["angle"])
    rects, eave = b["rects"], b["eave"]
    if b["old"]:  # dark roofs: renovated, brick painted black (press, 2021); the others keep their brick
        wall = "vWallDark" if b["roof"] in ("dark", "metal") else ("vBrick", "vWallWhite")[g.integers(2)]
    else:
        wall = ("vWallWhite", "vWallGrey", "vWallDark", "vWallDark", "vWallDark")[g.integers(5)]
    over = 0.5
    for r in rects:
        K.mat(wall).box((r[0], r[1], -0.4), (r[2], r[3], eave))
        e = eave - over * b["slope"]
        K.mat("vTrim").box((r[0] - over, r[1] - over, e - 0.16), (r[2] + over, r[3] + over, e - 0.01))
    verts, faces = [], []
    for r in rects:
        v, f = hipped(r, eave, b["slope"], over + 0.04)
        faces += [tuple(i + len(verts) for i in q) for q in f]
        verts += v
    K.mat(ROOFS[b["roof"]]).add(verts, faces)

    def hidden(p):
        return any(r[0] + 0.1 < p[0] < r[2] - 0.1 and r[1] + 0.1 < p[1] < r[3] - 0.1 for r in rects)

    door = None
    if "garage" in b:
        x, y, yaw = b["garage"]
        a = math.radians(-b["angle"])
        door = V(x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a))
    done = []
    for r in rects:
        c = [V(r[0], r[1]), V(r[2], r[1]), V(r[2], r[3]), V(r[0], r[3])]
        for p, q in zip(c, c[1:] + c[:1]):
            length = math.dist(p, q)
            d = (q - p) / length
            out = V(d[1], -d[0])
            for t in np.arange(1.9, length - 1.2, 3.8):
                w = p + d * t
                blocked = hidden(w + out * 0.4) or hidden(w + out * 0.4 + d) or hidden(w + out * 0.4 - d)
                if blocked or any(math.dist(w, o) < 2.2 for o in done):
                    continue
                if door is not None and math.dist(w, door) < 3.9:
                    continue
                done.append(w)
                window(K, w, d, 1.5, 0.95, 2.25)
    K.frame()
    if "garage" in b:
        x, y, yaw = b["garage"]
        K.frame((x, y, z), yaw)
        K.mat("vTrim").box((-2.6, -0.1, 0), (2.6, 0.1, 2.4))
        K.mat("vWallWhite" if wall == "vWallDark" else "vWallDark")
        for i in range(4):
            K.box((-2.45, -0.14, 0.05 + i * 0.56), (2.45, 0.14, 0.57 + i * 0.56))
        K.frame()


def gable_roof(K, m, half_length, half_width, eave, rise, over=0.35, thick=0.14):
    K.mat(m)
    run = half_width + over
    low = eave - over * rise / half_width
    for s in (-1, 1):
        a = V(half_length + over, 0, 0)
        lo, hi = V(0, s * run, low), V(0, 0, eave + rise)
        q = [lo - a, lo + a, hi + a, hi - a]
        K.slab([p + V(0, 0, thick) for p in (q if s < 0 else q[::-1])], thick)


def cabin(K, b, z, g):
    """Small factory-built home on a skirt, with a metal gable roof and a covered porch at one end."""
    x, y, length, width, yaw = b["at"]
    K.frame((x, y, z), yaw)
    a, w = length / 2, width / 2
    floor, eave, rise, porch = 0.65, 3.35, 0.24 * width, min(2.4, 0.2 * length)
    wall = ("vWallDark", "vWallGrey", "vWallWhite")[g.integers(3)]
    K.mat("vTrim").box((-a, -w, -0.3), (a, w, floor))
    K.mat(wall).extr([(-w, floor), (w, floor), (w, eave), (0, eave + rise), (-w, eave)], -a, a - porch, "x")
    gable_roof(K, "vMetal" if b["roof"] != "dark" else "vRoof", a, w, eave, rise)
    K.mat("vTrim")
    for s in (-1, 1):
        K.box((-a - 0.3, s * (w + 0.3) - 0.04, eave - 0.28), (a + 0.3, s * (w + 0.3) + 0.04, eave - 0.06))
        K.beam((a - 0.12, s * (w - 0.12), floor), (a - 0.12, s * (w - 0.12), eave), 0.18)
        K.mat("black")
        for h in (0.45, 0.95):
            K.beam((a - porch, s * (w - 0.1), floor + h), (a - 0.1, s * (w - 0.1), floor + h), 0.05)
        for t in np.linspace(-a + 1.6, a - porch - 1.4, max(2, round(length / 4.5))):
            window(K, V(t, s * w), V(-s, 0), 1.1, 1.6, 2.75)
        K.mat("vTrim")
    window(K, V(a - porch, -0.5 * w), V(0, 1), 1.0, 1.6, 2.75)
    K.mat("black").box((a - porch, 0.15 * w, floor), (a - porch + 0.05, 0.15 * w + 0.95, floor + 2.05))
    K.mat("vWallGrey").box((a, -0.6, -0.1), (a + 0.6, 0.6, 0.33))
    K.frame()


class Shell:
    """Skin of an aluminium travel trailer: one cross-section, shrinking to a rounded cap at both ends.

    Overall sizes are Airstream's published ones: 2.58 m wide (2.44 m for the short models), 2.95 m high with
    the air conditioner. The curves are drawn from how these trailers generally look."""

    CAP, POWER, MID = 1.15, 2.5, 1.32  # length of an end cap, its roundness, height the caps shrink to

    def __init__(s, length, width):
        s.a, s.w = length / 2, width / 2
        s.body = s.a - s.CAP
        arc = np.linspace(0, math.pi / 2, 8)
        # half section from the belly up to the middle of the roof: y, z
        s.half = [(0, 0.47), (0.72 * s.w, 0.47), (0.93 * s.w, 0.58), (s.w, 0.82), (s.w, 1.35)]
        s.half += [(s.w * math.cos(t) ** 0.8, 1.78 + 0.86 * math.sin(t) ** 0.9) for t in arc]
        s.half = np.array(s.half)

    def shrink(s, x):
        t = min(max((abs(x) - s.body) / s.CAP, 0), 1)
        return max(1 - t**s.POWER, 0) ** (1 / s.POWER)

    def side(s, x, z, sign):
        """Point on the left (sign 1) or right skin."""
        k = max(s.shrink(x), 0.05)
        up = np.maximum.accumulate(s.half[2:-1, 1])
        y = np.interp(s.MID + (z - s.MID) / k, up, s.half[2:-1, 0])
        return V(x, sign * y * k, z)

    def end(s, y, z, sign):
        """Point on the front (sign 1) or rear cap."""
        up = s.half[2:-1, 1]
        low, high = 0.02, 1.0
        for _ in range(18):
            k = (low + high) / 2
            h = s.MID + (z - s.MID) / k
            inside = up[0] < h < up[-1] and abs(y) / k < np.interp(h, up, s.half[2:-1, 0])
            low, high = (low, k) if inside else (k, high)
        return V(sign * (s.body + s.CAP * (1 - high**s.POWER) ** (1 / s.POWER)), y, z)

    def ring(s, x, lift=0.0):
        """Closed cross-section at x."""
        k = s.shrink(x)
        right = [(x, -y * k, s.MID + (z - s.MID) * k) for y, z in s.half]
        left = [(x, -p[1], p[2]) for p in right[-2:0:-1]]
        line = np.array(right + left)
        away = line - (x, 0, s.MID)
        return line + away / np.linalg.norm(away, axis=1)[:, None] * lift


def patch(K, m, at, u, v, lift, nu=2, nv=3):
    """Panel that follows the skin. at(u, v) gives a point of it; the panel stands `lift` outside."""
    pts = np.array([[at(a, b) for a in np.linspace(*u, nu + 1)] for b in np.linspace(*v, nv + 1)])
    c = pts.reshape(-1, 3)
    n = unit(np.cross(pts[0, -1] - pts[0, 0], pts[-1, 0] - pts[0, 0]))
    if n @ (c.mean(0) - V(0, 0, 1.3)) < 0:
        n = -n
    k = nu + 1
    quads = [
        (j * k + i, j * k + i + 1, (j + 1) * k + i + 1, (j + 1) * k + i) for j in range(nv) for i in range(nu)
    ]
    edge = [*range(k), *range(2 * k - 1, k * (nv + 1), k), *range(k * (nv + 1) - 2, k * nv - 1, -1)]
    edge += [*range(k * (nv - 1), 0, -k)]
    m0 = len(c)
    sides = [(p, q, q + m0, p + m0) for p, q in zip(edge, edge[1:] + edge[:1])]
    K.mat(m).add(np.r_[c + n * lift, c - n * 0.03], quads + sides)  # open at the back, inside the wall


def framed(K, at, u, v, nu=1, nv=2, frame=0.035):
    patch(K, "vSeam", at, (u[0] - frame, u[1] + frame), (v[0] - frame, v[1] + frame), 0.012, nu, nv)
    patch(K, "glass", at, u, v, 0.022, nu, nv)


def airstream(K, b, z):
    """Aluminium travel trailer with end caps, seams, windows, door, rolled awning, roof units and hitch.

    Which way each one faces is a guess. RGV's picture shows a dark unit on every roof, no awning out."""
    x, y, length, width, yaw = b["at"]
    length += max(
        2.55 - width, 0
    )  # narrow outlines are drawn too small on the map: compared with the picture
    K.frame((x, y, z), yaw)
    s = Shell(length, 2.58 if length > 6 else 2.44)
    a, w, body = s.a, s.w, s.body

    caps = [body + s.CAP * t for t in (0, 0.36, 0.63, 0.82, 0.94, 0.995)]
    stations = [-c for c in caps[::-1]] + caps
    rings = [s.ring(t) for t in stations]
    n = len(rings[0])
    faces = [
        (i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k)
        for i in range(len(rings) - 1)
        for k in range(n)
    ]
    faces += [tuple(range(n)), tuple((len(rings) - 1) * n + k for k in range(n - 1, -1, -1))]
    K.mat("vAlu").add(np.concatenate(rings), faces)

    # riveted seams: hoops round the body, gores over the caps, the rub rail
    K.mat("vSeam")
    for t in np.linspace(-body, body, max(3, round(2 * body / 1.2) + 1)):
        p, q = s.ring(t - 0.012, 0.006)[2:-1], s.ring(t + 0.012, 0.006)[2:-1]
        m = len(p)
        K.add(np.r_[p, q], [(i, i + 1, i + 1 + m, i + m) for i in range(m - 1)])
    lifted = [s.ring(t, 0.007) for t in caps[:-1]]
    for k in (5, 7, 9, n - 5, n - 7, n - 9):
        for sign in (-1, 1):
            line = [r[k] * (sign, 1, 1) for r in lifted]
            strip = [p + V(0, d, 0) for p in line for d in (-0.012, 0.012)]
            K.add(strip, [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(len(line) - 1)])
    for side in (-1, 1):
        K.beam((-body, side * (w + 0.005), 0.86), (body, side * (w + 0.005), 0.86), 0.03, 0.05)

    left, right = (lambda u, v: s.side(u, v, 1)), (lambda u, v: s.side(u, v, -1))
    front, rear = (lambda u, v: s.end(u, v, 1)), (lambda u, v: s.end(u, v, -1))
    # windows: three-piece wrap at the front, one at the rear, a row on each side
    framed(K, front, (-0.42, 0.42), (1.45, 2.05), 3, 2)
    for side in (-1, 1):
        framed(K, front, tuple(sorted((side * 0.52, side * 0.92))), (1.45, 1.98), 2, 2)
    framed(K, rear, (-0.45, 0.45), (1.5, 2.0), 3, 2)
    size = 0.38
    for t in np.linspace(-body + 0.45, body - 0.45, 4 if length > 7 else 3):
        framed(K, left, (t - size, t + size), (1.42, 1.98))
    door = body - 0.55
    for t in np.linspace(-body + 0.45, door - 1.15, 3 if length > 7 else 2):
        framed(K, right, (t - size, t + size), (1.42, 1.98))
    # entrance door on the right, with its window, handle and fold-out step
    patch(K, "vSeam", right, (door - 0.37, door + 0.37), (0.6, 2.28), 0.008, 1, 5)
    patch(K, "vAlu", right, (door - 0.34, door + 0.34), (0.63, 2.25), 0.018, 1, 5)
    framed(K, right, (door - 0.2, door + 0.2), (1.45, 1.95), 1)
    K.mat("black").cbox((door - 0.27, -w - 0.03, 1.28), (0.05, 0.05, 0.16))
    K.mat("steelD").box((door - 0.32, -w - 0.42, 0.27), (door + 0.32, -w + 0.1, 0.31))
    # hatches and vents
    patch(K, "vSeam", left, (-0.3, 0.1), (1.0, 1.25), 0.008, 1, 1)
    patch(K, "vSeam", left, (body - 0.5, body + 0.05), (0.95, 1.2), 0.008, 1, 1)
    # awning rolled up under the right roof edge, on two folded arms
    reach = body - 0.1
    p = s.side(0, 2.16, -1)
    K.mat("vTrim").tube((-reach, p[1] - 0.09, 2.2), (reach, p[1] - 0.09, 2.2), 0.065, 8)
    K.mat("steelD")
    for t in (-reach, door + 0.48):
        K.beam((t, -w - 0.05, 0.9), (t, p[1] - 0.07, 2.2), 0.045, 0.03)

    # roof: air conditioner, two vents, plumbing stack
    top = s.half[-1, 1]
    K.mat("vWallDark").hexa(
        [
            (-0.5, -0.33, top - 0.05),
            (0.5, -0.33, top - 0.05),
            (0.5, 0.33, top - 0.05),
            (-0.5, 0.33, top - 0.05),
        ]
        + [
            (-0.42, -0.26, top + 0.3),
            (0.3, -0.26, top + 0.3),
            (0.3, 0.26, top + 0.3),
            (-0.42, 0.26, top + 0.3),
        ]
    )
    K.mat("vTrim")
    for t in (-0.62 * body - 0.35, 0.62 * body + 0.35):
        K.cbox((t, 0, top + 0.03), (0.42, 0.42, 0.12))
    K.tube((-0.4 * body - 0.4, 0.4, top - 0.1), (-0.4 * body - 0.4, 0.4, top + 0.1), 0.04, 6)

    # wheels in dark arches, one axle or two, a little behind the middle
    axles = (-0.75, 0.1) if length > 6.6 else (-0.35,)
    for side, skin in ((1, left), (-1, right)):
        ends = axles[0] - 0.44, axles[-1] + 0.44
        patch(K, "vSeam", skin, (ends[0] - 0.05, ends[1] + 0.05), (0.6, 0.98), 0.012, 1, 2)
        patch(K, "black", skin, ends, (0.6, 0.93), 0.02, 1, 2)
        for t in axles:
            K.mat("black").tube((t, side * (w - 0.24), 0.35), (t, side * (w + 0.035), 0.35), 0.35, 12)
            K.mat("steel").tube((t, side * w, 0.35), (t, side * (w + 0.05), 0.35), 0.19, 8)
    # frame, bumper, tail lamps, hitch with jack and gas-bottle cover, corner stabilisers
    K.mat("steelD")
    K.beam((-a - 0.12, -0.8, 0.52), (-a - 0.12, 0.8, 0.52), 0.12, 0.1)
    for side in (-1, 1):
        K.beam((-a - 0.12, side * 0.55, 0.52), (-body, side * 0.55, 0.52), 0.07, 0.1)
        K.beam((body, side * 0.62, 0.5), (a + 1.0, side * 0.04, 0.5), 0.07, 0.12)
        for t in (-body, body):
            K.beam((t, side * 0.7, 0.5), (t, side * 0.9, 0.02), 0.05)
            K.cbox((t, side * 0.9, 0.02), (0.16, 0.16, 0.04))
    K.cbox((a + 1.05, 0, 0.53), (0.24, 0.1, 0.12))
    K.tube((a + 0.72, 0, 0.0), (a + 0.72, 0, 1.0), 0.035, 8)
    K.mat("vTrim").hexa(
        [(a + 0.06, -0.36, 0.56), (a + 0.52, -0.3, 0.56), (a + 0.52, 0.3, 0.56), (a + 0.06, 0.36, 0.56)]
        + [(a + 0.1, -0.32, 1.12), (a + 0.44, -0.26, 1.12), (a + 0.44, 0.26, 1.12), (a + 0.1, 0.32, 1.12)]
    )
    for side in (-1, 1):
        patch(K, "red", rear, tuple(sorted((side * 0.72, side * 0.86))), (0.95, 1.2), 0.03, 1, 1)
    K.frame()


def hall(K, b, z):
    """Metal building with a low gable roof."""
    x, y, length, width, yaw = b["at"]
    K.frame((x, y, z), yaw)
    a, w, rise = length / 2, width / 2, b["rise"]
    eave = b["height"] - rise
    K.mat("vWallWhite").extr([(-w, -0.4), (w, -0.4), (w, eave), (0, eave + rise), (-w, eave)], -a, a, "x")
    gable_roof(K, "white", a, w, eave, rise, 0.25)
    K.mat("vTrim")
    for t in np.arange(-a + 3, a - 1, 6.0):  # cladding joints
        for s in (-1, 1):
            K.box((t, s * w - 0.05, 0), (t + 0.18, s * w + 0.05, eave - 0.1))
    tall = min(eave - 0.8, 5.5)
    for t in np.arange(-a + 6, a - 4, 12.0):  # guess: doors
        K.mat("vWallGrey").box((t - 2, -w - 0.08, 0), (t + 2, -w, tall))
    K.frame()


def long_gable(K, b, z):
    """Large plain building with a raised strip along the ridge. Height: guess."""
    x, y, length, width, yaw = b["at"]
    K.frame((x, y, z), yaw)
    a, w = length / 2, width / 2
    eave, rise = 4.6, 2.2
    K.mat("vWallDark").extr([(-w, -0.4), (w, -0.4), (w, eave), (0, eave + rise), (-w, eave)], -a, a, "x")
    gable_roof(K, "vRoof", a, w, eave, rise, 0.4)
    K.mat("vMetal").box((-a + 1, -0.35, eave + rise), (a - 1, 0.35, eave + rise + 0.35))
    for s in (-1, 1):
        for t in np.arange(-a + 2.5, a - 1.5, 4.0):
            window(K, V(t, s * w), V(-s, 0), 1.6, 1.0, 2.6)
    for s in (-1, 1):
        window(K, V(s * a, 0), V(0, s), 3.0, 0.4, 3.4)
    K.frame()


def pleated(K, b, z):
    """Long building under a row of folded roofs. Height: read off its shadow, about 1.5 m uncertain."""
    x, y, length, width, yaw = b["at"]
    K.frame((x, y, z), yaw)
    a, w, n = length / 2, width / 2, b["folds"]
    eave, rise = 5.2, 1.5
    pitch = length / n
    top = []
    for i in range(n):
        top += [(-a + i * pitch, eave), (-a + (i + 0.5) * pitch, eave + rise)]
    top.append((a, eave))
    K.mat("vWallDark").extr([(-a, -0.4), *[(t, h - 0.02) for t, h in top], (a, -0.4)][::-1], -w, w, "y")
    K.mat("vRoof")
    for (x0, z0), (x1, z1) in zip(top, top[1:]):
        o = 0.8
        K.slab(
            [
                (x0, -w - o, z0 + 0.15),
                (x1, -w - o, z1 + 0.15),
                (x1, w + o, z1 + 0.15),
                (x0, w + o, z0 + 0.15),
            ],
            0.15,
        )
    for i in range(n):
        c = -a + (i + 0.5) * pitch
        for s in (-1, 1):
            window(K, V(c, s * w), V(-s, 0), pitch * 0.6, 0.3, 2.6)
            window(K, V(c, s * w), V(-s, 0), pitch * 0.6, 3.4, 5.0)
    K.frame()


def flat(K, b, z):
    """Flat-roofed building on its real outline."""
    line, top = b["outline"], b["height"]
    K.frame((0, 0, z))
    K.mat("vWallDark").prism(line, -0.4, top - 0.3)
    c = np.mean(line, 0)
    wide = [tuple(p + unit(p - c) * 0.6) for p in np.array(line)]
    K.mat(ROOFS[b["roof"]]).prism(wide, top - 0.3, top)
    for p, q in zip(line, line[1:] + line[:1]):
        length = math.dist(p, q)
        if length > 4:
            p, q = V(*p), V(*q)
            d = unit(q - p)
            if (V(d[1], -d[0]) @ ((p + q) / 2 - c)) < 0:
                d = -d
            for t in np.arange(2, length - 1.4, 3.4):
                window(K, p + unit(q - p) * t, d, 2.4, 0.5, 2.8)
    K.frame()


def small(K, b, z, g):
    """Sheds, shelters, tanks and the round observatory building."""
    x, y, length, width, yaw = b["at"]
    K.frame((x, y, z), yaw)
    a, w = length / 2, width / 2
    kind = b["kind"]
    if kind == "shed":
        K.mat(("vWallWhite", "vWallGrey", "vWallDark")[g.integers(3)]).box((-a, -w, -0.3), (a, w, 2.5))
        gable_roof(K, ROOFS[b["roof"]], a, w, 2.5, 0.16 * width, 0.15, 0.1)
        K.mat("vTrim").box((a, -0.5, 0), (a + 0.05, 0.5, 2.05))
    elif kind == "shelter":
        K.mat("vWallGrey")
        for i in (-1, 1):
            for j in (-1, 1):
                K.beam((i * (a - 0.3), j * (w - 0.3), -0.2), (i * (a - 0.3), j * (w - 0.3), 2.7), 0.2)
        v, f = hipped((-a, -w, a, w), 2.75, 0.35, 0.3)
        K.mat("vRoof").add(v, f)
    elif kind == "tank":
        K.mat("vWallDark" if b["roof"] == "dark" else "vTrim")
        K.lathe((0, 0, -0.1), (0, 0, b["height"]), [(0, a), (0.9, a), (1, 0.3)], 20)
    else:
        K.mat("vWallWhite").tube((0, 0, -0.1), (0, 0, 2.2), a, 24)
        dome = [(math.sin(t), a * math.cos(t)) for t in np.linspace(0, math.pi / 2 - 0.05, 7)]
        K.mat("vTrim").lathe((0, 0, 2.2), (0, 0, 2.2 + a), dome, 24)
    K.frame()


def fence(K, line, land, height):
    for a, b in zip(line, line[1:]):
        length = math.dist(a, b)
        if length < 0.4:
            continue
        a, b = V(*a, land(*a) + height / 2), V(*b, land(*b) + height / 2)
        K.beam(a, b, 0.07, height)
        for t in np.linspace(0, 1, max(2, round(length / 5) + 1)):
            p = a + (b - a) * t
            K.beam(p - V(0, 0, height / 2 + 0.2), p + V(0, 0, height / 2 + 0.06), 0.12)


def tree(K, x, y, z, r, height, g):
    """Broad crown of three rough lobes on a short trunk."""
    K.mat("vBark").tube((x, y, z - 0.3), (x, y, z + height * 0.5), 0.1 + 0.02 * height, 6, 0.08)
    K.mat("vLeaf")
    n, rings = 7, 4
    for i in range(3 if height > 4.2 else 2):
        t = 2 * math.pi * (i / 3 + g.random())
        o = r * (0.38 if i else 0.1)
        c = V(x + o * math.cos(t), y + o * math.sin(t), z + height * (0.62 - 0.1 * i))
        size = V(r * 0.78, r * 0.78, height * 0.36) * (1 - 0.12 * i)
        verts = [c - V(0, 0, size[2])]
        for j in range(1, rings):
            e = -math.pi / 2 + math.pi * j / rings
            for k in range(n):
                u = 2 * math.pi * (k + 0.5 * (j % 2)) / n
                s = 1 + 0.3 * (g.random() - 0.5)
                verts.append(
                    c + size * V(math.cos(e) * math.cos(u), math.cos(e) * math.sin(u), math.sin(e)) * s
                )
        verts.append(c + V(0, 0, size[2]))
        last = len(verts) - 1
        faces = [(0, 1 + (k + 1) % n, 1 + k) for k in range(n)]
        for j in range(rings - 2):
            p, q = 1 + j * n, 1 + (j + 1) * n
            faces += [(p + k, p + (k + 1) % n, q + (k + 1) % n, q + k) for k in range(n)]
        p = 1 + (rings - 2) * n
        faces += [(p + k, p + (k + 1) % n, last) for k in range(n)]
        K.add(verts, faces)


def palm(K, x, y, z, g):
    """Young street palm. Height, about 5 m to the crown's top: judged from its size beside the houses."""
    height = 3.2 + 0.7 * g.random()
    K.mat("vBark").tube((x, y, z - 0.2), (x, y, z + height), 0.2, 6, 0.15)
    K.mat("vPalm")
    top = V(x, y, z + height)
    n = 10
    for i in range(n):
        u = 2 * math.pi * (i + 0.6 * g.random()) / n
        d, side = V(math.cos(u), math.sin(u), 0), V(-math.sin(u), math.cos(u), 0)
        lift = 0.9 if i % 2 else 0.35
        a, b, c = top, top + d * 1.0 + V(0, 0, lift), top + d * 1.95 + V(0, 0, lift - 0.75)
        # two-sided blades folded along the rib
        v = [a, b - side * 0.34 - V(0, 0, 0.12), b, b + side * 0.34 - V(0, 0, 0.12), c]
        K.add(v, [(0, 1, 2), (0, 2, 3), (1, 4, 2), (2, 4, 3)])


def build():
    with open(ROOT + "/work/sat/village.json") as f:
        plan = json.load(f)
    g = np.random.default_rng(23)
    land = Land(plan["land"])
    whole = Kit("GRP_village")
    surface(whole, plan, land)
    tiles = {}

    def tile(p):
        """The kit for a place. The web export only packs meshes under 300 m wide, hence the tiles."""
        key = f"GRP_village{int(p[0] // TILE)}{int(p[1] // TILE)}"
        return tiles.setdefault(key, Kit(key))

    simple = {"airstream": airstream, "hall": hall, "gable": long_gable, "pleated": pleated, "flat": flat}
    for b in plan["buildings"]:
        at = b["at"][:2]
        if b["kind"] in simple:
            simple[b["kind"]](tile(at), b, land(*at))
        else:
            {"house": house, "cabin": cabin}.get(b["kind"], small)(tile(at), b, land(*at), g)
    for lines, height in ((plan["fences"], 1.8), (plan["screens"], 2.2)):
        for line in lines:
            fence(tile(np.mean(line, 0)).mat("vFence"), line, land, height)
    for x, y, r, height in plan["trees"]:
        tree(tile((x, y)), x, y, land(x, y), r, height, g)
    for x, y in plan["palms"]:
        palm(tile((x, y)), x, y, land(x, y), g)
    root = whole.done()
    for kit in tiles.values():
        part = kit.done()
        for o in list(part.children):
            o.parent = root
        bpy.data.objects.remove(part)
    return root
