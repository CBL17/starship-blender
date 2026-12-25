"""The beach by the launch site: sand, breaking waves and dune relief for ground.py.

Data: work/sat/terrain.npz.

The satellite image that the terrain comes from shows a band of white water up to 100 m wide, and lidar
gives the sand only coarsely. So the plan is measured (foot of the dunes, line of the coast) and the rest
is made up to look right from eye level: the water's edge lies about 20 m further out, the beach has a
smooth profile, and the white water is rows of breakers. All positions here are East, North in metres, as
in terrain.npz."""

import numpy as np

from site_plan import ROAD

SEA_Z = -1.2  # sea level in terrain.npz
WIDER = 21.0  # metres of sand added to the sea side of the measured beach
SOUTH, NORTH = -3900.0, 4000.0  # the coast is reshaped between these
FADE = 500.0  # and goes back to the measured line over this distance
ROAD_END = 20.0  # north of the end of Highway 4, where people get to the beach
BERM = 1.55  # height of the beach at the foot of the dunes, above the sea
ACROSS = (0.03, 0.06, 0.1, 0.15, 0.21, 0.28, 0.36, 0.45, 0.55, 0.65, 0.75, 0.84, 0.92)  # rows of the beach
WASH = 14.0  # the water sheet starts this far inland, under the sand
SURF = 190.0  # and is this wide
WAVE = 26.0  # from one row of breakers to the next
BELT = 90.0  # width of the dunes that get finer relief


def noise(p, size, seed=0):
    """Smooth noise, -1..1, with bumps about `size` metres apart. p: (n, 2)"""
    p = np.asarray(p, float) / size + 1000
    i = np.floor(p).astype(np.int64)
    f = p - i
    f = f * f * (3 - 2 * f)

    def corner(dx, dy):
        h = (i[:, 0] + dx) * 374761393 + (i[:, 1] + dy) * 668265263 + seed * 144269
        h = ((h ^ (h >> 13)) * 1274126177) & 0x7FFFFFFF
        return ((h ^ (h >> 16)) & 0xFFFF) / 32767.5 - 1

    low = corner(0, 0) * (1 - f[:, 0]) + corner(1, 0) * f[:, 0]
    high = corner(0, 1) * (1 - f[:, 0]) + corner(1, 1) * f[:, 0]
    return low * (1 - f[:, 1]) + high * f[:, 1]


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Coast:
    """Reads the coast from the class borders: chains of (vertex numbers, class on the left, on the right)."""

    def __init__(s, v, chains, names, rotation):
        s.names = names
        s.road = np.array(ROAD) @ rotation
        sea, foam, beach = (names.index(n) for n in ("sea", "foam", "beach"))
        edge = [c for c in chains if {c[1], c[2]} == {foam, beach}]
        assert len(edge) == 1, "the sea side of the beach should be one line"
        s.edge = edge[0]
        s.shore = v[s.edge[0]][::-1]  # from south to north
        ids = [c[0] for c in chains if beach in c[1:3] and not {sea, foam} & {c[1], c[2]}]
        foot = v[np.unique(np.concatenate(ids))]
        s.foot = foot[np.argsort(foot[:, 1])]
        steps = [0.0]
        while steps[-1] < 4200:
            steps.append(steps[-1] + (3 if steps[-1] < 450 else min(3 + (steps[-1] - 450) * 0.025, 60)))
        steps = np.array(steps)
        n = np.r_[ROAD_END - steps[:0:-1], ROAD_END + steps]
        s.rows = n[(n > SOUTH) & (n < NORTH)]

    def toe(s, n):
        """East and height of the foot of the dunes"""
        return np.interp(n, s.foot[:, 1], s.foot[:, 0]), np.interp(n, s.foot[:, 1], s.foot[:, 2])

    def ends(s, n):
        return smooth(0, FADE, np.minimum(n - SOUTH, NORTH - n))

    def water(s, n):
        """East of the new water's edge"""
        old = np.interp(n, s.shore[:, 1], s.shore[:, 0])
        along = np.c_[n, n * 0]
        curve = 4.0 * noise(along, 130, 1) + 1.6 * noise(along, 34, 2)
        return old + (WIDER + curve) * s.ends(n)

    def height(s, p):
        """Height of the beach: face of the dunes, small new dunes, a dry flat, a slope into the water"""
        e, n = p.T
        foot, top = s.toe(n)
        width = s.water(n) - foot
        d = e - foot
        t = np.clip(d / width, 0, 1)
        z = SEA_Z + BERM * (1 - t) ** 1.25
        z += (top - SEA_Z - BERM) * np.exp(-((np.maximum(d, 0) / 8) ** 1.3))
        inner = smooth(0, 0.12, t) * smooth(0, 0.35, 1 - t)
        z += 0.10 * inner * noise(p, 9, 3) + 0.05 * inner * noise(p, 4, 4)
        young = np.maximum(noise(p, 13, 5), 0) * np.exp(-(((d - 11) / 5) ** 2))
        return z + 0.55 * young * smooth(0, 4, d)

    def reshape(s, v, chains):
        """Vertices and class borders with the new beach; white water becomes sea."""
        n = s.rows
        foot, _ = s.toe(n)
        water = s.water(n)
        grid = [np.c_[foot + (water - foot) * t, n] for t in ACROSS]
        # shift every other row half a step, or the triangles line up in stripes
        half = np.r_[np.diff(n) / 2, 0]
        for g in grid[1::2]:
            g[:, 1] += half * 0.9
        grid = np.concatenate(grid)
        old_foot, _ = s.toe(v[:, 1])
        inside = (v[:, 0] > old_foot + 0.5) & (v[:, 0] < s.water(v[:, 1]) - 0.2)
        inside &= (v[:, 1] > SOUTH) & (v[:, 1] < NORTH)
        v = v.copy()
        v[inside, 2] = s.height(v[inside, :2])
        first = len(v)
        line = np.c_[water, n, np.full(len(n), SEA_Z)]
        v = np.concatenate([v, line, np.c_[grid, s.height(grid)]])

        ids, left, right = s.edge
        ids = np.array(ids)
        new = np.r_[
            ids[v[ids, 1] >= NORTH], np.arange(first + len(n) - 1, first - 1, -1), ids[v[ids, 1] <= SOUTH]
        ]
        sea, foam = s.names.index("sea"), s.names.index("foam")
        out = []
        for c in chains:
            c = (new.tolist(), left, right) if c is s.edge else c
            out.append((c[0], *(sea if k == foam else k for k in c[1:3])))
        return v, out

    def surf(s):
        """The breaking waves: vertices, faces, and per vertex the place in the pattern of breakers, 0..1.

        It lies on the sea sheet and runs under the sand, so the water's edge is where the two meet."""
        n = s.rows
        off = np.r_[np.arange(-WASH, 131, 3.0), np.arange(136, SURF - WASH + 0.1, 8)]
        e = s.water(n)[:, None] + off
        p = np.c_[e.ravel(), np.repeat(n, len(off))]
        d = np.tile(off, len(n))
        along = p * (0.25, 1)  # crests are long and nearly parallel to the shore
        bend = (9 * noise(along, 70, 6) + 3.5 * noise(along, 22, 7)) * smooth(-2, 30, d)
        at = d + bend
        s_ = (at / WAVE) % 1.0
        crest = smooth(0, 0.1, s_) * (1 - s_) ** 2
        big = 0.6 + 0.4 * noise(along, 90, 8)
        z = 0.75 * big * crest * smooth(4, 40, d) * (1 - smooth(120, SURF - WASH - 10, d))
        # tongues of water that run up the sand
        run = 1 - smooth(-6, 14, d)
        z += 0.05 + run * (0.06 + 0.07 * noise(np.c_[p[:, 1], p[:, 1] * 0], 11, 9))
        z -= 0.3 * smooth(SURF - WASH - 14, SURF - WASH, d)
        z -= 0.6 * (1 - s.ends(p[:, 1])) ** 4
        w = len(off)
        i = (np.arange(len(n) - 1)[:, None] * w + np.arange(w - 1)).ravel()
        faces = np.c_[i, i + 1, i + w + 1, i + w]
        return np.c_[p, SEA_Z + z], faces, np.clip((at + WASH) / SURF, 0, 1)

    def road_distance(s, p):
        """Metres to the centre line of the road"""
        best = np.full(len(p), 1e9)
        for a, b in zip(s.road, s.road[1:]):
            u = b - a
            t = np.clip((p - a) @ u / (u @ u), 0, 1)
            best = np.minimum(best, np.hypot(*(p - a - t[:, None] * u).T))
        return best

    def dunes(s, p):
        """1 in the belt of dunes beside the end of the road, fading out to 0"""
        e, n = p.T
        d = s.toe(n)[0] - e
        w = smooth(0, 5, d) * (1 - smooth(BELT - 25, BELT, d)) * (1 - smooth(650, 800, abs(n - ROAD_END)))
        return w * smooth(12, 24, s.road_distance(p))

    def calm(s, p, z, tris):
        """Heights with the steep steps in the dunes evened out"""
        w = 0.6 * s.dunes(p)
        pairs = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
        pairs = np.concatenate([pairs, pairs[:, ::-1]])
        weight = 1 / np.maximum(np.hypot(*(p[pairs[:, 0]] - p[pairs[:, 1]]).T), 1)
        total = np.bincount(pairs[:, 0], weight, len(p))
        for _ in range(9):
            mean = np.bincount(pairs[:, 0], weight * z[pairs[:, 1]], len(p)) / np.maximum(total, 1e-9)
            z = z + w * (mean - z)
        return z

    def hummocks(s, p):
        """Small dunes on top of the lidar's: metres"""
        return s.dunes(p) * (0.38 * noise(p, 15, 10) + 0.22 * noise(p, 6.5, 11))


def gradients(xy, z, tris):
    """Slope of the surface at every vertex"""
    a, b, c = (np.c_[xy, z][tris[:, k]] for k in range(3))
    n = np.cross(b - a, c - a)
    total = np.zeros((len(xy), 3))
    for k in range(3):
        np.add.at(total, tris[:, k], n)
    return -total[:, :2] / np.maximum(total[:, 2:], 1e-9)


def refine(xy, z, tris, cls, wanted, longest):
    """Split the edges longer than `longest` whose middle is `wanted`, following the curve of the surface.

    Returns the same four arrays; triangles keep their class and no gaps open."""
    pairs = np.sort(tris[:, [[0, 1], [1, 2], [2, 0]]], axis=2)
    edges, which = np.unique(pairs.reshape(-1, 2), axis=0, return_inverse=True)
    which = which.reshape(-1, 3)
    a, b = edges.T
    step = xy[b] - xy[a]
    split = np.hypot(*step.T) > longest
    split[split] = wanted((xy[a] + xy[b])[split] / 2)
    slope = gradients(xy, z, tris)
    mid_z = (z[a] + z[b]) / 2 + ((slope[a] - slope[b]) * step).sum(1) / 8
    number = np.full(len(edges), -1)
    number[split] = len(xy) + np.arange(split.sum())
    xy = np.concatenate([xy, ((xy[a] + xy[b]) / 2)[split]])
    z = np.concatenate([z, mid_z[split]])

    cut = number[which]
    whole = (cut < 0).all(1)
    out, out_cls = [tris[whole]], [cls[whole]]
    for t, m, c in zip(tris[~whole].tolist(), cut[~whole].tolist(), cls[~whole].tolist()):
        ring = [p for corner, middle in zip(t, m) for p in (corner, middle) if p >= 0]
        if len(ring) == 6:
            new = [(ring[0], ring[1], ring[5]), (ring[2], ring[3], ring[1]), (ring[4], ring[5], ring[3])]
            new.append((ring[1], ring[3], ring[5]))
        else:
            # start at a new point, so that no triangle is flat
            k = next(i for i, p in enumerate(ring) if p in m)
            ring = ring[k:] + ring[:k]
            if len(ring) == 5 and ring[2] in m:
                new = [(ring[0], ring[1], ring[2]), (ring[0], ring[2], ring[4]), (ring[2], ring[3], ring[4])]
            else:
                new = [(ring[0], p, q) for p, q in zip(ring[1:], ring[2:])]
        out.append(np.array(new))
        out_cls.append(np.full(len(new), c))
    return xy, z, np.concatenate(out), np.concatenate(out_cls)
