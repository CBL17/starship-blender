"""Approximate surface textures of the production site, drawn by code: no photo is copied into them.

What the patterns show (pane sizes, seams, ribs, slab joints, stains) was read off RGV Aerial
Photography's pictures of June to November 2026; the exact marks are random. Each texture repeats, and
its size is in metres. kit.py calls apply() for every mesh: a material listed in TEXTURES gets an image
and texture coordinates, all others stay as they are. On walls u runs along the wall and v is the height;
on level faces u follows GRID."""

import math

import bpy
import numpy as np

import materials

GRID = math.radians(70.6)  # direction of the production site's buildings
STREET = math.radians(17.0)  # direction of San Martin Boulevard: its concrete joints follow the kerbs
ON_STREET = ("frRoad", "frWalk")


def noise(shape, size, seed):
    """Repeating soft noise, about -1..1. size: blotch size in pixels (rows, columns)."""
    h, w = shape
    f = np.fft.fft2(np.random.default_rng(seed).standard_normal(shape))
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None]
    a = np.fft.ifft2(f * np.exp(-2 * ((fy * size[0]) ** 2 + (fx * size[1]) ** 2))).real
    a -= a.mean()
    return np.clip(a / (2 * a.std()), -1, 1)


def lines(n, count, width):
    """1 on `count` evenly spaced lines over n pixels, else 0"""
    at = (np.arange(n) + 0.5) * count / n % 1
    return (at < width * count / n).astype(float)


def grey(base, a):
    return np.asarray(base) * a[..., None]


def stains(shape, base, seed, amount, tint=(0.62, 0.52, 0.40)):
    """Weight 0..amount of dirt, mixed towards a brown tint of the base colour"""
    big, small = noise(shape, (60, 60), seed), noise(shape, (7, 7), seed + 1)
    w = np.clip(big * 0.9 + small * 0.5 - 0.35, 0, 1)[..., None] * amount
    return w, np.asarray(base) * tint


def cladding(shape, base, seed):
    """Smooth dark panels: barely visible joints, slight waviness"""
    h, w = shape
    a = 1 + 0.035 * noise(shape, (90, 25), seed) + 0.02 * noise(shape, (3, 3), seed + 1)
    panel = np.random.default_rng(seed).uniform(-0.025, 0.025, (4, 6))
    a = a + np.kron(panel, np.ones((h // 4 + 1, w // 6 + 1)))[:h, :w]
    a = a * (1 - 0.16 * lines(h, 4, 1.5))[:, None] * (1 - 0.08 * lines(w, 6, 1.5))
    return grey(base, a)


def ribs(shape, base, seed, count=20, depth=0.12, streak=0.05):
    """Upright ribbed sheet with run-off streaks"""
    h, w = shape
    wave = np.cos(2 * np.pi * count * np.arange(w) / w)
    a = 1 + depth * np.sign(wave) * np.abs(wave) ** 0.4 + streak * noise(shape, (80, 4), seed)
    return grey(base, a * (1 - 0.10 * lines(h, 1, 2))[:, None])


def seamed_roof(shape, base, seed):
    h, w = shape
    a = (
        1
        - 0.13 * lines(w, 32, 2)
        + 0.05 * noise(shape, (40, 40), seed)
        + 0.03 * noise(shape, (60, 3), seed + 2)
    )
    dirt, tint = stains(shape, base, seed + 3, 0.18)
    return grey(base, a * (1 - 0.10 * lines(h, 2, 2))[:, None]) * (1 - dirt) + tint * dirt


def membrane(shape, base, seed, amount=0.42, rust=0.30):
    """White roof sheets: welded seams, brown dirt that collects in patches, rusty run-off"""
    h, w = shape
    a = (
        1
        - 0.05 * lines(w, 14, 1.5)
        + 0.025 * noise(shape, (4, 4), seed)
        + 0.03 * noise(shape, (90, 6), seed + 1)
    )
    dirt, tint = stains(shape, base, seed + 2, amount, (0.78, 0.70, 0.58))
    roof = grey(base, a * (1 - 0.05 * lines(h, 3, 1.5))[:, None]) * (1 - dirt) + tint * dirt
    run = np.clip(noise(shape, (70, 2.5), seed + 6) + noise(shape, (90, 90), seed + 7) - 0.75, 0, 1)
    run = run[..., None] * rust
    return roof * (1 - run) + np.asarray(base) * (0.72, 0.50, 0.34) * run


def yard(shape, base, seed):
    """Slabs of the build lot: oil, tyre marks and a few dark damp patches"""
    b = slabs(shape, base, seed, 8, 0.06, 0.45)
    damp = np.clip((noise(shape, (28, 34), seed + 8) - 0.55) * 2.6, 0, 1)[..., None]
    return b * (1 - 0.24 * damp)


def slabs(shape, base, seed, across=8, patchy=0.05, dirt=0.35):
    """Concrete: slabs of slightly different tone, dark joints, oil and tyre marks"""
    h, w = shape
    tone = np.random.default_rng(seed).uniform(-patchy, patchy, (across, across))
    a = 1 + np.kron(tone, np.ones((h // across, w // across)))
    a = a + 0.04 * noise(shape, (3, 3), seed + 1) + 0.05 * noise(shape, (30, 30), seed + 2)
    a = a * (1 - 0.28 * np.maximum(lines(h, across, 1.5)[:, None], lines(w, across, 1.5)[None]))
    a = a - 0.10 * np.clip(noise(shape, (120, 3), seed + 5) - 0.35, 0, 1)
    d, tint = stains(shape, base, seed + 3, dirt, (0.62, 0.60, 0.58))
    return grey(base, a) * (1 - d) + tint * d


def patched_deck(shape, base, seed):
    """The Gigabay's roof: slabs with slightly paler and darker patches"""
    b = slabs(shape, base, seed, 4, 0.03, 0.15)
    pour = noise(shape, (26, 40), seed + 7) > 0.18
    return b * np.where(pour, 1.012, 0.988)[..., None]


def asphalt(shape, base, seed):
    a = 1 + 0.09 * noise(shape, (1.2, 1.2), seed) + 0.05 * noise(shape, (25, 25), seed + 1)
    crack = np.abs(noise(shape, (22, 22), seed + 2)) < 0.012
    return grey(base, a * np.where(crack, 0.80, 1))


def growth(shape, base, seed, dry=(1.12, 1.04, 0.92)):
    """Grass: tufts, and patches that have dried out"""
    a = 1 + 0.22 * noise(shape, (2, 2), seed) + 0.12 * noise(shape, (9, 9), seed + 1)
    w = np.clip(noise(shape, (45, 45), seed + 2) + 0.1, 0, 1)[..., None] * 0.8
    return grey(base, a) * (1 - w + w * np.asarray(dry))


def grit(shape, base, seed):
    a = 1 + 0.12 * noise(shape, (1.5, 1.5), seed) + 0.09 * noise(shape, (30, 30), seed + 1)
    return grey(base, a)


def courses(shape, base, seed, rows=12, across=0):
    """Rows with a shadow line under each: slatted brick panels, roof tiles"""
    h, w = shape
    step = np.arange(h) * rows / h % 1
    a = (
        (0.80 + 0.30 * step)[:, None]
        + 0.10 * noise(shape, (2, 14), seed)
        + 0.05 * noise(shape, (30, 30), seed + 1)
    )
    if across:
        a = a * (1 - 0.22 * lines(w, across, 2))
    return grey(base, a)


def panes(shape, base, seed, cols, rows, joint, joint_tone, spread, cloud, lamps=0.0):
    """Glazing. The sky's reflection is a soft pattern that runs across the joints; every pane is tilted a
    little, so its tone differs. lamps: share of panes with rows of ceiling lights behind them."""
    h, w = shape
    rng = np.random.default_rng(seed)
    ph, pw = h // rows, w // cols
    base = np.asarray(base)
    sky = np.array([0.45, 0.56, 0.66])
    tone = np.kron(rng.uniform(-spread, spread, (rows, cols)), np.ones((ph, pw)))[:h, :w]
    up = (np.arange(h) % ph / ph)[:, None]  # row 0 is the bottom
    mirror = np.clip(0.16 + cloud * noise(shape, (28, 70), seed + 1) + 0.12 * up + tone * 0.8, 0, 1)[
        ..., None
    ]
    img = base * (1 + tone)[..., None] * (1 - mirror) + sky * mirror
    img *= 1 - 0.25 * (up < 0.10)[..., None]  # floor edge or sill seen through the glass
    for r in range(rows):
        for c in range(cols):
            if rng.random() < lamps:
                for i in range(rng.integers(3, 7)):
                    y = r * ph + int(ph * (0.45 + 0.07 * i))
                    x = c * pw + int(pw * (0.12 + 0.07 * i))
                    if y < (r + 1) * ph - 3:
                        img[y : y + max(1, ph // 70), x : x + int(pw * 0.42)] = (0.93, 0.91, 0.80)
    grid = np.maximum(lines(h, rows, joint)[:, None] if rows > 1 else 0, lines(w, cols, joint)[None])[
        ..., None
    ]
    return img * (1 - grid) + base * joint_tone * grid


# material: (pattern, options, width and height of one repeat in metres, height where v starts, pixels (h, w),
# roughness, metal). Panes of the Starfactory's band are about 2 m wide, those of the office end about 1.5 m.
G = 0.35  # ground level of the site
TEXTURES = {
    "bandGlass": (panes, (32, 1, 2, 0.35, 0.10, 0.10, 0.22), (64, 4.5), G + 3.0, (256, 2048), 0.06, 0.0),
    "officeGlass": (panes, (24, 4, 2, 1.7, 0.13, 0.16), (36, 13.8), G + 4.0, (512, 1536), 0.05, 0.0),
    "navy": (panes, (8, 4, 2, 1.7, 0.12, 0.18), (12, 14.6), G + 0.5, (512, 512), 0.06, 0.0),
    "window": (panes, (6, 2, 2, 0.5, 0.12, 0.10, 0.2), (17.9, 5.7), G + 87.8, (256, 768), 0.06, 0.0),
    "gigaGlass": (panes, (16, 2, 2, 2.0, 0.10, 0.05), (27.2, 5.4), G + 103.0, (256, 1536), 0.06, 0.0),
    "gigaStrip": (panes, (16, 1, 2, 1.8, 0.08, 0.05), (27.2, 1.5), G + 94.2, (64, 1536), 0.06, 0.0),
    "clad": (cladding, (), (19.2, 9.6), G + 5.0, (512, 768), 0.42, 0.0),
    "bay": (ribs, (), (6, 9.25), G, (512, 512), 0.55, 0.0),
    "bayDoor": (ribs, (6, 0.04, 0.06), (14.6, 9), G, (512, 512), 0.55, 0.0),
    "panelW": (ribs, (12, 0.05, 0.05), (6, 12), G, (512, 512), 0.55, 0.0),
    "bayRoof": (seamed_roof, (), (20, 20), 0, (512, 512), 0.5, 0.0),
    "bayRoofD": (seamed_roof, (), (20, 20), 0, (512, 512), 0.5, 0.0),
    "roofG": (seamed_roof, (), (24, 24), 0, (512, 512), 0.5, 0.0),
    "roofW": (membrane, (), (42, 42), 0, (1024, 1024), 0.8, 0.0),
    "roofWorn": (membrane, (0.65, 0.35), (42, 42), 0, (1024, 1024), 0.85, 0.0),
    "yard": (yard, (), (64, 64), 0, (1024, 1024), 0.9, 0.0),
    "yardSoil": (grit, (), (16, 16), 0, (512, 512), 0.95, 0.0),
    "patio": (slabs, (16, 0.05, 0.1), (16, 16), 0, (512, 512), 0.9, 0.0),
    "scrubLot": (growth, ((1.25, 1.08, 0.95),), (36, 36), 0, (512, 512), 0.95, 0.0),
    "deck": (patched_deck, (), (48, 48), 0, (1024, 1024), 0.9, 0.0),
    "deckD": (patched_deck, (), (48, 48), 0, (1024, 1024), 0.9, 0.0),
    "garageRoof": (slabs, (6, 0.03, 0.25), (36, 36), 0, (768, 768), 0.9, 0.0),
    "paving": (slabs, (), (48, 48), 0, (1024, 1024), 0.9, 0.0),
    "layby": (slabs, (4, 0.04, 0.3), (36, 36), 0, (512, 512), 0.9, 0.0),
    "gravel": (grit, (), (12, 12), 0, (512, 512), 0.95, 0.0),
    "verge": (growth, (), (40, 40), 0, (512, 512), 0.95, 0.0),
    "dry": (growth, (), (36, 36), 0, (512, 512), 0.95, 0.0),
    "lawn": (growth, ((1.12, 1.03, 0.9),), (24, 24), 0, (512, 512), 0.95, 0.0),
    "skin": (ribs, (4, 0.02, 0.05), (24, 24), 0, (512, 512), 0.6, 0.0),
    "tankW": (ribs, (6, 0.01, 0.10), (12, 12), G, (512, 512), 0.5, 0.0),
    "brick": (courses, (8,), (6, 3.45), G + 0.6, (512, 512), 0.9, 0.0),
    "tile": (courses, (14, 20), (6, 6), 0, (512, 512), 0.85, 0.0),
    "darkRoof": (courses, (14, 20), (6, 6), 0, (512, 512), 0.85, 0.0),
    "frRoad": (slabs, (8, 0.03, 0.22), (36, 36), 0, (1024, 1024), 0.9, 0.0),
    "frWalk": (slabs, (8, 0.04, 0.12), (12, 12), 0, (512, 512), 0.9, 0.0),
    "frLawn": (growth, ((1.05, 1.02, 0.95),), (24, 24), 0, (512, 512), 0.95, 0.0),
    "frVerge": (growth, ((1.30, 1.08, 0.88),), (48, 48), 0, (1024, 1024), 0.95, 0.0),
    "road": (asphalt, (), (18, 18), 0, (512, 512), 0.9, 0.0),
}
for _i in range(1, 8):  # the steps between the pad's asphalt and the paler road
    TEXTURES[f"road{_i}"] = (asphalt, (), (18, 18), 0, (256, 256), 0.9, 0.0)


def image(name, colour):
    pattern, options, _, _, shape, _, _ = TEXTURES[name]
    rgb = np.clip(pattern(shape, colour, sum(map(ord, name)), *options), 0.01, 1)
    linear = rgb**1.9 * 0.95  # the kit's rule for colours
    srgb = np.where(linear < 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)
    im = bpy.data.images.new("tex_" + name, shape[1], shape[0])
    im.pixels.foreach_set(np.dstack([np.round(srgb * 255) / 255, np.ones(shape)]).astype("f").ravel())
    im.pack()
    return im


def coordinates(me, size, z0, grid=GRID):
    n = np.empty(len(me.polygons) * 3)
    me.polygons.foreach_get("normal", n)
    n = n.reshape(-1, 3)
    level = np.abs(n[:, 2]) > 0.97
    u = np.c_[-n[:, 1], n[:, 0], n[:, 0] * 0]  # along the wall
    u[level] = (math.cos(grid), math.sin(grid), 0)
    u /= np.linalg.norm(u, axis=1)[:, None]
    v = np.cross(n, u)
    v[level] = (-math.sin(grid), math.cos(grid), 0)
    counts = np.empty(len(me.polygons), "i")
    me.polygons.foreach_get("loop_total", counts)
    face = np.repeat(np.arange(len(counts)), counts)
    corner = np.empty(len(me.loops), "i")
    me.loops.foreach_get("vertex_index", corner)
    p = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", p)
    p = p.reshape(-1, 3)[corner]
    p[:, 2] -= z0
    uv = np.c_[(p * u[face]).sum(1) / size[0], (p * v[face]).sum(1) / size[1]]
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.astype("f").ravel())


def apply(me, material, colour):
    """Give the mesh and its material their texture, if there is one for the material's name."""
    spec = TEXTURES.get(material.name)
    if not spec or not len(me.polygons):
        return
    coordinates(me, spec[2], spec[3], STREET if material.name in ON_STREET else GRID)
    tree = material.node_tree
    if tree.nodes.get("Texture"):
        return
    materials.flatten(material)  # the image has its own dirt and variation
    node = tree.nodes.new("ShaderNodeTexImage")
    node.name = "Texture"
    node.image = image(material.name, colour)
    bsdf = tree.nodes["Principled BSDF"]
    tree.links.new(node.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = spec[5]
    bsdf.inputs["Metallic"].default_value = spec[6]
