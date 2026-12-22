"""The daylight sky: LIGHT's gradient (materials.py) and procedural clouds, for Blender and the viewer.

The viewer's shader (viewer/index.html) repeats clouds() below, with a port of Blender's Perlin noise, so a
change of the formula must be made in both; CLOUDS reaches the viewer through w3.json.

Cumulus: rows of clouds with flat bases, far rows low and small, near rows high and large. Angles in degrees.
    p     = (cos az, sin az) 57.3 / cell,  1.4 elevation / cell + seed
    m     = 4 (noise(p) - 0.5), about -1..1; noise: 5 octaves, each 0.6 of the one before
    h     = (elevation - base) / height
    cloud = smoothstep(0, 0.35, m + cover - |h| (above the base) or 7 |h| (below it)) alpha
    colour goes from `shade` to `lit` with height in the cloud and with m
Thin high cloud: streaks of noise (3 octaves) on a plane far overhead.
Bases, heights and sizes were read off video frame 1, and each seed was picked so that its row has clouds
about where that frame has them. Clouds outside that frame, and all cloud colours, are guesses."""

import math

from materials import LIGHT, nodes

CLOUDS = {
    # far to near; seed: shifts the noise
    "rows": (
        {"base": 1.2, "height": 0.8, "cell": 2.0, "cover": 0.85, "seed": 135.577, "alpha": 0.5},
        {"base": 2.6, "height": 1.0, "cell": 2.4, "cover": 0.05, "seed": 312.767, "alpha": 0.9},
        {"base": 3.7, "height": 1.3, "cell": 3.5, "cover": 0.65, "seed": 347.789, "alpha": 1.0},
        {"base": 9.6, "height": 0.8, "cell": 2.2, "cover": 0.35, "seed": 350.116, "alpha": 0.75},
        {"base": 19.0, "height": 3.0, "cell": 8.0, "cover": 0.3, "seed": 21.3, "alpha": 0.9},
    ),
    "thin": {"turn": -6.0, "scale": (0.5, 1.4), "seed": 277.45, "alpha": 0.6},
    "lit": (0.93, 0.93, 0.95),
    "shade": (0.42, 0.53, 0.68),
}


def clouds(nt, ray, colour):
    """Lay CLOUDS over a sky colour. ray: unit view direction. Returns the new colour"""
    node, op = nodes(nt)
    x, y, z = node("SeparateXYZ", ray).node.outputs
    level = op("SQRT", op("MAXIMUM", op("SUBTRACT", 1.0, op("MULTIPLY", z, z)), 1e-6))
    el = op("DEGREES", op("ARCSINE", z))

    def noise(octaves, *p):
        f = node("TexNoise", node("CombineXYZ", *p), None, 1.0, octaves - 1.0, 0.6, 2.0)
        return op("MULTIPLY_ADD", f, 4.0, -2.0)

    def over(colour, top, alpha):
        """top over colour: a + (b - a) alpha"""
        gap = node("VectorMath", top, colour, operation="SUBTRACT")
        return node(
            "VectorMath", gap, node("CombineXYZ", alpha, alpha, alpha), colour, operation="MULTIPLY_ADD"
        )

    thin = CLOUDS["thin"]
    c, s = math.cos(math.radians(thin["turn"])), math.sin(math.radians(thin["turn"]))
    far = op("ADD", op("MAXIMUM", z, 0.0), 0.05)
    px, py = op("DIVIDE", x, far), op("DIVIDE", y, far)
    a = op("MULTIPLY", op("ADD", op("MULTIPLY", px, c), op("MULTIPLY", py, s)), thin["scale"][0])
    b = op("MULTIPLY", op("SUBTRACT", op("MULTIPLY", py, c), op("MULTIPLY", px, s)), thin["scale"][1])
    f = node(
        "MapRange",
        noise(3, a, b, thin["seed"]),
        0.1,
        1.3,
        0.0,
        thin["alpha"],
        interpolation_type="SMOOTHSTEP",
    )
    f = op("MULTIPLY", f, node("MapRange", el, 1.0, 5.0, 0.0, 1.0, interpolation_type="SMOOTHSTEP"))
    colour = over(colour, CLOUDS["lit"], f)
    for r in CLOUDS["rows"]:
        k = 180 / math.pi / r["cell"]
        m = noise(
            5,
            op("MULTIPLY", op("DIVIDE", x, level), k),
            op("MULTIPLY", op("DIVIDE", y, level), k),
            op("MULTIPLY_ADD", el, 1.4 / r["cell"], r["seed"]),
        )
        h = op("DIVIDE", op("SUBTRACT", el, r["base"]), r["height"])
        d = op("SUBTRACT", op("ADD", m, r["cover"]), op("MAXIMUM", h, op("MULTIPLY", h, -7.0)))
        f = node("MapRange", d, 0.0, 0.35, 0.0, r["alpha"], interpolation_type="SMOOTHSTEP")
        lit = op("MULTIPLY_ADD", m, 0.35, h)
        lit = node("MapRange", lit, 0.0, 0.9, 0.0, 1.0, interpolation_type="SMOOTHSTEP")
        colour = over(colour, over(CLOUDS["shade"], CLOUDS["lit"], lit), f)
    return colour


def build(world):
    """Sky for a Blender world; as a light source and in reflections it is dimmed by LIGHT["fill"]"""
    world.use_nodes = True
    nt = world.node_tree
    node, op = nodes(nt)
    ray = nt.nodes.new("ShaderNodeTexCoord").outputs["Generated"]
    sine = node("SeparateXYZ", ray).node.outputs["Z"]
    colour = node("ValToRGB", op("MULTIPLY_ADD", sine, 0.5, 0.5))
    stops = colour.node.color_ramp.elements
    sky = [(-0.1, LIGHT["ground"]), *LIGHT["sky"]]
    while len(stops) < len(sky):
        stops.new(1)
    for stop, (height, rgb) in zip(stops, sky):
        stop.position = 0.5 + 0.5 * height
        stop.color = (*rgb, 1)
    background = nt.nodes["Background"]
    nt.links.new(clouds(nt, ray, colour), background.inputs["Color"])
    eye = nt.nodes.new("ShaderNodeLightPath").outputs["Is Camera Ray"]
    nt.links.new(node("MapRange", eye, 0.0, 1.0, LIGHT["fill"], 1.0), background.inputs["Strength"])
