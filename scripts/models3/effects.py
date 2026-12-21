"""Vapour, deluge spray, flame and steam of the static fire: GRP_effects, procedural volumes by frame.

Not part of the default build, so clay.py, w3.glb and the geometry checks never see it. look.py adds it to
video frames (LOOK_FX=0 leaves it out); `build3.py -- out.blend tower mount ... effects` adds it to a .blend.

Every effect is a box holding one volume material, whose density is a formula of position and frame:
    shape   = the largest of 1 - |p - centre| / radius over the effect's puffs: 1 in the middle, 0 on the edge
    density = AMOUNT x dense x smoothstep(0, soft, shape + rough x noise)
The noise slides along `drift`. "billow" noise is made of round lumps (steam), "wisp" is smooth and streaky.
No simulation, no cache, no textures. Local frame: the flame trench, x along it to the right, metres.

Sizes and places were read off five video frames (1, 150, 300, 500, 700) on the plane through the trench, so
the depth of every cloud is a guess, and so is everything that happens between those frames."""

import math

import bpy

from materials import nodes

YAW = -7.5  # the trench against world x, see mount.py

# WHEN: how strong each effect is (0..1) by video frame (23.976 fps), eased in between.
# Seen in the video: the values at 1, 150, 300, 500 and 700. All other frames are guesses.
AMOUNT = {
    "frost": {1: 1.0},  # boil-off along the booster, all the time
    "vent": {60: 0.0, 125: 1.0, 165: 1.0, 230: 0.0},  # seen at 150 only: a plume right of the booster
    "spray_left": {
        1: 0.12,
        150: 0.25,
        240: 0.6,
        300: 1.0,
        420: 0.5,
        600: 0.0,
    },  # deluge water, before the flame
    "spray_right": {100: 0.0, 150: 0.45, 240: 0.7, 300: 1.0, 420: 0.5, 600: 0.0},
    "flame_left": {303: 0.0, 335: 1.0, 585: 1.0, 610: 0.0},  # 300: no glow yet; 700: engines are off
    "flame_right": {296: 0.0, 300: 0.3, 335: 1.0, 585: 1.0, 610: 0.0},  # 300: the first red glow
    "steam_left": {315: 0.0, 360: 1.0},
    "steam_right": {315: 0.0, 360: 1.0},
    "haze": {330: 0.0, 500: 1.0, 700: 0.2},
}
DIRT = {330: 1.0, 500: 1.0, 640: 0.25, 700: 0.1}  # how brown the lower part of the steam is

# WHERE: per effect, puffs as {frame: (centre x, y, z, radius x, y, z)}; they move and grow between the frames
WHERE = {
    "vent": [{80: (12, 12, 18, 3, 3, 6), 150: (13, 12, 29, 8, 7, 24), 230: (17, 14, 40, 11, 9, 24)}],
    "spray_left": [{1: (-40, -2, 2, 24, 11, 9)}, {1: (-64, -4, 1, 24, 15, 9)}],
    "spray_right": [{1: (28, -2, 4, 18, 10, 9)}, {1: (54, -6, 1, 25, 15, 9)}],
    "flame_left": [
        {303: (-14, 0, 6, 4, 6, 4), 335: (-19, 0, 8, 17, 9, 15)},
        {303: (-16, 0, 6, 4, 6, 4), 335: (-37, 0, 7, 19, 9, 12)},
        {303: (-16, 0, 6, 4, 6, 4), 335: (-54, 1, 13, 16, 9, 10)},
    ],
    "flame_right": [
        {300: (15, 0, 8, 4, 6, 4), 335: (19, 0, 8, 17, 9, 15)},
        {300: (17, 0, 7, 4, 6, 4), 335: (37, 0, 7, 19, 9, 12)},
        {300: (17, 0, 7, 4, 6, 4), 335: (55, 1, 12, 17, 9, 10)},
    ],
    "steam_left": [
        {330: (-60, 0, 5, 10, 8, 6), 500: (-90, 5, 25, 25, 18, 22), 700: (-100, 0, 20, 22, 18, 19)},
        {330: (-50, 2, 5, 10, 8, 6), 500: (-70, 6, 16, 16, 13, 13), 700: (-70, 0, 13, 19, 14, 13)},
        {330: (-55, -6, 3, 12, 8, 4), 500: (-88, -15, 4, 24, 13, 9), 700: (-80, -15, 5, 29, 16, 10)},
        {330: (-45, 8, 4, 8, 8, 5), 500: (-52, 14, 12, 10, 8, 7), 700: (-34, -1, 6, 18, 10, 8)},
    ],
    "steam_right": [
        {330: (48, 6, 5, 8, 8, 6), 500: (43, 14, 48, 11, 11, 18), 700: (60, 8, 90, 16, 14, 18)},
        {330: (56, 4, 6, 10, 9, 7), 500: (69, 8, 58, 13, 13, 21), 700: (84, 6, 76, 19, 16, 24)},
        {330: (64, 0, 6, 10, 9, 7), 500: (97, 0, 48, 19, 18, 26), 700: (108, 0, 72, 24, 18, 26)},
        {330: (52, 8, 5, 10, 8, 6), 500: (66, 12, 24, 21, 11, 18), 700: (32, 1, 7, 16, 10, 9)},
        {330: (60, -4, 4, 12, 8, 5), 500: (98, -8, 14, 27, 18, 16), 700: (85, -8, 6, 37, 19, 10)},
        {330: (55, -8, 3, 10, 6, 4), 500: (66, -13, 3, 16, 7, 6), 700: (56, -14, 4, 19, 11, 8)},
    ],
    "haze": [
        {330: (50, 10, 10, 20, 15, 15), 500: (62, 20, 28, 48, 25, 38), 700: (66, 25, 28, 55, 30, 45)},
        {330: (-50, 10, 10, 20, 15, 15), 500: (-62, 15, 20, 42, 25, 28), 700: (-70, 10, 15, 50, 25, 25)},
    ],
}

# HOW: dense: extinction per metre inside; soft: width of the edge, in radii; noise: its kind; size: its
# largest lump (x, y, z) in metres; rough: its strength in radii; drift: m/s; colour: of the lit vapour
STEAM = {
    "dense": 0.40,
    "soft": 0.22,
    "noise": "billow",
    "size": (13, 13, 13),
    "rough": 0.6,
    "colour": (0.90, 0.95, 1.0),
}
SPRAY = {
    "dense": 0.13,
    "soft": 0.8,
    "noise": "wisp",
    "size": (16, 7, 5),
    "rough": 0.45,
    "colour": (0.90, 0.95, 1.0),
}
FLAME = {"dense": 0.22, "soft": 0.8, "noise": "wisp", "size": (9, 6, 8), "rough": 0.7}
HOW = {
    "frost": {
        **SPRAY,
        "dense": 0.55,
        "soft": 0.7,
        "size": (2.2, 2.2, 4.5),
        "rough": 0.9,
        "drift": (-1, 0, -2),
    },
    "vent": {**SPRAY, "dense": 0.2, "size": (6, 6, 9), "colour": (0.34, 0.4, 0.5), "drift": (1, 0, 5)},
    "spray_left": {**SPRAY, "drift": (-14, 0, 0)},
    "spray_right": {**SPRAY, "drift": (14, 0, 0)},
    "flame_left": {**FLAME, "drift": (-35, 0, 8)},
    "flame_right": {**FLAME, "drift": (35, 0, 8)},
    "steam_left": {**STEAM, "drift": (-5, 0, 2)},
    "steam_right": {**STEAM, "drift": (4, 0, 4)},
    "haze": {
        **SPRAY,
        "dense": 0.04,
        "size": (35, 35, 25),
        "rough": 0.7,
        "colour": (0.72, 0.64, 0.56),
        "drift": (3, 0, 1),
    },
}
BROWN = (0.62, 0.47, 0.34)  # steam carrying dust, up to about 25 m; see DIRT
FIRE = ((0.0, (0.8, 0.13, 0.03)), (0.4, (1.1, 0.42, 0.05)), (0.9, (1.4, 0.95, 0.28)))  # flame, edge to core
GLOW = 16000  # watts of the lamp that stands in for each flame's light on its surroundings
SKIN = 4.5  # booster radius; the frost vapour hangs on it between these heights
FROST_Z = (18, 58)
# EEVEE scatters light once in a volume; real steam does it many times and is white. This gain on the sun, for
# volumes only, makes up for it (guess, by eye).
SUN_GAIN = 3.2


def key(socket, values):
    for frame, v in values.items():
        socket.default_value = v
        socket.keyframe_insert("default_value", frame=frame)


def material(name):
    how = HOW[name]
    ma = bpy.data.materials.new("fx_" + name)
    ma.use_nodes = True
    nt = ma.node_tree
    nt.nodes.clear()
    node, op = nodes(nt)
    pos = nt.nodes.new("ShaderNodeTexCoord").outputs["Object"]
    x, y, z = node("SeparateXYZ", pos).node.outputs

    if name == "frost":  # a sleeve on the skin, thickest on the left (downwind), 0 at both ends
        r = op("SQRT", op("ADD", op("MULTIPLY", x, x), op("MULTIPLY", y, y)))
        lee = op("MULTIPLY_ADD", op("DIVIDE", x, r), -0.5, 0.5)
        shape = op(
            "SUBTRACT", op("MULTIPLY_ADD", lee, 1.1, -0.35), op("DIVIDE", op("SUBTRACT", r, SKIN), 2.6)
        )
        ends = op("MINIMUM", op("SUBTRACT", z, FROST_Z[0]), op("SUBTRACT", FROST_Z[1], z))
        shape = op("MINIMUM", shape, op("MULTIPLY", ends, 0.1))
    else:
        shape = None
        for puff in WHERE[name]:
            away = node("VectorMath", pos, operation="SUBTRACT")
            key(away.node.inputs[1], {f: p[:3] for f, p in puff.items()})
            away = node("VectorMath", away, operation="DIVIDE")
            key(away.node.inputs[1], {f: p[3:] for f, p in puff.items()})
            d = op("SUBTRACT", 1.0, node("VectorMath", away, operation="LENGTH").node.outputs["Value"])
            shape = op("SMOOTH_MAX", shape, d, 0.15) if shape else d

    path = node("CombineXYZ")
    for i, v in enumerate(how["drift"]):
        if v:
            slide = path.node.inputs[i].driver_add("default_value").driver
            slide.expression = f"frame * {-v / 23.976:.5f}"
    p = node("VectorMath", node("VectorMath", pos, path, operation="ADD"), how["size"], operation="DIVIDE")
    if how["noise"] == "billow":
        far = node("TexVoronoi", p, None, 1.0, 3.0, 0.5, 2.3, normalize=True)
        rough = op("MULTIPLY_ADD", far, -4.0, 1.2)
    else:
        rough = op("MULTIPLY_ADD", node("TexNoise", p, None, 1.0, 4.0, 0.6, 2.0), 4.0, -2.0)
    shape = op("MULTIPLY_ADD", rough, how["rough"], shape)
    dense = node("MapRange", shape, 0.0, how["soft"], 0.0, 1.0, interpolation_type="SMOOTHSTEP")
    amount = node("Value")
    key(amount, AMOUNT[name])
    dense = op("MULTIPLY", op("MULTIPLY", dense, amount), how["dense"])

    volume = nt.nodes.new("ShaderNodeVolumePrincipled")
    nt.links.new(dense, volume.inputs["Density"])
    if name.startswith("flame"):
        heat = op("MULTIPLY_ADD", op("ABSOLUTE", x), -0.008, op("ADD", shape, 0.75))  # cools on its way out
        heat = op("MULTIPLY_ADD", z, -0.02, heat)  # and up
        fire = node("ValToRGB", op("MULTIPLY", heat, amount))
        stops = fire.node.color_ramp.elements
        while len(stops) < len(FIRE):
            stops.new(1)
        for stop, (at, rgb) in zip(stops, FIRE):
            stop.position, stop.color = at, (*rgb, 1)
        volume.inputs["Color"].default_value = (0, 0, 0, 1)
        nt.links.new(fire, volume.inputs["Emission Color"])
        nt.links.new(dense, volume.inputs["Emission Strength"])  # so a thick flame has the colour of FIRE
    elif name.startswith("steam"):
        low = node("MapRange", op("MULTIPLY_ADD", rough, 6.0, z), 4.0, 30.0, 1.0, 0.0)
        dirt = op("MULTIPLY", low, 0.0)
        key(dirt.node.inputs[1], DIRT)
        tint = node("VectorMath", [b - a for a, b in zip(how["colour"], BROWN)], None, how["colour"])
        tint.node.operation = "MULTIPLY_ADD"
        nt.links.new(node("CombineXYZ", dirt, dirt, dirt), tint.node.inputs[1])
        nt.links.new(tint, volume.inputs["Color"])
    else:
        volume.inputs["Color"].default_value = (*how["colour"], 1)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(volume.outputs[0], out.inputs["Volume"])
    return ma


def box(name):
    """the space an effect can reach, as eight corners"""
    if name == "frost":
        r = SKIN + 5
        return (-r, -r, FROST_Z[0]), (r, r, FROST_Z[1])
    puffs = [p for puff in WHERE[name] for p in puff.values()]
    reach = 1 + 0.5 * HOW[name]["rough"]
    lo = [min(p[i] - reach * p[i + 3] for p in puffs) for i in range(3)]
    hi = [max(p[i] + reach * p[i + 3] for p in puffs) for i in range(3)]
    return (lo[0], lo[1], max(lo[2], -9.0)), hi


def build():
    scene = bpy.context.scene
    root = bpy.data.objects.new("GRP_effects", None)
    root.rotation_euler.z = math.radians(YAW)
    scene.collection.objects.link(root)
    for name in HOW:
        lo, hi = box(name)
        corners = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        me = bpy.data.meshes.new("fx_" + name)
        me.from_pydata(corners, [], faces)
        me.materials.append(material(name))
        ob = bpy.data.objects.new("fx_" + name, me)
        ob.display_type = "WIRE"
        ob.parent = root
        scene.collection.objects.link(ob)
    for side, name in ((-1, "flame_left"), (1, "flame_right")):
        lamp = bpy.data.lights.new("fx_glow_" + name, "POINT")
        lamp.color, lamp.shadow_soft_size = (1, 0.42, 0.12), 5
        for frame, v in AMOUNT[name].items():
            lamp.energy = v**2 * GLOW
            lamp.keyframe_insert("energy", frame=frame)
        ob = bpy.data.objects.new(lamp.name, lamp)
        ob.location = (side * 34, 0, 9)
        ob.parent = root
        scene.collection.objects.link(ob)
    return root


def eevee(scene, sun, distance):
    """Render settings the volumes need. sun: its light data; distance: from the camera to the launch mount"""
    sun.volume_factor = SUN_GAIN
    ee = scene.eevee
    ee.clamp_volume_indirect = (
        0  # off; a file from Blender 5.0 opens in 5.2 with 1e-8, which blocks all sky light
    )
    ee.use_volume_custom_range = True
    ee.volumetric_start, ee.volumetric_end = max(1, distance - 90), distance + 110
    ee.volumetric_sample_distribution = 0
    ee.volumetric_tile_size, ee.volumetric_samples = "1", 256
    ee.use_volumetric_shadows, ee.volumetric_shadow_samples = True, 16
