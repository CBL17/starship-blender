"""Vapour, deluge spray, flame, smoke and steam of the static fire: GRP_effects, procedural volumes by frame.

Not part of the default build, so clay.py, w3.glb and the geometry checks never see it. look.py adds it to
video frames (LOOK_FX=0 leaves it out); `build3.py -- out.blend tower mount ... effects` adds it to a .blend.

Every effect is a box holding one volume material, whose density is a formula of position and frame:
    shape   = the largest of 1 - |p - centre| / radius over the effect's puffs: 1 in the middle, 0 on the edge
    density = AMOUNT x dense x smoothstep(0, soft, shape + rough x noise)
The noise slides along `drift` and is bent by a slow swirl. "billow" noise is made of round lumps (steam),
"wisp" is smooth and streaky. Smoke and steam glow near a burning flame, and throw shadows (shadow_material).
No simulation, no cache, no textures. Local frame: the flame trench, x along it to the right, metres.

Sizes and places were read off five video frames (1, 150, 300, 500, 700) on the plane through the trench; at
500 and 700 they were fitted to the outlines of the bright clouds and the flame. The depth of every cloud is a
guess, and so is everything that happens between those frames, the flicker included."""

import math

import bmesh
import bpy

from materials import LIGHT, nodes

YAW = -7.5  # the trench against world x, see mount.py

# WHEN: how strong each effect is (0..1) by video frame (23.976 fps), eased in between.
# Seen in the video: the values at 1, 150, 300, 500 and 700. All other frames are guesses.
AMOUNT = {
    "frost": {1: 1.0},  # boil-off along the booster, all the time
    "vent": {60: 0.0, 125: 1.0, 165: 1.0, 230: 0.0},  # seen at 150 only: a plume right of the booster
    # deluge water, before the flame
    "spray_left": {1: 0.12, 150: 0.25, 240: 0.6, 300: 1.0, 420: 0.5, 600: 0.0},
    "spray_right": {100: 0.0, 150: 0.45, 240: 0.7, 300: 1.0, 420: 0.5, 600: 0.0},
    "flame_left": {
        303: 0.0,
        325: 0.45,
        350: 0.85,
        390: 1.0,
        575: 1.0,
        592: 0.75,
        625: 0.0,
    },  # 300: no glow yet
    "flame_right": {
        292: 0.0,
        300: 0.5,
        325: 0.55,
        350: 0.85,
        390: 1.0,
        575: 1.0,
        592: 0.75,
        625: 0.0,
    },  # first red glow
    "smoke_left": {305: 0.0, 360: 0.7, 500: 1.0, 600: 0.6, 700: 0.04},  # around the flames
    "smoke_right": {300: 0.0, 360: 0.7, 500: 1.0, 600: 0.6, 700: 0.05},
    "bank_left": {318: 0.0, 400: 0.7, 500: 1.0, 620: 0.6, 700: 0.35},  # soft and grey
    "steam_left": {315: 0.0, 370: 1.0},
    "steam_right": {315: 0.0, 370: 1.0},
    "haze": {330: 0.0, 500: 1.0, 700: 0.6},
}
LOW = {  # how much of its `low` colour the lower part of a cloud has: dust and flame light in the steam
    "bank_left": {1: 1.0},
    "steam_left": {330: 0.6, 500: 0.15, 700: 0.05},
    "steam_right": {330: 1.0, 500: 1.0, 640: 0.35, 700: 0.12},
}

# WHERE: per effect, puffs as {frame: (centre x, y, z, radius x, y, z)}; they move and grow between the frames
WHERE = {
    "vent": [{80: (12, 12, 18, 3, 3, 6), 150: (13, 12, 29, 8, 7, 24), 230: (17, 14, 40, 11, 9, 24)}],
    "spray_left": [{1: (-40, -2, 2, 24, 11, 9)}, {1: (-64, -4, 1, 24, 15, 9)}],
    "spray_right": [{1: (28, -2, 4, 18, 10, 9)}, {1: (54, -6, 1, 25, 15, 9)}],
    "flame_left": [
        {303: (-14, 0, 4, 5, 6, 4), 330: (-18, 0, 5, 12, 8, 9), 400: (-21, 0, 6, 17, 9, 11)},
        {303: (-17, 0, 3, 5, 6, 4), 330: (-30, 0, 4, 13, 8, 7), 400: (-36, 0, 4, 14, 9, 9)},
        {303: (-20, 0, 3, 5, 6, 4), 345: (-40, 1, 7, 13, 8, 7), 420: (-46, 1, 10, 11, 8, 7)},
    ],
    "flame_right": [
        {300: (15, 0, 8, 4, 6, 4), 330: (18, 0, 5, 12, 8, 9), 400: (21, 0, 4, 17, 9, 11)},
        {300: (17, 0, 7, 4, 6, 4), 330: (30, 0, 4, 13, 8, 7), 400: (38, 0, 2, 17, 9, 9)},
        {300: (17, 0, 7, 4, 6, 4), 345: (42, 1, 6, 13, 8, 7), 420: (56, 0, 11, 17, 9, 8)},
    ],
    "smoke_left": [
        {305: (-20, 2, 5, 6, 6, 5), 380: (-34, 4, 12, 20, 13, 13), 500: (-36, 5, 10, 22, 14, 13)},
        {305: (-24, 2, 5, 6, 6, 5), 380: (-52, 4, 12, 20, 13, 13), 500: (-60, 5, 12, 22, 15, 14)},
    ],
    "smoke_right": [
        {300: (18, 2, 7, 6, 6, 5), 380: (32, 5, 12, 18, 13, 12), 500: (34, 7, 13, 20, 13, 13)},
        {300: (22, 2, 7, 6, 6, 5), 380: (52, 4, 14, 20, 14, 14), 500: (60, 6, 18, 26, 16, 18)},
        {300: (26, 2, 7, 6, 6, 5), 380: (60, 0, 10, 18, 13, 10), 500: (80, 1, 14, 27, 15, 16)},
    ],
    "bank_left": [
        {318: (-50, 2, 5, 12, 9, 6), 500: (-92, 4, 22, 30, 18, 24), 700: (-94, 18, 26, 22, 16, 15)},
        {318: (-45, 2, 5, 12, 9, 6), 500: (-70, -1, 11, 23, 16, 17), 700: (-74, 18, 18, 22, 16, 13)},
        {318: (-45, -4, 3, 12, 9, 6), 500: (-80, -8, 6, 24, 14, 13), 700: (-80, 14, 10, 24, 14, 12)},
    ],
    "steam_left": [
        {330: (-60, 0, 5, 10, 8, 6), 500: (-92, -10, 4, 25, 12, 10), 700: (-89, 0, 15, 22, 16, 18)},
        {330: (-50, 2, 5, 10, 8, 6), 500: (-72, -8, 1, 17, 9, 7), 700: (-73, 1, 10, 20, 13, 12)},
        {330: (-55, -6, 3, 12, 8, 4), 500: (-80, -20, 0, 15, 8, 5), 700: (-55, 2, 6, 15, 9, 9)},
        {330: (-45, 8, 4, 8, 8, 5), 500: (-84, 4, 8, 14, 10, 8), 700: (-34, -1, 4, 15, 10, 8)},
    ],
    "steam_right": [
        {330: (48, 6, 5, 8, 8, 6), 500: (51, 10, 52, 12, 11, 13), 700: (52, 8, 85, 12, 10, 12)},
        {330: (56, 4, 6, 10, 9, 7), 500: (77, 8, 65, 11, 10, 13), 700: (72, 6, 74, 23, 18, 25)},
        {330: (64, 0, 6, 10, 9, 7), 500: (87, 4, 58, 14, 14, 20), 700: (94, 0, 64, 23, 18, 24)},
        {330: (52, 8, 5, 10, 8, 6), 500: (60, 8, 34, 20, 15, 18), 700: (28, 0, 4, 14, 10, 8)},
        {330: (60, -4, 4, 12, 8, 5), 500: (84, 0, 34, 25, 18, 23), 700: (60, -7, 6, 20, 13, 9)},
        {330: (55, -8, 3, 10, 6, 4), 500: (89, -6, 13, 24, 12, 13), 700: (87, -8, 11, 23, 18, 16)},
        {330: (52, -8, 2, 8, 5, 3), 500: (66, -13, 1, 14, 6, 5), 700: (52, -14, 3, 17, 10, 7)},
    ],
    "haze": [
        {330: (50, 10, 10, 20, 15, 15), 500: (62, 20, 28, 48, 25, 38), 700: (66, 25, 28, 55, 30, 45)},
        {330: (-50, 10, 10, 20, 15, 15), 500: (-62, 24, 20, 42, 25, 28), 700: (-70, 26, 15, 50, 25, 25)},
    ],
}

# HOW: dense: extinction per metre inside; soft: width of the edge, in radii; noise: its kind; size: its
# largest lump (x, y, z) in metres; rough: its strength in radii; curl: how far a slow swirl bends the lumps,
# in lumps; fine: small wisps on top, in radii; drift: m/s; colour: of the lit vapour; low: its colour near
# the ground, fading out over the heights in `span` (see LOW). Above 1: brighter than EEVEE's one scattering
STEAM = {
    "dense": 0.36,
    "soft": 0.22,
    "noise": "billow",
    "size": (13, 13, 13),
    "rough": 0.62,
    "curl": 0.16,
    "fine": 0.13,
    "colour": (0.90, 0.95, 1.0),
    "low": (0.66, 0.53, 0.45),
    "span": (18, 72),
}
SPRAY = {
    "dense": 0.13,
    "soft": 0.8,
    "noise": "wisp",
    "size": (16, 7, 5),
    "rough": 0.45,
    "colour": (0.90, 0.95, 1.0),
}
SMOKE = {
    "dense": 0.22,
    "soft": 1.0,
    "noise": "wisp",
    "size": (20, 18, 13),
    "rough": 0.55,
    "curl": 0.8,
    "colour": (0.60, 0.41, 0.39),
}
FLAME = {"dense": 0.2, "soft": 0.9, "noise": "wisp", "size": (11, 6, 6), "rough": 0.8, "curl": 0.5}
HOW = {
    "frost": {
        **SPRAY,
        "dense": 0.55,
        "soft": 0.7,
        "size": (2.2, 2.2, 4.5),
        "rough": 0.9,
        "drift": (-1, 0, -2),
    },
    "vent": {**SPRAY, "dense": 0.4, "size": (6, 6, 9), "colour": (0.36, 0.43, 0.54), "drift": (1, 0, 5)},
    "spray_left": {**SPRAY, "drift": (-14, 0, 0)},
    "spray_right": {**SPRAY, "drift": (14, 0, 0)},
    "flame_left": {**FLAME, "drift": (-30, 0, 9)},
    "flame_right": {**FLAME, "drift": (30, 0, 9)},
    "smoke_left": {**SMOKE, "drift": (-9, 0, 5)},
    "smoke_right": {**SMOKE, "drift": (9, 0, 5)},
    "bank_left": {
        **SMOKE,
        "dense": 0.17,
        "colour": (0.36, 0.44, 0.56),
        "low": (1.65, 1.5, 1.35),
        "span": (0, 40),
        "drift": (-6, 0, 2),
    },
    "steam_left": {**STEAM, "colour": (1.3, 1.35, 1.4), "low": (1.0, 0.86, 0.75), "drift": (-5, 0, 2)},
    "steam_right": {**STEAM, "drift": (4, 0, 4)},
    "haze": {
        **SPRAY,
        "dense": 0.04,
        "size": (35, 35, 25),
        "rough": 0.7,
        "colour": (0.46, 0.42, 0.40),
        "drift": (3, 0, 1),
    },
}
# flame by heat, edge to core. Above 1 it burns out to yellow-white, as in the video
FIRE = (
    (0.0, (0.35, 0.05, 0.02)),
    (0.35, (1.0, 0.30, 0.05)),
    (0.7, (1.3, 0.78, 0.16)),
    (1.0, (1.6, 1.35, 0.6)),
)
FIRELIT = (1.0, 0.50, 0.33)  # smoke next to a flame, lit by it
GLOW = 32000  # watts of the lamp that stands in for each flame's light on its surroundings
SHADE = 0.75  # share of the sunlight that the thick middle of a cloud keeps from the ground
SKIN = 4.5  # booster radius; the frost vapour hangs on it between these heights
FROST_Z = (18, 58)
# EEVEE scatters light once in a volume; real steam does it many times and is white. This gain on the sun, for
# volumes only, makes up for it (guess, by eye).
SUN_GAIN = 2.9


def key(socket, values):
    for frame, v in values.items():
        socket.default_value = v
        socket.keyframe_insert("default_value", frame=frame)


def flicker(owner, prop, side):
    """drive a value around 1 with a restless flame's rhythm (guess); side: -1 left, 1 right"""
    curve = owner.driver_add(prop).driver
    curve.expression = f"1 + .09*sin(frame*.83+{side}) + .06*sin(frame*1.97+{2 * side}) + .04*sin(frame*.31)"


def material(name):
    how = HOW[name]
    side = -1 if name.endswith("left") else 1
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
    if "curl" in how:
        # bend the lumps with a noise that changes in place, so they roll instead of only sliding
        swirl = node("TexNoise", p, None, 1.3, 0.0, 0.5, 2.0, noise_dimensions="4D")
        time = swirl.node.inputs["W"].driver_add("default_value").driver
        time.expression = f"frame * {0.05 if name.startswith('flame') else 0.008}"
        swirl = node("VectorMath", swirl.node.outputs["Color"], (0.5, 0.5, 0.5), operation="SUBTRACT")
        p = node("VectorMath", swirl, [2 * how["curl"]] * 3, p, operation="MULTIPLY_ADD")
    if how["noise"] == "billow":
        far = node("TexVoronoi", p, None, 1.0, 3.0, 0.5, 2.3, normalize=True)
        rough = op("MULTIPLY_ADD", far, -4.0, 1.2)
    else:
        rough = op("MULTIPLY_ADD", node("TexNoise", p, None, 1.0, 4.0, 0.6, 2.0), 4.0, -2.0)
    shape = op("MULTIPLY_ADD", rough, how["rough"], shape)
    if "fine" in how:
        fine = op("MULTIPLY_ADD", node("TexNoise", p, None, 5.0, 2.0, 0.65, 2.2), 4.0, -2.0)
        shape = op("MULTIPLY_ADD", fine, how["fine"], shape)
    dense = node("MapRange", shape, 0.0, how["soft"], 0.0, 1.0, interpolation_type="SMOOTHSTEP")
    amount = node("Value")
    key(amount, AMOUNT[name])
    dense = op("MULTIPLY", op("MULTIPLY", dense, amount), how["dense"])

    volume = nt.nodes.new("ShaderNodeVolumePrincipled")
    if name.startswith("flame"):
        # cools on its way out and up, along a jet that climbs a little
        outward = op("MAXIMUM", op("SUBTRACT", op("ABSOLUTE", x), 30.0), 0.0)
        up = op("MAXIMUM", op("MULTIPLY_ADD", outward, -0.4, z), 0.0)
        heat = op("MULTIPLY_ADD", outward, -0.012, op("MULTIPLY_ADD", shape, 0.6, 0.92))
        heat = op("MULTIPLY_ADD", up, -0.04, heat)
        dense = op("MULTIPLY", dense, node("MapRange", heat, 0.0, 0.5, 0.0, 1.0))  # and thins into the smoke
        beat = node("Value")
        flicker(beat, "default_value", side)
        fire = node("ValToRGB", op("MULTIPLY", op("MULTIPLY", heat, amount), beat))
        stops = fire.node.color_ramp.elements
        while len(stops) < len(FIRE):
            stops.new(1)
        for stop, (at, rgb) in zip(stops, FIRE):
            stop.position, stop.color = at, (*rgb, 1)
        volume.inputs["Color"].default_value = (0, 0, 0, 1)
        nt.links.new(fire, volume.inputs["Emission Color"])
        nt.links.new(dense, volume.inputs["Emission Strength"])  # so a thick flame has the colour of FIRE
    elif "low" in how:
        low = node("MapRange", op("MULTIPLY_ADD", rough, 8.0, z), *how["span"], 1.0, 0.0)
        low = op("MULTIPLY", low, 0.0)
        key(low.node.inputs[1], LOW[name])
        tint = node("VectorMath", [b - a for a, b in zip(how["colour"], how["low"])], None, how["colour"])
        tint.node.operation = "MULTIPLY_ADD"
        nt.links.new(node("CombineXYZ", low, low, low), tint.node.inputs[1])
        nt.links.new(tint, volume.inputs["Color"])
    else:
        volume.inputs["Color"].default_value = (*how["colour"], 1)
    if name.startswith(("smoke", "bank", "steam")):  # the flame's light in the smoke around it
        away = node("VectorMath", pos, (side * 36, 0, 5), operation="SUBTRACT")
        away = node("VectorMath", away, (42, 24, 20), operation="DIVIDE")
        near = op("SUBTRACT", 1.0, node("VectorMath", away, operation="LENGTH").node.outputs["Value"])
        burning = node("Value")
        key(burning, AMOUNT["flame_left" if side < 0 else "flame_right"])
        near = op("MULTIPLY", op("POWER", op("MAXIMUM", near, 0.0), 1.5), burning)
        volume.inputs["Emission Color"].default_value = (*FIRELIT, 1)
        nt.links.new(op("MULTIPLY", dense, near), volume.inputs["Emission Strength"])
    nt.links.new(dense, volume.inputs["Density"])
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(volume.outputs[0], out.inputs["Volume"])
    return ma


def shadow_material(name):
    """EEVEE's volumes throw no shadow on surfaces, so invisible balls do: only shadow rays see them, and
    only the half away from the sun, which keeps the cloud itself lit. Darkest where the ball is thickest."""
    ma = bpy.data.materials.new("fx_shadow_" + name)
    ma.use_nodes = True
    ma.surface_render_method = "DITHERED"
    ma.use_transparent_shadow = True
    nt = ma.node_tree
    nt.nodes.clear()
    node, op = nodes(nt)
    az, el = math.radians(LIGHT["az"]), math.radians(LIGHT["el"])
    az -= math.radians(YAW)
    sun = (math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    pos = nt.nodes.new("ShaderNodeTexCoord").outputs["Object"]
    way = node("VectorMath", pos, sun, operation="DOT_PRODUCT").node.outputs["Value"]
    thick = node("MapRange", way, -0.1, -0.95, 0.0, SHADE, interpolation_type="SMOOTHSTEP")
    lump = node("TexNoise", geo.outputs["Position"], None, 0.12, 3.0, 0.6, 2.0)
    thick = op("MULTIPLY", thick, op("MULTIPLY_ADD", lump, 2.0, 0.0, clamp=True))
    amount = node("Value")
    key(amount, AMOUNT[name])
    thick = op("MULTIPLY", op("MULTIPLY", thick, amount), min(1.0, HOW[name]["dense"] / 0.15))
    seen = nt.nodes.new("ShaderNodeLightPath").outputs["Is Shadow Ray"]
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(op("MULTIPLY", thick, seen), mix.inputs[0])
    nt.links.new(nt.nodes.new("ShaderNodeBsdfTransparent").outputs[0], mix.inputs[1])
    nt.links.new(nt.nodes.new("ShaderNodeBsdfDiffuse").outputs[0], mix.inputs[2])
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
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
    ball = bpy.data.meshes.new("fx_ball")
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=1)
    for face in bm.faces:
        face.smooth = True
    bm.to_mesh(ball)
    bm.free()
    for name in WHERE:
        if name.startswith("flame"):
            continue
        ma = shadow_material(name)
        for puff in WHERE[name]:
            ob = bpy.data.objects.new("fx_shadow_" + name, ball)
            ob.parent = root
            scene.collection.objects.link(ob)
            if not ball.materials:
                ball.materials.append(None)
            ob.material_slots[0].link = "OBJECT"
            ob.material_slots[0].material = ma
            for frame, p in puff.items():
                ob.location, ob.scale = p[:3], p[3:]
                ob.keyframe_insert("location", frame=frame)
                ob.keyframe_insert("scale", frame=frame)
    for side, name in ((-1, "flame_left"), (1, "flame_right")):
        lamp = bpy.data.lights.new("fx_glow_" + name, "POINT")
        lamp.color, lamp.shadow_soft_size = (1, 0.42, 0.12), 5
        for frame, v in AMOUNT[name].items():
            lamp.energy = v**2 * GLOW
            lamp.keyframe_insert("energy", frame=frame)
        flicker(lamp, "diffuse_factor", side)
        flicker(lamp, "volume_factor", side)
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
    ee.use_overscan, ee.overscan_size = True, 3  # or clouds get a bright rim along the image edge
    ee.use_volume_custom_range = True
    ee.volumetric_start, ee.volumetric_end = max(1, distance - 90), distance + 110
    ee.volumetric_sample_distribution = 0
    ee.volumetric_tile_size, ee.volumetric_samples = "1", 256
    ee.use_volumetric_shadows, ee.volumetric_shadow_samples = True, 16
