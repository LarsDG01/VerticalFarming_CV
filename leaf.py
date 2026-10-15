"""
Randomized procedural leaves for Blender (bpy).

Approach
--------
1. Parameters    A LeafParams dataclass describes one leaf (shape, bending,
                 edge, colour). A species preset gives a (min, max) range per
                 parameter and LeafGenerator.sample() draws a random leaf.
2. Outline       A width profile w(t) along the midrib (t = 0 base, 1 tip)
                 sets the silhouette: where the leaf is widest, how full or
                 pointed it is, serrated teeth, left/right asymmetry.
3. Flat grid     The blade is a grid of rows (along t) by columns (across,
                 s = -1..1), so every vertex knows where it is on the leaf.
4. Deformation   That flat grid is bent in a fixed order: V-fold along the
                 midrib, cupping, edge ruffle, noise, twist, sideways bend,
                 curl/droop along the length, and the blade angle.
5. Material      Vertex attributes (leaf_t, leaf_x, leaf_edge) drive a
                 shader: midrib, lateral veins, mottling, edge yellowing,
                 translucency. Cycles/EEVEE only (Workbench shows flat colour).

Each leaf is one object with its origin at the petiole base, growing along +Y
with the top side facing +Z. The sampled parameters are stored on the object
(obj["leaf"]) so they can go straight into dataset labels.

Run from Blender's Text Editor (Alt+P) or:  blender --python random_leaf.py
Tested with Blender 5.2; uses only APIs available since 3.4.
"""

import colorsys
import math
import random
from dataclasses import asdict, dataclass, fields

import bpy
from mathutils import Vector, noise


# --------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------

@dataclass
class LeafParams:
    # Outline (lengths in metres)
    length: float = 0.06
    width_ratio: float = 0.55      # full width / length
    widest_at: float = 0.4         # 0 = base (obovate <- -> ovate) 1 = tip
    fullness: float = 0.8          # <1 rounder, >1 more lance-like and pointed
    asymmetry: float = 0.0         # +- difference between left and right half
    serration_depth: float = 0.0   # 0 = smooth edge, ~0.1 = clearly toothed
    serration_count: int = 0       # teeth per side

    # 3D shape
    fold: float = 0.15             # V-fold: edge height / half width
    cup: float = 0.0               # +- cupping across the blade (+ = edges up)
    curl: float = 0.3              # bend along the length, radians (+ droops)
    twist: float = 0.0             # rotation about the midrib, radians, base -> tip
    side_bend: float = 0.0         # midrib bends sideways (fraction of length)
    blade_angle: float = 0.15      # blade raised vs. petiole, radians
    ruffle_amp: float = 0.0        # wavy edge (lettuce), fraction of half width
    ruffle_freq: float = 6.0       # waves per leaf length (roughly)
    noise_amp: float = 0.01        # overall lumpiness, fraction of length

    # Petiole (leaf stalk)
    petiole_length: float = 0.015
    petiole_radius: float = 0.0012

    # Appearance (HSV in display space)
    hue: float = 0.29
    saturation: float = 0.7
    value: float = 0.35
    mottle: float = 0.12           # colour variation from noise
    vein_count: float = 7.0        # lateral veins per side
    vein_slope: float = 0.8        # how much veins angle towards the tip
    vein_strength: float = 0.4
    midrib_width: float = 0.06     # fraction of half width
    yellowing: float = 0.0         # 0 healthy -> 1 strongly yellow/brown edges
    roughness: float = 0.45
    translucency: float = 0.25

    # Resolution
    rows: int = 32
    cols_per_side: int = 8

    seed: int = 0


# Ranges per species: (min, max) is sampled, a plain value is used as-is.
# Anything not listed keeps the LeafParams default.
SPECIES = {
    "basil": dict(
        length=(0.04, 0.08), width_ratio=(0.45, 0.62), widest_at=(0.33, 0.45),
        fullness=(0.7, 0.95), serration_depth=(0.0, 0.03), serration_count=(5, 9),
        fold=(0.15, 0.35), cup=(-0.45, -0.1), curl=(0.2, 0.7), twist=(-0.3, 0.3),
        side_bend=(-0.05, 0.05), blade_angle=(0.0, 0.3), noise_amp=(0.005, 0.015),
        petiole_length=(0.01, 0.025), petiole_radius=(0.0008, 0.0014),
        hue=(0.27, 0.31), saturation=(0.6, 0.8), value=(0.28, 0.42),
        vein_count=(6, 9), vein_strength=(0.25, 0.45), yellowing=(0.0, 0.15),
        roughness=(0.3, 0.45),
    ),
    "lettuce": dict(
        length=(0.10, 0.22), width_ratio=(0.65, 0.95), widest_at=(0.6, 0.75),
        fullness=(0.45, 0.65), fold=(0.05, 0.15), cup=(0.1, 0.45),
        curl=(-0.2, 0.6), twist=(-0.4, 0.4), side_bend=(-0.08, 0.08),
        blade_angle=(0.1, 0.5), ruffle_amp=(0.08, 0.25), ruffle_freq=(5.0, 10.0),
        noise_amp=(0.015, 0.035), petiole_length=(0.005, 0.02),
        petiole_radius=(0.002, 0.004),
        hue=(0.21, 0.27), saturation=(0.45, 0.7), value=(0.45, 0.65),
        vein_count=(8, 12), vein_slope=(1.0, 1.4), vein_strength=(0.3, 0.55),
        midrib_width=(0.06, 0.1), yellowing=(0.0, 0.2), roughness=(0.35, 0.5),
        translucency=(0.25, 0.4), rows=48, cols_per_side=12,
    ),
    "spinach": dict(
        length=(0.07, 0.14), width_ratio=(0.45, 0.65), widest_at=(0.28, 0.4),
        fullness=(0.6, 0.8), fold=(0.1, 0.25), cup=(-0.15, 0.2), curl=(0.1, 0.5),
        twist=(-0.3, 0.3), side_bend=(-0.05, 0.05), blade_angle=(0.0, 0.3),
        ruffle_amp=(0.0, 0.06), noise_amp=(0.015, 0.04),
        petiole_length=(0.03, 0.07), petiole_radius=(0.0015, 0.0025),
        hue=(0.28, 0.33), saturation=(0.6, 0.85), value=(0.18, 0.3),
        vein_count=(5, 8), vein_strength=(0.2, 0.4), yellowing=(0.0, 0.15),
        roughness=(0.25, 0.4), rows=40,
    ),
    "strawberry_leaflet": dict(
        length=(0.04, 0.07), width_ratio=(0.6, 0.8), widest_at=(0.5, 0.62),
        fullness=(0.6, 0.8), serration_depth=(0.06, 0.12), serration_count=(9, 14),
        fold=(0.25, 0.45), cup=(-0.1, 0.1), curl=(0.1, 0.35), twist=(-0.2, 0.2),
        blade_angle=(0.0, 0.25), noise_amp=(0.005, 0.015),
        petiole_length=(0.002, 0.006), petiole_radius=(0.0008, 0.0012),
        hue=(0.27, 0.31), saturation=(0.5, 0.75), value=(0.25, 0.38),
        vein_count=(9, 14), vein_slope=(0.5, 0.8), vein_strength=(0.4, 0.6),
        yellowing=(0.0, 0.2), roughness=(0.4, 0.55), rows=72,
    ),
}


# --------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------

class LeafGenerator:
    """Samples random LeafParams for a species and builds leaf objects."""

    def __init__(self, species="basil", seed=None, overrides=None):
        if isinstance(species, str):
            species = SPECIES[species]
        self.ranges = {**species, **(overrides or {})}
        self.seed = seed if seed is not None else random.randrange(2 ** 31)
        self.rng = random.Random(self.seed)

    # ---------------------------------------------------------------- params

    def sample(self, **overrides):
        """Draw one random LeafParams. Keyword overrides beat the species ranges."""
        ranges = {**self.ranges, **overrides}
        kw = {}
        for f in fields(LeafParams):
            if f.name not in ranges or f.name == "seed":
                continue
            v = ranges[f.name]
            if isinstance(v, tuple):
                lo, hi = v
                v = self.rng.randint(int(lo), int(hi)) if f.type is int else self.rng.uniform(lo, hi)
            kw[f.name] = v
        kw["seed"] = self.rng.randrange(2 ** 31)
        return LeafParams(**kw)

    def create_random(self, name="Leaf", collection=None, **overrides):
        return self.create(self.sample(**overrides), name, collection)

    # ----------------------------------------------------------------- build

    def create(self, p: LeafParams, name="Leaf", collection=None):
        """Build one leaf object from parameters."""
        mesh = build_leaf_mesh(p, name)
        mesh.materials.append(build_leaf_material(p, name))
        obj = bpy.data.objects.new(name, mesh)
        (collection or bpy.context.scene.collection).objects.link(obj)
        obj["leaf"] = asdict(p)          # parameters as labels / for reproducing it
        return obj


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------

def _half_width(t, p, side, serrate=True):
    """Half width of the blade at t (0 base .. 1 tip) on one side (+1/-1)."""
    if t <= 0.0 or t >= 1.0:
        return 0.0
    # Remap t so the widest point lands at widest_at, then a sine bump.
    a = math.log(0.5) / math.log(min(max(p.widest_at, 0.05), 0.95))
    w = math.sin(math.pi * t ** a) ** p.fullness
    if serrate and p.serration_depth > 0 and p.serration_count > 0:
        # Saw teeth pointing towards the tip, faded out near the base.
        phase = (t * p.serration_count) % 1.0
        fade = min(1.0, max(0.0, (t - 0.08) / 0.2))
        w *= 1.0 - p.serration_depth * fade * (1.0 - phase)
    w *= 1.0 + p.asymmetry * side
    return 0.5 * p.width_ratio * p.length * w


def _deform(p, x, y, s, t, wmax, offset):
    """Bend a flat blade point (x, y) into 3D. Returns (x, y, z)."""
    L = p.length
    base_fade = min(1.0, t * 5.0)        # keep the base attached to the petiole

    z = p.fold * abs(x) + p.cup * x * x / wmax
    if p.ruffle_amp:
        n = noise.noise(Vector((x, y, 0.0)) * (p.ruffle_freq / L) + offset)
        z += p.ruffle_amp * wmax * abs(s) ** 3 * n * 1.5
    if p.noise_amp:
        n = noise.noise(Vector((x, y, 0.0)) * (3.0 / L) + offset * 2.0)
        z += p.noise_amp * L * n * base_fade

    # twist about the midrib, then a sideways bend of the midrib
    a = p.twist * t
    x, z = x * math.cos(a) - z * math.sin(a), x * math.sin(a) + z * math.cos(a)
    x += p.side_bend * L * t * t

    # curl along the length: bend the y-z plane around a circle
    if abs(p.curl) > 1e-4:
        R = L / p.curl
        phi = y / R
        r = R + z
        y, z = r * math.sin(phi), r * math.cos(phi) - R

    # blade angle relative to the petiole
    a = p.blade_angle
    y, z = y * math.cos(a) - z * math.sin(a), y * math.sin(a) + z * math.cos(a)
    return x, y + p.petiole_length, z


def build_leaf_mesh(p: LeafParams, name="Leaf"):
    rows = max(p.rows, p.serration_count * 6, 8)
    cps = max(p.cols_per_side, 2)
    wmax = 0.5 * p.width_ratio * p.length
    rng = random.Random(p.seed)
    offset = Vector((rng.uniform(-500, 500), rng.uniform(-500, 500), rng.uniform(-500, 500)))

    verts, uvs, a_t, a_x, a_edge = [], [], [], [], []

    def add(x, y, s, t, edge):
        verts.append(_deform(p, x, y, s, t, wmax, offset))
        uvs.append((0.5 + x / (2.0 * wmax), t))
        a_t.append(t)
        a_x.append(x / wmax)
        a_edge.append(edge)
        return len(verts) - 1

    # Blade: base vertex, grid rows, tip vertex
    base = add(0.0, 0.0, 0.0, 0.0, 0.0)
    grid = []
    for i in range(1, rows):
        t = i / rows
        wl, wr = _half_width(t, p, -1), _half_width(t, p, +1)
        row = []
        for j in range(2 * cps + 1):
            s = -1.0 + j / cps
            x = s * (wr if s > 0 else wl)
            row.append(add(x, t * p.length, s, t, abs(s)))
        grid.append(row)
    tip = add(0.0, p.length, 0.0, 1.0, 1.0)

    faces = []
    first, last = grid[0], grid[-1]
    for j in range(2 * cps):
        faces.append((base, first[j + 1], first[j]))
        faces.append((last[j], last[j + 1], tip))
    for r0, r1 in zip(grid, grid[1:]):
        for j in range(2 * cps):
            faces.append((r0[j], r0[j + 1], r1[j + 1], r1[j]))

    # Petiole: a thin tapered tube from the origin to the blade base
    if p.petiole_length > 0:
        sides, rings = 6, 4
        ring_ids = []
        for k in range(rings + 1):
            f = k / rings
            r = p.petiole_radius * (1.0 - 0.3 * f)
            ids = []
            for a in range(sides):
                ang = 2.0 * math.pi * a / sides
                verts.append((r * math.cos(ang), f * p.petiole_length, r * math.sin(ang)))
                uvs.append((0.5, 0.0))
                a_t.append(0.0)
                a_x.append(0.0)
                a_edge.append(0.0)
                ids.append(len(verts) - 1)
            ring_ids.append(ids)
        for r0, r1 in zip(ring_ids, ring_ids[1:]):
            for a in range(sides):
                b = (a + 1) % sides
                faces.append((r0[a], r1[a], r1[b], r0[b]))

    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()

    uv = me.uv_layers.new(name="UVMap")
    for loop in me.loops:
        uv.data[loop.index].uv = uvs[loop.vertex_index]

    for attr_name, values in (("leaf_t", a_t), ("leaf_x", a_x), ("leaf_edge", a_edge)):
        attr = me.attributes.new(attr_name, 'FLOAT', 'POINT')
        attr.data.foreach_set("value", values)

    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    return me


# --------------------------------------------------------------------------
# Material
# --------------------------------------------------------------------------

def _rgb(h, s, v):
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, min(max(s, 0.0), 1.0), min(max(v, 0.0), 1.0))
    return (r ** 2.2, g ** 2.2, b ** 2.2, 1.0)   # display -> linear


def _socket(sockets, name, kind):
    return next(s for s in sockets if s.name == name and s.type == kind)


def build_leaf_material(p: LeafParams, name="Leaf"):
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:              # Blender < 5
        mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()

    def node(kind, x, y, **props):
        n = nodes.new(kind)
        n.location = (x * 200, y * 200)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def connect(value, socket):
        if isinstance(value, bpy.types.NodeSocket):
            links.new(value, socket)
        else:
            socket.default_value = value

    col_x = [0]

    def op(operation, a, b=None, clamp=False):
        col_x[0] += 0.5
        n = node('ShaderNodeMath', col_x[0], 0, operation=operation, use_clamp=clamp)
        connect(a, n.inputs[0])
        if b is not None:
            connect(b, n.inputs[1])
        return n.outputs[0]

    def mix(fac, a, b, y):
        col_x[0] += 0.5
        n = node('ShaderNodeMix', col_x[0], y, data_type='RGBA')
        connect(fac, _socket(n.inputs, "Factor", 'VALUE'))
        connect(a, _socket(n.inputs, "A", 'RGBA'))
        connect(b, _socket(n.inputs, "B", 'RGBA'))
        return _socket(n.outputs, "Result", 'RGBA')

    def attribute(attr_name, y):
        return node('ShaderNodeAttribute', -2, y, attribute_name=attr_name).outputs["Fac"]

    base = _rgb(p.hue, p.saturation, p.value)
    alt = _rgb(p.hue + 0.02, p.saturation * 1.05, p.value * (1.0 - p.mottle * 2.0))
    vein = _rgb(p.hue - 0.02, p.saturation * 0.6, p.value * 1.5)
    yellow = _rgb(0.12, 0.75, 0.6)

    t = attribute("leaf_t", 1)
    xa = op('ABSOLUTE', attribute("leaf_x", 0))
    edge = attribute("leaf_edge", -1)

    # Lateral veins: lines of constant (t - slope * |x|), thin via a high power
    k = p.vein_count * math.pi
    coord = op('SUBTRACT', op('MULTIPLY', t, k), op('MULTIPLY', xa, k * p.vein_slope))
    lines = op('POWER', op('SUBTRACT', 1.0, op('ABSOLUTE', op('SINE', coord))), 24.0)
    lines = op('MULTIPLY', lines, op('MULTIPLY', op('SUBTRACT', 1.0, edge), p.vein_strength))
    midrib = op('POWER', op('SUBTRACT', 1.0, op('DIVIDE', xa, p.midrib_width), clamp=True), 2.0)
    veins = op('MAXIMUM', lines, midrib)

    tex = node('ShaderNodeTexNoise', -2, -2, noise_dimensions='4D')
    tex.inputs["Scale"].default_value = 6.0
    tex.inputs["Detail"].default_value = 4.0
    tex.inputs["W"].default_value = (p.seed % 10000) * 0.37
    mottle = tex.outputs["Fac"]

    col = mix(mottle, base, alt, 1)
    col = mix(veins, col, vein, 1)
    ymask = op('MULTIPLY', op('MULTIPLY', op('POWER', edge, 2.0), p.yellowing * 2.0),
               op('ADD', mottle, 0.3), clamp=True)
    col = mix(ymask, col, yellow, 1)

    x = col_x[0]
    bsdf = node('ShaderNodeBsdfPrincipled', x + 1, 1)
    links.new(col, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = p.roughness
    trans = node('ShaderNodeBsdfTranslucent', x + 1, -1)
    links.new(col, trans.inputs["Color"])
    mixs = node('ShaderNodeMixShader', x + 2.5, 0)
    mixs.inputs[0].default_value = p.translucency
    links.new(bsdf.outputs["BSDF"], mixs.inputs[1])
    links.new(trans.outputs["BSDF"], mixs.inputs[2])
    out = node('ShaderNodeOutputMaterial', x + 3.5, 0)
    links.new(mixs.outputs["Shader"], out.inputs["Surface"])

    mat.diffuse_color = base                # viewport colour
    return mat


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def remove_collection(name):
    """Delete a collection and the leaf meshes/materials in it (for re-runs)."""
    coll = bpy.data.collections.get(name)
    if coll is None:
        return
    for obj in list(coll.objects):
        me = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if isinstance(me, bpy.types.Mesh) and me.users == 0:
            mats = [m for m in me.materials if m]
            bpy.data.meshes.remove(me)
            for m in mats:
                if m.users == 0:
                    bpy.data.materials.remove(m)
    bpy.data.collections.remove(coll)


# --------------------------------------------------------------------------
# Example: a row of random leaves per species
# --------------------------------------------------------------------------

import scene_reset
scene_reset.full_reset()
remove_collection("Leaves")
coll = bpy.data.collections.new("Leaves")
bpy.context.scene.collection.children.link(coll)

index = 1
for row, species in enumerate(SPECIES):
    gen = LeafGenerator(species, seed=row)
    for i in range(5):
        leaf = gen.create_random(f"{species}_{i}", coll)
        leaf.location = (i * 0.2 - 0.4, row * 0.25, 0.0)
        leaf.pass_index = index        # unique id -> instance masks (Object Index pass)
        index += 1

    print(species, "seed", gen.seed)